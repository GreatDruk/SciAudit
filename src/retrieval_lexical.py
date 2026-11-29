"""Scientific tokenization, BM25, and query-context features."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from .paper_loader import Block
from .prep.lexical import normalized

_MANTISSA = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
_NUMBER = rf"[+-]?(?:{_MANTISSA})(?:e[+-]?\d+)?"
_UNITS = (
    r"percentage\s+points?|pp|%|per\s+cent|percent|ms|seconds?|s|kg|hz|khz|mhz|ghz|db"
)
_ATOM = r"[^\W_]+"
_TOKEN = re.compile(
    rf"(?<![\w.^])(?P<number>{_NUMBER})(?!\.\d)"
    rf"(?:\s*(?P<unit>{_UNITS}))?(?!\w|\.\d)"
    rf"|{_ATOM}(?:[-_/]{_ATOM}|\.\d+[^\W\d_]*|@{_ATOM})*"
)
_WRAPPED_HYPHEN = re.compile(r"(?<=\w)[\-‐‑‒–—−][ \t]*\n[ \t]*(?=\w)")
_METRICS = frozenset(
    "accuracy precision recall f1 fpr tpr auc auroc roc rej rejection "
    "latency throughput loss error mse rmse mae bleu rouge asr rsr pass@k".split()
)
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it of on "
    "or that the to was were with".split()
)
_TEX_GREEK = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "eta": "η",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "phi": "φ",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "theta": "θ",
}


@dataclass(frozen=True)
class LexicalTerms:
    tokens: tuple[str, ...]
    numbers: frozenset[str]


def _canonical_number(literal: str) -> str:
    try:
        value = Decimal(literal.replace(",", ""))
    except InvalidOperation:
        return literal
    if not value:
        return "0"
    if abs(value.adjusted()) > 100:
        mantissa, exponent = format(value, "e").split("e")
        if "." in mantissa:
            mantissa = mantissa.rstrip("0").rstrip(".")
        return f"{mantissa}e{int(exponent)}"
    fixed = format(value, "f")
    return fixed.rstrip("0").rstrip(".") if "." in fixed else fixed


def tokenize(text: str) -> LexicalTerms:
    text = (
        normalized(join_wrapped_hyphens(text))
        .replace("‐", "-")
        .replace("‒", "-")
        .replace(r"\%", "%")
        .replace(r"\times", "×")
        .replace(r"\cdot", "·")
    )
    text = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}", " ", text)
    text = re.sub(
        r"\\(?:text|textbf|textit|mathrm|mathcal|mathbf|mathbb|operatorname|left|right)\b",
        "",
        text,
    )
    text = re.sub(
        r"\\([a-z]+)\b", lambda m: " " + _TEX_GREEK.get(m[1], m[1]) + " ", text
    )
    text = re.sub(rf"(?<=\d)\$(?=\s*(?:{_UNITS})(?!\w))", "", text)
    text = re.sub(r"(?<![\w.^])([+-])\s+(?=\d|\.\d)", r"\1", text)
    text = re.sub(
        r"(?<=\d)\s*[×·x]\s*10\s*\^\s*(?:\{\s*([+-]?\d+)\s*\}|([+-]?\d+))",
        lambda m: "e" + (m[1] or m[2]),
        text,
    )
    tokens, numbers = [], set()
    for match in _TOKEN.finditer(text):
        if match["number"] is None:
            tokens.append(match[0])
            continue
        unit = match["unit"] or ""
        if unit.startswith("percentage") or unit == "pp":
            unit = "pp"
        elif unit in {"percent", "%"} or unit.startswith("per"):
            unit = "%"
        elif unit.startswith("second"):
            unit = "s"
        term = _canonical_number(match["number"]) + unit
        tokens.append(term)
        numbers.add(term)
    return LexicalTerms(tuple(tokens), frozenset(numbers))


def join_wrapped_hyphens(text: str) -> str:
    return _WRAPPED_HYPHEN.sub("-", text)


class BM25Index:
    def __init__(
        self, blocks: tuple[Block, ...], *, k1: float, b: float, metadata_weight: float
    ) -> None:
        self.terms = tuple(tokenize(block.text) for block in blocks)
        self.counts = tuple(Counter(terms.tokens) for terms in self.terms)
        self.metadata = tuple(
            frozenset(
                tokenize(
                    " ".join(value for value in (block.section, block.label) if value)
                ).tokens
            )
            if metadata_weight
            else frozenset()
            for block in blocks
        )
        size = len(blocks)
        frequencies = Counter(
            term
            for counts, metadata in zip(self.counts, self.metadata, strict=True)
            for term in counts.keys() | metadata
        )
        self.idf = {
            term: math.log1p((size - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in frequencies.items()
        }
        average = sum(len(terms.tokens) for terms in self.terms) / (size or 1) or 1.0
        self.length_norms = tuple(
            k1 * (1 - b + b * len(term.tokens) / average) for term in self.terms
        )
        self.k1 = k1
        self.metadata_weight = metadata_weight

    def scores(self, query: LexicalTerms) -> tuple[float, ...]:
        terms = tuple(term for term in dict.fromkeys(query.tokens) if term in self.idf)
        scores = []
        for counts, metadata, norm in zip(
            self.counts, self.metadata, self.length_norms, strict=True
        ):
            body = sum(
                self.idf[term] * counts[term] * (self.k1 + 1) / (counts[term] + norm)
                for term in terms
                if counts[term]
            )
            # Presence only, once per term, so repeated section/label text
            # cannot increase document term frequency or the length penalty.
            heading = sum(self.idf[term] for term in terms if term in metadata)
            scores.append(body + self.metadata_weight * heading)
        return tuple(scores)


@dataclass(frozen=True)
class ScientificFeatures:
    context_overlap: float
    entity_overlap: float
    metric_overlap: float
    number_overlap: float
    number_bonus_eligible: bool
    table_context: bool

    @property
    def value(self) -> float:
        return (
            0.55 * self.context_overlap
            + 0.20 * self.entity_overlap
            + 0.15 * self.metric_overlap
            + 0.07 * self.number_overlap * self.number_bonus_eligible
            + 0.03 * self.table_context
        )


def scientific_features(
    query: LexicalTerms,
    document: LexicalTerms,
    kind: str,
    idf: dict[str, float],
    *,
    context_threshold: float,
) -> ScientificFeatures:
    query_terms = set(query.tokens) - query.numbers - _STOPWORDS
    document_terms = set(document.tokens) - document.numbers
    overlap = query_terms & document_terms
    weights = {term: idf.get(term, 1.0) for term in sorted(query_terms)}
    context = math.fsum(weights[term] for term in sorted(overlap)) / (
        math.fsum(weights.values()) or 1
    )
    metrics = query_terms & _METRICS
    entities = {
        term
        for term in query_terms - metrics
        if any(character.isdigit() for character in term)
        or any(c in term for c in "-_/")
    }
    metric_overlap = len(metrics & overlap) / (len(metrics) or 1)
    entity_overlap = len(entities & overlap) / (len(entities) or 1)
    contextual = (
        context >= context_threshold
        and len(overlap) >= 2
        and bool(metric_overlap or entity_overlap)
    )
    return ScientificFeatures(
        context,
        entity_overlap,
        metric_overlap,
        len(query.numbers & document.numbers) / (len(query.numbers) or 1),
        contextual,
        kind == "table" and contextual,
    )
