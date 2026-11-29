"""Scientific tokenization, BM25, and query-context features."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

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
