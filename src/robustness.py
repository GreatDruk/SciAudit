"""Neutral article-format variants, human paraphrases and pairing checks.

The module owns deterministic generation only.  It never writes an approval
record and never marks a variant as semantically equivalent; the shared
verifier in :mod:`src.approval` requires an independent human review for that.

A format variant changes prose whitespace only.  Tables, block metadata, the
block sequence and every non-whitespace character (signs, numbers, formulas
and delimiters) stay identical.  A paraphrase variant changes ``claim.text``
only; every other input field points at the unchanged original Paper.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

from .paper_loader import Paper, PaperLoader
from .run_files import json_lines, json_text, save_bytes
from .validation import DataValidationError, read_records

Json = dict[str, Any]

# Items a person must compare before confirming a paraphrase.  The checker
# records the same list; generation only prints it and leaves the manifest
# unconfirmed.
PARAPHRASE_REVIEW_CRITERIA = (
    "methods and models",
    "datasets",
    "numbers",
    "metrics",
    "conditions",
    "direction of comparison",
    "quantifiers",
    "scope",
    "strength of claim",
)

_NEUTRAL_WHITESPACE = frozenset(" \n\t\u00a0")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_NUM_RE = re.compile(r"[+\-\u2212]?\d[\d,]*(?:\.\d+)?%?")
_PROTECTED_RE = re.compile(
    r"\$\$.*?\$\$|\$[^$]*?\$|\\\(.*?\\\)|\\\[.*?\\\]|`[^`]*?`|\*\*.*?\*\*",
    re.DOTALL,
)
# A hyphen after a word character and before a line break may be a soft
# hyphenation artefact.  Refuse the paper rather than guess.
_HYPHEN_LINE_BREAK_RE = re.compile(
    r"(?<=\w)[\-\u2010\u2011\u2012\u2013\u2014\u2212][ \t]*\r?\n[ \t]*(?=\w)"
)
_CJK_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\uac00-\ud7af\U00020000-\U0002ffff]"
)


class RobustnessError(DataValidationError):
    """Invalid robustness data (unknown source, duplicate id, bad pair)."""


@dataclass(frozen=True)
class FormatPaper:
    """A neutral-format copy: the path stored in inputs plus its parsed Paper."""

    path: str
    paper: Json


def _text(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _protected_and_masked(text: str) -> tuple[list[str], str]:
    """Return protected span strings and the text with spans masked."""
    protected: list[str] = []
    pieces: list[str] = []
    last = 0
    for index, match in enumerate(_PROTECTED_RE.finditer(text)):
        pieces.append(text[last : match.start()])
        # Private-use sentinels are not alphabetic, so they never absorb
        # adjacent whitespace during canonicalisation.
        pieces.append(f"\ue000{index}\ue001")
        protected.append(match.group(0))
        last = match.end()
    pieces.append(text[last:])
    return protected, "".join(pieces)


def _canonical_prose(text: str) -> str:
    """Drop neutral whitespace only between two letters.

    Neutral whitespace is space, newline, tab and NBSP.  Runs elsewhere,
    including form feed, vertical tab and U+2028, stay in the comparison.
    """
    pieces: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        if text[index] not in _NEUTRAL_WHITESPACE:
            pieces.append(text[index])
            index += 1
            continue
        end = index + 1
        while end < length and text[end] in _NEUTRAL_WHITESPACE:
            end += 1
        between_letters = (
            index > 0
            and end < length
            and text[index - 1].isalpha()
            and text[end].isalpha()
        )
        if not between_letters:
            pieces.append(text[index:end])
        index = end
    return "".join(pieces)


def _word_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _numeric_tokens(text: str) -> list[str]:
    return _NUM_RE.findall(text)


def word_tokens(text: str) -> list[str]:
    """Case-preserving word tokens (letters, digits and ``_``) in formulas too."""
    return _word_tokens(text)


def numeric_tokens(text: str) -> list[str]:
    """Numbers in document order, including signs, decimals and percent."""
    return _numeric_tokens(text)


def _protected_spans(text: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in _PROTECTED_RE.finditer(text)]


def _reflow_refusal(text: str) -> str | None:
    """Return a stable code when whitespace in ``text`` cannot be reflowed."""
    if _HYPHEN_LINE_BREAK_RE.search(text):
        return "hyphen_line_break_unsupported"
    if _CJK_RE.search(text):
        return "cjk_reflow_unsupported"
    return None


def _inside(index: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(start <= index < end for start, end in spans)


def _reflow_prose(text: str, seed: int) -> str:
    """Replace one safe inter-letter space with a newline.

    Only ordinary spaces between two letters outside math/code/bold spans
    qualify, so numbers, units, operators and table delimiters are never
    touched.  Multi-word names can be split; the variant is whitespace-only by
    construction.
    """
    spans = _protected_spans(text)
    positions = [
        index
        for index, character in enumerate(text)
        if character == " "
        and 0 < index < len(text) - 1
        and text[index - 1].isalpha()
        and text[index + 1].isalpha()
        and not _inside(index, spans)
    ]
    if not positions:
        return text
    index = positions[seed % len(positions)]
    return f"{text[:index]}\n{text[index + 1:]}"


def format_paper(paper: Mapping[str, Any], *, seed: int = 0) -> Json:
    """Return a copy whose prose blocks differ by whitespace only.

    A word-final hyphen at a line break and CJK text are refused with an
    explicit code: the first may be a soft hyphenation artefact and the second
    has no inter-letter space, so neither can be reflowed without guessing.
    """
    variant = copy.deepcopy(dict(paper))
    blocks = variant.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise RobustnessError(f"{paper.get('paper_id')!r}: paper has no blocks")
    for index, block in enumerate(blocks):
        if not isinstance(block, dict) or not _text(block.get("text")):
            raise RobustnessError(f"block {block.get('bid')!r}: missing text")
        if block.get("kind") != "table":
            text = block["text"]
            refusal = _reflow_refusal(text)
            if refusal == "hyphen_line_break_unsupported":
                raise RobustnessError(
                    f"block {block.get('bid')!r}: {refusal}: "
                    "word-final hyphen at a line break is ambiguous"
                )
            if refusal == "cjk_reflow_unsupported":
                raise RobustnessError(
                    f"block {block.get('bid')!r}: {refusal}: "
                    "CJK text has no inter-letter space to reflow safely"
                )
            block["text"] = _reflow_prose(text, seed + index)
    return variant


def check_equivalence(original: Mapping[str, Any], variant: Mapping[str, Any]) -> list[str]:
    """Problems that make ``variant`` not a whitespace-only prose copy.

    Tables, math, code and bold spans must be byte-identical, including
    multi-line math.  Outside them, neutral whitespace (space, newline, tab,
    NBSP) may differ only between two letters.  Word and number token
    sequences must still match, so punctuation, signs, formulas, values and
    word association cannot change.
    """
    problems: list[str] = []
    original_meta = {key: value for key, value in original.items() if key != "blocks"}
    variant_meta = {key: value for key, value in variant.items() if key != "blocks"}
    if original_meta != variant_meta:
        problems.append("paper metadata differs")

    original_blocks = original.get("blocks")
    variant_blocks = variant.get("blocks")
    if not isinstance(original_blocks, list) or not isinstance(variant_blocks, list):
        problems.append("blocks missing or not a list")
        return problems
    original_bids = [block.get("bid") for block in original_blocks if isinstance(block, Mapping)]
    variant_bids = [block.get("bid") for block in variant_blocks if isinstance(block, Mapping)]
    if len(original_blocks) != len(variant_blocks):
        problems.append(
            f"block count differs: {len(original_blocks)} != {len(variant_blocks)}"
        )
    if original_bids != variant_bids:
        problems.append("bid sequence differs")

    for original_block, variant_block in zip(original_blocks, variant_blocks):
        if not isinstance(original_block, Mapping) or not isinstance(variant_block, Mapping):
            problems.append("block is not an object")
            continue
        bid = original_block.get("bid")
        original_fields = {
            key: value for key, value in original_block.items() if key != "text"
        }
        variant_fields = {
            key: value for key, value in variant_block.items() if key != "text"
        }
        if original_fields != variant_fields:
            problems.append(f"{bid}: block metadata differs")
        original_text = original_block.get("text")
        variant_text = variant_block.get("text")
        if not isinstance(original_text, str) or not isinstance(variant_text, str):
            problems.append(f"{bid}: text missing or not a string")
            continue
        if original_block.get("kind") == "table":
            if original_text != variant_text:
                problems.append(f"{bid}: table text differs")
            continue
        if original_text != variant_text:
            refusal = _reflow_refusal(original_text) or _reflow_refusal(variant_text)
            if refusal is not None:
                problems.append(f"{bid}: {refusal}")
                continue
        original_protected, original_masked = _protected_and_masked(original_text)
        variant_protected, variant_masked = _protected_and_masked(variant_text)
        if original_protected != variant_protected:
            problems.append(f"{bid}: protected span differs")
        elif _canonical_prose(original_masked) != _canonical_prose(variant_masked):
            problems.append(f"{bid}: non-whitespace text differs")
        if _numeric_tokens(original_text) != _numeric_tokens(variant_text):
            problems.append(f"{bid}: numeric tokens differ")
        if _word_tokens(original_text) != _word_tokens(variant_text):
            problems.append(f"{bid}: word tokens differ")
    return problems


def _changed_text(original: Mapping[str, Any], variant: Mapping[str, Any]) -> bool:
    original_blocks = original.get("blocks")
    variant_blocks = variant.get("blocks")
    if not isinstance(original_blocks, list) or not isinstance(variant_blocks, list):
        return False
    return any(
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("text") != right.get("text")
        for left, right in zip(original_blocks, variant_blocks)
    )


def paper_data(paper: Paper) -> Json:
    """Convert a loaded Paper back to the schema object used for checks."""
    blocks = []
    for block in paper.blocks:
        data: Json = {"bid": block.bid, "kind": block.kind, "text": block.text}
        for field in ("section", "page", "label"):
            value = getattr(block, field)
            if value is not None:
                data[field] = value
        blocks.append(data)
    data = {"paper_id": paper.paper_id, "title": paper.title, "blocks": blocks}
    if paper.source is not None:
        source: Json = {}
        for field in ("url", "doi", "authors", "year"):
            value = getattr(paper.source, field)
            if value is not None:
                source[field] = list(value) if field == "authors" else value
        data["source"] = source
    return data


def load_paper_data(loader: PaperLoader, article_path: str | Path) -> Json:
    """Load and validate one Paper, then return its schema object."""
    return paper_data(loader.load_paper(article_path))


def _index_unique(
    rows: Sequence[Mapping[str, Any]], key: str, what: str
) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise RobustnessError(f"{what}: row is not a JSON object")
        value = row.get(key)
        if not _text(value):
            raise RobustnessError(f"{what}: row without a non-empty {key}")
        if value in indexed:
            raise RobustnessError(f"{what}: duplicate {key} {value!r}")
        indexed[value] = row
    return indexed


def _claim(row: Mapping[str, Any], what: str) -> Mapping[str, Any]:
    claim = row.get("claim")
    if not isinstance(claim, Mapping) or not _text(claim.get("text")):
        raise RobustnessError(f"{what}: row without a non-empty claim.text")
    return claim


def _require_paper(paper: object, paper_id: str, what: str) -> Mapping[str, Any]:
    if not isinstance(paper, Mapping) or paper.get("paper_id") != paper_id:
        raise RobustnessError(f"{what}: paper_id {paper_id!r} does not match")
    return paper


def build_variants(
    inputs: Sequence[Mapping[str, Any]],
    paraphrases: Sequence[Mapping[str, Any]],
    format_papers: Mapping[str, FormatPaper],
    original_papers: Mapping[str, Mapping[str, Any]],
    *,
    allow_fewer: bool = False,
) -> tuple[list[Json], list[Json]]:
    """Return ``(variant_inputs, manifest)`` for complete source pairs.

    Every paraphrased source gets exactly one ``claim_paraphrase`` and one
    ``article_format``.  A source without a paraphrase is skipped and receives
    neither variant, even when its paper has a format mapping.  A paraphrase
    without a format mapping is an incomplete pair and is rejected.  The
    manifest starts unconfirmed: generation never writes an approval and never
    sets ``semantic_equivalence_checked``.
    """
    sources = _index_unique(inputs, "instance_id", "inputs")
    human = _index_unique(paraphrases, "source_instance_id", "paraphrases")
    for source_id in human:
        if source_id not in sources:
            raise RobustnessError(f"paraphrases: unknown source instance {source_id!r}")

    selected_papers = {
        sources[source_id].get("paper_id")
        for source_id in human
        if isinstance(sources[source_id].get("paper_id"), str)
    }
    for paper_id in selected_papers & set(format_papers):
        variant = format_papers[paper_id]
        if not _text(variant.path):
            raise RobustnessError(f"format map: {paper_id!r} has no path")
        _require_paper(variant.paper, paper_id, "format map")
        if paper_id not in original_papers:
            raise RobustnessError(
                f"format map: no original paper available for {paper_id!r}"
            )
        original = original_papers[paper_id]
        _require_paper(original, paper_id, "original papers")
        problems = check_equivalence(original, variant.paper)
        if problems:
            raise RobustnessError(
                f"paper {paper_id!r}: format variant is not equivalent: "
                + "; ".join(problems[:3])
            )
        if not _changed_text(original, variant.paper):
            raise RobustnessError(
                f"paper {paper_id!r}: format variant does not change any block text"
            )

    reserved = set(sources)
    variant_inputs: list[Json] = []
    manifest: list[Json] = []
    covered: set[str] = set()

    def reserve(candidate: str) -> None:
        if candidate in reserved:
            raise RobustnessError(f"duplicate variant id {candidate!r}")
        reserved.add(candidate)

    for source_id, source in sources.items():
        if source_id not in human:
            continue
        paper_id = source.get("paper_id")
        if not _text(paper_id):
            raise RobustnessError(f"inputs: {source_id!r} has no paper_id")
        format_paper = format_papers.get(paper_id)
        if format_paper is None:
            raise RobustnessError(f"{source_id!r}: incomplete variant pair")

        _claim(source, f"inputs: {source_id!r}")
        paraphrase_text = human[source_id].get("paraphrase")
        if not _text(paraphrase_text):
            raise RobustnessError(
                f"paraphrases: empty paraphrase for {source_id!r}"
            )

        paraphrase_id = f"{source_id}_paraphrase"
        reserve(paraphrase_id)
        paraphrase = copy.deepcopy(dict(source))
        paraphrase["instance_id"] = paraphrase_id
        paraphrase_claim = copy.deepcopy(dict(_claim(paraphrase, paraphrase_id)))
        paraphrase_claim["text"] = paraphrase_text
        paraphrase["claim"] = paraphrase_claim
        variant_inputs.append(paraphrase)
        manifest.append(
            {
                "source_instance_id": source_id,
                "variant_instance_id": paraphrase_id,
                "transformation": "claim_paraphrase",
                "semantic_equivalence_checked": False,
                "checked_by": None,
            }
        )

        format_id = f"{source_id}_format"
        reserve(format_id)
        formatted = copy.deepcopy(dict(source))
        formatted["instance_id"] = format_id
        formatted["article_path"] = format_paper.path
        variant_inputs.append(formatted)
        manifest.append(
            {
                "source_instance_id": source_id,
                "variant_instance_id": format_id,
                "transformation": "article_format",
                "semantic_equivalence_checked": False,
                "checked_by": None,
            }
        )
        covered.add(source_id)

    if len(covered) < 8 and not allow_fewer:
        raise RobustnessError(
            f"only {len(covered)} source instances have variants; need at least 8 "
            "(use --allow-fewer for examples/tests)"
        )
    return variant_inputs, manifest


def write_json(path: Path, data: object) -> None:
    """Publish one JSON object without overwriting an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_bytes(path, (json_text(data, ensure_ascii=False) + "\n").encode("utf-8"))


def write_jsonl(path: Path, rows: Sequence[object], *, replace_empty: bool = False) -> None:
    """Publish JSONL rows without overwriting a non-empty existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not replace_empty or path.stat().st_size:
            raise FileExistsError(f"{path}: output exists")
        path.unlink()
    save_bytes(path, json_lines(rows))


def read_jsonl(path: Path) -> list[Json]:
    """Read strict JSONL with the project parser."""
    return [record.data for record in read_records(path, jsonl=True)]


def read_json(path: Path) -> Json:
    """Read one strict JSON object with the project parser."""
    (record,) = read_records(path, jsonl=False)
    return record.data
