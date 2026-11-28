"""Measure local PDF text agreement and report unmatched source numbers."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .latex_blocks import Block
from .lexical import numbers, tokens
from .pdf_pages import PageIndex, PageMatch, overlap, shingles


@dataclass(frozen=True)
class PdfFragment:
    page: int
    line: int
    words: list[str]


def _fragments(index: PageIndex, blocks: list[Block]) -> tuple[list[PdfFragment], int]:
    headings = {
        " ".join(tokens(block.text)) for block in blocks if block.kind == "heading"
    }
    fragments: list[PdfFragment] = []
    in_references = False
    short_lines = 0
    for page_number, page in enumerate(index.pages, 1):
        for line_number, line in enumerate(page.lines, 1):
            words = tokens(line.text)
            if words == ["references"]:
                in_references = True
                continue
            if in_references:
                candidate = re.sub(r"^(?:[a-z]|\d+)(?:\s+\d+)*\s+", "", " ".join(words))
                if candidate not in headings and " ".join(words) not in headings:
                    continue
                in_references = False
            if len(words) < 5:
                short_lines += 1
                continue
            fragments.append(PdfFragment(page_number, line_number, words))
    return fragments, short_lines


def coverage(index: PageIndex, blocks: list[Block], matches: list[PageMatch]) -> dict:
    """Compare ordered sequences against individual blocks on the same page."""
    local: dict[int, list[set[tuple[str, ...]]]] = defaultdict(list)
    for block, match in zip(blocks, matches, strict=True):
        if block.kind == "table":
            streams = [tokens(value) for value in block.values]
        else:
            streams = [tokens(block.anchor or block.text)]
        for page in (match.page, match.continuation):
            if page is not None:
                local[page].extend(shingles(stream, 2) for stream in streams)
    fragments, short_lines = _fragments(index, blocks)
    totals: Counter[int] = Counter()
    covered: Counter[int] = Counter()
    missing = []
    for fragment in fragments:
        totals[fragment.page] += 1
        grams = shingles(fragment.words, 2)
        score = max(
            (overlap(grams, reference) for reference in local[fragment.page]),
            default=0.0,
        )
        if score >= 2 / 3:
            covered[fragment.page] += 1
        else:
            missing.append(
                {
                    "page": fragment.page,
                    "line": fragment.line,
                    "ordered_overlap": round(score, 4),
                }
            )
    return {
        "pdf_lines": len(fragments),
        "covered": covered.total(),
        "coverage": round(covered.total() / max(1, len(fragments)), 4),
        "skipped_short_lines": short_lines,
        "pages": [
            {"page": page, "lines": total, "covered": covered[page]}
            for page, total in sorted(totals.items())
        ],
        "uncovered": missing,
    }


def number_issues(
    blocks: list[Block], matches: list[PageMatch], index: PageIndex
) -> list[dict]:
    """Flag exact signed numeric tokens absent from the localized PDF text."""
    page_values = [numbers(page.text) for page in index.pages]
    issues = []
    for i, (block, match) in enumerate(zip(blocks, matches, strict=True), 1):
        if block.kind in {"other", "heading"}:
            continue
        if block.kind == "table":
            source = numbers(" | ".join(block.values))
        else:
            text = block.anchor or block.text
            text = re.sub(r"\((?:[^()\n]*,\s*(?:19|20)\d{2}[a-z]?[^()\n]*)\)", "", text)
            source = numbers(text)
        if not source:
            continue
        available = page_values[match.page - 1]
        if match.continuation:
            available = available + page_values[match.continuation - 1]
        if block.kind != "table":
            # Prose references often repeat a number more than the PDF text
            # extractor can see. This diagnostic checks presence only.
            source = Counter({value: 1 for value in source})
        missing = source - available
        if missing:
            issues.append(
                {
                    "bid": f"b{i:03d}",
                    "page": match.page,
                    "label": block.label,
                    "missing_exact_numbers": dict(missing),
                }
            )
    return issues
