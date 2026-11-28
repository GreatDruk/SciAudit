"""Align source blocks to physical PDF pages and localize table rows."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from .latex_blocks import Block
from .lexical import number_sequence, numbers, tokens


def shingles(words: list[str], size: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


@dataclass(frozen=True)
class PdfLine:
    text: str
    x: float
    y: float
    bold: bool = False


@dataclass(frozen=True)
class PdfPage:
    text: str
    lines: tuple[PdfLine, ...]
    width: float
    height: float


@dataclass(frozen=True)
class PdfRow:
    numbers: list[str]
    words: set[str]


@dataclass
class PageIndex:
    pages: list[PdfPage]
    words: list[set[str]]
    grams: list[set[tuple[str, ...]]]
    starts: list[set[tuple[str, ...]]]
    ends: list[set[tuple[str, ...]]]

    @classmethod
    def from_pages(cls, pages: list[PdfPage]) -> PageIndex:
        words, grams, starts, ends = [], [], [], []
        for page in pages:
            stream = tokens(page.text)
            words.append(set(stream))
            grams.append(shingles(stream, 3))
            starts.append(shingles(stream[:90], 3))
            ends.append(shingles(stream[-90:], 3))
        return cls(pages, words, grams, starts, ends)

    @classmethod
    def from_pdf(cls, path: Path) -> PageIndex:
        pages = []
        with pymupdf.open(path) as document:
            for page in document:
                flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
                lines = []
                for block in page.get_text("dict", flags=flags)["blocks"]:
                    for line in block.get("lines", ()):
                        x, y, _, _ = line["bbox"]
                        text = "".join(span["text"] for span in line["spans"]).strip()
                        if text:
                            bold = any(
                                span["flags"] & pymupdf.TEXT_FONT_BOLD
                                for span in line["spans"]
                            )
                            lines.append(PdfLine(text, x, y, bold))
                pages.append(
                    PdfPage(
                        "\n".join(line.text for line in lines),
                        tuple(lines),
                        page.rect.width,
                        page.rect.height,
                    )
                )
        return cls.from_pages(pages)


@dataclass(frozen=True)
class PageMatch:
    page: int
    method: str
    score: float
    alternatives: tuple[int, ...] = ()
    continuation: int | None = None
    anchor_y: float | None = None
    anchor_x: float | None = None
    row_numeric_tokens: int = 0
    row_ordered_numeric_matches: int = 0

    @property
    def uncertain(self) -> bool:
        return bool(self.alternatives) or self.method in {
            "neighbor",
            "words",
            "float_fallback",
            "caption_text",
            "table_caption",
        }


def overlap(sample: set, reference: set) -> float:
    return len(sample & reference) / max(len(sample), 1)


def _rank(scores: list[float], previous: int, pages: range) -> list[int]:
    return sorted(
        pages,
        key=lambda page: (-scores[page - 1], abs(page - previous), page),
    )


def locate_prose(
    text: str, index: PageIndex, previous: int, within: range | None = None
) -> PageMatch:
    pages = within if within else range(1, len(index.pages) + 1)
    previous = min(max(previous, pages.start), pages.stop - 1)
    stream = tokens(text)
    query = shingles(stream, 3)
    lead = shingles(stream[:22], 3)
    scores = [
        0.7 * overlap(lead, grams) + 0.3 * overlap(query, grams)
        for grams in index.grams
    ]
    ranked = _rank(scores, previous, pages)
    if query and scores[ranked[0] - 1] >= 0.22:
        first = ranked[0]
        method = "sequence"
        if len(stream) >= 22:
            edge_size = min(18, len(stream) // 3)
            start_edge = shingles(stream[:edge_size], 3)
            end_edge = shingles(stream[-edge_size:], 3)
            terminal = shingles(stream[-7:], 3)
            # A paragraph that crosses the page boundary can have more text on
            # page N+1. Require positive evidence for both edges.
            for page in ranked[:3]:
                if page + 1 not in pages:
                    continue
                start_here = overlap(start_edge, index.grams[page - 1])
                tail_next = overlap(end_edge, index.grams[page])
                boundary = overlap(end_edge, index.starts[page]) + overlap(
                    start_edge, index.ends[page - 1]
                )
                # A single trailing line may leave most of the tail window on
                # the first page. Its full ending still anchors the next page.
                short_tail = (
                    start_here >= 0.55
                    and terminal <= index.starts[page]
                    and not terminal <= index.grams[page - 1]
                )
                usual_tail = (
                    start_here >= 0.32
                    and tail_next >= 0.32
                    and (boundary >= 0.15 or start_here + tail_next >= 1.05)
                    and start_here >= overlap(start_edge, index.grams[page]) + 0.14
                    and tail_next >= overlap(end_edge, index.grams[page - 1]) + 0.14
                )
                if short_tail or usual_tail:
                    first, method = page, "continuation"
                    break
        next_page = first + 1 if method == "continuation" else None
        best_score = scores[first - 1]
        alternatives = tuple(
            page
            for page in ranked
            if page != first
            and page != next_page
            and scores[page - 1] >= max(0.22, best_score - 0.08)
        )
        return PageMatch(first, method, round(best_score, 4), alternatives, next_page)
    terms = set(stream)
    scores = [overlap(terms, words) for words in index.words]
    ranked = _rank(scores, previous, pages)
    if terms and scores[ranked[0] - 1] >= 0.6:
        first = ranked[0]
        return PageMatch(
            first,
            "words",
            round(scores[first - 1], 4),
            tuple(p for p in ranked[1:] if scores[p - 1] >= scores[first - 1] - 0.08),
        )
    return PageMatch(previous, "neighbor", 0.0)


def locate_heading(block: Block, index: PageIndex, previous: int) -> PageMatch:
    section = block.section
    numbered = re.match(r"((?:\d+|[A-Z])(?:\.\d+)*)\s+", section)
    prefix = re.compile(r"^" + re.escape(numbered[1]) + r"\.?\s+") if numbered else None
    query = tokens(block.text)
    if not query:
        return locate_prose(block.text, index, previous)
    first = query[:7]
    hits: list[tuple[float, int]] = []
    for page_number, page in enumerate(index.pages, 1):
        for line_number, line in enumerate(page.lines):
            match = prefix.match(line.text) if prefix else None
            if not match and not line.bold:
                continue
            title = line.text[match.end() :] if match else line.text
            head = tokens(title)
            if not head or head[0] != first[0]:
                continue
            if len(head) < len(first) and line_number + 1 < len(page.lines):
                second = page.lines[line_number + 1]
                if second.bold and 0 < second.y - line.y < 22:
                    head.extend(tokens(second.text))
            score = sum(a == b for a, b in zip(first, head)) / len(first)
            compact_match = "".join(first) == "".join(head[: len(first)])
            if match and (score >= 0.5 or compact_match):
                hits.append((1.0 + score, page_number))
            elif score == 1.0 and (not numbered or len(head) <= len(query) + 2):
                hits.append((score, page_number))
    if hits:
        hits.sort(key=lambda entry: (-entry[0], abs(entry[1] - previous), entry[1]))
        score, page = hits[0]
        other = tuple(sorted({p for s, p in hits[1:] if s == score and p != page}))
        return PageMatch(page, "printed_heading", min(score, 1.0), other)
    return locate_prose(block.text, index, previous)


def locate_equation(
    block: Block, index: PageIndex, previous: int, within: range
) -> PageMatch:
    labels = re.findall(r"\d+", block.label or "")
    if labels:
        pages = []
        for page_number, page in enumerate(index.pages, 1):
            if page_number in within and all(
                any(
                    re.fullmatch(r"\(" + number + r"\)", line.text)
                    for line in page.lines
                )
                for number in labels
            ):
                pages.append(page_number)
        if pages:
            pages.sort(key=lambda page: (abs(page - previous), page))
            return PageMatch(pages[0], "equation_label", 1.0, tuple(pages[1:]))
    return locate_prose(block.text, index, previous, within)


def locate_caption(block: Block, index: PageIndex) -> PageMatch:
    anchor = block.anchor
    query = tokens(anchor)
    lead = shingles(query[:18], 3)
    caption = re.compile(r"^\s*" + re.escape(block.label or "") + r"[\s.:]+", re.I)
    found: list[tuple[float, int, PdfLine]] = []
    for page_number, page in enumerate(index.pages, 1):
        for line_number, line in enumerate(page.lines):
            if not caption.match(line.text):
                continue
            nearby = [line.text]
            for continuation in page.lines[line_number + 1 : line_number + 5]:
                if abs(continuation.y - line.y) > 62 or continuation.y < line.y:
                    break
                nearby.append(continuation.text)
            words = tokens(caption.sub("", " ".join(nearby), count=1))
            score = (
                overlap(lead, shingles(words, 3))
                if lead
                else overlap(set(query), set(words))
            )
            if score >= 0.25:
                found.append((score, page_number, line))
    if found:
        found.sort(key=lambda entry: (-entry[0], entry[1], entry[2].y))
        score, page, line = found[0]
        alternatives = tuple(
            sorted({p for s, p, _ in found[1:] if p != page and s >= score - 0.1})
        )
        return PageMatch(
            page,
            "caption",
            round(score, 4),
            alternatives,
            anchor_y=line.y,
            anchor_x=line.x,
        )
    match = locate_prose(anchor, index, 1)
    return PageMatch(match.page, "caption_text", match.score, match.alternatives)


def _row_lines(
    page: PdfPage, anchor: PageMatch, neighbors: list[PageMatch], direction: int
) -> list[PdfRow]:
    if anchor.anchor_y is None:
        return []
    same_column = [
        other
        for other in neighbors
        if other.anchor_y is not None
        and abs((other.anchor_x or 0) - (anchor.anchor_x or 0)) < 125
    ]
    bound = min(
        (
            direction * (other.anchor_y - anchor.anchor_y)
            for other in same_column
            if direction * (other.anchor_y - anchor.anchor_y) > 0
        ),
        default=360,
    )
    midpoint = page.width / 2
    left = (anchor.anchor_x or 0) < midpoint
    side_by_side = any(
        other.anchor_x is not None
        and other.anchor_y is not None
        and (other.anchor_x < midpoint) != left
        and abs(other.anchor_y - anchor.anchor_y) < 22
        for other in neighbors
    )
    # A neighboring caption bounds the search on that side. PDF text items for
    # one physical row can be emitted as separate pieces, one per column.
    candidate_lines = sorted(
        (
            line
            for line in page.lines
            if 3 < direction * (line.y - anchor.anchor_y) < bound
            and (not side_by_side or (line.x < midpoint) == left)
        ),
        key=lambda line: (line.y, line.x),
    )
    rows: list[list[PdfLine]] = []
    for line in candidate_lines:
        if not rows or line.y - rows[-1][0].y > 3.5:
            rows.append([])
        rows[-1].append(line)
    text_rows = [
        " ".join(line.text for line in sorted(row, key=lambda line: line.x))
        for row in rows
    ]
    return [PdfRow(number_sequence(text), set(tokens(text))) for text in text_rows]


def _row_score(block: Block, rows: list[PdfRow]) -> tuple[float, int, int]:
    row_text = " | ".join(value.split("(Footnote:", 1)[0] for value in block.values)
    wanted = number_sequence(row_text)
    context = {
        token
        for value in block.values
        if not numbers(value)
        for token in tokens(value)
        if len(token) > 1
    }
    if not wanted:
        score = max((overlap(context, row.words) for row in rows), default=0.0)
        return score, 0, 0
    best = (0.0, 0)
    for row in rows:
        observed = row.numbers
        if not observed:
            continue
        # A longest common subsequence retains PDF column order even when
        # some cells are missing or the source row contains stacked values.
        previous = [0] * (len(observed) + 1)
        for value in wanted:
            current = [0]
            for j, candidate in enumerate(observed):
                current.append(
                    previous[j] + 1
                    if value == candidate
                    else max(previous[j + 1], current[j])
                )
            previous = current
        matched = previous[-1]
        number_score = matched / len(wanted)
        context_score = overlap(context, row.words)
        best = max(best, (0.85 * number_score + 0.15 * context_score, matched))
    return best[0], len(wanted), best[1]


def assign_pages(blocks: list[Block], index: PageIndex) -> list[PageMatch]:
    captions = {
        block.group: locate_caption(block, index)
        for block in blocks
        if block.kind == "caption"
    }
    tables: dict[int, list[Block]] = {}
    for block in blocks:
        if block.kind == "table" and block.group is not None:
            tables.setdefault(block.group, []).append(block)
    table_scores: dict[int, tuple[float, int, int]] = {}
    for group, rows in tables.items():
        if group not in captions:
            continue
        anchor = captions[group]
        other_captions = [
            other
            for key, other in captions.items()
            if key != group and other.page == anchor.page
        ]
        candidates = []
        for sign in (1, -1):
            lines = _row_lines(
                index.pages[anchor.page - 1], anchor, other_captions, sign
            )
            candidates.append([_row_score(row, lines) for row in rows])
        selected = max(candidates, key=lambda side: sum(score[0] for score in side))
        table_scores.update(
            {id(row): score for row, score in zip(rows, selected, strict=True)}
        )
    headings: dict[int, PageMatch] = {}
    start = 1
    for position, block in enumerate(blocks):
        if block.kind == "heading":
            match = locate_heading(block, index, start)
            headings[position] = match
            if match.method == "printed_heading" and not match.uncertain:
                start = match.page
    bounds = [len(index.pages)] * len(blocks)
    end = len(index.pages)
    for position in range(len(blocks) - 1, -1, -1):
        bounds[position] = end
        heading = headings.get(position)
        if heading and heading.method == "printed_heading" and not heading.uncertain:
            end = heading.page

    matches = []
    previous = start = 1
    for position, block in enumerate(blocks):
        within = range(start, max(start, bounds[position]) + 1)
        anchor = captions.get(block.group)
        if block.kind == "caption" and anchor:
            match = anchor
        elif block.kind == "table" and anchor:
            score, numeric, matched = table_scores[id(block)]
            method = (
                "caption_and_row"
                if score >= 0.67 and not anchor.uncertain
                else "table_caption"
            )
            match = PageMatch(
                anchor.page,
                method,
                round(score, 4),
                anchor.alternatives,
                row_numeric_tokens=numeric,
                row_ordered_numeric_matches=matched,
            )
        elif anchor and (block.group is not None):
            local = locate_prose(block.anchor or block.text, index, anchor.page)
            if local.page == anchor.page and local.method != "neighbor":
                match = local
            else:
                match = PageMatch(
                    anchor.page,
                    "float_fallback",
                    local.score,
                    (local.page,) if local.page != anchor.page else (),
                )
        elif block.kind == "heading":
            match = headings[position]
            if match.method == "printed_heading" and not match.uncertain:
                start = match.page
            if match.method != "neighbor":
                previous = match.page
        elif block.kind == "other":
            match = locate_equation(block, index, previous, within)
        else:
            search = None if block.group is not None else within
            match = locate_prose(block.anchor or block.text, index, previous, search)
            if block.kind in {"text", "heading"} and match.method != "neighbor":
                previous = match.continuation or match.page
        matches.append(match)
    return matches
