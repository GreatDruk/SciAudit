"""Select a small number of context blocks from explicit article structure."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .paper_loader import Block

_BASELINE = re.compile(r"\b(?:baseline|control|no defense|without)\b", re.IGNORECASE)
_COMPARISON = re.compile(
    r"\b(?:compare[ds]?|than|versus|vs|relative|against|baseline)\b", re.I
)


@dataclass(frozen=True)
class ExpansionLink:
    seed_bid: str
    reason: str


def _mentions(text: str, label: str) -> bool:
    label_pattern = r"\s+".join(re.escape(word) for word in label.split())
    return bool(re.search(rf"(?<!\w){label_pattern}(?!\w)", text, re.IGNORECASE))


def _link(
    seed: Block, candidate: Block, *, distance: int, radius: int, comparison: bool
) -> tuple[int, str] | None:
    same_section = bool(seed.section and seed.section == candidate.section)
    same_label = bool(seed.label and seed.label == candidate.label)
    float_pair = same_label and (
        same_section or bool(re.search(r"\d", seed.label or ""))
    )
    if float_pair and seed.kind != "caption" and candidate.kind == "caption":
        return 0, "shared_label_caption"
    if float_pair and seed.kind == candidate.kind == "table":
        row_text = re.split(r" - row(?:\s*\[[^\]]+\])?:", candidate.text, maxsplit=1)[
            -1
        ]
        if comparison and _BASELINE.search(row_text):
            return 1, "labeled_baseline_row"
        if same_section and distance <= radius:
            return 2, "adjacent_table_row"
    if seed.kind == "caption" and float_pair and candidate.kind == "table":
        return 2, "caption_table_row"
    if (
        seed.label
        and candidate.kind == "text"
        and _mentions(candidate.text, seed.label)
    ):
        return 3, "prose_references_label"
    if seed.kind == "text" and candidate.kind == "caption" and candidate.label:
        if _mentions(seed.text, candidate.label):
            return 3, "referenced_caption"
    if seed.kind == candidate.kind == "text" and same_section and distance <= radius:
        return 4, "adjacent_prose"
    return None


def select_expansions(
    blocks: tuple[Block, ...],
    seeds: tuple[int, ...],
    excluded: set[int],
    rank: dict[int, int],
    query: str,
    *,
    budget: int,
    per_seed: int,
    radius: int,
) -> list[tuple[int, ExpansionLink]]:
    """Return new positions with their first seed and reason."""
    chosen: dict[int, ExpansionLink] = {}
    comparison = bool(_COMPARISON.search(query))
    for position in seeds:
        seed = blocks[position]
        linked = []
        for index, block in enumerate(blocks):
            if index == position or index in excluded or index in chosen:
                continue
            distance = abs(index - position)
            link = _link(
                seed, block, distance=distance, radius=radius, comparison=comparison
            )
            if link is not None:
                priority, reason = link
                linked.append(
                    (priority, rank.get(index, len(blocks)), distance, index, reason)
                )
        # Keep distinct purposes ahead of repeated rows/paragraphs from one seed.
        reasons = set()
        for _, _, _, index, reason in sorted(linked):
            if reason in reasons:
                continue
            chosen[index] = ExpansionLink(seed.bid, reason)
            reasons.add(reason)
            if len(chosen) == budget:
                return list(chosen.items())
            if len(reasons) == per_seed:
                break
    return list(chosen.items())
