"""Load typed claims and their corresponding full-text papers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class Block:
    bid: str
    kind: str
    text: str
    section: str | None = None
    page: int | str | None = None
    label: str | None = None


@dataclass(frozen=True)
class PaperSource:
    url: str | None = None
    doi: str | None = None
    authors: tuple[str, ...] | None = None
    year: int | None = None


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    blocks: tuple[Block, ...]
    source: PaperSource | None = None
    blocks_by_bid: Mapping[str, Block] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        index = {block.bid: block for block in self.blocks}
        object.__setattr__(self, "blocks_by_bid", MappingProxyType(index))

    def get_block(self, bid: str) -> Block:
        return self.blocks_by_bid[bid]


@dataclass(frozen=True)
class Claim:
    instance_id: str
    paper_id: str
    article_path: str
    text: str
    claim_type: str | None = None
    source_location: str | None = None
    scope: str | None = None


@dataclass(frozen=True)
class PaperInput:
    claim: Claim
    paper: Paper
