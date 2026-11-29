"""Rank candidate evidence within one immutable paper."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .paper_loader import Block
from .retrieval_dense import E5_PAYLOAD_LIMIT
from .retrieval_lexical import (
    ScientificFeatures,
)
from .retrieval_structure import ExpansionLink

RetrievalMode = Literal["bm25", "dense", "hybrid"]


@dataclass(frozen=True)
class RetrievalConfig:
    mode: RetrievalMode = "hybrid"
    top_k: int = 10
    k1: float = 1.5
    b: float = 0.75
    metadata_weight: float = 0.15
    rrf_constant: float = 60.0
    subquery_share: float = 0.40
    rerank: bool = False
    rerank_weight: float = 0.35
    context_threshold: float = 0.50
    expand: bool = False
    max_expansions: int = 3
    expansion_per_seed: int = 2
    expansion_seeds: int = 3
    neighbor_radius: int = 2
    device: str = "cpu"
    batch_size: int = 16
    chunk_overlap: int = 64
    cache_dir: Path | None = None
    local_files_only: bool = False
    index_cache_size: int = 4

    def __post_init__(self) -> None:
        if self.mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"unsupported retrieval mode: {self.mode!r}")
        for name in ("top_k", "max_expansions"):
            self._check_count(name, minimum=0)
        for name in (
            "expansion_per_seed",
            "expansion_seeds",
            "neighbor_radius",
            "batch_size",
            "index_cache_size",
        ):
            self._check_count(name, minimum=1)
        self._check_count("chunk_overlap", minimum=0)
        if self.chunk_overlap >= E5_PAYLOAD_LIMIT:
            raise ValueError("chunk_overlap must be below the E5 passage payload limit")
        for name in ("k1", "rrf_constant"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("b", "metadata_weight", "rerank_weight", "context_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0 <= self.subquery_share < 1:
            raise ValueError("subquery_share must be in [0, 1)")
        if not re.fullmatch(r"cpu|cuda(?::\d+)?", self.device):
            raise ValueError("device must be 'cpu', 'cuda', or 'cuda:<index>'")

    def _check_count(self, name: str, *, minimum: int) -> None:
        value = getattr(self, name)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class RetrievalQuery:
    text: str
    weight: float
    is_primary: bool


@dataclass(frozen=True)
class QueryMatch:
    query_index: int
    bm25_score: float | None
    bm25_rank: int | None
    dense_score: float | None
    dense_rank: int | None


@dataclass(frozen=True)
class RetrievalCandidate:
    block: Block
    score: float
    rrf_score: float
    matches: tuple[QueryMatch, ...]
    scientific: ScientificFeatures | None = None
    expansion: ExpansionLink | None = None


@dataclass(frozen=True)
class RetrievalTimings:
    index_seconds: float = 0.0
    bm25_seconds: float = 0.0
    dense_seconds: float = 0.0
    fusion_seconds: float = 0.0
    rerank_seconds: float = 0.0
    expansion_seconds: float = 0.0


@dataclass(frozen=True)
class RetrievalResult:
    candidates: tuple[RetrievalCandidate, ...]
    queries: tuple[RetrievalQuery, ...]
    mode: RetrievalMode
    indexed_blocks: int
    passage_chunks: int
    cache_hit: bool
    timings: RetrievalTimings


def reciprocal_rank_fusion(
    rankings: Iterable[tuple[Iterable[int], float]], constant: float = 60.0
) -> dict[int, float]:
    contributions: dict[int, list[float]] = defaultdict(list)
    for ranking, weight in rankings:
        if not weight:
            continue
        for rank, position in enumerate(dict.fromkeys(ranking), 1):
            contributions[position].append(weight / (constant + rank))
    return {position: math.fsum(parts) for position, parts in contributions.items()}
