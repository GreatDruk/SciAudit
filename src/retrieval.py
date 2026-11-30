"""Rank candidate evidence within one immutable paper."""

from __future__ import annotations

import math
import re
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Literal

from .paper_loader import Block, Paper
from .prep.lexical import normalized
from .retrieval_dense import E5_PAYLOAD_LIMIT, DenseEncoder, DenseIndex, E5Encoder
from .retrieval_lexical import (
    BM25Index,
    ScientificFeatures,
    join_wrapped_hyphens,
    scientific_features,
    tokenize,
)
from .retrieval_structure import ExpansionLink, select_expansions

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


def _queries(
    query: str, subqueries: Iterable[str], share: float
) -> tuple[RetrievalQuery, ...]:
    source = " ".join(join_wrapped_hyphens(query).split())
    seen = {normalized(source)}
    alternatives = []
    for subquery in subqueries:
        cleaned = " ".join(join_wrapped_hyphens(subquery).split())
        key = normalized(cleaned)
        if cleaned and key not in seen:
            alternatives.append(cleaned)
            seen.add(key)
    if source:
        budget = share if alternatives else 0.0
        primary = (RetrievalQuery(source, 1.0 - budget, True),)
    else:
        budget = 1.0
        primary = ()
    return primary + tuple(
        RetrievalQuery(text, budget / len(alternatives), False)
        for text in alternatives
        if budget
    )


@dataclass(frozen=True)
class _PaperIndex:
    lexical: BM25Index | None
    dense: DenseIndex | None


def _rank(
    scores: Sequence[float], *, positive_only: bool
) -> dict[int, tuple[float, int]]:
    ranked = sorted(
        (
            (i, float(value))
            for i, value in enumerate(scores)
            if not positive_only or value > 0
        ),
        key=lambda pair: (-pair[1], pair[0]),
    )
    return {i: (value, rank) for rank, (i, value) in enumerate(ranked, 1)}


class Retriever:
    """Reuse exact indexes and return the original paper blocks with diagnostics."""

    def __init__(
        self,
        config: RetrievalConfig = RetrievalConfig(),
        *,
        encoder: DenseEncoder | None = None,
    ) -> None:
        self.config = config
        self._encoder = encoder
        self._lock = RLock()
        self._indexes: OrderedDict[Paper, _PaperIndex] = OrderedDict()

    def _dense_encoder(self) -> DenseEncoder:
        with self._lock:
            if self._encoder is None:
                config = self.config
                self._encoder = E5Encoder(
                    device=config.device,
                    batch_size=config.batch_size,
                    chunk_overlap=config.chunk_overlap,
                    cache_dir=config.cache_dir,
                    local_files_only=config.local_files_only,
                )
            return self._encoder

    def _index(self, paper: Paper) -> tuple[_PaperIndex, bool]:
        with self._lock:
            # Paper equality includes the ordered block contents and metadata.
            cached = self._indexes.get(paper)
            if cached is not None:
                self._indexes.move_to_end(paper)
                return cached, True
            cfg = self.config
            lexical = (
                BM25Index(
                    paper.blocks, k1=cfg.k1, b=cfg.b, metadata_weight=cfg.metadata_weight
                )
                if cfg.mode != "dense" or cfg.rerank
                else None
            )
            dense = (
                DenseIndex.build(
                    self._dense_encoder(), [block.text for block in paper.blocks]
                )
                if cfg.mode != "bm25"
                else None
            )
            index = _PaperIndex(lexical, dense)
            self._indexes[paper] = index
            if len(self._indexes) > cfg.index_cache_size:
                self._indexes.popitem(last=False)
            return index, False

    def retrieve(
        self,
        paper: Paper,
        query: str,
        *,
        subqueries: Iterable[str] = (),
        top_k: int | None = None,
    ) -> RetrievalResult:
        cfg = self.config
        limit = cfg.top_k if top_k is None else top_k
        if type(limit) is not int or limit < 0:
            raise ValueError("top_k must be a non-negative integer")
        queries = _queries(query, subqueries, cfg.subquery_share)
        if not queries or not limit or not paper.blocks:
            return RetrievalResult(
                (), queries, cfg.mode, 0, 0, False, RetrievalTimings()
            )

        start = perf_counter()
        index, cache_hit = self._index(paper)
        index_seconds = perf_counter() - start
        start = perf_counter()
        terms = tuple(tokenize(item.text) for item in queries)
        bm25 = [
            _rank(index.lexical.scores(lexical_query), positive_only=True)
            if index.lexical is not None and cfg.mode != "dense"
            else {}
            for lexical_query in terms
        ]
        bm25_seconds = perf_counter() - start
        start = perf_counter()
        dense = (
            [
                _rank(row, positive_only=False)
                for row in index.dense.scores(
                    self._dense_encoder(), [item.text for item in queries]
                )
            ]
            if index.dense is not None
            else [{} for _ in queries]
        )
        dense_seconds = perf_counter() - start

        start = perf_counter()
        rankings, matches = [], defaultdict(list)
        for query_index, (item, sparse_ranks, dense_ranks) in enumerate(
            zip(queries, bm25, dense, strict=True)
        ):
            rankings.extend(((sparse_ranks, item.weight), (dense_ranks, item.weight)))
            for position in sparse_ranks.keys() | dense_ranks.keys():
                bm_score, bm_rank = sparse_ranks.get(position, (None, None))
                dense_score, dense_rank = dense_ranks.get(position, (None, None))
                matches[position].append(
                    QueryMatch(query_index, bm_score, bm_rank, dense_score, dense_rank)
                )
        fused = reciprocal_rank_fusion(rankings, cfg.rrf_constant)
        scores = (
            {
                i: value[0]
                for i, value in (bm25 if cfg.mode == "bm25" else dense)[0].items()
            }
            if cfg.mode != "hybrid" and len(queries) == 1 and not cfg.rerank
            else fused.copy()
        )
        fusion_seconds = perf_counter() - start

        start = perf_counter()
        features = {}
        if cfg.rerank and index.lexical is not None:
            scale = (
                cfg.rerank_weight
                * (2 if cfg.mode == "hybrid" else 1)
                / (cfg.rrf_constant + 1)
            )
            for position in scores:
                detail = scientific_features(
                    terms[0],
                    index.lexical.terms[position],
                    paper.blocks[position].kind,
                    index.lexical.idf,
                    context_threshold=cfg.context_threshold,
                )
                features[position] = detail
                scores[position] += scale * detail.value
        ranked = sorted(scores, key=lambda position: (-scores[position], position))
        rerank_seconds = perf_counter() - start

        start = perf_counter()
        ordered, expansions = self._expand(
            paper, ranked, scores, queries[0].text, limit
        )
        candidates = tuple(
            RetrievalCandidate(
                paper.blocks[position],
                scores[position],
                fused.get(position, 0.0),
                tuple(matches[position]),
                features.get(position),
                expansions.get(position),
            )
            for position in ordered
        )
        return RetrievalResult(
            candidates,
            queries,
            cfg.mode,
            len(paper.blocks),
            len(index.dense.parents) if index.dense else 0,
            cache_hit,
            RetrievalTimings(
                index_seconds,
                bm25_seconds,
                dense_seconds,
                fusion_seconds,
                rerank_seconds,
                perf_counter() - start,
            ),
        )

    def _expand(
        self,
        paper: Paper,
        ranked: list[int],
        scores: dict[int, float],
        query: str,
        limit: int,
    ) -> tuple[list[int], dict[int, ExpansionLink]]:
        cfg = self.config
        slots = min(cfg.max_expansions, limit // 2) if cfg.expand else 0
        if not slots or not ranked:
            return ranked[:limit], {}
        protected = ranked[: limit - slots]
        additions = dict(
            select_expansions(
                paper.blocks,
                tuple(protected[: cfg.expansion_seeds]),
                set(protected),
                {position: rank for rank, position in enumerate(ranked)},
                query,
                budget=slots,
                per_seed=cfg.expansion_per_seed,
                radius=cfg.neighbor_radius,
            )
        )
        for position in additions:
            scores[position] = scores[protected[-1]]
        tail = [
            position
            for position in ranked[len(protected) :]
            if position not in additions
        ]
        return [*protected, *additions, *tail][:limit], additions
