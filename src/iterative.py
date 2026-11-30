"""One bounded round of refined retrieval and its final Verification context."""

from dataclasses import asdict, dataclass, replace

from .baseline import PREDICTION_RULES
from .llm import Completion, StageFailure, StageOutcome, StageSuccess, StageTrace
from .paper_loader import Block, PaperInput
from .retrieval import (
    RetrievalConfig,
    RetrievalResult,
    Retriever,
    reciprocal_rank_fusion,
)
from .self_check import SearchRequest
from .validation import JsonObject, Record

FINAL_VERIFICATION_PROMPT = (
    PREDICTION_RULES
    + "\n\nDecide the final verdict from the claim, its analysis and the merged evidence "
    "after a refined search. Recheck experimental scope and any counterevidence. If the "
    "available evidence is still inadequate, explain the gap in the rationale."
)

# Reserve the first two ranked blocks that fit in preliminary Verification.
ROUND_ONE_PINS = 2


@dataclass(frozen=True)
class IterativeTrace(StageTrace):
    candidates: list[dict] | None = None
    searches: tuple[dict, ...] = ()


def retrieval_log(result: RetrievalResult, config: RetrievalConfig) -> JsonObject:
    settings = asdict(config)
    settings["cache_dir"] = None
    return {
        "queries": [asdict(query) for query in result.queries],
        "config": settings,
        "mode": result.mode,
        "indexed_blocks": result.indexed_blocks,
        "passage_chunks": result.passage_chunks,
        "cache_hit": result.cache_hit,
        "candidates": [
            {
                "bid": candidate.block.bid,
                "rank": rank,
                "score": candidate.score,
                "rrf_score": candidate.rrf_score,
                "matches": [asdict(match) for match in candidate.matches],
                "scientific": asdict(candidate.scientific) if candidate.scientific else None,
                "expansion": asdict(candidate.expansion) if candidate.expansion else None,
            }
            for rank, candidate in enumerate(result.candidates, 1)
        ],
        "timings": asdict(result.timings),
    }


def _merge(round_one, searches, positions, constant) -> list[dict]:
    """Fuse result ranks and preserve every original candidate row by search."""
    provenance: dict[str, list[dict]] = {}
    rankings = []
    for search in (round_one, *searches):
        ranking = []
        for candidate in search["candidates"]:
            bid = candidate["bid"]
            ranking.append(positions[bid])
            provenance.setdefault(bid, []).append(
                {"round": search["round"], "search_index": search["search_index"], **candidate}
            )
        rankings.append((ranking, 1.0))
    scores = reciprocal_rank_fusion(rankings, constant)
    return [
        {
            "bid": bid,
            "rank": rank,
            "rrf_score": scores[positions[bid]],
            "provenance": provenance[bid],
        }
        for rank, bid in enumerate(
            sorted(provenance, key=lambda bid: (-scores[positions[bid]], positions[bid])),
            1,
        )
    ]


def refine(
    example: PaperInput,
    retriever: Retriever,
    round_one: JsonObject,
    initial_context: tuple[str, ...],
    search: SearchRequest,
    assessment: JsonObject,
    completion: Completion,
    verification_payload: JsonObject,
) -> tuple[StageOutcome, tuple[Block, ...] | StageFailure]:
    searches = []
    trace = IterativeTrace("iterative_retrieval")
    for index, query in enumerate(search.queries):
        entry = {"round": 2, "search_index": index, "requested_query": query}
        try:
            result = retriever.retrieve(
                example.paper, query, top_k=retriever.config.top_k
            )
        except ValueError:
            searches.append({**entry, "reason": "invalid_query"})
            return StageFailure(
                "invalid_query", replace(trace, searches=tuple(searches))
            ), ()
        searches.append({**entry, **retrieval_log(result, retriever.config)})

    original = {row["bid"] for row in round_one["candidates"]}
    positions = {block.bid: index for index, block in enumerate(example.paper.blocks)}
    merged = _merge(
        {**round_one, "round": 1, "search_index": 0},
        searches,
        positions,
        retriever.config.rrf_constant,
    )
    trace = replace(trace, searches=tuple(searches), candidates=merged)
    if all(row["bid"] in original for row in merged):
        return StageSuccess(Record(trace.stage, {"new_context_bids": []}), trace), ()

    ranked_bids = [row["bid"] for row in merged]
    candidate_bids = set(ranked_bids)
    priority = [row["bid"] for row in round_one["candidates"] if row["bid"] in initial_context]
    comparison = search.comparison
    pins = tuple(dict.fromkeys((
        *comparison.trace.preliminary["predicted_eids"],
        *assessment["predicted_eids"],
        *comparison.record.data.get("predicted_eids", ()),
        *priority[:ROUND_ONE_PINS],
    )))
    selected = completion.fitting_blocks(
        FINAL_VERIFICATION_PROMPT,
        verification_payload,
        tuple(block for block in example.paper.blocks if block.bid in candidate_bids),
        stage="final_verification",
        priority_bids=ranked_bids,
        pinned_bids=pins,
    )
    record = {"pinned_bids": pins}
    if not isinstance(selected, StageFailure):
        record["new_context_bids"] = [block.bid for block in selected if block.bid not in original]
    return StageSuccess(Record(trace.stage, record), trace), selected
