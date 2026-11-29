"""Benchmark the fixed retrieval ablations against reviewed evidence IDs."""

import math
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src.evaluation import score_rankings, validate_final_gold  # noqa: E402
from src.paper_loader import PaperInput, bids_by_instance  # noqa: E402
from src.retrieval import RetrievalConfig, Retriever  # noqa: E402
from src.retrieval_dense import E5_MODEL, E5_REVISION  # noqa: E402
from src.validation import (  # noqa: E402
    DataValidationError,
    JsonObject,
    Record,
    validate_instance_ids,
    validate_references,
)

CUTOFFS = (1, 3, 5, 10, 20)
CONTROL_PAPER = "melon"


def configurations(device: str, cache_dir: Path | None) -> dict[str, RetrievalConfig]:
    offline = {"device": device, "cache_dir": cache_dir, "local_files_only": True}
    return {
        "bm25_only": RetrievalConfig(mode="bm25", metadata_weight=0, **offline),
        "dense_only": RetrievalConfig(mode="dense", **offline),
        "hybrid_rrf": RetrievalConfig(**offline),
        "hybrid_scientific": RetrievalConfig(rerank=True, **offline),
        "hybrid_scientific_expanded": RetrievalConfig(
            rerank=True, expand=True, **offline
        ),
    }


def configuration_snapshot(configs: dict[str, RetrievalConfig]) -> JsonObject:
    ablations = {}
    for name, config in configs.items():
        parameters = asdict(config)
        # These two fields do not affect this benchmark: the cache contains the
        # same model revision, and each retrieval explicitly receives its limit.
        del parameters["cache_dir"], parameters["top_k"]
        ablations[name] = parameters
    return {
        "cutoffs": list(CUTOFFS),
        "query": "claim.text",
        "dense_model": E5_MODEL,
        "dense_revision": E5_REVISION,
        "ablations": ablations,
    }


def select_cohort(
    examples: tuple[PaperInput, ...], gold: tuple[Record, ...], split: str
) -> tuple[list[PaperInput], dict[str, list[str]]]:
    validate_instance_ids(gold)
    example_ids = {example.claim.instance_id for example in examples}
    unknown = sorted({record.data["instance_id"] for record in gold} - example_ids)
    if unknown:
        raise DataValidationError(
            f"gold instance_id(s) absent from inputs: {', '.join(unknown)}"
        )
    selected = sorted(
        (
            example
            for example in examples
            if (example.paper.paper_id == CONTROL_PAPER) == (split == "control")
        ),
        key=lambda example: (example.claim.article_path, example.claim.instance_id),
    )
    if not selected:
        raise DataValidationError(f"no inputs for the {split} split")
    bids = bids_by_instance(selected)
    selected_gold = tuple(
        record for record in gold if record.data["instance_id"] in bids
    )
    evidence = {
        record.data["instance_id"]: record.data["supporting_eids"]
        for record in selected_gold
    }
    if missing := sorted(bids.keys() - evidence.keys()):
        raise DataValidationError(
            f"missing final gold for {split}: {', '.join(missing)}"
        )
    validate_final_gold(selected_gold)
    validate_references("annotation", selected_gold, bids)
    return selected, evidence


def benchmark_configuration(
    retriever: Retriever, examples: list[PaperInput], gold: dict[str, list[str]]
) -> JsonObject:
    """Fetch every cutoff separately and reuse the paper index between requests."""
    rankings: dict[int, dict[str, tuple[str, ...]]] = {k: {} for k in CUTOFFS}
    warm_seconds: dict[int, list[float]] = {k: [] for k in CUTOFFS}
    unindexed_ids: dict[int, list[str]] = {k: [] for k in CUTOFFS}
    cold_indexes = []
    for example in examples:
        claim = example.claim
        for k in CUTOFFS:
            start = perf_counter()
            result = retriever.retrieve(example.paper, claim.text, top_k=k)
            duration = perf_counter() - start
            if not result.cache_hit and result.indexed_blocks:
                cold_indexes.append(
                    {
                        "paper_id": example.paper.paper_id,
                        "article_path": claim.article_path,
                        "seconds": result.timings.index_seconds,
                    }
                )
                start = perf_counter()
                result = retriever.retrieve(example.paper, claim.text, top_k=k)
                duration = perf_counter() - start
            if result.cache_hit:
                warm_seconds[k].append(duration)
            else:
                unindexed_ids[k].append(claim.instance_id)
            rankings[k][claim.instance_id] = tuple(
                candidate.block.bid for candidate in result.candidates
            )

    by_cutoff = {}
    for k in CUTOFFS:
        samples = warm_seconds[k]
        total = math.fsum(samples)
        by_cutoff[str(k)] = {
            **score_rankings(gold, rankings[k], k),
            "warm_retrieval": {
                "sample_count": len(samples),
                "total_seconds": total,
                "mean_seconds": total / len(samples) if samples else None,
                "unindexed_ids": unindexed_ids[k],
            },
        }
    return {
        "cold_indexing": {
            "sample_count": len(cold_indexes),
            "total_seconds": math.fsum(item["seconds"] for item in cold_indexes),
            "builds": cold_indexes,
        },
        "by_cutoff": by_cutoff,
    }
