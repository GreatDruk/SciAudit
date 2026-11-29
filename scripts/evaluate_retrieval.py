"""Benchmark the fixed retrieval ablations against reviewed evidence IDs."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src.evaluation import validate_final_gold  # noqa: E402
from src.paper_loader import PaperInput, bids_by_instance  # noqa: E402
from src.retrieval import RetrievalConfig  # noqa: E402
from src.validation import (  # noqa: E402
    DataValidationError,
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
