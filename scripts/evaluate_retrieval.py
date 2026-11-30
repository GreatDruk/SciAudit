"""Benchmark the fixed retrieval ablations against reviewed evidence IDs."""

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src.evaluation import score_rankings, validate_final_gold  # noqa: E402
from src.paper_loader import PaperInput, PaperLoader, bids_by_instance  # noqa: E402
from src.run_files import parse_lines  # noqa: E402
from src.retrieval import RetrievalConfig, Retriever  # noqa: E402
from src.retrieval_dense import E5_MODEL, E5_REVISION  # noqa: E402
from src.validation import (  # noqa: E402
    DataValidationError,
    JsonObject,
    Record,
    Schemas,
    read_records,
    validate_instance_ids,
    validate_references,
    validate_schema,
)

CUTOFFS = (1, 3, 5, 10, 20)
CONTROL_PAPER = "melon"
ALGORITHM_FILES = (
    "scripts/evaluate_retrieval.py",
    "src/evaluation.py",
    "src/paper_loader.py",
    "src/prep/lexical.py",
    "src/retrieval.py",
    "src/retrieval_dense.py",
    "src/retrieval_lexical.py",
    "src/retrieval_structure.py",
    "src/validation.py",
)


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


def code_version(root: Path) -> JsonObject:
    files = {
        name: sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in ALGORITHM_FILES
    }
    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        commit = git.stdout.strip() if git.returncode == 0 else None
    except FileNotFoundError:
        commit = None
    return {
        "git_commit": commit,
        "algorithm_sha256": sha256(
            json.dumps(files, sort_keys=True).encode()
        ).hexdigest(),
        "files": files,
    }


def data_provenance(
    root: Path, inputs: Path, gold: Path, selected: list[PaperInput]
) -> JsonObject:
    lock_path = root / "data/papers/papers.lock"
    lock = {}
    lock_digest = None
    if lock_path.is_file():
        (record,) = read_records(lock_path, jsonl=False)
        lock = record.data
        lock_digest = sha256(lock_path.read_bytes()).hexdigest()
    papers = {}
    for article_path, paper_id in sorted(
        {(item.claim.article_path, item.paper.paper_id) for item in selected}
    ):
        path = root / article_path
        digest = sha256(path.read_bytes()).hexdigest()
        if path.resolve() == lock_path.with_name(f"{paper_id}.json").resolve():
            if paper_id in lock and digest != lock[paper_id]["output"]:
                raise DataValidationError(f"{path}: differs from the frozen corpus")
        papers[article_path] = {"paper_id": paper_id, "sha256": digest}
    return {
        "inputs_sha256": sha256(inputs.read_bytes()).hexdigest(),
        "gold_sha256": sha256(gold.read_bytes()).hexdigest(),
        "papers_lock_sha256": lock_digest,
        "papers": papers,
    }


def papers_lock_digest(root: Path) -> str:
    path = root / "data/papers/papers.lock"
    if not path.is_file():
        raise DataValidationError(f"{path}: missing frozen corpus manifest")
    return sha256(path.read_bytes()).hexdigest()


def validate_development_report(
    path: Path, configuration: JsonObject, version: JsonObject, data: JsonObject
) -> None:
    (report,) = read_records(path, jsonl=False)
    if report.data.get("split") != "development":
        raise DataValidationError(f"{path}: expected a development benchmark report")
    # The project JSON reader preserves non-integral numbers as Decimal.
    expected = json.loads(json.dumps(configuration), parse_float=Decimal)
    if report.data.get("configuration") != expected:
        raise DataValidationError(
            f"{path}: control configuration differs from development"
        )
    code = report.data.get("code")
    if (
        not isinstance(code, dict)
        or code.get("algorithm_sha256") != version["algorithm_sha256"]
    ):
        raise DataValidationError(f"{path}: control algorithm differs from development")
    previous_data = report.data.get("data")
    if (
        not isinstance(previous_data, dict)
        or previous_data.get("papers_lock_sha256") != data["papers_lock_sha256"]
    ):
        raise DataValidationError(
            f"{path}: frozen corpus manifest differs from development"
        )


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


def select_development_cohort(
    examples: list[PaperInput],
    gold: tuple[Record, ...],
    schemas: Schemas,
) -> tuple[list[PaperInput], dict[str, list[str]]]:
    """Validate selected Gold only, after inputs supplied the selected IDs."""
    selected_ids = {example.claim.instance_id for example in examples}
    validator = schemas.validator("annotation")
    selected = []
    for record in gold:
        if record.data.get("instance_id") not in selected_ids:
            continue
        try:
            validate_schema(validator, record.data, record.location)
        except DataValidationError as exc:
            raise DataValidationError(f"{record.location}: invalid_gold_schema") from None
        selected.append(record)
    records = tuple(selected)
    validate_instance_ids(records)
    evidence = {record.data["instance_id"]: record.data["supporting_eids"] for record in records}
    if missing := sorted(selected_ids - evidence.keys()):
        raise DataValidationError(f"missing final gold for development: {', '.join(missing)}")
    validate_final_gold(records)
    validate_references("annotation", records, bids_by_instance(examples))
    return examples, evidence


def warm_timing(searches: Mapping[str, JsonObject]) -> JsonObject:
    samples = [
        item["warm_seconds"]
        for item in searches.values()
        if item["warm_seconds"] is not None
    ]
    total = math.fsum(samples)
    return {
        "sample_count": len(samples),
        "total_seconds": total,
        "mean_seconds": total / len(samples) if samples else None,
        "unindexed_ids": [
            i for i, item in searches.items() if item["warm_seconds"] is None
        ],
    }


def benchmark_configuration(
    retriever: Retriever, examples: list[PaperInput], gold: dict[str, list[str]]
) -> JsonObject:
    """Fetch every cutoff separately and reuse the paper index between requests."""
    searches: dict[int, dict[str, JsonObject]] = {k: {} for k in CUTOFFS}
    groups: dict[str, dict[str, list[str]]] = defaultdict(dict)
    cold_indexes = []
    for example in examples:
        claim = example.claim
        groups[claim.paper_id][claim.instance_id] = gold[claim.instance_id]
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
            searches[k][claim.instance_id] = {
                "paper_id": claim.paper_id,
                "warm_seconds": duration if result.cache_hit else None,
                "ranking": [
                    {"rank": rank, "bid": candidate.block.bid, "score": candidate.score}
                    for rank, candidate in enumerate(result.candidates, 1)
                ],
            }

    by_cutoff = {}
    for k in CUTOFFS:
        lookup = searches[k]
        rankings = {
            i: tuple(item["bid"] for item in result["ranking"])
            for i, result in lookup.items()
        }
        scores = score_rankings(gold, rankings, k)
        for instance_id, metrics in scores["per_instance"].items():
            metrics.update(lookup[instance_id])
        per_paper = {}
        for paper_id, subset in groups.items():
            aggregate = score_rankings(subset, {i: rankings[i] for i in subset}, k)
            del aggregate["per_instance"]
            aggregate["warm_retrieval"] = warm_timing({i: lookup[i] for i in subset})
            per_paper[paper_id] = aggregate
        by_cutoff[str(k)] = {
            **scores,
            "per_paper": per_paper,
            "warm_retrieval": warm_timing(lookup),
        }
    return {
        "cold_indexing": {
            "sample_count": len(cold_indexes),
            "total_seconds": math.fsum(item["seconds"] for item in cold_indexes),
            "builds": cold_indexes,
        },
        "by_cutoff": by_cutoff,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("development", "control"), default="development"
    )
    parser.add_argument(
        "--development-report", type=Path, help="Lock control to these settings"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache-dir", type=Path, help="Local Hugging Face Hub cache")
    parser.add_argument(
        "--output", type=Path, help="Save JSON to this path instead of stdout"
    )
    args = parser.parse_args()
    if (args.split == "control") != (args.development_report is not None):
        parser.error("--development-report is required for control and only used there")

    loader = PaperLoader(ROOT)
    try:
        configs = configurations(args.device, args.cache_dir)
        configuration = configuration_snapshot(configs)
        version = code_version(ROOT)
        if args.split == "control":
            validate_development_report(
                args.development_report,
                configuration,
                version,
                {"papers_lock_sha256": papers_lock_digest(ROOT)},
            )
            examples = list(loader.load_inputs(args.inputs))
            gold = loader.schemas.read("annotation", args.gold)
            selected, evidence = select_cohort(examples, gold, args.split)
        else:
            examples = list(loader.load_inputs(args.inputs, split="development"))
            gold = parse_lines(args.gold.read_bytes(), args.gold, "invalid_gold_json")
            selected, evidence = select_development_cohort(
                examples, gold, loader.schemas
            )
        data = data_provenance(ROOT, args.inputs, args.gold, selected)
        report = {
            "split": args.split,
            "configuration": configuration,
            "code": version,
            "data": data,
            "paper_ids": sorted({example.paper.paper_id for example in selected}),
            "instance_ids": list(evidence),
            "results": {
                name: benchmark_configuration(Retriever(config), selected, evidence)
                for name, config in configs.items()
            },
        }
        serialized = json.dumps(report, indent=2, allow_nan=False)
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(serialized + "\n")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Retrieval evaluation failed: {exc}", file=sys.stderr)
        return 1

    if args.output is None:
        print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
