"""Compare original and variant robustness runs of one frozen agent.

Usage:
    python scripts/robustness_report.py \
        --original-run logs/runs/baseline-<fingerprint> \
        --variant-run logs/runs/baseline-<fingerprint> \
        --gold data/submission/final_annotations.jsonl \
        [--original-run ... --variant-run ...  (one pair per repeat)] \
        [--manifest data/robustness/manifest.jsonl] \
        [--approvals data/robustness/approvals.jsonl] \
        [--submission-repeat N] [--out data/robustness/report.json]

Every repeat needs one --original-run and one --variant-run run directory
(the one holding run.json); repeats stay separate in the report.  Runs, their
inputs and every variant approval are re-verified against exact bytes before
any metric is computed.  Trusted originals are the frozen ``ORIGINAL_INPUTS``
constants; no flag can substitute for them.  Each run's recorded trust-root
digests must equal the originals, paper sources, manifest and approval files
this report verifies with, and the report records the gold file digest.
--submission-repeat explicitly designates the repeat
whose variant run is the submission copy; nothing is copied here.

Prints a readable table and writes the machine-readable JSON report to --out
(without it the JSON is printed after the table so the repository stays
clean).
"""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src.approval import (  # noqa: E402
    ORIGINAL_INPUTS,
    original_identities,
    read_approvals,
    read_manifest,
)
from src.evaluation import validate_final_gold  # noqa: E402
from src.robustness import write_json  # noqa: E402
from src.robustness_report import (  # noqa: E402
    RunOutcomes,
    build_robustness_report,
    read_run,
    trust_root_digests,
)
from src.routing import PAPER_SOURCES  # noqa: E402
from src.validation import DataValidationError, Schemas, validate_instance_ids  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="directory data paths are relative to"
    )
    parser.add_argument(
        "--original-run",
        type=Path,
        required=True,
        action="append",
        help="original run directory (run.json parent); one per repeat",
    )
    parser.add_argument(
        "--variant-run",
        type=Path,
        required=True,
        action="append",
        help="variant run directory; one per repeat, paired by order",
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/robustness/manifest.jsonl")
    )
    parser.add_argument(
        "--approvals", type=Path, default=Path("data/robustness/approvals.jsonl")
    )
    parser.add_argument(
        "--gold",
        type=Path,
        required=True,
        help="final annotations (method 'final', second reviewer)",
    )
    parser.add_argument(
        "--submission-repeat",
        type=int,
        default=None,
        help="explicitly designate the repeat whose variant run is the submission copy",
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def _counts(ratio: dict) -> str:
    return f'{ratio["numerator"]}/{ratio["denominator"]}'


def _percent(ratio: dict) -> str:
    return "n/a" if ratio["value"] is None else f'{ratio["value"]:.0%}'


def _mean(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _change(before: dict, after: dict) -> str:
    return f"{_percent(before)} -> {_percent(after)}"


def _reason(reason: str | None) -> str:
    return "" if reason is None else f" ({reason})"


def print_report(report: dict) -> None:
    header = (
        f'{"transformation":18} {"rep":>3} {"expected":>8} {"matched":>7}  '
        f'{"verdict unchanged":>17} {"exact set":>9} {"jaccard":>7}  '
        f'{"accuracy":>15} {"precision":>15} {"recall":>15}'
    )
    print(header)
    print("-" * len(header))
    for name, block in report["transformations"].items():
        for row in block["per_repeat"]:
            print(
                f'{name:18} {row["repeat"]:>3} {row["n_expected"]:>8} '
                f'{row["n_matched"]:>7}  '
                f'{_counts(row["verdict_unchanged"]):>17} '
                f'{_counts(row["exact_evidence_set_match"]):>9} '
                f'{_mean(row["mean_jaccard"]):>7}  '
                f'{_change(row["accuracy_before"], row["accuracy_after"]):>15} '
                f'{_change(row["evidence_precision_before"], row["evidence_precision_after"]):>15} '
                f'{_change(row["evidence_recall_before"], row["evidence_recall_after"]):>15}'
            )
        print()
    for name, block in report["transformations"].items():
        for row in block["per_repeat"]:
            for case in row["exclusions"]:
                print(
                    f'[{name}] repeat {row["repeat"]} excluded '
                    f'{case["source_instance_id"]} -> {case["variant_instance_id"]}: '
                    f'original {case["original"]["outcome"]}'
                    f'{_reason(case["original"]["failure_reason"])}; '
                    f'variant {case["variant"]["outcome"]}'
                    f'{_reason(case["variant"]["failure_reason"])}'
                )
    if report["gold"]["missing_sources"]:
        print("gold missing for: " + ", ".join(report["gold"]["missing_sources"]))
    print(
        f'{report["n_repeats"]} repeat(s), '
        f'algorithm {report["algorithm_fingerprint"][:12]}, '
        f'submission repeat: {report["submission_repeat"]}'
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if len(args.original_run) != len(args.variant_run):
        print(
            "error: each repeat needs exactly one --original-run and one --variant-run",
            file=sys.stderr,
        )
        return 2
    root = args.root.resolve()

    def resolve(path: Path) -> Path:
        return (path if path.is_absolute() else root / path).resolve()

    manifest_path = resolve(args.manifest)
    if not manifest_path.is_file():
        print(f"error: {manifest_path}: manifest file is missing", file=sys.stderr)
        return 1
    try:
        originals = original_identities(ORIGINAL_INPUTS)
        manifest = read_manifest(manifest_path)
        approvals_path = resolve(args.approvals)
        approvals = read_approvals(approvals_path)
        schemas = Schemas(ROOT / "schemas")
        gold_path = resolve(args.gold)
        gold_records = schemas.read("annotation", gold_path)
        validate_final_gold(gold_records)
        validate_instance_ids(gold_records)
        for record in gold_records:
            if record.data["instance_id"] not in originals:
                raise DataValidationError(f"{record.location}: unknown original instance_id")
        source_ids = {row["source_instance_id"] for row in manifest.values()}
        gold = tuple(record for record in gold_records if record.data["instance_id"] in source_ids)
        roots = trust_root_digests(
            {
                "originals": ORIGINAL_INPUTS,
                "paper_sources": tuple(root / name for name in PAPER_SOURCES),
                "manifest": (manifest_path,),
                "approvals": (approvals_path,),
            }
        )

        def load(directory: Path) -> RunOutcomes:
            return read_run(
                resolve(directory),
                root=root,
                originals=originals,
                manifest=manifest,
                approvals=approvals,
                trust_roots=roots,
                schemas=schemas,
            )

        repeats = [
            (load(original), load(variant))
            for original, variant in zip(args.original_run, args.variant_run)
        ]
        report = build_robustness_report(
            repeats,
            manifest=manifest,
            gold=gold,
            gold_sha256=sha256(gold_path.read_bytes()).hexdigest(),
            submission_repeat=args.submission_repeat,
        )
    except (DataValidationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print_report(report)
    if args.out is not None:
        out = resolve(args.out)
        write_json(out, report)
        print(f"wrote {out}")
    else:
        print("JSON report:")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
