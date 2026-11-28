"""Validate SciAudit data files and their cross-file references."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src.paper_loader import PaperLoader, bids_by_instance  # noqa: E402
from src.validation import (  # noqa: E402
    EVIDENCE_FIELDS,
    SCHEMA_FILES,
    DataValidationError,
    validate_paper_ids,
    validate_references,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=SCHEMA_FILES, required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument(
        "--inputs", type=Path, help="Input JSONL for resolving evidence IDs"
    )
    args = parser.parse_args()
    if args.kind in EVIDENCE_FIELDS and args.inputs is None:
        parser.error(f"--inputs is required for {args.kind} validation")
    if args.kind not in EVIDENCE_FIELDS and args.inputs is not None:
        parser.error(f"--inputs is not used for {args.kind} validation")

    loader = PaperLoader(ROOT)
    try:
        if args.kind == "input":
            count = len(loader.load_inputs(args.path))
        else:
            records = loader.schemas.read(args.kind, args.path)
            count = len(records)
            if args.kind == "paper":
                validate_paper_ids(records[0])
            else:
                examples = loader.load_inputs(args.inputs)
                validate_references(args.kind, records, bids_by_instance(examples))
    except DataValidationError as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1
    print(f"OK ({count} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
