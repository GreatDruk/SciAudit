"""Summarize human edits to one raw prediction set."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src.evaluation import compare_corrections  # noqa: E402
from src.paper_loader import PaperLoader, bids_by_instance  # noqa: E402
from src.validation import DataValidationError, validate_references  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument(
        "--inputs", type=Path, help="Validate evidence IDs against their papers"
    )
    args = parser.parse_args()
    loader = PaperLoader(ROOT)
    try:
        raw = loader.schemas.read("prediction", args.raw)
        corrected = loader.schemas.read("annotation", args.corrected)
        if args.inputs is not None:
            bids = bids_by_instance(loader.load_inputs(args.inputs))
            validate_references("prediction", raw, bids)
            validate_references("annotation", corrected, bids)
        report = compare_corrections(raw, corrected)
    except DataValidationError as exc:
        print(f"Comparison failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
