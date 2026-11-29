"""Score verdicts and evidence against independently reviewed final annotations."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src.evaluation import score_predictions, validate_final_gold  # noqa: E402
from src.paper_loader import PaperLoader, bids_by_instance  # noqa: E402
from src.validation import (  # noqa: E402
    DataValidationError,
    validate_references,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument(
        "--inputs", type=Path, help="Check evidence IDs and group by paper"
    )
    args = parser.parse_args()

    loader = PaperLoader(ROOT)
    try:
        gold = loader.schemas.read("annotation", args.gold)
        predictions = loader.schemas.read("prediction", args.pred)
        validate_final_gold(gold)
        papers = None
        if args.inputs is not None:
            examples = loader.load_inputs(args.inputs)
            bids = bids_by_instance(examples)
            validate_references("annotation", gold, bids)
            validate_references("prediction", predictions, bids)
            papers = {item.claim.instance_id: item.paper.paper_id for item in examples}
        report = score_predictions(gold, predictions, papers=papers)
    except DataValidationError as exc:
        print(f"Scoring failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
