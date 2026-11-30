"""Write a deterministic neutral-formatting copy of one paper JSON.

Usage:
    python scripts/make_format_variant.py \
        --paper data/papers/particle_transformer.json \
        --out data/robustness/papers/particle_transformer_format.json

Paths are resolved under --root (the project root by default).  Only prose
whitespace changes; bids, block order, metadata, numbers, formulas and table
text stay byte-identical.  A word-final hyphen at a line break and CJK text
are refused with an explicit code rather than reflowed by guesswork.  The
source file is never modified and an existing destination is never overwritten.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src.paper_loader import PaperLoader  # noqa: E402
from src.robustness import (  # noqa: E402
    RobustnessError,
    check_equivalence,
    format_paper,
    load_paper_data,
    write_json,
)
from src.validation import DataValidationError, Schemas  # noqa: E402


def _resolve(root: Path, path: Path) -> Path:
    candidate = path if path.is_absolute() else root / path
    return candidate.resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="directory article paths are relative to"
    )
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    paper_path = _resolve(root, args.paper)
    out_path = _resolve(root, args.out)
    try:
        if not out_path.is_relative_to(root):
            raise RobustnessError(f"{out_path}: output is outside {root}")
        if out_path == paper_path:
            raise RobustnessError("--out must not overwrite --paper")
        if out_path.exists():
            raise RobustnessError(f"{out_path}: output exists")
        loader = PaperLoader(root, Schemas(ROOT / "schemas"))
        paper = load_paper_data(loader, paper_path)
        variant = format_paper(paper, seed=args.seed)
        problems = check_equivalence(paper, variant)
        if problems:
            raise RobustnessError("equivalence check failed: " + "; ".join(problems[:5]))
        changed = sum(
            1
            for before, after in zip(paper["blocks"], variant["blocks"])
            if before["text"] != after["text"]
        )
        if not changed:
            raise RobustnessError(
                f"{paper['paper_id']}: no_prose_whitespace_changed: "
                "the paper has no safe inter-letter space"
            )
        write_json(out_path, variant)
    except (DataValidationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"{paper['paper_id']}: {changed}/{len(variant['blocks'])} blocks "
        f"reflowed -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
