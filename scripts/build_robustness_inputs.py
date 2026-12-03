"""Build robustness variant inputs and the unchanged teacher manifest.

Usage:
    python scripts/build_robustness_inputs.py \
        --inputs data/submission/inputs.jsonl \
        --paraphrases paraphrases.jsonl \
        --format-map particle_transformer=data/robustness/papers/particle_transformer_format.json \
        --out-dir data/robustness

Every paraphrased source gets a human-written ``claim_paraphrase`` and an
``article_format`` copy produced by ``make_format_variant.py``.  Sources
without a paraphrase are skipped and get neither variant, even when their
paper has a format mapping.  A paraphrase without a format mapping is an
incomplete pair and is rejected, and at least eight source claims are required
(``--allow-fewer`` exists for examples/tests).

The manifest is written unconfirmed.  Generation never writes an approval and
never sets ``semantic_equivalence_checked``; an independent reviewer must edit
that flag and add a separate digest-bound approval record.

Review every paraphrase for: methods and models, datasets, numbers, metrics,
conditions, direction of comparison, quantifiers, scope and strength of claim.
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
    PARAPHRASE_REVIEW_CRITERIA,
    FormatPaper,
    RobustnessError,
    build_variants,
    load_paper_data,
    paper_data,
    read_jsonl,
    write_jsonl,
)
from src.validation import DataValidationError, Schemas  # noqa: E402


def _resolve(root: Path, path: Path) -> Path:
    candidate = path if path.is_absolute() else root / path
    return candidate.resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="directory data paths are relative to"
    )
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument(
        "--paraphrases",
        type=Path,
        required=True,
        help='JSONL: {"source_instance_id", "paraphrase"}',
    )
    parser.add_argument(
        "--format-map",
        action="append",
        nargs="+",
        default=[],
        metavar="PAPER_ID=PATH",
        help="paper id -> neutral-format variant JSON; repeatable",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/robustness"),
        help="destination for inputs.jsonl and manifest.jsonl",
    )
    parser.add_argument(
        "--allow-fewer",
        action="store_true",
        help="accept fewer than 8 source instances (examples/tests only)",
    )
    return parser.parse_args(argv)


def parse_format_map(entries: list[str]) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for entry in entries:
        paper_id, separator, raw_path = entry.partition("=")
        if not separator or not paper_id.strip() or not raw_path.strip():
            raise RobustnessError(f"--format-map expects PAPER_ID=PATH, got {entry!r}")
        paper_id = paper_id.strip()
        if paper_id in mapping:
            raise RobustnessError(f"--format-map: duplicate paper id {paper_id!r}")
        mapping[paper_id] = Path(raw_path.strip())
    return mapping


def resolve_original_papers(
    records: list[dict], paper_ids: set[str], loader: PaperLoader
) -> dict[str, dict]:
    """Load each requested source paper once, refusing ambiguous article paths."""
    paths: dict[str, set[str]] = {}
    for row in records:
        paper_id = row.get("paper_id")
        article_path = row.get("article_path")
        if isinstance(paper_id, str) and isinstance(article_path, str):
            paths.setdefault(paper_id, set()).add(article_path)
    originals: dict[str, dict] = {}
    for paper_id in sorted(paper_ids):
        candidates = paths.get(paper_id, set())
        if not candidates:
            continue
        if len(candidates) > 1:
            raise RobustnessError(
                f"paper {paper_id!r} has several article_path values: "
                f"{sorted(candidates)}; cannot pick the original for equivalence"
            )
        paper = loader.load_paper(next(iter(candidates)))
        if paper.paper_id != paper_id:
            raise RobustnessError(
                f"paper {paper_id!r}: article_path names {paper.paper_id!r}"
            )
        originals[paper_id] = paper_data(paper)
    return originals


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    inputs_path = _resolve(root, args.inputs)
    paraphrases_path = _resolve(root, args.paraphrases)
    out_dir = _resolve(root, args.out_dir)
    entries = [entry for group in args.format_map for entry in group]
    format_paths = parse_format_map(entries)
    inputs_out = out_dir / "inputs.jsonl"
    manifest_out = out_dir / "manifest.jsonl"
    try:
        if not out_dir.is_relative_to(root):
            raise RobustnessError(f"{out_dir}: output is outside {root}")
        if inputs_out.resolve() in {inputs_path, paraphrases_path}:
            raise RobustnessError("--out-dir would overwrite an input file")
        for path in (inputs_out, manifest_out):
            if path.exists() and path.stat().st_size:
                raise RobustnessError(f"{path}: output exists")
        approvals_out = out_dir / "approvals.jsonl"
        if approvals_out.exists():
            raise RobustnessError(f"{approvals_out}: refusing to overwrite an approval file")

        records = Schemas(ROOT / "schemas").read("input", inputs_path)
        rows = [record.data for record in records]
        paraphrase_rows = read_jsonl(paraphrases_path)
        paraphrase_sources = {
            row.get("source_instance_id")
            for row in paraphrase_rows
            if isinstance(row, dict)
        }
        selected_papers = {
            row["paper_id"]
            for row in rows
            if isinstance(row.get("paper_id"), str)
            and row.get("instance_id") in paraphrase_sources
        }
        loader = PaperLoader(root, Schemas(ROOT / "schemas"))
        used = set(format_paths) & selected_papers
        originals = resolve_original_papers(rows, used, loader)
        format_papers = {
            paper_id: FormatPaper(
                path=format_paths[paper_id].as_posix(),
                paper=load_paper_data(loader, _resolve(root, format_paths[paper_id])),
            )
            for paper_id in sorted(used)
        }
        variant_inputs, manifest = build_variants(
            rows,
            paraphrase_rows,
            format_papers,
            originals,
            allow_fewer=args.allow_fewer,
        )
        write_jsonl(manifest_out, manifest, replace_empty=True)
        write_jsonl(inputs_out, variant_inputs, replace_empty=True)
    except (DataValidationError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"{len(variant_inputs)} variant inputs, {len(manifest)} manifest entries "
        f"-> {out_dir}"
    )
    print(
        "Review each paraphrase for: "
        + ", ".join(PARAPHRASE_REVIEW_CRITERIA)
        + ". Manifest is unconfirmed; no approval was written."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
