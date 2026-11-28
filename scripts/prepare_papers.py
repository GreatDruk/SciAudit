"""Download, build, and check the pinned SciAudit paper corpus."""

from __future__ import annotations

import argparse
import sys
import tarfile
from pathlib import Path
from zlib import error as ZlibError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.prep.pipeline import Preparation, operation_lock  # noqa: E402
from src.prep.sources import PAPERS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "download": "cache the exact arXiv revisions and verify their licenses",
        "build": "prepare and validate paper JSON using the local cache",
        "freeze": "lock the reviewed source and output checksums",
        "check": "verify the checksums of frozen papers",
    }
    for command, description in descriptions.items():
        child = commands.add_parser(command, help=description)
        child.add_argument(
            "--paper", nargs="+", choices=[paper.paper_id for paper in PAPERS]
        )
    args = parser.parse_args()
    papers = tuple(p for p in PAPERS if not args.paper or p.paper_id in args.paper)
    preparation = Preparation(ROOT)
    try:
        with operation_lock(preparation.raw):
            if args.command == "check":
                preparation.check(papers, explicit=bool(args.paper))
            else:
                getattr(preparation, args.command)(papers)
    except (
        ValueError,
        OSError,
        RuntimeError,
        tarfile.TarError,
        EOFError,
        ZlibError,
    ) as exc:
        print(f"Preparation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
