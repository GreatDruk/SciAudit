"""Validate and store local human annotations without invoking retrieval."""

from __future__ import annotations

import json
import os
from collections.abc import Collection, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile

from .paper_loader import PaperLoader, bids_by_instance
from .validation import DataValidationError, Record
from .validation import validate_references


def json_data(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, default=float).encode(
        "utf-8"
    )


def jsonl_data(records: Collection[Record]) -> bytes:
    return b"".join(json_data(record.data) + b"\n" for record in records)


def write_new(path: Path, data: bytes) -> None:
    """Publish a complete record without replacing any existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=".annotation-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.link(temporary, path)
    except FileExistsError as exc:
        raise DataValidationError(f"{path.name}: already exists") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def merge_annotations(
    loader: PaperLoader, inputs: Path, kind: str, files: Sequence[Path], output: Path
) -> int:
    """Validate all inputs and reject duplicate claims before creating an export."""
    examples = loader.load_inputs(inputs)
    records = tuple(
        record for path in files for record in loader.schemas.read(kind, path)
    )
    if not records:
        raise DataValidationError("no finished records to merge")
    validate_references(kind, records, bids_by_instance(examples))
    if kind == "annotation" and len({r.data["method"] for r in records}) != 1:
        raise DataValidationError("merge one annotation method at a time")
    order = {example.claim.instance_id: i for i, example in enumerate(examples)}
    write_new(
        output,
        jsonl_data(sorted(records, key=lambda row: order[row.data["instance_id"]])),
    )
    return len(records)
