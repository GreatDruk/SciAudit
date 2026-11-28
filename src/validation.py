"""Read strict JSON and validate SciAudit records and references."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

JsonObject = dict[str, Any]


class DataValidationError(ValueError):
    """A data file failed to load or violated a project constraint."""


@dataclass(frozen=True)
class Record:
    location: str
    data: JsonObject


def _read_object(text: str, path: Path, line: int) -> Record:
    location = f"{path}:{line}"
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DataValidationError(
            f"{path}:{line + exc.lineno - 1}:{exc.colno}: invalid JSON: {exc.msg}"
        ) from exc
    except (ValueError, RecursionError) as exc:
        raise DataValidationError(f"{location}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise DataValidationError(f"{location}: expected a JSON object")
    return Record(location, data)


def read_records(path: Path, *, jsonl: bool) -> tuple[Record, ...]:
    """Read one JSON document or a JSONL dataset without dropping records."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DataValidationError(f"{path}: cannot read file: {exc.strerror}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        line = raw.count(b"\n", 0, exc.start) + 1
        raise DataValidationError(
            f"{path}:{line}: invalid UTF-8: {exc.reason}"
        ) from exc

    if not jsonl:
        return (_read_object(text, path, 1),)
    if not text:
        return ()
    # Split only at LF. Other Unicode line separators can be part of a JSON
    # string, and a final LF terminates a record without adding an empty one.
    return tuple(
        _read_object(value, path, line)
        for line, value in enumerate(text.removesuffix("\n").split("\n"), 1)
    )
