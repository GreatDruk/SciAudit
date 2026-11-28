"""Read strict JSON and validate SciAudit records and references."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

JsonObject = dict[str, Any]


class DataValidationError(ValueError):
    """A data file failed to load or violated a project constraint."""


@dataclass(frozen=True)
class Record:
    location: str
    data: JsonObject


def _unique_object(pairs: list[tuple[str, Any]]) -> JsonObject:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _finite_number(literal: str) -> int | Decimal:
    if not math.isfinite(float(literal)):
        raise ValueError(f"non-finite JSON number {literal!r}")
    try:
        value = Decimal(literal)
    except InvalidOperation as exc:
        raise ValueError(f"unsupported JSON number {literal!r}") from exc
    # Keep exact schema bounds and let the standard validator recognize 1.0
    # as the mathematical integer 1.
    return int(value) if value == value.to_integral_value() else value


def _read_object(text: str, path: Path, line: int) -> Record:
    location = f"{path}:{line}"
    try:
        data = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_finite_number,
            parse_float=_finite_number,
        )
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
