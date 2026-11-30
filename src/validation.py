"""Read strict JSON and validate SciAudit records and references."""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

JsonObject = dict[str, Any]

SCHEMA_FILES = {
    "paper": "paper",
    "input": "claim_input",
    "prediction": "prediction",
    "annotation": "student_annotation",
    "review": "review",
}
EVIDENCE_FIELDS = {
    "prediction": "predicted_eids",
    "annotation": "supporting_eids",
    "review": "suggested_eids",
}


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


def parse_json_object(text: str, *, location: str) -> Record:
    """Parse a strict JSON object and retain its location for validation."""
    return _parse_json_object(text, location)


def _parse_json_object(text: str, source: str, *, line: int | None = None) -> Record:
    location = source if line is None else f"{source}:{line}"
    try:
        data = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_finite_number,
            parse_float=_finite_number,
        )
    except json.JSONDecodeError as exc:
        error_line = exc.lineno if line is None else line + exc.lineno - 1
        raise DataValidationError(
            f"{source}:{error_line}:{exc.colno}: invalid JSON: {exc.msg}"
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
        return (_parse_json_object(text, str(path), line=1),)
    if not text:
        return ()
    # Split only at LF. Other Unicode line separators can be part of a JSON
    # string, and a final LF terminates a record without adding an empty one.
    return tuple(
        _parse_json_object(value, str(path), line=line)
        for line, value in enumerate(text.removesuffix("\n").split("\n"), 1)
    )


def validate_schema(
    validator: Draft202012Validator, data: JsonObject, location: str
) -> None:
    try:
        validator.validate(data)
    except ValidationError as exc:
        raise DataValidationError(
            f"{location}: {exc.json_path}: {exc.message}"
        ) from exc


class Schemas:
    """Apply the teacher's schemas to the records in a single file."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._validators: dict[str, Draft202012Validator] = {}

    def validator(self, kind: str) -> Draft202012Validator:
        if kind not in self._validators:
            name = SCHEMA_FILES[kind]
            (schema,) = read_records(
                self.directory / f"{name}.schema.json", jsonl=False
            )
            self._validators[kind] = Draft202012Validator(schema.data)
        return self._validators[kind]

    def read(self, kind: str, path: Path) -> tuple[Record, ...]:
        validator = self.validator(kind)
        records = read_records(path, jsonl=kind != "paper")
        for record in records:
            validate_schema(validator, record.data, record.location)
        return records


def _validate_unique_ids(field: str, ids: Iterable[tuple[str, str]]) -> None:
    seen: dict[str, str] = {}
    for identifier, location in ids:
        if identifier in seen:
            raise DataValidationError(
                f"{location}: duplicate {field} {identifier!r}; first at {seen[identifier]}"
            )
        seen[identifier] = location


def validate_paper_ids(record: Record) -> None:
    _validate_unique_ids(
        "bid",
        (
            (block["bid"], f"{record.location} $.blocks[{i}].bid")
            for i, block in enumerate(record.data["blocks"])
        ),
    )


def validate_instance_ids(records: Iterable[Record]) -> None:
    _validate_unique_ids(
        "instance_id",
        ((record.data["instance_id"], record.location) for record in records),
    )


def validate_references(
    kind: str,
    records: Collection[Record],
    bids_by_instance: Mapping[str, Collection[str]],
) -> None:
    """Check IDs and evidence for schema-valid predictions, annotations or reviews."""
    validate_instance_ids(records)
    field = EVIDENCE_FIELDS[kind]
    for record in records:
        instance_id = record.data["instance_id"]
        if instance_id not in bids_by_instance:
            raise DataValidationError(
                f"{record.location}: unknown instance_id {instance_id!r} in inputs"
            )
        cited = record.data.get(field, [])
        allowed = bids_by_instance[instance_id]
        unknown = [bid for bid in cited if bid not in allowed]
        if unknown:
            raise DataValidationError(
                f"{record.location}: {field} contains unknown bid(s) for "
                f"{instance_id!r}: {', '.join(unknown)}"
            )
        if kind != "review" and record.data["verdict"] != "insufficient" and not cited:
            raise DataValidationError(
                f"{record.location}: {record.data['verdict']!r} requires non-empty {field}"
            )
