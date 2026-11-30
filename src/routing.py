"""Split routing for claim inputs and paper roles.

Rows are routed by ``paper_id`` before schema validation, path resolution or
article access. Excluded rows are never validated or opened, including when
their article is absent. Diagnostics for excluded or unroutable rows contain a
location and a stable code only, never a field value.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from pathlib import Path

from .run_files import fingerprint
from .validation import (
    DataValidationError,
    Record,
    parse_json_object,
    read_records,
)

SPLITS = ("synthetic", "development", "control", "all")
ROLES = ("development", "control")
PAPER_SOURCES = ("data/submission/paper_sources.jsonl", "data/examples/paper_sources.jsonl")


class RoutingError(DataValidationError):
    """A routing failure whose message contains only a location and code."""

    def __init__(self, location: str | Path, code: str) -> None:
        self.location, self.code = str(location), code
        super().__init__(f"{self.location}: {code}")


def _source_roles(path: Path, *, default: str | None) -> dict[str, str]:
    roles: dict[str, str] = {}
    if not path.is_file():
        return roles
    records = read_records(path, jsonl=True)
    for record in records:
        data = record.data
        paper_id = data.get("paper_id")
        role = data.get("role", default)
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise RoutingError(record.location, "invalid_paper_role")
        if role not in ROLES:
            raise RoutingError(record.location, "invalid_paper_role")
        if paper_id in roles and roles[paper_id] != role:
            raise RoutingError(record.location, "ambiguous_paper_role")
        roles[paper_id] = role
    return roles


def load_paper_roles(
    root: Path, sources: Iterable[Path] | None = None
) -> dict[str, str]:
    """Load paper roles from frozen metadata, then from development examples.

    The submission source carries explicit roles. The example source has no
    role field and is treated as development-only.
    """
    if sources is None:
        sources = tuple(root / name for name in PAPER_SOURCES)
    roles: dict[str, str] = {}
    for index, path in enumerate(sources):
        loaded = _source_roles(path, default=None if index == 0 else "development")
        for paper_id, role in loaded.items():
            if paper_id in roles and roles[paper_id] != role:
                raise RoutingError(path, "ambiguous_paper_role")
            roles[paper_id] = role
    return roles


def _records(raw: bytes, path: Path) -> tuple[Record, ...]:
    if not raw:
        return ()
    records = []
    for line, value in enumerate(raw.removesuffix(b"\n").split(b"\n"), 1):
        location = f"{path}:{line}"
        try:
            records.append(parse_json_object(value.decode("utf-8"), location=location))
        except (DataValidationError, UnicodeDecodeError):
            raise RoutingError(location, "invalid_input_json") from None
    return tuple(records)


def route_records(
    raw: bytes,
    path: Path,
    *,
    roles: Mapping[str, str],
    split: str,
) -> tuple[Record, ...]:
    """Return the selected records, routing on an unvalidated ``paper_id``."""
    if split not in SPLITS or split == "synthetic":
        raise RoutingError(path, "unsupported_split")
    selected = []
    for record in _records(raw, path):
        paper_id = record.data.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise RoutingError(record.location, "unroutable_input")
        role = roles.get(paper_id)
        if role is None:
            raise RoutingError(record.location, "unknown_paper")
        if role not in ROLES:
            raise RoutingError(record.location, "ambiguous_paper_role")
        if split == "all" or role == split:
            selected.append(record)
    return tuple(selected)


def synthetic_roles(raw: bytes, path: Path) -> dict[str, str]:
    """Give every synthetic fixture paper a development role for routing."""
    roles = {}
    for record in _records(raw, path):
        paper_id = record.data.get("paper_id")
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise RoutingError(record.location, "unroutable_input")
        if not paper_id.startswith("SYNTH_"):
            raise RoutingError(record.location, "unknown_paper")
        roles[paper_id] = "development"
    return roles


def detect_synthetic(
    raw: bytes,
    path: Path,
    roles: Mapping[str, str],
    originals: Mapping[str, str],
) -> bool:
    """Recognize a fixture whose whole records equal the frozen originals."""
    try:
        records = _records(raw, path)
    except DataValidationError:
        return False
    return bool(records) and all(
        isinstance(record.data.get("instance_id"), str)
        and isinstance(record.data.get("paper_id"), str)
        and record.data["paper_id"].startswith("SYNTH_")
        and roles.get(record.data["paper_id"]) != "control"
        and originals.get(record.data["instance_id"]) == fingerprint(record.data)
        for record in records
    )


def verify_article_path(paper_id: str, article_path: str, location: str) -> None:
    """Reject a selected path that does not name its routed paper.

    Robustness Variants use a new file stem and therefore need a separate
    digest-bound approval before this check is bypassed.
    """
    try:
        path = PurePosixPath(article_path)
    except TypeError:
        raise RoutingError(location, "invalid_selected_path") from None
    if not article_path or path.is_absolute() or path.anchor:
        raise RoutingError(location, "invalid_selected_path")
    if path.suffix != ".json" or path.stem != paper_id:
        raise RoutingError(location, "invalid_selected_path")
