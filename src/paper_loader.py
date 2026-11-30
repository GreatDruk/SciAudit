"""Load typed claims and their corresponding full-text papers."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from . import routing
from .validation import (
    DataValidationError,
    Record,
    Schemas,
    parse_json_object,
    validate_instance_ids,
    validate_paper_ids,
    validate_schema,
)


@dataclass(frozen=True)
class Block:
    bid: str
    kind: str
    text: str
    section: str | None = None
    page: int | str | None = None
    label: str | None = None


@dataclass(frozen=True)
class PaperSource:
    url: str | None = None
    doi: str | None = None
    authors: tuple[str, ...] | None = None
    year: int | None = None


@dataclass(frozen=True)
class Paper:
    paper_id: str
    title: str
    blocks: tuple[Block, ...]
    source: PaperSource | None = None
    blocks_by_bid: Mapping[str, Block] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        index = {block.bid: block for block in self.blocks}
        object.__setattr__(self, "blocks_by_bid", MappingProxyType(index))

    def get_block(self, bid: str) -> Block:
        return self.blocks_by_bid[bid]


@dataclass(frozen=True)
class Claim:
    instance_id: str
    paper_id: str
    article_path: str
    text: str
    claim_type: str | None = None
    source_location: str | None = None
    scope: str | None = None


@dataclass(frozen=True)
class PaperInput:
    claim: Claim
    paper: Paper


class PaperLoader:
    def __init__(self, root: Path, schemas: Schemas | None = None) -> None:
        self.root = root.resolve()
        self.schemas = (
            schemas if schemas is not None else Schemas(self.root / "schemas")
        )
        self._papers: dict[Path, Paper] = {}
        self._paper_digests: dict[Path, str] = {}

    def _resolve_article_path(self, article_path: str | Path) -> Path:
        path = Path(article_path)
        if path.anchor and not path.is_absolute():
            raise DataValidationError(
                f"invalid article_path {str(article_path)!r}: ambiguous root"
            )
        if os.name == "nt" and any(
            Path(part).is_reserved() or ":" in part
            for part in path.parts
            if part != path.anchor
        ):
            raise DataValidationError(
                f"invalid article_path {str(article_path)!r}: reserved path"
            )
        candidate = self.root / path
        try:
            # Reject absolute paths outside the root before resolving any
            # filesystem links, including network paths on Windows.
            if Path(os.path.abspath(candidate)).is_relative_to(self.root):
                resolved = candidate.resolve()
                if resolved.is_relative_to(self.root):
                    return resolved
        except (OSError, RuntimeError, ValueError) as exc:
            raise DataValidationError(
                f"cannot resolve article_path {str(article_path)!r}: {exc}"
            ) from exc
        raise DataValidationError(
            f"article_path {str(article_path)!r} is outside {self.root}"
        )

    def load_paper(self, article_path: str | Path) -> Paper:
        """Load a paper inside the project, caching successful loads by resolved path."""
        path = self._resolve_article_path(article_path)
        if path not in self._papers:
            (record,) = self.schemas.read("paper", path)
            validate_paper_ids(record)
            data = record.data
            source = None
            if "source" in data:
                metadata = dict(data["source"])
                if "authors" in metadata:
                    metadata["authors"] = tuple(metadata["authors"])
                source = PaperSource(**metadata)
            self._papers[path] = Paper(
                data["paper_id"],
                data["title"],
                tuple(Block(**block) for block in data["blocks"]),
                source,
            )
        return self._papers[path]

    def load_paper_for(self, claim: Claim) -> Paper:
        """Resolve a claim's article and check that the IDs agree."""
        paper = self.load_paper(claim.article_path)
        if claim.paper_id != paper.paper_id:
            raise DataValidationError(
                f"paper_id {claim.paper_id!r} does not match {paper.paper_id!r} "
                f"in article_path {claim.article_path!r}"
            )
        return paper

    def _load_routed_paper(self, claim: Claim, expected_sha256: str | None) -> Paper:
        path = self._resolve_article_path(claim.article_path)
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise DataValidationError(f"{path}: cannot read file: {exc.strerror}") from exc
        digest = sha256(raw).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise DataValidationError(f"{path}: paper does not match its approval")
        if self._paper_digests.get(path) != digest:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                raise DataValidationError(f"{path}: paper is not valid UTF-8") from None
            record = parse_json_object(text, location=str(path))
            validate_schema(self.schemas.validator("paper"), record.data, record.location)
            validate_paper_ids(record)
            data = record.data
            source = None
            if "source" in data:
                metadata = dict(data["source"])
                if "authors" in metadata:
                    metadata["authors"] = tuple(metadata["authors"])
                source = PaperSource(**metadata)
            self._papers[path] = Paper(
                data["paper_id"],
                data["title"],
                tuple(Block(**block) for block in data["blocks"]),
                source,
            )
            self._paper_digests[path] = digest
        paper = self._papers[path]
        if claim.paper_id != paper.paper_id:
            raise DataValidationError(
                f"paper_id {claim.paper_id!r} does not match {paper.paper_id!r} "
                f"in article_path {claim.article_path!r}"
            )
        return paper

    def load_inputs(
        self,
        path: Path,
        *,
        split: str | None = None,
        roles: Mapping[str, str] | None = None,
        snapshot: bytes | None = None,
        verify: Callable[[Record, Claim], str | None] | None = None,
    ) -> tuple[PaperInput, ...]:
        """Load a JSONL dataset and resolve every article before returning it.

        With ``split`` unset the historical eager loader runs unchanged. With a
        split, rows are routed by ``paper_id`` first, so excluded rows are never
        validated, path-resolved or opened. ``verify`` performs the trusted
        Variant check and returns an approved Paper digest when one applies.
        """
        if split is None:
            return self._load_eager(path)
        raw = path.read_bytes() if snapshot is None else snapshot
        roles = routing.load_paper_roles(self.root) if roles is None else roles
        records = routing.route_records(raw, path, roles=roles, split=split)
        if not records:
            raise routing.RoutingError(path, "empty_selection")
        validator = self.schemas.validator("input")
        examples = []
        for record in records:
            try:
                validate_schema(validator, record.data, record.location)
            except DataValidationError:
                raise routing.RoutingError(record.location, "invalid_input_schema") from None
            data = record.data
            if not data["instance_id"].strip():
                raise routing.RoutingError(record.location, "blank_instance_id")
            claim = Claim(data["instance_id"], data["paper_id"], data["article_path"], **data["claim"])
            expected = None if verify is None else verify(record, claim)
            if expected is None:
                routing.verify_article_path(claim.paper_id, claim.article_path, record.location)
            examples.append((record, claim, expected))
        try:
            validate_instance_ids(record for record, _, _ in examples)
        except DataValidationError as exc:
            raise routing.RoutingError(exc.args[0].split(": duplicate")[0], "duplicate_instance_id") from None
        loaded = []
        for record, claim, expected in examples:
            try:
                paper = (
                    self.load_paper_for(claim)
                    if expected is None
                    else self._load_routed_paper(claim, expected)
                )
            except DataValidationError as exc:
                raise DataValidationError(f"{record.location}: {exc}") from exc
            loaded.append(PaperInput(claim, paper))
        return tuple(loaded)

    def _load_eager(self, path: Path) -> tuple[PaperInput, ...]:
        records = self.schemas.read("input", path)
        validate_instance_ids(records)
        examples = []
        for record in records:
            data = record.data
            claim = Claim(
                data["instance_id"],
                data["paper_id"],
                data["article_path"],
                **data["claim"],
            )
            try:
                paper = self.load_paper_for(claim)
            except DataValidationError as exc:
                raise DataValidationError(f"{record.location}: {exc}") from exc
            examples.append(PaperInput(claim, paper))
        return tuple(examples)


def bids_by_instance(examples: Iterable[PaperInput]) -> dict[str, Mapping[str, Block]]:
    """Index evidence by input instance and its own paper version."""
    return {
        example.claim.instance_id: example.paper.blocks_by_bid for example in examples
    }
