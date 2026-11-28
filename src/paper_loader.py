"""Load typed claims and their corresponding full-text papers."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from .validation import (
    DataValidationError,
    Schemas,
    validate_instance_ids,
    validate_paper_ids,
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

    def load_inputs(self, path: Path) -> tuple[PaperInput, ...]:
        """Load a JSONL dataset and resolve every article before returning it."""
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
