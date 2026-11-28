"""Build, validate, and protect the paper corpus."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from .coverage import coverage, number_issues
from .latex_blocks import Block, parse_latex_paper
from .lexical import tokens
from .pdf_pages import PageIndex, PageMatch, assign_pages
from .sources import (
    PAPERS,
    ArxivClient,
    Paper,
    PreparationError,
    SourceBundle,
    cached_source,
    download_source,
    json_bytes,
    sha256,
    unpack_source,
    write_atomic,
)


@dataclass(frozen=True)
class Preparation:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def lock(self) -> Path:
        return self.root / "data" / "papers" / "papers.lock"

    def output(self, paper: Paper) -> Path:
        return self.lock.parent / f"{paper.paper_id}.json"

    def download(self, papers: tuple[Paper, ...]) -> None:
        client = ArxivClient()
        records = {}
        for paper in papers:
            source = download_source(self.raw, paper, client)
            records[paper.paper_id] = source.metadata
            print(
                f"{paper.paper_id}: verified source cache for {source.metadata['version']}"
            )
        self._write_sources(records)

    def _write_sources(self, records: dict[str, dict]) -> None:
        sources = self.root / "data" / "submission" / "paper_sources.jsonl"
        previous = {}
        if sources.is_file():
            for line in sources.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    value = json.loads(line)
                    previous[value["paper_id"]] = value
        previous.update(records)
        lines = [
            json.dumps(previous[paper.paper_id], ensure_ascii=False)
            for paper in PAPERS
            if paper.paper_id in previous
        ]
        write_atomic(sources, ("\n".join(lines) + "\n").encode("utf-8"))

    def build(self, papers: tuple[Paper, ...]) -> None:
        lock = self._read_lock()
        for paper in papers:
            source = cached_source(self.raw, paper)
            frozen = lock.get(paper.paper_id)
            self._protect(paper, frozen, source, allow_missing=True)
            with TemporaryDirectory(dir=self.raw, prefix=".build-") as temp:
                directory = Path(temp)
                unpack_source(
                    (source.path / "source.tar.gz").read_bytes(),
                    directory,
                    paper.main_tex,
                )
                parsed = parse_latex_paper(directory, paper.main_tex)
            if tokens(parsed.title) != tokens(source.metadata["title"]):
                raise PreparationError(
                    f"{paper.paper_id}: TeX title differs from arXiv metadata"
                )
            index = PageIndex.from_pdf(source.path / "paper.pdf")
            matches = assign_pages(parsed.blocks, index)
            entries = [
                block_record(i, block, match)
                for i, (block, match) in enumerate(
                    zip(parsed.blocks, matches, strict=True), 1
                )
            ]
            document = {
                "paper_id": paper.paper_id,
                "title": source.metadata["title"],
                "blocks": entries,
            }
            self._validate_paper(paper, document)
            data = json_bytes(document)
            digest = sha256(data)
            if frozen is not None and digest != frozen["output"]:
                raise PreparationError(
                    f"{paper.paper_id}: build would change frozen blocks or bid"
                )
            summary = make_report(
                paper,
                parsed.blocks,
                matches,
                index,
                parsed.warnings,
                source,
                digest,
            )
            report_path = self.root / "logs" / "prep" / f"{paper.paper_id}_report.json"
            write_atomic(report_path, json_bytes(summary))
            output = self.output(paper)
            if frozen is None or not output.exists():
                write_atomic(output, data)
            print(
                f"{paper.paper_id}: {len(entries)} blocks, "
                f"{summary['pdf_line_coverage']['coverage']:.1%} local PDF line coverage, "
                f"{len(summary['uncertain_pages'])} uncertain page matches"
            )

    def freeze(self, papers: tuple[Paper, ...]) -> None:
        lock = self._read_lock()
        added = []
        for paper in papers:
            source = cached_source(self.raw, paper)
            frozen = lock.get(paper.paper_id)
            self._protect(paper, frozen, source)
            if frozen is not None:
                continue
            data = self.output(paper).read_bytes()
            self._validate_paper(paper, json.loads(data))
            expected = self.root / "logs" / "prep" / f"{paper.paper_id}_report.json"
            report = json.loads(expected.read_bytes())
            if report["source_fingerprints"] != source.fingerprints or report[
                "output_sha256"
            ] != sha256(data):
                raise PreparationError(
                    f"{paper.paper_id}: files changed since the last build"
                )
            lock[paper.paper_id] = {
                "revision": paper.revision,
                "source": source.fingerprints,
                "output": sha256(data),
            }
            added.append(paper.paper_id)
        if added:
            write_atomic(self.lock, json_bytes(dict(sorted(lock.items()))))
            print("Frozen: " + ", ".join(added))
        else:
            print("Selected papers are already frozen and match their checksums.")

    def check(self, papers: tuple[Paper, ...], *, explicit: bool = False) -> None:
        lock = self._read_lock()
        selected = (
            papers if explicit else tuple(p for p in papers if p.paper_id in lock)
        )
        if not selected:
            raise PreparationError(
                "No frozen papers. Run freeze after reviewing the corpus."
            )
        for paper in selected:
            if paper.paper_id not in lock:
                raise PreparationError(f"{paper.paper_id}: paper is not frozen")
            self._protect(paper, lock[paper.paper_id], cached_source(self.raw, paper))
            self._validate_paper(paper, json.loads(self.output(paper).read_bytes()))
            print(f"{paper.paper_id}: frozen source and output checksums match")

    def _read_lock(self) -> dict:
        if not self.lock.exists():
            return {}
        lock = json.loads(self.lock.read_bytes())
        known_revision = {paper.paper_id: paper.revision for paper in PAPERS}
        if not isinstance(lock, dict) or set(lock) - known_revision.keys():
            raise PreparationError("Invalid paper lock content")
        for paper_id, record in lock.items():
            if (
                not isinstance(record, dict)
                or set(record) != {"revision", "source", "output"}
                or record["revision"] != known_revision[paper_id]
                or not isinstance(record["source"], dict)
                or not isinstance(record["output"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", record["output"])
            ):
                raise PreparationError(f"Invalid lock record for {paper_id}")
        return lock

    def _protect(
        self,
        paper: Paper,
        frozen: dict | None,
        source: SourceBundle,
        *,
        allow_missing: bool = False,
    ) -> None:
        if frozen is None:
            return
        if source.fingerprints != frozen["source"]:
            raise PreparationError(f"{paper.paper_id}: frozen source checksums changed")
        output = self.output(paper)
        if allow_missing and not output.exists() and not output.is_symlink():
            return
        if not output.is_file() or sha256(output.read_bytes()) != frozen["output"]:
            raise PreparationError(
                f"{paper.paper_id}: frozen paper JSON is missing or changed"
            )

    def _validate_paper(self, paper: Paper, data: dict) -> None:
        schema = json.loads((self.root / "schemas" / "paper.schema.json").read_bytes())
        try:
            Draft202012Validator(schema).validate(data)
        except ValidationError as exc:
            raise PreparationError(
                f"{paper.paper_id}: invalid paper JSON at "
                f"{exc.json_path}: {exc.message}"
            ) from exc
        ids = [block["bid"] for block in data["blocks"]]
        if data["paper_id"] != paper.paper_id or ids != [
            f"b{i:03d}" for i in range(1, len(ids) + 1)
        ]:
            raise PreparationError(f"{paper.paper_id}: invalid or non-sequential bid")


def block_record(number: int, block: Block, match: PageMatch) -> dict:
    record = {
        "bid": f"b{number:03d}",
        "kind": block.kind,
        "section": block.section,
        "page": match.page,
    }
    if block.label:
        record["label"] = block.label
    record["text"] = block.text
    return record


@contextmanager
def operation_lock(raw_dir: Path) -> Iterator[None]:
    """Serialize cache and manifest changes across concurrent CLI invocations."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    with (raw_dir / ".prep.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise PreparationError(
                "Another preparation command is using this checkout"
            ) from exc
        yield


def make_report(
    paper: Paper,
    blocks: list[Block],
    matches: list[PageMatch],
    index: PageIndex,
    warnings: list[str],
    source: SourceBundle,
    output_sha256: str,
) -> dict:
    tables = Counter(block.label for block in blocks if block.kind == "table")
    table_numeric_checks = {}
    for label in tables:
        rows = [
            match
            for block, match in zip(blocks, matches, strict=True)
            if block.kind == "table" and block.label == label
        ]
        table_numeric_checks[label] = {
            "pages": sorted({m.page for m in rows}),
            "numeric_tokens": sum(m.row_numeric_tokens for m in rows),
            "ordered_matches": sum(m.row_ordered_numeric_matches for m in rows),
            "rows_with_all_numeric_tokens_in_order": sum(
                m.row_numeric_tokens > 0
                and m.row_numeric_tokens == m.row_ordered_numeric_matches
                for m in rows
            ),
            "rows_with_numeric_tokens": sum(m.row_numeric_tokens > 0 for m in rows),
        }
    return {
        "paper_id": paper.paper_id,
        "revision": paper.revision,
        "source_sha256": source.hashes,
        "source_fingerprints": source.fingerprints,
        "output_sha256": output_sha256,
        "blocks": len(blocks),
        "kinds": dict(Counter(block.kind for block in blocks)),
        "sections": list(dict.fromkeys(block.section for block in blocks)),
        "tables": dict(tables),
        "table_numeric_checks": table_numeric_checks,
        "pdf_pages": len(index.pages),
        "page_methods": dict(Counter(match.method for match in matches)),
        "warnings": warnings,
        "pdf_line_coverage": coverage(index, blocks, matches),
        "numbers_unmatched_on_page": number_issues(blocks, matches, index),
        "page_matches": [
            {"bid": f"b{i:03d}", **asdict(match)} for i, match in enumerate(matches, 1)
        ],
        "uncertain_pages": [
            f"b{i:03d}" for i, match in enumerate(matches, 1) if match.uncertain
        ],
    }
