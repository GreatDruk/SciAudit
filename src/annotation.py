"""Validate and store local human annotations without invoking retrieval."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

from .evaluation import VERDICTS, rationale_changed
from .paper_loader import PaperLoader, bids_by_instance
from .prep.sources import PAPERS, write_atomic
from .validation import DataValidationError, JsonObject, Record, read_records
from .validation import validate_references, validate_schema

MODES = ("manual", "review", "llm_corrected", "agent_corrected", "final")
RAW_FILES = {"llm_corrected": "llm_raw", "agent_corrected": "agent_raw"}
ANNOTATOR = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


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


def correction_changes(
    raw: JsonObject, verdict: str, bids: list[str], rationale: str
) -> list[str]:
    changes = []
    if raw["verdict"] != verdict:
        changes.append(f"verdict: {raw['verdict']} -> {verdict}")
    if set(raw["predicted_eids"]) != set(bids):
        removed = sorted(set(raw["predicted_eids"]) - set(bids))
        added = sorted(set(bids) - set(raw["predicted_eids"]))
        changes.append(
            f"supporting_eids: removed {', '.join(removed) or '(none)'}; added {', '.join(added) or '(none)'}"
        )
    if rationale_changed(raw["rationale_short"], rationale):
        changes.append("rationale: edited")
    return changes


class AnnotationSession:
    def __init__(
        self,
        loader: PaperLoader,
        inputs: Path,
        records_dir: Path,
        local_dir: Path,
        translations: Mapping[str, str],
    ) -> None:
        self.loader = loader
        self.records_dir = records_dir
        self.local_dir = local_dir / sha256(inputs.read_bytes()).hexdigest()
        examples = loader.load_inputs(inputs)
        self.examples = {item.claim.instance_id: item for item in examples}
        self.papers = {}
        for item in examples:
            paper = self.papers.setdefault(item.paper.paper_id, item.paper)
            if paper != item.paper:
                raise DataValidationError(
                    f"multiple versions of paper {paper.paper_id!r} in annotation inputs"
                )
        self.bids = bids_by_instance(examples)
        self.translations = translations
        self.pdfs = {
            source.paper_id: loader.root / "data/raw" / source.revision / "paper.pdf"
            for source in PAPERS
            if source.paper_id in self.papers
        }
        self.lock = RLock()
        if not examples:
            raise DataValidationError("no claims to annotate")

    def catalog(self) -> JsonObject:
        return {
            "papers": [
                {
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "local_pdf": paper.paper_id in self.pdfs
                    and self.pdfs[paper.paper_id].is_file(),
                }
                for paper in self.papers.values()
            ],
            "claims": [
                {
                    "instance_id": item.claim.instance_id,
                    "paper_id": item.paper.paper_id,
                    "claim_type": item.claim.claim_type,
                }
                for item in self.examples.values()
            ],
        }

    def blocks(self, paper_id: str) -> list[JsonObject]:
        if paper_id not in self.papers:
            raise DataValidationError("unknown paper")
        return [asdict(block) for block in self.papers[paper_id].blocks]

    def _directory(self, annotator: str, mode: str) -> Path:
        if not ANNOTATOR.fullmatch(annotator):
            raise DataValidationError(
                "annotator_id must use 1-64 lowercase letters, digits, '_' or '-'"
            )
        if mode not in (*MODES, "review_blind"):
            raise DataValidationError("unknown annotation mode")
        return self.local_dir / f"annotator-{annotator}" / mode

    def _paths(self, annotator: str, mode: str, instance_id: str) -> tuple[Path, Path]:
        if instance_id not in self.examples:
            raise DataValidationError("unknown instance_id")
        key = sha256(instance_id.encode("utf-8")).hexdigest()
        directory = self._directory(annotator, mode)
        return directory / f"{key}.draft.json", directory / f"{key}.done.json"

    @staticmethod
    def _read(path: Path) -> JsonObject | None:
        if path.is_file():
            return read_records(path, jsonl=False)[0].data
        return None

    def _source(self, kind: str, filename: str, instance_id: str) -> JsonObject | None:
        path = self.records_dir / f"{filename}.jsonl"
        if not path.is_file():
            return None
        records = self.loader.schemas.read(kind, path)
        validate_references(kind, records, self.bids)
        return next(
            (r.data for r in records if r.data["instance_id"] == instance_id), None
        )

    def _workflow(
        self, annotator: str, mode: str, instance_id: str
    ) -> tuple[str, JsonObject]:
        if mode == "manual":
            return "form", {}
        if mode in RAW_FILES:
            filename = RAW_FILES[mode]
            raw = self._source("prediction", filename, instance_id)
            return (
                ("form", {"raw": raw})
                if raw
                else (
                    "unavailable",
                    {"missing": f"{filename}.jsonl"},
                )
            )

        author = self._source("annotation", "manual", instance_id)
        if not author or author["method"] != "manual":
            return "unavailable", {"missing": "manual.jsonl"}
        if mode == "review":
            if author["annotator_id"].casefold() == annotator:
                return "unavailable", {"missing": "independent reviewer"}
            blind = self._read(self._paths(annotator, "review_blind", instance_id)[1])
            return (
                ("review", {"author": author, "blind": blind})
                if blind
                else ("form", {})
            )

        review = self._source("review", "reviews", instance_id)
        if not review or not review["source_checked"]:
            return "unavailable", {"missing": "reviews.jsonl with source_checked"}
        if review["author_id"] != author["annotator_id"] or (
            review["reviewer_id"].casefold() == author["annotator_id"].casefold()
        ):
            raise DataValidationError(
                "review must be by a second person for this manual record"
            )
        if annotator != author["annotator_id"].casefold():
            return "unavailable", {"missing": "manual author as annotator_id"}
        return "form", {"author": author, "review": review}

    def progress(self, annotator: str, mode: str) -> list[str]:
        if mode not in MODES:
            raise DataValidationError("unknown annotation mode")
        return [
            i for i in self.examples if self._paths(annotator, mode, i)[1].is_file()
        ]

    def state(self, annotator: str, mode: str, instance_id: str) -> JsonObject:
        if mode not in MODES:
            raise DataValidationError("unknown annotation mode")
        with self.lock:
            draft, saved = self._paths(annotator, mode, instance_id)
            claim = self.examples[instance_id].claim
            finished = self._read(saved)
            phase, context = (
                ("saved", {})
                if finished
                else self._workflow(annotator, mode, instance_id)
            )
            return {
                "claim": asdict(claim),
                "translation": self.translations.get(instance_id),
                "phase": phase,
                "context": context,
                "draft": self._read(draft),
                "saved": finished,
                "completed": self.progress(annotator, mode),
            }

    def _form(self, instance_id: str, form: JsonObject) -> JsonObject:
        verdict = form.get("verdict", "")
        evidence = form.get("evidence", [])
        rationale = form.get("rationale", "")
        minutes = form.get("minutes")
        elapsed = form.get("elapsed", 0)
        if verdict not in ("", *VERDICTS) or not isinstance(rationale, str):
            raise DataValidationError("invalid verdict or rationale")
        if not isinstance(evidence, list) or any(
            not isinstance(bid, str) for bid in evidence
        ):
            raise DataValidationError("expected evidence block IDs")
        validate_references(
            "review",
            (
                Record(
                    "draft",
                    {
                        "instance_id": instance_id,
                        "suggested_eids": evidence,
                    },
                ),
            ),
            self.bids,
        )
        if len(evidence) != len(set(evidence)):
            raise DataValidationError("duplicate evidence block IDs")
        for number in (elapsed, minutes if minutes is not None else 0):
            if (
                type(number) not in (float, int, Decimal)
                or number < 0
                or number > 1e9
                or not math.isfinite(number)
            ):
                raise DataValidationError("expected a finite non-negative time")
        result = {
            "verdict": verdict,
            "evidence": evidence,
            "rationale": rationale,
            "minutes": minutes,
            "elapsed": elapsed,
        }
        for key, expected in (
            ("note", str),
            ("source_checked", bool),
            ("agreed", bool),
            ("resolved", bool),
            ("time_confirmed", bool),
        ):
            if key in form:
                if type(form[key]) is not expected:
                    raise DataValidationError(f"invalid {key}")
                result[key] = form[key]
        return result

    def _annotation(
        self,
        annotator: str,
        method: str,
        instance_id: str,
        form: JsonObject,
        context: JsonObject,
    ) -> JsonObject:
        if not form.get("time_confirmed") or form["minutes"] is None:
            raise DataValidationError("confirm the actual human time before finishing")
        if not form["rationale"].strip() or not form["verdict"]:
            raise DataValidationError("a verdict and rationale are required")
        verdict, bids, rationale = (
            form["verdict"],
            form["evidence"],
            form["rationale"].strip(),
        )
        reviewer, status, changes = None, "draft", []
        if method in RAW_FILES:
            reviewer = annotator
            changes = correction_changes(context["raw"], verdict, bids, rationale)
        elif method == "final":
            review, author = context["review"], context["author"]
            reviewer = review["reviewer_id"]
            modified = verdict != author["verdict"] or set(bids) != set(
                author["supporting_eids"]
            )
            if (modified or not review["agreed"]) and not form.get("resolved"):
                raise DataValidationError(
                    "confirm that the final decision was agreed with the reviewer"
                )
            status = "resolved" if modified or not review["agreed"] else "agreed"
        return {
            "instance_id": instance_id,
            "method": method,
            "annotator_id": annotator,
            "reviewer_id": reviewer,
            "verdict": verdict,
            "supporting_eids": bids,
            "rationale": rationale,
            "human_minutes": form["minutes"],
            "changes_from_raw": changes,
            "review_status": status,
        }

    @staticmethod
    def _review(
        annotator: str, instance_id: str, form: JsonObject, context: JsonObject
    ) -> JsonObject:
        if (
            not form.get("source_checked")
            or not form.get("note", "").strip()
            or "agreed" not in form
        ):
            raise DataValidationError(
                "record agreement, a note, and confirmation of checking the source"
            )
        record = {
            "instance_id": instance_id,
            "author_id": context["author"]["annotator_id"],
            "reviewer_id": annotator,
            "agreed": form["agreed"],
            "source_checked": True,
            "note": form["note"].strip(),
        }
        if not form["agreed"]:
            record.update(
                suggested_verdict=context["blind"]["verdict"],
                suggested_eids=context["blind"]["supporting_eids"],
            )
        return record

    def save(
        self,
        annotator: str,
        mode: str,
        instance_id: str,
        form: JsonObject,
        *,
        finish: bool,
    ) -> None:
        if mode not in MODES:
            raise DataValidationError("unknown annotation mode")
        with self.lock:
            draft, saved = self._paths(annotator, mode, instance_id)
            if saved.exists():
                raise DataValidationError("this response is already finished")
            phase, context = self._workflow(annotator, mode, instance_id)
            if phase == "unavailable":
                raise DataValidationError(
                    f"workflow input missing: {context['missing']}"
                )
            clean = self._form(instance_id, form)
            if not finish:
                write_atomic(draft, json_data(clean))
                return
            kind = "review" if phase == "review" else "annotation"
            if kind == "review":
                data = self._review(annotator, instance_id, clean, context)
            else:
                method = "manual" if mode == "review" else mode
                data = self._annotation(annotator, method, instance_id, clean, context)
                if mode == "review":
                    saved = self._paths(annotator, "review_blind", instance_id)[1]
            validate_schema(self.loader.schemas.validator(kind), data, "annotation")
            validate_references(kind, (Record("annotation", data),), self.bids)
            write_new(saved, json_data(data))
            draft.unlink(missing_ok=True)

    def export(self, annotator: str, mode: str) -> bytes:
        with self.lock:
            records = []
            for instance_id in self.progress(annotator, mode):
                path = self._paths(annotator, mode, instance_id)[1]
                records.extend(read_records(path, jsonl=False))
            kind = "review" if mode == "review" else "annotation"
            for record in records:
                validate_schema(
                    self.loader.schemas.validator(kind), record.data, record.location
                )
            validate_references(kind, records, self.bids)
            return jsonl_data(records)
