"""Check the submission bundle and report missing, invalid and incomplete artifacts.

The checker only verifies published artifacts; it never produces predictions
or human records. Diagnostics are grouped into ``missing`` (absent required
files), ``invalid`` (malformed, inconsistent or non-provenanced content) and
``incomplete`` (files present but short of the required records).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src import routing, run_files, submission_logs  # noqa: E402
from src.approval import (  # noqa: E402
    ApprovalError,
    original_identities,
    read_approvals,
    verify_input,
)
from src.approval import (  # noqa: E402
    read_manifest as read_variant_manifest,
)
from src.evaluation import validate_final_gold  # noqa: E402
from src.paper_loader import PaperLoader, bids_by_instance  # noqa: E402
from src.validation import (  # noqa: E402
    DataValidationError,
    Record,
    Schemas,
    read_records,
    validate_instance_ids,
    validate_references,
    validate_schema,
)

SUBMISSION_FILES = (
    ("manual.jsonl", "annotation", "manual"),
    ("llm_raw.jsonl", "prediction", None),
    ("llm_corrected.jsonl", "annotation", "llm_corrected"),
    ("agent_raw.jsonl", "prediction", None),
    ("agent_corrected.jsonl", "annotation", "agent_corrected"),
    ("reviews.jsonl", "review", None),
    ("final_annotations.jsonl", "annotation", "final"),
)
RAW_METHODS = {"llm_raw.jsonl": "baseline", "agent_raw.jsonl": "agent"}
CORRECTED_RAW_FILES = {"llm_corrected.jsonl": "llm_raw.jsonl", "agent_corrected.jsonl": "agent_raw.jsonl"}
SOURCE_SCHEMA = {
    "type": "object",
    "required": ["paper_id", "title", "source", "authors", "year"],
    "properties": {
        **{key: {"type": "string", "minLength": 1} for key in ("paper_id", "title", "source", "version")},
        "authors": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "year": {"type": ["integer", "null"], "minimum": 1800},
    },
}
MANIFEST_SCHEMA = {
    "type": "object",
    "required": [
        "source_instance_id",
        "variant_instance_id",
        "transformation",
        "semantic_equivalence_checked",
        "checked_by",
    ],
    "properties": {
        **{key: {"type": "string", "minLength": 1} for key in ("source_instance_id", "variant_instance_id", "checked_by")},
        "transformation": {"enum": ["claim_paraphrase", "article_format"]},
        "semantic_equivalence_checked": {"const": True},
    },
}
DELIVERABLES = ("README.md", "reports/report.md", "reports/contributions.md")
MIN_CLAIMS_PER_PAPER = 6
MIN_ROBUSTNESS_ORIGINALS = 8
ROBUSTNESS_TRANSFORMATIONS = ("article_format", "claim_paraphrase")


@dataclass
class Report:
    missing: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)
    incomplete: list[str] = field(default_factory=list)
    summary: list[str] = field(default_factory=list)

    def say(self, category: str, message: str) -> None:
        getattr(self, category).append(message)

    def failed(self) -> bool:
        return bool(self.missing or self.invalid or self.incomplete)


@dataclass(frozen=True)
class FinalizedRun:
    directory: Path
    method: str
    inputs_sha256: str
    predictions_sha256: str
    failures: dict[str, str]


def read_unique(path: Path, validator: Draft202012Validator, key: str, report: Report) -> dict[str, dict]:
    """Read JSONL records of an inline-schema file and index them by ``key``."""
    if not path.is_file():
        report.missing.append(f"{path}: missing required file")
        return {}
    try:
        records = read_records(path, jsonl=True)
    except DataValidationError as exc:
        report.invalid.append(str(exc))
        return {}
    seen: dict[str, dict] = {}
    for record in records:
        problems = sorted(error.message for error in validator.iter_errors(record.data))
        if problems:
            report.invalid.extend(f"{record.location}: {problem}" for problem in problems)
            continue
        value = record.data[key]
        if value in seen:
            report.invalid.append(f"{record.location}: duplicate {key} {value!r}; first at {seen[value]}")
            continue
        seen[value] = record.data
    return seen


def check_runs(
    runs_dir: Path, inputs_digest: str | None, bids: dict, schemas: Schemas, report: Report,
    *, data_dir: Path | None = None,
) -> list[FinalizedRun]:
    """Verify every finalized run and return those whose artifacts all matched."""
    runs: list[FinalizedRun] = []
    directories: list[Path] = []
    if runs_dir.is_dir():
        directories = sorted(
            path
            for path in runs_dir.iterdir()
            if path.is_dir() and run_files.RUN_DIRECTORY_NAME.fullmatch(path.name)
        )
        if not directories:
            report.missing.append(f"{runs_dir}: no finalized run directories")
    else:
        report.missing.append(f"{runs_dir}: missing runs directory")
    for directory in directories:
        run = _check_run(directory, inputs_digest, bids, schemas, report, data_dir)
        if run is not None:
            runs.append(run)
    return runs


def _check_run(
    directory: Path, inputs_digest: str | None, bids: dict, schemas: Schemas, report: Report,
    data_dir: Path | None,
) -> FinalizedRun | None:
    manifest_path = directory / "run.json"
    try:
        manifest = run_files.read_manifest(Path.read_bytes, manifest_path)
        settings = run_files.outcome_settings(manifest, manifest_path)
    except (OSError, run_files.RunError) as exc:
        report.invalid.append(str(exc))
        return None

    publication = manifest.get("publication")
    if not isinstance(publication, dict) or not isinstance(publication.get("sha256"), dict):
        report.invalid.append(f"{manifest_path}: invalid publication record")
        return None
    input_identity = publication.get("inputs_sha256")
    if (
        publication.get("method") != manifest["method"]
        or not isinstance(input_identity, str)
        or not re.fullmatch(r"[a-f0-9]{64}", input_identity)
        or input_identity != manifest["identity"].get("inputs_sha256")
        or manifest.get("final_fingerprint") != run_files.final_fingerprint(manifest, publication)
    ):
        report.invalid.append(f"{manifest_path}: publication does not match the run identity")
        return None

    exported = "submission_export" in manifest
    try:
        if exported:
            if data_dir is None or publication["inputs_sha256"] != inputs_digest or not bids:
                raise run_files.RunError(manifest_path, "submission_export_input_mismatch")
            streams, hashes = _public_artifacts(directory, data_dir, manifest)
        else:
            streams = {
                "predictions": manifest.get("output"),
                "failures": manifest.get("failures"),
                "trace": directory / "trace.jsonl",
            }
            if manifest.get("sanitized_export") is not None:
                streams["sanitized_export"] = manifest["sanitized_export"]
            hashes = publication["sha256"]
    except run_files.RunError as exc:
        report.invalid.append(str(exc))
        return None

    issues_before = _issue_count(report)
    raws = _read_run_artifacts(directory, streams, hashes, report)
    outcomes = _check_outcome_streams(raws, report)
    if _issue_count(report) != issues_before:
        return None
    records = {record.data["instance_id"]: record for kind in ("predictions", "failures") for record in raws[kind]}
    try:
        traces = submission_logs.index_records(raws["trace"], outcomes, streams["trace"])
        validator = schemas.validator("prediction")
        for record in raws["predictions"]:
            validate_schema(validator, record.data, record.location)
        if publication["inputs_sha256"] == inputs_digest and bids:
            if set(outcomes) != set(bids):
                raise run_files.RunError(manifest_path, "incomplete_or_unknown_run_outcomes")
            if exported:
                config = dict(manifest["config"])
                config.pop("context_counter_method", None)
                config["workers"] = manifest.get("workers")
                if len(raws["config"]) != 1 or raws["config"][0].data != config:
                    raise run_files.RunError(streams["config"], "submission_export_config_mismatch")
                decisions = (
                    submission_logs.index_records(raws["decisions"], outcomes, streams["decisions"])
                    if "decisions" in streams else {}
                )
                content_calls = 0
                for instance, trace in traces.items():
                    stages = submission_logs.validate_trace(trace, records[instance], bids, settings)
                    content_calls += sum(stage["content_calls"] for stage in stages.values())
                    if decisions:
                        submission_logs.validate_decisions(decisions[instance], records[instance], stages)
                if manifest.get("content_calls") != content_calls:
                    raise run_files.RunError(manifest_path, "submission_export_call_count_mismatch")
            else:
                for instance, record in records.items():
                    trace = traces[instance]
                    run_files.validate_outcome(
                        instance, record.data, trace.data, bids, validator,
                        record.location, trace.location, settings=settings,
                    )
        if manifest.get("written") != len(raws["predictions"]) or manifest.get("failed") != len(raws["failures"]):
            raise run_files.RunError(manifest_path, "run_outcome_count_mismatch")
    except (DataValidationError, run_files.RunError) as exc:
        report.invalid.append(str(exc))
        return None

    failures = {record.data["instance_id"]: record.data["reason"] for record in raws["failures"]}
    return FinalizedRun(directory, manifest["method"], publication["inputs_sha256"], hashes["predictions"], failures)


def _public_artifacts(directory: Path, data_dir: Path, manifest: dict) -> tuple[dict, dict]:
    """Resolve the public package without using machine-specific archived paths."""
    export = manifest["submission_export"]
    method = manifest["method"]
    required = {"version", "config_sha256"}
    if method == "agent":
        required.add("decisions_sha256")
    if (
        not isinstance(export, dict) or export.keys() != required or type(export["version"]) is not int
        or export["version"] != 1 or directory.name != f"{method}-{manifest['run_fingerprint']}"
    ):
        raise run_files.RunError(directory / "run.json", "invalid_submission_export")
    name = next(name for name, run_method in RAW_METHODS.items() if run_method == method)
    streams = {
        "predictions": data_dir / name,
        "failures": (data_dir / name).with_suffix(".failures.jsonl"),
        "trace": directory / "trace.jsonl",
        "config": directory / "config.json",
    }
    hashes = dict(manifest["publication"]["sha256"])
    hashes["trace"] = hashes.get("sanitized_export")
    hashes["config"] = export["config_sha256"]
    if method == "agent":
        streams["decisions"] = directory / "decisions.jsonl"
        hashes["decisions"] = export["decisions_sha256"]
    return streams, hashes


def _read_run_artifacts(directory: Path, streams: dict, hashes: dict, report: Report) -> dict:
    raws = {}
    for kind, path in streams.items():
        path = Path(path) if isinstance(path, str) else path
        if not isinstance(path, Path) or not path.is_file():
            report.missing.append(f"run {directory.name}: missing {kind} artifact ({path})")
            continue
        try:
            raw = path.read_bytes()
            if hashes.get(kind) != sha256(raw).hexdigest():
                report.invalid.append(f"{path}: {kind} bytes do not match the finalized digest")
                continue
            raws[kind] = run_files.parse_lines(raw, path, "invalid_run_artifact", require_lf=True)
        except OSError as exc:
            report.invalid.append(f"{path}: cannot read {kind} artifact: {exc}")
        except run_files.RunError as exc:
            report.invalid.append(str(exc))
    return raws


def _issue_count(report: Report) -> int:
    return len(report.invalid) + len(report.missing) + len(report.incomplete)


def _check_outcome_streams(raws: dict[str, tuple[Record, ...]], report: Report) -> dict[str, str]:
    outcomes: dict[str, str] = {}
    for kind in ("predictions", "failures"):
        for record in raws.get(kind, ()):
            instance = record.data.get("instance_id")
            if not isinstance(instance, str) or not instance.strip():
                report.invalid.append(f"{record.location}: missing instance_id")
                continue
            if kind == "failures" and (
                record.data.keys() != {"instance_id", "reason"}
                or any(not isinstance(value, str) or not value.strip() for value in record.data.values())
            ):
                report.invalid.append(f"{record.location}: expected non-empty instance_id and reason strings")
                continue
            if kind == "failures" and record.data.get("reason") not in run_files.REASONS:
                report.invalid.append(f"{record.location}: unknown failure reason {record.data.get('reason')!r}")
                continue
            if instance in outcomes:
                report.invalid.append(f"{record.location}: duplicate outcome for {instance!r}")
                continue
            outcomes[instance] = kind
    return outcomes


def check_raw_links(
    data_dir: Path, runs: list[FinalizedRun], inputs_digest: str | None, report: Report,
) -> dict[str, set[str]]:
    raws = {}
    verified_failures = {}
    for name in RAW_METHODS:
        path = data_dir / name
        if path.is_file():
            raws[name] = sha256(path.read_bytes()).hexdigest()
    if len(raws) == 2 and len(set(raws.values())) == 1 and all(raws.values()):
        report.invalid.append(
            f"{data_dir / 'llm_raw.jsonl'} and {data_dir / 'agent_raw.jsonl'}: identical bytes; "
            "baseline and agent diagnostics must be distinct"
        )
    for name, digest in raws.items():
        method = RAW_METHODS[name]
        failure_path = (data_dir / name).with_suffix(".failures.jsonl")
        records = ()
        if failure_path.is_file():
            try:
                records = read_records(failure_path, jsonl=True)
            except DataValidationError as exc:
                report.invalid.append(str(exc))
                continue
            issues_before = _issue_count(report)
            _check_outcome_streams({"failures": records}, report)
            if _issue_count(report) != issues_before:
                continue
        failures = {record.data["instance_id"]: record.data["reason"] for record in records}
        matching_runs = [
            run for run in runs
            if run.method == method and run.inputs_sha256 == inputs_digest and run.predictions_sha256 == digest
        ]
        if not matching_runs:
            report.invalid.append(
                f"{data_dir / name}: no finalized {method} run with this input identity "
                f"published these bytes (sha256 {digest})"
            )
        elif not any(run.failures == failures for run in matching_runs):
            report.invalid.append(f"{failure_path}: failures do not match the finalized {method} run")
        else:
            verified_failures[name] = set(failures)
            if failure_path.is_file():
                report.summary.append(f"{failure_path.name}: {len(failures)} verified technical failure(s)")
    return verified_failures


def check_deliverables(data_dir: Path, report: Report) -> None:
    # The bundle root mirrors the repository layout: data/<bundle> beside README
    # and reports/.
    for name in DELIVERABLES:
        path = data_dir.parent.parent / name
        if not path.is_file():
            report.missing.append(f"{path}: missing required deliverable")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            report.invalid.append(f"{path}: cannot read deliverable: {exc}")
            continue
        if not text.strip():
            report.incomplete.append(f"{path}: deliverable is empty")
        elif _placeholder_only(text):
            report.incomplete.append(f"{path}: deliverable is placeholder-only")


def _placeholder_only(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.fullmatch(
            r"(?i)(?:[-*]\s+)?(?:todo|tbd|placeholder|fill[ -]?in|n/a|<[^>]+>|\[[^]]*\])",
            stripped,
        ):
            continue
        return False
    return True


def check_robustness(data_dir: Path, root: Path, schemas: Schemas, loader: PaperLoader, source_ids: set[str], report: Report) -> None:
    directory = data_dir.parent / "robustness"
    inputs_path = directory / "inputs.jsonl"
    manifest_path = directory / "manifest.jsonl"
    approvals_path = directory / "approvals.jsonl"
    predictions_path = directory / "predictions.jsonl"
    failures_path = directory / "predictions.failures.jsonl"
    manifest_rows = read_unique(manifest_path, Draft202012Validator(MANIFEST_SCHEMA), "variant_instance_id", report)
    try:
        manifest_index = read_variant_manifest(manifest_path)
    except ApprovalError as exc:
        report.invalid.append(str(exc))
        manifest_index = {}
    try:
        approvals = read_approvals(approvals_path)
    except ApprovalError as exc:
        report.invalid.append(str(exc))
        approvals = {}
    variant_bids = (
        _load_variants(loader, root, inputs_path, data_dir, manifest_index, approvals, report)
        if inputs_path.is_file()
        else None
    )
    _check_variant_outcomes(schemas, predictions_path, failures_path, variant_bids, report)
    by_source: dict[str, set[str]] = {}
    for variant_id, row in manifest_rows.items():
        source = row["source_instance_id"]
        if source_ids and source not in source_ids:
            report.invalid.append(
                f"{manifest_path}: unknown source_instance_id {source!r} for variant {variant_id!r}"
            )
            continue
        if variant_bids is not None and variant_id not in variant_bids:
            report.invalid.append(f"{manifest_path}: orphaned manifest row for {variant_id!r}: no variant input")
            continue
        by_source.setdefault(source, set()).add(row["transformation"])
    selected = sorted(by_source)
    if len(selected) < MIN_ROBUSTNESS_ORIGINALS:
        report.incomplete.append(
            f"{manifest_path}: {len(selected)} original claim(s) selected for robustness, "
            f"need at least {MIN_ROBUSTNESS_ORIGINALS}"
        )
    for source in selected:
        missing = sorted(set(ROBUSTNESS_TRANSFORMATIONS) - by_source[source])
        if missing:
            report.incomplete.append(
                f"{manifest_path}: claim {source!r} lacks variant(s): {', '.join(missing)}"
            )


def _load_variants(loader, root, inputs_path, data_dir, manifest_index, approvals, report):
    try:
        roles = routing.load_paper_roles(
            root, (data_dir / "paper_sources.jsonl", root / "data/examples/paper_sources.jsonl")
        )
        originals = original_identities((data_dir / "inputs.jsonl",))

        def verify(record: Record, claim) -> str | None:
            digest = verify_input(record, originals=originals, manifest=manifest_index, approvals=approvals)
            if digest is None:
                raise ApprovalError(record.location, "unregistered_variant_input")
            return digest

        examples = loader.load_inputs(inputs_path, split="development", roles=roles, verify=verify)
    except (ApprovalError, DataValidationError) as exc:
        report.invalid.append(str(exc))
        return None
    return bids_by_instance(examples)


def _check_variant_outcomes(
    schemas: Schemas,
    predictions_path: Path,
    failures_path: Path,
    variant_bids: dict | None,
    report: Report,
) -> None:
    if not predictions_path.is_file() and not failures_path.is_file():
        return
    try:
        predictions = (
            schemas.read("prediction", predictions_path) if predictions_path.is_file() else ()
        )
        failures = read_records(failures_path, jsonl=True) if failures_path.is_file() else ()
    except DataValidationError as exc:
        report.invalid.append(str(exc))
        return
    outcomes = _check_outcome_streams({"predictions": predictions, "failures": failures}, report)
    if variant_bids is None:
        return
    try:
        validate_references("prediction", predictions, variant_bids)
    except DataValidationError as exc:
        report.invalid.append(str(exc))
    orphans = sorted(outcomes.keys() - variant_bids.keys())
    if orphans:
        report.invalid.append(
            f"{predictions_path}: orphaned outcome(s) for unknown variant(s): {', '.join(orphans)}"
        )
    missing = sorted(variant_bids.keys() - outcomes.keys())
    if missing:
        report.incomplete.append(f"{predictions_path}: missing variant outcome(s): {', '.join(missing)}")


def check_submission(data_dir: Path, runs_dir: Path, root: Path = ROOT) -> Report:
    report = Report()
    schemas = Schemas(root / "schemas")
    loader = PaperLoader(root, schemas)
    inputs_path = data_dir / "inputs.jsonl"
    examples: tuple = ()
    if inputs_path.is_file():
        try:
            examples = loader.load_inputs(inputs_path)
        except DataValidationError as exc:
            report.invalid.append(str(exc))
    else:
        report.missing.append(f"{inputs_path}: missing required file")
    inputs_digest = sha256(inputs_path.read_bytes()).hexdigest() if inputs_path.is_file() else None
    bids = bids_by_instance(examples)
    counts = Counter(example.claim.paper_id for example in examples)
    sources = read_unique(data_dir / "paper_sources.jsonl", Draft202012Validator(SOURCE_SCHEMA), "paper_id", report)
    report.summary.append(f"inputs.jsonl: {len(examples)} claim(s) across {len(counts)} paper(s)")
    report.summary.append(f"paper_sources.jsonl: {len(sources)} source record(s)")
    for paper_id in sorted(counts.keys()):
        if paper_id not in sources:
            report.say("incomplete", f"{data_dir / 'paper_sources.jsonl'}: no source record for {paper_id}")
        if counts.get(paper_id, 0) < MIN_CLAIMS_PER_PAPER:
            report.say(
                "incomplete",
                f"{paper_id}: {counts.get(paper_id, 0)} claim(s), need at least {MIN_CLAIMS_PER_PAPER}",
            )
    if inputs_path.is_file() and not examples:
        report.say("incomplete", f"{inputs_path}: no claims")
    runs = check_runs(runs_dir, inputs_digest, bids, schemas, report, data_dir=data_dir)
    failures = check_raw_links(data_dir, runs, inputs_digest, report)
    parsed = _read_submission_files(data_dir, schemas, bids, failures, report)
    _check_workflow(parsed, report)
    check_deliverables(data_dir, report)
    check_robustness(
        data_dir, root, schemas, loader, {example.claim.instance_id for example in examples}, report
    )
    return report


def _read_submission_files(
    data_dir: Path, schemas: Schemas, bids: dict,
    failures: dict[str, set[str]], report: Report,
) -> dict[str, tuple[Record, ...]]:
    parsed: dict[str, tuple[Record, ...]] = {}
    for name, kind, method in SUBMISSION_FILES:
        failed = failures.get(CORRECTED_RAW_FILES.get(name, name), set())
        expected = bids.keys() - failed
        path = data_dir / name
        if not path.is_file():
            report.missing.append(f"{path}: missing required file")
            parsed[name] = ()
            continue
        try:
            records = schemas.read(kind, path)
        except DataValidationError as exc:
            report.invalid.append(str(exc))
            parsed[name] = ()
            continue
        if method is not None:
            for record in records:
                found = record.data.get("method")
                if found != method:
                    report.invalid.append(f"{record.location}: expected method {method!r}, found {found!r}")
        unique = True
        try:
            validate_instance_ids(records)
        except DataValidationError as exc:
            report.invalid.append(str(exc))
            unique = False
        if unique and bids:
            try:
                validate_references(kind, records, bids)
            except DataValidationError as exc:
                report.invalid.append(str(exc))
        observed = {record.data["instance_id"] for record in records}
        if conflict := sorted(observed & failed):
            report.invalid.append(f"{path}: records overlap technical failures: {', '.join(conflict)}")
        report.summary.append(f"{name}: {len(observed)}/{len(expected)} expected record(s)")
        missing = sorted(expected - observed)
        if missing:
            report.incomplete.append(f"{path}: missing instance_id(s): {', '.join(missing)}")
        parsed[name] = records
    return parsed


def _check_workflow(parsed: dict[str, tuple[Record, ...]], report: Report) -> None:
    manual = {record.data["instance_id"]: record for record in parsed["manual.jsonl"]}
    reviews = {record.data["instance_id"]: record for record in parsed["reviews.jsonl"]}
    finals = {record.data["instance_id"]: record for record in parsed["final_annotations.jsonl"]}
    try:
        validate_final_gold(tuple(finals.values()))
    except DataValidationError as exc:
        report.invalid.append(str(exc))
    for name in ("llm_corrected.jsonl", "agent_corrected.jsonl"):
        for record in parsed[name]:
            if record.data["reviewer_id"] != record.data["annotator_id"]:
                report.invalid.append(f"{record.location}: corrected record reviewer_id must be the annotator")
    for instance, review in sorted(reviews.items()):
        author = manual.get(instance)
        if author is None:
            report.invalid.append(f"{review.location}: review for {instance!r} has no manual record")
            continue
        if review.data["author_id"] != author.data["annotator_id"]:
            report.invalid.append(
                f"{review.location}: author_id {review.data['author_id']!r} does not match "
                f"the manual annotator {author.data['annotator_id']!r}"
            )
        if review.data["reviewer_id"].casefold() == author.data["annotator_id"].casefold():
            report.invalid.append(f"{review.location}: reviewer_id must be independent of the manual author")
        if review.data["source_checked"] is not True:
            report.invalid.append(f"{review.location}: the source was not checked")
        final = finals.get(instance)
        if final is None:
            continue
        if final.data["reviewer_id"] != review.data["reviewer_id"]:
            report.invalid.append(
                f"{final.location}: reviewer_id {final.data['reviewer_id']!r} does not match "
                f"the independent review by {review.data['reviewer_id']!r}"
            )
        agreed = (
            review.data["agreed"]
            and final.data["verdict"] == author.data["verdict"]
            and set(final.data["supporting_eids"]) == set(author.data["supporting_eids"])
        )
        status = "agreed" if agreed else "resolved"
        if final.data["review_status"] != status:
            report.invalid.append(
                f"{final.location}: review_status must be {status!r} (review agreed="
                f"{review.data['agreed']!r}; final verdict {final.data['verdict']!r} vs manual "
                f"{author.data['verdict']!r}; final evidence {sorted(final.data['supporting_eids'])} "
                f"vs manual {sorted(author.data['supporting_eids'])})"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/submission"))
    parser.add_argument(
        "--runs-dir",
        type=Path,
        help="directory holding finalized or public run folders (defaults to the submitted logs if present)",
    )
    args = parser.parse_args(argv)
    public_runs = args.data_dir.resolve().parent.parent / "logs" / "submission"
    runs_dir = args.runs_dir or (public_runs if public_runs.is_dir() else ROOT / "logs/runs")
    report = check_submission(args.data_dir, runs_dir)
    for line in report.summary:
        print(line)
    for category, title in (("missing", "Missing"), ("invalid", "Invalid"), ("incomplete", "Incomplete")):
        for message in getattr(report, category):
            print(f"{title}: {message}")
    if not report.failed():
        print("Submission check passed.")
    return int(report.failed())


if __name__ == "__main__":
    raise SystemExit(main())
