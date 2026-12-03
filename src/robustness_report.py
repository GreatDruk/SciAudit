"""Robustness report: paired original and variant runs of one frozen agent.

Each repeat pairs one original run with one variant run of the same frozen
algorithm.  :func:`read_run` re-verifies a committed run before any metric is
computed: the run manifest's own fingerprints and published artifact digests,
the recorded trust-root digests against the exact files this report verifies
with, the exact input bytes, every input record against the trusted originals
or the digest-bound variant approvals, the exact Paper bytes behind approved
variants, the selected Paper fingerprints the run recorded and every cited
evidence block.  Each run's identity must agree with its config (seed, method,
model, split) and the method must be ``agent``.  :func:`build_robustness_report`
keeps repeats separate, requires distinct runs, pair-matched seeds and split
and one constant algorithm identity, and reports per transformation and
repeat.

Stability metrics (verdict unchanged, exact evidence set match, mean evidence
Jaccard) cover only pairs with two valid predictions; every excluded pair is
listed with per-side outcomes and failure reasons.  Accuracy and evidence
precision/recall reuse the existing scorer over one Gold cohort per group,
so missing outcomes and technical failures lower those scores instead of
shrinking their denominators.  Jaccard of two empty evidence sets is 1.0; a
metric with a zero denominator has value ``None`` — all-missing predictions
give value ``None`` with denominator 0 — except where the scorer's own
empty-set convention assigns 1.0 to two exact empty evidence sets.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from scripts.score import read_failures

from .approval import VARIANT_TRANSFORMATIONS, VariantApproval, verify_input
from .evaluation import score_predictions, validate_final_gold
from .paper_loader import PaperInput, PaperLoader, bids_by_instance
from .robustness import read_json
from .routing import detect_synthetic, load_paper_roles, synthetic_roles
from .run_files import (
    ROOT,
    RunError,
    final_fingerprint,
    fingerprint,
    publication_record,
    verify_config_digest,
)
from .validation import (
    DataValidationError,
    Record,
    Schemas,
    validate_instance_ids,
    validate_references,
)

Json = dict[str, Any]

PREDICTION = "prediction"
TECHNICAL_FAILURE = "technical_failure"
MISSING = "missing"

REQUIRED_RUN_KEYS = frozenset(
    {
        "method",
        "input",
        "output",
        "failures",
        "config",
        "config_sha256",
        "algorithm_fingerprint",
        "run_fingerprint",
        "final_fingerprint",
        "identity",
        "publication",
        "effective_config",
        "trust_roots",
    }
)
REQUIRED_IDENTITY_KEYS = frozenset(
    {
        "algorithm",
        "inputs_sha256",
        "papers_lock_sha256",
        "split",
        "seed",
        "selected_papers",
    }
)


class ReportError(DataValidationError):
    """A report failure whose message contains only a location and code."""

    def __init__(self, location, code: str) -> None:
        self.location, self.code = str(location), code
        super().__init__(f"{self.location}: {code}")


@dataclass(frozen=True)
class RunOutcomes:
    """One committed run's schema-valid outcomes and verification context."""

    label: str
    run: Json
    predictions: Mapping[str, Record]
    failures: Mapping[str, str]
    bids: Mapping[str, Collection[str]]


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _ratio(numerator: int, denominator: int) -> Json:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def _delta(before: float | None, after: float | None) -> float | None:
    return None if before is None or after is None else after - before


def _reported(ratio: Mapping[str, Any]) -> Json:
    """Zero-denominator metrics stay undefined; the scorer's empty-set 1.0 stands."""
    out = dict(ratio)
    if out["denominator"] == 0 and out["value"] == 0.0:
        out["value"] = None
    return out


def trust_root_digests(files: Mapping[str, Sequence[Path]]) -> Json:
    """Name and digest verification-side files as run provenance records them."""

    def recorded(path: Path) -> tuple[str, str | None]:
        resolved = path.resolve()
        name = (
            str(resolved.relative_to(ROOT))
            if resolved.is_relative_to(ROOT)
            else str(resolved)
        )
        digest = sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        return name, digest

    return {kind: dict(map(recorded, paths)) for kind, paths in files.items()}


def _same_trust_roots(
    recorded: object, expected: Mapping[str, Mapping[str, str | None]],
) -> bool:
    if not isinstance(recorded, dict) or recorded.keys() != expected.keys():
        return False

    def portable_paths(entries: Mapping[str, str | None]) -> dict[str, str | None]:
        return {name.replace("\\", "/"): digest for name, digest in entries.items()}

    # Archived runs use the separator of the host that recorded them.
    for kind, entries in expected.items():
        run_entries = recorded[kind]
        if not isinstance(run_entries, dict) or len(run_entries) != len(entries):
            return False
        normalized = portable_paths(run_entries)
        if len(normalized) != len(entries) or normalized != portable_paths(entries):
            return False
    return True


def jaccard(left: Collection[str], right: Collection[str]) -> float:
    """Set similarity of two evidence sets; two empty sets score 1.0."""
    union = set(left) | set(right)
    return 1.0 if not union else len(set(left) & set(right)) / len(union)


def _verifier(originals, manifest, approvals):
    def verify(record: Record, _claim) -> str | None:
        return verify_input(
            record, originals=originals, manifest=manifest, approvals=approvals
        )

    return verify


def _selected_papers(examples: Sequence[PaperInput]) -> list[Json]:
    """Recompute the run's selected Paper fingerprints from loaded inputs."""
    selected: dict[tuple[str, str], Json] = {}
    for example in examples:
        paper = example.paper
        key = (example.claim.article_path, paper.paper_id)
        selected[key] = {
            "article_path": example.claim.article_path,
            "paper_id": paper.paper_id,
            "sha256": fingerprint(
                {
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "blocks": [asdict(block) for block in paper.blocks],
                    "source": asdict(paper.source) if paper.source is not None else None,
                }
            ),
        }
    return [selected[key] for key in sorted(selected)]


def read_run(
    directory: Path,
    *,
    root: Path,
    originals: Mapping[str, str],
    manifest: Mapping[str, Mapping[str, Any]],
    approvals: Mapping[str, VariantApproval],
    trust_roots: Mapping[str, Mapping[str, str | None]],
    schemas: Schemas | None = None,
) -> RunOutcomes:
    """Load one committed run directory and verify it end to end."""
    directory = Path(directory)
    location = directory / "run.json"
    if set(manifest) & set(originals):
        raise ReportError("manifest", "variant_in_originals")
    if set(approvals) - set(manifest):
        raise ReportError(
            "approvals", "unexpected_id: " + ", ".join(sorted(set(approvals) - set(manifest)))
        )
    run = read_json(location)
    if not REQUIRED_RUN_KEYS <= run.keys():
        raise ReportError(location, "invalid_run_manifest")
    identity = run["identity"]
    publication = run["publication"]
    if (
        not isinstance(identity, dict)
        or not isinstance(publication, dict)
        or not REQUIRED_IDENTITY_KEYS <= identity.keys()
        or not isinstance(identity["algorithm"], dict)
        or "config_sha256" not in identity["algorithm"]
    ):
        raise ReportError(location, "invalid_run_manifest")
    try:
        verify_config_digest(run, location)
    except RunError as exc:
        raise ReportError(location, exc.code) from None
    if (
        fingerprint(identity) != run["run_fingerprint"]
        or fingerprint(identity["algorithm"]) != run["algorithm_fingerprint"]
    ):
        raise ReportError(location, "identity_mismatch")
    config = run["config"]
    effective = run["effective_config"]
    if not isinstance(effective, dict):
        raise ReportError(location, "invalid_run_manifest")
    if not {"method", "model", "seed", "split"} <= config.keys():
        raise ReportError(location, "invalid_run_manifest")
    settings = {key: value for key, value in effective.items() if key not in {"split", "seed"}}
    if (
        identity["seed"] != config["seed"]
        or identity["split"] != config["split"]
        or run["method"] != config["method"]
        or fingerprint(settings) != identity["algorithm"]["config_sha256"]
    ):
        raise ReportError(location, "identity_config_mismatch")
    if run["method"] != "agent":
        raise ReportError(location, "method_not_agent")
    if fingerprint(effective) != run["config_sha256"]:
        raise ReportError(location, "identity_config_mismatch")
    if final_fingerprint(run, publication) != run["final_fingerprint"]:
        raise ReportError(location, "final_fingerprint_mismatch")
    published = publication.get("sha256")
    if not isinstance(published, dict) or "predictions" not in published:
        raise ReportError(location, "publication_mismatch")
    if publication_record(run, published) != publication:
        raise ReportError(location, "publication_mismatch")

    inputs_path = Path(run["input"])
    raw = inputs_path.read_bytes()
    if sha256(raw).hexdigest() != identity["inputs_sha256"]:
        raise ReportError(inputs_path, "inputs_digest_mismatch")

    schemas = Schemas(ROOT / "schemas") if schemas is None else schemas
    predictions_path = Path(run["output"])
    if sha256(predictions_path.read_bytes()).hexdigest() != published["predictions"]:
        raise ReportError(predictions_path, "predictions_digest_mismatch")
    predictions = schemas.read("prediction", predictions_path)
    validate_instance_ids(predictions)
    failures: dict[str, str] = {}
    if "failures" in published:
        failures_path = Path(run["failures"])
        if sha256(failures_path.read_bytes()).hexdigest() != published["failures"]:
            raise ReportError(failures_path, "failures_digest_mismatch")
        failures = read_failures(failures_path)
    indexed = {record.data["instance_id"]: record for record in predictions}
    if set(indexed) & set(failures):
        raise ReportError(location, "conflicting_outcomes")

    split = identity["split"]
    roles = load_paper_roles(root)
    if split == "synthetic":
        if not detect_synthetic(raw, inputs_path, roles, originals):
            raise ReportError(inputs_path, "synthetic_input_required")
        roles = synthetic_roles(raw, inputs_path)
    examples = PaperLoader(root, schemas).load_inputs(
        inputs_path,
        split="development" if split == "synthetic" else split,
        roles=roles,
        snapshot=raw,
        verify=_verifier(originals, manifest, approvals),
    )
    bids = bids_by_instance(examples)
    unexpected = (set(indexed) | set(failures)) - set(bids)
    if unexpected:
        raise ReportError(location, "unexpected_id: " + ", ".join(sorted(unexpected)))
    validate_references("prediction", predictions, bids)
    if _selected_papers(examples) != list(identity["selected_papers"]):
        raise ReportError(location, "selected_papers_mismatch")
    expected_roots = {} if split == "synthetic" else dict(trust_roots)
    if not _same_trust_roots(run["trust_roots"], expected_roots):
        raise ReportError(location, "trust_roots_mismatch")
    return RunOutcomes(str(directory), run, indexed, failures, bids)


def _manifest_entries(manifest: Mapping[str, Mapping[str, Any]]) -> list[Json]:
    entries = []
    seen = set()
    for variant_id, row in manifest.items():
        source = row.get("source_instance_id")
        transformation = row.get("transformation")
        if (
            not _text(source)
            or not isinstance(transformation, str)
            or transformation not in VARIANT_TRANSFORMATIONS
        ):
            raise ReportError("manifest", "invalid_manifest")
        if (source, transformation) in seen:
            raise ReportError("manifest", f"duplicate_transformation: {source}")
        seen.add((source, transformation))
        entries.append(
            {
                "source_instance_id": source,
                "variant_instance_id": variant_id,
                "transformation": transformation,
            }
        )
    entries.sort(key=lambda row: (row["source_instance_id"], row["variant_instance_id"]))
    return entries


def _require_run(run: RunOutcomes) -> None:
    identity = run.run.get("identity")
    if (
        not isinstance(identity, dict)
        or not _text(identity.get("inputs_sha256"))
        or not _text(identity.get("split"))
        or "seed" not in identity
        or not _text(run.run.get("algorithm_fingerprint"))
        or not _text(run.run.get("run_fingerprint"))
    ):
        raise ReportError(run.label, "invalid_run_manifest")
    if run.run.get("method") != "agent":
        raise ReportError(run.label, "method_not_agent")
    if set(run.predictions) & set(run.failures):
        raise ReportError(run.label, "conflicting_outcomes")
    validate_references("prediction", list(run.predictions.values()), run.bids)


def _side(run: RunOutcomes, instance_id: str) -> tuple[str, Record | None, str | None]:
    if instance_id in run.predictions:
        return PREDICTION, run.predictions[instance_id], None
    if instance_id in run.failures:
        return TECHNICAL_FAILURE, None, run.failures[instance_id]
    return MISSING, None, None


def _side_row(state: str, record: Record | None, reason: str | None) -> Json:
    return {
        "outcome": state,
        "verdict": record.data["verdict"] if record is not None else None,
        "predicted_eids": sorted(record.data["predicted_eids"]) if record is not None else [],
        "failure_reason": reason,
    }


def _group_metrics(
    repeat: int,
    original: RunOutcomes,
    variant: RunOutcomes,
    entries: Sequence[Json],
    gold_index: Mapping[str, Record],
) -> Json:
    cohort = [entry for entry in entries if entry["source_instance_id"] in gold_index]
    scored: dict[str, Json] = {}
    rows: dict[str, dict[str, Json]] = {}
    for side, run, remap in (("before", original, False), ("after", variant, True)):
        if not cohort:
            break
        predictions: list[Record] = []
        failures: dict[str, str] = {}
        for entry in cohort:
            source = entry["source_instance_id"]
            key = entry["variant_instance_id"] if remap else source
            record = run.predictions.get(key)
            if record is not None:
                data = dict(record.data)
                data["instance_id"] = source
                predictions.append(Record(record.location, data))
            elif key in run.failures:
                failures[source] = run.failures[key]
        scored[side] = score_predictions(
            [gold_index[entry["source_instance_id"]] for entry in cohort],
            predictions,
            failures=failures,
        )
        rows[side] = {row["instance_id"]: row for row in scored[side]["per_instance"]}

    claims: list[Json] = []
    exclusions: list[Json] = []
    matched = unchanged = exact = 0
    jaccard_sum = 0.0
    for entry in entries:
        source = entry["source_instance_id"]
        variant_id = entry["variant_instance_id"]
        o_state, o_record, o_reason = _side(original, source)
        v_state, v_record, v_reason = _side(variant, variant_id)
        is_matched = o_record is not None and v_record is not None
        claim = {
            "source_instance_id": source,
            "variant_instance_id": variant_id,
            "gold_verdict": gold_index[source].data["verdict"] if source in gold_index else None,
            "matched": is_matched,
            "original": _side_row(o_state, o_record, o_reason),
            "variant": _side_row(v_state, v_record, v_reason),
            "verdict_unchanged": None,
            "exact_evidence_set_match": None,
            "evidence_jaccard": None,
            "verdict_correct_before": None,
            "verdict_correct_after": None,
            "evidence_precision_before": None,
            "evidence_precision_after": None,
            "evidence_recall_before": None,
            "evidence_recall_after": None,
        }
        if is_matched:
            matched += 1
            o_eids = set(o_record.data["predicted_eids"])
            v_eids = set(v_record.data["predicted_eids"])
            claim["verdict_unchanged"] = (
                o_record.data["verdict"] == v_record.data["verdict"]
            )
            claim["exact_evidence_set_match"] = o_eids == v_eids
            claim["evidence_jaccard"] = jaccard(o_eids, v_eids)
            unchanged += claim["verdict_unchanged"]
            exact += claim["exact_evidence_set_match"]
            jaccard_sum += claim["evidence_jaccard"]
        else:
            exclusions.append(
                {
                    "source_instance_id": source,
                    "variant_instance_id": variant_id,
                    "original": {"outcome": o_state, "failure_reason": o_reason},
                    "variant": {"outcome": v_state, "failure_reason": v_reason},
                }
            )
        if source in gold_index:
            claim.update(
                {
                    "verdict_correct_before": rows["before"][source]["verdict_correct"],
                    "verdict_correct_after": rows["after"][source]["verdict_correct"],
                    "evidence_precision_before": _reported(rows["before"][source]["evidence"]["precision"])["value"],
                    "evidence_precision_after": _reported(rows["after"][source]["evidence"]["precision"])["value"],
                    "evidence_recall_before": _reported(rows["before"][source]["evidence"]["recall"])["value"],
                    "evidence_recall_after": _reported(rows["after"][source]["evidence"]["recall"])["value"],
                }
            )
        claims.append(claim)

    empty = {"numerator": 0, "denominator": 0, "value": None}

    def side_ratio(side: str, *path: str) -> Json:
        if side not in scored:
            return dict(empty)
        value: Any = scored[side]
        for key in path:
            value = value[key]
        return _reported(value)

    accuracy_before = side_ratio("before", "verdict", "accuracy")
    accuracy_after = side_ratio("after", "verdict", "accuracy")
    precision_before = side_ratio("before", "evidence", "micro", "precision")
    precision_after = side_ratio("after", "evidence", "micro", "precision")
    recall_before = side_ratio("before", "evidence", "micro", "recall")
    recall_after = side_ratio("after", "evidence", "micro", "recall")
    return {
        "repeat": repeat,
        "n_expected": len(entries),
        "n_matched": matched,
        "n_excluded": len(exclusions),
        "n_gold_cohort": len(cohort),
        "verdict_unchanged": _ratio(unchanged, matched),
        "exact_evidence_set_match": _ratio(exact, matched),
        "mean_jaccard": jaccard_sum / matched if matched else None,
        "accuracy_before": accuracy_before,
        "accuracy_after": accuracy_after,
        "accuracy_delta": _delta(accuracy_before["value"], accuracy_after["value"]),
        "evidence_precision_before": precision_before,
        "evidence_precision_after": precision_after,
        "evidence_precision_delta": _delta(precision_before["value"], precision_after["value"]),
        "evidence_recall_before": recall_before,
        "evidence_recall_after": recall_after,
        "evidence_recall_delta": _delta(recall_before["value"], recall_after["value"]),
        "exclusions": exclusions,
        "claims": claims,
    }


def build_robustness_report(
    repeats: Sequence[tuple[RunOutcomes, RunOutcomes]],
    *,
    manifest: Mapping[str, Mapping[str, Any]],
    gold: Collection[Record],
    gold_sha256: str,
    submission_repeat: int | None = None,
) -> Json:
    """Compare paired original/variant runs per transformation and repeat."""
    if not repeats:
        raise ReportError("report", "no_repeats")
    if not manifest:
        raise ReportError("manifest", "empty_manifest")
    if submission_repeat is not None and not 1 <= submission_repeat <= len(repeats):
        raise ReportError("submission_repeat", "invalid_submission_repeat")
    entries = _manifest_entries(manifest)
    sources = {entry["source_instance_id"] for entry in entries}
    variant_ids = {entry["variant_instance_id"] for entry in entries}

    gold_rows = tuple(gold)
    validate_final_gold(gold_rows)
    validate_instance_ids(gold_rows)
    gold_index = {record.data["instance_id"]: record for record in gold_rows}
    validate_references("annotation", gold_rows, repeats[0][0].bids)

    fingerprints: set[str] = set()
    algorithm = None
    for original, variant in repeats:
        for run in (original, variant):
            _require_run(run)
            if run.run["run_fingerprint"] in fingerprints:
                raise ReportError(run.label, "reused_run")
            fingerprints.add(run.run["run_fingerprint"])
            if algorithm is None:
                algorithm = run.run["algorithm_fingerprint"]
            elif run.run["algorithm_fingerprint"] != algorithm:
                raise ReportError(run.label, "algorithm_drift")

    for repeat, (original, variant) in enumerate(repeats, 1):
        if original.run["identity"]["seed"] != variant.run["identity"]["seed"]:
            raise ReportError(f"repeat {repeat}", "seed_mismatch")
        if original.run["identity"]["split"] != variant.run["identity"]["split"]:
            raise ReportError(f"repeat {repeat}", "split_mismatch")
        if uncovered := sources - set(original.bids):
            raise ReportError(
                original.label,
                "incomplete_original_inputs: " + ", ".join(sorted(uncovered)),
            )
        if uncovered := variant_ids - set(variant.bids):
            raise ReportError(
                variant.label,
                "incomplete_variant_inputs: " + ", ".join(sorted(uncovered)),
            )
        if unexpected := set(variant.bids) - variant_ids:
            raise ReportError(
                variant.label, "unexpected_id: " + ", ".join(sorted(unexpected))
            )
        if unexpected := set(original.bids) & variant_ids:
            raise ReportError(
                original.label, "unexpected_id: " + ", ".join(sorted(unexpected))
            )

    original_inputs = {pair[0].run["identity"]["inputs_sha256"] for pair in repeats}
    variant_inputs = {pair[1].run["identity"]["inputs_sha256"] for pair in repeats}
    if len(original_inputs) != 1 or len(variant_inputs) != 1:
        raise ReportError("report", "inconsistent_inputs")

    grouped: dict[str, list[Json]] = defaultdict(list)
    for entry in entries:
        grouped[entry["transformation"]].append(entry)
    return {
        "n_repeats": len(repeats),
        "n_manifest_entries": len(entries),
        "algorithm_fingerprint": algorithm,
        "submission_repeat": submission_repeat,
        "original_inputs_sha256": next(iter(original_inputs)),
        "variant_inputs_sha256": next(iter(variant_inputs)),
        "gold_sha256": gold_sha256,
        "runs": [
            {
                "repeat": index,
                "seed": original.run["identity"]["seed"],
                "original": original.label,
                "variant": variant.label,
            }
            for index, (original, variant) in enumerate(repeats, 1)
        ],
        "gold": {
            "n_records": len(gold_index),
            "missing_sources": sorted(sources - gold_index.keys()),
        },
        "transformations": {
            name: {
                "n_manifest_entries": len(group),
                "per_repeat": [
                    _group_metrics(index, original, variant, group, gold_index)
                    for index, (original, variant) in enumerate(repeats, 1)
                ],
            }
            for name, group in sorted(grouped.items())
        },
    }
