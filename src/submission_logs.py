"""Verify the public trace and verdict summaries of a submitted run."""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from . import run_files
from .evaluation import VERDICTS
from .validation import Record

VERDICT_STAGES = {
    "verification",
    "self_check_assessment",
    "self_check_comparison",
    "final_verification",
}


def validate_trace(
    record: Record,
    outcome: Record,
    bids: Mapping[str, Collection[str]],
    settings: Mapping,
) -> dict[str, dict]:
    """Check a sanitized trace against its outcome and the cited paper."""
    data = record.data
    instance = data["instance_id"]
    stages = data.get("stages")
    error = run_files.RunError(record.location, "invalid_submission_trace")
    if not isinstance(stages, list) or not stages or not all(isinstance(s, dict) for s in stages):
        raise error
    names = tuple(stage.get("stage") for stage in stages)
    method = settings["method"]
    expected = ("baseline",) if method == "baseline" else run_files.AGENT_STAGES[:len(stages)]
    if names != expected or any("reason" in stage for stage in stages[:-1]):
        raise error
    wrapped_stages = [{"trace": stage, "reason": stage.get("reason")} for stage in stages]
    wrapped = {"instance_id": instance, "stages": wrapped_stages}
    if run_files.safe_trace(wrapped, bids) != data:
        raise error
    for stage in stages:
        context = stage.get("context_bids")
        count = stage.get("content_calls")
        if context is None or count not in (0, 1) or len(context) != len(set(context)):
            raise error
        if not count and context or stage["stage"] in run_files.RETRIEVAL_STAGES and count:
            raise error
        if "reason" not in stage and stage["stage"] not in run_files.RETRIEVAL_STAGES and count != 1:
            raise error
    if stages[-1].get("reason") != outcome.data.get("reason"):
        raise error
    if method == "agent":
        self_check = settings["self_check"]
        can_refine = settings["iterative_retrieval"] and settings["agent_max_iterations"] > 0
        minimum = 5 if self_check else 3
        maximum = 7 if self_check and can_refine else minimum
        if len(stages) > maximum or ("reason" not in outcome.data and len(stages) < minimum):
            raise error
    answering = stages[-2] if names[-1] == "iterative_retrieval" else stages[-1]
    if not set(outcome.data.get("predicted_eids", ())) <= set(answering["context_bids"]):
        raise error
    return dict(zip(names, stages, strict=True))


def validate_decisions(
    record: Record, outcome: Record, stages: Mapping[str, dict],
) -> None:
    """Link the separately published verdicts to their stages and final answer."""
    data = record.data
    error = run_files.RunError(record.location, "invalid_submission_decisions")
    allowed = {"instance_id", "predictions", "comparison_decision", "reason_summary"}
    predictions = data.get("predictions")
    if data.keys() - allowed or not isinstance(predictions, dict):
        raise error
    comparison = data.get("comparison_decision")
    comparison_succeeded = _has_verdict(stages, "self_check_comparison")
    if comparison_succeeded != (comparison in ("retain", "revise", "search")):
        raise error
    if not comparison_succeeded and "comparison_decision" in data:
        raise error
    note = data.get("reason_summary")
    if "reason_summary" in data and (
        not isinstance(note, str) or not note.strip() or len(note) > 400
    ):
        raise error
    for name, prediction in predictions.items():
        if name not in VERDICT_STAGES or name not in stages or "reason" in stages[name]:
            raise error
        if not isinstance(prediction, dict) or prediction.keys() != {"verdict", "predicted_eids"}:
            raise error
        eids = prediction["predicted_eids"]
        allowed_bids = stages[name].get("context_bids", ())
        if (
            prediction["verdict"] not in VERDICTS
            or not isinstance(eids, list)
            or not all(isinstance(bid, str) and bid in allowed_bids for bid in eids)
            or len(set(eids)) != len(eids)
        ):
            raise error
    if (
        _has_verdict(stages, "verification") and "verification" not in predictions
        or _has_verdict(stages, "self_check_assessment") and "self_check_assessment" not in predictions
    ):
        raise error
    if "reason" not in outcome.data:
        answering = next((name for name in reversed(tuple(stages)) if name in VERDICT_STAGES), None)
        if predictions.get(answering) != {
            "verdict": outcome.data["verdict"], "predicted_eids": outcome.data["predicted_eids"]
        }:
            raise error
        preliminary = predictions.get("verification")
        if preliminary is not None and preliminary["verdict"] != outcome.data["verdict"] and not note:
            raise error


def index_records(
    records: Sequence[Record], expected: Mapping[str, object], path: Path,
) -> dict[str, Record]:
    """Require one record for each recorded claim, with no extras."""
    indexed = {}
    for record in records:
        instance = record.data.get("instance_id")
        if not isinstance(instance, str) or instance not in expected or instance in indexed:
            raise run_files.RunError(record.location, "unexpected_or_duplicate_submission_record")
        indexed[instance] = record
    if indexed.keys() != expected.keys():
        raise run_files.RunError(path, "incomplete_submission_records")
    return indexed


def _has_verdict(stages: Mapping[str, dict], name: str) -> bool:
    return name in stages and "reason" not in stages[name]
