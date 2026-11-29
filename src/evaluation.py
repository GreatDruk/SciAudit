"""Compute verdict, evidence, ranking, and human correction metrics."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import mean, median
from typing import TypedDict

from .validation import (
    EVIDENCE_FIELDS,
    DataValidationError,
    JsonObject,
    Record,
    validate_instance_ids,
)

VERDICTS = ("warranted", "overclaimed", "contradicted", "insufficient")
MISSING = "missing"
TECHNICAL_FAILURE = "technical_failure"


class Ratio(TypedDict):
    numerator: int | float
    denominator: int
    value: float | None


def _ratio(
    numerator: int | float, denominator: int, *, empty: float | None = 0.0
) -> Ratio:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else empty,
    }


def _average(values: Iterable[float], count: int) -> Ratio:
    return _ratio(math.fsum(values), count, empty=None)


def validate_final_gold(records: Collection[Record]) -> None:
    """Require final annotations reviewed by a second person per the assignment."""
    for record in records:
        data = record.data
        if data["method"] != "final":
            raise DataValidationError(
                f"{record.location}: gold must have method 'final'"
            )
        reviewer = data["reviewer_id"]
        if (
            not reviewer
            or not reviewer.strip()
            or reviewer.strip() == data["annotator_id"].strip()
            or data["review_status"] not in {"agreed", "resolved"}
        ):
            raise DataValidationError(
                f"{record.location}: gold requires a second reviewer and status "
                "'agreed' or 'resolved'"
            )


def _index_outcomes(kind: str, records: Collection[Record]) -> dict[str, Record]:
    validate_instance_ids(records)
    field = EVIDENCE_FIELDS[kind]
    for record in records:
        if record.data["verdict"] != "insufficient" and not record.data[field]:
            raise DataValidationError(
                f"{record.location}: {record.data['verdict']!r} requires non-empty {field}"
            )
    return {record.data["instance_id"]: record for record in records}


@dataclass(frozen=True)
class _Evidence:
    hits: int
    predicted: int
    gold: int
    exact: bool

    def scores(self) -> dict[str, Ratio]:
        empty = float(self.exact and self.gold == self.predicted == 0)
        return {
            "precision": _ratio(self.hits, self.predicted, empty=empty),
            "recall": _ratio(self.hits, self.gold, empty=empty),
            "f1": _ratio(2 * self.hits, self.predicted + self.gold, empty=empty),
        }


@dataclass(frozen=True)
class _ScoredAnswer:
    instance_id: str
    paper_id: str | None
    gold_verdict: str
    outcome: str
    evidence: _Evidence
    failure_reason: str | None

    @classmethod
    def compare(
        cls,
        instance_id: str,
        gold: Record,
        prediction: Record | None,
        paper_id: str | None,
        failure_reason: str | None,
    ) -> _ScoredAnswer:
        expected = set(gold.data["supporting_eids"])
        predicted = set(prediction.data["predicted_eids"]) if prediction else set()
        outcome = MISSING if failure_reason is None else TECHNICAL_FAILURE
        if prediction:
            outcome = prediction.data["verdict"]
        return cls(
            instance_id,
            paper_id,
            gold.data["verdict"],
            outcome,
            _Evidence(
                len(expected & predicted),
                len(predicted),
                len(expected),
                prediction is not None and expected == predicted,
            ),
            failure_reason,
        )

    def report(self) -> JsonObject:
        return {
            "instance_id": self.instance_id,
            "paper_id": self.paper_id,
            "gold_verdict": self.gold_verdict,
            "outcome": self.outcome,
            "verdict_correct": self.gold_verdict == self.outcome,
            "failure_reason": self.failure_reason,
            "exact_evidence_set_match": self.evidence.exact,
            "evidence": self.evidence.scores(),
        }


def _verdict_metrics(answers: Sequence[_ScoredAnswer]) -> JsonObject:
    columns = (*VERDICTS, MISSING, TECHNICAL_FAILURE)
    confusion = {label: dict.fromkeys(columns, 0) for label in VERDICTS}
    for answer in answers:
        confusion[answer.gold_verdict][answer.outcome] += 1

    per_class = {}
    macro_labels = []
    macro_values = []
    for label in VERDICTS:
        hits = confusion[label][label]
        gold = sum(confusion[label].values())
        predicted = sum(row[label] for row in confusion.values())
        per_class[label] = {
            "gold_count": gold,
            "predicted_count": predicted,
            "precision": _ratio(hits, predicted),
            "recall": _ratio(hits, gold),
            "f1": _ratio(2 * hits, gold + predicted),
        }
        if gold + predicted:
            macro_labels.append(label)
            macro_values.append(2 * hits / (gold + predicted))

    correct = sum(confusion[label][label] for label in VERDICTS)
    return {
        "instance_count": len(answers),
        "correct_count": correct,
        "incorrect_count": len(answers) - correct,
        "missing_count": sum(row[MISSING] for row in confusion.values()),
        "technical_failure_count": sum(
            row[TECHNICAL_FAILURE] for row in confusion.values()
        ),
        "accuracy": _ratio(correct, len(answers)),
        "confusion_gold_by_outcome": confusion,
        "per_class": per_class,
        "macro_f1": _average(macro_values, len(macro_labels)),
        "macro_f1_classes": macro_labels,
    }


def _prediction_summary(answers: Sequence[_ScoredAnswer]) -> JsonObject:
    evidence = [answer.evidence for answer in answers]
    scores = [item.scores() for item in evidence]
    totals = _Evidence(
        sum(item.hits for item in evidence),
        sum(item.predicted for item in evidence),
        sum(item.gold for item in evidence),
        all(item.exact for item in evidence),
    )
    return {
        "verdict": _verdict_metrics(answers),
        "evidence": {
            "micro": totals.scores(),
            "macro": {
                name: _average(
                    (item[name]["value"] or 0.0 for item in scores), len(scores)
                )
                for name in ("precision", "recall", "f1")
            },
            "exact_set_match": _ratio(
                sum(item.exact for item in evidence), len(answers)
            ),
        },
    }


def score_predictions(
    gold: Collection[Record],
    predictions: Collection[Record],
    *,
    papers: Mapping[str, str] | None = None,
    failures: Mapping[str, str] | None = None,
) -> JsonObject:
    """Score schema-valid records on every gold instance, including absent outputs."""
    expected = _index_outcomes("annotation", gold)
    if not expected:
        raise DataValidationError("no gold annotations to score")
    received = _index_outcomes("prediction", predictions)
    failures = {} if failures is None else failures
    for ids, source in ((received.keys(), "prediction"), (failures.keys(), "failure")):
        extra = ids - expected.keys()
        if extra:
            raise DataValidationError(
                f"{source} instance_id(s) absent from gold: {', '.join(sorted(extra))}"
            )
    conflicts = received.keys() & failures.keys()
    if conflicts:
        raise DataValidationError(
            f"both prediction and technical failure for: {', '.join(sorted(conflicts))}"
        )
    if papers is not None and (unknown := expected.keys() - papers.keys()):
        raise DataValidationError(
            f"gold instance_id(s) absent from inputs: {', '.join(sorted(unknown))}"
        )

    answers = [
        _ScoredAnswer.compare(
            instance_id,
            record,
            received.get(instance_id),
            papers[instance_id] if papers is not None else None,
            failures.get(instance_id),
        )
        for instance_id, record in expected.items()
    ]
    by_paper: dict[str, list[_ScoredAnswer]] = defaultdict(list)
    for answer in answers:
        if answer.paper_id is not None:
            by_paper[answer.paper_id].append(answer)
    return {
        **_prediction_summary(answers),
        "per_instance": [answer.report() for answer in answers],
        "per_paper": {
            paper_id: _prediction_summary(group) for paper_id, group in by_paper.items()
        },
        "unscored_input_ids": sorted(papers.keys() - expected.keys())
        if papers is not None
        else [],
    }


def score_rankings(
    gold_evidence: Mapping[str, Collection[str]],
    rankings: Mapping[str, Sequence[str]],
    k: int,
) -> JsonObject:
    """Aggregate rankings fetched at this cutoff over evidence-bearing claims."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if gold_evidence.keys() != rankings.keys():
        raise DataValidationError("rankings and gold must have the same instance IDs")

    precision, recall, f1, reciprocal_ranks = [], [], [], []
    complete = 0
    empty_gold_ids = []
    per_instance = {}
    for instance_id, evidence in gold_evidence.items():
        ranking = rankings[instance_id]
        if len(ranking) > k or len(set(ranking)) != len(ranking):
            raise DataValidationError(
                f"{instance_id}: expected up to {k} unique ranked bids"
            )
        expected = set(evidence)
        positions = [rank for rank, bid in enumerate(ranking, 1) if bid in expected]
        hits = len(positions)
        per_instance[instance_id] = {
            "gold_count": len(expected),
            "returned_count": len(ranking),
            "hits": hits,
            "precision": _ratio(hits, k) if expected else None,
            "recall": _ratio(hits, len(expected)) if expected else None,
            "f1": _ratio(2 * hits, k + len(expected)) if expected else None,
            "reciprocal_rank": (1 / positions[0] if positions else 0.0)
            if expected
            else None,
            "complete_evidence": hits == len(expected) if expected else None,
        }
        if not expected:
            empty_gold_ids.append(instance_id)
            continue
        precision.append(hits / k)
        recall.append(hits / len(expected))
        f1.append(2 * hits / (k + len(expected)))
        reciprocal_ranks.append(1 / positions[0] if positions else 0.0)
        complete += hits == len(expected)

    count = len(precision)
    return {
        "instance_count": len(gold_evidence),
        "evidence_instance_count": count,
        "empty_gold_ids": sorted(empty_gold_ids),
        "precision": _average(precision, count),
        "recall": _average(recall, count),
        "f1": _average(f1, count),
        "mrr": _average(reciprocal_ranks, count),
        "complete_evidence_recall": _ratio(complete, count, empty=None),
        "per_instance": per_instance,
    }


def compare_corrections(
    raw: Collection[Record], corrected: Collection[Record]
) -> JsonObject:
    """Compare schema-valid raw predictions and human corrections by instance ID."""
    predictions = _index_outcomes("prediction", raw)
    annotations = _index_outcomes("annotation", corrected)
    for record in corrected:
        if record.data["method"] not in {"llm_corrected", "agent_corrected"}:
            raise DataValidationError(f"{record.location}: expected a human correction")

    matched = predictions.keys() & annotations.keys()
    verdict_changes = evidence_changes = answer_changes = rationale_changes = 0
    added = removed = 0
    for instance_id in sorted(matched):
        before = predictions[instance_id].data
        after = annotations[instance_id].data
        verdict_changed = before["verdict"] != after["verdict"]
        original = set(before["predicted_eids"])
        revised = set(after["supporting_eids"])
        evidence_changed = original != revised
        verdict_changes += verdict_changed
        evidence_changes += evidence_changed
        answer_changes += verdict_changed or evidence_changed
        rationale_changes += rationale_changed(
            before["rationale_short"], after["rationale"]
        )
        added += len(revised - original)
        removed += len(original - revised)

    minutes = [record.data["human_minutes"] for record in corrected]
    return {
        "matched_count": len(matched),
        "missing_raw_ids": sorted(annotations.keys() - predictions.keys()),
        "missing_corrected_ids": sorted(predictions.keys() - annotations.keys()),
        "changed_verdict_count": verdict_changes,
        "changed_evidence_set_count": evidence_changes,
        "changed_rationale_count": rationale_changes,
        "changed_rationale_fraction": _ratio(
            rationale_changes, len(matched), empty=None
        ),
        "added_evidence_id_count": added,
        "removed_evidence_id_count": removed,
        "corrected_answer_fraction": _ratio(answer_changes, len(matched), empty=None),
        "human_minutes": {
            "count": len(minutes),
            "mean": float(mean(minutes)) if minutes else None,
            "median": float(median(minutes)) if minutes else None,
        },
    }


def rationale_changed(raw: str, corrected: str) -> bool:
    """Detect textual edits while ignoring differences in whitespace."""
    return raw.split() != corrected.split()
