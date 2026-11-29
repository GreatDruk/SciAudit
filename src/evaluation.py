"""Compute verdict, evidence, ranking, and human correction metrics."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TypedDict

from .validation import JsonObject, Record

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
