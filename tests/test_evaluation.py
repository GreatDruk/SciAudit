import pytest

from src.evaluation import (
    score_predictions,
    validate_final_gold,
)
from src.validation import DataValidationError, Record


def annotation(instance_id: str, verdict: str, *bids: str, **fields: object) -> Record:
    return Record(
        f"gold:{instance_id}",
        {
            "instance_id": instance_id,
            "verdict": verdict,
            "supporting_eids": list(bids),
            "method": "final",
            "reviewer_id": "student_02",
            "annotator_id": "student_01",
            "review_status": "agreed",
            **fields,
        },
    )


def prediction(instance_id: str, verdict: str, *bids: str) -> Record:
    return Record(
        f"pred:{instance_id}",
        {"instance_id": instance_id, "verdict": verdict, "predicted_eids": list(bids)},
    )


def test_predictions_count_all_gold_and_group_by_paper() -> None:
    gold = (
        annotation("a", "warranted", "1", "2"),
        annotation("b", "overclaimed", "3"),
        annotation("c", "warranted", "4"),
        annotation("d", "insufficient"),
    )
    predictions = (
        prediction("b", "warranted", "3"),
        prediction("a", "warranted", "2", "5", "6"),
    )
    report = score_predictions(
        gold,
        predictions,
        failures={"d": "timeout"},
        papers={"a": "p1", "b": "p2", "c": "p1", "d": "p2", "e": "p3"},
    )
    verdict = report["verdict"]
    assert verdict["correct_count"] == 1
    assert verdict["incorrect_count"] == 3
    assert verdict["missing_count"] == verdict["technical_failure_count"] == 1
    assert verdict["accuracy"] == {"numerator": 1, "denominator": 4, "value": 0.25}
    assert verdict["confusion_gold_by_outcome"]["warranted"] == {
        "warranted": 1,
        "overclaimed": 0,
        "contradicted": 0,
        "insufficient": 0,
        "missing": 1,
        "technical_failure": 0,
    }
    assert verdict["confusion_gold_by_outcome"]["overclaimed"]["warranted"] == 1
    assert (
        verdict["confusion_gold_by_outcome"]["insufficient"]["technical_failure"] == 1
    )
    assert verdict["per_class"]["warranted"]["precision"]["value"] == 0.5
    assert verdict["per_class"]["warranted"]["recall"]["value"] == 0.5
    assert verdict["macro_f1"]["value"] == pytest.approx(1 / 6)
    assert verdict["macro_f1_classes"] == ["warranted", "overclaimed", "insufficient"]
    assert verdict["per_class"]["contradicted"]["f1"]["denominator"] == 0

    evidence = report["evidence"]
    for name in ("precision", "recall", "f1"):
        assert evidence["micro"][name]["value"] == 0.5
    assert evidence["macro"]["precision"]["value"] == pytest.approx((1 / 3 + 1) / 4)
    assert evidence["macro"]["recall"]["value"] == pytest.approx((1 / 2 + 1) / 4)
    assert evidence["macro"]["f1"]["value"] == pytest.approx((2 / 5 + 1) / 4)
    assert evidence["exact_set_match"]["value"] == 0.25
    assert [row["outcome"] for row in report["per_instance"]] == [
        "warranted",
        "warranted",
        "missing",
        "technical_failure",
    ]
    assert report["per_instance"][3]["failure_reason"] == "timeout"
    assert report["per_paper"]["p1"]["verdict"]["accuracy"]["value"] == 0.5
    assert report["per_paper"]["p2"]["verdict"]["accuracy"]["value"] == 0
    assert report["unscored_input_ids"] == ["e"]


@pytest.mark.parametrize(
    ("expected", "predicted", "exact"),
    [
        ((), (), True),
        ((), ("1",), False),
        (("1",), (), False),
        (("1", "2"), ("2", "1"), True),
    ],
)
def test_evidence_empty_sets_and_order(
    expected: tuple[str, ...], predicted: tuple[str, ...], exact: bool
) -> None:
    report = score_predictions(
        [annotation("a", "insufficient", *expected)],
        [prediction("a", "insufficient", *predicted)],
    )
    assert report["per_instance"][0]["exact_evidence_set_match"] is exact
    for group in ("micro", "macro"):
        for score in report["evidence"][group].values():
            assert score["value"] == int(exact)


def test_missing_empty_evidence_case_never_scores_as_an_exact_match() -> None:
    report = score_predictions(
        [annotation("a", "insufficient"), annotation("b", "insufficient")],
        [prediction("a", "insufficient")],
    )
    assert report["evidence"]["micro"]["f1"] == {
        "numerator": 0,
        "denominator": 0,
        "value": 0,
    }
    assert report["evidence"]["macro"]["f1"]["value"] == 0.5
    assert report["evidence"]["exact_set_match"]["value"] == 0.5


def test_verdict_macro_f1_includes_predicted_only_classes() -> None:
    report = score_predictions(
        [annotation("a", "warranted", "1"), annotation("b", "warranted", "1")],
        [prediction("a", "warranted", "1"), prediction("b", "contradicted", "1")],
    )["verdict"]
    assert report["macro_f1_classes"] == ["warranted", "contradicted"]
    assert report["macro_f1"]["value"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("gold_ids", "prediction_ids", "failures", "message"),
    [
        ((), (), {}, "no gold"),
        (("a", "a"), (), {}, "duplicate instance_id"),
        (("a",), ("a", "a"), {}, "duplicate instance_id"),
        (("a",), ("x",), {}, "prediction instance_id.*absent from gold: x"),
        (("a",), (), {"x": "timeout"}, "failure instance_id.*absent from gold: x"),
        (("a",), ("a",), {"a": "timeout"}, "both prediction and technical failure"),
    ],
)
def test_prediction_invalid_cohorts(
    gold_ids: tuple[str, ...],
    prediction_ids: tuple[str, ...],
    failures: dict[str, str],
    message: str,
) -> None:
    with pytest.raises(DataValidationError, match=message):
        score_predictions(
            [annotation(i, "insufficient") for i in gold_ids],
            [prediction(i, "insufficient") for i in prediction_ids],
            failures=failures,
        )


def test_prediction_rejects_substantive_verdict_without_evidence() -> None:
    with pytest.raises(DataValidationError, match="requires non-empty predicted_eids"):
        score_predictions(
            [annotation("a", "insufficient")], [prediction("a", "warranted")]
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"method": "manual"},
        {"reviewer_id": None},
        {"reviewer_id": "student_01"},
        {"review_status": "draft"},
    ],
)
def test_gold_requires_independent_final_review(fields: dict[str, object]) -> None:
    with pytest.raises(DataValidationError, match="gold"):
        validate_final_gold([annotation("a", "insufficient", **fields)])
