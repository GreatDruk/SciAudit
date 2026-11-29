import json
from pathlib import Path

import pytest

from src.annotation import AnnotationSession, merge_annotations
from src.paper_loader import PaperLoader
from src.validation import DataValidationError

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "data/examples"
INPUTS = EXAMPLES / "inputs.jsonl"
ACTOR = "student_02"
CLAIM = "demo_01"
ANSWER = {
    "verdict": "warranted",
    "evidence": ["b003"],
    "rationale": "Checked the dataset and table.",
    "minutes": 1.25,
    "elapsed": 74,
    "time_confirmed": True,
}


def session(
    tmp_path: Path, records: Path = EXAMPLES, inputs: Path = INPUTS
) -> AnnotationSession:
    return AnnotationSession(
        PaperLoader(ROOT), inputs, records, tmp_path, {CLAIM: "Перевод"}
    )


def test_manual_ignores_all_annotation_sources_and_starts_blank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = session(tmp_path)

    def fail_if_read(*args: object) -> None:
        pytest.fail("Manual must not read annotation or prediction sources")

    monkeypatch.setattr(app, "_source", fail_if_read)
    before = app.state(ACTOR, "manual", CLAIM)
    assert before["phase"] == "form"
    assert before["context"] == {}
    assert before["draft"] is before["saved"] is None
    assert before["translation"] == "Перевод"
    assert [block["bid"] for block in app.blocks("SYNTH_P01")] == [
        f"b{i:03}" for i in range(1, 7)
    ]
    app.save(ACTOR, "manual", CLAIM, ANSWER, finish=True)
    record = json.loads(app.export(ACTOR, "manual"))
    assert record == {
        "instance_id": CLAIM,
        "method": "manual",
        "annotator_id": ACTOR,
        "reviewer_id": None,
        "review_status": "draft",
        "changes_from_raw": [],
        "supporting_eids": ["b003"],
        "verdict": "warranted",
        "rationale": ANSWER["rationale"],
        "human_minutes": 1.25,
    }


def test_draft_recovers_after_restart_and_is_private_to_participant(
    tmp_path: Path,
) -> None:
    draft = {"rationale": "Reading…", "evidence": ["b004"], "elapsed": 16}
    session(tmp_path).save(ACTOR, "manual", CLAIM, draft, finish=False)
    app = session(tmp_path)
    assert app.state(ACTOR, "manual", CLAIM)["draft"] == {
        **draft,
        "verdict": "",
        "minutes": None,
    }
    assert app.state("student_03", "manual", CLAIM)["draft"] is None
    assert app.state(ACTOR, "manual", CLAIM)["completed"] == []
    assert app.export(ACTOR, "manual") == b""
    app.save(ACTOR, "manual", CLAIM, ANSWER, finish=True)
    current = app.state(ACTOR, "manual", CLAIM)
    assert current["draft"] is None
    assert current["completed"] == [CLAIM]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"evidence": ["unknown"]}, "unknown bid"),
        ({"evidence": ["b003", "b003"]}, "duplicate evidence"),
        ({"evidence": []}, "requires non-empty"),
        ({"minutes": -1}, "non-negative time"),
        ({"minutes": None}, "confirm the actual"),
        ({"time_confirmed": False}, "confirm the actual"),
        ({"rationale": " "}, "verdict and rationale"),
    ],
)
def test_manual_rejects_invalid_finished_records(
    tmp_path: Path, override: dict[str, object], message: str
) -> None:
    app = session(tmp_path)
    with pytest.raises(DataValidationError, match=message):
        app.save(ACTOR, "manual", CLAIM, {**ANSWER, **override}, finish=True)
    assert app.export(ACTOR, "manual") == b""


def test_finished_response_cannot_be_overwritten_across_sessions(
    tmp_path: Path,
) -> None:
    app = session(tmp_path)
    app.save(ACTOR, "manual", CLAIM, ANSWER, finish=True)
    original = app.export(ACTOR, "manual")
    with pytest.raises(DataValidationError, match="already finished"):
        session(tmp_path).save(
            ACTOR, "manual", CLAIM, {**ANSWER, "minutes": 2}, finish=True
        )
    app.save("student_03", "manual", CLAIM, {**ANSWER, "minutes": 3}, finish=True)
    assert app.export(ACTOR, "manual") == original
    assert json.loads(app.export("student_03", "manual"))["human_minutes"] == 3


def test_merge_orders_and_validates_two_participants_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    source = json.loads(INPUTS.read_text(encoding="utf-8"))
    inputs = tmp_path / "inputs.jsonl"
    inputs.write_text(
        json.dumps(source)
        + "\n"
        + json.dumps({**source, "instance_id": "demo_02"})
        + "\n",
        encoding="utf-8",
    )
    app = session(tmp_path, inputs=inputs)
    app.save(ACTOR, "manual", CLAIM, ANSWER, finish=True)
    app.save("student_03", "manual", "demo_02", ANSWER, finish=True)
    exports = [tmp_path / "two.jsonl", tmp_path / "one.jsonl"]
    exports[0].write_bytes(app.export("student_03", "manual"))
    exports[1].write_bytes(app.export(ACTOR, "manual"))
    merged = tmp_path / "merged.jsonl"
    assert merge_annotations(app.loader, inputs, "annotation", exports, merged) == 2
    actual = merged.read_bytes()
    assert actual == exports[1].read_bytes() + exports[0].read_bytes()
    with pytest.raises(DataValidationError, match="already exists"):
        merge_annotations(app.loader, inputs, "annotation", exports, merged)
    assert merged.read_bytes() == actual
    with pytest.raises(DataValidationError, match="duplicate instance_id"):
        merge_annotations(
            app.loader,
            inputs,
            "annotation",
            [exports[0], exports[0]],
            tmp_path / "duplicates.jsonl",
        )
