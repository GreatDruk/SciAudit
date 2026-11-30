import json
import os
import shutil
import subprocess
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest
import pymupdf

from scripts.annotate import AnnotationServer
from src.annotation import AnnotationSession, json_data, merge_annotations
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


def test_review_reveals_author_only_after_persisted_independent_answer(
    tmp_path: Path,
) -> None:
    app = session(tmp_path)
    first = app.state(ACTOR, "review", CLAIM)
    assert first["phase"] == "form"
    assert first["context"] == {}
    assert app.state("student_01", "review", CLAIM)["phase"] == "unavailable"
    app.save(ACTOR, "review", CLAIM, ANSWER, finish=True)
    restarted = session(tmp_path)
    second = restarted.state(ACTOR, "review", CLAIM)
    assert second["phase"] == "review"
    assert second["context"]["blind"]["annotator_id"] == ACTOR
    assert second["context"]["author"]["annotator_id"] == "student_01"
    assert restarted.export(ACTOR, "review") == b""
    restarted.save(
        ACTOR,
        "review",
        CLAIM,
        {
            "note": "Checked against the source.",
            "agreed": False,
            "source_checked": True,
        },
        finish=True,
    )
    exported = json.loads(restarted.export(ACTOR, "review"))
    assert exported["reviewer_id"] == ACTOR
    assert exported["author_id"] == "student_01"
    assert exported["suggested_eids"] == ["b003"]
    assert "method" not in exported


def test_correction_records_only_actual_changes_and_leaves_raw_intact(
    tmp_path: Path,
) -> None:
    app = session(tmp_path)
    raw_path = EXAMPLES / "agent_raw.jsonl"
    original = raw_path.read_bytes()
    before = app.state(ACTOR, "agent_corrected", CLAIM)
    assert (
        before["context"]["raw"]
        == app.loader.schemas.read("prediction", raw_path)[0].data
    )
    app.save(
        ACTOR,
        "agent_corrected",
        CLAIM,
        {
            **ANSWER,
            "verdict": "overclaimed",
            "evidence": ["b002"],
        },
        finish=True,
    )
    exported = json.loads(app.export(ACTOR, "agent_corrected"))
    assert exported["changes_from_raw"] == [
        "verdict: warranted -> overclaimed",
        "supporting_eids: removed b003; added b002",
        "rationale: edited",
    ]
    assert raw_path.read_bytes() == original


def test_missing_workflow_data_is_explicit_and_does_not_create_a_result(
    tmp_path: Path,
) -> None:
    app = session(tmp_path, tmp_path / "missing")
    for mode in ("review", "llm_corrected", "agent_corrected", "final"):
        assert app.state(ACTOR, mode, CLAIM)["phase"] == "unavailable"
        with pytest.raises(DataValidationError, match="workflow input missing"):
            app.save(ACTOR, mode, CLAIM, ANSWER, finish=True)
        assert app.export(ACTOR, mode) == b""


def test_final_keeps_independent_reviewer_and_requires_resolution_for_changes(
    tmp_path: Path,
) -> None:
    app = session(tmp_path)
    assert app.state(ACTOR, "final", CLAIM)["phase"] == "unavailable"
    author = "student_01"
    with pytest.raises(DataValidationError, match="agreed with the reviewer"):
        app.save(
            author, "final", CLAIM, {**ANSWER, "verdict": "overclaimed"}, finish=True
        )
    app.save(
        author,
        "final",
        CLAIM,
        {
            **ANSWER,
            "verdict": "overclaimed",
            "resolved": True,
        },
        finish=True,
    )
    exported = json.loads(app.export(author, "final"))
    assert exported["method"] == "final"
    assert exported["reviewer_id"] == ACTOR
    assert exported["review_status"] == "resolved"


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


def test_loopback_serves_html_and_allows_same_origin_synthetic_workflow(
    tmp_path: Path,
) -> None:
    app = session(tmp_path)
    pdf = tmp_path / "synthetic.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.save(pdf)
    app.pdfs["SYNTH_P01"] = pdf
    with AnnotationServer(0, app) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:

            def request(path: str) -> bytes:
                with urlopen(server.origin + path, timeout=5) as response:
                    return response.read()

            try:
                html = request("/")
            except URLError as exc:
                if isinstance(exc.reason, PermissionError):
                    pytest.skip("The environment blocks local loopback connections")
                raise
            assert b"SciAudit" in html
            assert request("/pdf?paper_id=SYNTH_P01") == pdf.read_bytes()
            assert len(json.loads(request("/api/pdf?paper_id=SYNTH_P01"))["pages"]) == 1
            assert request("/pdf/page?paper_id=SYNTH_P01&number=1").startswith(
                b"\x89PNG\r\n\x1a\n"
            )
            assert (
                json.loads(request("/api/catalog"))["claims"][0]["instance_id"] == CLAIM
            )
            payload = json.dumps(
                {
                    "annotator": ACTOR,
                    "mode": "manual",
                    "instance_id": CLAIM,
                    "form": ANSWER,
                }
            ).encode()
            location = server.origin + "/api/finish"
            blocked = Request(
                location,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Origin": "https://example.org",
                },
            )
            with pytest.raises(HTTPError) as rejected:
                urlopen(blocked, timeout=5)
            assert rejected.value.code == 403
            allowed = Request(
                location,
                data=payload,
                headers={"Content-Type": "application/json", "Origin": server.origin},
            )
            with urlopen(allowed, timeout=5) as response:
                assert json.load(response) == {"saved": True}
            assert (
                json.loads(request(f"/api/export?annotator={ACTOR}&mode=manual"))[
                    "instance_id"
                ]
                == CLAIM
            )
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def final_session(tmp_path: Path) -> AnnotationSession:
    author = "student_01"
    source = json.loads(INPUTS.read_text(encoding="utf-8"))
    manual = json.loads((EXAMPLES / "manual.jsonl").read_text(encoding="utf-8"))
    review = json.loads((EXAMPLES / "reviews.jsonl").read_text(encoding="utf-8"))
    claims = [CLAIM, "demo_02", "demo_03"]
    reviews = [
        {
            **review,
            "agreed": False,
            "suggested_verdict": "contradicted",
            "suggested_eids": ["b001", "b002"],
            "note": "Check <strong>both blocks</strong>.",
        },
        {**review, "note": "Agreed after checking the source."},
        {
            **review,
            "agreed": False,
            "suggested_verdict": "insufficient",
            "suggested_eids": [],
            "note": "No evidence found.",
        },
    ]
    for name, rows in {
        "inputs": [source] * len(claims),
        "manual": [manual] * len(claims),
        "reviews": reviews,
    }.items():
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(
                json.dumps({**record, "instance_id": claim}) + "\n"
                for claim, record in zip(claims, rows, strict=True)
            ),
            encoding="utf-8",
        )
    for name in ("llm_raw.jsonl", "agent_raw.jsonl"):
        shutil.copyfile(EXAMPLES / name, tmp_path / name)
    app = session(tmp_path, tmp_path, tmp_path / "inputs.jsonl")
    app.save(
        author,
        "final",
        CLAIM,
        {**ANSWER, "verdict": "overclaimed", "evidence": ["b004"]},
        finish=False,
    )
    return app


def test_annotation_rendering_offline(final_session: AnnotationSession) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable for the offline rendering check")
    workflows = [
        ("student_01", "final", CLAIM),
        (ACTOR, "review", CLAIM),
        ("student_01", "final", "demo_02"),
        ("student_01", "final", "demo_03"),
        (ACTOR, "manual", CLAIM),
        (ACTOR, "llm_corrected", CLAIM),
        (ACTOR, "agent_corrected", CLAIM),
        (ACTOR, "llm_corrected", "demo_02"),
        (ACTOR, "agent_corrected", "demo_02"),
    ]
    states = [
        {"annotator": actor, "mode": mode, **final_session.state(actor, mode, claim)}
        for actor, mode, claim in workflows
    ]
    final_session.save(ACTOR, "review", CLAIM, ANSWER, finish=True)
    final_session.save(
        ACTOR,
        "review",
        CLAIM,
        {"agreed": False, "note": "Checked against the source.", "source_checked": True},
        finish=True,
    )
    states.append(
        {
            "annotator": ACTOR,
            "mode": "review",
            **final_session.state(ACTOR, "review", CLAIM),
        }
    )

    html = (ROOT / "scripts/annotation.html").read_text(encoding="utf-8")
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    harness = """
const nodes = new Map();
function element() {
  return {
    value: "", classList: {toggle() {}}, addEventListener() {}, setAttribute() {},
    get valueAsNumber() { return Number(this.value); },
    replaceChildren() {}, append() {},
    set innerHTML(value) { throw new Error("Expected text rendering"); }
  };
}
global.document = {
  getElementById(id) {
    if (!nodes.has(id)) nodes.set(id, element());
    return nodes.get(id);
  },
  createElement: element,
  createTextNode: element,
  createDocumentFragment: element
};
global.window = {addEventListener() {}};
global.location = {protocol: "file:"};
global.setInterval = () => {};
"""
    render = """
const states = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
article = {paper_id: "SYNTH_P01"};
catalog = {claims: states.map(state => state.claim)};
const views = states.map(state => {
  selected = {mode: state.mode, annotator: state.annotator};
  applyState(state);
  const context = el("context");
  return {
    text: context.textContent, hidden: context.hidden,
    answerHidden: el("answer").hidden, form: formValues()
  };
});
console.log(JSON.stringify(views));
"""
    result = subprocess.run(
        [node, "-e", harness + script + render],
        input=json_data(states).decode(),
        capture_output=True,
        check=False,
        encoding="utf-8",
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    (
        proposed, blind, absent, empty, manual, llm, agent, no_llm, no_agent, saved_review
    ) = json.loads(result.stdout)
    assert not proposed["hidden"]
    assert proposed["text"].splitlines()[-1] == (
        "Ревью · Расхождения · Предложенный вердикт: contradicted · "
        "Предложенные Evidence ID: b001, b002 · Check <strong>both blocks</strong>."
    )
    assert proposed["form"]["verdict"] == "overclaimed"
    assert proposed["form"]["evidence"] == ["b004"]
    assert not proposed["form"]["resolved"]
    assert blind["hidden"]
    assert blind["text"] == ""
    assert not absent["hidden"]
    assert absent["text"].splitlines()[-1] == (
        "Ревью · Согласие · Agreed after checking the source."
    )
    assert empty["text"].splitlines()[-1] == (
        "Ревью · Расхождения · Предложенный вердикт: insufficient · No evidence found."
    )
    assert manual["hidden"] and manual["text"] == ""
    for view in (manual, blind):
        assert not view["answerHidden"]
        assert view["form"]["verdict"] == view["form"]["rationale"] == ""
        assert view["form"]["evidence"] == []
    for view, state in zip((llm, agent), states[5:7], strict=True):
        raw = state["context"]["raw"]
        assert not view["answerHidden"]
        assert view["form"]["verdict"] == raw["verdict"]
        assert view["form"]["evidence"] == raw["predicted_eids"]
        assert view["form"]["rationale"] == raw["rationale_short"]
    for view, raw_file in ((no_llm, "llm_raw.jsonl"), (no_agent, "agent_raw.jsonl")):
        assert not view["hidden"] and raw_file in view["text"]
        assert view["answerHidden"]
        assert view["form"]["verdict"] == "" and view["form"]["evidence"] == []
    assert saved_review["text"] == "Сохранено · Расхождения · Checked against the source."
    with pytest.raises(DataValidationError, match="agreed with the reviewer"):
        final_session.save("student_01", "final", CLAIM, proposed["form"], finish=True)
    final_session.save(
        "student_01", "final", CLAIM, {**proposed["form"], "resolved": True}, finish=True
    )
    saved = json.loads(final_session.export("student_01", "final"))
    assert saved["verdict"] == "overclaimed"
    assert saved["supporting_eids"] == ["b004"]
    assert saved["review_status"] == "resolved"


def test_loopback_browser_renders_final_review(final_session: AnnotationSession) -> None:
    # Point at a locally started WebDriver, e.g. geckodriver on port 4444.
    port = os.environ.get("SCIAUDIT_WEBDRIVER_PORT")
    if not port:
        pytest.skip("Set SCIAUDIT_WEBDRIVER_PORT for a local WebDriver and browser")

    def webdriver(method: str, path: str, data: dict | None = None):
        request = Request(
            f"http://127.0.0.1:{int(port)}{path}",
            data=json.dumps(data).encode() if data is not None else None,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urlopen(request, timeout=40) as response:
            return json.load(response)["value"]

    with AnnotationServer(0, final_session) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            driver = webdriver("POST", "/session", {"capabilities": {"alwaysMatch": {}}})
            path = f"/session/{driver['sessionId']}"
            try:
                webdriver("POST", path + "/url", {"url": server.origin})
                rendered = webdriver(
                    "POST",
                    path + "/execute/async",
                    {
                        "args": [],
                        "script": """
const done = arguments[0];
(async () => {
  const deadline = Date.now() + 5000;
  while (!selected || switching) {
    if (Date.now() > deadline) throw new Error("Annotation Tool did not start");
    await new Promise(resolve => setTimeout(resolve, 25));
  }
  function visibleReview() {
    const panel = el("context");
    if (!panel.checkVisibility({visibilityProperty: true}) || panel.querySelector("strong")) {
      throw new Error("Expected a visible plain-text review");
    }
    return panel.innerText.split("\\n").at(-1);
  }
  el("annotator").value = "student_01";
  el("mode").value = "final";
  await activate();
  const proposed = visibleReview();
  el("claim").value = "demo_02";
  await activate();
  const absent = visibleReview();
  el("claim").value = "demo_01";
  await activate();
  await finish();
  if (phase !== "form" || !el("status").classList.contains("error")) {
    throw new Error("Final saved without explicit resolution");
  }
  el("resolved").click();
  await finish();
  if (phase !== "saved") throw new Error(el("status").textContent);
  return {proposed, absent};
})().then(done, error => done({error: String(error)}));
""",
                    },
                )
                assert "error" not in rendered, rendered
                assert rendered["proposed"] == (
                    "Ревью · Расхождения · Предложенный вердикт: contradicted · "
                    "Предложенные Evidence ID: b001, b002 · Check <strong>both blocks</strong>."
                )
                assert rendered["absent"] == "Ревью · Согласие · Agreed after checking the source."
                saved = json.loads(final_session.export("student_01", "final"))
                assert saved["verdict"] == "overclaimed"
                assert saved["supporting_eids"] == ["b004"]
                assert saved["review_status"] == "resolved"
            finally:
                webdriver("DELETE", path)
        finally:
            server.shutdown()
            thread.join()
