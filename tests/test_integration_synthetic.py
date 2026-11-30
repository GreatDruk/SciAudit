"""Offline smoke tests at the public SciAudit CLI boundaries."""

import errno
import json
import shutil
import subprocess
import sys
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest

from run import (
    ANALYSIS_PROMPT,
    ASSESSMENT_PROMPT,
    BASELINE_PROMPT,
    EXAMPLE_ANALYSIS,
    EXAMPLE_ANSWER,
    FINAL_VERIFICATION_PROMPT,
    SELF_CHECK_PROMPT,
    VERIFICATION_PROMPT,
)
from src.self_check import with_query_limit
from src.annotation import AnnotationSession, json_data
from src.paper_loader import PaperLoader

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "data/examples"
INPUT = EXAMPLES / "inputs.jsonl"
GOLD = EXAMPLES / "final_annotations.jsonl"
INSTANCE = "demo_01"
AGENT_STAGES = (
    "analysis", "retrieval", "verification", "self_check_assessment",
    "self_check_comparison",
)


def cli(script, *args, status=0):
    result = subprocess.run(
        [sys.executable, "-B", script, *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == status, result.stdout + result.stderr
    return result


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def run_cli(base, method, name, *options, failed=False):
    prediction = base / f"{name}.jsonl"
    export = base / f"{name}.sanitized.jsonl"
    parent = base / "runs"
    args = (
        "--method", method, "--split", "synthetic", "--input", INPUT,
        "--output", prediction, "--sanitized-export", export, *options,
    )
    result = cli("run.py", *args, "--log-dir", parent, status=int(failed))
    _, separator, reported_dir = result.stdout.strip().partition("Logs: ")
    assert separator, result.stdout + result.stderr
    directory = Path(reported_dir)
    assert directory.parent == parent.resolve()
    assert directory.name.startswith(f"{method}-")
    return prediction, export, directory, args


def verify_run(run, method, stages, calls, *, failure=None, backend="fake"):
    prediction, export, directory, _ = run
    failures = prediction.with_suffix(".failures.jsonl")
    manifest = json.loads((directory / "run.json").read_bytes())
    assert (manifest["method"], manifest["backend"]) == (method, backend)
    assert manifest["identity"]["inputs_sha256"] == sha256(INPUT.read_bytes()).hexdigest()
    assert manifest["config"]["split"] == "synthetic"
    assert manifest["processed"] == 1
    assert (manifest["written"], manifest["failed"]) == (int(failure is None), int(failure is not None))
    assert manifest["content_calls"] == calls
    assert manifest["transport_attempts"] == (calls if backend == "openai" else 0)
    assert manifest["format_repairs"] == 0
    trace, = rows(export)
    assert trace["instance_id"] == INSTANCE
    assert tuple(stage["stage"] for stage in trace["stages"]) == stages
    assert sum(stage["content_calls"] for stage in trace["stages"]) == calls
    assert (directory / "trace.jsonl").stat().st_size > 0
    if failure:
        assert rows(prediction) == []
        assert rows(failures) == [{"instance_id": INSTANCE, "reason": failure}]
    else:
        answer, = rows(prediction)
        assert answer["instance_id"] == INSTANCE
        assert rows(failures) == []
    validation = cli(
        "scripts/validate.py", "--kind", "prediction", "--path", prediction, "--inputs", INPUT,
    )
    assert f"OK ({int(failure is None)} records)" in validation.stdout
    scored = cli(
        "scripts/score.py", "--gold", GOLD, "--pred", prediction,
        "--inputs", INPUT, "--failures", failures,
    )
    score = json.loads(scored.stdout)
    assert score["verdict"]["accuracy"]["denominator"] == 1
    assert score["verdict"]["technical_failure_count"] == int(failure is not None)
    if failure:
        assert score["per_instance"][0]["failure_reason"] == failure
    return manifest


@pytest.fixture(scope="module")
def fake_runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("synthetic-cli")
    return {
        method: run_cli(base, method, name, "--backend", "fake", "--retrieval", "bm25")
        for method, name in (("baseline", "llm_raw"), ("agent", "agent_raw"))
    }


@pytest.mark.parametrize(
    ("method", "stages", "calls"), [("baseline", ("baseline",), 1), ("agent", AGENT_STAGES, 4)],
)
def test_fake_cli_validates_scores_and_resumes(fake_runs, method, stages, calls):
    run = fake_runs[method]
    verify_run(run, method, stages, calls)
    prediction, export, directory, args = run
    artifacts = (
        prediction, prediction.with_suffix(".failures.jsonl"), export,
        directory / "run.json", directory / "trace.jsonl",
    )
    before = [path.read_bytes() for path in artifacts]
    cli("run.py", *args, "--log-dir", directory, "--resume")
    rejected = cli("run.py", *args, "--log-dir", directory, "--resume", "--seed", 7, status=1)
    assert "resume_mismatch" in rejected.stderr
    assert [path.read_bytes() for path in artifacts] == before


@pytest.mark.parametrize(
    ("flag", "stages", "calls"),
    [
        ("--no-self-check", AGENT_STAGES[:3], 2),
        ("--no-iterative-retrieval", AGENT_STAGES, 4),
    ],
)
def test_fake_cli_agent_ablations(tmp_path, flag, stages, calls):
    run = run_cli(tmp_path, "agent", "agent_raw", "--backend", "fake", "--retrieval", "bm25", flag)
    config = verify_run(run, "agent", stages, calls)["config"]
    assert config[flag.removeprefix("--no-").replace("-", "_")] is False


def test_fake_cli_scores_a_technical_failure(tmp_path):
    run = run_cli(
        tmp_path, "baseline", "llm_raw", "--backend", "fake",
        "--context-budget-tokens", 1, failed=True,
    )
    verify_run(run, "baseline", ("baseline",), 0, failure="context_budget_exceeded")


@pytest.fixture
def loopback(tmp_path, monkeypatch):
    requests = []
    prediction = {**json.loads(EXAMPLE_ANSWER), "predicted_eids": ["b004"]}
    answers = {
        BASELINE_PROMPT: json.loads(EXAMPLE_ANSWER),
        with_query_limit(ANALYSIS_PROMPT, 4): json.loads(EXAMPLE_ANALYSIS),
        VERIFICATION_PROMPT: prediction,
        ASSESSMENT_PROMPT: prediction,
        with_query_limit(SELF_CHECK_PROMPT, 4): {
            "prediction": prediction,
            "review_reason": "Look for the scope limitation.",
            "search_queries": ["synthetic experiments other datasets"],
        },
        FINAL_VERIFICATION_PROMPT: {**prediction, "predicted_eids": ["b004", "b005"]},
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), request))
            answer = answers[request["messages"][0]["content"]]
            response = json.dumps({
                "model": "served-test-model",
                "choices": [{"message": {"content": json.dumps(answer)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 23, "completion_tokens": 11, "total_tokens": 34},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *args):
            pass

    try:
        server = HTTPServer(("127.0.0.1", 0), Handler)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM):
            pytest.skip(f"loopback bind denied by sandbox ({exc})")
        raise
    config = tmp_path / "provider.json"
    config.write_text(json.dumps({
        "backend": "openai", "model": "configured-test-model",
        "base_url": f"http://127.0.0.1:{server.server_port}/ticket15/v1",
        "provider_approved": True, "model_approved": True, "retries": 0,
        "api_key_env": "SCIAUDIT_TICKET15_TEST_KEY",
        "retrieval": {"mode": "bm25", "top_k": 1, "metadata_weight": 0, "rerank": False},
    }), encoding="utf-8")
    monkeypatch.setenv("SCIAUDIT_TICKET15_TEST_KEY", "loopback-only")
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield config, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_configured_loopback_routes_both_methods(tmp_path, loopback):
    config, requests = loopback
    agent_prompts = (
        with_query_limit(ANALYSIS_PROMPT, 4), VERIFICATION_PROMPT, ASSESSMENT_PROMPT,
        with_query_limit(SELF_CHECK_PROMPT, 4),
    )
    for method, name, flags, stages, prompts in (
        ("baseline", "llm_raw", (), ("baseline",), (BASELINE_PROMPT,)),
        ("agent", "agent_raw", (), (*AGENT_STAGES, "iterative_retrieval", "final_verification"),
         (*agent_prompts, FINAL_VERIFICATION_PROMPT)),
        ("agent", "no_iterative", ("--no-iterative-retrieval",), AGENT_STAGES, agent_prompts),
    ):
        requests.clear()
        run = run_cli(tmp_path, method, name, "--config", config, *flags)
        manifest = verify_run(run, method, stages, len(prompts), backend="openai")
        assert manifest["config"]["model"] == "configured-test-model"
        assert manifest["usage"]["total_tokens"] == 34 * len(prompts)
        assert [request["messages"][0]["content"] for _, _, request in requests] == list(prompts)
        for path, authorization, request in requests:
            assert path == "/ticket15/v1/chat/completions"
            assert authorization == "Bearer loopback-only"
            assert request["model"] == "configured-test-model"
            payload = json.loads(request["messages"][1]["content"])
            assert payload["claim"] == rows(INPUT)[0]["claim"]["text"]
            assert not payload.keys() & {"instance_id", "source_location", "supporting_eids"}
        if FINAL_VERIFICATION_PROMPT in prompts:
            payload = json.loads(requests[-1][2]["messages"][1]["content"])
            assert "b005" in {block["bid"] for block in payload["blocks"]}
        cli("run.py", *run[3], "--log-dir", run[2], "--resume")
        assert len(requests) == len(prompts)


@pytest.mark.parametrize(("method", "filename"), [("baseline", "llm_raw"), ("agent", "agent_raw")])
def test_checker_discovers_published_cli_run(fake_runs, tmp_path, method, filename):
    prediction, _, directory, _ = fake_runs[method]
    shutil.copyfile(INPUT, tmp_path / "inputs.jsonl")
    shutil.copyfile(EXAMPLES / "paper_sources.jsonl", tmp_path / "paper_sources.jsonl")
    shutil.copyfile(prediction, tmp_path / f"{filename}.jsonl")
    args = ("--data-dir", tmp_path)
    found = cli("scripts/check_submission.py", *args, "--runs-dir", directory.parent, status=1)
    assert "Incomplete:" in found.stdout
    assert "Invalid:" not in found.stdout
    missing = cli("scripts/check_submission.py", *args, "--runs-dir", tmp_path / "absent", status=1)
    assert f"no finalized {method} run" in missing.stdout


def test_annotation_workflow_accepts_cli_predictions(fake_runs, tmp_path):
    for prediction, _, _, _ in fake_runs.values():
        shutil.copyfile(prediction, tmp_path / prediction.name)
    for filename in ("manual.jsonl", "reviews.jsonl"):
        shutil.copyfile(EXAMPLES / filename, tmp_path / filename)
    session = AnnotationSession(PaperLoader(ROOT), INPUT, tmp_path, tmp_path / "drafts", {})
    for mode, method in (("llm_corrected", "baseline"), ("agent_corrected", "agent")):
        state = session.state("student_01", mode, INSTANCE)
        assert state["phase"] == "form"
        assert json.loads(json_data(state["context"]["raw"])) == rows(fake_runs[method][0])[0]
    assert session.state("student_01", "manual", INSTANCE)["phase"] == "form"
    review = session.state("student_02", "review", INSTANCE)
    assert review["phase"] == "form" and review["context"] == {}
    final = session.state("student_01", "final", INSTANCE)
    assert final["context"]["review"]["reviewer_id"] == "student_02"


def test_robustness_clis_build_variants_and_reject_baseline_report(fake_runs, tmp_path):
    format_path = tmp_path / "SYNTH_P01_format.json"
    paraphrases = tmp_path / "paraphrases.jsonl"
    paraphrases.write_text(json.dumps({
        "source_instance_id": INSTANCE,
        "paraphrase": "On Dataset A, Method Z attains an accuracy of 82.0%.",
    }) + "\n", encoding="utf-8")
    # Keep all paths project-relative even when pytest uses an external tmp_path.
    shutil.copyfile(EXAMPLES / "SYNTH_P01.json", tmp_path / "SYNTH_P01.json")
    local_input = tmp_path / "original.jsonl"
    local_input.write_text(json.dumps({**rows(INPUT)[0], "article_path": "SYNTH_P01.json"}) + "\n",
                           encoding="utf-8")
    cli("scripts/make_format_variant.py", "--root", tmp_path,
        "--paper", "SYNTH_P01.json", "--out", format_path)
    out = tmp_path / "robustness"
    cli(
        "scripts/build_robustness_inputs.py", "--root", tmp_path, "--inputs", local_input,
        "--paraphrases", paraphrases, "--format-map", f"SYNTH_P01={format_path.name}",
        "--out-dir", out, "--allow-fewer",
    )
    manifest = out / "manifest.jsonl"
    variants = rows(manifest)
    assert {row["transformation"] for row in variants} == {"claim_paraphrase", "article_format"}
    assert {row["variant_instance_id"] for row in variants} == {
        row["instance_id"] for row in rows(out / "inputs.jsonl")
    }
    assert all(row["semantic_equivalence_checked"] is False for row in variants)
    report = out / "report.json"
    rejected = cli(
        "scripts/robustness_report.py", "--manifest", manifest, "--approvals", out / "approvals.jsonl",
        "--original-run", fake_runs["baseline"][2], "--variant-run", fake_runs["agent"][2],
        "--gold", GOLD, "--out", report, status=1,
    )
    assert "method_not_agent" in rejected.stderr
    assert not report.exists()
