"""CLI checks of the submission bundle: complete, incomplete and tampered fixtures."""

import json
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

import run as runner
from src.llm import FakeClient
from src.run_files import final_fingerprint, fingerprint, json_lines

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_submission.py"
EXAMPLES = ROOT / "data" / "examples"
SYNTH_PAPER = EXAMPLES / "SYNTH_P01.json"
SYNTH_REORDERED = EXAMPLES / "SYNTH_P01_reordered.json"
N_CLAIMS = 8

BASELINE_ANSWER = json.dumps(
    {
        "verdict": "warranted",
        "confidence": 0.9,
        "predicted_eids": ["b003"],
        "issue_tags": [],
        "rationale_short": "Table 1 reports 82.0% accuracy for Method Z on Dataset A.",
    }
)
AGENT_ANSWER = json.dumps(
    {
        "verdict": "warranted",
        "confidence": 0.8,
        "predicted_eids": ["b003"],
        "issue_tags": [],
        "rationale_short": "Agent verification confirms 82.0% for Method Z on Dataset A from Table 1.",
    }
)


def run_checker(*args) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _claim(number: int) -> dict:
    return {
        "instance_id": f"sub_{number:02d}",
        "paper_id": "SYNTH_P01",
        "article_path": "data/examples/SYNTH_P01.json",
        "claim": {
            "text": f"Synthetic claim {number}: Method Z achieves 82.0% accuracy on Dataset A.",
            "claim_type": "numerical_performance",
            "source_location": "Results, page 3",
        },
    }


def _annotation(
    number: int,
    method: str,
    *,
    reviewer: str | None,
    status: str,
    verdict: str = "warranted",
    eids: tuple[str, ...] = ("b003",),
) -> dict:
    return {
        "instance_id": f"sub_{number:02d}",
        "method": method,
        "verdict": verdict,
        "supporting_eids": list(eids),
        "rationale": "Table 1 reports Method Z test accuracy as 82.0% on Dataset A.",
        "annotator_id": "student_01",
        "reviewer_id": reviewer,
        "changes_from_raw": [],
        "review_status": status,
        "human_minutes": 2.0,
    }


def _review(number: int, *, agreed: bool = True) -> dict:
    record = {
        "instance_id": f"sub_{number:02d}",
        "author_id": "student_01",
        "reviewer_id": "student_02",
        "agreed": agreed,
        "source_checked": True,
        "note": "Independently checked Table 1 in the synthetic example.",
    }
    if not agreed:
        record.update(suggested_verdict="overclaimed", suggested_eids=["b004"])
    return record


def _prediction(instance_id: str, rationale: str) -> dict:
    return {
        "instance_id": instance_id,
        "verdict": "warranted",
        "confidence": 0.9,
        "predicted_eids": ["b003"],
        "issue_tags": [],
        "rationale_short": rationale,
    }


def _write_robustness(base: Path, claims: list[dict]) -> None:
    directory = base / "data" / "robustness"
    directory.mkdir(parents=True, exist_ok=True)
    inputs: list[dict] = []
    manifest: list[dict] = []
    approvals: list[dict] = []
    predictions: list[dict] = []
    for claim in claims:
        source_id = claim["instance_id"]
        variants = (
            (
                {
                    **claim,
                    "instance_id": f"{source_id}_paraphrase",
                    "claim": {
                        **claim["claim"],
                        "text": f"Paraphrased: {claim['claim']['text']}",
                    },
                },
                "claim_paraphrase",
                SYNTH_PAPER,
            ),
            (
                {**claim, "instance_id": f"{source_id}_format", "article_path": "data/examples/SYNTH_P01_reordered.json"},
                "article_format",
                SYNTH_REORDERED,
            ),
        )
        for row, transformation, paper in variants:
            inputs.append(row)
            manifest.append(
                {
                    "source_instance_id": source_id,
                    "variant_instance_id": row["instance_id"],
                    "transformation": transformation,
                    "semantic_equivalence_checked": True,
                    "checked_by": "student_02",
                }
            )
            approvals.append(
                {
                    "variant_instance_id": row["instance_id"],
                    "transformation": transformation,
                    "author": "student_01",
                    "reviewer": "student_02",
                    "checked_by": "student_02",
                    "input_sha256": fingerprint(row),
                    "paper_sha256": sha256(paper.read_bytes()).hexdigest(),
                }
            )
            predictions.append(_prediction(row["instance_id"], f"Outcome for {row['instance_id']}."))
    _write_jsonl(directory / "inputs.jsonl", inputs)
    _write_jsonl(directory / "manifest.jsonl", manifest)
    _write_jsonl(directory / "approvals.jsonl", approvals)
    _write_jsonl(directory / "predictions.jsonl", predictions)


def _finalize_runs(base: Path, claims: list[dict], *, agent_failure: bool = False) -> None:
    inputs = base / "data" / "submission" / "inputs.jsonl"
    for method, answer in (("baseline", BASELINE_ANSWER), ("agent", AGENT_ANSWER)):
        script = [answer] * len(claims)
        if method == "agent":
            # 08 runs Self-check by default: analysis, verification, blind
            # assessment and comparison for every claim.
            assessment = json.dumps(
                {
                    **json.loads(answer),
                    "rationale_short": "Independent check of the cited table row.",
                }
            )
            comparison = json.dumps(
                {
                    "prediction": json.loads(answer),
                    "review_reason": "Retained: the cited table row supports the claim.",
                }
            )
            script = [runner.EXAMPLE_ANALYSIS, answer, assessment, comparison] * len(claims)
            if agent_failure:
                script[3] = "invalid JSON"
        paths = runner.RunPaths(
            inputs,
            base / f"{method}-predictions.jsonl",
            base / f"{method}-failures.jsonl",
            base / "runs",
            sanitized_export=base / f"{method}-sanitized.jsonl",
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(runner, "ORIGINAL_INPUTS", (inputs,))
            code = runner.run(
                runner.Config(
                    method=method,
                    split="development",
                    retrieval=runner.RetrievalConfig(
                        mode="bm25", metadata_weight=0, rerank=False
                    ),
                ),
                paths,
                client=FakeClient(script),
            )
        assert code == int(method == "agent" and agent_failure), method
        raw_name = "llm_raw.jsonl" if method == "baseline" else "agent_raw.jsonl"
        shutil.copyfile(base / f"{method}-predictions.jsonl", base / "data" / "submission" / raw_name)


def _build_bundle(base: Path, *, agent_failure: bool = False) -> Path:
    data = base / "data" / "submission"
    data.mkdir(parents=True)
    (base / "reports").mkdir()
    (base / "README.md").write_text("Synthetic submission bundle.\n", encoding="utf-8")
    (base / "reports" / "report.md").write_text(
        "# Report\n\nThe baseline and the agent agree on all claims.\n", encoding="utf-8"
    )
    (base / "reports" / "contributions.md").write_text(
        "# Contributions\n\nstudent_01: annotation. student_02: review.\n", encoding="utf-8"
    )
    claims = [_claim(number) for number in range(1, N_CLAIMS + 1)]
    _write_jsonl(data / "inputs.jsonl", claims)
    source = json.loads((EXAMPLES / "paper_sources.jsonl").read_text(encoding="utf-8"))
    _write_jsonl(data / "paper_sources.jsonl", [{**source, "role": "development"}])
    _write_jsonl(
        data / "manual.jsonl",
        [_annotation(i, "manual", reviewer=None, status="draft") for i in range(1, N_CLAIMS + 1)],
    )
    _write_jsonl(data / "reviews.jsonl", [_review(i) for i in range(1, N_CLAIMS + 1)])
    _write_jsonl(
        data / "llm_corrected.jsonl",
        [_annotation(i, "llm_corrected", reviewer="student_01", status="draft") for i in range(1, N_CLAIMS + 1)],
    )
    _write_jsonl(
        data / "agent_corrected.jsonl",
        [_annotation(i, "agent_corrected", reviewer="student_01", status="draft")
         for i in range(2 if agent_failure else 1, N_CLAIMS + 1)],
    )
    _write_jsonl(
        data / "final_annotations.jsonl",
        [_annotation(i, "final", reviewer="student_02", status="agreed") for i in range(1, N_CLAIMS + 1)],
    )
    _write_robustness(base, claims)
    _finalize_runs(base, claims, agent_failure=agent_failure)
    return base


@pytest.fixture(scope="session")
def complete(tmp_path_factory) -> Path:
    return _build_bundle(tmp_path_factory.mktemp("submission-bundle"))


def _copied(tmp_path: Path, source: Path) -> Path:
    target = tmp_path / "bundle"
    shutil.copytree(source, target)
    return target


def test_complete_bundle_exits_zero(complete: Path) -> None:
    result = run_checker("--data-dir", complete / "data" / "submission", "--runs-dir", complete / "runs")
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "Submission check passed." in result.stdout


@pytest.mark.integration
def test_real_submission_passes_after_local_papers_are_restored() -> None:
    result = run_checker("--data-dir", ROOT / "data" / "submission")
    output = result.stdout + result.stderr
    assert result.returncode == 0, (
        "Prepare the local D-GARA paper and its robustness variant using the README.\n"
        + output
    )
    assert "Submission check passed." in result.stdout


def test_swapped_raw_files_are_rejected(complete: Path, tmp_path: Path) -> None:
    data = _copied(tmp_path, complete) / "data" / "submission"
    agent_raw = (data / "agent_raw.jsonl").read_bytes()
    (data / "agent_raw.jsonl").write_bytes((data / "llm_raw.jsonl").read_bytes())
    (data / "llm_raw.jsonl").write_bytes(agent_raw)
    result = run_checker("--data-dir", data, "--runs-dir", tmp_path / "bundle" / "runs")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "no finalized baseline run" in output
    assert "no finalized agent run" in output


@pytest.mark.parametrize("target", ["predictions", "failures", "trace", "manifest"])
def test_run_artifact_tampering_is_reported(target: str, tmp_path: Path) -> None:
    base = _build_bundle(tmp_path / target)
    run_directory = next((base / "runs").glob("baseline-*"))
    if target == "manifest":
        (run_directory / "run.json").unlink()
    elif target == "trace":
        (run_directory / "trace.jsonl").write_bytes(b"garbage line\n")
    elif target == "failures":
        (base / "baseline-failures.jsonl").write_bytes(b'{"instance_id":"sub_01","reason":"timeout"}\n')
    else:
        (base / "baseline-predictions.jsonl").write_bytes(
            (base / "baseline-predictions.jsonl").read_bytes() + b'{"instance_id":"sub_01"}\n'
        )
    result = run_checker("--data-dir", base / "data" / "submission", "--runs-dir", base / "runs")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "Invalid:" in output or "Missing:" in output


def test_removed_failure_artifact_is_reported(tmp_path: Path) -> None:
    base = _build_bundle(tmp_path / "removed")
    (base / "baseline-failures.jsonl").unlink()
    result = run_checker("--data-dir", base / "data" / "submission", "--runs-dir", base / "runs")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "failures artifact" in output


def test_missing_invalid_and_incomplete_are_reported_separately(complete: Path, tmp_path: Path) -> None:
    base = _copied(tmp_path, complete)
    data = base / "data" / "submission"
    (data / "manual.jsonl").unlink()
    reviews = _read_jsonl(data / "reviews.jsonl")[:-1]
    _write_jsonl(data / "reviews.jsonl", reviews)
    (data / "llm_corrected.jsonl").write_text("{not json}\n", encoding="utf-8")
    result = run_checker("--data-dir", data, "--runs-dir", base / "runs")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "Missing: " in output and "Invalid: " in output and "Incomplete: " in output
    assert "manual.jsonl: missing required file" in output
    assert "llm_corrected.jsonl" in output and "invalid JSON" in output
    assert "reviews.jsonl: missing instance_id(s): sub_08" in output


@pytest.mark.parametrize(
    "case, expected",
    [
        ("disagreement", None),
        ("verdict_change", "review_status must be 'resolved'"),
        ("evidence_change", "review_status must be 'resolved'"),
        ("reordered_evidence", None),
    ],
)
def test_final_truth_table(complete: Path, tmp_path: Path, case: str, expected: str | None) -> None:
    base = _copied(tmp_path, complete)
    data = base / "data" / "submission"
    reviews = _read_jsonl(data / "reviews.jsonl")
    finals = _read_jsonl(data / "final_annotations.jsonl")
    if case == "disagreement":
        reviews[0] = _review(1, agreed=False)
        finals[0]["review_status"] = "resolved"
    elif case == "verdict_change":
        finals[0]["verdict"] = "overclaimed"
    elif case == "evidence_change":
        finals[0]["supporting_eids"] = ["b004"]
    else:
        manual = _read_jsonl(data / "manual.jsonl")
        manual[0]["supporting_eids"] = ["b003", "b004"]
        finals[0]["supporting_eids"] = ["b004", "b003"]
        _write_jsonl(data / "manual.jsonl", manual)
    _write_jsonl(data / "reviews.jsonl", reviews)
    _write_jsonl(data / "final_annotations.jsonl", finals)
    result = run_checker("--data-dir", data, "--runs-dir", base / "runs")
    output = result.stdout + result.stderr
    if expected is None:
        assert result.returncode == 0, output
    else:
        assert result.returncode != 0, output
        assert expected in output


@pytest.mark.parametrize(
    "case, message",
    [
        ("missing_transformation", "lacks variant(s): article_format"),
        ("too_few_originals", "need at least 8"),
        ("orphaned_manifest", "orphaned manifest row for 'sub_01_ghost'"),
        ("missing_approval", "approval_missing"),
        ("self_review", "self_review"),
        ("mutated_variant_input", "input_digest_mismatch"),
        ("missing_variant_prediction", "missing variant outcome(s): sub_01_paraphrase"),
        ("orphaned_variant_prediction", "orphaned outcome(s) for unknown variant(s)"),
    ],
)
def test_robustness_gaps(complete: Path, tmp_path: Path, case: str, message: str) -> None:
    base = _copied(tmp_path, complete)
    directory = base / "data" / "robustness"
    inputs = _read_jsonl(directory / "inputs.jsonl")
    manifest = _read_jsonl(directory / "manifest.jsonl")
    approvals = _read_jsonl(directory / "approvals.jsonl")
    predictions = _read_jsonl(directory / "predictions.jsonl")
    if case == "missing_transformation":
        drop = "sub_01_format"
        inputs = [row for row in inputs if row["instance_id"] != drop]
        manifest = [row for row in manifest if row["variant_instance_id"] != drop]
        approvals = [row for row in approvals if row["variant_instance_id"] != drop]
        predictions = [row for row in predictions if row["instance_id"] != drop]
    elif case == "too_few_originals":
        keep = {f"sub_0{number}" for number in range(1, 5)}
        inputs = [row for row in inputs if row["instance_id"].rsplit("_", 1)[0] in keep]
        manifest = [row for row in manifest if row["source_instance_id"] in keep]
        approvals = [
            row for row in approvals if row["variant_instance_id"].rsplit("_", 1)[0] in keep
        ]
        predictions = [
            row for row in predictions if row["instance_id"].rsplit("_", 1)[0] in keep
        ]
    elif case == "orphaned_manifest":
        manifest.append(
            {
                "source_instance_id": "sub_01",
                "variant_instance_id": "sub_01_ghost",
                "transformation": "claim_paraphrase",
                "semantic_equivalence_checked": True,
                "checked_by": "student_02",
            }
        )
    elif case == "missing_approval":
        approvals = approvals[1:]
    elif case == "self_review":
        approvals[0]["author"] = "student_02"
    elif case == "mutated_variant_input":
        inputs[0]["claim"]["text"] = "Mutated after approval: Method Z achieves 99.9% accuracy."
    elif case == "missing_variant_prediction":
        predictions = predictions[1:]
    else:
        predictions.append(_prediction("sub_01_ghost", "Orphaned outcome."))
    _write_jsonl(directory / "inputs.jsonl", inputs)
    _write_jsonl(directory / "manifest.jsonl", manifest)
    _write_jsonl(directory / "approvals.jsonl", approvals)
    _write_jsonl(directory / "predictions.jsonl", predictions)
    result = run_checker("--data-dir", base / "data" / "submission", "--runs-dir", base / "runs")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert message in output


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("valid", None),
        ("conflict", "duplicate outcome for 'sub_01_paraphrase'"),
        ("duplicate", "duplicate outcome for 'sub_01_paraphrase'"),
        ("unexpected_id", "orphaned outcome(s) for unknown variant(s)"),
        ("unknown_reason", "unknown failure reason"),
        ("extra_field", "expected non-empty instance_id and reason strings"),
    ],
)
def test_robustness_technical_outcomes(
    complete: Path, tmp_path: Path, case: str, message: str | None,
) -> None:
    base = _copied(tmp_path, complete)
    directory = base / "data" / "robustness"
    predictions_path = directory / "predictions.jsonl"
    predictions = _read_jsonl(predictions_path)
    instance = "sub_01_paraphrase"
    if case != "conflict":
        _write_jsonl(predictions_path, [p for p in predictions if p["instance_id"] != instance])
    invalid_id = "sub_01_ghost" if case == "unexpected_id" else instance
    reason = "invalid_reason" if case == "unknown_reason" else "schema_error"
    failure = {"instance_id": invalid_id, "reason": reason}
    if case == "extra_field":
        failure["detail"] = "unexpected"
    failures = [failure, failure] if case == "duplicate" else [failure]
    _write_jsonl(directory / "predictions.failures.jsonl", failures)

    result = run_checker("--data-dir", base / "data" / "submission", "--runs-dir", base / "runs")
    output = result.stdout + result.stderr
    if message is None:
        assert result.returncode == 0, output
    else:
        assert result.returncode != 0, output
        assert message in output


def _make_public_runs(base: Path) -> Path:
    data = base / "data" / "submission"
    public = base / "logs" / "submission"
    for method, raw_name in (("baseline", "llm_raw"), ("agent", "agent_raw")):
        source = next((base / "runs").glob(f"{method}-*"))
        target = public / source.name
        target.mkdir(parents=True)
        manifest = json.loads((source / "run.json").read_bytes())
        for field in ("input", "output", "failures", "sanitized_export"):
            del manifest[field]
        shutil.copyfile(base / f"{method}-failures.jsonl", data / f"{raw_name}.failures.jsonl")
        shutil.copyfile(base / f"{method}-sanitized.jsonl", target / "trace.jsonl")
        config = {**manifest["config"], "workers": manifest["workers"]}
        del config["context_counter_method"]
        config_bytes = json_lines((config,))
        (target / "config.json").write_bytes(config_bytes)
        export = {"version": 1, "config_sha256": sha256(config_bytes).hexdigest()}
        if method == "agent":
            decisions = []
            for row in _read_jsonl(source / "trace.jsonl"):
                predictions = {}
                summary = {"instance_id": row["instance_id"], "predictions": predictions}
                for stage in row["stages"][2:]:
                    if "record" in stage:
                        trace = stage["trace"]
                        name = trace["stage"]
                        result = stage["record"]["data"]
                        if name == "self_check_comparison":
                            result = trace["final"]
                            summary["comparison_decision"] = trace["decision"]
                        predictions[name] = {key: result[key] for key in ("verdict", "predicted_eids")}
                decisions.append(summary)
            encoded = json_lines(decisions)
            (target / "decisions.jsonl").write_bytes(encoded)
            export["decisions_sha256"] = sha256(encoded).hexdigest()
        manifest["submission_export"] = export
        (target / "run.json").write_bytes(json_lines((manifest,)))
    return public


@pytest.fixture(scope="module")
def portable_bundle(tmp_path_factory) -> Path:
    root = _build_bundle(tmp_path_factory.mktemp("portable-submission"), agent_failure=True)
    _make_public_runs(root)
    return root


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("valid", None),
        ("missing_failures", "missing failures artifact"),
        ("changed_failure_reason", "failures bytes do not match"),
        ("corrected_failed_claim", "records overlap technical failures"),
        ("missing_successful_correction", "missing instance_id(s): sub_02"),
        ("wrong_decision", "invalid_submission_decisions"),
        ("extra_trace_text", "invalid_submission_trace"),
        ("changed_config", "submission_export_config_mismatch"),
    ],
)
def test_portable_submission(portable_bundle: Path, tmp_path: Path, case: str, message: str | None) -> None:
    base = _copied(tmp_path, portable_bundle)
    data = base / "data" / "submission"
    directory = next((base / "logs" / "submission").glob("agent-*"))
    manifest_path = directory / "run.json"
    manifest = json.loads(manifest_path.read_bytes())
    failures = data / "agent_raw.failures.jsonl"
    corrected = data / "agent_corrected.jsonl"
    if case == "missing_failures":
        failures.unlink()
    elif case == "changed_failure_reason":
        failures.write_bytes(json_lines(({"instance_id": "sub_01", "reason": "timeout"},)))
    elif case == "corrected_failed_claim":
        row = _annotation(1, "agent_corrected", reviewer="student_01", status="draft")
        _write_jsonl(corrected, [row, *_read_jsonl(corrected)])
    elif case == "missing_successful_correction":
        _write_jsonl(corrected, _read_jsonl(corrected)[1:])
    elif case == "wrong_decision":
        path = directory / "decisions.jsonl"
        rows = _read_jsonl(path)
        rows[1]["predictions"]["self_check_comparison"]["verdict"] = "contradicted"
        path.write_bytes(json_lines(rows))
        manifest["submission_export"]["decisions_sha256"] = sha256(path.read_bytes()).hexdigest()
    elif case == "extra_trace_text":
        path = directory / "trace.jsonl"
        rows = _read_jsonl(path)
        rows[1]["stages"][0]["prompt"] = "unexpected free text"
        path.write_bytes(json_lines(rows))
        manifest["publication"]["sha256"]["sanitized_export"] = sha256(path.read_bytes()).hexdigest()
        manifest["final_fingerprint"] = final_fingerprint(manifest, manifest["publication"])
    elif case == "changed_config":
        path = directory / "config.json"
        config = json.loads(path.read_bytes())
        config["temperature"] = 1
        path.write_bytes(json_lines((config,)))
        manifest["submission_export"]["config_sha256"] = sha256(path.read_bytes()).hexdigest()
    manifest_path.write_bytes(json_lines((manifest,)))

    result = run_checker("--data-dir", data)
    output = result.stdout + result.stderr
    if message is None:
        assert result.returncode == 0, output
        assert "agent_raw.failures.jsonl: 1 verified technical failure(s)" in output
        assert "agent_corrected.jsonl: 7/7 expected record(s)" in output
    else:
        assert result.returncode != 0, output
        assert message in output


def test_wrong_annotation_method_is_rejected(complete: Path, tmp_path: Path) -> None:
    data = _copied(tmp_path, complete) / "data" / "submission"
    manual = _read_jsonl(data / "manual.jsonl")
    manual[0]["method"] = "llm_corrected"
    _write_jsonl(data / "manual.jsonl", manual)
    result = run_checker("--data-dir", data, "--runs-dir", tmp_path / "bundle" / "runs")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "expected method 'manual'" in output


def test_fewer_than_six_claims_per_paper_is_incomplete(complete: Path, tmp_path: Path) -> None:
    base = _copied(tmp_path, complete)
    claims = [_claim(number) for number in range(1, 6)]
    _write_jsonl(base / "data" / "submission" / "inputs.jsonl", claims)
    result = run_checker("--data-dir", base / "data" / "submission", "--runs-dir", base / "runs")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "SYNTH_P01: 5 claim(s), need at least 6" in output


def test_empty_and_placeholder_deliverables_are_incomplete(complete: Path, tmp_path: Path) -> None:
    base = _copied(tmp_path, complete)
    (base / "reports" / "report.md").write_text("", encoding="utf-8")
    (base / "reports" / "contributions.md").write_text("# Contributions\n\nTODO\n", encoding="utf-8")
    result = run_checker("--data-dir", base / "data" / "submission", "--runs-dir", base / "runs")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "deliverable is empty" in output
    assert "deliverable is placeholder-only" in output


def test_missing_finalized_runs_are_reported(complete: Path, tmp_path: Path) -> None:
    base = _copied(tmp_path, complete)
    shutil.rmtree(base / "runs")
    result = run_checker("--data-dir", base / "data" / "submission", "--runs-dir", base / "runs")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "no finalized agent run" in output
