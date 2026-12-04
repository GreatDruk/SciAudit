"""Split isolation, leakage, Variant approval and provider-wiring checks."""

import builtins
import json
import os
import sys
from dataclasses import replace
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest

import run as runner
from scripts import evaluate_retrieval as benchmark
from src.approval import (
    ApprovalError,
    VariantApproval,
    read_approvals,
    read_manifest,
    verify_frozen_identity,
    verify_input,
    verify_paper,
)
from src.paper_loader import Claim, PaperLoader
from src.self_check import with_query_limit
from src.routing import RoutingError, route_records
from src.run_config import Config, build_identity
from src.run_files import RunError, fingerprint
from src.validation import DataValidationError, Record, Schemas

ROOT = benchmark.ROOT
EXAMPLE_ROW = json.loads((ROOT / "data/examples/inputs.jsonl").read_bytes())
SYNTH_PAPER = ROOT / "data/examples/SYNTH_P01.json"
SENTINEL = "PRIVATE_CONTROL_SENTINEL"


@pytest.fixture
def opened(monkeypatch):
    seen = []
    path_open, builtin_open, os_open = Path.open, builtins.open, os.open

    def record_path(self, *args, **kwargs):
        seen.append(Path(self))
        return path_open(self, *args, **kwargs)

    def record_builtin(file, *args, **kwargs):
        if isinstance(file, (str, bytes, os.PathLike)):
            seen.append(Path(file))
        return builtin_open(file, *args, **kwargs)

    def record_os(path, *args, **kwargs):
        seen.append(Path(path))
        return os_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", record_path)
    monkeypatch.setattr(builtins, "open", record_builtin)
    monkeypatch.setattr(os, "open", record_os)
    return seen


def _opened(opened, path):
    return {item.resolve() for item in opened} & {Path(path).resolve()}


def _write_inputs(path, *rows):
    path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))


def _stand_in_paper(path, paper_id):
    data = json.loads(SYNTH_PAPER.read_bytes())
    data["paper_id"], data["title"] = paper_id, f"Stand-in for {paper_id}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _control_row(**claim):
    return {
        "instance_id": "control_01",
        "paper_id": "melon",
        "article_path": "papers/melon.json",
        "claim": {
            "text": SENTINEL,
            "claim_type": "numerical_performance",
            "source_location": SENTINEL,
            **claim,
        },
    }


def _frozen(config):
    identity = build_identity(config, b"", method=runner.METHODS["baseline"])
    return {
        "algorithm_fingerprint": identity.algorithm.fingerprint,
        "papers_lock_sha256": identity.papers_lock_sha256,
        "model": "fake",
    }


def test_route_by_paper_id_skips_excluded_validation_and_paths(tmp_path, opened):
    paper = _stand_in_paper(tmp_path / "papers/particle_transformer.json", "particle_transformer")
    inputs = tmp_path / "inputs.jsonl"
    dev = {**EXAMPLE_ROW, "paper_id": "particle_transformer", "article_path": paper.relative_to(tmp_path).as_posix()}
    _write_inputs(inputs, _control_row(), dev)
    opened.clear()
    loader = PaperLoader(tmp_path, Schemas(ROOT / "schemas"))
    examples = loader.load_inputs(
        inputs,
        split="development",
        roles={"particle_transformer": "development", "melon": "control"},
        snapshot=inputs.read_bytes(),
    )
    assert [example.claim.instance_id for example in examples] == ["demo_01"]
    assert not _opened(opened, tmp_path / "papers/melon.json")
    assert SENTINEL not in "\n".join(str(item) for item in opened)


def test_route_reports_unroutable_and_selected_invalid_rows_by_line_only(tmp_path):
    inputs = tmp_path / "inputs.jsonl"
    bad = b'{"paper_id": "' + SENTINEL.encode() + b'"\n'
    with pytest.raises(RoutingError) as error:
        route_records(bad, inputs, roles={"melon": "control"}, split="development")
    assert str(error.value) == f"{inputs}:1: invalid_input_json"
    assert SENTINEL not in str(error.value)

    row = {**EXAMPLE_ROW, "claim": {**EXAMPLE_ROW["claim"], "scope": [SENTINEL]}}
    _write_inputs(inputs, row)
    loader = PaperLoader(ROOT, Schemas(ROOT / "schemas"))
    with pytest.raises(RoutingError) as error:
        loader.load_inputs(
            inputs, split="development", roles={"SYNTH_P01": "development"},
            snapshot=inputs.read_bytes(),
        )
    assert str(error.value) == f"{inputs}:1: invalid_input_schema"
    assert SENTINEL not in str(error.value)


def test_ambiguous_and_unknown_roles_fail_closed(tmp_path):
    row = {**EXAMPLE_ROW, "paper_id": "SYNTH_P01"}
    raw = (json.dumps(row) + "\n").encode()
    with pytest.raises(RoutingError, match="ambiguous_paper_role"):
        route_records(raw, tmp_path / "inputs.jsonl", roles={"SYNTH_P01": "both"}, split="development")
    with pytest.raises(RoutingError, match="unknown_paper"):
        route_records(raw, tmp_path / "inputs.jsonl", roles={}, split="development")


def test_frozen_identity_binds_code_prompts_settings_seed_model_and_lock():
    base = Config(method="baseline", split="control")
    good = _frozen(base)
    verify_frozen_identity(base, runner.METHODS["baseline"], good)
    with pytest.raises(ApprovalError, match="frozen_identity_mismatch: model"):
        verify_frozen_identity(base, runner.METHODS["baseline"], {**good, "model": "other"})
    with pytest.raises(ApprovalError, match="frozen_identity_mismatch: papers_lock_sha256"):
        verify_frozen_identity(base, runner.METHODS["baseline"], {**good, "papers_lock_sha256": "0" * 64})
    with pytest.raises(ApprovalError, match="frozen_identity_missing: seed"):
        verify_frozen_identity(replace(base, seed=7, supports_seed=True), runner.METHODS["baseline"], good)
    seeded = replace(base, seed=7, supports_seed=True)
    seeded_frozen = {**good, "seed": 7, "algorithm_fingerprint": build_identity(seeded, b"", method=runner.METHODS["baseline"]).algorithm.fingerprint}
    verify_frozen_identity(seeded, runner.METHODS["baseline"], seeded_frozen)
    with pytest.raises(ApprovalError, match="frozen_identity_mismatch: seed"):
        verify_frozen_identity(seeded, runner.METHODS["baseline"], {**seeded_frozen, "seed": 8})
    manifest = {
        "algorithm_fingerprint": build_identity(base, b"", method=runner.METHODS["baseline"]).algorithm.fingerprint,
        "config": {"model": "fake", "seed": None, "backend": "fake"},
        "identity": {"papers_lock_sha256": good["papers_lock_sha256"]},
    }
    verify_frozen_identity(base, runner.METHODS["baseline"], manifest)
    with pytest.raises(ApprovalError, match="frozen_identity_mismatch: algorithm_fingerprint"):
        verify_frozen_identity(
            base,
            replace(runner.METHODS["baseline"], prompts={"baseline": "changed"}),
            good,
        )


def test_selected_path_must_match_routed_paper_before_opening(tmp_path, opened):
    _stand_in_paper(tmp_path / "papers/particle_transformer.json", "particle_transformer")
    _stand_in_paper(tmp_path / "papers/melon.json", "melon")
    inputs = tmp_path / "inputs.jsonl"
    row = {**EXAMPLE_ROW, "paper_id": "particle_transformer", "article_path": "papers/melon.json"}
    _write_inputs(inputs, row)
    opened.clear()
    loader = PaperLoader(tmp_path, Schemas(ROOT / "schemas"))
    with pytest.raises(RoutingError, match="invalid_selected_path"):
        loader.load_inputs(
            inputs, split="development",
            roles={"particle_transformer": "development", "melon": "control"},
            snapshot=inputs.read_bytes(),
            verify=lambda record, claim: None,
        )
    assert not _opened(opened, tmp_path / "papers/melon.json")


def test_development_run_never_opens_excluded_paper(tmp_path, opened):
    inputs = tmp_path / "inputs.jsonl"
    _write_inputs(inputs, _control_row(), EXAMPLE_ROW)
    paths = runner.RunPaths(
        inputs, tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl", tmp_path / "logs"
    )
    opened.clear()
    client = runner.FakeClient([runner.EXAMPLE_ANSWER])
    assert runner.run(Config(method="baseline", split="development"), paths, client=client) == 0
    assert len(client.calls) == 1
    assert not _opened(opened, ROOT / "data/papers/melon.json")
    for forbidden in (
        "data/submission/final_annotations.jsonl",
        "data/submission/manual.jsonl",
        "data/submission/reviews.jsonl",
        "data/submission/llm_raw.jsonl",
        "data/submission/agent_raw.jsonl",
        "data/submission/llm_corrected.jsonl",
        "data/submission/agent_corrected.jsonl",
    ):
        assert not _opened(opened, ROOT / forbidden)
    assert not any(opened_path.is_relative_to(ROOT / "outputs") for opened_path in opened)
    for artifact in tmp_path.rglob("*"):
        if artifact.is_file() and artifact != inputs:
            assert SENTINEL not in artifact.read_bytes().decode("utf-8", errors="ignore")
    assert all(SENTINEL not in message.content for message in client.calls[0])
    assert len([item for item in opened if item.resolve() == (ROOT / "data/examples/SYNTH_P01.json").resolve()]) == 1


def test_control_preflight_precedes_input_and_paper_access(tmp_path, opened):
    inputs = tmp_path / "inputs.jsonl"
    _write_inputs(inputs, _control_row())
    paths = runner.RunPaths(
        inputs, tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl", tmp_path / "logs"
    )
    opened.clear()
    with pytest.raises(RunError, match="frozen_identity_missing"):
        runner.run(Config(method="baseline", split="control"), paths, client=runner.FakeClient([]))
    assert not _opened(opened, inputs)
    assert not _opened(opened, ROOT / "data/papers/melon.json")

    wrong = {"algorithm_fingerprint": "0" * 64, "papers_lock_sha256": "0" * 64, "model": "fake"}
    opened.clear()
    with pytest.raises(RunError, match="frozen_identity_mismatch"):
        runner.run(
            Config(method="baseline", split="control", frozen_identity=wrong),
            paths,
            client=runner.FakeClient([]),
        )
    assert not _opened(opened, inputs)


def test_empty_control_selection_and_all_preflight_fail_before_control_access(tmp_path, opened):
    inputs = tmp_path / "inputs.jsonl"
    _write_inputs(inputs, EXAMPLE_ROW)
    paths = runner.RunPaths(
        inputs, tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl", tmp_path / "logs"
    )
    config = Config(method="baseline", split="control", frozen_identity=_frozen(Config(method="baseline")))
    with pytest.raises(RunError, match="empty_selection"):
        runner.run(config, paths, client=runner.FakeClient([]))
    with pytest.raises(RunError, match="frozen_identity_missing"):
        runner.run(Config(method="baseline", split="all"), paths, client=runner.FakeClient([]))
    assert not _opened(opened, ROOT / "data/papers/melon.json")


def _variant(record_id="demo_01_paraphrase", **claim):
    data = {
        "instance_id": record_id,
        "paper_id": "SYNTH_P01",
        "article_path": "data/examples/SYNTH_P01.json",
        "claim": {
            "text": "The reported accuracy for Method Z on Dataset A is 82.0%.",
            "claim_type": "numerical_performance",
            "source_location": "Results, page 3",
            **claim,
        },
    }
    return Record(f"variants.jsonl:{record_id}", data)


def _approval(record, *, author="student_01", reviewer="student_02", paper_sha256=None):
    return VariantApproval(
        record.data["instance_id"],
        "claim_paraphrase",
        author,
        reviewer,
        reviewer,
        fingerprint(record.data),
        paper_sha256 or sha256(SYNTH_PAPER.read_bytes()).hexdigest(),
    )


def _manifest(record, checked_by="student_02"):
    return {
        record.data["instance_id"]: {
            "source_instance_id": "demo_01",
            "variant_instance_id": record.data["instance_id"],
            "transformation": "claim_paraphrase",
            "semantic_equivalence_checked": True,
            "checked_by": checked_by,
        }
    }


def test_variant_approval_is_digest_bound_and_independently_reviewed():
    original = Record("inputs.jsonl:1", EXAMPLE_ROW)
    originals = {"demo_01": fingerprint(EXAMPLE_ROW)}
    record = _variant()
    approval = _approval(record)
    assert verify_input(record, originals=originals, manifest=_manifest(record), approvals={record.data["instance_id"]: approval}) == approval.paper_sha256
    assert verify_input(original, originals=originals, manifest={}, approvals={}) is None
    for changed, code in (
        ({**EXAMPLE_ROW, "claim": {**EXAMPLE_ROW["claim"], "text": "mutated"}}, "original_record_changed"),
        ({**record.data, "instance_id": "renamed_variant"}, "unregistered_input"),
    ):
        with pytest.raises(ApprovalError, match=code):
            verify_input(Record("inputs.jsonl:1", changed), originals=originals, manifest=_manifest(record), approvals={record.data["instance_id"]: approval})
    with pytest.raises(ApprovalError, match="approval_missing"):
        verify_input(record, originals=originals, manifest=_manifest(record), approvals={})
    with pytest.raises(ApprovalError, match="self_review"):
        verify_input(record, originals=originals, manifest=_manifest(record), approvals={record.data["instance_id"]: _approval(record, author="student_02")})
    unknown = {**_manifest(record)[record.data["instance_id"]], "transformation": "evidence_order"}
    with pytest.raises(ApprovalError, match="manifest_mismatch"):
        verify_input(
            record, originals=originals, manifest={record.data["instance_id"]: unknown},
            approvals={record.data["instance_id"]: approval},
        )
    with pytest.raises(ApprovalError, match="unconfirmed_variant"):
        verify_input(
            record,
            originals=originals,
            manifest={record.data["instance_id"]: {**_manifest(record)[record.data["instance_id"]], "semantic_equivalence_checked": False}},
            approvals={record.data["instance_id"]: approval},
        )
    with pytest.raises(ApprovalError, match="reviewer_mismatch"):
        verify_input(record, originals=originals, manifest=_manifest(record, checked_by="student_03"), approvals={record.data["instance_id"]: approval})
    mutated = _variant(text="Post-approval mutation.")
    with pytest.raises(ApprovalError, match="input_digest_mismatch"):
        verify_input(mutated, originals=originals, manifest=_manifest(record), approvals={record.data["instance_id"]: approval})
    with pytest.raises(ApprovalError, match="paper_digest_mismatch"):
        verify_paper(SYNTH_PAPER, SYNTH_PAPER.read_bytes() + b" ", approval.paper_sha256)


def test_variant_approval_files_are_strict(tmp_path):
    record = _variant()
    approvals = tmp_path / "approvals.jsonl"
    approvals.write_text(json.dumps(_approval(record).__dict__) + "\n", encoding="utf-8")
    assert set(read_approvals(approvals)) == {record.data["instance_id"]}
    flagged = {**_approval(record).__dict__, "approved": True}
    flagged.pop("paper_sha256")
    approvals.write_text(json.dumps(flagged) + "\n", encoding="utf-8")
    with pytest.raises(ApprovalError, match="invalid_approval"):
        read_approvals(approvals)
    alias = {**_approval(record).__dict__}
    alias["variant_id"] = alias.pop("variant_instance_id")
    approvals.write_text(json.dumps(alias) + "\n", encoding="utf-8")
    with pytest.raises(ApprovalError, match="invalid_approval"):
        read_approvals(approvals)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(next(iter(_manifest(record).values()))) + "\n", encoding="utf-8")
    assert set(read_manifest(manifest)) == {record.data["instance_id"]}


def test_unapproved_variant_input_fails_before_any_model_call(tmp_path):
    inputs = tmp_path / "inputs.jsonl"
    _write_inputs(inputs, _variant("demo_01_paraphrase").data)
    paths = runner.RunPaths(
        inputs, tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl", tmp_path / "logs"
    )
    client = runner.FakeClient([])
    with pytest.raises(RunError, match="unregistered_input"):
        runner.run(Config(method="baseline", split="development"), paths, client=client)
    assert client.calls == []
    assert not paths.log_dir.exists() and not paths.predictions.exists()


def test_direct_cli_variant_input_needs_approval_before_model_call(tmp_path, capsys):
    inputs = tmp_path / "variant.jsonl"
    _write_inputs(inputs, _variant("demo_01_paraphrase").data)
    assert runner.main(
        [
            "--method", "baseline",
            "--input", str(inputs),
            "--output", str(tmp_path / "predictions.jsonl"),
            "--log-dir", str(tmp_path / "logs"),
        ]
    ) == 1
    assert "unregistered_input" in capsys.readouterr().err
    assert not (tmp_path / "predictions.jsonl").exists()
    assert not (tmp_path / "logs").exists()


def test_provider_requires_config_approval_before_input_access(tmp_path, opened):
    inputs = tmp_path / "inputs.jsonl"
    _write_inputs(inputs, EXAMPLE_ROW)
    paths = runner.RunPaths(
        inputs, tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl", tmp_path / "logs"
    )
    config = Config(
        method="baseline", backend="openai", model="stub-model",
        base_url="http://127.0.0.1:9/v1", split="synthetic",
    )
    opened.clear()
    with pytest.raises(RunError, match="provider: provider_not_approved"):
        runner.run(config, paths)
    assert not _opened(opened, inputs)


class _Stub(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        request = json.loads(body)
        type(self).requests.append(request)
        scripted = {
            with_query_limit(runner.ANALYSIS_PROMPT, 4): runner.EXAMPLE_ANALYSIS,
            runner.ASSESSMENT_PROMPT: runner.EXAMPLE_ASSESSMENT,
            with_query_limit(runner.SELF_CHECK_PROMPT, 4): runner.EXAMPLE_SELF_CHECK,
        }
        payload = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": scripted.get(
                                request["messages"][0]["content"],
                                runner.EXAMPLE_ANSWER,
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "model": "served-stub",
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def test_real_config_wires_both_methods_through_loopback(tmp_path, monkeypatch):
    try:
        server = HTTPServer(("127.0.0.1", 0), _Stub)
    except OSError as exc:
        pytest.skip(f"loopback socket binding denied by the sandbox: {exc}")
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("SCIAUDIT_API_KEY", "loopback-test-key")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    _Stub.requests = []
    config = tmp_path / "llm.json"
    config.write_text(
        json.dumps(
            {
                "backend": "openai",
                "model": "stub-model",
                "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                "provider_approved": True,
                "model_approved": True,
                "split": "synthetic",
                "retrieval": {"mode": "bm25"},
            }
        ),
        encoding="utf-8",
    )
    try:
        for method in ("baseline", "agent"):
            result = runner.main(
                [
                    "--method", method,
                    "--input", str(runner.EXAMPLE_INPUT),
                    "--output", str(tmp_path / f"{method}.jsonl"),
                    "--log-dir", str(tmp_path / f"logs-{method}"),
                    "--config", str(config),
                ]
            )
            assert result == 0
            (directory,) = (tmp_path / f"logs-{method}").iterdir()
            manifest = json.loads((directory / "run.json").read_bytes())
            assert manifest["method"] == method and manifest["backend"] == "openai"
    finally:
        server.shutdown()
        server.server_close()
    # 08 runs Self-check by default: baseline makes one call, the agent four.
    assert len(_Stub.requests) == 5
    assert all(request["model"] == "stub-model" for request in _Stub.requests)


class _LocalEncoder:
    def __init__(self, **kwargs):
        assert kwargs["local_files_only"] is True

    def encode_queries(self, texts):
        import numpy as np

        return np.ones((len(texts), 2), dtype=np.float32)

    def encode_passages(self, texts):
        return self.encode_queries(texts), tuple(range(len(texts)))


def test_retrieval_development_routes_inputs_and_gold_before_validation(tmp_path, opened, monkeypatch, capsys):
    monkeypatch.setattr("src.retrieval.E5Encoder", _LocalEncoder)
    inputs = tmp_path / "inputs.jsonl"
    gold = tmp_path / "gold.jsonl"
    _write_inputs(inputs, _control_row(), EXAMPLE_ROW)
    gold_row = json.loads((ROOT / "data/examples/final_annotations.jsonl").read_bytes())
    gold.write_text(
        json.dumps(gold_row) + "\n" + json.dumps({"instance_id": "control_01", "verdict": SENTINEL, "supporting_eids": []}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["evaluate_retrieval", "--inputs", str(inputs), "--gold", str(gold)])
    opened.clear()
    assert benchmark.main() == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert SENTINEL not in captured.out
    assert not _opened(opened, ROOT / "data/papers/melon.json")


def test_retrieval_control_fingerprint_precedes_paper_and_gold(tmp_path, opened, monkeypatch, capsys):
    inputs = tmp_path / "inputs.jsonl"
    gold = tmp_path / "gold.jsonl"
    inputs.write_text("not read\n", encoding="utf-8")
    gold.write_text("not read\n", encoding="utf-8")
    configs = benchmark.configurations("cpu", None)
    report = tmp_path / "development.json"
    report.write_text(
        json.dumps(
            {
                "split": "development",
                "configuration": benchmark.configuration_snapshot(configs),
                "code": benchmark.code_version(ROOT),
                "data": {"papers_lock_sha256": "0" * 64},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys, "argv",
        ["evaluate_retrieval", "--inputs", str(inputs), "--gold", str(gold),
         "--split", "control", "--development-report", str(report)],
    )
    opened.clear()
    assert benchmark.main() == 1
    assert "manifest differs" in capsys.readouterr().err
    assert not _opened(opened, inputs)
    assert not _opened(opened, gold)
    assert not _opened(opened, ROOT / "data/papers/melon.json")


def test_trust_roots_reject_config_and_cli_overrides(tmp_path, capsys):
    forged = tmp_path / "forged.jsonl"
    _write_inputs(forged, {**EXAMPLE_ROW, "instance_id": "demo_01_forged"})
    for field in ("original_inputs", "paper_sources"):
        with pytest.raises(TypeError):
            Config(**{"method": "baseline", field: forged})
    for flag in ("--original-inputs", "--paper-sources"):
        with pytest.raises(SystemExit) as exit_info:
            runner.main(
                [
                    "--method", "baseline", "--input", str(runner.EXAMPLE_INPUT),
                    "--output", str(tmp_path / "predictions.jsonl"), flag, str(forged),
                ]
            )
        assert exit_info.value.code == 2
    config = tmp_path / "forged-config.json"
    config.write_text(json.dumps({"original_inputs": str(forged)}), encoding="utf-8")
    assert runner.main(
        [
            "--method", "baseline", "--input", str(runner.EXAMPLE_INPUT),
            "--output", str(tmp_path / "predictions.jsonl"), "--config", str(config),
        ]
    ) == 1
    assert "invalid_config" in capsys.readouterr().err


def test_provenance_records_every_trust_path(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    approvals = tmp_path / "approvals.jsonl"
    manifest.write_text("", encoding="utf-8")
    approvals.write_text("", encoding="utf-8")
    inputs = tmp_path / "inputs.jsonl"
    _write_inputs(inputs, EXAMPLE_ROW)
    paths = runner.RunPaths(
        inputs, tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl", tmp_path / "logs"
    )
    config = Config(method="baseline", split="development", manifest=manifest, approvals=approvals)
    assert runner.run(config, paths, client=runner.FakeClient([runner.EXAMPLE_ANSWER])) == 0
    (directory,) = paths.log_dir.iterdir()
    roots = json.loads((directory / "run.json").read_bytes())["trust_roots"]
    recorded_dir = tmp_path.resolve()
    if recorded_dir.is_relative_to(runner.ROOT):
        recorded_dir = recorded_dir.relative_to(runner.ROOT)
    assert roots["manifest"] == {str(recorded_dir / manifest.name): sha256(b"").hexdigest()}
    assert roots["approvals"] == {str(recorded_dir / approvals.name): sha256(b"").hexdigest()}
    assert roots["originals"] == {
        str(path.relative_to(runner.ROOT)): sha256(path.read_bytes()).hexdigest()
        for path in runner.ORIGINAL_INPUTS
    }
    expected_sources = (
        "data/submission/paper_sources.jsonl",
        "data/examples/paper_sources.jsonl",
    )
    actual_sources = {
        Path(name).as_posix(): digest for name, digest in roots["paper_sources"].items()
    }
    assert actual_sources == {
        name: sha256((runner.ROOT / name).read_bytes()).hexdigest()
        for name in expected_sources
    }


def test_cli_path_options_authorize_a_variant(tmp_path):
    record = _variant("demo_01_paraphrase")
    inputs = tmp_path / "variant.jsonl"
    _write_inputs(inputs, record.data)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(next(iter(_manifest(record).values()))) + "\n", encoding="utf-8")
    approvals = tmp_path / "approvals.jsonl"
    approvals.write_text(json.dumps(_approval(record).__dict__) + "\n", encoding="utf-8")
    output = tmp_path / "predictions.jsonl"
    assert runner.main(
        [
            "--method", "baseline",
            "--input", str(inputs),
            "--output", str(output),
            "--log-dir", str(tmp_path / "logs"),
            "--manifest", str(manifest),
            "--approvals", str(approvals),
        ]
    ) == 0
    assert json.loads(output.read_bytes())["instance_id"] == "demo_01_paraphrase"


def test_routed_paper_is_rebuilt_from_the_bytes_whose_digest_is_checked(tmp_path, monkeypatch):
    paper_path = _stand_in_paper(tmp_path / "papers/particle_transformer.json", "particle_transformer")
    inputs = tmp_path / "inputs.jsonl"
    row = {**EXAMPLE_ROW, "paper_id": "particle_transformer", "article_path": "papers/particle_transformer.json"}
    _write_inputs(inputs, row)
    loader = PaperLoader(tmp_path, Schemas(ROOT / "schemas"))
    cached = loader.load_paper_for(
        Claim("demo_01", "particle_transformer", "papers/particle_transformer.json", "cache")
    )
    assert cached.title.startswith("Stand-in")
    changed = json.loads(paper_path.read_bytes())
    changed["title"] = "Mutated bytes"
    paper_path.write_text(json.dumps(changed), encoding="utf-8")
    expected = sha256(paper_path.read_bytes()).hexdigest()
    reads = []
    read_bytes = Path.read_bytes

    def counted(path):
        if path.resolve() == paper_path.resolve():
            reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counted)
    (example,) = loader.load_inputs(
        inputs, split="development",
        roles={"particle_transformer": "development"},
        verify=lambda record, claim: expected,
    )
    assert example.paper.title == "Mutated bytes"
    assert len(reads) == 1


def test_routed_paper_rejects_bytes_that_do_not_match_the_approval(tmp_path):
    inputs = tmp_path / "inputs.jsonl"
    _write_inputs(inputs, EXAMPLE_ROW)
    with pytest.raises(DataValidationError, match="paper does not match its approval"):
        PaperLoader(ROOT, Schemas(ROOT / "schemas")).load_inputs(
            inputs, split="development", roles={"SYNTH_P01": "development"},
            verify=lambda record, claim: "0" * 64,
        )


def test_renamed_synthetic_record_requires_approval(tmp_path):
    inputs = tmp_path / "inputs.jsonl"
    _write_inputs(inputs, {**EXAMPLE_ROW, "instance_id": "demo_01_renamed"})
    paths = runner.RunPaths(
        inputs, tmp_path / "predictions.jsonl", tmp_path / "failures.jsonl", tmp_path / "logs"
    )
    client = runner.FakeClient([])
    with pytest.raises(RunError, match="unregistered_input"):
        runner.run(Config(method="baseline", split="auto"), paths, client=client)
    assert client.calls == []
    assert not paths.predictions.exists() and not paths.log_dir.exists()
    _write_inputs(inputs, EXAMPLE_ROW)
    paths = runner.RunPaths(
        inputs, tmp_path / "ok.jsonl", tmp_path / "ok-failures.jsonl", tmp_path / "ok-logs"
    )
    assert runner.run(
        Config(method="baseline", split="auto"), paths,
        client=runner.FakeClient([runner.EXAMPLE_ANSWER]),
    ) == 0
