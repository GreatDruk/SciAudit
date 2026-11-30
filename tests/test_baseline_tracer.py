import builtins
import io
import json
import os
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import run as runner
from run import (
    EXAMPLE_ANSWER,
    EXAMPLE_INPUT,
    METHODS,
    ROOT,
    Config,
    RunPaths,
    build_identity,
    run,
)
from scripts.score import read_failures
from src.baseline import run_baseline
from src.llm import (
    Completion,
    FailureOutcome,
    FakeClient,
    LLMError,
    LLMResponse,
    LLMTransportError,
    OpenAIClient,
    PredictionOutcome,
    StageFailure,
    StageSuccess,
)
from src.paper_loader import PaperLoader
from src.run_files import require_private_path
from src.validation import DataValidationError, Schemas, read_records

GOLD = ROOT / "data/examples/final_annotations.jsonl"


@pytest.fixture
def loader() -> PaperLoader:
    return PaperLoader(ROOT)


def test_full_paper_request_uses_only_claim_text_and_explicit_blocks(
    loader: PaperLoader,
) -> None:
    (example,) = loader.load_inputs(EXAMPLE_INPUT)
    (source,) = read_records(ROOT / example.claim.article_path, jsonl=False)
    sentinels = {
        "source_location": "PRIVATE_LOCATION",
        "claim_type": "PRIVATE_TYPE",
        "scope": "PRIVATE_SCOPE",
        "instance_id": "PRIVATE_ID",
        "paper_id": "PRIVATE_PAPER_ID",
        "article_path": "PRIVATE_PATH",
    }
    example = replace(example, claim=replace(example.claim, **sentinels))
    client = FakeClient([EXAMPLE_ANSWER])
    result = run_baseline(example, Completion(client, 0, 1024, 32768), loader.schemas)

    assert isinstance(result, PredictionOutcome)
    assert result.instance_id == "PRIVATE_ID"
    assert client.call_types == ["main_call"]
    ((system, user),) = client.calls
    assert (system.role, user.role) == ("system", "user")
    assert all(
        value not in user.content + system.content for value in sentinels.values()
    )
    payload = json.loads(user.content)
    assert set(payload) == {"claim", "blocks"}
    assert payload["claim"] == example.claim.text
    assert payload["blocks"] == [
        {"section": None, "page": None, "label": None, **block}
        for block in source.data["blocks"]
    ]
    assert result.stages[0].trace.context_bids == tuple(
        block.bid for block in example.paper.blocks
    )
    for rule in (
        "warranted: primary evidence supports the original claim at its stated scope",
        "overclaimed: the evidence supports a narrower or weaker statement",
        "contradicted: relevant data directly conflict",
        "insufficient: after searching and analyzing the supplied blocks, the evidence is inadequate",
        "relative changes versus percentage points",
        "Seek primary evidence in results, tables, measurements",
        "A restatement in the Abstract, Introduction or Conclusion is not sufficient",
    ):
        assert rule in system.content


@pytest.mark.parametrize(
    ("prefix", "suffix", "repairs"),
    [
        ("﻿", "", ("bom",)),
        ("```json\r\n", "\r\n```", ("markdown_fence",)),
        ("﻿```\n", "\n```", ("bom", "markdown_fence")),
    ],
)
def test_baseline_repairs_json_without_another_call(
    loader, prefix, suffix, repairs
) -> None:
    (example,) = loader.load_inputs(EXAMPLE_INPUT)
    raw = prefix + EXAMPLE_ANSWER + suffix
    client = FakeClient([raw])
    result = run_baseline(example, Completion(client, 0, 1024, 32768), loader.schemas)
    assert isinstance(result, PredictionOutcome)
    assert result.prediction.data["predicted_eids"] == ["b003"]
    assert result.prediction.data["confidence"] == Decimal("0.9")
    assert len(client.calls) == 1
    (stage,) = result.stages
    assert stage.trace.repairs == repairs
    assert stage.trace.response.text == raw


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("```json\n" + EXAMPLE_ANSWER[:-1] + ",}\n```", "invalid_json"),
        ("```json\n" + EXAMPLE_ANSWER, "invalid_json"),
        (EXAMPLE_ANSWER.replace('"verdict"', '"label"'), "schema_error"),
        (EXAMPLE_ANSWER.replace("warranted", "supported"), "schema_error"),
        (EXAMPLE_ANSWER.replace("0.9", "1.1"), "schema_error"),
        (EXAMPLE_ANSWER.replace("0.9", "NaN"), "invalid_json"),
        (
            EXAMPLE_ANSWER.replace('"issue_tags":[]', '"issue_tags":["unknown"]'),
            "schema_error",
        ),
        (EXAMPLE_ANSWER.replace('"b003"', '"b003","b003"'), "schema_error"),
        (EXAMPLE_ANSWER.replace('"b003"', '"missing"'), "reference_error"),
        (EXAMPLE_ANSWER.replace('"b003"', ""), "reference_error"),
        ('{"instance_id":"demo_01",' + EXAMPLE_ANSWER[1:], "schema_error"),
        (LLMTransportError("timed out", transport_attempts=2), "transport_error"),
        (
            LLMResponse(EXAMPLE_ANSWER, model="fake", finish_reason="length"),
            "truncated_response",
        ),
    ],
)
def test_technical_failures_are_distinct_and_do_not_retry(
    loader, answer, reason
) -> None:
    (example,) = loader.load_inputs(EXAMPLE_INPUT)
    client = FakeClient([answer])
    result = run_baseline(example, Completion(client, 0, 1024, 32768), loader.schemas)
    assert isinstance(result, FailureOutcome)
    assert result.reason == reason
    assert result.failure.trace.content_calls == len(client.calls) == 1
    assert result.failure.trace.transport_attempts == 0


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("refusal", "", "invalid_message_content"),
        ("audio", {}, "invalid_message_content"),
        ("function_call", {}, "unexpected_tool_calls"),
    ],
)
@pytest.mark.parametrize("send_null", [False, True])
def test_baseline_accepts_only_text_message(
    loader, monkeypatch, field, value, reason, send_null
):
    (example,) = loader.load_inputs(EXAMPLE_INPUT)
    message = {"content": EXAMPLE_ANSWER, field: None if send_null else value}
    body = json.dumps(
        {"model": "stub", "choices": [{"message": message, "finish_reason": "stop"}]}
    ).encode()
    monkeypatch.setenv("SCIAUDIT_TEST_CLIENT_KEY", "synthetic-provider-credential")
    client = OpenAIClient(
        backend="stub",
        model="stub",
        base_url="https://stub.invalid",
        api_key_env="SCIAUDIT_TEST_CLIENT_KEY",
        opener=lambda request, timeout: BytesIO(body),
    )
    result = run_baseline(example, Completion(client, 0, 1024, 32768), loader.schemas)
    if send_null:
        assert isinstance(result, PredictionOutcome)
    else:
        assert isinstance(result, FailureOutcome)
        assert result.reason == reason
        assert result.failure.trace.transport_attempts == 1


def test_insufficient_is_a_prediction(loader) -> None:
    (example,) = loader.load_inputs(EXAMPLE_INPUT)
    answer = EXAMPLE_ANSWER.replace("warranted", "insufficient").replace('"b003"', "")
    result = run_baseline(
        example, Completion(FakeClient([answer]), 0, 1024, 32768), loader.schemas
    )
    assert isinstance(result, PredictionOutcome)
    assert result.prediction.data["verdict"] == "insufficient"


def cli(
    script: str, *args: Path | str, encoding: str = "utf-8"
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", ROOT / script, *args],
        cwd=ROOT,
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": encoding},
        encoding=encoding,
        check=False,
    )


def score(paths: RunPaths) -> dict:
    result = cli(
        "scripts/score.py",
        "--inputs",
        paths.inputs,
        "--gold",
        GOLD,
        "--pred",
        paths.predictions,
        "--failures",
        paths.failures,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture
def paths(tmp_path: Path) -> RunPaths:
    return RunPaths(
        EXAMPLE_INPUT,
        tmp_path / "predictions.jsonl",
        tmp_path / "predictions.failures.jsonl",
        tmp_path / "logs",
    )


def test_cli_baseline_validates_and_scores_the_scripted_answer(paths: RunPaths) -> None:
    config_path = paths.predictions.with_name("config.json")
    config_path.write_text(
        '{"max_tokens":512,"temperature":0.25,"retrieval":{"mode":"bm25","top_k":4}}',
        encoding="utf-8",
    )
    result = cli(
        "run.py",
        "--method",
        "baseline",
        "--backend",
        "fake",
        "--input",
        paths.inputs,
        "--output",
        paths.predictions,
        "--log-dir",
        paths.log_dir,
        "--config",
        config_path,
        "--max-tokens",
        "256",
        "--top-k",
        "8",
    )
    assert result.returncode == 0, result.stderr
    assert paths.predictions.read_bytes().count(b"\n") == 1
    assert b"\r\n" not in paths.predictions.read_bytes()
    (prediction,) = Schemas(ROOT / "schemas").read("prediction", paths.predictions)
    assert prediction.data["confidence"] == Decimal("0.9")
    assert read_failures(paths.failures) == {}

    validation = cli(
        "scripts/validate.py",
        "--kind",
        "prediction",
        "--path",
        paths.predictions,
        "--inputs",
        paths.inputs,
    )
    assert validation.returncode == 0, validation.stderr
    assert "OK (1 records)" in validation.stdout
    report = score(paths)
    assert report["verdict"]["accuracy"] == {
        "numerator": 1,
        "denominator": 1,
        "value": 1,
    }
    assert report["evidence"]["exact_set_match"]["value"] == 1

    (log,) = paths.log_dir.iterdir()
    manifest = json.loads((log / "run.json").read_text(encoding="utf-8"))
    assert manifest["method"] == "baseline"
    assert manifest["backend"] == "fake"
    assert manifest["input"] == str(paths.inputs)
    assert manifest["started_utc"]
    assert (
        manifest["processed"] == manifest["written"] == manifest["content_calls"] == 1
    )
    assert manifest["failed"] == manifest["transport_attempts"] == 0
    assert manifest["config"]["temperature"] == 0.25
    assert manifest["config"]["max_tokens"] == 256
    assert manifest["config"]["retrieval"]["mode"] == "bm25"
    assert manifest["config"]["retrieval"]["top_k"] == 8
    trace = json.loads((log / "trace.jsonl").read_text(encoding="utf-8"))
    assert trace["stages"][0]["trace"]["response"]["text"] == EXAMPLE_ANSWER

    previous = paths.predictions.read_bytes()
    with pytest.raises(FileExistsError):
        run(Config(method="baseline"), paths)
    assert paths.predictions.read_bytes() == previous
    assert list(paths.log_dir.iterdir()) == [log]


@pytest.mark.parametrize("surrogate", ["\ud800", r"\ud800"])
def test_lone_surrogate_is_traced_and_scored_as_a_failure(paths, surrogate) -> None:
    raw = EXAMPLE_ANSWER.replace("Table 1", surrogate)
    client = FakeClient([raw])
    assert run(Config(method="baseline"), paths, client=client) == 1
    assert len(client.calls) == 1
    assert paths.predictions.read_bytes() == b""
    assert read_failures(paths.failures) == {"demo_01": "invalid_unicode"}
    (log,) = paths.log_dir.iterdir()
    trace = json.loads((log / "trace.jsonl").read_text(encoding="utf-8"))
    assert trace["stages"][0]["trace"]["response"]["text"] == raw

    report = score(paths)
    assert report["verdict"]["technical_failure_count"] == 1
    assert report["per_instance"][0]["failure_reason"] == "invalid_unicode"


@pytest.mark.parametrize(
    ("flags", "reason"),
    [
        (("--method", "agent"), "method: unsupported_method"),
        (("--backend", "openai"), "backend: unsupported_backend"),
        (("--split", "control"), "split: unsupported_split"),
        (("--resume",), "resume: unsupported_resume"),
    ],
)
def test_unimplemented_modes_fail_before_loading_input(paths, flags, reason) -> None:
    result = cli(
        "run.py",
        "--method",
        "baseline",
        "--input",
        paths.inputs.with_name("not-opened.jsonl"),
        "--output",
        paths.predictions,
        "--log-dir",
        paths.log_dir,
        *flags,
    )
    assert result.returncode == 1
    assert reason in result.stderr
    assert not paths.log_dir.exists()
    assert not paths.predictions.exists()


def test_baseline_rejects_nonfixture_path_before_loading(paths) -> None:
    with pytest.raises(ValueError, match="synthetic_input_required"):
        run(Config(method="baseline"), replace(paths, inputs=paths.predictions))
    assert not paths.predictions.exists()


def test_private_path_guard(tmp_path: Path) -> None:
    assert (
        require_private_path(ROOT / "outputs/private.jsonl", root=ROOT)
        == ROOT / "outputs/private.jsonl"
    )
    assert (
        require_private_path(tmp_path / "private.jsonl", root=ROOT)
        == (tmp_path / "private.jsonl").resolve()
    )
    for path in (ROOT / "private.jsonl", ROOT / "outputs/.gitkeep"):
        with pytest.raises(ValueError, match="not_private_output"):
            require_private_path(path, root=ROOT)
    with TemporaryDirectory(dir=ROOT / "outputs") as directory:
        link = Path(directory) / "alias"
        try:
            link.symlink_to(ROOT, target_is_directory=True)
        except OSError:
            pytest.skip("directory symlinks unavailable")
        with pytest.raises(ValueError, match="not_private_output"):
            require_private_path(link / "private.jsonl", root=ROOT)


def test_run_identity_binds_inputs_and_seed_separately_from_algorithm() -> None:
    snapshot = EXAMPLE_INPUT.read_bytes()
    config = Config(method="baseline")
    method = METHODS["baseline"]
    original = build_identity(config, snapshot, method=method)
    repeat = build_identity(replace(config, seed=42), snapshot, method=method)
    cohort = build_identity(
        replace(config, split="development"), snapshot, method=method
    )
    edited = build_identity(config, snapshot + b"\n", method=method)
    assert (
        repeat.algorithm == cohort.algorithm == edited.algorithm == original.algorithm
    )
    assert len({item.fingerprint for item in (original, repeat, cohort, edited)}) == 4

    changed_prompt = build_identity(
        config, snapshot, method=replace(method, prompts={"baseline": "different"})
    )
    changed_model = build_identity(
        replace(config, model="different"), snapshot, method=method
    )
    assert (
        len(
            {
                item.algorithm.fingerprint
                for item in (edited, changed_prompt, changed_model)
            }
        )
        == 3
    )


def test_identity_sources_and_prompts_come_from_method_declaration() -> None:
    baseline = METHODS["baseline"]
    other = replace(
        baseline, sources=("src/agent.py",), prompts={"analysis": "analysis prompt"}
    )
    config = Config(method="agent")
    identity = build_identity(config, b"", method=other).algorithm
    assert "src/agent.py" in identity.source_sha256
    assert "src/baseline.py" not in identity.source_sha256
    assert identity.prompt_sha256 == {
        "analysis": sha256(b"analysis prompt").hexdigest()
    }


def test_case_alias_cannot_bypass_private_path_guard() -> None:
    alias = ROOT.with_name(ROOT.name.upper())
    if not alias.exists() or not alias.samefile(ROOT):
        pytest.skip("worktree has no case alias on this filesystem")
    with pytest.raises(ValueError, match="not_private_output"):
        require_private_path(alias / "untracked-directory" / "private.jsonl", root=ROOT)


def test_nonfake_client_cannot_impersonate_fake(paths) -> None:
    class OtherClient:
        backend = "fake"

        def complete(self, messages, **settings):
            pytest.fail("Client/backend mismatch reached complete()")

    with pytest.raises(ValueError, match="client_backend_mismatch"):
        run(Config(method="baseline"), paths, client=OtherClient())
    assert not paths.log_dir.exists()


def test_injected_fake_still_requires_fake_model(paths) -> None:
    client = FakeClient([LLMResponse(EXAMPLE_ANSWER, model="provider-model")])
    with pytest.raises(ValueError, match="invalid_fake_model"):
        run(Config(method="baseline", model="provider-model"), paths, client=client)
    assert client.calls == []
    assert not paths.log_dir.exists()


def test_fake_client_cannot_claim_provider_backend(paths) -> None:
    class MislabelledFake(FakeClient):
        @property
        def backend(self) -> str:
            return "openai"

    client = MislabelledFake([EXAMPLE_ANSWER])
    for backend, code in (
        ("fake", "client_backend_mismatch"),
        ("openai", "unsupported_backend"),
    ):
        with pytest.raises(ValueError, match=code):
            run(Config(method="baseline", backend=backend), paths, client=client)
    assert client.calls == []
    assert not paths.log_dir.exists()


@pytest.mark.parametrize(
    "number", ["0.1234567890123456789012345", "0.99999999999999999999", "1e-400"]
)
def test_confidence_round_trips_as_an_exact_json_number(paths, number) -> None:
    client = FakeClient([EXAMPLE_ANSWER.replace("0.9", number)])
    assert run(Config(method="baseline"), paths, client=client) == 0
    (prediction,) = Schemas(ROOT / "schemas").read("prediction", paths.predictions)
    assert prediction.data["confidence"] == Decimal(number)


@pytest.fixture
def synthetic_input(paths, monkeypatch):
    path = paths.predictions.with_name("inputs.jsonl")
    row = json.loads(EXAMPLE_INPUT.read_bytes())
    monkeypatch.setattr(runner, "EXAMPLE_INPUT", path.resolve())
    return replace(paths, inputs=path.resolve()), row


def write_inputs(path, *rows):
    path.write_bytes(b"".join(json.dumps(row).encode("utf-8") + b"\n" for row in rows))


def test_synthetic_preflight_hashes_and_loads_one_snapshot(
    synthetic_input, monkeypatch
):
    paths, row = synthetic_input
    write_inputs(paths.inputs, row)
    original = paths.inputs.read_bytes()
    expected_bids = tuple(
        block.bid for block in PaperLoader(ROOT).load_paper(row["article_path"]).blocks
    )
    read_bytes = Path.read_bytes
    input_reads = []

    def replace_after_read(path):
        if path != paths.inputs:
            return read_bytes(path)
        data = read_bytes(path)
        input_reads.append(path)
        write_inputs(
            paths.inputs,
            {**row, "article_path": "data/examples/SYNTH_P01_reordered.json"},
        )
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    client = FakeClient([EXAMPLE_ANSWER])
    assert run(Config(method="baseline"), paths, client=client) == 0
    assert input_reads == [paths.inputs]
    blocks = json.loads(client.calls[0][1].content)["blocks"]
    assert tuple(block["bid"] for block in blocks) == expected_bids
    (directory,) = paths.log_dir.iterdir()
    manifest = json.loads((directory / "run.json").read_bytes())
    assert manifest["identity"]["inputs_sha256"] == sha256(original).hexdigest()
    assert {path.name for path in directory.iterdir()} == {"run.json", "trace.jsonl"}


def test_cli_input_diagnostic_omits_private_value(synthetic_input, capsys):
    paths, row = synthetic_input
    write_inputs(
        paths.inputs,
        row,
        {
            **row,
            "claim": {**row["claim"], "source_location": ["PRIVATE_INPUT_DIAGNOSTIC"]},
        },
    )
    assert (
        runner.main(
            [
                "--method",
                "baseline",
                "--input",
                str(paths.inputs),
                "--output",
                str(paths.predictions),
                "--log-dir",
                str(paths.log_dir),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "PRIVATE_INPUT_DIAGNOSTIC" not in err
    assert f"{paths.inputs}:2: invalid_input_schema" in err


def test_client_diagnostic_omits_exception_text(paths, capsys):
    secret = "PRIVATE_CLIENT_DIAGNOSTIC"
    client = FakeClient([LLMTransportError(secret)])
    assert run(Config(method="baseline"), paths, client=client) == 1
    (directory,) = paths.log_dir.iterdir()
    trace = (directory / "trace.jsonl").read_text(encoding="utf-8")
    assert "transport_error" in trace and "baseline" in trace
    assert secret not in trace
    assert secret not in (directory / "run.json").read_text(encoding="utf-8")
    assert secret not in capsys.readouterr().err


def test_blank_instance_id_is_rejected_before_first_call(synthetic_input):
    paths, row = synthetic_input
    write_inputs(paths.inputs, row, {**row, "instance_id": " \t "})
    client = FakeClient([EXAMPLE_ANSWER, LLMTransportError("offline")])
    with pytest.raises(ValueError, match="blank_instance_id"):
        run(Config(method="baseline"), paths, client=client)
    assert client.calls == []
    assert not paths.predictions.exists() and not paths.failures.exists()


def test_mixed_run_persists_disjoint_success_and_failure(synthetic_input):
    paths, row = synthetic_input
    failed_id = "demo_02"
    write_inputs(paths.inputs, row, {**row, "instance_id": failed_id})
    client = FakeClient([EXAMPLE_ANSWER, "not JSON"])
    assert run(Config(method="baseline"), paths, client=client) == 1
    (prediction,) = read_records(paths.predictions, jsonl=True)
    assert prediction.data["instance_id"] == row["instance_id"]
    assert read_failures(paths.failures) == {failed_id: "invalid_json"}
    assert len(client.calls) == 2
    # The scorer needs Gold for both IDs. Duplicate only the synthetic fixture.
    gold = paths.predictions.with_name("gold.jsonl")
    annotation = json.loads(GOLD.read_bytes())
    write_inputs(gold, annotation, {**annotation, "instance_id": failed_id})
    result = cli(
        "scripts/score.py",
        "--inputs",
        paths.inputs,
        "--gold",
        gold,
        "--pred",
        paths.predictions,
        "--failures",
        paths.failures,
    )
    assert result.returncode == 0, result.stderr
    verdict = json.loads(result.stdout)["verdict"]
    assert verdict["accuracy"]["numerator"] == 1
    assert verdict["technical_failure_count"] == 1


def test_invalid_outgoing_utf8_does_not_reach_client(synthetic_input):
    paths, row = synthetic_input
    write_inputs(paths.inputs, {**row, "claim": {"text": "\ud800"}})
    client = FakeClient([EXAMPLE_ANSWER])
    assert run(Config(method="baseline"), paths, client=client) == 1
    assert client.calls == []
    assert read_failures(paths.failures) == {
        row["instance_id"]: "invalid_request_unicode"
    }
    (directory,) = paths.log_dir.iterdir()
    manifest = json.loads((directory / "run.json").read_bytes())
    assert manifest["content_calls"] == manifest["transport_attempts"] == 0


def test_run_location_is_stable_for_the_same_identity(paths):
    config = Config(method="baseline")
    assert run(config, paths) == 0
    (directory,) = paths.log_dir.iterdir()
    manifest = json.loads((directory / "run.json").read_bytes())
    assert directory.name == f"baseline-{manifest['run_fingerprint']}"
    with pytest.raises(FileExistsError):
        run(
            config,
            replace(
                paths,
                predictions=paths.predictions.with_name("new.jsonl"),
                failures=paths.failures.with_name("new.failures.jsonl"),
            ),
        )


def test_runner_does_not_read_gold_or_prior_outputs(paths, monkeypatch):
    allowed_data = {
        EXAMPLE_INPUT,
        ROOT / runner.EXAMPLE_PAPER,
        ROOT / "data/papers/papers.lock",
    }
    forbidden_trees = (ROOT / "outputs", ROOT / "logs", paths.predictions.parent)

    def spy(opener):
        def open_file(file, mode="r", *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)) and (
                "r" in mode or "+" in mode
            ):
                path = Path(os.fsdecode(file)).resolve()
                if path.is_relative_to(ROOT / "data"):
                    assert path in allowed_data, f"Unexpected data read: {path}"
                if any(path.is_relative_to(tree) for tree in forbidden_trees):
                    assert path.parent.parent == paths.log_dir and path.name.startswith(
                        ".inputs-"
                    ), f"Unexpected artifact read: {path}"
            return opener(file, mode, *args, **kwargs)

        return open_file

    monkeypatch.setattr(io, "open", spy(io.open))
    monkeypatch.setattr(builtins, "open", spy(builtins.open))
    assert run(Config(method="baseline"), paths) == 0


def test_generation_settings_reach_client(paths, monkeypatch):
    complete = FakeClient.complete

    def checked_complete(self, messages, **settings):
        assert settings == {
            "temperature": 0.35,
            "max_tokens": 256,
            "seed": 42,
            "response_format_json": False,
            "call_type": "main_call",
        }
        return complete(self, messages, **settings)

    monkeypatch.setattr(FakeClient, "complete", checked_complete)
    client = FakeClient([EXAMPLE_ANSWER])
    config = Config(
        method="baseline",
        temperature=0.35,
        max_tokens=256,
        seed=42,
        response_format_json=False,
    )
    assert run(config, paths, client=client) == 0
    assert len(client.calls) == 1


@pytest.mark.parametrize("valid_output", [True, False])
def test_cli_prints_paths_with_ascii_streams(paths, valid_output):
    output = paths.predictions if valid_output else ROOT / "untracked-pārbaude.jsonl"
    result = cli(
        "run.py",
        "--method",
        "baseline",
        "--input",
        paths.inputs,
        "--output",
        output,
        "--log-dir",
        paths.log_dir / "pārbaude",
        encoding="ascii",
    )
    if valid_output:
        assert result.returncode == 0, result.stderr
        assert r"p\u0101rbaude" in result.stdout
    else:
        assert result.returncode == 1
        assert r"untracked-p\u0101rbaude.jsonl: not_private_output" in result.stderr


@pytest.mark.skipif(
    sys.platform != "win32", reason="Windows junction and redirected UTF-8 streams"
)
def test_windows_cli_checks_junction_and_non_ascii_paths(paths):
    success = cli(
        "run.py",
        "--method",
        "baseline",
        "--input",
        paths.inputs,
        "--output",
        paths.predictions,
        "--log-dir",
        paths.log_dir / "pārbaude",
    )
    assert success.returncode == 0, success.stderr
    assert "pārbaude" in success.stdout
    junction = paths.predictions.with_name("savienojums-ā")
    created = subprocess.run(
        ["cmd.exe", "/c", "mklink", "/J", str(junction), str(ROOT)],
        capture_output=True,
        check=False,
    )
    assert created.returncode == 0, created.stderr
    try:
        result = cli(
            "run.py",
            "--method",
            "baseline",
            "--input",
            paths.inputs,
            "--output",
            junction / "nesekots-ā.jsonl",
            "--log-dir",
            paths.log_dir,
        )
        assert result.returncode == 1
        assert "nesekots-ā.jsonl" in result.stderr
        assert "not_private_output" in result.stderr
    finally:
        junction.rmdir()


def test_fake_subclass_cannot_run_as_fake(paths):
    class OverridingFake(FakeClient):
        def complete(self, messages, **settings):
            pytest.fail("Fake subclass reached complete()")

    with pytest.raises(ValueError, match="client_backend_mismatch"):
        run(Config(method="baseline"), paths, client=OverridingFake([EXAMPLE_ANSWER]))
    assert not paths.log_dir.exists()


@pytest.mark.parametrize(
    "base, code, expected",
    [
        (LLMError, "invalid_provider_response", "invalid_provider_response"),
        (LLMTransportError, "timeout", "timeout"),
        (LLMTransportError, "PRIVATE_CODE", "client_error"),
    ],
)
def test_completion_exposes_only_stable_client_codes(base, code, expected):
    class ClientFailure(base):
        reason = code

    error = ClientFailure("PRIVATE_EXCEPTION", transport_attempts=2)
    client = FakeClient([error])
    result = Completion(client, 0, 1024, 32768).request("prompt", {}, stage="test")
    assert isinstance(result, StageFailure)
    assert result.reason == expected
    assert result.trace.transport_attempts == 0
    assert "PRIVATE_EXCEPTION" not in repr(result)


def test_completion_preserves_fractional_stage_input():
    parsed = Completion(
        FakeClient(['{"fraction":0.99999999999999999999,"tiny":1e-400}']),
        0,
        1024,
        32768,
    ).request("prompt", {}, stage="analysis")
    assert isinstance(parsed, StageSuccess)
    client = FakeClient(["{}"])
    result = Completion(client, 0, 1024, 32768).request(
        "prompt", {"analysis": parsed.record.data}, stage="verification"
    )
    assert isinstance(result, StageSuccess)
    assert json.loads(client.calls[0][1].content, parse_float=Decimal) == {
        "analysis": {
            "fraction": Decimal("0.99999999999999999999"),
            "tiny": Decimal("1e-400"),
        }
    }


def test_cli_dot_output_has_its_own_diagnostic(paths, capsys):
    assert (
        runner.main(
            ["--method", "baseline", "--input", str(paths.inputs), "--output", "."]
        )
        == 1
    )
    assert capsys.readouterr().err == ".: invalid_output_path\n"


def test_cli_does_not_classify_run_value_errors_as_config(paths, monkeypatch):
    def fail(*args):
        raise ValueError("run failure")

    monkeypatch.setattr(runner, "run", fail)
    with pytest.raises(ValueError, match="run failure"):
        runner.main(
            [
                "--method",
                "baseline",
                "--input",
                str(paths.inputs),
                "--output",
                str(paths.predictions),
            ]
        )


def test_git_check_ignore_error_has_its_own_diagnostic(monkeypatch):
    def git(args, **kwargs):
        if args[1] == "check-ignore":
            return subprocess.CompletedProcess(args, 128, b"", b"PRIVATE_GIT_ERROR")
        return subprocess.CompletedProcess(args, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", git)
    path = ROOT / "outputs/predictions.jsonl"
    with pytest.raises(ValueError, match="cannot_verify_output") as error:
        require_private_path(path, root=ROOT)
    assert str(error.value) == f"{path}: cannot_verify_output"


@pytest.mark.parametrize("duplicate", [True, False])
def test_input_diagnostic_distinguishes_duplicate_ids_from_paper_errors(
    synthetic_input, monkeypatch, duplicate
):
    paths, row = synthetic_input
    rows = (row, row) if duplicate else (row,)
    write_inputs(paths.inputs, *rows)

    def fail(*args):
        raise DataValidationError("PRIVATE_PAPER_ERROR")

    monkeypatch.setattr(PaperLoader, "load_paper_for", fail)
    client = FakeClient([EXAMPLE_ANSWER])
    with pytest.raises(ValueError) as error:
        run(Config(method="baseline"), paths, client=client)
    line, code = (2, "duplicate_instance_id") if duplicate else (1, "paper_load_error")
    assert str(error.value) == f"{paths.inputs}:{line}: {code}"
    assert client.calls == []


@pytest.mark.parametrize("script_error", [False, True])
def test_baseline_fake_owns_model_usage_and_transport_accounting(loader, script_error):
    (example,) = loader.load_inputs(EXAMPLE_INPUT)
    response = LLMResponse(
        EXAMPLE_ANSWER,
        model="provider-model",
        prompt_tokens=20,
        completion_tokens=5,
        total_tokens=25,
        latency_s=1,
        transport_attempts=3,
        attempt_latencies_s=(1, 1, 1),
        total_latency_s=6,
    )
    error = LLMTransportError(
        "scripted",
        response=response,
        transport_attempts=3,
        attempt_latencies_s=(1, 1, 1),
        total_latency_s=6,
    )
    client = FakeClient([error if script_error else response])
    result = run_baseline(example, Completion(client, 0, 1024, 32768), loader.schemas)
    assert isinstance(result, FailureOutcome if script_error else PredictionOutcome)
    trace = result.stages[0].trace
    assert trace.content_calls == 1
    assert trace.transport_attempts == 0
    assert trace.attempt_latencies_s == ()
    assert trace.total_latency_s is None
    assert trace.response == LLMResponse(
        EXAMPLE_ANSWER, model="fake", transport_attempts=0
    )
