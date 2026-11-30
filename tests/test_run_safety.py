"""Offline tests of run ownership, provenance and process-death recovery."""

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from dataclasses import replace
from errno import EIO
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

import run as runner
import src.run_config as settings
import src.run_files as files
import src.run_store as storage
from run import EXAMPLE_ANSWER, EXAMPLE_INPUT, METHODS, ROOT, Config, RunPaths, run
from src.llm import FakeClient
from src.paper_loader import PaperLoader
from src.run_files import RunError

CONFIG = Config(method="baseline")
STOP = 83
CHILD = """
import os
import sys
from pathlib import Path
from dataclasses import replace as with_paths
import run as runner
import src.run_store as storage
from src.llm import FakeClient

base = Path(sys.argv[1])
step = sys.argv[2]
paths = runner.RunPaths(
    base / 'inputs.jsonl', base / 'predictions.jsonl', base / 'failures.jsonl',
    base / 'logs', sanitized_export=base / 'safe.jsonl',
)
if len(sys.argv) > 3:
    paths = with_paths(
        paths, log_dir=Path(sys.argv[3]), predictions=Path(sys.argv[4]),
        failures=base / 'other-failures.jsonl', sanitized_export=None,
    )
runner.EXAMPLE_INPUT = paths.inputs
replace = os.replace
install = storage.install_new
checkpoint_count = 0

def pause_initialization(point):
    if step == point:
        (base / 'initialization-ready').touch()
        sys.stdin.buffer.read(1)

def checkpoint(source, destination):
    global checkpoint_count
    source, destination = Path(source), Path(destination)
    if step == 'hold_claim' and destination.suffix == '.owner':
        replace(source, destination)
        (base / 'claim-ready').write_text(str(destination), encoding='utf-8')
        sys.stdin.buffer.read(1)
        return
    if step == 'before_initialize' and source.name.startswith('.initializing-'):
        os._exit(83)
    if source.name.startswith('.initializing-'):
        pause_initialization('initialize_before_rename')
    if destination.parent.name.startswith('.initializing-'):
        pause_initialization('initialize_pending_saved')
        replace(source, destination)
        pause_initialization('initialize_checkpoint_renamed')
        return
    if destination.name == '.checkpoint.jsonl' and destination.parent.name.startswith('baseline-'):
        checkpoint_count += 1
        if checkpoint_count == 2 and step == 'outcome_pending':
            assert (base / 'request-sent').exists()
            os._exit(83)
        replace(source, destination)
        if (checkpoint_count, step) in {
            (1, 'intent_durable'), (3, 'before_single_publication'),
            (4, 'two_outcomes'), (5, 'before_publication'),
        }:
            os._exit(83)
    else:
        replace(source, destination)

def publish(source, destination):
    install(source, destination)
    if destination.name == step:
        os._exit(83)

os.replace = checkpoint
storage.install_new = publish
if step.startswith('initialize_'):
    mkdir = os.mkdir
    open_file = os.open
    sync_directory = storage.sync_directory

    def stage_created(path, *args, **kwargs):
        mkdir(path, *args, **kwargs)
        if Path(path).name.startswith('.initializing-'):
            pause_initialization('initialize_empty_directory')

    def pending_created(path, *args, **kwargs):
        fd = open_file(path, *args, **kwargs)
        path = Path(path)
        if path.parent.name.startswith('.initializing-') and path.name == '.checkpoint.pending':
            pause_initialization('initialize_empty_pending')
        return fd

    def stage_synced(path):
        sync_directory(path)
        if path.name.startswith('.initializing-'):
            pause_initialization('initialize_directory_synced')

    os.mkdir = stage_created
    os.open = pending_created
    storage.sync_directory = stage_synced
if step in ('outcome_pending', 'intent_durable') or step.startswith('initialize_'):
    send = FakeClient.send

    def mark_sent(self, request, **settings):
        (base / 'request-sent').touch()
        return send(self, request, **settings)

    FakeClient.send = mark_sent
if step == 'hold_lock':
    send = FakeClient.send

    def wait(self, request, **settings):
        (base / 'writer-ready').touch()
        sys.stdin.buffer.read(1)
        return send(self, request, **settings)

    FakeClient.send = wait
if step == 'hold_before_locks':
    check_paths = runner.check_run_paths

    def wait_after_preflight(paths, *, root):
        check_paths(paths, root=root)
        (base / 'preflight-ready').touch()
        sys.stdin.buffer.read(1)

    runner.check_run_paths = wait_after_preflight
try:
    sys.exit(runner.run(runner.Config(method='baseline'), paths, client=FakeClient(
        [runner.EXAMPLE_ANSWER, 'invalid raw answer', runner.EXAMPLE_ANSWER]
    )))
except runner.RunError as error:
    sys.exit(str(error))
"""


@pytest.fixture
def paths(tmp_path, monkeypatch):
    path = tmp_path / "inputs.jsonl"
    path.write_bytes(EXAMPLE_INPUT.read_bytes())
    monkeypatch.setattr(runner, "EXAMPLE_INPUT", path)
    return RunPaths(
        path,
        tmp_path / "predictions.jsonl",
        tmp_path / "failures.jsonl",
        tmp_path / "logs",
        sanitized_export=tmp_path / "safe.jsonl",
    )


def _inputs(paths, count):
    source = json.loads(EXAMPLE_INPUT.read_bytes())
    rows = [{**source, "instance_id": f"test_{number}"} for number in range(count)]
    paths.inputs.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _directory(paths):
    (directory,) = paths.log_dir.iterdir()
    return directory


def _resume(paths, **settings):
    return replace(paths, resume=True, log_dir=_directory(paths), **settings)


def _kill(paths, step):
    child = subprocess.run(
        [sys.executable, "-B", "-c", CHILD, str(paths.inputs.parent), step],
        cwd=ROOT,
        capture_output=True,
        check=False,
        timeout=20,
    )
    assert child.returncode == STOP, child.stderr.decode(errors="replace")


def _competitor(paths, output):
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            CHILD,
            str(paths.inputs.parent),
            "normal",
            str(paths.log_dir.with_name("other-logs")),
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        check=False,
        timeout=20,
    )


def _wait_for(child, marker):
    deadline = time.monotonic() + 15
    while not marker.exists():
        assert child.poll() is None
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _planned_directory(paths):
    snapshot = paths.inputs.read_bytes()
    examples = runner._load_synthetic(paths.inputs, snapshot, runner.Schemas(ROOT / "schemas"))
    identity = runner.build_identity(CONFIG, snapshot, method=METHODS["baseline"], examples=examples)
    return paths.log_dir / f"baseline-{identity.fingerprint}"


@pytest.mark.parametrize(
    "step",
    [
        "before_publication",
        "predictions.jsonl",
        "failures.jsonl",
        "safe.jsonl",
        "trace.jsonl",
        "run.json",
    ],
)
def test_process_death_during_publication(paths, step):
    _inputs(paths, 2)
    _kill(paths, step)
    directory = _directory(paths)
    manifest = directory / "run.json"
    if step == "predictions.jsonl":
        _assert_consumer_sees_complete_run(paths)
    else:
        assert not paths.predictions.exists()
    assert not list(paths.inputs.parent.rglob(".inputs-*"))
    with pytest.raises(FileExistsError):
        run(CONFIG, paths, client=FakeClient([]))

    client = FakeClient([])
    resume = _resume(paths)
    assert run(CONFIG, resume, client=client) == 1
    assert not client.calls
    data = json.loads(manifest.read_bytes())
    files = {
        "predictions": paths.predictions,
        "failures": paths.failures,
        "trace": directory / "trace.jsonl",
        "sanitized_export": paths.sanitized_export,
    }
    assert data["publication"] == {
        "method": "baseline",
        "inputs_sha256": sha256(paths.inputs.read_bytes()).hexdigest(),
        "sha256": {kind: sha256(path.read_bytes()).hexdigest() for kind, path in files.items()},
    }
    assert json.loads(paths.predictions.read_bytes())["instance_id"] == "test_0"
    assert json.loads(paths.failures.read_bytes()) == {
        "instance_id": "test_1",
        "reason": "invalid_json",
    }
    assert data["processed"] == data["content_calls"] == 2
    assert data["written"] == data["failed"] == 1
    assert data["transport_attempts"] == data["format_repairs"] == 0
    assert data["usage"] == dict.fromkeys(("prompt_tokens", "completion_tokens", "total_tokens"))
    assert data["cost"] is None
    assert data["wall_seconds"] >= 0
    assert data["identity"]["algorithm"]["e5_revision"]
    assert data["identity"]["selected_papers"][0]["article_path"] == runner.EXAMPLE_PAPER
    assert (directory / "trace.jsonl").read_text().count("invalid raw answer") == 1
    assert "invalid raw answer" not in paths.sanitized_export.read_text()
    assert {p.name for p in directory.iterdir()} == {"run.json", "trace.jsonl"}
    assert not list(paths.inputs.parent.rglob("*.pending"))
    before = {path: path.read_bytes() for path in (*files.values(), manifest)}
    assert run(CONFIG, resume, client=client) == 1
    assert not client.calls
    assert all(path.read_bytes() == raw for path, raw in before.items())


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX SIGKILL")
@pytest.mark.parametrize(
    ("step", "artifact", "has_contents"),
    [
        ("initialize_empty_directory", None, False),
        ("initialize_empty_pending", ".checkpoint.pending", False),
        ("initialize_pending_saved", ".checkpoint.pending", True),
        ("initialize_checkpoint_renamed", ".checkpoint.jsonl", True),
        ("initialize_directory_synced", ".checkpoint.jsonl", True),
        ("initialize_before_rename", ".checkpoint.jsonl", True),
    ],
)
def test_sigkill_during_initialization_releases_all_claims(paths, step, artifact, has_contents):
    with subprocess.Popen(
        [sys.executable, "-B", "-c", CHILD, str(paths.inputs.parent), step],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        try:
            _wait_for(child, paths.inputs.with_name("initialization-ready"))
        finally:
            child.kill()
            child.communicate(timeout=20)
    assert child.returncode == -signal.SIGKILL
    assert not paths.inputs.with_name("request-sent").exists()
    assert not paths.predictions.exists() and not paths.failures.exists()
    (staging,) = paths.log_dir.iterdir()
    before = {path.name: path.read_bytes() for path in staging.iterdir()}
    assert set(before) == ({artifact} if artifact else set())
    assert bool(before.get(artifact)) == has_contents
    planned = _planned_directory(paths)
    destinations = (paths.predictions, paths.failures, paths.sanitized_export)
    assert all(json.loads(_claim_path(path).read_bytes()) == str(planned) for path in destinations)
    client = FakeClient([EXAMPLE_ANSWER])
    alternate = replace(paths, log_dir=paths.log_dir.with_name("other-logs"))
    assert run(CONFIG, alternate, client=client) == 0
    assert len(client.calls) == 1
    assert all(path.is_file() and not _claim_path(path).exists() for path in destinations)
    assert set(paths.log_dir.iterdir()) == {staging}
    assert {path.name: path.read_bytes() for path in staging.iterdir()} == before


def test_competing_process_cannot_publish_in_initializing_directory(paths):
    planned = _planned_directory(paths)
    staging = planned.with_name(f".initializing-{planned.name}")
    target = staging / ".checkpoint.jsonl"
    other = _competitor(paths, target)
    assert other.returncode == 1, other.stderr
    assert b"reserved_run_path" in other.stderr
    assert not staging.exists()
    staging.mkdir(parents=True)
    target.write_bytes(b"pre-existing bytes")
    _kill(paths, "before_initialize")
    assert target.read_bytes() == b"pre-existing bytes"
    initialized = set(paths.log_dir.iterdir()) - {staging}
    (fresh,) = initialized
    assert fresh.name.startswith(f"{staging.name}-")


def test_initializing_directory_collision_preserves_checkpoint(paths, monkeypatch):
    planned = _planned_directory(paths)
    nonce = "a" * 32
    monkeypatch.setattr(storage, "uuid4", lambda: SimpleNamespace(hex=nonce))
    staging = planned.with_name(f".initializing-{planned.name}-{nonce}")
    staging.mkdir(parents=True)
    existing = staging / ".checkpoint.jsonl"
    existing.write_bytes(b"pre-existing bytes")
    client = FakeClient([EXAMPLE_ANSWER])
    with pytest.raises(FileExistsError):
        run(CONFIG, paths, client=client)
    assert not client.calls and not planned.exists()
    assert existing.read_bytes() == b"pre-existing bytes"


def test_competing_process_cannot_take_live_runs_future_trace(paths):
    directory = _planned_directory(paths)
    target = directory / "trace.jsonl"
    with subprocess.Popen(
        [sys.executable, "-B", "-c", CHILD, str(paths.inputs.parent), "hold_lock"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        try:
            _wait_for(child, paths.inputs.with_name("writer-ready"))
            assert (directory / ".checkpoint.jsonl").is_file() and not target.exists()
            other = _competitor(paths, target)
            assert other.returncode == 1, other.stderr
            assert b"reserved_run_path" in other.stderr
            assert not target.exists()
            _, stderr = child.communicate(input=b"1", timeout=20)
            assert child.returncode == 0, stderr
        finally:
            if child.poll() is None:
                child.kill()
    assert target.is_file() and paths.predictions.is_file()


def test_rechecks_run_subtree_after_acquiring_locks(paths):
    directory = _planned_directory(paths)
    target = directory / "arbitrary.jsonl"
    parent = paths.inputs.parent
    with subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            CHILD,
            str(parent),
            "hold_before_locks",
            str(parent / "other-logs"),
            str(target),
        ],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        try:
            _wait_for(child, parent / "preflight-ready")
            assert not directory.exists()
            assert run(CONFIG, paths) == 0
            _, stderr = child.communicate(input=b"1", timeout=20)
            assert child.returncode == 1 and b"reserved_run_path" in stderr
        finally:
            if child.poll() is None:
                child.kill()
    assert not target.exists()


@pytest.mark.parametrize(
    "namespace",
    ["initializing", "publication_staging", "locks", "checkpoint_run", "committed_run"],
)
@pytest.mark.parametrize("argument", ["inputs", "failures", "log_dir"])
def test_reserved_paths_are_refused_before_input_read_or_calls(paths, namespace, argument):
    folder = paths.inputs.parent
    directories = {
        "initializing": folder / ".INITIALIZING-another-run",
        "publication_staging": folder / ".run-abc.pending",
        "locks": ROOT / "logs/.locks",
        "checkpoint_run": folder / "interrupted-run",
        "committed_run": folder / "other-run",
    }
    directory = directories[namespace]
    if namespace in {"checkpoint_run", "committed_run"}:
        directory.mkdir()
        if namespace == "committed_run":
            (directory / "run.json").write_bytes(b'{"run_fingerprint":"test"}')
        else:
            (directory / ".checkpoint.jsonl").touch()
    target = directory / "nested/file.jsonl"
    if namespace in {"checkpoint_run", "committed_run"} and argument == "log_dir":
        target = directory
    with pytest.raises(RunError, match="reserved_run_path"):
        run(CONFIG, replace(paths, **{argument: target}))


def test_resume_skips_complete_success_and_failure(paths):
    _inputs(paths, 3)
    _kill(paths, "two_outcomes")
    assert not paths.predictions.exists() and not paths.failures.exists()
    client = FakeClient([EXAMPLE_ANSWER])
    assert run(CONFIG, _resume(paths), client=client) == 1
    assert len(client.calls) == 1
    assert [json.loads(line)["instance_id"] for line in paths.predictions.read_bytes().splitlines()] == [
        "test_0",
        "test_2",
    ]
    assert json.loads(paths.failures.read_bytes())["instance_id"] == "test_1"


@pytest.mark.parametrize(
    "change",
    [
        "inputs_sha256",
        "selected_papers",
        "temperature",
        "seed",
        "prompt_sha256",
        "source_sha256",
        "papers_lock_sha256",
    ],
)
def test_resume_names_identity_mismatch_without_calls(paths, monkeypatch, change):
    assert run(CONFIG, paths) == 0
    before = {path: path.read_bytes() for path in paths.inputs.parent.rglob("*") if path.is_file()}
    config = CONFIG
    if change == "inputs_sha256":
        paths.inputs.write_bytes(paths.inputs.read_bytes().replace(b"82.0", b"82.1"))
    elif change == "selected_papers":
        load = PaperLoader.load_paper_for

        def changed(self, claim):
            paper = load(self, claim)
            block = replace(paper.blocks[0], text="same bid, amended content")
            return replace(paper, blocks=(block, *paper.blocks[1:]))

        monkeypatch.setattr(PaperLoader, "load_paper_for", changed)
    elif change in ("temperature", "seed"):
        config = replace(CONFIG, **{change: 1})
    elif change == "prompt_sha256":
        method = replace(METHODS["baseline"], prompts={"baseline": "changed prompt"})
        monkeypatch.setitem(METHODS, "baseline", method)
    else:
        from pathlib import Path

        read_bytes = Path.read_bytes
        relative = "run.py" if change == "source_sha256" else "data/papers/papers.lock"

        def changed(path):
            raw = read_bytes(path)
            return raw + b"\n" if path == ROOT / relative else raw

        monkeypatch.setattr(Path, "read_bytes", changed)
    client = FakeClient([])
    with pytest.raises(RunError, match=f"resume_mismatch: .*{change}"):
        run(config, _resume(paths), client=client)
    assert not client.calls
    assert all(path.read_bytes() == raw for path, raw in before.items() if path != paths.inputs)


@pytest.mark.parametrize(
    "fault",
    [
        "checkpoint",
        "torn_prediction",
        "middle_failure",
        "unknown_bid",
        "duplicate_outcome",
        "published_partial",
    ],
)
def test_resume_rejects_corrupt_outcomes_with_location(paths, fault):
    _inputs(paths, 2)
    if fault in {"checkpoint", "published_partial"}:
        _kill(paths, "two_outcomes" if fault == "checkpoint" else "failures.jsonl")
    else:
        assert run(CONFIG, paths, client=FakeClient([EXAMPLE_ANSWER, "invalid"])) == 1
    location = 1
    if fault == "checkpoint":
        target = _directory(paths) / ".checkpoint.jsonl"
        location = 6
        damaged = target.read_bytes() + b'{"incomplete"'
    elif fault in {"torn_prediction", "published_partial"}:
        target = paths.predictions if fault == "torn_prediction" else paths.failures
        damaged = target.read_bytes().rstrip(b"\n")
    elif fault == "unknown_bid":
        target = paths.predictions
        damaged = target.read_bytes().replace(b'"b003"', b'"b777"')
    elif fault == "duplicate_outcome":
        target = paths.failures
        damaged = b'{"instance_id":"test_0","reason":"invalid_json"}\n'
    else:
        target = paths.failures
        valid = target.read_bytes()
        damaged = valid + b"invalid JSON\n" + valid
        location = 2
    target.write_bytes(damaged)
    before = {path: path.read_bytes() for path in paths.inputs.parent.rglob("*") if path.is_file()}
    client = FakeClient([])
    with pytest.raises(RunError) as error:
        run(CONFIG, _resume(paths), client=client)
    assert str(error.value).startswith(f"{target}:{location}:")
    assert not client.calls
    assert all(path.read_bytes() == raw for path, raw in before.items())


@pytest.mark.parametrize("alias", ["case", "ancestor", "log_parent", "export", "input"])
def test_overlap_is_refused_before_model_call(paths, alias):
    changes = {
        "case": {"failures": paths.predictions.with_name("PREDICTIONS.JSONL")},
        "ancestor": {"failures": paths.predictions / "child.jsonl"},
        "log_parent": {"failures": paths.log_dir},
        "export": {"sanitized_export": paths.failures},
        "input": {"predictions": paths.inputs},
    }
    client = FakeClient([EXAMPLE_ANSWER])
    with pytest.raises(RunError, match="overlapping_outputs"):
        run(CONFIG, replace(paths, **changes[alias]), client=client)
    assert not client.calls
    assert not paths.log_dir.exists()


@pytest.mark.parametrize("artifact", ["predictions", "failures", "sanitized_export"])
def test_existing_empty_target_blocks_fresh_run(paths, artifact):
    target = getattr(paths, artifact)
    target.touch()
    client = FakeClient([EXAMPLE_ANSWER])
    with pytest.raises(FileExistsError):
        run(CONFIG, paths, client=client)
    assert not client.calls
    assert target.read_bytes() == b""
    assert not paths.log_dir.exists()


def test_concurrent_writer_cannot_take_same_destination(paths):
    parent = paths.inputs.parent
    other = FakeClient([EXAMPLE_ANSWER])
    with subprocess.Popen(
        [sys.executable, "-B", "-c", CHILD, str(parent), "hold_lock"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        try:
            deadline = time.monotonic() + 10
            while not (parent / "writer-ready").exists():
                assert child.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.01)
            alternate = replace(paths, log_dir=paths.log_dir.with_name("other-logs"))
            with pytest.raises(RunError, match="run_busy"):
                run(CONFIG, alternate, client=other)
            _, stderr = child.communicate(input=b"1", timeout=10)
            assert child.returncode == 0, stderr.decode(errors="replace")
        finally:
            if child.poll() is None:
                child.kill()
    assert not other.calls


def test_original_publication_error_survives_failed_cleanup(paths, monkeypatch):
    from pathlib import Path

    _inputs(paths, 2)
    install, unlink = storage.install_new, Path.unlink
    error = PermissionError("injected publication error")
    stages = []
    attempted = []

    def fail(source, dest):
        if dest == paths.failures:
            assert source.is_file()
            stages.append(source)
            raise error
        return install(source, dest)

    def fail_cleanup(path, *args, **kwargs):
        if path in stages:
            attempted.append(path)
            raise OSError("injected cleanup error")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "install_new", fail)
        patch.setattr(Path, "unlink", fail_cleanup)
        with pytest.raises(PermissionError) as caught:
            run(CONFIG, paths, client=FakeClient([EXAMPLE_ANSWER, "invalid"]))
        assert caught.value is error
    assert attempted == stages and len(stages) == 1
    assert not (_directory(paths) / "run.json").exists()
    client = FakeClient([])
    assert run(CONFIG, _resume(paths), client=client) == 1
    assert not client.calls


def test_resume_rejects_stale_valid_prediction(paths):
    assert run(CONFIG, paths) == 0
    manifest = _directory(paths) / "run.json"
    committed = manifest.read_bytes()
    stale = paths.predictions.read_bytes().replace(b"82.0", b"82.1")
    paths.predictions.write_bytes(stale)
    client = FakeClient([])
    with pytest.raises(
        RunError,
        match=r"(predictions|trace)\.jsonl(?::1)?: (artifact_digest_mismatch|invalid_checkpoint_trace)",
    ):
        run(CONFIG, _resume(paths), client=client)
    assert not client.calls
    assert manifest.read_bytes() == committed
    assert paths.predictions.read_bytes() == stale


def test_trace_privacy_is_rechecked_before_writing(paths, monkeypatch):
    send = FakeClient.send
    check = files.require_private_path
    ignore_changed = False

    def change_ignore(self, request, **settings):
        nonlocal ignore_changed
        ignore_changed = True
        return send(self, request, **settings)

    def private_path(path, **settings):
        if ignore_changed and path.name == "trace.jsonl":
            raise RunError(path, "not_private_output")
        return check(path, **settings)

    monkeypatch.setattr(files, "require_private_path", private_path)
    monkeypatch.setattr(FakeClient, "send", change_ignore)
    with pytest.raises(RunError, match="trace.jsonl: not_private_output"):
        run(CONFIG, paths)
    assert not (_directory(paths) / "trace.jsonl").exists()
    assert not paths.predictions.exists() and not paths.failures.exists()


def test_sanitized_export_projects_only_diagnostic_fields(paths):
    assert run(CONFIG, paths) == 0
    directory = _directory(paths)
    private = json.loads((directory / "trace.jsonl").read_bytes())
    safe = json.loads(paths.sanitized_export.read_bytes())
    assert EXAMPLE_ANSWER in private["stages"][0]["trace"]["response"]["text"]
    assert safe["stages"][0]["stage"] == "baseline"
    assert "b003" in safe["stages"][0]["context_bids"]
    assert "total_latency_s" in safe["stages"][0]
    assert set(safe["stages"][0]).isdisjoint({"response", "record", "text", "request_settings"})
    stage = {
        "trace": {
            "stage": "retrieval",
            "candidates": [
                {
                    "bid": "b003",
                    "rank": 1,
                    "score": 1.2,
                    "text": "block text",
                    "api_key": "key",
                }
            ],
            "timings": {"bm25_seconds": 0.1, "query": "claim text"},
        },
        "reason": "no_evidence",
    }
    result = files.safe_trace({"instance_id": "example", "stages": [stage]}, {"example": {"b003"}})
    assert result["stages"] == [
        {
            "stage": "retrieval",
            "reason": "no_evidence",
            "candidates": [{"bid": "b003", "rank": 1, "score": 1.2}],
            "timings": {"bm25_seconds": 0.1},
        }
    ]


def test_effective_config_defaults_and_rejected_keys(paths, capsys):
    config = paths.inputs.with_name("config.json")
    config.write_text('{"api_key": "PRIVATE_SECRET", "temperature": 0.25}', encoding="utf-8")
    args = [
        "--method",
        "baseline",
        "--input",
        str(paths.inputs),
        "--output",
        str(paths.predictions),
        "--log-dir",
        str(paths.log_dir),
        "--config",
        str(config),
    ]
    assert runner.main(args) == 1
    assert "PRIVATE_SECRET" not in capsys.readouterr().err
    assert not paths.log_dir.exists()
    config.write_text(
        '{"temperature": 0.25, "retrieval": {"cache_dir": "PRIVATE_SECRET"}}',
        encoding="utf-8",
    )
    assert runner.main([*args, "--temperature", "0.01", "--max-tokens", "96"]) == 0
    manifest = json.loads((_directory(paths) / "run.json").read_bytes())
    assert "PRIVATE_SECRET" not in json.dumps(manifest)
    settings = manifest["config"]
    assert settings["temperature"] == 0.01 and settings["max_tokens"] == 96
    assert settings["split"] == "synthetic" and settings["model"] == "fake"
    assert settings["retrieval"]["mode"] == CONFIG.retrieval.mode
    assert manifest["effective_config"]["retrieval"]["mode"] == "bm25"
    assert "effective_retrieval" not in settings
    assert settings["context_budget_tokens"] == CONFIG.context_budget_tokens


def _assert_consumer_sees_complete_run(paths):
    directory = _directory(paths)
    manifest = json.loads((directory / "run.json").read_bytes())
    artifact_paths = {
        "predictions": paths.predictions,
        "failures": paths.failures,
        "trace": directory / "trace.jsonl",
        "sanitized_export": paths.sanitized_export,
    }
    assert manifest["publication"]["sha256"] == {
        kind: sha256(path.read_bytes()).hexdigest() for kind, path in artifact_paths.items()
    }
    return manifest


@pytest.mark.parametrize("step", ["intent_durable", "outcome_pending"])
def test_unmatched_intent_requires_explicit_retry(paths, step):
    _inputs(paths, 1)
    _kill(paths, step)
    assert (paths.inputs.parent / "request-sent").exists() == (step == "outcome_pending")
    checkpoint = _directory(paths) / ".checkpoint.jsonl"
    before = checkpoint.read_bytes()
    assert json.loads(before.splitlines()[1]) == {
        "event": "intent",
        "instance_id": "test_0",
        "stage": "baseline",
        "attempt": 1,
    }
    client = FakeClient([EXAMPLE_ANSWER])
    resume = _resume(paths)
    with pytest.raises(RunError, match="interrupted_call: test_0, baseline, attempt 1"):
        run(CONFIG, resume, client=client)
    assert not client.calls and not paths.predictions.exists()
    assert checkpoint.read_bytes() == before
    assert run(CONFIG, replace(resume, retry_interrupted=True), client=client) == 0
    assert len(client.calls) == 1
    manifest = _assert_consumer_sees_complete_run(paths)
    assert manifest["content_calls"] == manifest["possibly_paid_calls"] == 1


def test_intact_last_checkpoint_line_cannot_disappear(paths):
    _inputs(paths, 2)
    _kill(paths, "two_outcomes")
    checkpoint = _directory(paths) / ".checkpoint.jsonl"
    damaged = b"".join(checkpoint.read_bytes().splitlines(keepends=True)[:-1])
    checkpoint.write_bytes(damaged)
    client = FakeClient([EXAMPLE_ANSWER])
    resume = _resume(paths, retry_interrupted=True)
    with pytest.raises(RunError, match=r"\.checkpoint\.jsonl:1: checkpoint_digest_mismatch"):
        run(CONFIG, resume, client=client)
    assert not client.calls and not paths.predictions.exists()
    assert checkpoint.read_bytes() == damaged


@pytest.mark.parametrize("field", ["response", "request_settings", "budget", "record", "context", "header"])
def test_resume_validates_checkpoint_structure_and_answering_context(paths, field):
    _inputs(paths, 2)
    _kill(paths, "two_outcomes")
    checkpoint = _directory(paths) / ".checkpoint.jsonl"
    header, intent, outcome, *rest = map(json.loads, checkpoint.read_bytes().splitlines())
    stage = outcome["trace"]["stages"][0]
    line = 3
    error = "invalid_checkpoint_trace"
    if field == "context":
        stage["trace"]["context_bids"].remove("b003")
        error = "evidence_outside_context"
    elif field == "header":
        del header["sha256"]
        line, error = 1, "invalid_checkpoint"
    elif field == "record":
        del stage["record"]["location"]
    else:
        del stage["trace"][field]
    journal = files.json_lines([intent, outcome, *rest])
    if field != "header":
        header["sha256"] = sha256(journal).hexdigest()
    damaged = files.json_lines([header]) + journal
    checkpoint.write_bytes(damaged)
    client = FakeClient([])
    with pytest.raises(RunError, match=rf"\.checkpoint\.jsonl:{line}: {error}"):
        run(CONFIG, _resume(paths), client=client)
    assert not client.calls and not paths.predictions.exists()
    assert checkpoint.read_bytes() == damaged


@pytest.mark.parametrize("target", ["failures", "predictions"])
def test_final_that_appears_after_preflight_is_never_clobbered(paths, monkeypatch, target):
    destination = getattr(paths, target)
    if os.name == "nt":
        install, operation = os.rename, "rename"
    else:
        install, operation = os.link, "link"

    def race(source, path):
        if path == destination:
            destination.write_bytes(b"other writer")
        return install(source, path)

    monkeypatch.setattr(os, operation, race)
    with pytest.raises(FileExistsError):
        run(CONFIG, paths)
    assert destination.read_bytes() == b"other writer"
    if target != "predictions":
        assert not paths.predictions.exists()


def test_staging_exclusive_create_preserves_existing_hard_link(paths, monkeypatch):
    anchor = paths.inputs.with_name("hard-link-target")
    anchor.write_bytes(b"must survive")
    trial = anchor.with_name("test-link")
    try:
        trial.hardlink_to(anchor)
    except OSError:
        pytest.skip("filesystem cannot create hard links")
    else:
        trial.unlink()

    save = storage.save_bytes

    def race(staged, raw):
        if staged.name.startswith(".run-"):
            staged.hardlink_to(anchor)
        save(staged, raw)

    monkeypatch.setattr(storage, "save_bytes", race)
    with pytest.raises(FileExistsError):
        run(CONFIG, paths)
    assert anchor.read_bytes() == b"must survive"
    assert not paths.predictions.exists()


@pytest.mark.parametrize("artifact", ["failures", "trace", "sanitized_export", "manifest"])
def test_rehashes_every_prior_artifact_after_staging_predictions(paths, monkeypatch, artifact):
    save = storage.save_bytes

    def tamper(staged, raw):
        save(staged, raw)
        if staged.name.startswith(".run-") and raw.startswith(b'{"confidence"'):
            directory = _directory(paths)
            target = {
                "failures": paths.failures,
                "sanitized_export": paths.sanitized_export,
                "trace": directory / "trace.jsonl",
                "manifest": directory / "run.json",
            }[artifact]
            with target.open("ab") as stream:
                stream.write(b"tampered\n")

    monkeypatch.setattr(storage, "save_bytes", tamper)
    with pytest.raises(RunError, match="publication_artifact_mismatch"):
        run(CONFIG, paths)
    assert not paths.predictions.exists()


def test_empty_predictions_are_still_commit_point(paths):
    assert run(CONFIG, paths, client=FakeClient(["invalid"])) == 1
    assert paths.predictions.read_bytes() == b""
    assert _assert_consumer_sees_complete_run(paths)["failed"] == 1


def test_rechecks_destinations_before_next_call(paths, monkeypatch):
    _inputs(paths, 2)
    original = FakeClient.send

    def occupy(client, request, **kwargs):
        response = original(client, request, **kwargs)
        (_directory(paths) / "trace.jsonl").write_bytes(b"other writer")
        return response

    monkeypatch.setattr(FakeClient, "send", occupy)
    client = FakeClient([EXAMPLE_ANSWER, EXAMPLE_ANSWER])
    with pytest.raises(FileExistsError, match="trace.jsonl"):
        run(CONFIG, paths, client=client)
    assert len(client.calls) == 1
    assert (_directory(paths) / "trace.jsonl").read_bytes() == b"other writer"
    assert not paths.predictions.exists()


def test_post_commit_cleanup_warning_preserves_outcome_exit_code(paths, monkeypatch, capsys):
    from pathlib import Path

    unlink = Path.unlink
    attempted = []

    def fail(path, *args, **kwargs):
        if (
            path.name == ".checkpoint.jsonl"
            and path.parent == _directory(paths)
            and paths.predictions.exists()
        ):
            attempted.append(path)
            raise OSError("cleanup failed")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail)
    assert run(CONFIG, paths, client=FakeClient(["invalid"])) == 1
    assert len(attempted) == 1
    assert "cleanup_failed" in capsys.readouterr().err
    manifest = _assert_consumer_sees_complete_run(paths)
    client = FakeClient([])
    monkeypatch.setattr(Path, "unlink", unlink)
    assert run(CONFIG, _resume(paths), client=client) == 1
    assert not attempted[0].exists() and not client.calls
    assert _assert_consumer_sees_complete_run(paths) == manifest


def test_sanitized_export_omits_private_self_check_fields(paths):
    from tests.test_agent_tracer import ANALYSIS, bm25
    from tests.test_self_check import assessment, comparison, prediction

    preliminary = "PRIVATE_PRELIMINARY_RATIONALE"
    final = "PRIVATE_FINAL_RATIONALE"
    reason = "PRIVATE_REVIEW_REASON"
    query = "PRIVATE_REFINED_QUERY"
    client = FakeClient([
        ANALYSIS,
        prediction(rationale=preliminary),
        assessment(),
        comparison(final=prediction(rationale=final), reason=reason, queries=[query]),
    ])
    config = replace(
        CONFIG, method="agent", self_check=True, iterative_retrieval=False, retrieval=bm25().config,
    )
    assert run(config, paths, client=client) == 0

    private = json.loads((_directory(paths) / "trace.jsonl").read_bytes())
    trace = private["stages"][-1]["trace"]
    assert trace["stage"] == "self_check_comparison"
    assert trace["preliminary"]["rationale_short"] == preliminary
    assert trace["final"]["rationale_short"] == final
    assert trace["review_reason"] == reason
    assert trace["search_queries"] == [query]
    assert trace["diagnostics"]

    exported = paths.sanitized_export.read_bytes()
    safe = json.loads(exported)
    stage = safe["stages"][-1]
    assert stage["stage"] == "self_check_comparison"
    assert stage["context_bids"] == trace["context_bids"]
    assert stage.keys().isdisjoint(
        {"preliminary", "final", "review_reason", "decision", "search_queries", "diagnostics"}
    )
    for value in (preliminary, final, reason, query):
        assert value.encode() not in exported


@pytest.mark.parametrize("entry", ["checkpoint", "finalized", "checker"])
@pytest.mark.parametrize("fault", [
    "self-check-missing", "self-check-extra", "review-audit-trail",
    "transition-missing", "assessment-schema", "assessment-context", "preliminary", "comparison-final",
    "search-missing", "search-disabled", "search-exhausted", "search-call-cap",
    "iterative-context", "final-verification-record", "failure-call-cap",
])
def test_forged_agent_journal_is_rejected(paths, monkeypatch, entry, fault):
    from scripts.check_submission import Report, check_runs
    from tests.test_agent_tracer import ANALYSIS, bm25
    from tests.test_iterative_retrieval import FIRST, SearchSpy
    from tests.test_self_check import assessment, comparison, prediction

    base = Config(method="agent", retrieval=bm25().config)
    search_faults = {
        "search-missing", "search-disabled", "search-exhausted",
        "search-call-cap", "iterative-context", "final-verification-record",
    }
    actual_options = {
        "self-check-missing": {"self_check": False},
        "search-missing": {"iterative_retrieval": False},
        "failure-call-cap": {"agent_max_content_calls": 0},
    }
    declared_options = {
        "self-check-extra": {"self_check": False},
        "search-disabled": {"iterative_retrieval": False},
        "search-exhausted": {"agent_max_iterations": 0},
        "search-call-cap": {"agent_max_content_calls": 4},
        "failure-call-cap": {"agent_max_content_calls": 1},
    }
    actual = replace(base, **actual_options.get(fault, {}))
    declared = replace(base, **declared_options.get(fault, {}))
    answers = [
        ANALYSIS, prediction(), assessment(),
        comparison(final=prediction(rationale="Revised explanation."),
                   queries=["primary results"] if fault in search_faults else None),
        prediction("b006"),
    ]
    if fault in search_faults:
        refined = FIRST if fault == "search-call-cap" else ("b006",)
        monkeypatch.setattr(runner, "Retriever", lambda _: SearchSpy([FIRST, refined]))

    class StopBeforePublish(Exception):
        pass

    with monkeypatch.context() as patch:
        if entry == "checkpoint":
            def stop(_store):
                raise StopBeforePublish

            patch.setattr(storage.RunStore, "publish", stop)
            with pytest.raises(StopBeforePublish):
                run(actual, paths, client=FakeClient(answers))
        else:
            assert run(actual, paths, client=FakeClient(answers)) == int(fault == "failure-call-cap")

    directory = _directory(paths)
    checkpoint = directory / ".checkpoint.jsonl"
    trace_file = directory / "trace.jsonl"
    if entry == "checkpoint":
        header, *events = _read_journal(checkpoint)
        trace = events[-1]["trace"]
    else:
        trace, = _read_journal(trace_file)
    stages = {stage["trace"]["stage"]: stage for stage in trace["stages"]}
    compare = stages.get("self_check_comparison", {}).get("trace")
    assess = stages.get("self_check_assessment")
    if fault == "review-audit-trail":
        for field in ("preliminary", "final", "review_reason", "decision", "search_queries", "diagnostics"):
            del compare[field]
    if fault == "transition-missing":
        del compare["review_reason"]
    if fault in {"review-audit-trail", "assessment-schema"}:
        assess["record"]["data"]["verdict"] = "invalid"
    if fault == "assessment-context":
        assess["trace"]["context_bids"] = []
    if fault == "preliminary":
        compare["preliminary"]["rationale_short"] = "A different preliminary answer."
    if fault == "comparison-final":
        compare["final"]["rationale_short"] = "A different final answer."
    if fault == "iterative-context":
        stages["iterative_retrieval"]["record"]["data"]["new_context_bids"] = ["b005"]
    if fault == "final-verification-record":
        stages["final_verification"]["record"]["data"]["rationale_short"] = "An unpublished answer."

    schemas = runner.Schemas(ROOT / "schemas")
    snapshot = paths.inputs.read_bytes()
    examples = runner._load_synthetic(paths.inputs, snapshot, schemas)
    provenance = runner.build_provenance(declared, paths.inputs, snapshot, METHODS["agent"], examples)
    if entry == "checkpoint":
        journal = files.json_lines(events)
        header["provenance"].update(provenance)
        header["sha256"] = sha256(journal).hexdigest()
        checkpoint.write_bytes(files.json_lines([header]) + journal)
    else:
        trace_file.write_bytes(files.json_lines([trace]))
        manifest_file = directory / "run.json"
        manifest, = _read_journal(manifest_file)
        manifest.update(provenance)
        manifest["publication"]["sha256"]["trace"] = sha256(trace_file.read_bytes()).hexdigest()
        manifest["final_fingerprint"] = files.final_fingerprint(manifest, manifest["publication"])
        manifest_file.write_bytes(files.json_lines([manifest]))

    if entry == "checker":
        report = Report()
        runs = check_runs(paths.log_dir, sha256(snapshot).hexdigest(),
                          runner.bids_by_instance(examples), schemas, report)
        assert not runs and len(report.invalid) == 1
        assert report.invalid[0].endswith(": invalid_checkpoint_trace")
    else:
        client = FakeClient([])
        with pytest.raises(RunError, match="invalid_checkpoint_trace"):
            run(declared, _resume(paths), client=client)
        assert not client.calls


def _read_journal(path):
    return [record.data for record in files.parse_lines(path.read_bytes(), path, "bad test journal")]


def test_sanitized_export_rejects_secret_in_every_string_slot():
    secret = "PRIVATE_TEST_SECRET"
    verified = {"example": {"b003"}}
    stage = {
        "reason": secret,
        "trace": {
            "stage": secret,
            "call_type": secret,
            "reason": secret,
            "context_bids": [secret, "b003"],
            "repairs": [secret, "bom"],
            "content_calls": secret,
            "transport_attempts": secret,
            "total_latency_s": secret,
            "attempt_latencies_s": [secret, True, 0.1],
            "response": {"text": secret, "model": secret, "finish_reason": secret},
            "request_settings": {"structured_output": secret},
            "budget": {"method": secret},
            "candidates": [
                {"bid": secret, "rank": 1},
                {
                    "bid": "b003",
                    "text": secret,
                    **dict.fromkeys((*files.RANKS, *files.SCORES), secret),
                },
            ],
            "timings": {**dict.fromkeys(files.TIMINGS, secret), "query": secret},
        },
        "record": {"location": secret, "data": {"rationale_short": secret}},
    }
    untrusted = {"instance_id": secret, "stages": [stage]}
    assert secret.encode() not in files.json_lines([files.safe_trace(untrusted, verified)])
    safe = files.safe_trace({**untrusted, "instance_id": "example"}, verified)
    assert safe == {
        "instance_id": "example",
        "stages": [
            {
                "context_bids": ["b003"],
                "repairs": ["bom"],
                "attempt_latencies_s": [0.1],
                "candidates": [{"bid": "b003"}],
                "timings": {},
            }
        ],
    }


def test_overflow_snapshot_matches_actual_fallback_and_excludes_paths(paths, monkeypatch):
    from src.retrieval import Retriever

    original = Retriever.retrieve
    searches = []

    def observe(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        searches.append((self.config, kwargs["top_k"], result))
        return result

    monkeypatch.setattr(Retriever, "retrieve", observe)
    config = replace(
        CONFIG,
        context_budget_tokens=2800,
        max_tokens=100,
        retrieval=replace(
            CONFIG.retrieval,
            top_k=8,
            cache_dir=paths.inputs.with_name("PRIVATE_CACHE_PATH"),
        ),
    )
    run(config, paths)
    manifest = _assert_consumer_sees_complete_run(paths)
    settings = manifest["config"]
    ((retrieval, top_k, result),) = searches
    assert settings["retrieval"]["top_k"] == 8
    effective = manifest["effective_config"]["retrieval"]
    assert effective["mode"] == retrieval.mode == "bm25"
    assert effective["top_k"] == "paper_block_count"
    paper = PaperLoader(ROOT).load_paper(runner.EXAMPLE_PAPER)
    assert top_k == len(paper.blocks)
    assert "PRIVATE_CACHE_PATH" not in json.dumps(settings)
    (stage,) = json.loads(paths.sanitized_export.read_bytes())["stages"]
    assert result.candidates
    assert stage["candidates"] == [
        {
            "bid": candidate.block.bid,
            "rank": rank,
            "score": candidate.score,
            "bm25_rank": candidate.matches[0].bm25_rank,
            "bm25_score": candidate.matches[0].bm25_score,
        }
        for rank, candidate in enumerate(result.candidates, 1)
    ]
    assert stage["timings"]["bm25_seconds"] == result.timings.bm25_seconds
    changed = replace(config, retrieval=replace(config.retrieval, top_k=1))
    assert runner.build_identity(
        config, paths.inputs.read_bytes(), method=METHODS["baseline"]
    ) == runner.build_identity(changed, paths.inputs.read_bytes(), method=METHODS["baseline"])
    client = FakeClient([])
    assert run(changed, _resume(paths), client=client) == 0
    assert not client.calls and len(searches) == 1
    assert _assert_consumer_sees_complete_run(paths) == manifest


@pytest.mark.parametrize("competing_target", [False, True])
def test_no_atomic_install_refuses_and_preserves_checkpoint(paths, monkeypatch, competing_target):
    from errno import ENOTSUP

    operation = "rename" if os.name == "nt" else "link"

    def unsupported(source, target):
        if competing_target:
            target.write_bytes(b"other writer")
        raise OSError(ENOTSUP, "atomic no-clobber unavailable")

    client = FakeClient([EXAMPLE_ANSWER])
    with monkeypatch.context() as patch:
        patch.setattr(os, operation, unsupported)
        with pytest.raises(RunError, match="atomic_install_unavailable"):
            run(CONFIG, paths, client=client)
    assert len(client.calls) == 1
    assert not paths.predictions.exists()
    assert (_directory(paths) / ".checkpoint.jsonl").is_file()
    if competing_target:
        assert paths.failures.read_bytes() == b"other writer"
        paths.failures.unlink()
    client = FakeClient([])
    assert run(CONFIG, _resume(paths), client=client) == 0
    assert not client.calls


def test_snapshot_keeps_tokenizer_digest_without_local_paths(paths):
    secret_path = paths.inputs.with_name("PRIVATE_LOCAL_PATH")
    config = replace(
        CONFIG,
        tokenizer_path=secret_path,
        tokenizer_sha256="a" * 64,
        retrieval=replace(CONFIG.retrieval, cache_dir=secret_path),
    )
    snapshot = config.snapshot()
    assert snapshot["tokenizer_sha256"] == "a" * 64
    assert "PRIVATE_LOCAL_PATH" not in json.dumps(snapshot)


def test_cli_resume_uses_only_explicit_directory(paths, capsys):
    args = [
        "--method",
        "baseline",
        "--input",
        str(paths.inputs),
        "--output",
        str(paths.predictions),
        "--failures",
        str(paths.failures),
        "--sanitized-export",
        str(paths.sanitized_export),
    ]
    assert runner.main([*args, "--log-dir", str(paths.log_dir)]) == 0
    assert runner.main([*args, "--resume"]) == 1
    assert "run_log_dir_required" in capsys.readouterr().err
    assert runner.main([*args, "--resume", "--log-dir", str(paths.log_dir)]) == 1
    directory = _directory(paths)
    assert runner.main([*args, "--resume", "--log-dir", str(directory)]) == 0
    assert runner.main([*args, "--resume", "--log-dir", str(directory), "--seed", "3"]) == 1
    assert "resume_mismatch: config.seed" in capsys.readouterr().err


def test_damaged_staged_predictions_never_become_visible(paths, monkeypatch):
    save = storage.save_bytes

    def corrupt(staged, raw):
        save(staged, raw)
        if staged.name.startswith(".run-") and raw.startswith(b'{"confidence"'):
            staged.write_bytes(b"damaged")

    monkeypatch.setattr(storage, "save_bytes", corrupt)
    with pytest.raises(RunError, match="publication_artifact_mismatch"):
        run(CONFIG, paths)
    assert not paths.predictions.exists()


def test_unfinished_checkpoint_checks_identity_before_resuming(paths):
    _inputs(paths, 3)
    _kill(paths, "two_outcomes")
    checkpoint = _directory(paths) / ".checkpoint.jsonl"
    previous = checkpoint.read_bytes()
    client = FakeClient([EXAMPLE_ANSWER])
    with pytest.raises(RunError, match=r"\.checkpoint\.jsonl:1: resume_mismatch: config.temperature"):
        run(replace(CONFIG, temperature=0.5), _resume(paths), client=client)
    assert not client.calls and not paths.predictions.exists()
    assert checkpoint.read_bytes() == previous


@pytest.mark.parametrize("target", ["checkpoint", "partial_manifest", "committed_manifest"])
def test_resume_rejects_corrupted_config_snapshot(paths, target):
    if target == "committed_manifest":
        assert run(CONFIG, paths) == 0
    else:
        _kill(paths, "before_single_publication" if target == "checkpoint" else "run.json")
    artifact = _directory(paths) / (".checkpoint.jsonl" if target == "checkpoint" else "run.json")
    header, _, rest = artifact.read_bytes().partition(b"\n")
    record = json.loads(header)
    provenance = record["provenance"] if target == "checkpoint" else record
    provenance["config"]["temperature"] = 0.75
    corrupted = files.json_lines([record]) + rest
    artifact.write_bytes(corrupted)
    client = FakeClient([EXAMPLE_ANSWER])
    with pytest.raises(RunError, match="config_digest_mismatch") as error:
        run(CONFIG, _resume(paths), client=client)
    assert str(error.value.location).startswith(str(artifact))
    assert not client.calls and artifact.read_bytes() == corrupted
    assert paths.predictions.exists() == (target == "committed_manifest")


@pytest.mark.parametrize("output", ["predictions", "failures", "sanitized_export"])
def test_unfinished_run_reserves_each_normalized_output(paths, output):
    _inputs(paths, 2)
    _kill(paths, "two_outcomes")
    new_log = paths.log_dir.with_name("different-log")
    destination = getattr(paths, output)
    other = replace(
        paths,
        predictions=paths.predictions.with_name("other-predictions"),
        failures=paths.failures.with_name("other-failures"),
        sanitized_export=paths.sanitized_export.with_name("other-export"),
        log_dir=new_log,
    )
    other = replace(other, **{output: destination.with_name(destination.name.upper())})
    client = FakeClient([EXAMPLE_ANSWER])
    with pytest.raises(RunError, match="output_claimed") as error:
        run(CONFIG, other, client=client)
    assert str(error.value) == f"{getattr(other, output)}: output_claimed"
    assert not client.calls and not new_log.exists()


def test_resume_requires_binding_for_unfinished_output(paths):
    _inputs(paths, 2)
    _kill(paths, "two_outcomes")
    claim = ROOT / "logs/.locks" / (files.fingerprint(files.path_key(paths.predictions)) + ".owner")
    owner = claim.read_bytes()
    client = FakeClient([EXAMPLE_ANSWER])
    try:
        claim.unlink()
        with pytest.raises(RunError, match="output_claim_missing"):
            run(CONFIG, _resume(paths), client=client)
    finally:
        claim.write_bytes(owner)
    assert not client.calls and not paths.predictions.exists()


def _claim_path(destination):
    return ROOT / "logs/.locks" / (files.fingerprint(files.path_key(destination)) + ".owner")


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX SIGKILL")
def test_live_claim_is_locked_and_sigkill_releases_orphan(paths):
    with subprocess.Popen(
        [sys.executable, "-B", "-c", CHILD, str(paths.inputs.parent), "hold_claim"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        try:
            marker = paths.inputs.with_name("claim-ready")
            _wait_for(child, marker)
            # The first destination in lock order is the failures file.
            claim = _claim_path(paths.failures)
            owner = claim.read_bytes()
            assert json.loads(owner) == str(_planned_directory(paths))
            assert not paths.log_dir.exists()
            trace = _planned_directory(paths) / "trace.jsonl"
            internal = _competitor(paths, trace)
            assert internal.returncode == 1 and b"run_busy" in internal.stderr
            assert not trace.exists()
            other = _competitor(paths, paths.failures)
            assert other.returncode == 1, other.stderr
            assert b"run_busy" in other.stderr
            assert b"orphaned_output_claim" not in other.stderr
            assert claim.read_bytes() == owner
        finally:
            child.kill()
            child.communicate(timeout=20)
    assert child.returncode == -9
    other = _competitor(paths, paths.failures)
    assert other.returncode == 0, other.stderr
    assert other.stderr.decode().splitlines() == [
        f"Warning: {paths.failures}: orphaned_output_claim",
        "[1/1] ok=1 failed=0",
    ]
    assert paths.failures.is_file() and not claim.exists()


@pytest.mark.parametrize("empty_directory", [False, True])
def test_removed_run_releases_orphan_claims(paths, capsys, empty_directory):
    _kill(paths, "before_single_publication")
    directory = _directory(paths)
    shutil.rmtree(directory)
    if empty_directory:
        directory.mkdir()
    alternate = replace(paths, log_dir=paths.log_dir.with_name("other-logs"))
    assert run(CONFIG, alternate) == 0
    destinations = (paths.predictions, paths.failures, paths.sanitized_export)
    assert set(capsys.readouterr().err.splitlines()) == {"[1/1] ok=1 failed=0"} | {
        f"Warning: {path}: orphaned_output_claim" for path in destinations
    }
    assert all(path.exists() and not _claim_path(path).exists() for path in destinations)


def _main_args(paths):
    return [
        "--method",
        "baseline",
        "--input",
        str(paths.inputs),
        "--output",
        str(paths.predictions),
        "--failures",
        str(paths.failures),
        "--log-dir",
        str(paths.log_dir),
    ]


@pytest.mark.parametrize("layout", ["sibling_outputs", "config_named_run_json"])
def test_cli_accepts_paths_beside_run_directory(paths, capsys, layout):
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="review-4-", dir=logs) as temporary:
        shared = Path(temporary) / "shared"
        paths = replace(paths, log_dir=shared, sanitized_export=None)
        extras = []
        if layout == "sibling_outputs":
            results = shared / "results"
            paths = replace(
                paths,
                predictions=results / "predictions.jsonl",
                failures=results / "trace.jsonl",
            )
        else:
            shared.mkdir(parents=True)
            config = shared / "run.json"
            config.write_text('{"temperature": 0.75}', encoding="utf-8")
            extras = ["--config", str(config)]
        assert runner.main([*_main_args(paths), *extras]) == 0
        (directory,) = shared.glob("baseline-*")
        manifest = json.loads((directory / "run.json").read_bytes())
        assert manifest["content_calls"] == 1
        assert paths.predictions.is_file() and paths.failures.is_file()
        if layout == "config_named_run_json":
            assert manifest["effective_config"]["temperature"] == 0.75
            assert config.read_text(encoding="utf-8") == '{"temperature": 0.75}'
        resume = replace(paths, log_dir=directory)
        assert runner.main([*_main_args(resume), *extras, "--resume"]) == 0
    assert capsys.readouterr().err == "[1/1] ok=1 failed=0\n"


@pytest.mark.parametrize("stat_fails", [False, True])
def test_valid_claim_never_echoes_owner_path(paths, capsys, monkeypatch, stat_fails):
    owner = paths.inputs.with_name("PRIVATE_SENTINEL")
    owner.mkdir()
    (owner / "run.json").write_text("{}", encoding="utf-8")
    claim = _claim_path(paths.predictions)
    claim.parent.mkdir(parents=True, exist_ok=True)
    raw = files.json_lines([str(owner)])
    claim.write_bytes(raw)
    client = FakeClient([EXAMPLE_ANSWER])
    monkeypatch.setattr(runner, "build_client", lambda config, provided: client)
    if stat_fails:
        exists = Path.exists

        def denied(path):
            if path.parent == owner:
                raise OSError(EIO, "injected stat error", path)
            return exists(path)

        monkeypatch.setattr(Path, "exists", denied)
    try:
        assert runner.main(_main_args(paths)) == 1
        captured = capsys.readouterr()
        code = "io_error" if stat_fails else "output_claimed"
        assert captured.err == f"{paths.predictions}: {code}\n"
        assert captured.out == ""
        assert claim.read_bytes() == raw
        assert not client.calls and not paths.log_dir.exists()
    finally:
        claim.unlink()


@pytest.mark.parametrize(
    "malformed",
    [
        b"PRIVATE_SENTINEL",
        b'"PRIVATE_SENTINEL"',
        b'{"owner": "PRIVATE_SENTINEL"}',
        b'"/PRIVATE_SENTINEL/../other"',
        b'"/PRIVATE_SENTINEL\\u0000"',
        b"PRIVATE_SENTINEL\xff",
    ],
)
def test_malformed_claim_has_stable_redacted_diagnostic(paths, capsys, malformed):
    claim = _claim_path(paths.predictions)
    claim.parent.mkdir(parents=True, exist_ok=True)
    claim.write_bytes(malformed)
    try:
        assert runner.main(_main_args(paths)) == 1
        assert capsys.readouterr().err == f"{claim}: invalid_output_claim\n"
        assert claim.read_bytes() == malformed
        assert not paths.log_dir.exists()
    finally:
        claim.unlink()


def test_dangling_symlink_claim_is_refused(paths, capsys):
    claim = _claim_path(paths.predictions)
    claim.parent.mkdir(parents=True, exist_ok=True)
    target = paths.inputs.with_name("missing-owner")
    try:
        claim.symlink_to(target)
    except OSError:
        pytest.skip("filesystem cannot create symlinks")
    try:
        assert runner.main(_main_args(paths)) == 1
        assert capsys.readouterr().err == f"{claim}: unsafe_output_path\n"
        assert claim.is_symlink() and claim.readlink() == target and not target.exists()
        assert not paths.log_dir.exists()
    finally:
        claim.unlink()


@pytest.mark.skipif(os.name == "nt", reason="Windows does not fsync directories")
def test_claim_directory_fsync_eio_stops_before_initialization(paths, monkeypatch):
    claim_dir = _claim_path(paths.predictions).parent
    sync = os.fsync
    injected = []

    def fail_claim_directory(fd):
        metadata = os.fstat(fd)
        if stat.S_ISDIR(metadata.st_mode) and os.path.samestat(metadata, claim_dir.stat()):
            injected.append(fd)
            raise OSError(EIO, "injected directory fsync error")
        return sync(fd)

    monkeypatch.setattr(os, "fsync", fail_claim_directory)
    client = FakeClient([EXAMPLE_ANSWER])
    with pytest.raises(OSError) as error:
        run(CONFIG, paths, client=client)
    assert error.value.errno == EIO and len(injected) == 1
    assert not client.calls and not paths.log_dir.exists()
    assert not paths.predictions.exists()


def test_killed_writer_keeps_claims(paths):
    parent = paths.inputs.parent
    with subprocess.Popen(
        [sys.executable, "-B", "-c", CHILD, str(parent), "hold_lock"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as child:
        try:
            deadline = time.monotonic() + 10
            while not (parent / "writer-ready").exists():
                assert child.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.01)
        finally:
            child.kill()
            child.communicate(timeout=10)
    assert child.returncode == (-9 if os.name != "nt" else 1)
    owner = str(_directory(paths))
    for path in (paths.predictions, paths.failures, paths.sanitized_export):
        assert json.loads(_claim_path(path).read_bytes()) == owner
        assert not path.exists()
    client = FakeClient([EXAMPLE_ANSWER])
    alternate = replace(paths, log_dir=paths.log_dir.with_name("other-logs"))
    with pytest.raises(RunError, match="output_claimed"):
        run(CONFIG, alternate, client=client)
    assert not client.calls


def test_commit_releases_claims_but_keeps_published_outputs(paths):
    assert run(CONFIG, paths) == 0
    destinations = (paths.predictions, paths.failures, paths.sanitized_export)
    before = {path: path.read_bytes() for path in destinations}
    assert all(not _claim_path(path).exists() for path in destinations)
    alternate = replace(paths, log_dir=paths.log_dir.with_name("other-logs"))
    client = FakeClient([EXAMPLE_ANSWER])
    with pytest.raises(FileExistsError, match="output_exists"):
        run(CONFIG, alternate, client=client)
    assert not client.calls and not alternate.log_dir.exists()
    assert {path: path.read_bytes() for path in destinations} == before


def test_cli_resume_refuses_moved_directory_with_claims(paths, capsys):
    _inputs(paths, 2)
    _kill(paths, "two_outcomes")
    original = _directory(paths)
    moved = original.with_name("moved")
    original.rename(moved)
    assert (
        runner.main(
            [
                "--method",
                "baseline",
                "--input",
                str(paths.inputs),
                "--output",
                str(paths.predictions),
                "--failures",
                str(paths.failures),
                "--sanitized-export",
                str(paths.sanitized_export),
                "--resume",
                "--log-dir",
                str(moved),
            ]
        )
        == 1
    )
    diagnostic = capsys.readouterr().err
    assert f"{moved}: output_claim_missing" in diagnostic
    assert "orphaned_output_claim" in diagnostic and str(original) not in diagnostic
    assert not _claim_path(paths.predictions).exists()
    assert not paths.predictions.exists()


def test_ineffective_retrieval_and_git_head_do_not_block_resume(paths, monkeypatch):
    monkeypatch.setattr(settings, "git_revision", lambda root: "a" * 40)
    assert run(CONFIG, paths) == 0
    data = _assert_consumer_sees_complete_run(paths)
    assert data["code_revision"] == "a" * 40
    monkeypatch.setattr(settings, "git_revision", lambda root: "b" * 40)
    config = replace(CONFIG, retrieval=replace(CONFIG.retrieval, mode="dense", top_k=1, rerank=True))
    current = runner.build_identity(config, paths.inputs.read_bytes(), method=METHODS["baseline"])
    original = runner.build_identity(CONFIG, paths.inputs.read_bytes(), method=METHODS["baseline"])
    assert current.fingerprint == original.fingerprint
    client = FakeClient([])
    assert run(config, _resume(paths), client=client) == 0
    assert not client.calls
    assert _assert_consumer_sees_complete_run(paths) == data


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--method", "PRIVATE_SENTINEL"),
        ("--backend", "PRIVATE_SENTINEL"),
        ("--split", "PRIVATE_SENTINEL"),
        ("--retrieval", "PRIVATE_SENTINEL"),
        ("--max-tokens", "PRIVATE_SENTINEL"),
        ("--context-budget-tokens", "PRIVATE_SENTINEL"),
        ("--temperature", "PRIVATE_SENTINEL"),
        ("--seed", "PRIVATE_SENTINEL"),
        ("--top-k", "PRIVATE_SENTINEL"),
        ("--model", "PRIVATE_SENTINEL"),
    ],
)
def test_cli_rejected_arguments_name_only_the_option(paths, capsys, option, value):
    assert runner.main(
        [
            "--method",
            "baseline",
            "--input",
            str(paths.inputs),
            "--output",
            str(paths.predictions),
            "--log-dir",
            str(paths.log_dir),
            option,
            value,
        ]
    ) in (1, 2)
    err = capsys.readouterr().err
    assert f"{option.removeprefix('--')}:" in err
    assert "PRIVATE_SENTINEL" not in err
