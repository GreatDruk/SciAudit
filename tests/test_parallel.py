"""Exercise concurrent claims and interrupted runs with synthetic FakeClient traffic."""

import json
import signal
import sys
from collections import Counter, deque
from dataclasses import replace
from hashlib import sha256
from io import StringIO
from threading import Barrier, Event, Lock, get_ident
from types import SimpleNamespace

import pytest

import run as runner
import src.baseline as baseline
import src.retrieval as retrieval
from scripts.check_submission import Report, check_runs
from src.llm import FakeClient
from src.paper_loader import bids_by_instance
from src.retrieval import RetrievalConfig
from src.retrieval_dense import E5Encoder
from src.run_files import RunError, json_lines
from src.run_store import RunStore
from src.validation import Schemas

TIMEOUT = 5
CONFIG = runner.Config(
    method="baseline", split="synthetic",
    retrieval=RetrievalConfig(mode="bm25", local_files_only=True),
)
AGENT_ANSWERS = (
    runner.EXAMPLE_ANALYSIS, runner.EXAMPLE_ANSWER,
    runner.EXAMPLE_ASSESSMENT, runner.EXAMPLE_SELF_CHECK,
)


@pytest.fixture
def make_run(tmp_path, monkeypatch):
    source = json.loads(runner.EXAMPLE_INPUT.read_bytes())

    def make(count, name="run"):
        base = tmp_path / name
        base.mkdir()
        inputs = base / "inputs.jsonl"
        inputs.write_text("".join(json.dumps({
            **source, "instance_id": f"test_{i}",
            "claim": {**source["claim"], "text": f"{source['claim']['text']} Example {i}."},
        }) + "\n" for i in range(count)), encoding="utf-8")
        monkeypatch.setattr(runner, "EXAMPLE_INPUT", inputs)
        return runner.RunPaths(inputs, base / "pred.jsonl", base / "fail.jsonl", base / "logs")

    return make


def _rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _directory(paths):
    directory, = paths.log_dir.iterdir()
    return directory


def _checkpoint(paths):
    return _rows(_directory(paths) / ".checkpoint.jsonl")


def _resume(paths, **kwargs):
    return replace(paths, log_dir=_directory(paths), resume=True, **kwargs)


def _client(count):
    return FakeClient([runner.EXAMPLE_ANSWER] * count)


def _claim(messages):
    claim = json.loads(messages[1].content)["claim"]
    return int(claim.removesuffix(".").rsplit(" ", 1)[1])


def _ids(rows):
    return [row["instance_id"] for row in rows]


def test_workers_one_preserves_sequential_dispatch(make_run, monkeypatch, capsys):
    send = FakeClient.send
    caller = get_ident()

    def main_thread_send(self, request, **kwargs):
        assert get_ident() == caller
        return send(self, request, **kwargs)

    def no_pool(*args, **kwargs):
        pytest.fail("workers=1 must run on the caller thread")

    monkeypatch.setattr(FakeClient, "send", main_thread_send)
    monkeypatch.setattr(runner, "ThreadPoolExecutor", no_pool)
    outputs = []
    for name, options in (("default", {}), ("explicit", {"workers": 1})):
        paths = make_run(3, name)
        client = _client(3)
        assert runner.run(CONFIG, paths, client=client, **options) == 0
        assert [_claim(call) for call in client.calls] == [0, 1, 2]
        outputs.append((paths.predictions.read_bytes(), paths.failures.read_bytes()))
        assert _rows(_directory(paths) / "run.json")[0]["workers"] == 1
        captured = capsys.readouterr()
        assert captured.err.splitlines() == [f"[{i}/3] ok={i} failed=0" for i in (1, 2, 3)]
        assert captured.out == f"Wrote 3 prediction(s), 0 failure(s). Logs: {_directory(paths)}\n"
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("stderr_state", ["missing", "closed", "broken"])
def test_progress_stderr_failure_preserves_publication(make_run, monkeypatch, workers, stderr_state):
    paths = make_run(3)

    def fail_write(_message):
        raise OSError("simulated stderr write failure")

    with StringIO() as stream, monkeypatch.context() as patch:
        if stderr_state == "closed":
            stream.close()
        elif stderr_state == "broken":
            patch.setattr(stream, "write", fail_write)
        patch.setattr(sys, "stderr", None if stderr_state == "missing" else stream)
        assert runner.run(CONFIG, paths, client=_client(3), workers=workers) == 0

    assert _ids(_rows(paths.predictions)) == ["test_0", "test_1", "test_2"]
    assert _rows(paths.failures) == []
    assert _rows(_directory(paths) / "run.json")[0]["written"] == 3


@pytest.mark.parametrize("method", ["baseline", "agent"])
def test_parallel_sends_are_bounded(make_run, monkeypatch, method):
    workers, count = 3, 6
    paths = make_run(count)
    replies = AGENT_ANSWERS if method == "agent" else (runner.EXAMPLE_ANSWER,)
    client = _client(count * len(replies))
    send = FakeClient.send
    lock = Lock()
    first_sends = Barrier(workers, timeout=TIMEOUT)
    calls = Counter()
    active = peak = 0

    def concurrent_send(self, request, **kwargs):
        nonlocal active, peak
        claim = _claim(request.messages)
        with lock:
            active += 1
            peak = max(active, peak)
            stage = calls[claim]
            calls[claim] += 1
        try:
            if stage == 0:
                # Two waves of three first sends. A serialized runner or a
                # lock held over client.send would stall at this barrier.
                first_sends.wait(timeout=TIMEOUT)
            return replace(send(self, request, **kwargs), text=replies[stage])
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(FakeClient, "send", concurrent_send)
    assert runner.run(replace(CONFIG, method=method), paths, client=client, workers=workers) == 0
    assert peak == workers
    assert calls == dict.fromkeys(range(count), len(replies))
    assert _ids(_rows(paths.predictions)) == [f"test_{i}" for i in range(count)]


def test_parallel_baseline_warms_retriever_and_indexes_paper_once(make_run, monkeypatch):
    paths = make_run(3)
    factory = baseline._baseline_retriever
    retriever = retrieval.Retriever(factory().config)
    factory.cache_clear()
    caller = get_ident()
    build = retrieval.BM25Index
    built = []

    def build_on_caller(_config):
        assert get_ident() == caller
        return retriever

    def build_under_lock(*args, **kwargs):
        assert retriever._lock._is_owned()
        built.append(True)
        return build(*args, **kwargs)

    monkeypatch.setattr(baseline, "Retriever", build_on_caller)
    monkeypatch.setattr(retrieval, "BM25Index", build_under_lock)
    try:
        config = replace(CONFIG, context_budget_tokens=2800, max_tokens=100)
        assert runner.run(config, paths, client=_client(3), workers=2) == 0
        assert built == [True]
    finally:
        factory.cache_clear()


def test_lazy_dense_backend_and_encoding_take_their_locks(monkeypatch):
    retriever = retrieval.Retriever(RetrievalConfig(mode="dense"))
    encoder = E5Encoder(local_files_only=True)
    model = SimpleNamespace(to=lambda device: model, eval=lambda: model)

    class EncodingReached(Exception):
        pass

    def from_cache(**options):
        assert retriever._lock._is_owned()
        return encoder

    def load_tokenizer(*args, **kwargs):
        assert encoder._lock._is_owned()
        return SimpleNamespace(encode=encode)

    def encode(*args, **kwargs):
        assert encoder._lock._is_owned()
        raise EncodingReached

    monkeypatch.setattr(retrieval, "E5Encoder", from_cache)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=None))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer),
        AutoModel=SimpleNamespace(from_pretrained=lambda *args, **kwargs: model),
    ))
    assert retriever._dense_encoder() is encoder
    assert encoder._initialize() is encoder._initialize()
    with pytest.raises(EncodingReached):
        encoder.encode_queries(["synthetic query"])


def test_fake_client_updates_calls_and_script_under_same_lock():
    client = _client(1)

    class CheckedScript(deque):
        def popleft(self):
            assert client._lock.locked()
            assert client.calls == [()] and client.call_types == ["main_call"]
            return super().popleft()

    client.scripted = CheckedScript(client.scripted)
    assert client.send(SimpleNamespace(messages=())).text == runner.EXAMPLE_ANSWER


def test_scrambled_outcomes_are_valid_unique_and_input_ordered(make_run, monkeypatch, capsys):
    paths = make_run(5)
    send, record = FakeClient.send, RunStore.record
    later_recorded = {i: Event() for i in (1, 3)}
    recorded = []

    def scrambled_send(self, request, **kwargs):
        claim = _claim(request.messages)
        if claim in (0, 2):
            assert later_recorded[claim + 1].wait(timeout=TIMEOUT)
        response = send(self, request, **kwargs)
        return replace(response, text="invalid JSON") if claim < 2 else response

    def record_then_release(self, outcome):
        record(self, outcome)
        claim = int(outcome.instance_id.split("_")[1])
        recorded.append(claim)
        if claim in later_recorded:
            later_recorded[claim].set()

    monkeypatch.setattr(FakeClient, "send", scrambled_send)
    monkeypatch.setattr(RunStore, "record", record_then_release)
    assert runner.run(CONFIG, paths, client=_client(5), workers=2) == 1
    assert recorded.index(1) < recorded.index(0)
    assert recorded.index(3) < recorded.index(2)
    assert _ids(_rows(paths.predictions)) == ["test_2", "test_3", "test_4"]
    assert _rows(paths.failures) == [
        {"instance_id": f"test_{i}", "reason": "invalid_json"} for i in (0, 1)
    ]
    assert _ids(_rows(_directory(paths) / "trace.jsonl")) == [f"test_{i}" for i in range(5)]

    manifest, = _rows(_directory(paths) / "run.json")
    assert manifest["workers"] == 2
    assert "workers" not in (" ".join(json.dumps(manifest[key]) for key in (
        "config", "effective_config", "identity",
    )))
    report = Report()
    schemas = Schemas(runner.ROOT / "schemas")
    snapshot = paths.inputs.read_bytes()
    inputs = runner._load_synthetic(paths.inputs, snapshot, schemas)
    finalized = check_runs(paths.log_dir, sha256(snapshot).hexdigest(), bids_by_instance(inputs), schemas, report)
    assert not report.failed(), report
    assert [run.directory for run in finalized] == [_directory(paths)]

    empty_client = _client(0)
    assert runner.run(CONFIG, _resume(paths), client=empty_client, workers=4) == 1
    assert empty_client.calls == []
    progress = capsys.readouterr().err.splitlines()
    assert [line.split()[0] for line in progress] == [f"[{i}/5]" for i in range(1, 6)]
    assert progress[-1] == "[5/5] ok=3 failed=2"


def test_unexpected_exception_drains_active_claim_and_cancels_queue(make_run, monkeypatch):
    paths = make_run(5)
    send = FakeClient.send
    both_sending = Barrier(2, timeout=TIMEOUT)
    started = []
    error = RuntimeError("unexpected worker failure")
    original_wait = runner.wait
    first_finished = Event()

    def affected_send(self, request, **kwargs):
        claim = _claim(request.messages)
        started.append(claim)
        both_sending.wait(timeout=TIMEOUT)
        if claim == 0:
            raise error
        assert first_finished.wait(timeout=TIMEOUT)
        return send(self, request, **kwargs)

    def observe_failed_task(*args, **kwargs):
        done, pending = original_wait(*args, **kwargs)
        if done:
            first_finished.set()
        return done, pending

    with monkeypatch.context() as patch:
        patch.setattr(FakeClient, "send", affected_send)
        patch.setattr(runner, "wait", observe_failed_task)
        with pytest.raises(RuntimeError) as raised:
            runner.run(CONFIG, paths, client=_client(1), workers=2)
    assert raised.value is error
    assert sorted(started) == [0, 1]
    header, *journal = _checkpoint(paths)
    assert header["workers"] == [2]
    assert _ids([row for row in journal if row["event"] == "outcome"]) == ["test_1"]
    with pytest.raises(RunError, match=r"interrupted_call: test_0, baseline, attempt 1"):
        runner.run(CONFIG, _resume(paths), client=_client(0), workers=3)
    client = _client(4)
    assert runner.run(CONFIG, _resume(paths, retry_interrupted=True), client=client, workers=1) == 0
    assert [_claim(call) for call in client.calls] == [0, 2, 3, 4]


@pytest.mark.parametrize("interrupt_count", [1, 2])
def test_sigint_drains_then_resume_with_different_workers(make_run, monkeypatch, interrupt_count):
    paths = make_run(4)
    config = replace(CONFIG, method="agent", self_check=False)
    client = _client(4)
    original_wait, send = runner.wait, FakeClient.send
    both_sending = Barrier(3, timeout=TIMEOUT)
    interrupted = Event()
    prior_handler = signal.getsignal(signal.SIGINT)
    calls = Counter()
    lock = Lock()

    def staged_send(self, request, **kwargs):
        claim = _claim(request.messages)
        with lock:
            stage = calls[claim]
            calls[claim] += 1
        if stage == 0 and claim < 2:
            both_sending.wait(timeout=TIMEOUT)
            assert interrupted.wait(timeout=TIMEOUT)
        return replace(send(self, request, **kwargs), text=AGENT_ANSWERS[stage])

    def send_sigint(*args, **kwargs):
        if not interrupted.is_set():
            both_sending.wait(timeout=TIMEOUT)
            try:
                for _ in range(interrupt_count):
                    signal.raise_signal(signal.SIGINT)
            finally:
                interrupted.set()
        return original_wait(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(FakeClient, "send", staged_send)
        patch.setattr(runner, "wait", send_sigint)
        with pytest.raises(KeyboardInterrupt):
            runner.run(config, paths, client=client, workers=2)
    assert signal.getsignal(signal.SIGINT) == prior_handler
    assert calls == {0: 3 - interrupt_count, 1: 3 - interrupt_count}
    assert not paths.predictions.exists()
    header, *journal = _checkpoint(paths)
    assert header["workers"] == [2]
    assert sorted(_ids([row for row in journal if row["event"] == "outcome"])) == (
        ["test_0", "test_1"] if interrupt_count == 1 else []
    )
    if interrupt_count == 2:
        resume_client = _client(0)
        with pytest.raises(RunError, match=r"interrupted_call: test_0.*test_1"):
            runner.run(config, _resume(paths), client=resume_client, workers=1)
        assert not resume_client.calls

    publish = RunStore.publish

    def verify_history(self):
        resumed, *_ = _rows(self.checkpoint)
        assert resumed["workers"] == [2, 1]
        assert resumed["provenance"] == header["provenance"]
        return publish(self)

    monkeypatch.setattr(RunStore, "publish", verify_history)
    remaining = range(2, 4) if interrupt_count == 1 else range(4)
    resume_client = FakeClient(AGENT_ANSWERS[:2] * len(remaining))
    assert runner.run(
        config, _resume(paths, retry_interrupted=interrupt_count == 2),
        client=resume_client, workers=1,
    ) == 0
    assert [_claim(messages) for messages in resume_client.calls] == [
        claim for claim in remaining for _ in range(2)
    ]
    assert _ids(_rows(paths.predictions)) == [f"test_{i}" for i in range(4)]
    assert _rows(_directory(paths) / "run.json")[0]["workers"] == 1


def test_failed_save_stops_writes_and_leaves_durable_snapshot(make_run, monkeypatch):
    paths = make_run(3)
    send, save = FakeClient.send, RunStore._save
    both_sending = Barrier(2, timeout=TIMEOUT)
    save_failed = Event()
    error = OSError("simulated checkpoint write failure")
    attempted_outcomes = []

    def network(self, request, **kwargs):
        both_sending.wait(timeout=TIMEOUT)
        if _claim(request.messages) == 1:
            assert save_failed.wait(timeout=TIMEOUT)
        return send(self, request, **kwargs)

    def save_checkpoint(self, target, staging):
        if self.intents:
            assert self._lock._is_owned()
        if self.outcomes:
            attempted_outcomes.append(set(self.outcomes))
        if "test_0" in self.outcomes:
            save_failed.set()
            raise error
        assert not save_failed.is_set()
        return save(self, target, staging)

    with monkeypatch.context() as patch:
        patch.setattr(FakeClient, "send", network)
        patch.setattr(RunStore, "_save", save_checkpoint)
        with pytest.raises((OSError, RunError)) as raised:
            runner.run(CONFIG, paths, client=_client(2), workers=2)
    assert raised.value is error or raised.value.__cause__ is error
    assert attempted_outcomes == [{"test_0"}]
    header, *journal = _checkpoint(paths)
    assert header["workers"] == [2]
    assert sorted(_ids(journal)) == ["test_0", "test_1"]
    assert {row["event"] for row in journal} == {"intent"}
    assert not paths.predictions.exists()
    assert runner.run(CONFIG, _resume(paths, retry_interrupted=True), client=_client(3)) == 0


@pytest.mark.parametrize("legacy", [False, True])
def test_publication_recovery_preserves_workers(make_run, monkeypatch, legacy):
    paths = make_run(2)
    publish_one = RunStore._publish_one

    def interrupt_after_manifest(self, path, *args, **kwargs):
        publish_one(self, path, *args, **kwargs)
        if path.name == "run.json":
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "_publish_one", interrupt_after_manifest)
        with pytest.raises(KeyboardInterrupt):
            runner.run(CONFIG, paths, client=_client(2), workers=2)
    manifest = _directory(paths) / "run.json"
    checkpoint = manifest.with_name(".checkpoint.jsonl")
    header, _, journal = checkpoint.read_bytes().partition(b"\n")
    assert json.loads(header)["workers"] == [2]
    if legacy:
        original = json.loads(header)
        del original["workers"]
        checkpoint.write_bytes(json_lines([original]) + journal)
        published = json.loads(manifest.read_bytes())
        del published["workers"]
        manifest.write_bytes(json_lines([published]))
    before = manifest.read_bytes()
    assert runner.run(CONFIG, _resume(paths), client=_client(0), workers=1) == 0
    assert manifest.read_bytes() == before
    assert json.loads(before).get("workers") == (None if legacy else 2)


def test_parallel_control_still_requires_frozen_identity(make_run):
    paths = make_run(1)
    client = _client(1)
    with pytest.raises(RunError, match="frozen_identity_missing"):
        runner.run(replace(CONFIG, split="control"), paths, client=client, workers=2)
    assert not client.calls and not paths.log_dir.exists()


def _cli(paths, config):
    return [
        "--method", "baseline", "--split", "synthetic", "--input", str(paths.inputs),
        "--output", str(paths.predictions), "--log-dir", str(paths.log_dir),
        "--config", str(config),
    ]


@pytest.mark.parametrize("cli_workers,expected", [(None, 2), ("3", 3)])
def test_cli_workers_override_json(make_run, cli_workers, expected):
    paths = make_run(1)
    config = paths.inputs.with_name("config.json")
    config.write_text('{"workers": 2}', encoding="utf-8")
    args = _cli(paths, config)
    if cli_workers is not None:
        args.extend(["--workers", cli_workers])
    assert runner.main(args) == 0
    assert _rows(_directory(paths) / "run.json")[0]["workers"] == expected


@pytest.mark.parametrize("bad", [0, True, "3", None, 1.0])
def test_invalid_workers_rejected_in_json_and_python(make_run, capsys, bad):
    paths = make_run(1)
    config = paths.inputs.with_name("config.json")
    config.write_text(json.dumps({"workers": bad}), encoding="utf-8")
    assert runner.main(_cli(paths, config)) != 0
    assert capsys.readouterr().err.strip() == "workers: invalid_argument"
    with pytest.raises(RunError, match="workers: invalid_argument"):
        runner.run(CONFIG, paths, client=_client(1), workers=bad)
    assert not paths.log_dir.exists()


@pytest.mark.parametrize("bad", ["0", "true", "x"])
def test_invalid_workers_rejected_on_cli(make_run, capsys, bad):
    paths = make_run(1)
    config = paths.inputs.with_name("config.json")
    config.write_text("{}", encoding="utf-8")
    assert runner.main([*_cli(paths, config), "--workers", bad]) != 0
    assert capsys.readouterr().err.strip().endswith("workers: invalid_argument")
    assert not paths.log_dir.exists()
