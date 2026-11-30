"""Commit a verified run at predictions publication, with one private checkpoint."""

import os
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from threading import RLock
from uuid import uuid4

from .llm import PredictionOutcome
from .run_claims import check_output_claims, install_output_claims, writer_lock
from .run_files import (
    RUN_DIRECTORY_NAME,
    RunError,
    check_overlap,
    check_run_path,
    final_fingerprint,
    fingerprint,
    install_new,
    json_lines,
    outcome_settings,
    path_key,
    private_destination,
    publication_record,
    read_artifact,
    read_checkpoint,
    read_manifest,
    safe_trace,
    save_bytes,
    sync_directory,
    unoccupied,
    validate_outcome,
    verify_artifact,
    verify_committed,
)


class RunStore:
    def __init__(self, directory, outputs, provenance, bids, schemas, root, workers):
        self.directory, self.root, self.bids = directory, root, bids
        self.validator = schemas.validator("prediction")
        self.finals = {
            "failures": outputs["failures"],
            "trace": directory / "trace.jsonl",
            **{key: outputs[key] for key in outputs if key == "sanitized_export"},
            "manifest": directory / "run.json",
            "predictions": outputs["predictions"],
        }
        self.checkpoint = directory / ".checkpoint.jsonl"
        self.pending = self.checkpoint.with_suffix(".pending")
        self.staging = {
            path: path.with_name(f".run-{fingerprint([directory, path])[:32]}.pending")
            for path in self.finals.values()
        }
        self.provenance = provenance
        self.outcome_settings = outcome_settings(provenance, self.checkpoint)
        self.started = datetime.now(UTC).isoformat()
        self.ended = None
        self.workers = [workers]
        self._lock = RLock()
        self._save_error = None
        self.journal = b""
        self.intents = {}
        self.outcomes = {}
        self.committed = None
        self.cleanup_error = None

    def guard(self, path):
        if private_destination(path, root=self.root) != path:
            raise RunError(path, "output_path_changed")

    def _read(self, path):
        self.guard(path)
        return read_artifact(path)

    def _guard_finals(self):
        for path in (*self.finals.values(), *self.staging.values()):
            self.guard(path)
            unoccupied(path)

    def _save(self, target, staging):
        self.guard(target)
        self.guard(staging)
        header = {
            "provenance": self.provenance,
            "started_utc": self.started,
            "ended_utc": self.ended,
            "sha256": sha256(self.journal).hexdigest(),
            "workers": self.workers,
        }
        save_bytes(staging, json_lines([header]) + self.journal)
        os.replace(staging, target)
        sync_directory(target.parent)

    def initialize(self):
        self.guard(self.directory)
        name = f".initializing-{self.directory.name}-{uuid4().hex}"
        working = self.directory.with_name(name)
        self.guard(working)
        working.parent.mkdir(parents=True, exist_ok=True)
        working.mkdir(exist_ok=False)
        self._save(working / self.checkpoint.name, working / self.pending.name)
        unoccupied(self.directory)
        os.replace(working, self.directory)
        sync_directory(self.directory.parent)

    def restore(self, retry_interrupted):
        if self.finals["predictions"].exists():
            self.committed = verify_committed(
                self._read, self.finals, self.provenance, self.bids, self.validator
            )
            return
        meta, self.journal, records = read_checkpoint(self._read, self.checkpoint, self.provenance)
        if self.finals["manifest"].exists():
            read_manifest(self._read, self.finals["manifest"])
        self.provenance = meta["provenance"]
        self.started, self.ended = meta["started_utc"], meta["ended_utc"]
        for record in records:
            self._accept(record.data, record.location)
        location = f"{self.checkpoint}:1"
        if sha256(self.journal).hexdigest() != meta["sha256"]:
            raise RunError(location, "checkpoint_digest_mismatch")
        if self.ended is None:
            self._guard_finals()
        elif self.outcomes.keys() != self.bids.keys():
            raise RunError(location, "incomplete_publication")
        interrupted = self.intents.keys() - self.outcomes.keys()
        if interrupted and not retry_interrupted:
            calls = "; ".join(
                f"{instance}, {self.provenance['method']}, attempt {self.intents[instance]}"
                for instance in self.bids if instance in interrupted
            )
            raise RunError(
                self.checkpoint,
                f"interrupted_call: {calls}; use --retry-interrupted",
            )

        self.guard(self.pending)
        self.pending.unlink(missing_ok=True)
        # Keep publication recovery byte-identical even if this invocation uses
        # another worker count.
        if self.ended is None:
            self.workers = [*meta.get("workers", [1]), *self.workers]
            self._save(self.checkpoint, self.pending)
        else:
            self.workers = meta.get("workers", [])

    def _accept(self, row, location):
        instance = row.get("instance_id")
        if not isinstance(instance, str) or instance not in self.bids:
            raise RunError(location, "unknown_instance_id")
        if instance in self.outcomes:
            raise RunError(location, "duplicate_outcome")
        attempt = self.intents.get(instance, 0)
        if row.get("event") == "intent":
            if (
                row.keys() != {"event", "instance_id", "stage", "attempt"}
                or row["stage"] != self.provenance["method"]
                or type(row["attempt"]) is not int
                or row["attempt"] != attempt + 1
            ):
                raise RunError(location, "invalid_call_intent")
            self.intents[instance] = row["attempt"]
            return
        if row.keys() != {"event", "instance_id", "attempt", "result", "trace"} or (
            row["event"] != "outcome" or type(row["attempt"]) is not int or row["attempt"] != attempt
        ):
            raise RunError(location, "invalid_checkpoint_outcome")
        calls = validate_outcome(
            instance, row["result"], row["trace"], self.bids, self.validator,
            location, settings=self.outcome_settings,
        )
        if bool(calls) != bool(attempt):
            raise RunError(location, "missing_call_intent")
        self.outcomes[instance] = row

    def _append(self, row):
        self._check_writable()
        raw = json_lines([row])
        self._accept(row, f"{self.checkpoint}:{self.journal.count(b'\n') + 2}")
        self.journal += raw
        try:
            self._save(self.checkpoint, self.pending)
        except BaseException as exc:
            # A failed save may already have replaced the checkpoint. Do not
            # reuse this in-memory journal. Resume validates the disk copy.
            self._save_error = exc
            raise

    def _check_writable(self):
        if self._save_error is not None:
            raise RunError(self.checkpoint, "checkpoint_save_failed") from self._save_error

    def send(self, instance, client, request, *, check_dispatch=None, **kwargs):
        with self._lock:
            self._check_writable()
            self._guard_finals()
            if check_dispatch is not None:
                check_dispatch()
            self._append(
                {
                    "event": "intent",
                    "instance_id": instance,
                    "stage": self.provenance["method"],
                    "attempt": self.intents.get(instance, 0) + 1,
                }
            )
        self._check_writable()
        if check_dispatch is not None:
            check_dispatch()
        return client.send(request, **kwargs)

    def record(self, outcome):
        instance = outcome.instance_id
        result = (
            outcome.prediction.data
            if isinstance(outcome, PredictionOutcome)
            else {"instance_id": instance, "reason": outcome.reason}
        )
        with self._lock:
            self._append(
                {
                    "event": "outcome",
                    "instance_id": instance,
                    "attempt": self.intents.get(instance, 0),
                    "result": result,
                    "trace": {
                        "instance_id": instance,
                        "stages": [asdict(stage) for stage in outcome.stages],
                    },
                }
            )

    def _manifest(self, streams):
        stages = [stage["trace"] for row in self.outcomes.values() for stage in row["trace"]["stages"]]
        calls = [stage for stage in stages if stage["content_calls"]]
        usage = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            values = [(stage["response"] or {}).get(key) for stage in calls]
            usage[key] = sum(values) if all(value is not None for value in values) else None
        publication = publication_record(
            self.provenance,
            {kind: sha256(raw).hexdigest() for kind, raw in streams.items()},
        )
        written = sum("reason" not in row["result"] for row in self.outcomes.values())
        return {
            **self.provenance,
            **({"workers": self.workers[-1]} if self.workers else {}),
            "publication": publication,
            "final_fingerprint": final_fingerprint(self.provenance, publication),
            "started_utc": self.started,
            "ended_utc": self.ended,
            "wall_seconds": (
                datetime.fromisoformat(self.ended) - datetime.fromisoformat(self.started)
            ).total_seconds(),
            "processed": len(self.outcomes),
            "written": written,
            "failed": len(self.outcomes) - written,
            "content_calls": len(calls),
            "transport_attempts": sum(stage["transport_attempts"] for stage in stages),
            "format_repairs": sum(len(stage["repairs"]) for stage in stages),
            "possibly_paid_calls": sum(self.intents.values()) - len(calls),
            "usage": usage,
            "cost": None,
        }

    def _cleanup(self, path, *, linked_to=None):
        try:
            self.guard(path)
            if linked_to is None or (path.exists() and path.samefile(linked_to)):
                path.unlink(missing_ok=True)
        except (OSError, RunError):
            self.cleanup_error = path

    def _publish_one(self, path, raw, recovering, prior):
        staged = self.staging[path]
        self.guard(path)
        self.guard(staged)
        if recovering:
            staged.unlink(missing_ok=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_bytes(staged, raw)
        try:
            self.guard(path)
            verify_artifact(self._read, staged, raw)
            for published, expected in prior.items():
                verify_artifact(self._read, published, expected)
            install_new(staged, path)
        finally:
            self._cleanup(staged)
        sync_directory(path.parent)

    def publish(self):
        if self.committed is not None:
            self._cleanup_committed()
            return self.committed
        self._check_writable()
        recovering = self.ended is not None
        if not recovering:
            self._guard_finals()
            self.ended = datetime.now(UTC).isoformat()
            self._save(self.checkpoint, self.pending)
        ordered = [self.outcomes[instance] for instance in self.bids]
        traces = [row["trace"] for row in ordered]
        results = [row["result"] for row in ordered]
        streams = {
            "failures": json_lines(row for row in results if "reason" in row),
            "predictions": json_lines(row for row in results if "reason" not in row),
            "trace": json_lines(traces),
        }
        if "sanitized_export" in self.finals:
            streams["sanitized_export"] = json_lines(safe_trace(trace, self.bids) for trace in traces)
        manifest = self._manifest(streams)
        streams["manifest"] = json_lines([manifest])
        existing = {kind for kind, path in self.finals.items() if recovering and path.exists()}
        for kind in existing:
            verify_artifact(self._read, self.finals[kind], streams[kind])
        prior = {}
        for kind, path in self.finals.items():
            if kind not in existing:
                self._publish_one(
                    path,
                    streams[kind],
                    recovering,
                    prior if kind == "predictions" else {},
                )
            prior[path] = streams[kind]
        verify_artifact(self._read, self.finals["predictions"], streams["predictions"])
        self._cleanup_committed()
        return manifest

    def _cleanup_committed(self):
        for final, staged in self.staging.items():
            self._cleanup(staged, linked_to=final)
        self._cleanup(self.pending)
        self._cleanup(self.checkpoint)


def check_run_paths(paths, *, root):
    for path in (paths.inputs, paths.predictions, paths.failures, paths.sanitized_export):
        if path is not None:
            check_run_path(path, root=root)
    check_run_path(paths.log_dir, root=root, resume=paths.resume)


@contextmanager
def open_run(paths, provenance, bids, schemas, *, root, workers=1):
    outputs = {
        name: private_destination(path, root=root)
        for name in ("predictions", "failures", "sanitized_export")
        if (path := getattr(paths, name)) is not None
    }
    logs = paths.log_dir.resolve()
    directory = logs
    if not paths.resume:
        directory /= f"{provenance['method']}-{provenance['run_fingerprint']}"
    directory = private_destination(directory, root=root)
    inputs = paths.inputs.resolve()
    check_overlap(directory, *outputs.values(), inputs)
    check_overlap(directory, root / "logs/.locks")
    # A live writer may hold a run directory lock before its checkpoint exists.
    ancestors = {logs, *logs.parents}
    for path in (inputs, *outputs.values()):
        ancestors.update(path.parents)
    anchors = {path_key(path): path for path in ancestors if RUN_DIRECTORY_NAME.fullmatch(path.name)}
    anchors[path_key(directory)] = directory
    with ExitStack() as locks:
        for key in sorted(anchors):
            locks.enter_context(writer_lock(anchors[key], root=root))
        check_run_paths(paths, root=root)
        claims = {
            path: locks.enter_context(writer_lock(path, root=root)).with_suffix(".owner")
            for path in sorted(outputs.values(), key=path_key)
        }
        provenance = {
            **provenance,
            "output": outputs["predictions"],
            "failures": outputs["failures"],
            "sanitized_export": outputs.get("sanitized_export"),
        }
        store = RunStore(directory, outputs, provenance, bids, schemas, root, workers)
        if not paths.resume:
            unoccupied(directory)
        missing = check_output_claims(claims, directory, root=root)
        if paths.resume:
            if not directory.exists():
                raise RunError(directory, "resume_not_found")
            if missing and not store.finals["predictions"].exists():
                raise RunError(directory, "output_claim_missing")
            store.restore(paths.retry_interrupted)
        else:
            store._guard_finals()
            install_output_claims(missing, directory, root=root)
            store.initialize()
        yield store
        for claim in claims.values():
            store._cleanup(claim)
