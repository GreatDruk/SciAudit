"""Run SciAudit verification against validated claim inputs."""

import argparse
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO

from src.baseline import BASELINE_PROMPT, run_baseline
from src.llm import (
    Completion,
    FakeClient,
    LLMClient,
    PredictionOutcome,
    RunOutcome,
)
from src.paper_loader import PaperInput, PaperLoader
from src.run_config import Config, resolve_config
from src.run_files import ROOT, RunError, fresh_paths, json_text, write_record
from src.validation import (
    DataValidationError,
    JsonObject,
    Schemas,
    read_records,
    validate_instance_ids,
    validate_schema,
)

EXAMPLE_INPUT = ROOT / "data/examples/inputs.jsonl"
EXAMPLE_PAPER = "data/examples/SYNTH_P01.json"
# A scripted answer for this fixture, independent of the request and any Gold.
EXAMPLE_ANSWER = (
    '{"verdict":"warranted","predicted_eids":["b003"],"confidence":0.9,'
    '"issue_tags":[],"rationale_short":"Table 1 reports 82.0% for Method Z on Dataset A."}'
)


@dataclass(frozen=True)
class RunPaths:
    inputs: Path
    predictions: Path
    failures: Path
    log_dir: Path
    resume: bool = False


@dataclass(frozen=True)
class AlgorithmIdentity:
    source_sha256: dict[str, str]
    prompt_sha256: dict[str, str]
    config_sha256: str

    @property
    def fingerprint(self) -> str:
        return _fingerprint(asdict(self))


@dataclass(frozen=True)
class RunIdentity:
    algorithm: AlgorithmIdentity
    inputs_sha256: str
    papers_lock_sha256: str
    split: str
    seed: int | None

    @property
    def fingerprint(self) -> str:
        return _fingerprint(asdict(self))


type MethodHandler = Callable[[PaperInput, Completion, Schemas], RunOutcome]


@dataclass(frozen=True)
class Method:
    handler: MethodHandler
    sources: tuple[str, ...]
    prompts: Mapping[str, str]


METHODS = {
    "baseline": Method(
        run_baseline,
        (
            "src/baseline.py",
            "src/retrieval.py",
            "src/retrieval_lexical.py",
            "src/prep/lexical.py",
        ),
        {"baseline": BASELINE_PROMPT},
    ),
}
SHARED_SOURCES = (
    "run.py",
    "src/run_config.py",
    "src/run_files.py",
    "src/llm.py",
    "src/context.py",
    "src/paper_loader.py",
    "src/validation.py",
    "schemas/claim_input.schema.json",
    "schemas/paper.schema.json",
    "schemas/prediction.schema.json",
)


def _fingerprint(data: JsonObject) -> str:
    return sha256(json_text(data).encode("utf-8")).hexdigest()


def build_identity(config: Config, inputs: bytes, *, method: Method) -> RunIdentity:
    settings = asdict(config)
    del settings["split"], settings["seed"]
    settings["context_counter_method"] = config.context_counter_method
    return RunIdentity(
        algorithm=AlgorithmIdentity(
            source_sha256={
                name: sha256(
                    (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
                ).hexdigest()
                for name in (*SHARED_SOURCES, *method.sources)
            },
            prompt_sha256={
                name: sha256(prompt.encode("utf-8")).hexdigest()
                for name, prompt in method.prompts.items()
            },
            config_sha256=_fingerprint(settings),
        ),
        inputs_sha256=sha256(inputs).hexdigest(),
        papers_lock_sha256=sha256(
            (ROOT / "data/papers/papers.lock").read_bytes()
        ).hexdigest(),
        split=config.split,
        seed=config.seed,
    )


def build_client(config: Config, client: LLMClient | None = None) -> LLMClient:
    if config.backend != "fake":
        raise RunError("backend", "unsupported_backend")
    return FakeClient((EXAMPLE_ANSWER,)) if client is None else client


def _input_location(error: DataValidationError, snapshot: Path, original: Path) -> str:
    prefix = f"{snapshot}:"
    message = str(error)
    position = (
        re.match(r"(\d+(?::\d+)?): ", message[len(prefix) :])
        if message.startswith(prefix)
        else None
    )
    return f"{original}:{position[1]}" if position else str(original)


def _load_synthetic(
    inputs: Path, snapshot: bytes, directory: Path, schemas: Schemas
) -> tuple[PaperInput, ...]:
    # The loader takes a path. Reopen only this private copy of the checked bytes.
    with NamedTemporaryFile(
        mode="wb", dir=directory, prefix=".inputs-", delete_on_close=False
    ) as stream:
        stream.write(snapshot)
        stream.close()
        temp = Path(stream.name)
        try:
            records = read_records(temp, jsonl=True)
        except DataValidationError as exc:
            raise RunError(
                _input_location(exc, temp, inputs), "invalid_input_json"
            ) from None
        if not records:
            raise RunError(inputs, "empty_input")
        validator = schemas.validator("input")
        for line, record in enumerate(records, start=1):
            location = f"{inputs}:{line}"
            data = record.data
            try:
                validate_schema(validator, data, location)
            except DataValidationError:
                raise RunError(location, "invalid_input_schema") from None
            if not data["instance_id"].strip():
                raise RunError(location, "blank_instance_id")
            if data["paper_id"] != "SYNTH_P01" or data["article_path"] != EXAMPLE_PAPER:
                raise RunError(location, "unsupported_synthetic_paper")
        try:
            validate_instance_ids(records)
        except DataValidationError as exc:
            raise RunError(
                _input_location(exc, temp, inputs), "duplicate_instance_id"
            ) from None
        try:
            return PaperLoader(ROOT, schemas).load_inputs(temp)
        except DataValidationError as exc:
            raise RunError(
                _input_location(exc, temp, inputs), "paper_load_error"
            ) from None


def run(config: Config, paths: RunPaths, *, client: LLMClient | None = None) -> int:
    method = METHODS.get(config.method)
    if method is None:
        raise RunError("method", "unsupported_method")
    client = build_client(config, client)
    if config.split != "synthetic":
        raise RunError("split", "unsupported_split")
    if paths.resume:
        raise RunError("resume", "unsupported_resume")

    backend = getattr(client, "backend", None)
    if backend != config.backend or (backend == "fake") != (type(client) is FakeClient):
        raise RunError("backend", "client_backend_mismatch")
    if backend == "fake" and config.model != "fake":
        raise RunError("model", "invalid_fake_model")
    completion = Completion(
        client,
        config.temperature,
        config.max_tokens,
        config.context_budget_tokens,
        seed=config.seed,
        response_format_json=config.response_format_json,
        counter=config.context_counter(),
        framing_allowance_tokens=config.framing_allowance_tokens,
    )

    started = datetime.now(UTC)
    inputs = paths.inputs.resolve()
    if (
        inputs != EXAMPLE_INPUT
        or (ROOT / EXAMPLE_PAPER).resolve() != ROOT / EXAMPLE_PAPER
    ):
        raise RunError(inputs, "synthetic_input_required")
    snapshot = inputs.read_bytes()
    identity = build_identity(config, snapshot, method=method)
    algorithm_fingerprint = identity.algorithm.fingerprint
    run_fingerprint = identity.fingerprint
    predictions, failures, directory = fresh_paths(
        paths.predictions,
        paths.failures,
        paths.log_dir / f"{config.method}-{run_fingerprint}",
        root=ROOT,
    )
    schemas = Schemas(ROOT / "schemas")
    directory.mkdir(parents=True, exist_ok=False)
    try:
        examples = _load_synthetic(inputs, snapshot, directory, schemas)
    except (RunError, OSError):
        directory.rmdir()
        raise
    for path in (predictions, failures):
        path.parent.mkdir(parents=True, exist_ok=True)

    written = failed = content_calls = transport_attempts = repairs = 0
    with (
        predictions.open("x", encoding="utf-8", newline="\n") as output,
        failures.open("x", encoding="utf-8", newline="\n") as errors,
        (directory / "trace.jsonl").open("x", encoding="utf-8", newline="\n") as log,
    ):
        for example in examples:
            outcome = method.handler(example, completion, schemas)
            stages = [stage.trace for stage in outcome.stages]
            content_calls += sum(stage.content_calls for stage in stages)
            transport_attempts += sum(stage.transport_attempts for stage in stages)
            repairs += sum(len(stage.repairs) for stage in stages)
            write_record(
                log,
                {
                    "instance_id": outcome.instance_id,
                    "stages": [asdict(stage) for stage in outcome.stages],
                },
            )
            if isinstance(outcome, PredictionOutcome):
                write_record(output, outcome.prediction.data)
                written += 1
            else:
                write_record(
                    errors,
                    {"instance_id": outcome.instance_id, "reason": outcome.reason},
                )
                failed += 1

    ended = datetime.now(UTC)
    manifest = {
        "method": config.method,
        "backend": backend,
        "input": str(inputs),
        "output": str(predictions),
        "failures": str(failures),
        "config": asdict(config),
        "identity": asdict(identity),
        "algorithm_fingerprint": algorithm_fingerprint,
        "run_fingerprint": run_fingerprint,
        "started_utc": started.isoformat(),
        "ended_utc": ended.isoformat(),
        "processed": written + failed,
        "written": written,
        "failed": failed,
        "content_calls": content_calls,
        "transport_attempts": transport_attempts,
        "format_repairs": repairs,
    }
    with (directory / "run.json").open("x", encoding="utf-8", newline="\n") as stream:
        write_record(stream, manifest)
    _print_cli(
        f"Wrote {written} prediction(s), {failed} failure(s). Logs: {directory}",
        sys.stdout,
    )
    return int(bool(failed))


def _print_cli(message: str, stream: TextIO) -> None:
    encoding = stream.encoding or "ascii"
    print(
        message.encode(encoding, errors="backslashreplace").decode(encoding),
        file=stream,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("baseline", "agent"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failures", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--backend", choices=("fake", "openai", "mistral"))
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--context-budget-tokens", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--split", choices=("synthetic", "development", "control", "all")
    )
    parser.add_argument("--retrieval", choices=("bm25", "dense", "hybrid"))
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs/runs")
    args = parser.parse_args(argv)
    try:
        if not args.output.name:
            raise RunError(args.output, "invalid_output_path")
        paths = RunPaths(
            args.input,
            args.output,
            args.failures or args.output.with_suffix(".failures.jsonl"),
            args.log_dir,
            args.resume,
        )
        try:
            config = resolve_config(args)
        except RunError:
            raise
        except (ValueError, TypeError):
            raise RunError(args.config or "config", "invalid_config") from None
        return run(config, paths)
    except RunError as exc:
        diagnostic = exc
    except FileExistsError as exc:
        diagnostic = RunError(exc.filename or "output", "output_exists")
    except OSError as exc:
        diagnostic = RunError(exc.filename or "run", "io_error")
    _print_cli(str(diagnostic), sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
