"""Run SciAudit verification against validated claim inputs."""

import argparse
import json
import re
import signal
import sys
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import partial
from pathlib import Path
from threading import Lock, current_thread, main_thread
from types import SimpleNamespace
from typing import TextIO

from src.approval import (APPROVALS, MANIFEST, ORIGINAL_INPUTS,
    ApprovalError, original_identities, read_approvals, read_manifest,
    verify_frozen_identity, verify_input)
from src.agent import ANALYSIS_PROMPT, VERIFICATION_PROMPT, run_agent
from src.baseline import BASELINE_PROMPT, run_baseline
from src.iterative import FINAL_VERIFICATION_PROMPT
from src.llm import Completion, FailureOutcome, FakeClient, LLMClient, OpenAIClient
from src.paper_loader import PaperLoader, bids_by_instance
from src.retrieval import RetrievalConfig, Retriever
from src.routing import (RoutingError, detect_synthetic, load_paper_roles,
    synthetic_roles)
from src.run_config import Config, Method, build_provenance
from src.run_config import build_identity as build_identity
from src.run_files import ROOT, RunError, check_run_path
from src.run_store import check_run_paths, open_run
from src.self_check import ASSESSMENT_PROMPT, SELF_CHECK_PROMPT
from src.validation import DataValidationError, Schemas, parse_json_object

EXAMPLE_INPUT = ROOT / "data/examples/inputs.jsonl"
EXAMPLE_PAPER = "data/examples/SYNTH_P01.json"
# A scripted answer for this fixture, independent of the request and any Gold.
EXAMPLE_ANSWER = (
    '{"verdict":"warranted","predicted_eids":["b003"],"confidence":0.9,'
    '"issue_tags":[],"rationale_short":"Table 1 reports 82.0% for Method Z on Dataset A."}'
)
# Independent Self-check assessment and comparison for offline CLI smoke runs.
EXAMPLE_ASSESSMENT = (
    '{"verdict":"warranted","predicted_eids":["b003"],"confidence":0.9,'
    '"issue_tags":[],"rationale_short":"Table 1 reports 82.0% for Method Z on Dataset A."}'
)
EXAMPLE_SELF_CHECK = (
    '{"prediction":' + EXAMPLE_ANSWER + ',"review_reason":'
    '"Retained: the cited table row supports the claim."}'
)
# Claim-independent search plan for offline CLI smoke runs.
EXAMPLE_ANALYSIS = (
    '{"methods":[],"datasets":[],"metrics":[],"numbers":[],"conditions":[],'
    '"comparison_direction":"","scope":"","subclaims":[],"search_queries":[]}'
)
BASELINE_SOURCES = ("src/baseline.py", "src/retrieval.py", "src/retrieval_lexical.py", "src/retrieval_dense.py", "src/retrieval_structure.py", "src/prep/lexical.py")

@dataclass(frozen=True)
class RunPaths:
    inputs: Path
    predictions: Path
    failures: Path
    log_dir: Path
    resume: bool = False
    sanitized_export: Path | None = None
    retry_interrupted: bool = False

METHODS = {"baseline": Method(run_baseline, BASELINE_SOURCES, {"baseline": BASELINE_PROMPT})}
METHODS["agent"] = Method(run_agent, (*BASELINE_SOURCES, "src/agent.py", "src/self_check.py", "src/iterative.py"),
    {"analysis": ANALYSIS_PROMPT, "verification": VERIFICATION_PROMPT,
     "self_check_assessment": ASSESSMENT_PROMPT,
     "self_check_comparison": SELF_CHECK_PROMPT,
     "final_verification": FINAL_VERIFICATION_PROMPT})


def build_client(config: Config, client: LLMClient | None = None) -> LLMClient:
    if client is not None:
        if config.backend != "fake":
            raise RunError("backend", "unsupported_backend")
        return client
    if config.backend == "fake":
        scripted = [EXAMPLE_ANALYSIS, EXAMPLE_ANSWER]
        if config.method == "agent" and config.self_check:
            scripted += [EXAMPLE_ASSESSMENT, EXAMPLE_SELF_CHECK]
        return FakeClient(scripted if config.method == "agent" else (EXAMPLE_ANSWER,))
    if config.base_url is None:
        raise RunError("backend", "unsupported_backend")
    if not config.provider_approved:
        raise RunError("provider", "provider_not_approved")
    if not config.model_approved or not config.model or config.model == "fake":
        raise RunError("model", "model_not_approved")
    try:
        return OpenAIClient(
            backend=config.backend, model=config.model, base_url=config.base_url,
            api_key_env=config.api_key_env, timeout_s=config.timeout_s,
            retries=config.retries, supports_seed=config.supports_seed,
            supports_json_mode=config.supports_json_mode,
            allow_json_fallback=config.allow_json_fallback,
        )
    except (TypeError, ValueError):
        raise RunError("config", "invalid_provider_config") from None


def _record_error(error: DataValidationError, path: Path, code: str) -> RunError:
    match = re.search(rf"{re.escape(str(path))}:(\d+(?::\d+)?): ", str(error))
    return RunError(f"{path}:{match[1]}" if match else path, code)


def _load_synthetic(inputs: Path, snapshot: bytes, schemas: Schemas):
    try:
        return PaperLoader(ROOT, schemas).load_inputs(
            inputs,
            split="development",
            roles=synthetic_roles(snapshot, inputs),
            snapshot=snapshot,
            verify=lambda record, claim: None,
        )
    except (RoutingError, ApprovalError) as exc:
        raise RunError(exc.location, exc.code) from None
    except DataValidationError as exc:
        raise _record_error(exc, inputs, "paper_load_error") from None
def _approval_verifier(config: Config):
    originals = original_identities(ORIGINAL_INPUTS)
    manifest = read_manifest(config.manifest or MANIFEST)
    approvals = read_approvals(config.approvals or APPROVALS)

    def verify(record, claim):
        return verify_input(
            record, originals=originals, manifest=manifest, approvals=approvals
        )

    return verify
def _load_routed(
    config: Config, inputs: Path, snapshot: bytes, schemas: Schemas, split: str
):
    try:
        return PaperLoader(ROOT, schemas).load_inputs(
            inputs, split=split, roles=load_paper_roles(ROOT), snapshot=snapshot,
            verify=_approval_verifier(config),
        )
    except (RoutingError, ApprovalError) as exc:
        raise RunError(exc.location, exc.code) from None
    except DataValidationError as exc:
        raise _record_error(exc, inputs, "paper_load_error") from None


def _run_parallel(examples, process, workers):
    interrupts = 0
    first_error = None
    error_lock = Lock()

    def interrupt(_signum=None, _frame=None):
        # Defer SIGINT to the scheduler. An asynchronous exception can break
        # submission or Thread.join while the workers still own the checkpoint.
        nonlocal interrupts
        interrupts += 1

    def check_dispatch():
        if interrupts >= 2:
            raise KeyboardInterrupt

    def work(example):
        nonlocal first_error
        if interrupts or first_error is not None:
            return
        try:
            process(example, check_dispatch)
        except BaseException as exc:
            with error_lock:
                if first_error is None:
                    first_error = exc

    handles_sigint = current_thread() is main_thread()
    if handles_sigint:
        previous_handler = signal.signal(signal.SIGINT, interrupt)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = set()
            remaining = iter(examples)
            while True:
                try:
                    while len(pending) < workers and not (interrupts or first_error):
                        example = next(remaining, None)
                        if example is None:
                            break
                        pending.add(pool.submit(work, example))
                    if not pending:
                        break
                    _, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                except KeyboardInterrupt:
                    interrupt()
    finally:
        if handles_sigint:
            signal.signal(signal.SIGINT, previous_handler)
    if interrupts:
        raise KeyboardInterrupt
    if first_error is not None:
        raise first_error


def run(
    config: Config, paths: RunPaths, *, client: LLMClient | None = None, workers: int = 1
) -> int:
    if type(workers) is not int or workers < 1:
        raise RunError("workers", "invalid_argument")
    check_run_paths(paths, root=ROOT)
    if config.tokenizer_path is not None:
        check_run_path(config.tokenizer_path, root=ROOT)
    method = METHODS.get(config.method)
    if method is None:
        raise RunError("method", "unsupported_method")
    client = build_client(config, client)
    if config.split not in {"auto", "synthetic", "development", "control", "all"}:
        raise RunError("split", "unsupported_split")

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
    if config.method == "agent":
        method = replace(method, handler=partial(run_agent,
            retriever=Retriever(config.retrieval), max_queries=config.agent_max_queries,
            self_check=config.self_check, iterative_retrieval=config.iterative_retrieval,
            max_iterations=config.agent_max_iterations,
            max_content_calls=config.agent_max_content_calls))

    inputs = paths.inputs.resolve()
    if paths.resume and not inputs.is_file():
        raise RunError("resume", "unsupported_resume")
    if config.split in {"control", "all"}:
        try:
            verify_frozen_identity(config, method, config.frozen_identity)
        except ApprovalError as exc:
            raise RunError(exc.location, exc.code) from None
    if config.split == "synthetic" and inputs != EXAMPLE_INPUT:
        if paths.resume:
            raise RunError("resume", "unsupported_resume")
        raise RunError(inputs, "synthetic_input_required")

    snapshot = inputs.read_bytes()
    split = config.split
    if split == "auto":
        trusted = original_identities(ORIGINAL_INPUTS)
        synthetic = inputs == EXAMPLE_INPUT or detect_synthetic(
            snapshot, inputs, load_paper_roles(ROOT), trusted
        )
        split = "synthetic" if synthetic else "development"
        config = replace(config, split=split)
    schemas = Schemas(ROOT / "schemas")
    examples = (
        _load_synthetic(inputs, snapshot, schemas)
        if split == "synthetic"
        else _load_routed(config, inputs, snapshot, schemas, split)
    )
    provenance = build_provenance(config, inputs, snapshot, method, examples)
    with open_run(
        paths, provenance, bids_by_instance(examples), schemas, root=ROOT, workers=workers
    ) as store:
        if store.committed is None:
            remaining = [row for row in examples if row.claim.instance_id not in store.outcomes]
            completed = len(store.outcomes)
            failed = sum("reason" in row["result"] for row in store.outcomes.values())
            progress_lock = Lock()

            def process(example, check_dispatch=None):
                nonlocal completed, failed
                sender = SimpleNamespace(
                    backend=backend,
                    prepare=client.prepare,
                    send=partial(
                        store.send, example.claim.instance_id, client, check_dispatch=check_dispatch
                    ),
                )
                outcome = method.handler(example, replace(completion, client=sender), schemas)
                store.record(outcome)
                with progress_lock:
                    completed += 1
                    failed += isinstance(outcome, FailureOutcome)
                    stderr = sys.stderr
                    if stderr is not None:
                        with suppress(Exception):
                            _print_cli(
                                f"[{completed}/{len(examples)}] ok={completed - failed} failed={failed}",
                                stderr,
                            )

            if workers == 1:
                for example in remaining:
                    process(example)
            elif remaining:
                _run_parallel(remaining, process, workers)
        manifest = store.publish()
    written, failed = manifest["written"], manifest["failed"]
    _print_cli(
        f"Wrote {written} prediction(s), {failed} failure(s). Logs: {store.directory}",
        sys.stdout,
    )
    if store.cleanup_error is not None:
        _print_cli(f"Warning: {store.cleanup_error}: cleanup_failed", sys.stderr)
    return int(bool(failed))


def _print_cli(message: str, stream: TextIO) -> None:
    encoding = stream.encoding or "ascii"
    print(
        message.encode(encoding, errors="backslashreplace").decode(encoding),
        file=stream,
    )


def resolve_config(args: argparse.Namespace) -> tuple[Config, int]:
    """Resolve defaults, JSON config, then explicit CLI overrides."""
    data = {}
    if args.config is not None:
        try:
            raw = args.config.read_text(encoding="utf-8")
            data = parse_json_object(raw, location=str(args.config)).data
        except (DataValidationError, UnicodeDecodeError):
            raise RunError(args.config, "invalid_config_json") from None
        except OSError:
            raise RunError(args.config, "config_read_error") from None
    workers = args.workers
    if workers is None:
        # The strict parser above validates the whole object but normalizes
        # integral decimal literals. Keep their JSON type for this option.
        workers = json.loads(raw, parse_float=Decimal)["workers"] if "workers" in data else 1
    data.pop("workers", None)
    if type(workers) is not int or workers < 1:
        raise RunError("workers", "invalid_argument")
    retrieval = data.pop("retrieval", {})
    if not isinstance(retrieval, dict):
        raise TypeError("retrieval config must be a JSON object")
    retrieval.setdefault("local_files_only", True)
    if retrieval.get("cache_dir") is not None:
        retrieval["cache_dir"] = Path(retrieval["cache_dir"])
    for field in ("rerank", "expand", "local_files_only"):
        if field in retrieval and type(retrieval[field]) is not bool:
            raise ValueError(f"retrieval.{field} must be a boolean")
    retrieval = {
        key: float(value) if isinstance(value, Decimal) else value for key, value in retrieval.items()
    }
    if args.retrieval is not None:
        retrieval["mode"] = args.retrieval
    top_k = args.top_k
    if top_k is not None:
        retrieval["top_k"] = top_k
    if type(retrieval.get("top_k", 1)) is not int or retrieval.get("top_k", 1) < 1:
        raise RunError("top-k" if top_k is not None else "config", "invalid_argument")
    for field in (
        "method",
        "backend",
        "model",
        "split",
        "temperature",
        "max_tokens",
        "context_budget_tokens",
        "seed",
        "self_check",
        "iterative_retrieval",
        "agent_max_iterations",
        "agent_max_content_calls",
        "manifest",
        "approvals",
    ):
        value = getattr(args, field)
        if value is not None:
            data[field] = value
    if getattr(args, "frozen_identity_data", None) is not None:
        data["frozen_identity"] = args.frozen_identity_data
    data.setdefault("split", "auto")
    for field in ("manifest", "approvals"):
        value = data.get(field)
        if value is not None:
            if not isinstance(value, (str, Path)) or not str(value):
                raise ValueError(f"{field} must be a nonempty path")
            data[field] = Path(value)
    if isinstance(data.get("temperature"), Decimal):
        data["temperature"] = float(data["temperature"])
    if data.get("tokenizer_path") is not None:
        if not isinstance(data["tokenizer_path"], str) or not data["tokenizer_path"]:
            raise ValueError("tokenizer_path must be a nonempty path")
        data["tokenizer_path"] = Path(data["tokenizer_path"])
    data.setdefault("model", "fake" if data.get("backend", "fake") == "fake" else None)
    config = Config(**data, retrieval=RetrievalConfig(**retrieval))
    if type(config.response_format_json) is not bool:
        raise RunError("config", "invalid_argument")
    checks = {
        "max_tokens": lambda value: type(value) is int and value > 0,
        "context_budget_tokens": lambda value: type(value) is int and value > 0,
        "agent_max_queries": lambda value: type(value) is int and value > 0,
        "self_check": lambda value: type(value) is bool,
        "seed": lambda value: value is None or type(value) is int,
        "temperature": lambda value: type(value) in (int, float) and 0 <= value <= 2,
        "base_url": lambda value: value is None
        or (isinstance(value, str) and bool(value.strip())),
        "api_key_env": lambda value: isinstance(value, str)
        and bool(re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", value)),
        "timeout_s": lambda value: type(value) in (int, float) and 0 < value < float("inf"),
        "retries": lambda value: type(value) is int and 0 <= value <= 5,
        "supports_seed": lambda value: type(value) is bool,
        "supports_json_mode": lambda value: type(value) is bool,
        "allow_json_fallback": lambda value: type(value) is bool,
        "provider_approved": lambda value: type(value) is bool,
        "model_approved": lambda value: type(value) is bool,
    }
    for field, check in checks.items():
        if not check(getattr(config, field)):
            option = field.replace("_", "-") if getattr(args, field, None) is not None else "config"
            raise RunError(option, "invalid_argument")
    return config, workers


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, exit_on_error=False)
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
        "--no-self-check",
        dest="self_check",
        action="store_false",
        default=None,
        help="skip the Self-check stage and publish the Verification prediction",
    )
    parser.add_argument(
        "--no-iterative-retrieval",
        dest="iterative_retrieval",
        action="store_false",
        default=None,
        help="skip refined searches and use the comparison's validated prediction",
    )
    parser.add_argument("--agent-max-iterations", type=int, choices=(0, 1), help="additional retrieval rounds")
    parser.add_argument("--agent-max-content-calls", type=int, help="limit content calls per claim")
    parser.add_argument("--split", choices=("synthetic", "development", "control", "all"))
    parser.add_argument("--retrieval", choices=("bm25", "dense", "hybrid"))
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--workers", type=int, help="maximum concurrent claims (default: 1)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-interrupted", action="store_true")
    parser.add_argument("--sanitized-export", type=Path)
    parser.add_argument("--frozen-identity", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--approvals", type=Path)
    parser.add_argument(
        "--log-dir",
        type=Path,
        help="log parent for a fresh run or exact run directory with --resume",
    )
    try:
        args = parser.parse_args(argv)
    except argparse.ArgumentError as exc:
        if exc.argument_name in {
            "--method",
            "--backend",
            "--split",
            "--retrieval",
            "--model",
            "--temperature",
            "--max-tokens",
            "--context-budget-tokens",
            "--seed",
            "--top-k",
            "--workers",
            "--agent-max-iterations",
            "--agent-max-content-calls",
        }:
            _print_cli(f"{exc.argument_name}: invalid_argument", sys.stderr)
            return 2
        parser.error(str(exc))
    try:
        if args.split == "control" and args.config is None and args.frozen_identity is None:
            raise RunError("split", "unsupported_split")
        if args.frozen_identity is not None:
            try:
                args.frozen_identity_data = parse_json_object(
                    args.frozen_identity.read_text(encoding="utf-8"),
                    location=str(args.frozen_identity),
                ).data
            except (DataValidationError, UnicodeDecodeError):
                raise RunError(args.frozen_identity, "invalid_frozen_identity") from None
            except OSError:
                raise RunError(args.frozen_identity, "frozen_identity_read_error") from None
        if not args.output.name:
            raise RunError(args.output, "invalid_output_path")
        if args.resume and args.log_dir is None:
            raise RunError("log-dir", "run_log_dir_required")
        if args.retry_interrupted and not args.resume:
            raise RunError("retry-interrupted", "resume_required")
        paths = RunPaths(
            args.input,
            args.output,
            args.failures or args.output.with_suffix(".failures.jsonl"),
            args.log_dir or ROOT / "logs/runs",
            args.resume,
            args.sanitized_export,
            args.retry_interrupted,
        )
        try:
            if args.config is not None:
                check_run_path(args.config, root=ROOT)
            config, workers = resolve_config(args)
        except RunError:
            raise
        except (ValueError, TypeError):
            raise RunError(args.config or "config", "invalid_config") from None
        return run(config, paths, workers=workers)
    except RunError as exc:
        diagnostic = exc
    except FileExistsError as exc:
        diagnostic = RunError(Path(exc.filename) if exc.filename else "output", "output_exists")
    except OSError as exc:
        diagnostic = RunError(Path(exc.filename) if exc.filename else "run", "io_error")
    _print_cli(str(diagnostic), sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
