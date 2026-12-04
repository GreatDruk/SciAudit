"""Private destinations and exact JSON output for verification runs."""

import json
import os
import re
import subprocess
import unicodedata
from contextlib import suppress
from datetime import datetime
from decimal import Decimal
from errno import EEXIST, EINVAL, ENOSYS, ENOTSUP, EPERM
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
from stat import S_ISREG

from .validation import (
    DataValidationError,
    Record,
    parse_json_object,
    validate_references,
    validate_schema,
)

ROOT = Path(__file__).resolve().parents[1]
RUN_DIRECTORY_NAME = re.compile(r".+-[0-9a-f]{64}", re.IGNORECASE)


class RunError(ValueError):
    """A diagnostic containing only its location and a stable code."""

    def __init__(self, location: Path | str, code: str) -> None:
        self.location, self.code = location, code
        super().__init__(f"{location}: {code}")


def _relative_to_worktree(path: Path, root: Path) -> Path | None:
    for ancestor in (path, *path.parents):
        try:
            if os.path.samefile(ancestor, root):
                return path.relative_to(ancestor)
        except (FileNotFoundError, NotADirectoryError):
            continue
    return None


def require_private_path(path: Path, *, root: Path = ROOT) -> Path:
    """Verify index and ignore rules for destinations inside the worktree."""
    resolved, root = path.resolve(), root.resolve()
    relative = _relative_to_worktree(resolved, root)
    if relative is None:
        return resolved
    if not relative.parts or relative.parts[0].casefold() == ".git":
        raise RunError(resolved, "not_private_output")
    try:
        tracked = subprocess.run(
            [
                "git",
                "--literal-pathspecs",
                "ls-files",
                "--cached",
                "-z",
                "--",
                relative.as_posix(),
            ],
            cwd=root,
            capture_output=True,
            check=True,
            timeout=5,
        )
        ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", "--", relative.as_posix()],
            cwd=root,
            capture_output=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        raise RunError(resolved, "cannot_verify_output") from None
    if ignored.returncode not in (0, 1):
        raise RunError(resolved, "cannot_verify_output")
    if tracked.stdout or ignored.returncode == 1:
        raise RunError(resolved, "not_private_output")
    return root / relative


def path_key(path: Path) -> tuple[str, ...]:
    return tuple(unicodedata.normalize("NFD", part).casefold() for part in path.parts)


def check_overlap(*paths: Path) -> None:
    for index, path in enumerate(paths):
        key = path_key(path)
        for other in paths[:index]:
            previous = path_key(other)
            if key[: len(previous)] == previous or previous[: len(key)] == key:
                raise RunError(path, "overlapping_outputs")
            if path.exists() and other.exists() and path.samefile(other):
                raise RunError(path, "overlapping_outputs")


def unoccupied(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(EEXIST, "output_exists", path)


def _is_run_directory(path: Path) -> bool:
    if (path / ".checkpoint.jsonl").exists():
        return True
    manifest = path / "run.json"
    if not manifest.exists():
        return False
    if RUN_DIRECTORY_NAME.fullmatch(path.name):
        return True
    try:
        value = json.loads(read_artifact(manifest))
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(value, dict) and bool(value.keys() & {"run_fingerprint", "publication"})


def check_run_path(path: Path, *, root: Path, resume: bool = False) -> None:
    locks = root / "logs/.locks"
    lock_roots = (path_key(locks), path_key(locks.resolve()))
    for candidate in {Path(os.path.abspath(path)), path.resolve()}:
        parts = path_key(candidate)
        if (
            any(parts[: len(key)] == key for key in lock_roots)
            or any(
                name.startswith(".initializing-") or (name.startswith(".run-") and name.endswith(".pending"))
                for name in parts
            )
            or any(_is_run_directory(parent) for parent in candidate.parents)
            or (not resume and _is_run_directory(candidate))
        ):
            raise RunError(path, "reserved_run_path")


def private_destination(path: Path, *, root: Path) -> Path:
    if path.is_symlink():
        raise RunError(path, "unsafe_output_path")
    if os.name == "nt" and any(
        Path(part).is_reserved() or part.endswith((" ", ".")) or ":" in part
        for part in path.parts
        if part != path.anchor and part not in (".", "..")
    ):
        raise RunError(path, "invalid_output_path")
    resolved = require_private_path(path, root=root)
    if any(parent.exists() and not parent.is_dir() for parent in resolved.parents):
        raise RunError(path, "invalid_output_parent")
    return resolved


def parse_lines(
    raw: bytes, path: Path, code: str, *, require_lf: bool = False, first_line: int = 1
) -> tuple[Record, ...]:
    if not raw:
        return ()
    records = []
    for line, value in enumerate(raw.removesuffix(b"\n").split(b"\n"), first_line):
        location = f"{path}:{line}"
        try:
            records.append(parse_json_object(value.decode("utf-8"), location=location))
        except (DataValidationError, UnicodeDecodeError):
            raise RunError(location, code) from None
    if require_lf and not raw.endswith(b"\n"):
        raise RunError(location, code)
    return tuple(records)


def json_text(data: object, *, ensure_ascii: bool = True, canonical_numbers: bool = False) -> str:
    """Serialize JSON data with exact Decimal numbers."""
    if canonical_numbers and isinstance(data, float):
        data = Decimal(str(data))
    if isinstance(data, Decimal):
        if not data.is_finite():
            raise ValueError("non-finite JSON number")
        if canonical_numbers and data == data.to_integral_value():
            return str(int(data))
        return str(data)
    options = {"ensure_ascii": ensure_ascii, "canonical_numbers": canonical_numbers}
    if isinstance(data, dict):
        return (
            "{"
            + ",".join(
                json.dumps(key, ensure_ascii=ensure_ascii) + ":" + json_text(data[key], **options)
                for key in sorted(data)
            )
            + "}"
        )
    if isinstance(data, (tuple, list)):
        items = (json_text(item, **options) for item in data)
        return "[" + ",".join(items) + "]"
    if isinstance(data, Path):
        data = str(data)
    # Escaping keeps even a raw response containing a surrogate in a UTF-8 trace.
    return json.dumps(data, ensure_ascii=ensure_ascii, allow_nan=False)


def json_lines(records) -> bytes:
    return b"".join((json_text(record, canonical_numbers=True) + "\n").encode("utf-8") for record in records)


def fingerprint(data: object) -> str:
    return sha256(json_text(data, canonical_numbers=True).encode("utf-8")).hexdigest()


def save_bytes(path: Path, raw: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        with suppress(OSError):
            path.unlink()
        raise


def read_artifact(path: Path) -> bytes:
    flags = getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise RunError(path, "invalid_run_artifact")
        return stream.read()


def sync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno not in (EINVAL, ENOTSUP, ENOSYS):
            raise


def install_new(source: Path, target: Path) -> None:
    # Windows rename fails if the target exists. POSIX rename can overwrite.
    install = os.rename if os.name == "nt" else getattr(os, "link", None)
    if install is not None:
        try:
            install(source, target)
            return
        except OSError as exc:
            if exc.errno not in (ENOTSUP, ENOSYS, EPERM):
                raise
    raise RunError(target, "atomic_install_unavailable")


def verify_config_digest(actual: dict, location) -> None:
    config, digest = actual.get("config"), actual.get("config_sha256")
    if not isinstance(config, dict) or fingerprint(config) != digest:
        raise RunError(location, "config_digest_mismatch")


def outcome_settings(provenance, location):
    """Read the effective stage settings covered by the run fingerprint."""
    identity = provenance.get("identity")
    settings = provenance.get("effective_config")
    algorithm = identity.get("algorithm") if isinstance(identity, dict) else None
    if (
        not isinstance(settings, dict)
        or not isinstance(algorithm, dict)
        or fingerprint(identity) != provenance.get("run_fingerprint")
        or fingerprint(algorithm) != provenance.get("algorithm_fingerprint")
        or settings.get("method") != provenance.get("method")
        or not _member(settings.get("method"), {"agent", "baseline"})
        or any(key not in settings or settings[key] != identity.get(key) for key in ("split", "seed"))
        or fingerprint({key: value for key, value in settings.items() if key not in {"split", "seed"}})
        != algorithm.get("config_sha256")
    ):
        raise RunError(location, "identity_config_mismatch")
    if settings["method"] == "agent" and (
        any(type(settings.get(key)) is not bool for key in ("self_check", "iterative_retrieval"))
        or any(not _count(settings.get(key)) for key in ("agent_max_iterations", "agent_max_content_calls"))
    ):
        raise RunError(location, "identity_config_mismatch")
    return settings


def compare_identity(expected: dict, actual: dict, location, prefix="") -> None:
    for key, value in expected.items():
        if not prefix and key in {"code_revision", "config", "config_sha256"}:
            continue
        label = "config" if not prefix and key == "effective_config" else key
        name, saved = f"{prefix}{label}", actual.get(key)
        if isinstance(value, dict) and isinstance(saved, dict) and value.keys() == saved.keys():
            compare_identity(value, saved, location, f"{name}.")
        elif key not in actual or fingerprint(value) != fingerprint(saved):
            raise RunError(location, f"resume_mismatch: {name}")


STAGES = {
    "baseline",
    "analysis",
    "retrieval",
    "verification",
    "self_check_assessment",
    "self_check_comparison",
    "iterative_retrieval",
    "final_verification",
}
AGENT_STAGES = (
    "analysis",
    "retrieval",
    "verification",
    "self_check_assessment",
    "self_check_comparison",
    "iterative_retrieval",
    "final_verification",
)
RETRIEVAL_STAGES = {"retrieval", "iterative_retrieval"}
COMPARISON_FIELDS = {"preliminary", "final", "review_reason", "decision", "search_queries", "diagnostics"}
REPAIRS = frozenset({"bom", "markdown_fence"})
REASONS = {
    "client_error",
    "transport_error",
    "timeout",
    "http_error",
    "invalid_provider_response",
    "credential_echo",
    "invalid_choice_count",
    "invalid_message_content",
    "unexpected_tool_calls",
    "invalid_finish_reason",
    "truncated_response",
    "invalid_request_unicode",
    "invalid_unicode",
    "invalid_json",
    "schema_error",
    "reference_error",
    "context_missing_pin",
    "context_budget_exceeded",
    "context_no_block_fits",
    "no_evidence",
    "invalid_query",
    "content_call_limit",
}
RANKS = ("rank", "bm25_rank", "dense_rank")
SCORES = ("score", "rrf_score", "bm25_score", "dense_score")
TIMINGS = (
    "index_seconds",
    "bm25_seconds",
    "dense_seconds",
    "fusion_seconds",
    "rerank_seconds",
    "expansion_seconds",
)


def _member(value, allowed):
    return isinstance(value, str) and value in allowed


def _count(value):
    return type(value) is int and value >= 0


def _number(value):
    return type(value) in (int, float, Decimal) and Decimal(str(value)).is_finite()


def _duration(value):
    return _number(value) and value >= 0


def _sequence(value, check):
    return isinstance(value, (list, tuple)) and all(check(item) for item in value)


def _numeric_fields(source, fields, check):
    return {key: source[key] for key in fields if key in source and check(source[key])}


def safe_trace(trace, verified_bids):
    instance = trace["instance_id"]
    allowed = verified_bids.get(instance, ()) if isinstance(instance, str) else ()
    stages = []
    for stage in trace["stages"]:
        item = stage["trace"]
        safe = _numeric_fields(item, ("content_calls", "transport_attempts"), _count)
        safe.update(_numeric_fields(item, ("total_latency_s",), _duration))
        if "total_latency_s" in item and item["total_latency_s"] is None:
            safe["total_latency_s"] = None
        for key, value, allowed_codes in (
            ("stage", item.get("stage"), STAGES),
            ("call_type", item.get("call_type"), {"main_call", "secondary_call"}),
            ("reason", stage.get("reason"), REASONS),
        ):
            if _member(value, allowed_codes):
                safe[key] = value
        for key, check in (
            ("context_bids", lambda value: _member(value, allowed)),
            ("repairs", lambda value: _member(value, REPAIRS)),
            ("attempt_latencies_s", _duration),
        ):
            values = item.get(key)
            if isinstance(values, (list, tuple)):
                safe[key] = [value for value in values if check(value)]
        if isinstance(item.get("candidates"), list):
            safe["candidates"] = [
                {
                    "bid": row["bid"],
                    **_numeric_fields(row, RANKS, _count),
                    **_numeric_fields(row, SCORES, _number),
                }
                for row in item["candidates"]
                if isinstance(row, dict) and _member(row.get("bid"), allowed)
            ]
        if isinstance(item.get("timings"), dict):
            safe["timings"] = _numeric_fields(item["timings"], TIMINGS, _duration)
        stages.append(safe)
    safe = {"stages": stages}
    if _member(instance, verified_bids):
        safe["instance_id"] = instance
    return safe


def _shape(value, *, optional=(), optional_checks=(), **checks):
    return (
        isinstance(value, dict)
        and checks.keys() <= value.keys() <= checks.keys() | set(optional)
        and all(check(value[key]) for key, check in checks.items())
        and all(check(value[key]) for key, check in optional_checks if key in value)
    )


def _optional(check):
    return lambda value: value is None or check(value)


def _response(value):
    # The journal and artifact digests cover the remaining private fields.
    return isinstance(value, dict) and all(
        key in value and (value[key] is None or _count(value[key]))
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    )


def _validate_stage_prediction(stage, data, instance, validator, error):
    if "instance_id" in data:
        raise error
    record = Record(stage["record"]["location"], {**data, "instance_id": instance})
    try:
        validate_schema(validator, record.data, record.location)
        validate_references("prediction", (record,), {instance: stage["trace"]["context_bids"]})
    except DataValidationError:
        raise error from None


def _validate_comparison(stages, instance, validator, can_refine, error):
    preliminary = stages["verification"]["record"]["data"]
    for name in ("self_check_assessment", "self_check_comparison"):
        stage = stages.get(name)
        if stage is None:
            continue
        item = stage["trace"]
        if name == "self_check_assessment" and "record" in stage:
            _validate_stage_prediction(stage, stage["record"]["data"], instance, validator, error)
            continue
        if fingerprint(item.get("preliminary")) != fingerprint(preliminary):
            raise error
        if "reason" in stage and not (COMPARISON_FIELDS - {"preliminary"}) & item.keys():
            continue  # The call failed before a comparison could be made.
        if name != "self_check_comparison" or not COMPARISON_FIELDS <= item.keys():
            raise error
        final = item["final"]
        decision = "search" if final is None else ("retain" if final == preliminary else "revise")
        queries = item["search_queries"]
        if item["decision"] != decision or (final is None and not queries):
            raise error
        if (item["diagnostics"] is None) != (final is None):
            raise error
        if "reason" in stage:
            if final is not None or can_refine or stage["reason"] not in {"schema_error", "reference_error"}:
                raise error
        else:
            if fingerprint(stage["record"]["data"]) != fingerprint(final or {}):
                raise error
            if final is not None:
                _validate_stage_prediction(stage, final, instance, validator, error)


def _agent_answer(stages, names, failure, settings, instance, bids, validator, error):
    by_name = dict(zip(names, stages))
    verification = by_name.get("verification", {})
    comparison = by_name.get("self_check_comparison", {})
    iterative = by_name.get("iterative_retrieval", {})
    can_refine = (
        settings["iterative_retrieval"]
        and settings["agent_max_iterations"] > 0
        and settings["agent_max_content_calls"] >= 5
    )
    refine = can_refine and "record" in comparison and bool(comparison["trace"].get("search_queries"))
    new_bids = iterative.get("record", {}).get("data", {}).get("new_context_bids")

    # The active path can end early only at a failed stage.
    length = next(
        length for length, allowed in (
            (3, not settings["self_check"]),  # Verification
            (5, not refine),                 # Self-check comparison
            (6, new_bids == []),              # Search found no new usable blocks
            (7, True),                        # Final Verification after search
        ) if allowed
    )
    expected = AGENT_STAGES[:length]
    if names != (expected[:len(names)] if failure else expected):
        raise error
    if "record" in verification:
        _validate_stage_prediction(verification, verification["record"]["data"], instance, validator, error)
        _validate_comparison(by_name, instance, validator, can_refine, error)
    if iterative:
        _validate_iterative(by_name, bids, error)
    return comparison if names[-1] == "iterative_retrieval" else stages[-1]


def _validate_iterative(stages, bids, error):
    iterative = stages["iterative_retrieval"]
    queries = stages["self_check_comparison"]["trace"]["search_queries"]
    searches = iterative["trace"].get("searches")
    if not searches or [search.get("requested_query") for search in searches] != list(queries[:len(searches)]):
        raise error
    if "reason" in iterative:
        return
    candidates = iterative["trace"].get("candidates")

    def candidate_row(row: object) -> bool:
        return isinstance(row, dict) and _member(row.get("bid"), bids)

    if len(searches) != len(queries) or not _sequence(candidates, candidate_row):
        raise error
    merged = {row["bid"] for row in candidates}
    if len(merged) != len(candidates):
        raise error
    data = iterative["record"]["data"]
    new_bids = data.get("new_context_bids")
    pins = data.get("pinned_bids", ())
    final = stages.get("final_verification", {}).get("trace")
    if (
        not data.keys() <= {"new_context_bids", "pinned_bids"}
        or ("new_context_bids" not in data and (not pins or not final or final["content_calls"]))
        or not _sequence(pins, lambda bid: _member(bid, merged))
        or ("new_context_bids" in data and not _sequence(new_bids, lambda bid: _member(bid, merged)))
    ):
        raise error
    if final and final["content_calls"]:
        initial = stages["retrieval"]["record"]["data"].get("candidates")
        if not _sequence(initial, candidate_row):
            raise error
        initial_bids = {candidate["bid"] for candidate in initial}
        context = final["context_bids"]
        expected_new = [bid for bid in context if bid not in initial_bids]
        if (
            not expected_new
            or list(new_bids) != expected_new
            or not pins
            or not set(pins) <= set(context) <= merged
        ):
            raise error


def validate_outcome(instance, result, trace, bids, validator, location, trace_location=None, *, settings):
    """Validate baseline and agent outcome shapes, including the answering context."""
    if not isinstance(result, dict) or result.get("instance_id") != instance:
        raise RunError(location, "invalid_checkpoint_outcome")
    failure = "reason" in result
    if failure:
        if result.keys() != {"instance_id", "reason"} or not _member(result["reason"], REASONS):
            raise RunError(location, "invalid_failure")
    else:
        try:
            validate_schema(validator, result, location)
        except DataValidationError:
            raise RunError(location, "invalid_prediction") from None
    error = RunError(trace_location or location, "invalid_checkpoint_trace")
    if (
        not isinstance(trace, dict)
        or trace.keys() != {"instance_id", "stages"}
        or trace["instance_id"] != instance
    ):
        raise error
    stages = trace["stages"]
    if not isinstance(stages, list) or not stages:
        raise error
    names = tuple(
        stage.get("trace", {}).get("stage")
        if isinstance(stage, dict) and isinstance(stage.get("trace"), dict)
        else None
        for stage in stages
    )
    expected = (
        ("baseline",)
        if settings["method"] == "baseline"
        else AGENT_STAGES[:len(stages)]
    )
    if names != expected:
        raise error
    calls = 0
    for name, stage in zip(expected, stages):
        if not isinstance(stage, dict):
            raise error
        is_failure = "reason" in stage
        if is_failure:
            if stage.keys() != {"trace", "reason"} or not _member(stage["reason"], REASONS):
                raise error
            if name != expected[-1]:
                raise error
        elif stage.keys() != {"trace", "record"} or not _shape(
            stage["record"],
            location=lambda value: isinstance(value, str),
            data=lambda data: isinstance(data, dict),
        ):
            raise error
        item = stage["trace"]
        if not _shape(
            item,
            optional=(
                "candidates",
                "timings",
                "preliminary",
                "final",
                "review_reason",
                "decision",
                "search_queries",
                "diagnostics",
                "searches",
            ),
            stage=lambda value, name=name: value == name,
            call_type=lambda value: _member(value, {"main_call", "secondary_call"}),
            context_bids=lambda values: _sequence(values, lambda bid: _member(bid, bids[instance])),
            content_calls=lambda count: _count(count) and count <= 1,
            transport_attempts=_count,
            attempt_latencies_s=lambda values: _sequence(values, _duration),
            repairs=lambda values: _sequence(values, lambda value: _member(value, REPAIRS)),
            total_latency_s=_optional(_duration),
            response=_optional(_response),
            request_settings=_optional(lambda value: isinstance(value, dict)),
            budget=_optional(lambda value: isinstance(value, dict)),
            optional_checks=(
                ("preliminary", lambda value: isinstance(value, dict)),
                ("final", _optional(lambda value: isinstance(value, dict))),
                (
                    "review_reason",
                    lambda value: isinstance(value, str) and bool(value.strip()),
                ),
                ("decision", lambda value: _member(value, {"retain", "revise", "search"})),
                (
                    "search_queries",
                    lambda values: _sequence(
                        values,
                        lambda query: isinstance(query, str) and bool(query.strip()),
                    ),
                ),
                (
                    "diagnostics",
                    _optional(
                        lambda value: isinstance(value, dict)
                        and all(
                            isinstance(key, str)
                            and _sequence(rows, lambda row: isinstance(row, str))
                            for key, rows in value.items()
                        )
                    ),
                ),
                ("searches", lambda value: _sequence(value, lambda entry: isinstance(entry, dict))),
            ),
        ):
            raise error
        context = item["context_bids"]
        if len(context) != len(set(context)) or (not item["content_calls"] and context):
            raise error
        if name in RETRIEVAL_STAGES and item["content_calls"]:
            raise error
        if not is_failure and name not in RETRIEVAL_STAGES and (
            item["content_calls"] != 1 or item["response"] is None
        ):
            raise error
        if settings["method"] == "agent" and name not in RETRIEVAL_STAGES:
            capped = stage.get("reason") == "content_call_limit"
            if (calls == settings["agent_max_content_calls"]) != capped or (capped and item["content_calls"]):
                raise error
        calls += item["content_calls"]
    stage = stages[-1]
    if failure != ("reason" in stage):
        raise error
    answer = stage
    if settings["method"] == "agent":
        answer = _agent_answer(stages, names, failure, settings, instance, bids[instance], validator, error)
    if failure:
        if stage["reason"] != result["reason"]:
            raise error
        return calls
    context = answer["trace"]["context_bids"]
    try:
        validate_references("prediction", (Record(location, result),), {instance: context})
    except DataValidationError:
        raise RunError(location, "evidence_outside_context") from None
    data = answer["record"]["data"]
    if "instance_id" in data or fingerprint({**data, "instance_id": instance}) != fingerprint(result):
        raise error
    return calls


def _artifact_rows(read, path):
    raw = read(path)
    return sha256(raw).hexdigest(), parse_lines(raw, path, "invalid_run_artifact", require_lf=True)


def publication_record(provenance, hashes):
    return {
        "method": provenance["method"],
        "inputs_sha256": provenance["identity"]["inputs_sha256"],
        "sha256": hashes,
    }


def final_fingerprint(provenance, publication):
    return fingerprint(
        {
            "run_fingerprint": provenance["run_fingerprint"],
            "publication": publication,
        }
    )


def read_manifest(read, path):
    _, records = _artifact_rows(read, path)
    if len(records) != 1:
        raise RunError(path, "invalid_manifest")
    manifest = records[0].data
    verify_config_digest(manifest, path)
    return manifest


def verify_committed(read, finals, provenance, bids, validator):
    path = finals["manifest"]
    manifest = read_manifest(read, path)
    compare_identity(provenance, manifest, path)
    settings = outcome_settings(manifest, path)
    publication = manifest.get("publication")
    expected = publication.get("sha256") if isinstance(publication, dict) else None
    if not isinstance(expected, dict):
        raise RunError(path, "invalid_publication")
    hashes, results, traces = {}, {}, {}
    for kind in ("predictions", "failures", "trace", "sanitized_export"):
        if kind not in finals:
            continue
        hashes[kind], rows = _artifact_rows(read, finals[kind])
        if kind == "sanitized_export":
            continue
        destination = traces if kind == "trace" else results
        for row in rows:
            instance = row.data.get("instance_id")
            if not isinstance(instance, str) or instance not in bids:
                raise RunError(row.location, "unknown_instance_id")
            if instance in destination:
                raise RunError(row.location, "duplicate_outcome")
            if kind != "trace" and ("reason" in row.data) != (kind == "failures"):
                raise RunError(row.location, "invalid_outcome_stream")
            destination[instance] = row
    if results.keys() != bids.keys() or traces.keys() != results.keys():
        raise RunError(path, "incomplete_publication")
    for instance, row in results.items():
        validate_outcome(
            instance,
            row.data,
            traces[instance].data,
            bids,
            validator,
            row.location,
            traces[instance].location,
            settings=settings,
        )
    for kind, digest in hashes.items():
        if expected.get(kind) != digest:
            raise RunError(finals[kind], "artifact_digest_mismatch")
    written = sum("reason" not in row.data for row in results.values())
    if (
        publication_record(provenance, hashes) != publication
        or final_fingerprint(provenance, publication) != manifest.get("final_fingerprint")
        or manifest.get("written") != written
        or manifest.get("failed") != len(results) - written
    ):
        raise RunError(path, "invalid_publication")
    return manifest


def verify_artifact(read, path, raw):
    actual = read(path)
    if actual != raw:
        lines = zip_longest(actual.splitlines(keepends=True), raw.splitlines(keepends=True))
        line = next(i for i, (left, right) in enumerate(lines, 1) if left != right)
        raise RunError(f"{path}:{line}", "publication_artifact_mismatch")


def read_checkpoint(read, path, provenance):
    location = f"{path}:1"
    try:
        header, newline, journal = read(path).partition(b"\n")
        records = parse_lines(header + newline, path, "invalid_checkpoint", require_lf=True)
        meta = records[0].data if records else {}
        keys = {"provenance", "started_utc", "ended_utc", "sha256"}
        workers = meta.get("workers", [1])
        if (
            meta.keys() not in (keys, keys | {"workers"})
            or not isinstance(workers, list)
            or not workers
            or any(type(value) is not int or value < 1 for value in workers)
            or not isinstance(meta["provenance"], dict)
            or meta["provenance"].keys() != provenance.keys()
        ):
            raise ValueError
        dates = [meta["started_utc"]]
        if meta["ended_utc"] is not None:
            dates.append(meta["ended_utc"])
        if any(datetime.fromisoformat(date).utcoffset() is None for date in dates):
            raise ValueError
    except (FileNotFoundError, ValueError, TypeError) as exc:
        if isinstance(exc, RunError):
            raise
        raise RunError(location, "invalid_checkpoint") from None
    verify_config_digest(meta["provenance"], location)
    compare_identity(provenance, meta["provenance"], location)
    rows = parse_lines(journal, path, "invalid_checkpoint", require_lf=True, first_line=2)
    return meta, journal, rows
