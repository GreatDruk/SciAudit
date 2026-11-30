"""Shared client protocol and one-call structured stage execution."""

import json
import os
import re
import socket
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from http.client import HTTPException, IncompleteRead
from math import isfinite
from threading import Lock
from typing import Literal, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request

from .context import (
    DEFAULT_FRAMING_ALLOWANCE_TOKENS,
    ContextBudget,
    TokenCounter,
    Utf8ByteCounter,
    block_payload,
    select_blocks,
)
from .llm_http import (
    InvalidBodyFraming,
    OpenRequest,
    chat_endpoint,
    make_opener,
    read_attempt,
    retry_after_seconds,
)
from .mistral_metadata import build_request_metadata
from .paper_loader import Block
from .run_files import json_text
from .validation import (
    DataValidationError,
    JsonObject,
    Record,
    _unique_object,
    parse_json_object,
)


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


CallType = Literal["main_call", "secondary_call"]


@dataclass(frozen=True)
class RequestSettings:
    seed_supported: bool
    seed_sent: int | None
    structured_output: Literal["disabled", "json_object", "fallback"]


@dataclass(frozen=True)
class PreparedRequest:
    messages: tuple[Message, ...]
    body: bytes
    settings: RequestSettings


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float | None = None
    finish_reason: str | None = None
    transport_attempts: int = 1
    attempt_latencies_s: tuple[float, ...] = ()
    total_latency_s: float | None = None
    total_tokens: int | None = None
    request_settings: RequestSettings | None = None


class LLMClient(Protocol):
    @property
    def backend(self) -> str: ...

    def prepare(
        self,
        messages: Sequence[Message],
        *,
        temperature: float,
        max_tokens: int,
        response_format_json: bool,
        seed: int | None = None,
        call_type: CallType = "main_call",
    ) -> PreparedRequest: ...

    def send(
        self, request: PreparedRequest, *, call_type: CallType = "main_call"
    ) -> LLMResponse: ...


# Public failure reasons for clients. Unknown reasons become client_error.
_LLM_ERROR_CODES = frozenset(
    {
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
    }
)


class LLMError(Exception):
    """Client failure with a stable reason, private text and optional accounting."""

    reason = "client_error"

    def __init__(
        self,
        message: str,
        *,
        transport_attempts: int = 0,
        attempt_latencies_s: tuple[float, ...] = (),
        response: LLMResponse | None = None,
        total_latency_s: float | None = None,
        request_settings: RequestSettings | None = None,
    ) -> None:
        super().__init__(message)
        self.transport_attempts = transport_attempts
        self.attempt_latencies_s = attempt_latencies_s
        self.response = response
        self.total_latency_s = total_latency_s
        self.request_settings = request_settings


class LLMTransportError(LLMError):
    reason = "transport_error"


_MAX_RETRIES = 5
_MAX_RETRY_DELAY_S = 60.0
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_JSON_STRING = re.compile(r'"(?:[^"\\]++|\\.)*+"', re.DOTALL)
_ESCAPE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|(.))", re.DOTALL)
_REDACTED = "[REDACTED]"


class _ProviderFailure(ValueError):
    def __init__(self, reason: str, response: LLMResponse | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.response = response


def _has_credential_echo(text: str, key: str, *, nested: bool) -> bool:
    # Scan string tokens so complete strings in a truncated answer are checked too.
    if key in text:
        return True
    if "\\" not in text:
        return False
    unescaped = _ESCAPE.sub(
        lambda match: chr(int(match[1], 16)) if match[1] else match[2], text
    )
    if key in unescaped:
        return True
    for match in _JSON_STRING.finditer(text):
        literal = match[0]
        if "\\" not in literal:
            continue
        try:
            decoded = json.loads(literal)
        except ValueError:
            continue
        # The provider's envelope can carry the scientific JSON as a string.
        if key in decoded or (
            nested and _has_credential_echo(decoded, key, nested=False)
        ):
            return True
    return False


def _credential_echo() -> _ProviderFailure:
    return _ProviderFailure("credential_echo", LLMResponse(_REDACTED, _REDACTED))


def _provider_float(literal: str) -> float:
    number = float(literal)
    if not isfinite(number):
        raise ValueError
    return number


def _provider_response(body: bytes, key: str) -> LLMResponse:
    if key.encode("ascii") in body:
        raise _credential_echo()
    text = body.decode("utf-8")
    if _has_credential_echo(text, key, nested=True):
        raise _credential_echo()
    # Preserve the provider's numeric types for usage validation. The scientific
    # JSON parser intentionally normalizes integral floats for schema validation.
    data = json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_float=_provider_float,
        parse_constant=_provider_float,
    )
    if not isinstance(data, dict):
        raise TypeError
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise _ProviderFailure("invalid_choice_count")
    (choice,) = choices
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise _ProviderFailure("invalid_message_content")
    message = choice["message"]
    content = message.get("content")
    tool_calls = message.get("tool_calls")
    if (tool_calls is not None and tool_calls != []) or message.get(
        "function_call"
    ) is not None:
        raise _ProviderFailure("unexpected_tool_calls")
    if message.get("refusal") is not None or message.get("audio") is not None:
        raise _ProviderFailure("invalid_message_content")
    finish_reason = choice.get("finish_reason")
    if content is None and finish_reason == "length":
        content = ""
    if not isinstance(content, str):
        raise _ProviderFailure("invalid_message_content")
    model = data["model"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError

    usage = data.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        raise TypeError
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if any(
        value is not None and (type(value) is not int or value < 0)
        for value in (prompt, completion, total)
    ):
        raise ValueError

    response = LLMResponse(
        text=content,
        model=model,
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
    )
    # Only a normal stop can publish a prediction.
    if finish_reason == "length":
        raise _ProviderFailure("truncated_response", response)
    if finish_reason != "stop":
        raise _ProviderFailure("invalid_finish_reason", response)
    return response


class _ChatClient(LLMClient):
    _model: str
    _supports_seed: bool
    _supports_json_mode: bool
    _allow_json_fallback: bool

    def _request_metadata(self, call_type: CallType) -> dict[str, str] | None:
        return None

    def prepare(
        self,
        messages: Sequence[Message],
        *,
        temperature: float,
        max_tokens: int,
        response_format_json: bool,
        seed: int | None = None,
        call_type: CallType = "main_call",
    ) -> PreparedRequest:
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            raise ValueError("temperature must be in [0, 2]")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer")
        if type(response_format_json) is not bool:
            raise ValueError("response_format_json must be a boolean")

        messages = tuple(messages)
        for message in messages:
            message.content.encode("utf-8")

        settings = RequestSettings(
            seed_supported=self._supports_seed,
            seed_sent=seed if self._supports_seed else None,
            structured_output="disabled",
        )
        payload: JsonObject = {
            "model": self._model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if settings.seed_sent is not None:
            payload["seed"] = settings.seed_sent
        if response_format_json:
            if self._supports_json_mode:
                payload["response_format"] = {"type": "json_object"}
                settings = replace(settings, structured_output="json_object")
            elif self._allow_json_fallback:
                settings = replace(settings, structured_output="fallback")
            else:
                raise LLMError("JSON mode is unavailable and fallback is disabled")

        metadata = self._request_metadata(call_type)
        if metadata is not None:
            payload["metadata"] = metadata
        return PreparedRequest(messages, json_text(payload).encode("utf-8"), settings)

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float,
        max_tokens: int,
        response_format_json: bool,
        seed: int | None = None,
        call_type: CallType = "main_call",
    ) -> LLMResponse:
        request = self.prepare(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format_json=response_format_json,
            seed=seed,
            call_type=call_type,
        )
        return self.send(request, call_type=call_type)


class OpenAIClient(_ChatClient):
    """Chat completions transport for a configured OpenAI-compatible backend.

    The runner supplies generation settings through Completion. Capability
    flags are explicit, since compatibility alone implies neither seed nor JSON
    mode support. An injected opener must raise HTTPError for non-2xx responses.
    """

    def __init__(
        self,
        *,
        backend: str,
        model: str,
        base_url: str,
        api_key_env: str = "SCIAUDIT_API_KEY",
        timeout_s: float = 60.0,
        retries: int = 2,
        max_retry_delay_s: float = _MAX_RETRY_DELAY_S,
        max_response_bytes: int = _MAX_RESPONSE_BYTES,
        supports_seed: bool = False,
        supports_json_mode: bool = True,
        allow_json_fallback: bool = False,
        proxies: Mapping[str, str] | None = None,
        opener: OpenRequest | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        if (
            not isinstance(backend, str)
            or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", backend)
            or backend.casefold() == "fake"
        ):
            raise ValueError("invalid provider backend")
        if (
            not isinstance(model, str)
            or not model.strip()
            or re.search(r"[\x00-\x1f\x7f]", model)
        ):
            raise ValueError("invalid model")
        if not isinstance(api_key_env, str) or not re.fullmatch(
            r"[a-zA-Z_][a-zA-Z0-9_]*", api_key_env
        ):
            raise ValueError("invalid API key environment variable name")
        if type(timeout_s) not in (int, float) or not 0 < timeout_s < float("inf"):
            raise ValueError("timeout_s must be finite and positive")
        if type(retries) is not int or not 0 <= retries <= _MAX_RETRIES:
            raise ValueError(f"retries must be in [0, {_MAX_RETRIES}]")
        if type(max_retry_delay_s) not in (int, float) or not (
            0 <= max_retry_delay_s <= _MAX_RETRY_DELAY_S
        ):
            raise ValueError(f"max_retry_delay_s must be in [0, {_MAX_RETRY_DELAY_S}]")
        if type(max_response_bytes) is not int or not (
            1 <= max_response_bytes <= _MAX_RESPONSE_BYTES
        ):
            raise ValueError(
                f"max_response_bytes must be in [1, {_MAX_RESPONSE_BYTES}]"
            )
        if any(
            type(flag) is not bool
            for flag in (supports_seed, supports_json_mode, allow_json_fallback)
        ):
            raise ValueError(
                "provider capability and fallback settings must be boolean"
            )

        self._url = chat_endpoint(base_url)
        self._backend = backend
        self._model = model
        self._api_key_env = api_key_env
        self._timeout_s = timeout_s
        self._retries = retries
        self._max_retry_delay_s = max_retry_delay_s
        self._max_response_bytes = max_response_bytes
        self._supports_seed = supports_seed
        self._supports_json_mode = supports_json_mode
        self._allow_json_fallback = allow_json_fallback
        self._open = make_opener(proxies) if opener is None else opener
        self._sleep = sleep
        self._clock = clock
        self._wall_clock = wall_clock

    def _request_metadata(self, call_type: CallType) -> dict[str, str] | None:
        # Part of the request body, so the context budget counts it too.
        if self._backend != "mistral":
            return None
        return build_request_metadata(call_type=call_type)

    @property
    def backend(self) -> str:
        return self._backend

    def send(
        self, request: PreparedRequest, *, call_type: CallType = "main_call"
    ) -> LLMResponse:
        result = self._send(request.body, request.settings)
        # Raise outside the scope that handles credentials and provider exceptions.
        if isinstance(result, LLMError):
            raise result
        return result

    def _send(
        self, payload: bytes, settings: RequestSettings
    ) -> LLMResponse | LLMError:
        key = os.environ.get(self._api_key_env, "")
        if not re.fullmatch(r"[!-~]+", key):
            return LLMError("API key is missing or invalid", request_settings=settings)

        started = self._clock()
        latencies = []
        failed_response = None
        error_class = LLMTransportError
        for attempt in range(self._retries + 1):
            attempt_started = self._clock()
            retryable = False
            retry_after = None
            try:
                request = Request(
                    self._url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                request.add_unredirected_header("Authorization", f"Bearer {key}")
                body = read_attempt(
                    self._open,
                    request,
                    max_bytes=self._max_response_bytes,
                    deadline=attempt_started + self._timeout_s,
                    clock=self._clock,
                )
            except HTTPError as exc:
                reason = "http_error"
                status = exc.code
                retryable = status == 429 or 500 <= status < 600
                if retryable:
                    retry_after = retry_after_seconds(
                        exc.headers, now=self._wall_clock(), cap=self._max_retry_delay_s
                    )
            except InvalidBodyFraming:
                reason = "invalid_provider_response"
                error_class = LLMError
            except (HTTPException, OSError, ValueError, OverflowError) as exc:
                cause = exc.reason if isinstance(exc, URLError) else exc
                retryable = isinstance(
                    cause, (TimeoutError, ConnectionResetError, IncompleteRead)
                ) or (
                    isinstance(cause, socket.gaierror)
                    and cause.errno == socket.EAI_AGAIN
                )
                reason = (
                    "timeout" if isinstance(cause, TimeoutError) else "transport_error"
                )
            else:
                finished = self._clock()
                latencies.append(finished - attempt_started)
                try:
                    if len(body) > self._max_response_bytes:
                        raise ValueError
                    response = _provider_response(body, key)
                except _ProviderFailure as exc:
                    reason, failed_response = exc.reason, exc.response
                except (KeyError, TypeError, ValueError, RecursionError):
                    reason = "invalid_provider_response"
                else:
                    return replace(
                        response,
                        latency_s=latencies[-1],
                        total_latency_s=finished - started,
                        transport_attempts=len(latencies),
                        attempt_latencies_s=tuple(latencies),
                        request_settings=settings,
                    )
                error_class = LLMError
                break

            finished = self._clock()
            latencies.append(finished - attempt_started)
            if not retryable or attempt == self._retries:
                break
            # Total scheduled sleep cannot exceed retries * max_retry_delay_s.
            delay = min(2**attempt, self._max_retry_delay_s)
            self._sleep(delay if retry_after is None else retry_after)

        accounting = {
            "transport_attempts": len(latencies),
            "attempt_latencies_s": tuple(latencies),
            "total_latency_s": finished - started,
            "request_settings": settings,
        }
        if failed_response is not None:
            failed_response = replace(
                failed_response, latency_s=latencies[-1], **accounting
            )
        error = error_class(reason, response=failed_response, **accounting)
        error.reason = reason
        return error


class FakeClient(_ChatClient):
    """Consume a scripted response or error per call and retain each request."""

    _model = "fake"
    _supports_seed = False
    _supports_json_mode = True
    _allow_json_fallback = False

    @property
    def backend(self) -> str:
        return "fake"

    def __init__(self, scripted: Iterable[str | LLMResponse | LLMError]) -> None:
        self._lock = Lock()
        self.scripted = deque(scripted)
        self.calls: list[tuple[Message, ...]] = []
        self.call_types: list[CallType] = []

    def send(
        self, request: PreparedRequest, *, call_type: CallType = "main_call"
    ) -> LLMResponse:
        with self._lock:
            self.calls.append(request.messages)
            self.call_types.append(call_type)
            if not self.scripted:
                raise LLMError("FakeClient script exhausted")
            result = self.scripted.popleft()
        if isinstance(result, LLMError):
            response = _fake_response(result.response) if result.response else None
            error_class = (
                LLMTransportError if isinstance(result, LLMTransportError) else LLMError
            )
            error = error_class("scripted fake failure", response=response)
            error.reason = result.reason
            raise error
        return _fake_response(result)


def _fake_response(response: str | LLMResponse) -> LLMResponse:
    if isinstance(response, str):
        return LLMResponse(response, model="fake", transport_attempts=0)
    return LLMResponse(
        response.text,
        model="fake",
        finish_reason=response.finish_reason,
        transport_attempts=0,
    )


def stage_messages(prompt: str, payload: JsonObject) -> tuple[Message, Message]:
    return (
        Message("system", prompt),
        Message("user", json_text(payload, ensure_ascii=False)),
    )


_OUTER_FENCE = re.compile(
    r"\A[ \t\r\n]*```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```[ \t\r\n]*\Z",
    flags=re.IGNORECASE | re.DOTALL,
)


def repair_json(text: str) -> tuple[str, tuple[str, ...]]:
    """Remove a leading BOM and a complete outer Markdown fence, if present."""
    repairs = []
    if text.startswith("\ufeff"):
        text = text[1:]
        repairs.append("bom")
    match = _OUTER_FENCE.fullmatch(text)
    if match:
        text = match[1]
        repairs.append("markdown_fence")
    return text, tuple(repairs)


@dataclass(frozen=True)
class StageTrace:
    stage: str
    context_bids: tuple[str, ...] = ()
    content_calls: int = 0
    call_type: CallType = "main_call"
    response: LLMResponse | None = None
    transport_attempts: int = 0
    attempt_latencies_s: tuple[float, ...] = ()
    repairs: tuple[str, ...] = ()
    total_latency_s: float | None = None
    request_settings: RequestSettings | None = None
    budget: ContextBudget | None = None


@dataclass(frozen=True)
class StageSuccess:
    record: Record
    trace: StageTrace


@dataclass(frozen=True)
class StageFailure:
    reason: str
    trace: StageTrace


type StageOutcome = StageSuccess | StageFailure


def _stage_client_failure(trace: StageTrace, exc: LLMError) -> StageFailure:
    trace = replace(
        trace,
        response=exc.response,
        transport_attempts=exc.transport_attempts,
        attempt_latencies_s=exc.attempt_latencies_s,
        total_latency_s=exc.total_latency_s,
        request_settings=exc.request_settings,
    )
    reason = exc.reason
    if type(reason) is not str or reason not in _LLM_ERROR_CODES:
        reason = LLMError.reason
    return StageFailure(reason, trace)


@dataclass(frozen=True)
class PredictionOutcome:
    prediction: Record
    stages: tuple[StageOutcome, ...]

    @property
    def instance_id(self) -> str:
        return self.prediction.data["instance_id"]


@dataclass(frozen=True)
class FailureOutcome:
    instance_id: str
    failure: StageFailure
    stages: tuple[StageOutcome, ...]

    @property
    def reason(self) -> str:
        return self.failure.reason


type RunOutcome = PredictionOutcome | FailureOutcome


@dataclass(frozen=True)
class Completion:
    client: LLMClient
    temperature: float
    max_tokens: int
    context_budget_tokens: int
    seed: int | None = None
    response_format_json: bool = True
    counter: TokenCounter = field(default_factory=Utf8ByteCounter)
    framing_allowance_tokens: int = DEFAULT_FRAMING_ALLOWANCE_TOKENS

    def __post_init__(self) -> None:
        for name in ("max_tokens", "context_budget_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        if (
            type(self.framing_allowance_tokens) is not int
            or self.framing_allowance_tokens < 0
        ):
            raise ValueError("framing_allowance_tokens must be a nonnegative integer")

    def _prepare(
        self, prompt: str, payload: JsonObject, call_type: CallType
    ) -> PreparedRequest:
        return self.client.prepare(
            stage_messages(prompt, payload),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format_json=self.response_format_json,
            seed=self.seed,
            call_type=call_type,
        )

    def _budget(self, request: PreparedRequest) -> ContextBudget:
        return ContextBudget(
            self.counter.method,
            self.context_budget_tokens,
            self.counter.count(request.body) + self.framing_allowance_tokens,
            self.max_tokens,
        )

    def fitting_blocks(
        self,
        prompt: str,
        payload: JsonObject,
        blocks: tuple[Block, ...],
        *,
        stage: str,
        priority_bids: Iterable[str] = (),
        pinned_bids: Iterable[str] = (),
        call_type: CallType = "main_call",
    ) -> tuple[Block, ...] | StageFailure:
        """Pack document-ordered Blocks. Priority is consumed only on overflow."""

        def budget_for(selected: tuple[Block, ...]) -> ContextBudget:
            return self._budget(
                self._prepare(
                    prompt, {**payload, "blocks": block_payload(selected)}, call_type
                )
            )

        trace = StageTrace(stage, call_type=call_type)
        pins = frozenset(pinned_bids)
        required = tuple(block for block in blocks if block.bid in pins)
        try:
            full_budget = budget_for(blocks)
            if pins.difference(block.bid for block in required):
                return StageFailure(
                    "context_missing_pin", replace(trace, budget=full_budget)
                )
            if blocks and full_budget.fits:
                return blocks
            required_budget = budget_for(required)
            if not required_budget.fits:
                return StageFailure(
                    "context_budget_exceeded", replace(trace, budget=required_budget)
                )
            selected = select_blocks(
                blocks,
                lambda trial: budget_for(trial).fits,
                priority_bids=priority_bids,
                pinned_bids=pins,
            )
        except UnicodeEncodeError:
            return StageFailure("invalid_request_unicode", trace)
        except LLMError as exc:
            return _stage_client_failure(trace, exc)
        if not selected:
            return StageFailure(
                "context_no_block_fits", replace(trace, budget=full_budget)
            )
        return selected

    def request(
        self,
        prompt: str,
        payload: JsonObject,
        *,
        stage: str,
        call_type: CallType = "main_call",
    ) -> StageOutcome:
        trace = StageTrace(stage, call_type=call_type)
        try:
            request = self._prepare(prompt, payload, call_type)
            budget = self._budget(request)
            trace = replace(trace, budget=budget)
            if not budget.fits:
                return StageFailure("context_budget_exceeded", trace)

            blocks = json.loads(request.messages[1].content).get("blocks", ())
            bids = tuple(block["bid"] for block in blocks)
            trace = replace(trace, context_bids=bids, content_calls=1)
            response = self.client.send(request, call_type=call_type)
        except UnicodeEncodeError:
            return StageFailure("invalid_request_unicode", trace)
        except LLMError as exc:
            return _stage_client_failure(trace, exc)

        trace = replace(
            trace,
            response=response,
            transport_attempts=response.transport_attempts,
            attempt_latencies_s=response.attempt_latencies_s,
            total_latency_s=response.total_latency_s,
            request_settings=response.request_settings,
        )
        if response.finish_reason == "length":
            return StageFailure("truncated_response", trace)

        try:
            response.text.encode("utf-8")
            text, repairs = repair_json(response.text)
            trace = replace(trace, repairs=repairs)
            record = parse_json_object(text, location=f"{stage} response")
            # Unicode escapes can introduce surrogates even in a UTF-8 answer.
            json.dumps(record.data, ensure_ascii=False, default=str).encode("utf-8")
        except UnicodeEncodeError:
            return StageFailure("invalid_unicode", trace)
        except DataValidationError:
            return StageFailure("invalid_json", trace)
        return StageSuccess(record, trace)
