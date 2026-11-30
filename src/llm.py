"""Shared client protocol and one-call structured stage execution."""

import json
import re
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from .run_files import json_text
from .validation import DataValidationError, JsonObject, Record, parse_json_object


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


CallType = Literal["main_call", "secondary_call"]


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


class LLMClient(Protocol):
    @property
    def backend(self) -> str: ...

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float,
        max_tokens: int,
        response_format_json: bool,
        seed: int | None = None,
        call_type: CallType = "main_call",
    ) -> LLMResponse: ...


# Public failure reasons for clients. Unknown reasons become client_error.
_LLM_ERROR_CODES = frozenset(
    {
        "client_error",
        "transport_error",
        "timeout",
        "http_error",
        "invalid_provider_response",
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
    ) -> None:
        super().__init__(message)
        self.transport_attempts = transport_attempts
        self.attempt_latencies_s = attempt_latencies_s
        self.response = response


class LLMTransportError(LLMError):
    reason = "transport_error"


class FakeClient:
    """Consume a scripted response or error per call and retain each request."""

    @property
    def backend(self) -> str:
        return "fake"

    def __init__(self, scripted: Iterable[str | LLMResponse | LLMError]) -> None:
        self.scripted = deque(scripted)
        self.calls: list[tuple[Message, ...]] = []
        self.call_types: list[CallType] = []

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
        self.calls.append(tuple(messages))
        self.call_types.append(call_type)
        if not self.scripted:
            raise LLMError("FakeClient script exhausted")
        result = self.scripted.popleft()
        if isinstance(result, LLMError):
            raise result
        if isinstance(result, str):
            return LLMResponse(result, model="fake", transport_attempts=0)
        return result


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


@dataclass(frozen=True)
class StageSuccess:
    record: Record
    trace: StageTrace


@dataclass(frozen=True)
class StageFailure:
    reason: str
    trace: StageTrace


type StageOutcome = StageSuccess | StageFailure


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

    def request(
        self,
        prompt: str,
        payload: JsonObject,
        *,
        stage: str,
        context_bids: tuple[str, ...] = (),
        call_type: CallType = "main_call",
    ) -> StageOutcome:
        messages = stage_messages(prompt, payload)
        trace = StageTrace(stage, context_bids, call_type=call_type)
        try:
            for message in messages:
                message.content.encode("utf-8")
        except UnicodeEncodeError:
            return StageFailure("invalid_request_unicode", trace)

        trace = replace(trace, content_calls=1)
        try:
            response = self.client.complete(
                messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format_json=self.response_format_json,
                seed=self.seed,
                call_type=call_type,
            )
        except LLMError as exc:
            trace = replace(
                trace,
                response=exc.response,
                transport_attempts=exc.transport_attempts,
                attempt_latencies_s=exc.attempt_latencies_s,
            )
            reason = exc.reason
            if type(reason) is not str or reason not in _LLM_ERROR_CODES:
                reason = LLMError.reason
            return StageFailure(reason, trace)

        trace = replace(
            trace,
            response=response,
            transport_attempts=response.transport_attempts,
            attempt_latencies_s=response.attempt_latencies_s,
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
