import errno
import json
import socket
import ssl
import traceback
from dataclasses import asdict
from email.message import Message as HTTPHeaders
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from threading import Thread, get_ident
from urllib.error import HTTPError, URLError
from urllib.request import HTTPHandler
from urllib.response import addinfourl

import pytest

import run as runner
from src.llm import (
    Completion,
    LLMError,
    LLMTransportError,
    OpenAIClient,
    StageFailure,
    StageSuccess,
)

BASE_URL = "https://stub.invalid/v1/"
ENDPOINT = BASE_URL + "chat/completions"
KEY_ENV = "SCIAUDIT_TEST_CLIENT_KEY"
SECRET = "secret-03-sentinel-never-in-artifacts"


def envelope(text="{}", *, finish="stop", model="served-model", **fields):
    return json.dumps(
        {
            "choices": [{"message": {"content": text}, "finish_reason": finish}],
            "model": model,
            **fields,
        }
    ).encode("utf-8")


def http_error(status, retry_after=None):
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    return HTTPError(ENDPOINT, status, SECRET, headers, BytesIO(SECRET.encode()))


class Stub:
    """An injected opener with virtual time for both transport and sleeps."""

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []
        self.delays = []
        self.now = 0.0

    def open(self, request, *, timeout):
        assert request.full_url == ENDPOINT
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == f"Bearer {SECRET}"
        assert request.get_header("Content-type") == "application/json"
        assert timeout == 2
        self.requests.append(json.loads(request.data))
        self.now += 0.25
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return BytesIO(response)

    def sleep(self, delay):
        self.delays.append(delay)
        self.now += delay

    def clock(self):
        return self.now


@pytest.fixture
def make_client(monkeypatch):
    monkeypatch.setenv(KEY_ENV, SECRET)

    def build(stub=None, **overrides):
        options = {
            "backend": "provider",
            "base_url": BASE_URL,
            "model": "requested-model",
            "api_key_env": KEY_ENV,
            "timeout_s": 2,
        }
        if stub is not None:
            options.update(opener=stub.open, clock=stub.clock, sleep=stub.sleep)
        return OpenAIClient(**(options | overrides))

    return build


def stage(client, **settings):
    return Completion(client, 0.25, 128, 4000, **settings).request(
        "Return JSON.",
        {"claim": "Synthetic café"},
        stage="test",
        call_type="secondary_call",
    )


def test_transport_retries_and_records_timing_and_provider_usage(make_client):
    rate_limit = http_error(429, "7")
    stub = Stub(
        rate_limit,
        URLError(TimeoutError(SECRET)),
        URLError(ConnectionResetError(SECRET)),
        http_error(503, "1.5"),
        envelope(
            usage={"prompt_tokens": 123, "completion_tokens": 5, "total_tokens": 128}
        ),
    )
    result = stage(
        make_client(stub, retries=4, max_retry_delay_s=3, supports_seed=True), seed=0
    )

    assert isinstance(result, StageSuccess)
    trace = result.trace
    assert trace.content_calls == 1 and trace.transport_attempts == 5
    assert trace.call_type == "secondary_call"
    assert trace.attempt_latencies_s == (0.25,) * 5
    assert stub.delays == [3, 2, 3, 1.5]
    assert trace.total_latency_s == 10.75
    assert rate_limit.fp.closed
    response = trace.response
    assert (response.model, response.finish_reason) == ("served-model", "stop")
    assert (
        response.prompt_tokens,
        response.completion_tokens,
        response.total_tokens,
    ) == (
        123,
        5,
        128,
    )
    assert response.latency_s == 0.25
    assert response.total_latency_s == trace.total_latency_s
    assert asdict(response.request_settings) == {
        "seed_sent": 0,
        "seed_supported": True,
        "structured_output": "json_object",
    }
    expected = {
        "model": "requested-model",
        "messages": [
            {"role": "system", "content": "Return JSON."},
            {"role": "user", "content": '{"claim":"Synthetic café"}'},
        ],
        "temperature": 0.25,
        "max_tokens": 128,
        "response_format": {"type": "json_object"},
        "seed": 0,
    }
    assert stub.requests == [expected] * 5


def test_retry_after_http_date_and_invalid_header(make_client):
    stub = Stub(
        http_error(502, "Thu, 01 Jan 1970 00:00:04 GMT"),
        http_error(429, "nan"),
        http_error(429, "Wed, 31 Dec 1969 23:59:59 GMT"),
        envelope(),
    )
    result = stage(make_client(stub, retries=3, wall_clock=lambda: 0.0))
    assert isinstance(result, StageSuccess)
    assert stub.delays == [4, 2, 0]


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (http_error(400), "http_error"),
        (http_error(401), "http_error"),
        (http_error(404), "http_error"),
        (http_error(422), "http_error"),
        (URLError(ConnectionRefusedError(SECRET)), "transport_error"),
        (URLError(socket.gaierror(socket.EAI_NONAME, SECRET)), "transport_error"),
        (URLError(ssl.SSLCertVerificationError(SECRET)), "transport_error"),
    ],
)
def test_permanent_failures_make_one_attempt(make_client, error, reason):
    stub = Stub(error)
    result = stage(make_client(stub, retries=5))
    assert isinstance(result, StageFailure)
    assert result.reason == reason
    assert result.trace.content_calls == result.trace.transport_attempts == 1
    assert result.trace.total_latency_s == 0.25
    assert not stub.delays


def test_timeout_exhaustion_records_all_attempts_and_fallback(make_client):
    stub = Stub(TimeoutError(SECRET), TimeoutError(SECRET), TimeoutError(SECRET))
    result = stage(
        make_client(stub, retries=2, supports_json_mode=False, allow_json_fallback=True)
    )
    assert isinstance(result, StageFailure)
    assert result.reason == "timeout"
    assert result.trace.content_calls == 1
    assert result.trace.transport_attempts == 3
    assert result.trace.attempt_latencies_s == (0.25,) * 3
    assert result.trace.total_latency_s == 3.75
    assert result.trace.response is None
    assert result.trace.request_settings.structured_output == "fallback"
    assert stub.delays == [1, 2]


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (b"not a provider JSON envelope", "invalid_provider_response"),
        (b"\xff", "invalid_provider_response"),
        (b'{"model":"x","model":"y"}', "invalid_provider_response"),
        (b'{"model":"x","choices":[]}', "invalid_choice_count"),
        (
            b'{"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]}',
            "invalid_provider_response",
        ),
        (envelope(None), "invalid_message_content"),
        (envelope(finish=1), "invalid_finish_reason"),
        (envelope(usage=[]), "invalid_provider_response"),
        (envelope(usage={"completion_tokens": True}), "invalid_provider_response"),
        (envelope("not scientific JSON"), "invalid_json"),
    ],
)
def test_invalid_success_is_never_retried(make_client, body, reason):
    stub = Stub(body)
    result = stage(make_client(stub, retries=5))
    assert isinstance(result, StageFailure)
    assert result.reason == reason
    assert result.trace.content_calls == result.trace.transport_attempts == 1
    assert not stub.delays


@pytest.mark.parametrize("cap_offset", [-1, 0])
def test_response_size_boundary(make_client, cap_offset):
    body = envelope()
    stub = Stub(body)
    result = stage(make_client(stub, max_response_bytes=len(body) + cap_offset))
    if cap_offset == -1:
        assert isinstance(result, StageFailure)
        assert result.reason == "invalid_provider_response"
    else:
        assert isinstance(result, StageSuccess)
    assert result.trace.transport_attempts == 1
    assert not stub.delays


@pytest.mark.parametrize("text", ['{"partial":', "{}", None])
def test_length_is_technical_failure_with_available_raw_text(make_client, text):
    stub = Stub(envelope(text, finish="length", usage={"completion_tokens": 128}))
    result = stage(make_client(stub))
    assert isinstance(result, StageFailure)
    assert result.reason == "truncated_response"
    assert result.trace.content_calls == result.trace.transport_attempts == 1
    assert not stub.delays
    response = result.trace.response
    assert response.text == (text or "")
    assert response.finish_reason == "length"
    assert response.completion_tokens == 128
    assert response.prompt_tokens is response.total_tokens is None


@pytest.mark.parametrize(
    ("requested", "decision"), [(True, "fallback"), (False, "disabled")]
)
def test_structured_modes_and_unsupported_seed(make_client, requested, decision):
    stub = Stub(envelope(usage=None))
    result = stage(
        make_client(stub, supports_json_mode=False, allow_json_fallback=requested),
        response_format_json=requested,
        seed=101,
    )
    assert isinstance(result, StageSuccess)
    assert set(stub.requests[0]) == {"model", "messages", "temperature", "max_tokens"}
    response = result.trace.response
    assert (
        response.prompt_tokens
        is response.completion_tokens
        is response.total_tokens
        is None
    )
    assert response.finish_reason == "stop"
    assert asdict(response.request_settings) == {
        "seed_sent": None,
        "seed_supported": False,
        "structured_output": decision,
    }


def test_unsupported_json_mode_requires_explicit_fallback(make_client):
    stub = Stub()
    result = stage(make_client(stub, supports_json_mode=False))
    assert isinstance(result, StageFailure)
    assert result.reason == "client_error"
    assert result.trace.transport_attempts == 0
    assert not stub.requests


def test_400_does_not_trigger_fallback_even_when_allowed(make_client):
    stub = Stub(http_error(400))
    result = stage(make_client(stub, allow_json_fallback=True))
    assert isinstance(result, StageFailure)
    assert result.reason == "http_error"
    assert result.trace.request_settings.structured_output == "json_object"
    assert len(stub.requests) == 1
    assert "response_format" in stub.requests[0]


@pytest.mark.parametrize(
    ("setting", "value", "diagnostic"),
    [
        ("backend", "fake", "provider"),
        ("backend", "", "provider"),
        ("model", " ", "model"),
        ("base_url", "file:///tmp", "base_url"),
        ("base_url", f"https://u:{SECRET}@stub.invalid", "base_url"),
        ("base_url", "https://stub.invalid:65536/v1", "base_url"),
        ("base_url", "https://stub.invalid/v1?", "base_url"),
        ("base_url", "https://stub.invalid/v1#fragment", "base_url"),
        ("api_key_env", "BAD=NAME", "environment variable"),
        ("timeout_s", 0, "timeout_s"),
        ("timeout_s", float("inf"), "timeout_s"),
        ("retries", 6, "retries"),
        ("retries", True, "retries"),
        ("max_retry_delay_s", 61, "max_retry_delay_s"),
        ("max_retry_delay_s", float("nan"), "max_retry_delay_s"),
        ("max_response_bytes", 0, "max_response_bytes"),
        ("supports_seed", "true", "capability"),
    ],
)
def test_transport_configuration_validation(make_client, setting, value, diagnostic):
    with pytest.raises(ValueError, match=diagnostic) as caught:
        make_client(**{setting: value})
    assert SECRET not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("budgets", [(0, 4000), (128, 0), (True, 4000)])
def test_shared_completion_validates_positive_budgets(make_client, budgets):
    with pytest.raises(ValueError, match="positive integer"):
        Completion(make_client(Stub()), 0, *budgets)


@pytest.mark.parametrize("value", [None, ""])
def test_api_key_is_resolved_from_configured_environment_only(
    make_client, monkeypatch, value
):
    stub = Stub()
    client = make_client(stub)
    monkeypatch.setenv("SCIAUDIT_API_KEY", "other-env-key")
    if value is None:
        monkeypatch.delenv(KEY_ENV)
    else:
        monkeypatch.setenv(KEY_ENV, value)
    with pytest.raises(LLMError, match="API key is missing or invalid") as caught:
        client.complete((), temperature=0, max_tokens=32, response_format_json=False)
    assert caught.value.transport_attempts == 0
    assert not stub.requests


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    "response",
    [http_error(401), URLError(TimeoutError(SECRET)), b'{"secret":"' + SECRET.encode()],
)
def test_secrets_are_absent_from_errors_and_tracebacks(
    make_client, capsys, response, prepared
):
    client = make_client(Stub(response), retries=0)
    settings = {"temperature": 0, "max_tokens": 32, "response_format_json": False}
    with pytest.raises(LLMError) as caught:
        if prepared:
            client.send(client.prepare((), **settings))
        else:
            client.complete((), **settings)
    error = caught.value
    assert error.__context__ is None
    assert SECRET not in repr(client)
    assert SECRET not in repr(error)
    assert isinstance(error, LLMTransportError) == (
        error.reason in {"http_error", "timeout"}
    )
    assert SECRET not in "".join(traceback.format_exception(error))
    stack = traceback.TracebackException.from_exception(
        error, capture_locals=True
    ).stack
    assert stack[-1].name == "send"
    assert "_send" not in {frame.name for frame in stack}
    assert SECRET not in repr(stack[-1].locals)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "echo", ["raw", "escaped", "envelope", "truncated", "plain", "broken"]
)
def test_echoed_key_is_redacted_in_response_artifacts(
    make_client, monkeypatch, tmp_path, capsys, echo
):
    escaped = r"\u0073" + SECRET[1:]
    answer = runner.EXAMPLE_ANSWER.replace(
        "Table 1", escaped if echo in {"escaped", "truncated"} else SECRET
    )
    body = (
        envelope(answer[:-1], finish="length")
        if echo == "truncated"
        else envelope(answer)
    )
    if echo == "envelope":
        body = envelope(runner.EXAMPLE_ANSWER, extra=[{SECRET: True}])
        body = body.replace(SECRET.encode(), escaped.encode())
    if echo == "plain":
        body = envelope(r"preface \u0073\e" + SECRET[2:])
    if echo == "broken":
        body = b'{"broken":"' + escaped.encode()
    stub = Stub(body)
    client = make_client(stub)
    # Exercise the tracer's existing publication contract without wiring a backend.
    monkeypatch.setattr(runner, "build_client", lambda config, client: client)
    paths = runner.RunPaths(
        inputs=runner.EXAMPLE_INPUT,
        predictions=tmp_path / "predictions.jsonl",
        failures=tmp_path / "failures.jsonl",
        log_dir=tmp_path / "logs",
    )
    assert (
        runner.run(
            runner.Config(
                method="baseline", backend=client.backend, model="requested-model"
            ),
            paths,
            client=client,
        )
        == 1
    )
    assert not paths.predictions.read_bytes()
    failure = json.loads(paths.failures.read_bytes())
    assert failure["reason"] == "credential_echo"
    for artifact in tmp_path.rglob("*.json*"):
        assert SECRET not in artifact.read_text(encoding="utf-8")
    (trace_path,) = paths.log_dir.rglob("trace.jsonl")
    response = json.loads(trace_path.read_text())["stages"][0]["trace"]["response"]
    assert response["text"] == "[REDACTED]"
    assert len(stub.requests) == 1
    assert SECRET not in "".join(capsys.readouterr())


@pytest.mark.parametrize(
    "location", ["http://different.invalid/target", "http://[broken"]
)
def test_default_opener_blocks_cross_host_redirect_without_socket(
    make_client, monkeypatch, location
):
    monkeypatch.setenv("no_proxy", "*")
    calls = []

    def open_http(self, request):
        calls.append((request.full_url, request.get_header("Authorization")))
        headers = HTTPHeaders()
        headers["Location"] = location
        response = addinfourl(BytesIO(), headers, request.full_url, code=303)
        response.msg = "See Other"
        return response

    monkeypatch.setattr(HTTPHandler, "http_open", open_http)
    result = stage(make_client(base_url="http://127.0.0.1/v1"))
    assert isinstance(result, StageFailure)
    assert result.reason == "http_error"
    assert result.trace.transport_attempts == 1
    assert calls == [("http://127.0.0.1/v1/chat/completions", f"Bearer {SECRET}")]


def test_loopback_wire_request_and_redirect_block(make_client, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    requests = []
    redirects = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(
                (self.path, self.headers["Authorization"], json.loads(body))
            )
            if len(requests) == 1:
                self.send_response(429)
                self.send_header("Retry-After", "1")
                self.end_headers()
                return
            if self.path == "/redirect/chat/completions":
                self.send_response(303)
                self.send_header(
                    "Location", f"http://localhost:{self.server.server_port}/target"
                )
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(envelope())

        def do_GET(self):
            redirects.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()

    try:
        server = HTTPServer(("127.0.0.1", 0), Handler)
    except OSError as exc:
        if (
            exc.errno in (errno.EPERM, errno.EACCES)
            or getattr(exc, "winerror", None) == 10013
        ):
            pytest.skip("loopback socket binding denied by the sandbox")
        raise

    with server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            origin = f"http://127.0.0.1:{server.server_port}"
            sleeps = []
            response = stage(make_client(base_url=origin + "/v1", sleep=sleeps.append))
            rejected = stage(make_client(base_url=origin + "/redirect"))
        finally:
            server.shutdown()
            thread.join()

    assert isinstance(response, StageSuccess)
    assert response.trace.transport_attempts == 2
    assert sleeps == [1]
    assert isinstance(rejected, StageFailure)
    assert rejected.reason == "http_error"
    assert rejected.trace.transport_attempts == 1
    assert len(requests) == 3
    assert requests[0] == requests[1]
    path, auth, payload = requests[0]
    assert (path, auth) == ("/v1/chat/completions", f"Bearer {SECRET}")
    assert payload == {
        "model": "requested-model",
        "messages": [
            {"role": "system", "content": "Return JSON."},
            {"role": "user", "content": '{"claim":"Synthetic café"}'},
        ],
        "temperature": 0.25,
        "max_tokens": 128,
        "response_format": {"type": "json_object"},
    }
    assert not redirects


@pytest.mark.parametrize(
    "host",
    [
        "stub.invalid",
        "192.0.2.1",
        "127.0.0.1.example",
        "[::ffff:127.0.0.1]",
        "[::1%lo0]",
        "[::1]extra",
    ],
)
def test_cleartext_requires_loopback(make_client, host):
    with pytest.raises(ValueError, match="base_url"):
        make_client(base_url=f"http://{host}/v1")


def test_cleartext_localhost_requires_literal(make_client):
    with pytest.raises(ValueError, match=r"use 127\.0\.0\.1"):
        make_client(base_url="http://localhost/v1")


@pytest.mark.parametrize("host", ["127.0.0.1", "127.42.1.2", "[::1]"])
def test_cleartext_loopback_is_allowed(make_client, host):
    make_client(base_url=f"http://{host}/v1")


@pytest.mark.parametrize("explicit_proxy", [False, True])
def test_default_opener_uses_only_explicit_proxy(
    make_client, monkeypatch, explicit_proxy
):
    from urllib.request import HTTPSHandler

    ambient = "http://ambient.invalid:8080"
    explicit = "http://explicit.invalid:8080"
    monkeypatch.setattr("urllib.request.getproxies", lambda: {"https": ambient})
    monkeypatch.setattr("urllib.request.proxy_bypass", lambda host: False)
    connections = []

    def open_https(self, request):
        connections.append((request.host, request.get_header("Authorization")))
        response = addinfourl(
            BytesIO(envelope()), HTTPHeaders(), request.full_url, code=200
        )
        response.msg = "OK"
        return response

    monkeypatch.setattr(HTTPSHandler, "https_open", open_https)
    config = {"proxies": {"https": explicit}} if explicit_proxy else {}
    assert isinstance(stage(make_client(**config)), StageSuccess)
    expected = "explicit.invalid:8080" if explicit_proxy else "stub.invalid"
    assert connections == [(expected, f"Bearer {SECRET}")]


@pytest.mark.parametrize("mode", ["short_body", "incomplete_read"])
@pytest.mark.parametrize("eventually_succeeds", [False, True])
def test_premature_eof_retries_within_attempt_bound(
    make_client, mode, eventually_succeeds
):
    body = envelope()
    calls = []

    def open_response(request, *, timeout):
        calls.append(request)
        if eventually_succeeds and len(calls) == 2:
            return BytesIO(body)
        if mode == "incomplete_read":
            raise IncompleteRead(body, 1)
        headers = HTTPHeaders()
        headers["Content-Length"] = str(len(body) + 1)
        return addinfourl(BytesIO(body), headers, request.full_url, code=200)

    delays = []
    result = stage(make_client(opener=open_response, retries=1, sleep=delays.append))
    if eventually_succeeds:
        assert isinstance(result, StageSuccess)
    else:
        assert isinstance(result, StageFailure)
        assert result.reason == "transport_error"
    assert len(calls) == result.trace.transport_attempts == 2
    assert delays == [1]


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        ("multiple", "invalid_choice_count"),
        ("tool_calls", "unexpected_tool_calls"),
        ("function_call", "unexpected_tool_calls"),
        ("content_filter", "invalid_finish_reason"),
        ("tool_finish", "invalid_finish_reason"),
        ("missing_finish", "invalid_finish_reason"),
        ("null_finish", "invalid_finish_reason"),
        ("non_text", "invalid_message_content"),
    ],
)
def test_non_text_or_unfinished_choices_fail(make_client, response, reason):
    data = json.loads(envelope())
    (choice,) = data["choices"]
    if response == "multiple":
        data["choices"].append(choice)
    elif response == "tool_calls":
        choice["message"]["tool_calls"] = [{"type": "function"}]
    elif response == "function_call":
        choice["message"]["function_call"] = {"name": "unexpected"}
    elif response == "missing_finish":
        del choice["finish_reason"]
    elif response == "null_finish":
        choice["finish_reason"] = None
    elif response == "tool_finish":
        choice["finish_reason"] = "tool_calls"
    elif response == "non_text":
        choice["message"]["content"] = [{"type": "text", "text": "{}"}]
    else:
        choice["finish_reason"] = response
    stub = Stub(json.dumps(data).encode())
    result = stage(make_client(stub))
    assert isinstance(result, StageFailure)
    assert result.reason == reason
    assert result.trace.transport_attempts == 1
    assert not stub.delays


@pytest.mark.parametrize(
    "field", ["prompt_tokens", "completion_tokens", "total_tokens"]
)
def test_usage_rejects_integral_json_floats(make_client, field):
    result = stage(make_client(Stub(envelope(usage={field: 1.0}))))
    assert isinstance(result, StageFailure)
    assert result.reason == "invalid_provider_response"
    assert result.trace.transport_attempts == 1


def test_retry_after_caps_huge_numbers_and_rejects_negative_values(make_client):
    stub = Stub(http_error(429, "9" * 5000), http_error(503, "-1"), envelope())
    result = stage(make_client(stub, max_retry_delay_s=5))
    assert isinstance(result, StageSuccess)
    assert stub.delays == [5, 2]


def test_temporary_dns_failure_retries(make_client):
    stub = Stub(URLError(socket.gaierror(socket.EAI_AGAIN, SECRET)), envelope())
    result = stage(make_client(stub, retries=1))
    assert isinstance(result, StageSuccess)
    assert result.trace.transport_attempts == 2
    assert stub.delays == [1]


@pytest.mark.parametrize("slow_phase", ["connect", "body"])
def test_deadline_covers_connect_and_all_reads(make_client, slow_phase):
    body = envelope()
    now = 0.0
    calls = 0
    caller = get_ident()

    class Stream(BytesIO):
        def read(self, size=-1):
            nonlocal now
            if slow_phase == "body":
                now += 0.6
            return super().read(size)

        def read1(self, size=-1):
            return self.read(min(size, len(body) // 3))

    def open_slowly(request, *, timeout):
        nonlocal now, calls
        assert get_ident() == caller
        calls += 1
        assert timeout == pytest.approx(2)
        if slow_phase == "connect":
            now += 2.1
        else:
            now += 0.75
        return Stream(body)

    sleeps = []
    result = stage(
        make_client(
            opener=open_slowly, clock=lambda: now, retries=1, sleep=sleeps.append
        )
    )
    assert isinstance(result, StageFailure)
    assert result.reason == "timeout"
    assert result.trace.transport_attempts == calls == 2
    assert sleeps == [1]


@pytest.fixture
def http_socket_pair(monkeypatch):
    class LocalSocket(socket.socket):
        def setsockopt(self, level, option, *args):
            if (level, option) != (socket.IPPROTO_TCP, socket.TCP_NODELAY):
                super().setsockopt(level, option, *args)

    endpoint, peer = socket.socketpair()
    client = LocalSocket(fileno=endpoint.detach())
    with client, peer:
        monkeypatch.setattr(socket, "create_connection", lambda *args: client)
        yield peer


@pytest.mark.parametrize(
    "partial", [b"", b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\n\r\n{"]
)
def test_default_deadline_times_out_and_closes_stalled_socket(
    make_client, http_socket_pair, partial
):
    peer = http_socket_pair
    peer.sendall(partial)
    peer.settimeout(1)
    result = stage(make_client(base_url="http://127.0.0.1", timeout_s=0.25, retries=0))

    assert isinstance(result, StageFailure)
    assert result.reason == "timeout"
    assert result.trace.transport_attempts == 1
    # Keep the peer's write side open to verify transport cleanup after timeout.
    request = bytearray()
    while chunk := peer.recv(4096):
        request.extend(chunk)
    assert request.startswith(b"POST /chat/completions HTTP/1.1\r\n")


def test_socket_reads_use_remaining_budget(make_client, http_socket_pair, monkeypatch):
    create_connection = socket.create_connection
    now = 0.0
    timeouts = []

    def connect(*args):
        client = create_connection(*args)
        recv_into = client.recv_into

        def read_byte(buffer):
            nonlocal now
            timeouts.append(client.gettimeout())
            now += 0.25
            return recv_into(buffer, 1)

        client.recv_into = read_byte
        return client

    monkeypatch.setattr(socket, "create_connection", connect)
    http_socket_pair.sendall(b"HTTP/1.1 200 OK\r\n\r\n" + envelope())
    http_socket_pair.shutdown(socket.SHUT_WR)
    result = stage(
        make_client(
            base_url="http://127.0.0.1", timeout_s=1, retries=0, clock=lambda: now
        )
    )
    assert isinstance(result, StageFailure)
    assert result.reason == "timeout"
    assert timeouts == [1, 0.75, 0.5, 0.25]


@pytest.mark.parametrize("missing_bytes", [0, 3])
def test_default_transport_checks_http_body_length(
    make_client, http_socket_pair, missing_bytes
):
    peer = http_socket_pair
    body = envelope()
    peer.sendall(
        f"HTTP/1.1 200 OK\r\nContent-Length: {len(body) + missing_bytes}\r\n\r\n".encode()
        + body
    )
    peer.shutdown(socket.SHUT_WR)
    result = stage(make_client(base_url="http://127.0.0.1", retries=0))

    if missing_bytes:
        assert isinstance(result, StageFailure)
        assert result.reason == "transport_error"
    else:
        assert isinstance(result, StageSuccess)
    assert result.trace.transport_attempts == 1


@pytest.mark.parametrize("conflict", [False, True])
def test_chunked_response_framing(make_client, http_socket_pair, conflict):
    body = envelope()
    headers = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n"
    if conflict:
        headers += f"Content-Length: {len(body)}\r\n".encode()
    http_socket_pair.sendall(
        headers + f"\r\n{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n"
    )
    http_socket_pair.shutdown(socket.SHUT_WR)
    result = stage(make_client(base_url="http://127.0.0.1", retries=1))
    if conflict:
        assert isinstance(result, StageFailure)
        assert result.reason == "invalid_provider_response"
    else:
        assert isinstance(result, StageSuccess)
    assert result.trace.transport_attempts == 1


def _chunked_response_headers() -> bytes:
    return b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"


@pytest.mark.parametrize(
    ("tail", "max_response_bytes"),
    [
        ("missing_chunk_crlf", None),
        ("missing_zero_chunk", None),
        ("missing_final_crlf", None),
        ("bad_separator", None),
        ("bad_size", None),
        ("over_long", 8),
    ],
)
def test_malformed_chunked_body_fails_permanently(
    make_client, http_socket_pair, tail, max_response_bytes
):
    body = envelope()
    frame = f"{len(body):x}\r\n".encode() + body + b"\r\n"
    payloads = {
        "missing_chunk_crlf": frame[:-1],
        "missing_zero_chunk": frame,
        "missing_final_crlf": frame + b"0\r\n",
        "bad_separator": frame + b"2\rZ{}\r\n0\r\n\r\n",
        "bad_size": frame + b"zz\r\n",
        "over_long": frame + b"0\r\n\r\n",
    }
    http_socket_pair.sendall(
        _chunked_response_headers() + payloads[tail]
    )
    http_socket_pair.shutdown(socket.SHUT_WR)
    options = {"retries": 1, "sleep": lambda delay: None}
    if max_response_bytes is not None:
        options["max_response_bytes"] = max_response_bytes
    result = stage(make_client(base_url="http://127.0.0.1", **options))

    assert isinstance(result, StageFailure)
    assert result.reason == "invalid_provider_response"
    assert result.trace.transport_attempts == 1


@pytest.mark.parametrize(
    "tail",
    [b"0\r\nX-Trace: yes\r\nX-Other: 1\r\n\r\n", b"0\r\n\r\nTRAILING"],
    ids=["trailers", "trailing_bytes"],
)
def test_chunked_terminator_allows_trailers_and_ignores_trailing_bytes(
    make_client, http_socket_pair, tail
):
    body = envelope()
    http_socket_pair.sendall(
        _chunked_response_headers()
        + f"{len(body):x}\r\n".encode()
        + body
        + b"\r\n"
        + tail
    )
    http_socket_pair.shutdown(socket.SHUT_WR)
    result = stage(make_client(base_url="http://127.0.0.1", retries=1))

    assert isinstance(result, StageSuccess)
    assert result.trace.response.text == "{}"
    assert result.trace.transport_attempts == 1


def test_chunked_response_split_at_every_byte_boundary(
    make_client, http_socket_pair
):
    body = envelope()
    split = len(body) // 2
    response = (
        _chunked_response_headers()
        + f"{split:x}\r\n".encode()
        + body[:split]
        + b"\r\n"
        + f"{len(body) - split:x}\r\n".encode()
        + body[split:]
        + b"\r\n0\r\n\r\n"
    )
    for byte in response:
        http_socket_pair.sendall(bytes([byte]))
    http_socket_pair.shutdown(socket.SHUT_WR)
    result = stage(make_client(base_url="http://127.0.0.1", retries=1))

    assert isinstance(result, StageSuccess)
    assert result.trace.response.text == "{}"
    assert result.trace.transport_attempts == 1


def test_connection_loss_before_response_bytes_still_retries(
    make_client, http_socket_pair
):
    http_socket_pair.shutdown(socket.SHUT_WR)
    result = stage(
        make_client(
            base_url="http://127.0.0.1", retries=1, sleep=lambda delay: None
        )
    )

    assert isinstance(result, StageFailure)
    assert result.reason == "transport_error"
    assert result.trace.transport_attempts == 2


def test_mistral_backend_sends_call_metadata_in_the_counted_body(make_client) -> None:
    stub = Stub(envelope(), envelope())
    client = make_client(stub, backend="mistral")
    settings = {"temperature": 0, "max_tokens": 32, "response_format_json": False}
    for call_type in ("main_call", "secondary_call"):
        request = client.prepare((), **settings, call_type=call_type)
        client.send(request, call_type=call_type)
        assert stub.requests[-1] == json.loads(request.body)
        assert stub.requests[-1]["metadata"] == {
            "call_type": call_type,
            "call_source": "vibe_code",
        }


def test_other_backends_send_no_metadata(make_client) -> None:
    stub = Stub(envelope())
    make_client(stub, backend="openai").complete(
        (), temperature=0, max_tokens=32, response_format_json=False
    )
    assert "metadata" not in stub.requests[-1]
