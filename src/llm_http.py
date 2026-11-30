"""HTTP boundaries for the OpenAI-compatible client."""

import re
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, suppress
from contextvars import ContextVar
from datetime import UTC
from decimal import Decimal
from email.utils import parsedate_to_datetime
from http.client import HTTPResponse, IncompleteRead
from io import BufferedReader, RawIOBase
from ipaddress import ip_address
from typing import BinaryIO, Protocol
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPHandler,
    HTTPRedirectHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)


class OpenRequest(Protocol):
    def __call__(
        self, request: Request, *, timeout: float
    ) -> AbstractContextManager[BinaryIO]: ...


class _NoRedirects(HTTPRedirectHandler):
    def http_error_302(self, req, fp, code, msg, headers):
        # Handle the status without parsing or following an untrusted Location.
        raise HTTPError(req.full_url, code, msg, headers, fp)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def make_opener(proxies: Mapping[str, str] | None) -> OpenRequest:
    if proxies is not None and (
        not isinstance(proxies, Mapping)
        or any(
            scheme not in {"http", "https"} or not isinstance(url, str) or not url
            for scheme, url in proxies.items()
        )
    ):
        raise ValueError("proxies must map HTTP(S) schemes to nonempty proxy URLs")
    return build_opener(
        ProxyHandler(dict(proxies or {})),
        _NoRedirects(),
        _DeadlineHTTPHandler(),
        _DeadlineHTTPSHandler(),
    ).open


def _loopback(host: str) -> bool:
    try:
        address = ip_address(host)
        return address.compressed == "::1" or (
            address.version == 4 and address.is_loopback
        )
    except ValueError:
        return False


def chat_endpoint(base_url: str) -> str:
    if (
        isinstance(base_url, str)
        and base_url.isascii()
        and not re.search(r"[\x00-\x20\x7f\\?#]", base_url)
    ):
        try:
            url = urlsplit(base_url)
            if (
                url.hostname
                and (
                    url.scheme == "https"
                    or (url.scheme == "http" and _loopback(url.hostname))
                )
                and url.username is None
                and url.password is None
                and (url.port is None or url.port > 0)
                and not url.netloc.endswith(":")
                and (
                    "]" not in url.netloc
                    or re.fullmatch(r"\[[^\]]+\](?::[0-9]+)?", url.netloc)
                )
            ):
                return base_url.rstrip("/") + "/chat/completions"
        except ValueError:
            pass
    raise ValueError(
        "base_url requires HTTPS or a loopback IP literal for HTTP (use 127.0.0.1), "
        "without credentials, query or fragment"
    )


def retry_after_seconds(
    headers: Mapping[str, str] | None, *, now: float, cap: float
) -> float | None:
    value = headers.get("Retry-After") if headers is not None else None
    if value is None:
        return None
    value = value.strip()
    # Keep compatibility with providers that send fractional delay seconds.
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
        return float(min(Decimal(value), cap))
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        return min(max(date.timestamp() - now, 0.0), cap)
    except (ValueError, OverflowError, OSError):
        return None


class InvalidBodyFraming(ValueError):
    """The body length disagrees with its HTTP framing."""


_remaining: ContextVar[Callable[[], float]] = ContextVar("_remaining")


class _DeadlineReader(RawIOBase):
    def __init__(self, sock, raw, remaining):
        super().__init__()
        self._sock = sock
        self._raw = raw
        self._remaining = remaining

    def readable(self) -> bool:
        return True

    def readinto(self, buffer):
        self._sock.settimeout(self._remaining())
        return self._raw.readinto(buffer)

    def close(self) -> None:
        try:
            self._raw.close()
        finally:
            super().close()


class _DeadlineResponse(HTTPResponse):
    def __init__(self, sock, *args, **kwargs):
        remaining = _remaining.get()
        super().__init__(sock, *args, **kwargs)
        # Refresh the timeout even when headers or chunk metadata need several reads.
        self.fp = BufferedReader(_DeadlineReader(sock, self.fp.detach(), remaining))


class _DeadlineHandler:
    def do_open(self, http_class, req, **kwargs):
        def connection_factory(*args, **options):
            connection = http_class(*args, **options)
            connection.response_class = _DeadlineResponse
            return connection

        return super().do_open(connection_factory, req, **kwargs)


class _DeadlineHTTPHandler(_DeadlineHandler, HTTPHandler):
    pass


class _DeadlineHTTPSHandler(_DeadlineHandler, HTTPSHandler):
    pass


def read_attempt(
    opener: OpenRequest,
    request: Request,
    *,
    max_bytes: int,
    deadline: float,
    clock: Callable[[], float],
) -> bytes:
    def remaining() -> float:
        seconds = deadline - clock()
        if seconds <= 0:
            raise TimeoutError
        return seconds

    token = _remaining.set(remaining)
    try:
        # DNS resolution is bounded only by the OS.
        with opener(request, timeout=remaining()) as stream:
            remaining()
            headers = getattr(stream, "headers", None)
            value = headers.get("Content-Length") if headers is not None else None
            expected = None
            if value is not None:
                if headers.get("Transfer-Encoding") is not None:
                    raise InvalidBodyFraming
                value = value.strip()
                if not re.fullmatch(r"[0-9]+", value):
                    raise InvalidBodyFraming
                try:
                    expected = int(value)
                except ValueError:
                    raise InvalidBodyFraming from None
            # HTTPResponse.read1 handles framing and limits each body read.
            read = getattr(stream, "read1", stream.read)
            body = bytearray()
            while len(body) <= max_bytes:
                remaining()
                chunk = read(min(64 * 1024, max_bytes + 1 - len(body)))
                remaining()
                if not chunk:
                    break
                body.extend(chunk)
            if expected is not None and len(body) <= max_bytes:
                if len(body) < expected:
                    raise IncompleteRead(bytes(body), expected - len(body))
                if len(body) > expected:
                    raise InvalidBodyFraming
            return bytes(body)
    except HTTPError as exc:
        with suppress(OSError):
            exc.close()
        raise
    finally:
        _remaining.reset(token)
