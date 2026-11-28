"""Download and validate the immutable inputs for a pinned arXiv revision."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import tarfile
import time
from collections import defaultdict
from dataclasses import dataclass
from email.message import Message
from html.parser import HTMLParser
from http.client import HTTPResponse, IncompleteRead
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zlib import error as ZlibError

import pymupdf


class PreparationError(ValueError):
    """An input or generated artifact cannot be prepared safely."""


ARXIV = "https://arxiv.org"
CC_BY = "https://creativecommons.org/licenses/by/4.0/"
NONEXCLUSIVE = "https://arxiv.org/licenses/nonexclusive-distrib/1.0/"
MAX_DOWNLOAD = 32 * 1024 * 1024
MAX_EXPANDED = 128 * 1024 * 1024
FILES = {"pdf": "paper.pdf", "src": "source.tar.gz", "abs": "abstract.html"}
ARXIV_ID = re.compile(r"(?<!\d)\d{4}\.\d{4,5}v\d+\b")


@dataclass(frozen=True)
class Paper:
    paper_id: str
    revision: str
    venue: str
    license_url: str
    role: str = "development"
    main_tex: str = "main.tex"


PAPERS = (
    Paper("particle_transformer", "2202.03772v3", "ICML 2022", CC_BY),
    Paper("math_perturb", "2502.06453v2", "ICML 2025", CC_BY),
    Paper("melon", "2502.05174v4", "ICML 2025", CC_BY, role="control"),
    Paper("d_gara", "2511.16590v1", "AAAI 2026", NONEXCLUSIVE, main_tex="D-GARA.tex"),
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}-", delete=False
        ) as stream:
            temp = Path(stream.name)
            stream.write(data)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


class AbstractPage(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, list[str]] = defaultdict(list)
        self.license_url = ""
        self.revisions: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        name = attributes.get("name")
        content = attributes.get("content")
        if tag == "meta" and name and content:
            self.meta[name].append(" ".join(content.split()))
        if tag == "a" and attributes.get("title") == "Rights to this article":
            self.license_url = attributes.get("href") or ""

    def handle_data(self, data: str) -> None:
        if data.strip().startswith("arXiv:"):
            self.revisions.update(ARXIV_ID.findall(data))


def metadata(paper: Paper, raw_html: bytes) -> dict:
    page = AbstractPage()
    page.feed(raw_html.decode("utf-8"))
    page.close()
    arxiv_id = paper.revision.rsplit("v", 1)[0]
    if page.meta["citation_arxiv_id"] != [arxiv_id] or page.revisions != {
        paper.revision
    }:
        raise PreparationError(f"Abstract page does not identify {paper.revision}")
    license_url = re.sub(r"^http:", "https:", page.license_url).rstrip("/") + "/"
    if license_url != paper.license_url:
        raise PreparationError(
            f"Unexpected arXiv license for {paper.revision}: {license_url}"
        )
    title = page.meta["citation_title"]
    date = page.meta["citation_date"]
    authors = []
    for name in page.meta["citation_author"]:
        surname, separator, given = name.partition(", ")
        authors.append(f"{given} {surname}" if separator else surname)
    if len(title) != 1 or len(date) != 1 or not authors:
        raise PreparationError(f"Incomplete bibliography for {paper.revision}")
    return {
        "paper_id": paper.paper_id,
        "title": title[0],
        "source": f"{ARXIV}/abs/{paper.revision}",
        "authors": authors,
        "year": int(date[0][:4]),
        "version": f"arXiv {paper.revision} ({paper.venue})",
        "license": license_url,
        "role": paper.role,
    }


def validate_pdf(data: bytes, paper: Paper, *, title: str = "") -> None:
    if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF"):
        raise PreparationError(
            f"Missing PDF signature or end marker for {paper.revision}"
        )
    with pymupdf.open(stream=data, filetype="pdf") as document:
        if document.is_repaired or not document.page_count or document.needs_pass:
            raise PreparationError(f"Unreadable or repaired PDF for {paper.revision}")
        first_page = document[0].get_text()
        stamps = set(re.findall(r"arXiv:\s*(\d{4}\.\d{4,5}v\d+)", first_page))
        if stamps != {paper.revision}:
            raise PreparationError(
                f"PDF revision stamp differs from {paper.revision}: {stamps}"
            )
        title_words = re.findall(r"\w+", title.casefold())
        page_words = " ".join(re.findall(r"\w+", first_page.casefold()))
        if title_words and " ".join(title_words) not in page_words:
            raise PreparationError(
                f"PDF title does not match metadata for {paper.revision}"
            )


def _safe_member(root: Path, name: str) -> Path:
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or "\\" in name
        or not path.parts
        or any(
            part == ".."
            or part.endswith((".", " "))
            or PureWindowsPath(part).is_reserved()
            or re.search(r'[:*?"<>|\x00-\x1f]', part)
            for part in path.parts
        )
    ):
        raise PreparationError(f"Unsafe source archive member: {name!r}")
    target = root.joinpath(*path.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise PreparationError(f"Source archive member escapes its directory: {name!r}")
    return target


def unpack_source(data: bytes, destination: Path, main_tex: str) -> None:
    """Accept a tar or gzipped TeX document, and extract only regular entries."""
    if data.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            data = stream.read(MAX_EXPANDED + 1)
    if len(data) > MAX_EXPANDED:
        raise PreparationError("Expanded source archive exceeds the size limit")
    destination.mkdir(parents=True, exist_ok=True)
    try:
        archive = tarfile.open(fileobj=io.BytesIO(data), mode="r:")
    except tarfile.ReadError as exc:
        if b"\0" in data or not re.search(rb"\\documentclass\b", data):
            raise PreparationError(
                "Source is neither a readable tar nor standalone TeX"
            ) from exc
        _safe_member(destination, main_tex).write_bytes(data)
        return
    entries: set[str] = set()
    with archive:
        members = archive.getmembers()
        footer = data[archive.offset : archive.offset + 1024]
        if footer != bytes(1024):
            raise PreparationError("Source tar is missing its end-of-archive records")
        for entry in members:
            if entry.isdir() and entry.name in (".", "./"):
                continue
            target = _safe_member(destination, entry.name)
            key = target.relative_to(destination).as_posix().casefold()
            if key in entries or len(entries) >= 4096:
                raise PreparationError(
                    f"Duplicate or excess source entries: {entry.name!r}"
                )
            entries.add(key)
            if entry.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif entry.isfile() and not entry.issparse():
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(entry) as stream:
                    with target.open("xb") as output:
                        output.write(stream.read())
            else:
                raise PreparationError(f"Unsupported source entry: {entry.name!r}")
    if not _safe_member(destination, main_tex).is_file():
        raise PreparationError(f"Source archive is missing {main_tex}")


class ArxivRedirect(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: HTTPResponse,
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> Request | None:
        previous = urlsplit(req.full_url)
        target = urlsplit(newurl)
        if (
            target.scheme != "https"
            or target.netloc != "arxiv.org"
            or target.path.rsplit("/", 1)[-1] != previous.path.rsplit("/", 1)[-1]
        ):
            raise PreparationError(f"Unpinned or non-arXiv redirect: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class ArxivClient:
    def __init__(self) -> None:
        self.opener = build_opener(ArxivRedirect())
        self.last_request = 0.0

    def fetch(self, kind: str, revision: str) -> bytes:
        url = f"{ARXIV}/{kind}/{revision}"
        for attempt in range(3):
            delay = max(0.0, 3.0 - (time.monotonic() - self.last_request))
            time.sleep(delay)
            self.last_request = time.monotonic()
            try:
                request = Request(url, headers={"User-Agent": "SciAudit/1.0"})
                with self.opener.open(request, timeout=30) as response:
                    data = response.read(MAX_DOWNLOAD + 1)
                    size = response.headers.get("Content-Length")
                if len(data) > MAX_DOWNLOAD:
                    raise PreparationError(f"Download exceeds size limit: {url}")
                if size is not None and len(data) != int(size):
                    raise IncompleteRead(data, int(size) - len(data))
                return data
            except (HTTPError, URLError, TimeoutError, IncompleteRead) as exc:
                if attempt == 2 or (
                    isinstance(exc, HTTPError)
                    and exc.code not in (408, 429, 500, 502, 503, 504)
                ):
                    raise PreparationError(f"Download failed for {url}: {exc}") from exc
                retry_after = (
                    exc.headers.get("Retry-After", "")
                    if isinstance(exc, HTTPError)
                    else ""
                )
                wait = (
                    min(int(retry_after), 30) if retry_after.isdigit() else 2**attempt
                )
                time.sleep(wait)
        raise AssertionError("Unreachable download state")


class SourceClient(Protocol):
    def fetch(self, kind: str, revision: str) -> bytes: ...


@dataclass(frozen=True)
class SourceBundle:
    path: Path
    hashes: dict[str, str]
    metadata: dict

    @property
    def fingerprints(self) -> dict[str, str]:
        # The abstract page HTML can change independently of its bibliography.
        return {
            FILES["pdf"]: self.hashes[FILES["pdf"]],
            FILES["src"]: self.hashes[FILES["src"]],
            "bibliography": sha256(json_bytes(self.metadata)),
        }


def _read_manifest(path: Path, paper: Paper) -> dict[str, str]:
    record = json.loads((path / "checksums.json").read_bytes())
    if not isinstance(record, dict) or record.get("revision") != paper.revision:
        raise PreparationError(f"Cache revision differs from {paper.revision}")
    hashes = record.get("sha256")
    if (
        not isinstance(hashes, dict)
        or set(hashes) != set(FILES.values())
        or not all(
            isinstance(v, str) and re.fullmatch(r"[a-f0-9]{64}", v)
            for v in hashes.values()
        )
    ):
        raise PreparationError(f"Invalid cache checksum manifest for {paper.revision}")
    return hashes


def cached_source(raw_dir: Path, paper: Paper) -> SourceBundle:
    path = raw_dir / paper.revision
    try:
        hashes = _read_manifest(path, paper)
        data = {name: (path / name).read_bytes() for name in FILES.values()}
        if any(sha256(blob) != hashes[name] for name, blob in data.items()):
            raise PreparationError(f"Source checksum mismatch for {paper.revision}")
        return SourceBundle(path, hashes, metadata(paper, data[FILES["abs"]]))
    except (OSError, ValueError) as exc:
        raise PreparationError(
            f"{paper.paper_id}: incomplete or invalid cache. Run download. {exc}"
        ) from exc


def download_source(raw_dir: Path, paper: Paper, client: SourceClient) -> SourceBundle:
    try:
        return cached_source(raw_dir, paper)
    except PreparationError:
        pass
    destination = raw_dir / paper.revision
    try:
        previous = _read_manifest(destination, paper)
    except (FileNotFoundError, ValueError):
        previous = {}
    data = {}
    changed = []
    for kind in ("abs", "pdf", "src"):
        name = FILES[kind]
        local = destination / name
        blob = local.read_bytes() if name in previous and local.is_file() else b""
        if not blob or sha256(blob) != previous.get(name):
            blob = client.fetch(kind, paper.revision)
            changed.append(kind)
        data[kind] = blob
    book = metadata(paper, data["abs"])
    validate_pdf(data["pdf"], paper, title=book["title"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=raw_dir, prefix=".source-") as temp:
            unpack_source(data["src"], Path(temp), paper.main_tex)
    except (OSError, EOFError, tarfile.TarError, ZlibError) as exc:
        raise PreparationError(
            f"{paper.paper_id}: invalid source archive: {exc}"
        ) from exc
    hashes = {FILES[kind]: sha256(blob) for kind, blob in data.items()}
    for kind in changed:
        write_atomic(destination / FILES[kind], data[kind])
    write_atomic(
        destination / "checksums.json",
        json_bytes({"revision": paper.revision, "sha256": hashes}),
    )
    return cached_source(raw_dir, paper)
