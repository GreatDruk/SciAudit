import gzip
import io
import json
import shutil
import tarfile
from pathlib import Path
from urllib.error import HTTPError

import pymupdf
import pytest

from src.prep import pipeline
from src.prep.pipeline import Preparation, operation_lock
from src.prep.sources import (
    PAPERS,
    ArxivClient,
    Paper,
    PreparationError,
    SourceBundle,
    cached_source,
    download_source,
    unpack_source,
)

PAPER = PAPERS[0]
TEX = rb"""
\documentclass{article}
\title{Test paper}
\begin{document}
\begin{abstract}One complete sentence for local source testing.\end{abstract}
\end{document}
"""


def source_tar(name: str = "main.tex", *, symlink: bool = False) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(mode="w", fileobj=buffer) as archive:
        entry = tarfile.TarInfo(name)
        if symlink:
            entry.type = tarfile.SYMTYPE
            entry.linkname = "../external"
            archive.addfile(entry)
        else:
            entry.size = len(TEX)
            archive.addfile(entry, io.BytesIO(TEX))
    return buffer.getvalue()


def abstract_page(paper: Paper) -> bytes:
    return f"""
<meta name="citation_arxiv_id" content="{paper.revision.split("v")[0]}">
<meta name="citation_title" content="Test paper">
<meta name="citation_author" content="Doe, Jane">
<meta name="citation_date" content="2022/02/08">
<a title="Rights to this article" href="{paper.license_url}">View license</a>
<span>arXiv:{paper.revision}</span>
""".encode()


class FixtureClient:
    def __init__(self) -> None:
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text(
                (50, 50),
                f"Test paper\narXiv:{PAPER.revision}\n"
                "One complete sentence for local source testing.",
            )
            self.pdf = document.tobytes()
        self.calls: list[str] = []
        self.archive = gzip.compress(source_tar(), mtime=0)

    def fetch(self, kind: str, revision: str) -> bytes:
        assert revision == PAPER.revision
        self.calls.append(kind)
        return {"pdf": self.pdf, "src": self.archive, "abs": abstract_page(PAPER)}[kind]


@pytest.mark.parametrize(
    ("name", "symlink"),
    [
        ("../outside.tex", False),
        ("dir/../../outside.tex", False),
        ("C:/outside.tex", False),
        ("main.tex:alternate", False),
        ("CON.txt", False),
        ("main.tex", True),
    ],
)
def test_unsafe_archive_member(tmp_path: Path, name: str, symlink: bool) -> None:
    with pytest.raises(PreparationError, match="Unsafe|Unsupported"):
        unpack_source(source_tar(name, symlink=symlink), tmp_path / "src", "main.tex")
    assert not (tmp_path / "outside.tex").exists()


def test_truncated_tar_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(PreparationError, match="end-of-archive"):
        unpack_source(source_tar()[:1024], tmp_path, "main.tex")


def test_standalone_gzipped_tex(tmp_path: Path) -> None:
    unpack_source(gzip.compress(TEX), tmp_path, "main.tex")
    assert (tmp_path / "main.tex").read_bytes() == TEX


def test_partial_and_corrupt_cache(tmp_path: Path) -> None:
    client = FixtureClient()
    client.archive = client.archive[:-12]
    with pytest.raises(PreparationError, match="invalid source archive"):
        download_source(tmp_path, PAPER, client)
    with pytest.raises(PreparationError, match="incomplete or invalid cache"):
        cached_source(tmp_path, PAPER)
    client.archive = gzip.compress(source_tar(), mtime=0)
    bundle = download_source(tmp_path, PAPER, client)
    client.calls.clear()
    assert download_source(tmp_path, PAPER, client).hashes == bundle.hashes
    assert client.calls == []
    (bundle.path / "paper.pdf").write_bytes(b"%PDF- truncated")
    with pytest.raises(PreparationError, match="checksum mismatch"):
        cached_source(tmp_path, PAPER)
    assert download_source(tmp_path, PAPER, client).hashes == bundle.hashes
    assert client.calls == ["pdf"]


def test_mismatched_revision_is_rejected(tmp_path: Path) -> None:
    client = FixtureClient()
    client.pdf = client.pdf[:-8]
    with pytest.raises(PreparationError, match="end marker"):
        download_source(tmp_path, PAPER, client)
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((50, 50), "Test paper\narXiv:2202.03772v2")
        client.pdf = document.tobytes()
    with pytest.raises(PreparationError, match="revision stamp"):
        download_source(tmp_path, PAPER, client)


@pytest.fixture
def prepared_paper(tmp_path: Path) -> Preparation:
    prep = Preparation(tmp_path)
    schemas = tmp_path / "schemas"
    schemas.mkdir()
    shutil.copyfile(
        Path(__file__).resolve().parents[1] / "schemas" / "paper.schema.json",
        schemas / "paper.schema.json",
    )
    download_source(prep.raw, PAPER, FixtureClient())
    prep.build((PAPER,))
    return prep


def test_build_determinism_and_repeated_freeze(prepared_paper: Preparation) -> None:
    prep = prepared_paper
    original = prep.output(PAPER).read_bytes()
    prep.build((PAPER,))
    assert original == prep.output(PAPER).read_bytes()
    blocks = json.loads(original)["blocks"]
    assert [(b["bid"], b["page"]) for b in blocks] == [("b001", 1)]
    prep.freeze((PAPER,))
    lock = prep.lock.read_bytes()
    lock_mtime = prep.lock.stat().st_mtime_ns
    original_mtime = prep.output(PAPER).stat().st_mtime_ns
    prep.build((PAPER,))
    prep.freeze((PAPER,))
    assert prep.lock.read_bytes() == lock
    assert prep.lock.stat().st_mtime_ns == lock_mtime
    assert prep.output(PAPER).read_bytes() == original
    assert prep.output(PAPER).stat().st_mtime_ns == original_mtime
    prep.check((PAPER,))


def test_corrupt_frozen_json_is_never_overwritten(prepared_paper: Preparation) -> None:
    prep = prepared_paper
    prep.freeze((PAPER,))
    lock = prep.lock.read_bytes()
    corrupted = prep.output(PAPER).read_bytes().replace(b"b001", b"b002")
    prep.output(PAPER).write_bytes(corrupted)
    for action in (prep.build, prep.freeze, prep.check):
        with pytest.raises(PreparationError, match="frozen paper JSON"):
            action((PAPER,))
    assert prep.output(PAPER).read_bytes() == corrupted
    assert prep.lock.read_bytes() == lock


def test_build_restores_missing_frozen_json(prepared_paper: Preparation) -> None:
    prep = prepared_paper
    prep.freeze((PAPER,))
    lock = prep.lock.read_bytes()
    output = prep.output(PAPER)
    original = output.read_bytes()
    output.unlink()
    for action in (prep.check, prep.freeze):
        with pytest.raises(PreparationError, match="frozen paper JSON"):
            action((PAPER,))
    prep.build((PAPER,))
    assert output.read_bytes() == original
    assert prep.lock.read_bytes() == lock
    prep.check((PAPER,))


@pytest.mark.parametrize("missing", [False, True])
def test_frozen_build_rejects_changed_result(
    prepared_paper: Preparation,
    monkeypatch: pytest.MonkeyPatch,
    missing: bool,
) -> None:
    prep = prepared_paper
    prep.freeze((PAPER,))
    lock = prep.lock.read_bytes()
    output = prep.output(PAPER)
    original = output.read_bytes()
    if missing:
        output.unlink()
    record = pipeline.block_record

    def changed_block(
        number: int, block: pipeline.Block, match: pipeline.PageMatch
    ) -> dict:
        return {
            **record(number, block, match),
            "text": "A valid but different extracted block.",
        }

    monkeypatch.setattr(pipeline, "block_record", changed_block)
    with pytest.raises(
        PreparationError, match="build would change frozen blocks or bid"
    ):
        prep.build((PAPER,))
    assert prep.lock.read_bytes() == lock
    if missing:
        assert not output.exists()
    else:
        assert output.read_bytes() == original


@pytest.mark.parametrize("missing", [False, True])
def test_frozen_build_checks_sources_before_parsing(
    prepared_paper: Preparation,
    monkeypatch: pytest.MonkeyPatch,
    missing: bool,
) -> None:
    prep = prepared_paper
    prep.freeze((PAPER,))
    cached = cached_source(prep.raw, PAPER)
    if missing:
        prep.output(PAPER).unlink()
    changed_hashes = {**cached.hashes, "paper.pdf": "different"}
    changed_source = SourceBundle(cached.path, changed_hashes, cached.metadata)
    monkeypatch.setattr(pipeline, "cached_source", lambda *_: changed_source)
    monkeypatch.setattr(
        pipeline, "parse_latex_paper", lambda *_: pytest.fail("Parsed changed source")
    )
    for action in (prep.build, prep.freeze, prep.check):
        with pytest.raises(PreparationError, match="frozen source checksums changed"):
            action((PAPER,))


def test_operation_lock_is_released(tmp_path: Path) -> None:
    with operation_lock(tmp_path):
        with pytest.raises(PreparationError, match="Another preparation command"):
            with operation_lock(tmp_path):
                pytest.fail("The second lock succeeded")
    with operation_lock(tmp_path):
        pass


def test_download_retries_transient_http_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.prep import sources

    client = ArxivClient()
    attempts = []
    waits = []

    def failed_request(request, *, timeout: int) -> None:
        attempts.append(request.full_url)
        assert timeout == 30
        raise HTTPError(
            request.full_url, 503, "Unavailable", {"Retry-After": "2"}, None
        )

    monkeypatch.setattr(client.opener, "open", failed_request)
    monkeypatch.setattr(sources.time, "sleep", waits.append)
    with pytest.raises(PreparationError, match="503"):
        client.fetch("pdf", PAPER.revision)
    assert attempts == [f"https://arxiv.org/pdf/{PAPER.revision}"] * 3
    assert waits.count(2) == 2
