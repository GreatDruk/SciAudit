"""Open a local browser workspace for annotation or merge completed exports."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src.annotation import AnnotationSession, json_data, merge_annotations  # noqa: E402
from src.paper_loader import PaperLoader  # noqa: E402
from src.validation import DataValidationError, read_records  # noqa: E402

DEFAULT_INPUTS = Path("data/submission/inputs.jsonl")
HTML = Path(__file__).with_name("annotation.html")
TRANSLATIONS = Path(__file__).with_name("annotation_claims_ru.json")
LIMIT = 1024 * 1024


class AnnotationServer(ThreadingHTTPServer):
    def __init__(self, port: int, session: AnnotationSession) -> None:
        self.session = session
        self.pdf_lock = Lock()
        super().__init__(("127.0.0.1", port), AnnotationHandler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.host}"


class AnnotationHandler(BaseHTTPRequestHandler):
    server: AnnotationServer

    def log_message(self, format: str, *args: object) -> None:
        # Requests contain local annotator IDs and should not become logs.
        return

    def _respond(
        self,
        data: bytes,
        mime: str,
        status: HTTPStatus = HTTPStatus.OK,
        *,
        download: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if mime.startswith("text/html"):
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "script-src 'self' 'unsafe-inline'; frame-src 'self' blob:; "
                "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
        if download:
            self.send_header(
                "Content-Disposition", f'attachment; filename="{download}"'
            )
        self.end_headers()
        self.wfile.write(data)

    def _json(self, data: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._respond(json_data(data), "application/json; charset=utf-8", status)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def _pdf(self, route: str, data: dict[str, str]) -> None:
        path = self.server.session.pdfs.get(data["paper_id"])
        if path is None or not path.is_file():
            self._error(HTTPStatus.NOT_FOUND, "local PDF not available")
            return
        if route == "/pdf":
            self._respond(path.read_bytes(), "application/pdf")
            return
        with self.server.pdf_lock, pymupdf.open(path) as document:
            if route == "/api/pdf":
                pages = [
                    {"width": round(page.rect.width), "height": round(page.rect.height)}
                    for page in document
                ]
                self._json({"pages": pages})
                return
            position = int(data["number"]) - 1
            if not 0 <= position < len(document):
                self._error(HTTPStatus.NOT_FOUND, "PDF page not found")
                return
            raster = document[position].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5))
            self._respond(raster.tobytes("png"), "image/png")

    def do_GET(self) -> None:
        if self.headers.get("Host") != self.server.host:
            self._error(HTTPStatus.FORBIDDEN, "unexpected host")
            return
        url = urlsplit(self.path)
        data = {key: values[0] for key, values in parse_qs(url.query).items()}
        session = self.server.session
        try:
            if url.path == "/":
                self._respond(HTML.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/catalog":
                self._json(session.catalog())
            elif url.path == "/api/blocks":
                self._json(session.blocks(data["paper_id"]))
            elif url.path == "/api/state":
                self._json(
                    session.state(data["annotator"], data["mode"], data["instance_id"])
                )
            elif url.path == "/api/export":
                annotator, mode = data["annotator"], data["mode"]
                content = session.export(annotator, mode)
                self._respond(
                    content,
                    "application/x-ndjson; charset=utf-8",
                    download=f"{annotator}-{mode}.jsonl",
                )
            elif url.path in {"/pdf", "/api/pdf", "/pdf/page"}:
                self._pdf(url.path, data)
            else:
                self._error(HTTPStatus.NOT_FOUND, "unknown route")
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))

    def do_POST(self) -> None:
        if self.headers.get("Host") != self.server.host or (
            self.headers.get("Origin") != self.server.origin
        ):
            self._error(
                HTTPStatus.FORBIDDEN, "expected the local annotation page origin"
            )
            return
        if self.path not in {"/api/draft", "/api/finish"}:
            self._error(HTTPStatus.NOT_FOUND, "unknown route")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < length <= LIMIT
                or self.headers.get_content_type() != "application/json"
            ):
                raise DataValidationError("expected a small JSON request")
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if (
                not isinstance(data, dict)
                or not isinstance(data.get("form"), dict)
                or any(
                    not isinstance(data.get(key), str)
                    for key in ("annotator", "mode", "instance_id")
                )
            ):
                raise DataValidationError("invalid annotation request")
            self.server.session.save(
                data["annotator"],
                data["mode"],
                data["instance_id"],
                data["form"],
                finish=self.path == "/api/finish",
            )
            self._json({"saved": True})
        except (ValueError, OSError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument(
        "--records-dir", type=Path, help="Directory of workflow input files"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    commands = parser.add_subparsers(dest="command")
    merge = commands.add_parser(
        "merge", help="Merge completed per-person JSONL exports"
    )
    merge.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    merge.add_argument("--kind", choices=("annotation", "review"), default="annotation")
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    loader = PaperLoader(ROOT)
    try:
        if args.command == "merge":
            count = merge_annotations(
                loader, args.inputs, args.kind, args.files, args.output
            )
            print(f"Merged {count} records into {args.output}")
            return 0
        (translations,) = read_records(TRANSLATIONS, jsonl=False)
        session = AnnotationSession(
            loader,
            args.inputs,
            args.records_dir or args.inputs.parent,
            ROOT / "data/.annotation",
            translations.data,
        )
        with AnnotationServer(args.port, session) as server:
            print(f"SciAudit Annotation Tool: {server.origin}/", flush=True)
            if not args.no_browser:
                webbrowser.open(server.origin + "/")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except (DataValidationError, OSError, OverflowError) as exc:
        print(f"Annotation Tool: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
