"""Serve the local mathematical-writing editor."""

from __future__ import annotations

import argparse
import json
import signal
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import urlsplit

from .manuscript_review import Reviewer
from .polish_model import LocalEditor
from .polish_suggestions import suggest_from_candidates
from .review_evidence import search_literature, worked_example


MAX_CHARACTERS = 4000
REVIEW_LIMITS = {"text": 24000, "bibliography": 8000, "query": 240}
# JSON may encode one supplementary character as two six-byte escape sequences.
MAX_BODY_BYTES = 12 * MAX_CHARACTERS + 2048
MAX_REVIEW_BODY_BYTES = 12 * sum(REVIEW_LIMITS.values()) + 2048
POST_LIMITS = {
    "/api/suggest": MAX_BODY_BYTES,
    "/api/review": MAX_REVIEW_BODY_BYTES,
    "/api/review/settings": 65536,
}
ASSETS = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/review": ("review.html", "text/html"),
    "/review.js": ("review.js", "text/javascript"),
    "/styles.css": ("styles.css", "text/css"),
}


class PolishServer(ThreadingHTTPServer):
    def __init__(self, port: int, editor: LocalEditor, reviewer: Reviewer | None = None):
        super().__init__(("127.0.0.1", port), PolishHandler)
        self.editor = editor
        self.generation_lock = threading.Lock()
        self.reviewer = reviewer if reviewer is not None else Reviewer()
        self.review_lock = threading.Lock()


class PolishHandler(BaseHTTPRequestHandler):
    server: PolishServer

    def _send(self, status: int, content: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; connect-src 'self'; img-src 'self' data:; "
            "frame-ancestors 'none'; form-action 'none'; base-uri 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _is_local_request(self) -> bool:
        port = self.server.server_port
        hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
        if port == 80:
            hosts.update({"localhost", "127.0.0.1"})
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        if host in hosts and (origin is None or origin == f"http://{host}"):
            return True
        self._json(HTTPStatus.FORBIDDEN, {"error": "Open the editor at its local address."})
        return False

    def do_GET(self) -> None:
        if not self._is_local_request():
            return
        path = urlsplit(self.path).path
        if path == "/api/status":
            self._json(HTTPStatus.OK, self.server.editor.status())
            return
        if path == "/api/review/status":
            self._json(HTTPStatus.OK, self.server.reviewer.status())
            return
        if path == "/api/review/example":
            self._json(HTTPStatus.OK, worked_example())
            return
        if path not in ASSETS:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})
            return
        name, content_type = ASSETS[path]
        asset = files("mathwriting_rl").joinpath("polish_ui", name)
        self._send(HTTPStatus.OK, asset.read_bytes(), content_type)

    def do_POST(self) -> None:
        if not self._is_local_request():
            return
        path = urlsplit(self.path).path
        if path not in POST_LIMITS:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Unknown request."})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Send a JSON object."})
            return
        try:
            size = int(self.headers.get("Content-Length", ""))
            if size < 0:
                raise ValueError
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Missing or invalid request length."})
            return
        if size > POST_LIMITS[path]:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "The request is too large."})
            return
        try:
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError
        except (ValueError, RecursionError):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Send a valid JSON object."})
            return
        if path == "/api/review/settings":
            self._save_review_settings(data)
            return
        try:
            text = data.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError
            text.encode("utf-8")  # Reject isolated surrogate code points in escaped JSON.
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Enter a passage."})
            return
        if path == "/api/review":
            self._review(data)
            return
        if len(text) > MAX_CHARACTERS:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {
                "error": f"Use up to {MAX_CHARACTERS:,} characters per passage."
            })
            return
        if not self.server.generation_lock.acquire(blocking=False):
            self._json(HTTPStatus.CONFLICT, {
                "error": "The editor is working on another passage. Try again when it finishes."
            })
            return
        try:
            candidates = self.server.editor.generate(text)
            result = suggest_from_candidates(text, candidates)
            self._json(HTTPStatus.OK, result)
        except ValueError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except RuntimeError as exc:
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        finally:
            self.server.generation_lock.release()

    def _save_review_settings(self, data: dict) -> None:
        if not self.server.review_lock.acquire(blocking=False):
            self._json(HTTPStatus.CONFLICT, {"error": "Save the settings after the current review finishes."})
            return
        try:
            base_url = data.get("base_url", "")
            reviewer = self.server.reviewer.with_settings(
                model=data.get("model"),
                base_url="https://api.openai.com/v1" if base_url == "" else base_url,
                api_key=data.get("api_key", ""),
            )
            self.server.reviewer = reviewer
            self._json(HTTPStatus.OK, reviewer.status())
        except ValueError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        finally:
            self.server.review_lock.release()

    def _review(self, data: dict) -> None:
        for field, limit in REVIEW_LIMITS.items():
            value = data.get(field, "")
            try:
                if not isinstance(value, str):
                    raise ValueError
                value.encode("utf-8")
            except ValueError:
                self._json(HTTPStatus.BAD_REQUEST, {"error": f"Use plain text for {field}."})
                return
            if len(value) > limit:
                self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {
                    "error": f"Use up to {limit:,} characters for {field}."
                })
                return
        if not self.server.review_lock.acquire(blocking=False):
            self._json(HTTPStatus.CONFLICT, {"error": "A manuscript review is already running."})
            return
        try:
            reviewer = self.server.reviewer
            status = reviewer.status()
            if "target" in data and data["target"] != {
                "model": status["model"], "base_url": status.get("base_url")
            }:
                self._json(HTTPStatus.CONFLICT, {"error": "The review model changed. Refresh model settings before running this review."})
                return
            if not status["ready"]:
                self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": status["detail"]})
                return
            query = data.get("query", "").strip()
            sources = []
            warning = None
            if query:
                try:
                    sources = search_literature(query)
                    if not sources:
                        warning = "No Crossref records matched these search terms. Try a title or author."
                except RuntimeError:
                    warning = "Crossref was unavailable. The review covers reasoning and simplifications."
            report = reviewer.review(data["text"], data.get("bibliography", ""), sources)
            self._json(HTTPStatus.OK, {
                **report, "model": status["model"], "query": query, "source_count": len(sources),
                "literature_warning": warning,
            })
        except ValueError as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except RuntimeError as exc:
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
        finally:
            self.server.review_lock.release()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="local web port (default 8765)")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    editor = LocalEditor()
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with PolishServer(args.port, editor) as server:
            print(f"Open the writing editor at http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        parser.exit(1, f"Could not start the writing editor: {exc}\n")
    finally:
        editor.close()
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
