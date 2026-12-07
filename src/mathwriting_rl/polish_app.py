"""Serve the local mathematical-writing editor."""

from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from .chatgpt_auth import ChatGPTAuth
from .chatgpt_review import ChatGPTReviewer
from .manuscript_review import Reviewer
from .paper_input import PAPER_CHUNK_CHARACTERS, PAPER_MAX_BYTES, extract_paper
from .polish_model import LocalEditor
from .polish_suggestions import suggest_from_candidates
from .review_evidence import search_literature, worked_example


MAX_CHARACTERS = 4000
REVIEW_LIMITS = {"text": 24000, "bibliography": 8000, "query": 240}
SECTION_LIMITS = {**REVIEW_LIMITS, "text": PAPER_CHUNK_CHARACTERS, "document_context": 4000}
# JSON may encode one supplementary character as two six-byte escape sequences.
MAX_BODY_BYTES = 12 * MAX_CHARACTERS + 2048
MAX_REVIEW_BODY_BYTES = 12 * sum(REVIEW_LIMITS.values()) + 2048
POST_LIMITS = {
    "/api/suggest": MAX_BODY_BYTES,
    "/api/review": MAX_REVIEW_BODY_BYTES,
    "/api/review/paper": PAPER_MAX_BYTES,
    "/api/review/paper/section": 12 * sum(SECTION_LIMITS.values()) + 4096,
    "/api/review/settings": 65536,
    "/api/review/mode": 4096,
    "/api/chatgpt/connect": 4096,
    "/api/chatgpt/disconnect": 4096,
}
ASSETS = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/review": ("review.html", "text/html"),
    "/review.js": ("review.js", "text/javascript"),
    "/chatgpt-mark.svg": ("chatgpt-mark.svg", "image/svg+xml"),
    "/styles.css": ("styles.css", "text/css"),
}


class PolishServer(ThreadingHTTPServer):
    def __init__(self, port: int, editor: LocalEditor, reviewer: Reviewer | None = None,
                 chatgpt: ChatGPTAuth | None = None):
        super().__init__(("127.0.0.1", port), PolishHandler)
        self.editor = editor
        self.generation_lock = threading.Lock()
        self.reviewer = reviewer if reviewer is not None else Reviewer()
        self.review_lock = threading.Lock()
        self.paper_import_lock = threading.Lock()
        self._paper_search: tuple[str, float, list[dict]] | None = None
        self.chatgpt = chatgpt if chatgpt is not None else ChatGPTAuth()
        self.plan_reviewer = ChatGPTReviewer(self.chatgpt)
        self.plan_models: set[str] = set()
        self.select_connection("api_key")

    def select_connection(self, mode: str, model: str = "") -> None:
        self.selection = (mode, model)
        # A different API key or account can use the exact same host and model.
        # Give each selection its own identifier, including after a server restart.
        self.connection_revision = uuid4().hex

    def polish_connection(self) -> dict:
        revision = self.connection_revision
        mode, model = self.selection
        if mode == "chatgpt":
            account = self.chatgpt.status()
            ready = bool(model and account["connected"] and not account["connecting"])
            host = "api.openai.com"
            detail = "" if ready else "Connect ChatGPT and choose an available model in model settings."
        else:
            status = self.reviewer.status()
            model, host = status.get("model", ""), status.get("host", "")
            ready = status["ready"]
            detail = "" if ready else status["detail"]
        return {"mode": mode, "model": model, "host": host, "ready": ready, "detail": detail,
                "target": {"revision": revision} if ready else None}

    def review_status(self) -> dict:
        revision = self.connection_revision
        mode, model = self.selection
        return {**self.reviewer.status(), "mode": mode, "plan_model": model,
                "connection_revision": revision}

    def paper_sources(self, query: str) -> list[dict]:
        # Consecutive sections use the same Crossref results. Cache only search
        # terms and public records; the uploaded paper stays in the browser.
        cached = self._paper_search
        if cached and cached[0] == query and time.monotonic() < cached[1]:
            return cached[2]
        sources = search_literature(query)
        self._paper_search = (query, time.monotonic() + 600, sources)
        return sources

    def plan_status(self) -> dict:
        mode, model = self.selection
        return {**self.chatgpt.status(), "mode": mode, "model": model}

    def server_close(self) -> None:
        try:
            if hasattr(self, "chatgpt"):
                self.chatgpt.close()
        finally:
            super().server_close()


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
        if path == "/api/polish/connection":
            self._json(HTTPStatus.OK, self.server.polish_connection())
            return
        if path == "/api/review/status":
            self._json(HTTPStatus.OK, self.server.review_status())
            return
        if path == "/api/chatgpt/status":
            self._json(HTTPStatus.OK, self.server.plan_status())
            return
        if path == "/api/chatgpt/models":
            self._json(*self._plan_action(path, {}))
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
        is_file = path == "/api/review/paper"
        expected_type = "application/octet-stream" if is_file else "application/json"
        if self.headers.get_content_type() != expected_type:
            message = "Upload the paper as a file." if is_file else "Send a JSON object."
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": message})
            return
        try:
            size = int(self.headers.get("Content-Length", ""))
            if size < 0:
                raise ValueError
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Missing or invalid request length."})
            return
        if size > POST_LIMITS[path]:
            message = f"Choose a paper up to {PAPER_MAX_BYTES // 2**20} MiB." if is_file else "The request is too large."
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": message})
            return
        if is_file:
            self._json(*self._import_paper(size))
            return
        try:
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError
        except (ValueError, RecursionError):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Send a valid JSON object."})
            return
        if path == "/api/review/settings":
            self._json(*self._save_review_settings(data))
            return
        if path in ("/api/review/mode", "/api/chatgpt/connect", "/api/chatgpt/disconnect"):
            self._json(*self._plan_action(path, data))
            return
        try:
            text = data.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError
            text.encode("utf-8")  # Reject isolated surrogate code points in escaped JSON.
        except ValueError:
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Enter a passage."})
            return
        if path in ("/api/review", "/api/review/paper/section"):
            self._json(*self._review(data, paper=path.endswith("/section")))
            return
        if len(text) > MAX_CHARACTERS:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {
                "error": f"Use up to {MAX_CHARACTERS:,} characters per passage."
            })
            return
        self._json(*self._suggest(text, data))

    def _import_paper(self, size: int) -> tuple[HTTPStatus, dict]:
        if not self.server.paper_import_lock.acquire(blocking=False):
            return HTTPStatus.CONFLICT, {"error": "Another paper is being imported. Try again shortly."}
        try:
            filename = unquote(self.headers.get("X-Paper-Name", ""), errors="strict")
            content = self.rfile.read(size)
            if len(content) != size:
                raise ValueError("The upload was interrupted. Choose the file again.")
            return HTTPStatus.OK, extract_paper(filename, content)
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except RuntimeError as exc:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)}
        finally:
            self.server.paper_import_lock.release()

    def _suggest(self, text: str, data: dict) -> tuple[HTTPStatus, dict]:
        source = data.get("source", "local")
        if source not in ("local", "cloud") or (source == "local" and "target" in data):
            return HTTPStatus.BAD_REQUEST, {"error": "Choose a polishing model and try again."}
        server = self.server
        lock = server.review_lock if source == "cloud" else server.generation_lock
        if not lock.acquire(blocking=False):
            return HTTPStatus.CONFLICT, {
                "error": "The selected model is busy. Try again when the current request finishes."
            }
        try:
            if source == "cloud":
                connection = server.polish_connection()
                if not connection["ready"]:
                    return HTTPStatus.SERVICE_UNAVAILABLE, {"error": connection["detail"]}
                if data.get("target") != connection["target"]:
                    return HTTPStatus.CONFLICT, {
                        "error": "The model connection changed. Refresh the connection before requesting edits."
                    }
                if connection["mode"] == "chatgpt":
                    candidates = server.plan_reviewer.polish(connection["model"], text)
                else:
                    candidates = server.reviewer.polish(text)
            else:
                candidates = server.editor.generate(text)
            return HTTPStatus.OK, suggest_from_candidates(text, candidates)
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except RuntimeError as exc:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)}
        finally:
            lock.release()

    def _save_review_settings(self, data: dict) -> tuple[HTTPStatus, dict]:
        if not self.server.review_lock.acquire(blocking=False):
            return HTTPStatus.CONFLICT, {"error": "Save the settings after the current model request finishes."}
        try:
            base_url = data.get("base_url", "")
            reviewer = self.server.reviewer.with_settings(
                model=data.get("model"),
                base_url="https://api.openai.com/v1" if base_url == "" else base_url,
                api_key=data.get("api_key", ""),
            )
            self.server.reviewer = reviewer
            self.server.select_connection("api_key")
            return HTTPStatus.OK, self.server.review_status()
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        finally:
            self.server.review_lock.release()

    def _plan_action(self, path: str, data: dict) -> tuple[HTTPStatus, dict]:
        server = self.server
        if not server.review_lock.acquire(blocking=False):
            return HTTPStatus.CONFLICT, {"error": "A model request or account change is in progress. Try again shortly."}
        try:
            if path == "/api/chatgpt/connect":
                new_account = data.get("new_account", False)
                if not isinstance(new_account, bool):
                    raise ValueError("Invalid account selection.")
                result = server.chatgpt.start(client_id="new") if new_account else server.chatgpt.start()
                server.select_connection("chatgpt")
                server.plan_models.clear()
            elif path == "/api/chatgpt/disconnect":
                server.chatgpt.sign_out()
                server.plan_models.clear()
                server.select_connection(server.selection[0])
                result = server.plan_status()
            elif path == "/api/chatgpt/models":
                account = server.chatgpt.status()
                if not account["connected"] or account["connecting"]:
                    raise ValueError("Connect ChatGPT and allow plan usage to see available models.")
                catalog = server.plan_reviewer.catalog()
                models = [entry["slug"] for entry in catalog]
                server.plan_models = set(models)
                result = {"models": models, "catalog": catalog}
            else:
                mode, model = data.get("mode"), data.get("model")
                if mode == "api_key":
                    server.select_connection("api_key")
                elif mode == "chatgpt":
                    account = server.chatgpt.status()
                    if not account["connected"] or account["connecting"]:
                        raise ValueError("Connect ChatGPT and allow plan usage first.")
                    if not isinstance(model, str) or model not in server.plan_models:
                        raise ValueError("Choose a model from your ChatGPT plan’s available models.")
                    server.select_connection("chatgpt", model)
                else:
                    raise ValueError("Choose ChatGPT plan or API key for this review.")
                result = server.plan_status()
            return HTTPStatus.OK, result
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except RuntimeError as exc:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)}
        finally:
            server.review_lock.release()

    def _review(self, data: dict, *, paper: bool = False) -> tuple[HTTPStatus, dict]:
        limits = SECTION_LIMITS if paper else REVIEW_LIMITS
        for field, limit in limits.items():
            value = data.get(field, "")
            try:
                if not isinstance(value, str):
                    raise ValueError
                value.encode("utf-8")
            except ValueError:
                return HTTPStatus.BAD_REQUEST, {"error": f"Use plain text for {field}."}
            if len(value) > limit:
                return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {
                    "error": f"Use up to {limit:,} characters for {field}."
                }
        if not self.server.review_lock.acquire(blocking=False):
            return HTTPStatus.CONFLICT, {"error": "The model connection is busy. Try again shortly."}
        try:
            if paper and data.get("connection_revision") != self.server.connection_revision:
                return HTTPStatus.CONFLICT, {"error": "The model connection changed. Start a new paper review with the selected model."}
            mode, model = self.server.selection
            if mode == "chatgpt":
                status = self.server.chatgpt.status()
                expected = {"mode": mode, "model": model}
                ready = status["connected"] and not status["connecting"] and bool(model)
                detail = "Connect your ChatGPT plan and select a model before reviewing."
            else:
                status = self.server.reviewer.status()
                model = status.get("model")
                expected = {"model": model, "base_url": status.get("base_url")}
                ready, detail = status["ready"], status["detail"]
            if (paper or "target" in data or mode == "chatgpt") and data.get("target") != expected:
                return HTTPStatus.CONFLICT, {"error": "The review model changed. Refresh model settings before running this review."}
            if not ready:
                return HTTPStatus.SERVICE_UNAVAILABLE, {"error": detail}
            query = data.get("query", "").strip()
            sources = []
            warning = None
            if query:
                try:
                    sources = self.server.paper_sources(query) if paper else search_literature(query)
                    if not sources:
                        warning = "No Crossref records matched these search terms. Try a title or author."
                except RuntimeError:
                    warning = "Crossref was unavailable. The review covers reasoning and simplifications."
            args = (data["text"], data.get("bibliography", ""), sources)
            context = {"document_context": data.get("document_context", "")} if paper else {}
            if mode == "chatgpt":
                report = self.server.plan_reviewer.review(model, *args, **context)
            else:
                report = self.server.reviewer.review(*args, **context)
            return HTTPStatus.OK, {
                **report, "model": model, "mode": mode, "query": query, "source_count": len(sources),
                "literature_warning": warning,
            }
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except RuntimeError as exc:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)}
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
