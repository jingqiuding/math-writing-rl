"""Run the paper-editing LoRA locally with a persistent llama.cpp process."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from .datasets import editor_prompt
from .protection import ProtectionError, protect_latex, restore_latex


CONTEXT = 4096
BASE_FILE = "OLMo-2-1124-7B-Instruct.Q8_0.gguf"
ADAPTER_FILE = "tcs-sft-broad-v1.f32.gguf"


class LocalEditor:
    """Call generate serially. The app owns this instance and calls close on exit."""

    def __init__(self, *, server=None, base=None, adapter=None, threads=4):
        root = Path.home() / ".cache/math-writing-rl"
        cache = root / "olmo-2-1124-instruct-470b1fba"
        server = (server or os.getenv("POLISH_LLAMA_SERVER") or shutil.which("llama-server")
                  or root / "llama-b12776/llama-server")
        self.server = Path(server).expanduser().resolve()
        self.base = Path(base or os.getenv("POLISH_BASE_GGUF") or cache / BASE_FILE).expanduser().resolve()
        self.adapter = Path(adapter or os.getenv("POLISH_ADAPTER_GGUF") or cache / ADAPTER_FILE).expanduser().resolve()
        if not isinstance(threads, int) or threads <= 0:
            raise ValueError("threads must be a positive integer")
        self.threads = threads
        self._process = None
        self._url = None
        self._startup_log = None
        self._last_start_error = ""
        # Local manuscripts must stay on loopback even if HTTP_PROXY is configured.
        self._http = build_opener(ProxyHandler({}))

    def status(self) -> dict:
        missing = []
        if not self.server.is_file() or not os.access(self.server, os.X_OK):
            missing.append("llama-server (set POLISH_LLAMA_SERVER)")
        if not self.base.is_file():
            missing.append("OLMo base GGUF (set POLISH_BASE_GGUF)")
        if not self.adapter.is_file():
            missing.append("editor LoRA GGUF (set POLISH_ADAPTER_GGUF)")
        loaded = self._process is not None and self._process.poll() is None
        if missing:
            detail = "Missing " + ", ".join(missing) + "."
        elif loaded:
            detail = "Local model process is running."
        elif self._last_start_error:
            detail = f"Last startup failed. {self._last_start_error}"
        else:
            detail = "Local weights are available. The model loads on first use."
        return {
            "model": "OLMo 2 7B Instruct", "adapter": self.adapter.name,
            "ready": not missing, "detail": detail,
        }

    def _request(self, path, data=None, *, timeout=240):
        payload = None if data is None else json.dumps(data).encode("utf-8")
        request = Request(self._url + path, data=payload, headers={"Content-Type": "application/json"})
        with self._http.open(request, timeout=timeout) as response:
            return json.load(response)

    def _start(self):
        if self._process is not None and self._process.poll() is None:
            return
        status = self.status()
        if not status["ready"]:
            raise RuntimeError(status["detail"])
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self._url = f"http://127.0.0.1:{port}"
        self.close()
        self._last_start_error = ""
        self._startup_log = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen([
                str(self.server), "-m", str(self.base), "--lora", str(self.adapter),
                "--host", "127.0.0.1", "--port", str(port), "-ngl", "0", "-np", "1",
                "-t", str(self.threads), "-tb", str(self.threads), "-c", str(CONTEXT),
                "--no-context-shift", "--no-warmup", "--log-verbosity", "1",
            ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=self._startup_log)
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if self._process.poll() is not None:
                    end = self._startup_log.seek(0, os.SEEK_END)
                    self._startup_log.seek(max(0, end - 1200))
                    diagnostic = self._startup_log.read().decode(errors="replace").strip()
                    raise RuntimeError("llama-server exited while loading. " +
                                       (diagnostic or "Check the GGUF files and available RAM."))
                try:
                    if self._request("/health", timeout=2).get("status") == "ok":
                        break
                except (URLError, OSError):
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("The local model took too long to load.")
            adapters = self._request("/lora-adapters", timeout=5)
            if (len(adapters) != 1 or adapters[0].get("id") != 0
                    or adapters[0].get("scale") != 1 or adapters[0].get("path") != str(self.adapter)):
                raise RuntimeError("The local model did not activate the requested editing adapter.")
        except BaseException as exc:
            self._last_start_error = str(exc)
            self.close()
            raise

    def close(self):
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._process = None
        if self._startup_log is not None:
            self._startup_log.close()
            self._startup_log = None

    def generate(self, text: str) -> list[str]:
        """Generate a complete candidate with the source's protected LaTeX restored."""
        protected = protect_latex(text)
        prompt = editor_prompt(protected.masked, protected.mapping_text())
        # Single-user turn from the pinned OLMo SFT tokenizer's chat_template.jinja.
        rendered = f"<|endoftext|><|user|>\n{prompt}\n<|assistant|>\n"
        try:
            self._start()
            ids = self._request("/tokenize", {
                "content": rendered, "add_special": False, "parse_special": True,
            })["tokens"]
            source_tokens = self._request("/tokenize", {
                "content": protected.masked, "add_special": False,
            })["tokens"]
            budget = min(CONTEXT - len(ids), max(80, 48 + 2 * len(source_tokens)))
            if budget < max(40, len(source_tokens)):
                raise ValueError("This passage is too long for a complete edit. Try a shorter excerpt.")
            for temperature in (0.65, 0.8):
                reply = self._request("/completion", {
                    "prompt": ids, "n_predict": budget, "temperature": temperature,
                    "top_k": 50, "repeat_penalty": 1.0, "cache_prompt": True,
                    "lora": [{"id": 0, "scale": 1.0}],
                }, timeout=max(240, 30 + budget))
                if reply.get("truncated") or reply.get("stop_type") == "limit":
                    raise RuntimeError("The model reached its token limit. Try a shorter passage.")
                if reply.get("stop_type") != "eos":
                    raise RuntimeError("The model did not finish the edit. Please retry.")
                candidate = reply["content"].strip()
                if not candidate or candidate in {"NEEDS_REVIEW", protected.masked.strip()}:
                    continue
                try:
                    return [restore_latex(candidate, protected.spans)]
                except ProtectionError:
                    continue
            return []
        except HTTPError as exc:
            raise RuntimeError(f"The local model returned HTTP {exc.code}. Please retry.") from exc
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"The local model could not complete the edit ({exc}).") from exc
