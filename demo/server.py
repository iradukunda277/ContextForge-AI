"""Minimal stdlib HTTP server for the CF-DEMO #21 3D Cognitive Memory Explorer.

The server exposes the demo operations as a small JSON API and serves the
static explorer shell. It adds no web framework dependency: the accepted
memory stack plus ``relate-db`` is the whole runtime requirement.
"""

from __future__ import annotations

import json
import mimetypes
import queue
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from typing import Any, Callable, Optional

from demo.service import DemoError, DemoNotFound, DemoService


WEB_ROOT = Path(__file__).resolve().parent.parent / "web"

MAX_BODY_BYTES = 256 * 1024


class DemoWorker:
    """Owns the Relate connection on one dedicated thread.

    Relate connections are thread-affine, so every store operation is executed
    on the thread that opened the connection. HTTP handler threads hand work
    over to this worker and wait for the result.
    """

    def __init__(self, service: DemoService) -> None:
        self.service = service
        self._jobs: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._ready = threading.Event()
        self._startup_error = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="cf-demo-store",
                                        daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            raise self._startup_error

    def _run(self) -> None:
        try:
            self.service.connect()
        except BaseException as exc:
            self._startup_error = exc
            return
        finally:
            self._ready.set()
        while True:
            job = self._jobs.get()
            if job is None:
                self._jobs.task_done()
                return
            function, args, kwargs, outcome = job
            try:
                outcome["value"] = function(*args, **kwargs)
            except BaseException as exc:  # forwarded to the calling thread
                outcome["error"] = exc
            finally:
                outcome["done"].set()
                self._jobs.task_done()

    def call(self, function: Callable, *args, **kwargs):
        if self._closed:
            raise DemoError("the memory worker is closed")
        outcome: dict[str, Any] = {"done": threading.Event()}
        self._jobs.put((function, args, kwargs, outcome))
        outcome["done"].wait()
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("value")

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.call(self.service.close)
        finally:
            self._closed = True
            self._jobs.put(None)
            self._thread.join(timeout=5)


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "CF-DEMO-3D/1.0"
    protocol_version = "HTTP/1.1"

    # -- plumbing -----------------------------------------------------------

    @property
    def service(self) -> DemoService:
        return self.server.service  # type: ignore[attr-defined]

    @property
    def worker(self) -> DemoWorker:
        return self.server.worker  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args) -> None:
        if self.server.verbose:  # type: ignore[attr-defined]
            super().log_message(fmt, *args)

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        super().end_headers()

    def _check_origin(self) -> None:
        host = self.headers.get("Host", "")
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}",
                 f"{self.server.server_address[0]}:{port}"}
        if host not in hosts:
            self.close_connection = True
            raise DemoError("unrecognized server host")
        origin = self.headers.get("Origin")
        if (origin is not None and origin != f"http://{host}") or self.headers.get("Sec-Fetch-Site") == "cross-site":
            self.close_connection = True
            raise DemoError("cross-origin requests are not allowed")

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            raise DemoError("transfer encoding is not supported")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self.close_connection = True
            raise DemoError("Content-Length must be a non-negative integer") from None
        if length < 0:
            self.close_connection = True
            raise DemoError("Content-Length must be a non-negative integer")
        if length <= 0:
            return {}
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            # Drain at most one bounded request plus the sentinel byte. Closing
            # with a large unread socket buffer can discard the JSON rejection
            # on Windows. Never allocate or wait for an unbounded declared body.
            self.connection.settimeout(5)
            try:
                self.rfile.read(min(length, MAX_BODY_BYTES + 1))
            except (TimeoutError, OSError):
                pass
            raise DemoError("request body is too large")
        if self.headers.get_content_type() != "application/json":
            self.close_connection = True
            raise DemoError("Content-Type must be application/json")
        raw = self.rfile.read(length)
        def unique_object(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError("duplicate key")
                obj[key] = value
            return obj
        def invalid_constant(value):
            raise ValueError("non-finite number")
        try:
            value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object,
                               parse_constant=invalid_constant)
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise DemoError("request body must be a JSON object") from None
        if not isinstance(value, dict):
            raise DemoError("request body must be a JSON object")
        return value

    @staticmethod
    def _text(body: dict, key: str, default: str = "") -> str:
        value = body.get(key, default)
        if not isinstance(value, str):
            raise DemoError(f"{key} must be a string")
        try:
            value.encode("utf-8", "strict")
        except UnicodeError:
            raise DemoError(f"{key} must contain valid Unicode") from None
        return value

    def _static(self, relative: str) -> None:
        target = (WEB_ROOT / relative).resolve()
        try:
            target.relative_to(WEB_ROOT.resolve())
        except ValueError:
            self._send_json({"error": "invalid path"}, HTTPStatus.NOT_FOUND)
            return
        if not target.is_file():
            self._send_json({"error": "not found", "path": relative}, HTTPStatus.NOT_FOUND)
            return
        content_type, _ = mimetypes.guess_type(str(target))
        if content_type in (None, ""):
            content_type = "application/octet-stream"
        if content_type.startswith("text/") or content_type in (
                "application/javascript", "application/json"):
            content_type += "; charset=utf-8"
        self._send_bytes(target.read_bytes(), content_type)

    # -- routes -------------------------------------------------------------

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        try:
            self._check_origin()
            if path == "/":
                self._static("index.html")
            elif path.startswith("/static/"):
                self._static(path[len("/static/"):])
            elif path == "/api/health":
                self._send_json({"status": "ok",
                                 "seeded": self.worker.call(self.service.is_seeded)})
            elif path in ("/api/state", "/api/graph"):
                self._send_json(self.worker.call(self.service.state))
            elif path == "/api/memory":
                try:
                    query = parse_qs(urlsplit(self.path).query, max_num_fields=16)
                except ValueError:
                    raise DemoError("too many query parameters") from None
                ids = query.get("id", [])
                if len(ids) != 1 or not ids[0] or len(ids[0]) > 1024:
                    raise DemoError("one memory id is required")
                self._send_json(self.worker.call(self.service.get_memory, ids[0]))
            elif path == "/api/activity":
                self._send_json(self.worker.call(self.service.get_activity))
            elif path == "/api/projects":
                self._send_json(self.worker.call(self.service.get_projects))
            elif path == "/api/snapshots":
                self._send_json(self.worker.call(self.service.get_snapshots))
            else:
                self._send_json({"error": "not found", "path": path}, HTTPStatus.NOT_FOUND)
        except DemoNotFound as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except DemoError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # pragma: no cover - defensive boundary
            if self.server.verbose:  # type: ignore[attr-defined]
                traceback.print_exc()
            self._send_json({"error": "internal server error; see server logs"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        try:
            self._check_origin()
            body = self._read_json()
            if path == "/api/seed":
                self._send_json(self.worker.call(self.service.seed))
            elif path == "/api/memory":
                self._send_json(self.worker.call(
                    self.service.create_memory,
                    self._text(body, "text"),
                    task_id=self._text(body, "task_id"),
                    source_entity_id=(self._text(body, "source_entity_id")
                                      if body.get("source_entity_id") else None)))
            elif path == "/api/recall":
                self._send_json(self.worker.call(
                    self.service.recall, self._text(body, "cue"),
                    self._text(body, "goal")))
            elif path == "/api/verify":
                self._send_json(self.worker.call(
                    self.service.verify, self._text(body, "solution_id")))
            else:
                self._send_json({"error": "not found", "path": path}, HTTPStatus.NOT_FOUND)
        except DemoNotFound as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except DemoError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:  # pragma: no cover - defensive boundary
            if self.server.verbose:  # type: ignore[attr-defined]
                traceback.print_exc()
            self._send_json({"error": "internal server error; see server logs"}, HTTPStatus.INTERNAL_SERVER_ERROR)


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, service: DemoService, worker: DemoWorker, *,
                 verbose: bool = False) -> None:
        super().__init__(address, DemoHandler)
        self.service = service
        self.worker = worker
        self.verbose = verbose


def serve(service: DemoService, host: str = "127.0.0.1", port: int = 8765,
          *, verbose: bool = False, ready: Optional[threading.Event] = None) -> DemoServer:
    """Start the demo server and return it; the caller decides when to stop."""

    worker = DemoWorker(service)
    try:
        server = DemoServer((host, port), service, worker, verbose=verbose)
    except BaseException:
        worker.close()
        raise
    server.worker = worker  # type: ignore[attr-defined]
    if ready is not None:
        ready.set()
    return server
