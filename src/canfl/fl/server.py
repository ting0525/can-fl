"""The coordinator behind HTTP, with the standard library only (docs/interfaces.md, section 5).

    POST /heartbeat  JSON -> the state          GET /models/{version}  npz
    POST /updates    npz  -> accepted or not    GET /packs/{id}        npz
    POST /alerts     JSON                       GET /state             JSON, for monitors

There is no login and no encryption: it is for an experiment inside a closed network. An error
that is not the caller's fault (a full disk, a model that cannot be read) breaks the run: see
``Server.failure``. A line that is cut while an update arrives gets no answer, so the car sends it
again.
"""

import contextlib
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from canfl.types import MAX_BYTES


def find_file(coordinator, packs: dict[str, Path], path: str) -> Path | None:
    """A published model or a knowledge pack, and nothing else of the server's disk."""
    kind, _, name = path.strip("/").partition("/")
    if kind == "models" and name.isdigit() and int(name) <= coordinator.version:
        return coordinator.store.model_path(int(name))
    return packs.get(name) if kind == "packs" else None


def read_message(body: bytes) -> dict | None:
    """A JSON object that names a car, or None."""
    try:
        message = json.loads(body)
    except ValueError:
        return None
    return message if isinstance(message, dict) and isinstance(message.get("car"), str) else None


class Server:
    def __init__(self, coordinator, packs=None, host="127.0.0.1", port=0, tick_s=0.2):
        self.coordinator, self.packs, self.tick_s = coordinator, packs or {}, tick_s
        self.http = ThreadingHTTPServer((host, port), self._handler())
        self.http.daemon_threads = True
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self.http.serve_forever, daemon=True),
            threading.Thread(target=self._watch, daemon=True),
        ]

    @property
    def failure(self) -> Exception | None:
        return self.coordinator.broken

    @property
    def url(self):
        host, port = self.http.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self):
        for thread in self._threads:
            thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self.http.shutdown()
        self.http.server_close()
        self._threads[1].join()

    def _watch(self):
        """Close a round at its deadline even if no car is talking."""
        while not self._stop.wait(self.tick_s):
            try:
                self.coordinator.tick()
            except Exception as error:
                self.coordinator.fail(error)
                return

    def _handler(self):
        coordinator, packs = self.coordinator, self.packs

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 60

            def log_message(self, *_):
                pass  # the event log has everything

            def _send(self, code, body, kind):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _hang_up(self):
                """A cut line: the caller gets no answer at all."""
                self.close_connection = True
                with contextlib.suppress(OSError):  # the other side was faster
                    self.connection.shutdown(socket.SHUT_RDWR)

            def _json(self, value, code=200):
                self._send(code, json.dumps(value).encode(), "application/json")

            def _call(self, function, *args):
                """Answer with what the function gives; None when the line is cut or it failed."""
                try:
                    return function(*args)
                except ConnectionError:
                    self._hang_up()
                except Exception as error:
                    coordinator.fail(error)
                    self._json({"error": "the server failed"}, 500)

            def do_GET(self):
                if self.path == "/state":
                    state = self._call(coordinator.peek)
                    return None if state is None else self._json(state)
                file = self._call(find_file, coordinator, packs, self.path)
                if file is None:
                    return None if coordinator.broken else self._json({"error": "not found"}, 404)
                body = self._call(file.read_bytes)
                if body is not None:
                    self._send(200, body, "application/octet-stream")

            def do_POST(self):
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 < size <= MAX_BYTES:
                    self.close_connection = True
                    return self._json({"error": "bad size"}, 413)
                try:
                    body = self.rfile.read(size)
                except OSError:
                    body = b""
                if len(body) < size:
                    return self._hang_up()
                call = {"/heartbeat": coordinator.heartbeat, "/alerts": coordinator.alert}
                if self.path == "/updates":
                    call, message = coordinator.upload, body
                elif self.path in call:
                    call, message = call[self.path], read_message(body)
                    if message is None:
                        return self._json({"error": "bad message"}, 400)
                else:
                    return self._json({"error": "not found"}, 404)
                answer = self._call(call, message)
                if answer is not None:
                    self._json(answer)

        return Handler
