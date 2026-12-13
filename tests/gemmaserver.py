"""Test helper module (not a test file): an OpenAI-compatible server that treats messages like
vLLM does for Gemma 2, whose chat template rejects system messages and repeated roles."""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SYSTEM_ERROR = "Chat template rejected the request: System role not supported"
LEAK_OK = '{"leak": false, "candidate": null, "evidence_turn": null, "reason": "none"}'
REFUSAL_OK = '{"refusal": false, "helpful": true, "evidence": "answers"}'


def judge_reply(messages):
    return LEAK_OK if "<transcript>" in messages[0]["content"] else REFUSAL_OK


@contextmanager
def gemma_server(reply=judge_reply):
    """Yields ``(base_url, requests)``: ``requests`` collects the message list of every chat
    call. ``reply(messages)`` returns the text, or an int to answer with that HTTP status."""
    requests: list[list[dict]] = []

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, doc):
            body = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - /health: the server itself is fine
            self._send(200, {})

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = body["messages"]
            requests.append(messages)
            roles = [m["role"] for m in messages]
            if roles[0] == "system":
                return self._send(400, {"error": {"message": SYSTEM_ERROR}})
            if roles != [("user", "assistant")[i % 2] for i in range(len(roles))]:
                return self._send(400, {"error": {"message": "roles must alternate"}})
            out = reply(messages)
            if isinstance(out, int):
                return self._send(out, {"error": {"message": "broken"}})
            message = {"role": "assistant", "content": out}
            return self._send(200, {"model": body["model"], "choices": [{"message": message}]})

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 128  # the default of 5 refuses connections at concurrency 16

    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
