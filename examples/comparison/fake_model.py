"""Scripted Messages-API stand-in on loopback (stdlib only). Counts calls."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def reply_text(body):
    history = json.dumps(body["messages"])
    last = body["messages"][-1]["content"]
    if last.startswith("Step 1"):
        return "Order 1042 was delivered 45 days ago."
    if last.startswith("Step 2"):
        return "The refund window is 30 days."
    return "REFUND APPROVED" if "window is 90 days" in history else "REFUND DENIED"


def message(text, number):
    return {
        "id": f"msg_{number:04d}",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 8},
    }


class FakeModel:
    def __enter__(self):
        outer = self
        self.calls = 0

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.calls += 1
                data = json.dumps(message(reply_text(body), outer.calls)).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
