"""What a hostile child can write to the protocol pipe. Stdlib only: run as a
script it stands in for the child (no anthropic import, so it starts at once),
and `sandbox_agents.hostile_agent` calls `misbehave` from inside a real one."""

from __future__ import annotations

import json
import os
import signal
import struct
import sys


def _frame(header: bytes, body: bytes = b"") -> bytes:
    return struct.pack(">II", len(header), len(body)) + header + body


def misbehave(mode: str, wfd: int) -> None:
    def send(data: bytes) -> None:
        view = memoryview(data)
        while view:
            view = view[os.write(wfd, view) :]

    def request(**changes) -> bytes:
        header = {
            "kind": "request",
            "method": "POST",
            "url": "https://sandbox.invalid/v1/messages",
            "headers": [],
        }
        return json.dumps({**header, **changes}).encode()

    if mode == "exit3":
        print("last words", flush=True)
        os._exit(3)
    if mode == "exit0":
        os._exit(0)
    if mode == "sigkill":
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == "hang":
        while True:
            pass
    if mode == "output_flood":
        while True:
            os.write(1, b"x" * 65536)
    if mode == "partial":
        send(struct.pack(">II", 100, 0) + b"{")
        os._exit(0)
    if mode == "oversized_header":
        send(struct.pack(">II", 1 << 30, 0))
    if mode == "oversized_body":
        send(struct.pack(">II", 2, 1 << 30) + b"{}")
    frames = {
        "nested": b"[" * 60000,
        "bad_utf8": b"\xff\xfe",
        "wrong_types": b'{"kind":"request","method":1,"url":[],"headers":{}}',
        "extra_key": b'{"kind":"done","served":null,"extra":1}',
        "unknown_kind": b'{"kind":"exec"}',
        "second_ready": b'{"kind":"ready"}',
        "bad_header_value": request(headers=[["accept", "a\r\nx-api-key: b"]]),
        "surrogate_url": request(url="https://sandbox.invalid/v1/messages\ud800"),
        "surrogate_method": request(method="PO\ud800"),
        "forged_draws": b'{"kind":"done","served":5}',
    }
    if mode in frames:
        send(_frame(frames[mode], b"[]" if mode == "forged_draws" else b""))
    if mode == "pickle":
        # A pickle that would create a file if anything ever loaded it.
        payload = b"cposix\nsystem\n(S'touch " + os.environ["TF_SB_OUT"].encode() + b"'\ntR."
        send(_frame(payload, payload))
    if mode == "non_reading":
        body = os.environ["TF_SB_BODY"].encode()
        header = request()
        send(struct.pack(">II", len(header), len(body)) + header + body)
    while True:
        pass


if __name__ == "__main__":
    pipe = int(sys.argv[2])
    os.write(pipe, _frame(b'{"kind":"ready"}'))
    misbehave(os.environ["TF_SB_MODE"], pipe)
