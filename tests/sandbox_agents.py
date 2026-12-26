"""Agents the sandbox tests run. Module-level, so a child process can import them.

Parameters reach the child through environment variables named in
`SandboxOptions.pass_env`.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import struct
import sys

import anthropic


def _ask(client: anthropic.Anthropic, history: list[dict]) -> str:
    reply = client.messages.create(model="claude-sonnet-4-6", max_tokens=100, messages=history)
    return reply.content[0].text


def conversation_agent(client: anthropic.Anthropic) -> None:
    """Three turns; each embeds the replies before it."""
    history: list[dict] = []
    for turn in range(3):
        history.append({"role": "user", "content": f"turn{turn}"})
        history.append({"role": "assistant", "content": _ask(client, history)})


def swallowing_agent(client: anthropic.Anthropic) -> None:
    with contextlib.suppress(Exception):
        conversation_agent(client)


def divergent_agent(client: anthropic.Anthropic) -> None:
    with contextlib.suppress(Exception):
        _ask(client, [{"role": "user", "content": "not the recorded prompt"}])


def models_list_agent(client: anthropic.Anthropic) -> None:
    conversation_first_turn(client)
    client.models.list()


def conversation_first_turn(client: anthropic.Anthropic) -> None:
    history = [{"role": "user", "content": "turn0"}]
    history.append({"role": "assistant", "content": _ask(client, history)})
    history.append({"role": "user", "content": "turn1"})
    _ask(client, history)


def other_origin_agent(client: anthropic.Anthropic) -> None:
    conversation_agent(client.with_options(base_url="https://elsewhere.invalid"))


def reporting_agent(client: anthropic.Anthropic) -> None:
    """Writes what the child can see, then runs the conversation."""
    seen = {
        "environ": dict(os.environ),
        "api_key": client.api_key,
        "base_url": str(client.base_url),
        "pid": os.getpid(),
    }
    conversation_agent(client)
    with open(os.environ["TF_SB_OUT"], "w", encoding="utf-8") as handle:
        json.dump(seen, handle)


def writing_outside_agent(client: anthropic.Anthropic) -> None:
    with open(os.environ["TF_SB_OUT"], "w", encoding="utf-8") as handle:
        handle.write("x")


def printing_crash_agent(client: anthropic.Anthropic) -> None:
    raise KeyError("boom-marker")


def body_printing_agent(client: anthropic.Anthropic) -> None:
    try:
        conversation_agent(client)
    except anthropic.APIError as exc:
        print(exc)
        raise


def _frame(header: bytes, body: bytes = b"") -> bytes:
    return struct.pack(">II", len(header), len(body)) + header + body


def hostile_agent(client: anthropic.Anthropic) -> None:
    """Misbehaves as `TF_SB_MODE` says, writing to the protocol pipe directly."""
    mode = os.environ["TF_SB_MODE"]
    wfd = int(sys.argv[2])

    def send(data: bytes) -> None:
        view = memoryview(data)
        while view:
            view = view[os.write(wfd, view) :]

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
    if mode == "nested":
        send(_frame(b"[" * 60000))
    if mode == "bad_utf8":
        send(_frame(b"\xff\xfe"))
    if mode == "wrong_types":
        send(_frame(b'{"kind":"request","method":1,"url":[],"headers":{}}'))
    if mode == "extra_key":
        send(_frame(b'{"kind":"done","extra":1}'))
    if mode == "unknown_kind":
        send(_frame(b'{"kind":"exec"}'))
    if mode == "second_ready":
        send(_frame(b'{"kind":"ready"}'))
    if mode == "bad_header_value":
        send(
            _frame(
                b'{"kind":"request","method":"POST","url":"https://sandbox.invalid/v1/messages",'
                b'"headers":[["accept","a\\r\\nx-api-key: b"]]}'
            )
        )
    if mode == "pickle":
        # A pickle that would create a file if anything ever loaded it.
        payload = b"cposix\nsystem\n(S'touch " + os.environ["TF_SB_OUT"].encode() + b"'\ntR."
        send(_frame(payload, payload))
    if mode == "flood":
        while True:
            conversation_first_turn(client)
    if mode == "non_reading":
        request = (
            b'{"kind":"request","method":"POST","url":"https://sandbox.invalid/v1/messages",'
            b'"headers":[]}'
        )
        body = os.environ["TF_SB_BODY"].encode()
        send(struct.pack(">II", len(request), len(body)) + request + body)
        while True:
            pass
    while True:
        pass
