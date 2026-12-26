"""Offline builders for tool-call response bytes, plain and streamed, per wire format."""

import base64
import json
from typing import Any

from tracefork.eventstream import encode_message


def sse(*events: dict[str, Any], tail: bytes = b"") -> bytes:
    lines = [f"event: {e.get('type', 'message')}\ndata: {json.dumps(e)}\n\n" for e in events]
    return "".join(lines).encode() + tail


def frames(*events: dict[str, Any]) -> bytes:
    return b"".join(
        encode_message({":message-type": "event"}, json.dumps(e).encode()) for e in events
    )


def invoke_frames(*events: dict[str, Any]) -> bytes:
    """Bedrock InvokeModel stream: each event is base64 under ``bytes``."""
    return frames(*({"bytes": base64.b64encode(json.dumps(e).encode()).decode()} for e in events))


def anthropic_events(*calls: tuple[str, str], stop: bool = True) -> list[dict[str, Any]]:
    """Events for ``(name, arguments_json)`` calls, deltas split and interleaved."""
    events: list[dict[str, Any]] = [{"type": "message_start", "message": {"content": []}}]
    for i, (name, _) in enumerate(calls):
        block = {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": {}}
        events.append({"type": "content_block_start", "index": i, "content_block": block})
    for half in (0, 1):
        for i, (_, args) in enumerate(calls):
            cut = len(args) // 2
            part = args[:cut] if half == 0 else args[cut:]
            delta = {"type": "input_json_delta", "partial_json": part}
            events.append({"type": "content_block_delta", "index": i, "delta": delta})
    events += [{"type": "content_block_stop", "index": i} for i in range(len(calls))]
    if stop:
        events.append({"type": "message_stop"})
    return events
