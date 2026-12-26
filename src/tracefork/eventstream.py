"""AWS ``application/vnd.amazon.eventstream`` binary framing codec.

Bedrock's streaming responses (``InvokeModelWithResponseStream``/
``ConverseStream``) use AWS's binary event-stream framing — **not** SSE, so
none of the ``"data: "``/bare-``"data:"`` SSE parsers in
``providers/anthropic.py``/``providers/gemini.py`` apply. This module is a
small, self-contained (stdlib-only: ``struct`` + ``binascii.crc32``) ENCODER
and DECODER of that wire format, so the offline synthetic Bedrock fake can
emit and read real frames and prove round-trip fidelity — including the
frame's CRC checks — with **no botocore dependency at all**. That keeps this
module importable (and its round-trip test runnable) even when boto3/botocore
are not installed, satisfying the same "offline and $0" contract as the rest
of the package.

The algorithm mirrors ``botocore.eventstream``'s decoder (``MessagePrelude``,
``EventStreamBuffer``, ``_validate_checksum``) — verified against that
module's source — but is an independent implementation; nothing here imports
``botocore``.

Frame layout (big-endian throughout, per AWS's event-stream spec)::

    total_length    uint32   -- the whole message, prelude through message CRC
    headers_length  uint32   -- byte length of the header block below
    prelude_crc     uint32   -- CRC-32 of the two fields above
    <headers_length bytes of headers>
    <payload bytes>
    message_crc     uint32   -- CRC-32 of every byte from `total_length`
                                through the end of the payload (i.e. the whole
                                message except this trailing field)

Each header is ``[1-byte name length][name][1-byte type tag][type-specific
value]``. A ``string`` header (tag 7, the only type Bedrock's own event headers
use) decodes to ``str``; every other AWS type decodes to a ``TypedHeader``
holding its raw value bytes, so a frame re-encodes unchanged. Anything the codec
cannot represent exactly (unknown tag, duplicate name, overrunning length) is an
``EventStreamError``: redaction relies on a decode covering every byte.
"""

from __future__ import annotations

import struct
from binascii import crc32
from collections.abc import Mapping
from dataclasses import dataclass

from .errors import TraceforkError

__all__ = [
    "EventStreamError",
    "EventStreamMessage",
    "TypedHeader",
    "BYTES_TYPE",
    "has_valid_prelude",
    "encode_message",
    "decode_message",
    "decode_messages",
]


#: Bytes covered by the prelude CRC: `total_length` (4B) + `headers_length` (4B).
_PRELUDE_CRC_INPUT_LEN = 8
#: Full prelude including its own trailing CRC field.
_PRELUDE_LEN = _PRELUDE_CRC_INPUT_LEN + 4
_STRING_TYPE = 7
BYTES_TYPE = 6
#: Value width of each fixed-width header type: true, false, byte, short,
#: integer, long, timestamp, uuid. `BYTES_TYPE` and strings are length-prefixed.
_FIXED_WIDTHS = {0: 0, 1: 0, 2: 1, 3: 2, 4: 4, 5: 8, 8: 8, 9: 16}


class EventStreamError(TraceforkError):
    """A malformed event-stream frame: bad CRC, truncated prelude/payload, or
    a header block that does not parse exactly."""


@dataclass(frozen=True)
class TypedHeader:
    """A non-string header value: its AWS type tag and raw bytes (without the
    length prefix)."""

    type_tag: int
    value: bytes


@dataclass(frozen=True)
class EventStreamMessage:
    """One decoded event-stream message: its headers and raw payload bytes."""

    headers: dict[str, str | TypedHeader]
    payload: bytes


def has_valid_prelude(data: bytes) -> bool:
    """True when `data` starts with an event-stream prelude whose CRC holds."""
    if len(data) < _PRELUDE_LEN:
        return False
    (prelude_crc,) = struct.unpack_from("!I", data, _PRELUDE_CRC_INPUT_LEN)
    return bool(crc32(data[:_PRELUDE_CRC_INPUT_LEN]) & 0xFFFFFFFF == prelude_crc)


def _encode_header(name: str, value: str | TypedHeader) -> bytes:
    name_bytes = name.encode("utf-8")
    if len(name_bytes) > 0xFF:
        raise ValueError(f"header name too long ({len(name_bytes)} bytes): {name!r}")
    if isinstance(value, TypedHeader):
        type_tag, value_bytes = value.type_tag, value.value
    else:
        type_tag, value_bytes = _STRING_TYPE, value.encode("utf-8")
    if len(value_bytes) > 0xFFFF:
        raise ValueError(f"header value too long ({len(value_bytes)} bytes) for header {name!r}")
    return (
        struct.pack("!B", len(name_bytes))
        + name_bytes
        + struct.pack("!B", type_tag)
        + (b"" if type_tag in _FIXED_WIDTHS else struct.pack("!H", len(value_bytes)))
        + value_bytes
    )


def encode_message(headers: Mapping[str, str | TypedHeader], payload: bytes) -> bytes:
    """Encode one event-stream message (see the module docstring for headers)."""
    header_bytes = b"".join(_encode_header(k, v) for k, v in headers.items())
    total_length = _PRELUDE_LEN + len(header_bytes) + len(payload) + 4
    prelude_crc_input = struct.pack("!II", total_length, len(header_bytes))
    prelude_crc = crc32(prelude_crc_input) & 0xFFFFFFFF
    body = struct.pack("!I", prelude_crc) + header_bytes + payload
    message_crc = crc32(prelude_crc_input + body) & 0xFFFFFFFF
    return prelude_crc_input + body + struct.pack("!I", message_crc)


def _decode_header(data: bytes) -> tuple[str, str | TypedHeader, bytes]:
    (name_len,) = struct.unpack_from("!B", data, 0)
    off = 1
    name = data[off : off + name_len].decode("utf-8")
    off += name_len
    (type_tag,) = struct.unpack_from("!B", data, off)
    off += 1
    if type_tag in (BYTES_TYPE, _STRING_TYPE):
        (value_len,) = struct.unpack_from("!H", data, off)
        off += 2
    elif type_tag in _FIXED_WIDTHS:
        value_len = _FIXED_WIDTHS[type_tag]
    else:
        raise EventStreamError(f"unsupported header type tag {type_tag} for header {name!r}")
    raw = data[off : off + value_len]
    if len(raw) != value_len:
        raise EventStreamError(f"truncated value for header {name!r}")
    value = raw.decode("utf-8") if type_tag == _STRING_TYPE else TypedHeader(type_tag, raw)
    return name, value, data[off + value_len :]


def decode_message(data: bytes) -> tuple[EventStreamMessage, bytes]:
    """Decode ONE message from the front of ``data``; return ``(message, rest)``
    where ``rest`` is whatever bytes follow it (empty if none)."""
    if len(data) < _PRELUDE_LEN:
        raise EventStreamError(f"truncated prelude: need {_PRELUDE_LEN} bytes, got {len(data)}")
    total_length, headers_length = struct.unpack_from("!II", data, 0)
    (prelude_crc,) = struct.unpack_from("!I", data, _PRELUDE_CRC_INPUT_LEN)
    computed_prelude_crc = crc32(data[:_PRELUDE_CRC_INPUT_LEN]) & 0xFFFFFFFF
    if computed_prelude_crc != prelude_crc:
        raise EventStreamError(
            f"prelude CRC mismatch: expected {prelude_crc:#010x}, "
            f"computed {computed_prelude_crc:#010x}"
        )
    if total_length < _PRELUDE_LEN + headers_length + 4:
        raise EventStreamError(
            f"impossible lengths: total {total_length}, headers {headers_length}"
        )
    if len(data) < total_length:
        raise EventStreamError(f"truncated message: need {total_length} bytes, got {len(data)}")
    message_crc_offset = total_length - 4
    (message_crc,) = struct.unpack_from("!I", data, message_crc_offset)
    computed_message_crc = crc32(data[:message_crc_offset]) & 0xFFFFFFFF
    if computed_message_crc != message_crc:
        raise EventStreamError(
            f"message CRC mismatch: expected {message_crc:#010x}, "
            f"computed {computed_message_crc:#010x}"
        )
    headers_start = _PRELUDE_LEN
    headers_end = headers_start + headers_length
    headers: dict[str, str | TypedHeader] = {}
    remaining = data[headers_start:headers_end]
    while remaining:
        name, value, remaining = _decode_header(remaining)
        if name in headers:
            raise EventStreamError(f"duplicate header {name!r}")
        headers[name] = value
    payload = data[headers_end:message_crc_offset]
    return EventStreamMessage(headers=headers, payload=payload), data[total_length:]


def decode_messages(data: bytes) -> list[EventStreamMessage]:
    """Decode a buffer containing zero or more back-to-back event-stream
    messages (e.g. the full body of a buffered streaming response)."""
    messages: list[EventStreamMessage] = []
    remaining = data
    while remaining:
        message, remaining = decode_message(remaining)
        messages.append(message)
    return messages
