"""Opt-in secret/PII redaction on record.

``transport.py`` tees raw request+response bytes into the tape; recording real
production traffic means those bytes can carry API keys, bearer tokens, and
user PII. Redaction here is:

* **opt-in** — nothing in this module runs unless a `Redactor` is built and
  passed to `Recorder`/`AsyncRecorder` (default: `redactor=None`, unchanged
  behavior);
* **metadata-always** — a `Redactor` built via `safe_defaults()` always runs
  header/secret-env-value scrubbing (there is no knob to keep a live secret on
  a tape; a bare `Redactor()` has no filters or extra headers until you add
  them, and header redaction only has an effect when the wrapped matcher's
  canonical form captures headers);
* **content-opt-in** — message CONTENT redaction is a separate, explicit
  layer: `safe_defaults()` alone never touches content or sets the forensic
  flag; only reaching for `with_content_redaction()` turns it on. Once opted
  in, its default posture mirrors the OpenTelemetry GenAI semantic-convention
  env var `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` and its older spelling
  `..._CAPTURE_MESSAGE_CONTENT` (default: content is *not* captured, i.e. it is
  redacted) — set one, or pass `capture_message_content=True`, to keep full
  content instead;
* **bit-exactness-aware.** Header/secret-env redaction runs *inside* the
  matcher seam (`RedactingMatcher`, wired via `Redactor.matcher()`): the exact
  same deterministic transform is applied to the bytes that get stored *and*
  to the bytes re-derived at replay time for fingerprinting, so
  ``stored_fingerprint(stored_request(R)) == live_fingerprint(R)`` continues
  to hold and replay verifies cleanly — see `matcher.py`. A tape records that a
  redactor was used, never its rules (they can name secrets), so replaying it
  means supplying the same redactor again. Request URLs are scrubbed by the same
  `request_filters` (`Redactor.apply_url`). Redacting
  agent-visible RESPONSE CONTENT, by contrast, changes what the agent
  *reads back* on replay (and weakens the request-side divergence check, since
  genuinely different redacted prompts can collapse to the same placeholder),
  so any tape built with content redaction on is marked
  ``Tape.content_redacted = True`` — forensic-only, not a guaranteed
  bit-exact-replayable artifact. See the README's Redaction section.

A redacting capture also leaves `provenance["redacted"]` on the tape (never part
of `Tape.digest()`), and derived tapes inherit it, so fork and click-to-fork
refuse to assume a redactor. `shows_redaction` is the fallback for tapes written
before that marker existed.

**Limits.** Filters see one stored body at a time. A secret split across several
streaming delta events (SSE or AWS event stream) is not contiguous in any of
them and is stored; so is a secret in an encoding no filter knows. A tape written
before the marker, where nothing happened to be replaced, cannot be told apart
from an unredacted one.

Redactor callback contract: ``(bytes) -> bytes | None``. A callback may return
the bytes unchanged, a mutated copy, or ``None``. ``None`` means "this value
should not survive onto the tape"; it is replaced with the fixed ``REDACTED``
placeholder rather than removed, so a redacted exchange is always a
well-formed, same-shaped record — dropping the exchange itself would shift
every later index and break index-addressed replay/fork/blame.
"""

from __future__ import annotations

import base64
import json
import os
import re
import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import httpx2

from .eventstream import (
    BYTES_TYPE,
    EventStreamError,
    TypedHeader,
    decode_messages,
    encode_message,
    has_valid_prelude,
)
from .matcher import IDENTITY_MATCHER, RequestMatcher
from .tape import Tape, bare_url, sha256_hex

__all__ = [
    "RedactorFn",
    "REDACTED",
    "REDACTED_STR",
    "DEFAULT_SECRET_ENV_VARS",
    "DEFAULT_REDACTED_HEADERS",
    "regex_redactor",
    "secret_value_redactor",
    "content_redactor",
    "RedactingMatcher",
    "Redactor",
    "safe_defaults",
    "with_content_redaction",
    "capture_redactor",
    "stored_url",
    "stored_response",
    "mark_capture",
    "mark_derived",
    "shows_redaction",
    "REDACTION_PROVENANCE_KEY",
]


RedactorFn = Callable[[bytes], bytes | None]

REDACTED = b"REDACTED"
REDACTED_STR = "REDACTED"

#: `Tape.provenance` key set to "true" on any tape a redactor wrote to.
REDACTION_PROVENANCE_KEY = "redacted"

_EVENTSTREAM_CONTENT_TYPE = "application/vnd.amazon.eventstream"

# Safe-default secret env vars scrubbed wherever their literal value appears in
# recorded bytes (request or response). Extend via `secret_env_vars=` on
# `safe_defaults()`.
DEFAULT_SECRET_ENV_VARS: frozenset[str] = frozenset({"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"})

# Header names (case-insensitive) always redacted once a `Redactor` is active.
# Only takes effect when the wrapped matcher's canonical form actually captures
# headers (e.g. a `CanonicalizingMatcher` configured with `match_headers=`) —
# the identity matcher never stores headers at all, so this is a no-op there.
DEFAULT_REDACTED_HEADERS: frozenset[str] = frozenset({"authorization", "x-api-key"})

#: Percent-decoding rounds `Redactor.apply_url` tries before it gives up on a
#: URL part and replaces it.
_MAX_URL_DECODES = 5

# Known-safe informational anthropic-* headers (not secrets) exempted from the
# blanket "anthropic-*" auth-header rule below.
_ANTHROPIC_SAFE_HEADERS: frozenset[str] = frozenset({"anthropic-version", "anthropic-beta"})

_OTEL_CAPTURE_MESSAGE_CONTENT_ENV = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
_TRUTHY = {"1", "true", "yes", "on"}

#: The GenAI conventions' current name for the variable above, and its values
#: that opt in to content capture (anything else means no content).
_OTEL_CAPTURE_CONTENT_ENV = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT"
_CAPTURE_MODES = {"span_only", "event_only", "span_and_event"}


# ── generic filter factories (user-supplied regex/callable) ─────────────────


def regex_redactor(pattern: str | re.Pattern[bytes], replacement: bytes = REDACTED) -> RedactorFn:
    """Build a redactor that replaces every regex match with `replacement`."""
    compiled = pattern if isinstance(pattern, re.Pattern) else re.compile(pattern.encode())

    def _redact(data: bytes) -> bytes:
        return compiled.sub(replacement, data)

    return _redact


def secret_value_redactor(env_var_names: Iterable[str], *, min_length: int = 8) -> RedactorFn:
    """Scrub literal occurrences of the named env vars' *current* values.

    Values are read once, at construction time — not per call — so the same
    redactor keeps scrubbing the identical literal bytes deterministically
    across record and replay (a value that rotated between the two would
    simply no longer match, which is fine: this redactor's job is hiding a
    known secret, not detecting drift). Values shorter than `min_length` are
    skipped — short strings are too likely to false-positive against ordinary
    content. Longest-first so overlapping secrets scrub cleanly. The JSON-escaped
    spellings are scrubbed too: in a JSON body a quote or backslash in a secret
    does not appear literally.
    """
    values = [
        value
        for name in env_var_names
        if (value := os.environ.get(name)) and len(value) >= min_length
    ]
    secrets = sorted(
        {
            form.encode()
            for value in values
            for form in (
                value,
                json.dumps(value)[1:-1],
                json.dumps(value, ensure_ascii=False)[1:-1],
            )
        },
        key=len,
        reverse=True,
    )

    def _redact(data: bytes) -> bytes:
        for secret in secrets:
            data = data.replace(secret, REDACTED)
        return data

    return _redact


# ── message-content redaction (opt-in, forensic-only) ────────────────────────


def _redact_content_blocks(blocks: object) -> None:
    """Recursively blank natural-language text in an Anthropic content shape
    (a list of typed blocks) in place. Preserves block `type` and other
    structural keys so the JSON shape stays valid and inspectable."""
    if not isinstance(blocks, list):
        return
    for block in blocks:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in ("text", "thinking") and "text" in block:
            block["text"] = REDACTED_STR
        elif btype == "tool_use" and "input" in block:
            block["input"] = {"_redacted": True}
        elif btype == "tool_result" and "content" in block:
            if isinstance(block["content"], str):
                block["content"] = REDACTED_STR
            else:
                _redact_content_blocks(block["content"])


def _redact_message_content(obj: dict[str, Any]) -> None:
    """Blank `system` / `messages[].content` (request shape) and top-level
    `content` (response shape) in an Anthropic Messages-API JSON body, in
    place."""
    system = obj.get("system")
    if isinstance(system, str):
        obj["system"] = REDACTED_STR
    elif isinstance(system, list):
        _redact_content_blocks(system)
    for message in obj.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = REDACTED_STR
        elif isinstance(content, list):
            _redact_content_blocks(content)
    top_content = obj.get("content")
    if isinstance(top_content, list):
        _redact_content_blocks(top_content)


def content_redactor() -> RedactorFn:
    """Redact Anthropic message CONTENT — request `system`/`messages[].content`
    and response `content[]` — in place, keeping the surrounding JSON shape
    intact. Falls back to the whole-body `REDACTED` placeholder for bodies
    that aren't a single JSON object (e.g. streaming SSE framing): content
    redaction is already forensic-only, so losing fine structure there is an
    accepted, documented limitation rather than a fragile partial parse.
    """

    def _redact(data: bytes) -> bytes:
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            return REDACTED
        if not isinstance(obj, dict):
            return REDACTED
        _redact_message_content(obj)
        return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()

    return _redact


# ── header redaction (metadata-always, replay-safe via the matcher seam) ────


def _is_redacted_header(name: str, extra: frozenset[str]) -> bool:
    lower = name.lower()
    if lower in extra or lower in DEFAULT_REDACTED_HEADERS:
        return True
    return lower.startswith("anthropic-") and lower not in _ANTHROPIC_SAFE_HEADERS


def _redact_canonical_headers(data: bytes, extra_headers: frozenset[str]) -> bytes:
    """If `data` is a `CanonicalizingMatcher`-style canonical JSON blob with a
    top-level `headers` object, replace the value of any sensitive header
    (auth headers, plus any `anthropic-*` header not on the known-safe
    informational allowlist) with the fixed placeholder. A no-op for any other
    JSON shape — in particular the identity matcher's raw request body, which
    never has a `headers` key, so the default (no `match_headers`) path is
    untouched.
    """
    try:
        obj = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        return data
    if not isinstance(obj, dict):
        return data
    headers = obj.get("headers")
    if not isinstance(headers, dict):
        return data
    changed = False
    for key in list(headers):
        if isinstance(headers[key], str) and _is_redacted_header(key, extra_headers):
            headers[key] = REDACTED_STR
            changed = True
    if not changed:
        return data
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


class RedactingMatcher:
    """`RequestMatcher` wrapper that redacts a request *before* it is stored
    or fingerprinted, so record and replay hash the identical redacted form —
    the seam that keeps redaction bit-exact-replayable (module docstring).

    Wraps an inner matcher (default: the identity matcher, or any
    `CanonicalizingMatcher` preset) and layers the owning `Redactor`'s header
    redaction and `request_filters` on top of whatever bytes the inner matcher
    decided to store. Because `live_fingerprint` recomputes that exact same
    transform from the live request, `stored_fingerprint(stored_request(R)) ==
    live_fingerprint(R)` holds for any deterministic filter pipeline.
    """

    def __init__(self, inner: RequestMatcher, redactor: Redactor, name: str = "redacted") -> None:
        self._inner = inner
        self._redactor = redactor
        self.name = name

    @property
    def redactor(self) -> Redactor:
        return self._redactor

    @property
    def inner(self) -> RequestMatcher:
        return self._inner

    def _transform(self, request: httpx2.Request) -> bytes:
        data = self._inner.stored_request(request)
        data = _redact_canonical_headers(data, self._redactor.redact_headers)
        for fn in self._redactor.request_filters:
            result = fn(data)
            data = REDACTED if result is None else result
        return data

    def stored_request(self, request: httpx2.Request) -> bytes:
        return self._transform(request)

    def live_fingerprint(self, request: httpx2.Request) -> str:
        return sha256_hex(self._transform(request))

    def stored_fingerprint(self, stored: bytes) -> str:
        return sha256_hex(stored)


@dataclass(frozen=True)
class Redactor:
    """Ordered, opt-in redaction pipeline passed to `Recorder`/`AsyncRecorder`.

    * `request_filters` / `response_filters` — ordered `RedactorFn` callbacks
      applied to the bytes about to be stored (request side: after the
      wrapped matcher's own `stored_request()`; response side: the raw
      response body). Build your own with `regex_redactor()` /
      `secret_value_redactor()`, or use a plain function.
    * `redact_headers` — extra header names (beyond the metadata-always
      defaults in `DEFAULT_REDACTED_HEADERS` and the `anthropic-*` auth-header
      rule) to scrub wherever the wrapped matcher's canonical form captures
      headers.
    * `content_redacted` — set by `with_content_redaction()`; copied onto
      `Tape.content_redacted` by `Recorder`/`AsyncRecorder` to mark the tape
      forensic-only.

    Construct via `safe_defaults()` (metadata only, fully replayable) and
    optionally layer `with_content_redaction()` on top (opt-in, forensic-only).
    """

    request_filters: tuple[RedactorFn, ...] = ()
    response_filters: tuple[RedactorFn, ...] = ()
    redact_headers: frozenset[str] = frozenset()
    content_redacted: bool = False

    def matcher(self, inner: RequestMatcher | None = None) -> RequestMatcher:
        """Wrap `inner` (default: identity) so its stored/fingerprinted bytes
        are redacted identically on both sides of the record/replay boundary."""
        return RedactingMatcher(inner or IDENTITY_MATCHER, self)

    def apply_response(self, resp_body: bytes, content_type: str = "") -> bytes:
        """Run `response_filters` over a response body about to be stored.

        A binary AWS event stream (Bedrock streaming), recognised by its content
        type or its prelude, is filtered frame by frame, including the base64
        `bytes` field that carries the model's JSON, and re-framed so it still
        decodes. One that does not decode completely is stored as `REDACTED`:
        the plain byte filter cannot see inside its frames. A content-redacting
        `Redactor` replaces the whole stream, as `content_redactor` does SSE."""
        is_stream = bool(resp_body) and (
            _EVENTSTREAM_CONTENT_TYPE in content_type.lower() or has_valid_prelude(resp_body)
        )
        if not (is_stream and self.response_filters):
            return self._filter_response(resp_body)
        if self.content_redacted:
            return REDACTED
        try:
            messages = decode_messages(resp_body)
            frames = [
                encode_message(
                    {k: self._filter_header(v) for k, v in m.headers.items()},
                    self._filter_event(m.payload),
                )
                for m in messages
            ]
            stored = decode_messages(b"".join(frames))
        except (EventStreamError, struct.error, UnicodeDecodeError, ValueError):
            return REDACTED
        clean = all(
            (m.headers, m.payload) == (n.headers, n.payload)
            for m, n in zip(messages, stored, strict=True)
        )
        return resp_body if clean else b"".join(frames)

    def _filter_response(self, data: bytes) -> bytes:
        for fn in self.response_filters:
            result = fn(data)
            data = REDACTED if result is None else result
        return data

    def _filter_header(self, value: str | TypedHeader) -> str | TypedHeader:
        if isinstance(value, str):
            return self._filter_response(value.encode()).decode("utf-8", "replace")
        if value.type_tag == BYTES_TYPE:
            return TypedHeader(BYTES_TYPE, self._filter_response(value.value))
        return value

    def _filter_event(self, payload: bytes) -> bytes:
        """One event-stream payload: the model's base64 JSON first, then the
        payload itself. A `bytes` field that is not base64 cannot be inspected,
        so the payload is replaced."""
        try:
            obj = json.loads(payload)
            encoded = obj["bytes"]
        except (ValueError, KeyError, TypeError):
            return self._filter_response(payload)
        try:
            inner = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError):
            return REDACTED
        scrubbed = self._filter_response(inner)
        if scrubbed != inner:
            obj["bytes"] = base64.b64encode(scrubbed).decode()
            payload = json.dumps(obj, separators=(",", ":")).encode()
        return self._filter_response(payload)

    def apply_url(self, url: str) -> str:
        """The form of a request URL that may be stored: `request_filters` run
        over it, then userinfo, query and fragment are dropped (`bare_url`).

        The URL goes through the filters wrapped in a JSON object because
        `content_redactor` replaces any other input outright, which would lose
        the model id that Gemini/Bedrock carry in the path. A filter that leaves
        no readable `url` behind yields `REDACTED`.

        A percent-encoded secret does not match its literal value, so each path
        segment (and the host) is also checked decoded, and only the part that
        holds a secret is rewritten: model detection reads the other segments.
        The whole URL is then checked for a secret that spans segments."""
        parts = urlsplit(bare_url(self._filter_url(url)))
        netloc = self._scrub_encoded(parts.netloc, safe=":[]")
        path = "/".join(self._scrub_encoded(seg, safe=":") for seg in parts.path.split("/"))
        out = urlunsplit((parts.scheme, netloc, path, "", ""))
        return bare_url(self._scrub_encoded(out, safe="/:[]"))

    def _scrub_encoded(self, text: str, *, safe: str) -> str:
        """`text` unchanged if no round of percent-decoding shows the filters
        anything to remove, else the filtered round re-quoted. `REDACTED` if it
        is still encoded after `_MAX_URL_DECODES` rounds."""
        current = text
        for _ in range(_MAX_URL_DECODES):
            decoded = unquote(current)
            if decoded == current:
                return text
            current = decoded
            filtered = self._filter_url(current)
            if filtered != current:
                return quote(filtered, safe=safe)
        return text if unquote(current) == current else REDACTED_STR

    def _filter_url(self, url: str) -> str:
        data = self.apply_request(json.dumps({"url": url}, ensure_ascii=False).encode())
        try:
            obj = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            return REDACTED_STR
        value = obj.get("url") if isinstance(obj, dict) else None
        return value if isinstance(value, str) else REDACTED_STR

    def apply_request(self, req_body: bytes) -> bytes:
        """Run `request_filters` over a raw request body about to be stored — the
        symmetric counterpart to `apply_response`. The LLM (httpx2) path folds
        request redaction into the matcher seam (`RedactingMatcher`); the tool
        seam (`tools.py`) has no httpx2 request/matcher, so it applies request
        redaction directly through this method to both the stored frame and the
        replay-time frame, keeping the divergence fingerprint consistent. A third
        seam applies it the same way: `nondet.py`'s `get_env`/`read_file` draws
        can pull a secret straight out of the live environment/filesystem,
        bypassing the HTTP request/response bytes entirely — `recorder.py` wires
        `RecordingNondet(redact_fn=redactor.apply_request)` so that channel is
        never a hole in "there is no knob to keep a live secret on a tape"
        either. `nondet.py` deliberately stays a zero-internal-import leaf
        module and takes a plain `Callable`, not a `Redactor`, for this."""
        data = req_body
        for fn in self.request_filters:
            result = fn(data)
            data = REDACTED if result is None else result
        return data


def capture_redactor(
    matcher: RequestMatcher | None, redactor: Redactor | None = None
) -> Redactor | None:
    """The redactor a capture seam applies: every one in play (`redactor` and
    those inside `matcher`, nested ones included) merged, innermost first.
    `None` when there is none."""
    found: list[Redactor] = []
    for r in reversed(_redactors(matcher, redactor)):
        if r not in found:
            found.append(r)
    if len(found) < 2:
        return found[0] if found else None
    return Redactor(
        request_filters=tuple(fn for r in found for fn in r.request_filters),
        response_filters=tuple(fn for r in found for fn in r.response_filters),
        redact_headers=frozenset().union(*(r.redact_headers for r in found)),
        content_redacted=any(r.content_redacted for r in found),
    )


def _redactors(matcher: RequestMatcher | None, redactor: Redactor | None) -> list[Redactor]:
    """Every redactor that touches a capture, including nested matcher ones."""
    found = [redactor] if redactor else []
    while isinstance(matcher, RedactingMatcher):
        found.append(matcher.redactor)
        matcher = matcher.inner
    return found


def mark_capture(tape: Tape, matcher: RequestMatcher, redactor: Redactor | None = None) -> None:
    """Record on `tape` how the capture about to be appended was made. Call
    before appending: a non-identity matcher's name is only claimed for a tape's
    first exchange, so appending to an older nameless tape leaves it nameless
    (and so still covered by `shows_redaction`)."""
    redactors = _redactors(matcher, redactor)
    if redactors:
        tape.provenance[REDACTION_PROVENANCE_KEY] = "true"
        tape.content_redacted |= any(r.content_redacted for r in redactors)
    if isinstance(matcher, RedactingMatcher):
        tape.provenance["matcher_name"] = matcher.name
    elif not tape.exchanges and matcher.name != IDENTITY_MATCHER.name:
        tape.provenance.setdefault("matcher_name", matcher.name)


def shows_redaction(tape: Tape) -> bool:
    """True when `tape` was written with a redactor. A tape that predates the
    marker (no `matcher_name` either) is judged by evidence: the placeholder
    in anything it stored."""
    if (
        tape.content_redacted
        or REDACTION_PROVENANCE_KEY in tape.provenance
        or tape.provenance.get("matcher_name") == "redacted"
    ):
        return True
    if "matcher_name" in tape.provenance:
        return False
    return (
        any(REDACTED in blob for pair in tape.exchanges for blob in pair)
        or any(REDACTED in blob for pair in tape.tool_exchanges for blob in pair)
        or any(REDACTED_STR in text for text in (*tape.request_urls, *(v for _, v in tape.draws)))
    )


def mark_derived(target: Tape, source: Tape, matcher: RequestMatcher | None = None) -> None:
    """Carry `source`'s redaction and matcher markers onto a tape derived from it
    (a fork delta, an eval case), plus those of a redacting `matcher` that will
    write to it."""
    if "matcher_name" in source.provenance:
        target.provenance["matcher_name"] = source.provenance["matcher_name"]
    if shows_redaction(source):
        target.provenance[REDACTION_PROVENANCE_KEY] = "true"
    target.content_redacted |= source.content_redacted
    if isinstance(matcher, RedactingMatcher):
        mark_capture(target, matcher)


def stored_response(
    tape: Tape,
    body: bytes,
    matcher: RequestMatcher,
    redactor: Redactor | None = None,
    *,
    content_type: str = "",
) -> bytes:
    """The response body a capture seam may put on `tape`; also marks the tape
    (`mark_capture`)."""
    mark_capture(tape, matcher, redactor)
    redactor = capture_redactor(matcher, redactor)
    return redactor.apply_response(body, content_type) if redactor else body


def stored_url(url: str, matcher: RequestMatcher, redactor: Redactor | None = None) -> str:
    """The URL a capture seam may put on a tape: scrubbed by the capture
    redactor, and always without userinfo, query or fragment."""
    redactor = capture_redactor(matcher, redactor)
    return redactor.apply_url(url) if redactor else bare_url(url)


def safe_defaults(*, secret_env_vars: Iterable[str] = DEFAULT_SECRET_ENV_VARS) -> Redactor:
    """Metadata-only safe defaults: auth headers + known secret env values.

    Never touches message content. A tape recorded with only this `Redactor`
    stays fully bit-exact-replayable — header/secret-env redaction runs
    through the matcher seam, so record and replay still hash identically.
    """
    scrub = secret_value_redactor(secret_env_vars)
    return Redactor(
        request_filters=(scrub,),
        response_filters=(scrub,),
        redact_headers=DEFAULT_REDACTED_HEADERS,
    )


def _resolve_capture_message_content(explicit: bool | None) -> bool:
    if explicit is not None:
        return explicit
    # Empty counts as unset. Every variable that is set must ask for capture, so
    # on a disagreement the content is redacted.
    votes = [
        value.strip().lower() in capturing
        for name, capturing in (
            (_OTEL_CAPTURE_CONTENT_ENV, _CAPTURE_MODES),
            (_OTEL_CAPTURE_MESSAGE_CONTENT_ENV, _TRUTHY),
        )
        if (value := os.environ.get(name, "")).strip()
    ]
    # Mirrors OTEL's own default: capture is off, so content gets redacted.
    # Reaching for `with_content_redaction()` at all is the opt-in step —
    # `safe_defaults()` alone never redacts content or sets this flag.
    return bool(votes) and all(votes)


def with_content_redaction(
    base: Redactor | None = None,
    *,
    capture_message_content: bool | None = None,
) -> Redactor:
    """Layer opt-in message-CONTENT redaction on top of `base` (default:
    `safe_defaults()`).

    Mirrors the OpenTelemetry GenAI convention. Pass
    `capture_message_content=True`, or set
    `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` to `SPAN_ONLY`, `EVENT_ONLY`
    or `SPAN_AND_EVENT` (or the older
    `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` truthy) to keep full
    content — this call then returns `base` unchanged, and the tape is *not*
    marked forensic-only. If both are set, both must ask for content.

    Otherwise (the default), message content is replaced with `REDACTED`
    placeholders and the returned `Redactor` sets `content_redacted=True`;
    `Recorder`/`AsyncRecorder` copy that onto `Tape.content_redacted` —
    forensic-only, not a guaranteed bit-exact replay artifact (see the README's
    Redaction section).
    """
    base = base if base is not None else safe_defaults()
    if _resolve_capture_message_content(capture_message_content):
        return base
    scrub_content = content_redactor()
    return Redactor(
        request_filters=(*base.request_filters, scrub_content),
        response_filters=(*base.response_filters, scrub_content),
        redact_headers=base.redact_headers,
        content_redacted=True,
    )
