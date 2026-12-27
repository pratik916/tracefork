"""Redaction tests (`redact.py`).

Four guarantees are load-bearing here:

1. The **default (no redactor) path is byte-for-byte unchanged** — passing no
   `redactor` to `Recorder`/`AsyncRecorder`/the transports records exactly as
   before this seam existed.
2. **Header + secret-env redaction is metadata-always and replay-safe**: it
   runs inside the matcher seam, so record and replay hash the identical
   redacted form and replay still verifies even when the live secret rotates.
3. **Message-content redaction is a separate, opt-in layer** that marks the
   tape `content_redacted` (forensic-only) — mirroring
   `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`.
4. **Placeholder substitution is deterministic** — exact bytes, never a
   length/hash comparison that could hide nondeterminism.

Offline, zero API keys.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sqlite3
from urllib.parse import quote

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from tests.fakes import ScriptedFakeLLM, make_text_response
from tracefork.bedrock_transport import BedrockTransport
from tracefork.checkpoint import CheckpointWriter, recover_checkpoint
from tracefork.eventstream import decode_messages, encode_message
from tracefork.fork import BranchSpec, ForkEngine
from tracefork.matcher import (
    CanonicalizingMatcher,
    IdentityMatcher,
    bedrock_matcher,
    gemini_matcher,
)
from tracefork.providers.bedrock import BedrockAdapter
from tracefork.providers.gemini import GeminiAdapter
from tracefork.proxy import build_record_app
from tracefork.recorder import Recorder
from tracefork.redact import (
    REDACTED,
    REDACTED_STR,
    RedactingMatcher,
    Redactor,
    content_redactor,
    regex_redactor,
    safe_defaults,
    secret_value_redactor,
    with_content_redaction,
)
from tracefork.synthetic import (
    FakeAWSPreparedRequest,
    FakeEventEmitter,
    ScriptedBedrockSender,
    first_non_none_response,
)
from tracefork.tape import Tape, sha256_hex
from tracefork.transport import AsyncTraceforkTransport, TraceforkTransport

# ── helpers ──────────────────────────────────────────────────────────────────


def _req(
    body: bytes = b"",
    *,
    url: str = "https://api.anthropic.com/v1/messages",
    headers: dict[str, str] | None = None,
) -> httpx2.Request:
    return httpx2.Request("POST", url, headers=headers or {}, content=body)


class _SyncInner(httpx2.BaseTransport):
    def __init__(self, responses: list[bytes]):
        self._responses = iter(responses)

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, headers={"content-type": "application/json"}, content=next(self._responses)
        )


def _sync_client(fake: ScriptedFakeLLM) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=fake), max_retries=0
    )


# ── 1. default path is unchanged ─────────────────────────────────────────────


def test_transport_without_redactor_is_untouched():
    tape = Tape()
    t = TraceforkTransport("record", tape, _SyncInner([b"resp"]))
    t.handle_request(_req(b'{"model": "m"}'))
    assert tape.exchanges[0] == (b'{"model": "m"}', b"resp")
    assert t.redactor is None


def test_recorder_without_redactor_is_untouched():
    fake = ScriptedFakeLLM([make_text_response("hi")])
    client = _sync_client(fake)
    with Recorder(client) as rec:
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "Hello"}],
        )
    assert rec.tape.content_redacted is False
    body = json.loads(rec.tape.exchanges[0][0])
    assert body["messages"][0]["content"] == "Hello"
    assert rec.tape.exchanges[0][1] == make_text_response("hi")


def test_tape_content_redacted_defaults_false_and_roundtrips():
    tape = Tape()
    assert tape.content_redacted is False
    data = tape.to_bytes()
    assert Tape.from_bytes(data).content_redacted is False


# ── 2. header + secret-env redaction is replay-safe (matcher seam) ──────────


def test_redacting_matcher_invariant_holds():
    redactor = safe_defaults()
    m = RedactingMatcher(IdentityMatcher(), redactor)
    request = _req(b'{"model": "m"}', headers={"authorization": "Bearer secret"})
    assert m.stored_fingerprint(m.stored_request(request)) == m.live_fingerprint(request)


def test_header_redaction_replaces_auth_values_but_keeps_safe_headers():
    inner = CanonicalizingMatcher(match_headers=frozenset({"authorization", "anthropic-version"}))
    redactor = safe_defaults()
    m = redactor.matcher(inner)
    request = _req(
        b'{"model": "m"}',
        headers={"authorization": "Bearer sk-ant-LIVE", "anthropic-version": "2023-06-01"},
    )
    stored = json.loads(m.stored_request(request))
    assert stored["headers"]["authorization"] == REDACTED_STR
    assert stored["headers"]["anthropic-version"] == "2023-06-01"


def test_header_redaction_strips_unknown_anthropic_prefixed_headers():
    inner = CanonicalizingMatcher(match_headers=frozenset({"anthropic-organization-id"}))
    redactor = safe_defaults()
    m = redactor.matcher(inner)
    request = _req(b"{}", headers={"anthropic-organization-id": "org-secret-123"})
    stored = json.loads(m.stored_request(request))
    assert stored["headers"]["anthropic-organization-id"] == REDACTED_STR


def test_header_redaction_is_noop_for_identity_matcher():
    """The identity matcher never stores headers, so redaction has nothing to
    scrub — the stored bytes are exactly the raw body, unchanged."""
    redactor = safe_defaults()
    m = redactor.matcher()  # default inner: identity
    body = b'{"model": "m", "messages": []}'
    request = _req(body, headers={"authorization": "Bearer secret"})
    assert m.stored_request(request) == body


def test_header_redaction_replays_fine_despite_rotated_secret():
    """Full transport round trip: record with one auth header value, replay
    with a rotated (different) one — the redacted matcher collapses both to
    the same fingerprint, so replay still verifies (hashes agree)."""
    inner = CanonicalizingMatcher(match_headers=frozenset({"authorization"}))
    m = safe_defaults().matcher(inner)
    tape = Tape()
    rec = TraceforkTransport("record", tape, _SyncInner([b"resp"]), matcher=m)
    rec.handle_request(_req(b'{"model": "m"}', headers={"authorization": "Bearer T1"}))
    # The stored request never contains the live secret.
    assert b"T1" not in tape.exchanges[0][0]

    rep = TraceforkTransport("replay", tape, matcher=m)
    result = rep.handle_request(_req(b'{"model": "m"}', headers={"authorization": "Bearer T9"}))
    assert result.read() == b"resp"
    assert rep.fully_consumed()


def test_secret_env_value_scrubbed_in_request_and_response(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-super-secret-value")
    redactor = safe_defaults()
    tape = Tape()
    body = (
        b'{"model": "m", "messages": ['
        b'{"role": "user", "content": "my key is sk-ant-super-secret-value"}]}'
    )
    resp = make_text_response("your key sk-ant-super-secret-value is invalid")
    t = TraceforkTransport(
        "record", tape, _SyncInner([resp]), matcher=redactor.matcher(), redactor=redactor
    )
    t.handle_request(_req(body))
    stored_req, stored_resp = tape.exchanges[0]
    assert b"sk-ant-super-secret-value" not in stored_req
    assert b"sk-ant-super-secret-value" not in stored_resp
    assert REDACTED in stored_req
    assert REDACTED in stored_resp


def test_secret_env_value_scrubbed_in_get_env_nondet_draw(monkeypatch):
    """This module's own docstring promises "there is no knob to keep a live
    secret on a tape" -- but `NondetSource.get_env` is a second channel that
    can pull a secret straight out of the environment, entirely bypassing the
    HTTP request/response bytes redacted above. Regression: a
    `get_env("ANTHROPIC_API_KEY")` draw must be scrubbed too, or a
    `safe_defaults()` tape can still leak the key verbatim."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-super-secret-value")
    fake = ScriptedFakeLLM([make_text_response("hi")])
    client = _sync_client(fake)
    redactor = safe_defaults()
    with Recorder(client, redactor=redactor) as rec:
        v = rec._nondet.get_env("ANTHROPIC_API_KEY")
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
        )
    # The live agent still gets the real value to actually use...
    assert v == "sk-ant-super-secret-value"
    # ...but it never survives onto the tape.
    env_draws = [val for kind, val in rec.tape.draws if kind == "env"]
    assert env_draws == [f"1\0ANTHROPIC_API_KEY\0{REDACTED_STR}"]


def test_secret_env_value_scrubbed_in_read_file_nondet_draw(monkeypatch, tmp_path):
    """Same regression, for the read_file draw channel: a file whose content
    happens to contain a known secret env value must not land verbatim on the
    tape's stored envelope either."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-super-secret-value")
    p = tmp_path / "creds.txt"
    p.write_bytes(b"ANTHROPIC_API_KEY=sk-ant-super-secret-value\n")
    fake = ScriptedFakeLLM([make_text_response("hi")])
    client = _sync_client(fake)
    redactor = safe_defaults()
    with Recorder(client, redactor=redactor) as rec:
        data = rec._nondet.read_file(str(p))
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
        )
    assert data == b"ANTHROPIC_API_KEY=sk-ant-super-secret-value\n"
    read_file_draws = [val for kind, val in rec.tape.draws if kind == "read_file"]
    assert len(read_file_draws) == 1
    stored = base64.b64decode(json.loads(read_file_draws[0])["content_b64"])
    assert b"sk-ant-super-secret-value" not in stored
    assert REDACTED in stored


def test_secret_value_redactor_ignores_short_values(monkeypatch):
    monkeypatch.setenv("SHORT_SECRET", "abc")  # below default min_length
    fn = secret_value_redactor(["SHORT_SECRET"])
    assert fn(b"abc appears here") == b"abc appears here"


def test_secret_value_redactor_skips_unset_vars(monkeypatch):
    monkeypatch.delenv("NOT_SET_VAR", raising=False)
    fn = secret_value_redactor(["NOT_SET_VAR"])
    assert fn(b"unchanged") == b"unchanged"


# ── 3. content redaction is opt-in and marks the tape forensic-only ─────────


def test_with_content_redaction_defaults_to_redacting_and_sets_flag(monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    redactor = with_content_redaction(safe_defaults())
    assert redactor.content_redacted is True
    body = json.dumps({"messages": [{"role": "user", "content": "secret prompt"}]}).encode()
    (out_fn,) = (redactor.request_filters[-1],)
    out = out_fn(body)
    assert b"secret prompt" not in out
    assert REDACTED in out


def test_with_content_redaction_capture_true_is_noop_and_not_forensic():
    base = safe_defaults()
    redactor = with_content_redaction(base, capture_message_content=True)
    assert redactor is base
    assert redactor.content_redacted is False


def test_with_content_redaction_env_var_true_skips_redaction(monkeypatch):
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    base = safe_defaults()
    redactor = with_content_redaction(base)
    assert redactor is base
    assert redactor.content_redacted is False


def test_recorder_with_content_redaction_marks_tape_forensic_only(monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    fake = ScriptedFakeLLM([make_text_response("the real secret answer")])
    client = _sync_client(fake)
    redactor = with_content_redaction(safe_defaults())
    with Recorder(client, redactor=redactor) as rec:
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "what is the secret?"}],
        )
    assert rec.tape.content_redacted is True
    req_body, resp_body = rec.tape.exchanges[0]
    assert b"what is the secret?" not in req_body
    assert b"the real secret answer" not in resp_body
    # The live caller (the agent) still saw the real response — only the tape is scrubbed.
    # (Verified indirectly: Recorder always returns real bytes to the SDK; see transport.py.)

    # The forensic-only flag survives serialization.
    restored = Tape.from_bytes(rec.tape.to_bytes())
    assert restored.content_redacted is True


def test_header_only_redaction_via_recorder_stays_replayable():
    """Header/secret-env redaction alone (no content redaction) must not be
    marked forensic-only, and the resulting tape must still bit-exact-verify —
    the exact request body the agent sends is untouched by this redactor."""
    fake = ScriptedFakeLLM([make_text_response("hi")])
    client = _sync_client(fake)
    with Recorder(client, redactor=safe_defaults()) as rec:
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "Hello"}],
        )
    assert rec.tape.content_redacted is False
    body = json.loads(rec.tape.exchanges[0][0])
    assert body["messages"][0]["content"] == "Hello"


def test_recorder_config_metadata_policy_builds_redactor():
    """`Recorder(config=...)` derives its redactor from `TraceforkConfig` when
    no explicit `redactor=` is given — the plugin-arch config wiring in
    `recorder.py`."""
    from tracefork.config import RedactionPolicy, TraceforkConfig

    fake = ScriptedFakeLLM([make_text_response("hi")])
    client = _sync_client(fake)
    config = TraceforkConfig(redaction_policy=RedactionPolicy.METADATA)
    with Recorder(client, config=config) as rec:
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "Hello"}],
        )
    assert rec.tape.content_redacted is False
    body = json.loads(rec.tape.exchanges[0][0])
    assert body["messages"][0]["content"] == "Hello"  # metadata policy leaves content untouched


def test_recorder_explicit_redactor_wins_over_config():
    """An explicit `redactor=` argument always wins over `config`'s."""
    from tracefork.config import RedactionPolicy, TraceforkConfig

    fake = ScriptedFakeLLM([make_text_response("hi")])
    client = _sync_client(fake)
    config = TraceforkConfig(
        redaction_policy=RedactionPolicy.CONTENT, capture_message_content=False
    )
    explicit = safe_defaults()  # metadata-only — should win over config's CONTENT policy
    with Recorder(client, redactor=explicit, config=config) as rec:
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "Hello"}],
        )
    assert rec.tape.content_redacted is False  # explicit redactor's flag, not config's
    body = json.loads(rec.tape.exchanges[0][0])
    assert body["messages"][0]["content"] == "Hello"


def test_recorder_default_config_none_is_untouched():
    """`Recorder(client)` with no `config` and no `redactor` stays exactly as
    before this seam existed — the default-of-defaults case."""
    fake = ScriptedFakeLLM([make_text_response("hi")])
    client = _sync_client(fake)
    with Recorder(client) as rec:
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "Hello"}],
        )
    assert rec.tape.content_redacted is False
    body = json.loads(rec.tape.exchanges[0][0])
    assert body["messages"][0]["content"] == "Hello"


def test_content_redactor_preserves_structure():
    fn = content_redactor()
    body = json.dumps(
        {
            "model": "m",
            "system": "be nice",
            "messages": [
                {"role": "user", "content": "hi there"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hello back"}],
                },
            ],
        }
    ).encode()
    out = json.loads(fn(body))
    assert out["model"] == "m"
    assert out["system"] == REDACTED_STR
    assert out["messages"][0]["content"] == REDACTED_STR
    assert out["messages"][1]["content"][0]["type"] == "text"
    assert out["messages"][1]["content"][0]["text"] == REDACTED_STR


def test_content_redactor_handles_tool_blocks():
    fn = content_redactor()
    body = json.dumps(
        {
            "content": [
                {"type": "tool_use", "id": "t1", "name": "book", "input": {"city": "Tokyo"}},
                {"type": "tool_result", "tool_use_id": "t1", "content": "confirmed"},
            ]
        }
    ).encode()
    out = json.loads(fn(body))
    assert out["content"][0]["input"] == {"_redacted": True}
    assert out["content"][0]["name"] == "book"  # structure preserved
    assert out["content"][1]["content"] == REDACTED_STR


def test_content_redactor_non_json_falls_back_to_whole_body_placeholder():
    fn = content_redactor()
    assert fn(b"event: message\ndata: not-json\n\n") == REDACTED


# ── 4. placeholder / redaction determinism (exact bytes, no float compares) ─


def test_secret_value_redactor_is_byte_deterministic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-deterministic-value")
    data = b'{"content": "leaked sk-ant-deterministic-value here"}'
    fn_a = secret_value_redactor(["ANTHROPIC_API_KEY"])
    fn_b = secret_value_redactor(["ANTHROPIC_API_KEY"])
    out_a = fn_a(data)
    out_b = fn_b(data)
    assert out_a == out_b == b'{"content": "leaked REDACTED here"}'


def test_content_redactor_is_byte_deterministic():
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}, sort_keys=True).encode()
    fn_a, fn_b = content_redactor(), content_redactor()
    assert fn_a(body) == fn_b(body)


def test_header_redaction_is_byte_deterministic():
    inner = CanonicalizingMatcher(match_headers=frozenset({"authorization"}))
    redactor = safe_defaults()
    m_a = redactor.matcher(inner)
    m_b = redactor.matcher(inner)
    request = _req(b"{}", headers={"authorization": "Bearer secret"})
    assert m_a.stored_request(request) == m_b.stored_request(request)


# ── generic filter contract: None means "replace with the fixed placeholder" ─


def test_none_returning_filter_yields_fixed_placeholder_not_a_dropped_exchange():
    def _drop_everything(data: bytes) -> bytes | None:
        return None

    redactor = Redactor(request_filters=(_drop_everything,), response_filters=(_drop_everything,))
    tape = Tape()
    t = TraceforkTransport(
        "record",
        tape,
        _SyncInner([b"real response"]),
        matcher=redactor.matcher(),
        redactor=redactor,
    )
    t.handle_request(_req(b'{"model": "m"}'))
    # The exchange is still recorded (index alignment preserved) with the fixed placeholder.
    assert len(tape.exchanges) == 1
    assert tape.exchanges[0] == (REDACTED, REDACTED)


def test_regex_redactor_replaces_matches():
    fn = regex_redactor(r"sk-ant-[a-zA-Z0-9]+")
    assert fn(b"key=sk-ant-abc123 done") == b"key=REDACTED done"


def test_regex_redactor_custom_replacement():
    fn = regex_redactor(r"\d{3}-\d{2}-\d{4}", replacement=b"[SSN]")
    assert fn(b"ssn 123-45-6789 on file") == b"ssn [SSN] on file"


# ── sanity: sha256_hex still used as expected by the matcher seam ───────────


def test_redacting_matcher_stored_fingerprint_matches_sha256_of_stored_bytes():
    redactor = safe_defaults()
    m = redactor.matcher()
    stored = m.stored_request(_req(b'{"model": "m"}'))
    assert m.stored_fingerprint(stored) == sha256_hex(stored)


# ── secrets in request URLs never reach a tape ──────────────────────────────

URL_SECRET = "ab/cd+ef==gh-SECRET12"
URL_SECRET_FORMS = (URL_SECRET, quote(URL_SECRET, safe=""), quote(URL_SECRET, safe="").lower())
GEMINI_PATH = "/v1beta/models/gemini-2.0-flash:generateContent"


def _secret_url(*, path_secret: str) -> str:
    enc = quote(URL_SECRET, safe="")
    path = f"/k/{path_secret}{GEMINI_PATH}" if path_secret else GEMINI_PATH
    return f"https://user:{enc}@h.test{path}?key={enc}&raw={URL_SECRET}#{enc}"


class _AsyncInner(httpx2.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b"{}")


def _capture(seam: str, url: str, redactor: Redactor | None, checkpoint: str) -> Tape:
    tape = Tape()
    writer = CheckpointWriter(checkpoint)
    matcher = redactor.matcher(gemini_matcher()) if redactor else gemini_matcher()
    if seam == "bedrock":
        transport = BedrockTransport(
            "record", tape, matcher=matcher, sender=ScriptedBedrockSender([b"{}"])
        )
        emitter = FakeEventEmitter()
        transport.register(emitter)
        request = FakeAWSPreparedRequest(method="POST", url=url, headers={}, body=b"{}")
        event = "before-send.bedrock-runtime.InvokeModel"
        first_non_none_response(emitter.emit(event, request=request))
    elif seam == "async":

        async def _go() -> None:
            t = AsyncTraceforkTransport(
                "record", tape, _AsyncInner(), matcher=matcher, redactor=redactor
            )
            async with httpx2.AsyncClient(transport=t) as client:
                await client.post(url, content=b"{}")

        asyncio.run(_go())
    else:
        t = TraceforkTransport(seam, tape, _SyncInner([b"{}"]), matcher=matcher, redactor=redactor)
        t.handle_request(_req(b"{}", url=url))
    for req, resp in tape.exchanges:
        writer.append_exchange(req, resp)
    writer.finalize(tape)
    return tape


def _persisted_bytes(tape: Tape, tmp_path, checkpoint: str) -> bytes:
    saved = str(tmp_path / "tape.sqlite")
    tape.save(saved)
    out = json.dumps(tape.request_urls).encode()
    for path in (saved, checkpoint):
        con = sqlite3.connect(path)
        try:
            out += repr(con.execute("SELECT key, value FROM meta").fetchall()).encode()
        finally:
            con.close()
    recovered, finalized = recover_checkpoint(checkpoint)
    assert finalized
    out += json.dumps(recovered.request_urls).encode()
    header = tape.to_bytes()
    return out + header + json.dumps(Tape.from_bytes(header).request_urls).encode()


def test_url_secret_never_persisted(tmp_path, monkeypatch):
    for seam in ("record", "new_episodes", "async", "bedrock"):
        for with_redactor in (True, False):
            case = tmp_path / f"{seam}-{with_redactor}"
            case.mkdir()
            _assert_url_secret_not_persisted(seam, with_redactor, case, monkeypatch)


def _assert_url_secret_not_persisted(seam, with_redactor, tmp_path, monkeypatch):
    monkeypatch.setenv("TF_URL_SECRET", URL_SECRET)
    redactor = safe_defaults(secret_env_vars=["TF_URL_SECRET"]) if with_redactor else None
    # A path secret is only scrubbable with a redactor that knows it.
    url = _secret_url(path_secret=quote(URL_SECRET, safe="") if with_redactor else "")
    checkpoint = str(tmp_path / "ckpt.db")
    tape = _capture(seam, url, redactor, checkpoint)

    blob = _persisted_bytes(tape, tmp_path, checkpoint)
    for form in URL_SECRET_FORMS:
        assert form.encode() not in blob, (seam, with_redactor, form)
    stored = tape.request_urls[0]
    assert "@" not in stored and "?" not in stored and "#" not in stored
    assert GeminiAdapter().detect_model(b"{}", request_url=stored) == "gemini-2.0-flash"


@pytest.mark.parametrize("path_secret", [URL_SECRET, quote(URL_SECRET, safe="")])
def test_apply_url_scrubs_raw_and_encoded_path_secret(path_secret, monkeypatch):
    monkeypatch.setenv("TF_URL_SECRET", URL_SECRET)
    redactor = safe_defaults(secret_env_vars=["TF_URL_SECRET"])
    out = redactor.apply_url(f"https://h.test/k/{path_secret}{GEMINI_PATH}")
    assert not any(form in out for form in URL_SECRET_FORMS)
    assert out.endswith(GEMINI_PATH)


@pytest.mark.parametrize(
    ("adapter", "path", "model"),
    [
        (GeminiAdapter(), GEMINI_PATH, "gemini-2.0-flash"),
        (
            BedrockAdapter(),
            "/model/anthropic.claude-haiku-4-5-v1%3A0/invoke",
            "anthropic.claude-haiku-4-5-v1:0",
        ),
    ],
)
def test_apply_url_keeps_model_detection_under_content_redaction(adapter, path, model, monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    out = with_content_redaction().apply_url(f"https://h.test{path}?key=abc")
    assert out == f"https://h.test{path}"
    assert adapter.detect_model(b"{}", request_url=out) == model


def test_apply_url_fails_closed_when_a_filter_returns_none():
    redactor = Redactor(request_filters=(lambda _data: None,))
    assert redactor.apply_url("https://h.test/v1") == REDACTED_STR


def test_bedrock_redacting_matcher_redacts_url_without_a_redactor_argument(monkeypatch):
    monkeypatch.setenv("TF_URL_SECRET", URL_SECRET)
    redactor = safe_defaults(secret_env_vars=["TF_URL_SECRET"])
    tape = Tape()
    transport = BedrockTransport(
        "record",
        tape,
        matcher=redactor.matcher(bedrock_matcher()),
        sender=ScriptedBedrockSender([b"{}"]),
    )
    emitter = FakeEventEmitter()
    transport.register(emitter)
    url = f"https://h.test/model/{quote(URL_SECRET, safe='')}/invoke"
    request = FakeAWSPreparedRequest(method="POST", url=url, headers={}, body=b"{}")
    first_non_none_response(
        emitter.emit("before-send.bedrock-runtime.InvokeModel", request=request)
    )
    assert not any(form in tape.request_urls[0] for form in URL_SECRET_FORMS)


def test_digest_is_identical_with_and_without_a_url_query():
    a, b = Tape(), Tape()
    a.append_exchange(b"q", b"r", request_url="https://h.test/v1?key=abc")
    b.append_exchange(b"q", b"r", request_url="https://h.test/v1")
    assert a.digest() == b.digest()
    assert a.request_urls == b.request_urls == ["https://h.test/v1"]


def test_fork_tail_is_stored_redacted_and_keeps_the_content_redacted_flag(monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    redactor = with_content_redaction()
    matcher = redactor.matcher()

    def agent(client: anthropic.Anthropic) -> None:
        for _ in range(2):
            client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=5,
                messages=[{"role": "user", "content": "hello"}],
            )

    with Recorder(
        _sync_client(ScriptedFakeLLM([make_text_response("a")] * 2)), redactor=redactor
    ) as rec:
        agent(rec.client)
    branch = ForkEngine.fork(
        rec.tape,
        BranchSpec(divergence_step=0, mutated_response=make_text_response("b")),
        agent,
        post_fork_transport=ScriptedFakeLLM([make_text_response("raw tail text")]),
        matcher=matcher,
    )
    assert branch.delta_tape.content_redacted is True
    assert b"raw tail text" not in branch.delta_tape.exchanges[-1][1]


# ── every capture seam stores the redacted response ─────────────────────────

SECRET = "sk-ant-response-secret-0001"


def _bedrock_record(
    redactor: Redactor, response: bytes, operation: str = "InvokeModel"
) -> tuple[Tape, bytes]:
    tape = Tape()
    transport = BedrockTransport(
        "record",
        tape,
        matcher=redactor.matcher(bedrock_matcher()),
        sender=ScriptedBedrockSender([response]),
    )
    emitter = FakeEventEmitter()
    transport.register(emitter)
    request = FakeAWSPreparedRequest(
        method="POST", url="https://h.test/model/m/invoke", headers={}, body=b"{}"
    )
    returned = first_non_none_response(
        emitter.emit(f"before-send.bedrock-runtime.{operation}", request=request)
    )
    return tape, returned.content


def test_bedrock_stores_the_redacted_response_and_returns_the_raw_one(monkeypatch):
    monkeypatch.setenv("TF_SECRET", SECRET)
    body = json.dumps({"content": [{"type": "text", "text": SECRET}]}).encode()
    tape, returned = _bedrock_record(safe_defaults(secret_env_vars=["TF_SECRET"]), body)
    assert returned == body
    assert SECRET.encode() not in tape.exchanges[0][1]
    assert tape.content_redacted is False


def test_bedrock_content_redaction_marks_the_tape(monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    body = make_text_response("private words")
    tape, returned = _bedrock_record(with_content_redaction(), body)
    assert returned == body
    assert b"private words" not in tape.exchanges[0][1]
    assert tape.content_redacted is True


def _stream(text: str) -> bytes:
    """An `InvokeModelWithResponseStream` body: the model's JSON is base64 inside
    each frame."""
    inner = json.dumps({"type": "content_block_delta", "delta": {"text": text}}).encode()
    outer = json.dumps({"bytes": base64.b64encode(inner).decode()}).encode()
    return encode_message({":event-type": "chunk"}, outer) + encode_message(
        {":event-type": "chunk"}, b'{"note": "' + text.encode() + b'"}'
    )


def test_bedrock_stream_frames_are_redacted_and_stay_decodable(monkeypatch):
    monkeypatch.setenv("TF_SECRET", SECRET)
    body = _stream(SECRET)
    tape, returned = _bedrock_record(
        safe_defaults(secret_env_vars=["TF_SECRET"]), body, "InvokeModelWithResponseStream"
    )
    assert returned == body
    first, second = decode_messages(tape.exchanges[0][1])
    inner = base64.b64decode(json.loads(first.payload)["bytes"])
    assert SECRET.encode() not in inner + second.payload
    assert json.loads(inner)["delta"]["text"] == REDACTED_STR


def test_bedrock_stream_without_secrets_is_stored_byte_for_byte(monkeypatch):
    monkeypatch.setenv("TF_SECRET", SECRET)
    body = _stream("harmless")
    tape, _ = _bedrock_record(safe_defaults(secret_env_vars=["TF_SECRET"]), body)
    assert tape.exchanges[0][1] == body


def test_bedrock_stream_under_content_redaction_keeps_no_text(monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    tape, _ = _bedrock_record(with_content_redaction(), _stream("private words"))
    assert tape.exchanges[0][1] == REDACTED
    assert tape.content_redacted is True


@pytest.mark.parametrize("seam", ["record", "new_episodes", "async"])
def test_transport_redacts_responses_through_the_matcher_alone(seam, monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    matcher = with_content_redaction().matcher()
    body = make_text_response("private words")
    tape = Tape()
    if seam == "async":

        async def _go() -> None:
            t = AsyncTraceforkTransport("record", tape, _BodyInner(body), matcher=matcher)
            async with httpx2.AsyncClient(transport=t) as client:
                await client.post("https://h.test/v1", content=b"{}")

        asyncio.run(_go())
    else:
        TraceforkTransport(seam, tape, _SyncInner([body]), matcher=matcher).handle_request(
            _req(b"{}")
        )
    assert b"private words" not in tape.exchanges[0][1]
    assert tape.content_redacted is True


class _BodyInner(httpx2.AsyncBaseTransport):
    def __init__(self, body: bytes) -> None:
        self._body = body

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=self._body)


def test_record_proxy_stores_the_redacted_response(monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    body = make_text_response("private words")

    class _Chunks(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield body

    class _Upstream(httpx2.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            return httpx2.Response(200, stream=_Chunks())

    tape = Tape()
    app = build_record_app(
        tape,
        "http://upstream.test",
        matcher=with_content_redaction().matcher(),
        transport=_Upstream(),
    )
    response = TestClient(app).post("/v1/messages", content=b"{}")
    assert response.content == body
    assert b"private words" not in tape.exchanges[0][1]
    assert tape.content_redacted is True


# ── URL secrets the first scrub missed ──────────────────────────────────────

ODD_SECRET = 'ab/cd SECRET"x%1'


@pytest.mark.parametrize(
    "form",
    [ODD_SECRET, quote(ODD_SECRET, safe=""), quote(quote(ODD_SECRET, safe=""), safe="")],
)
def test_apply_url_scrubs_a_secret_that_json_escapes(form, monkeypatch):
    monkeypatch.setenv("TF_URL_SECRET", ODD_SECRET)
    out = safe_defaults(secret_env_vars=["TF_URL_SECRET"]).apply_url(f"https://h.test/k/{form}/x")
    assert out == "https://h.test/k/REDACTED/x"


def test_secret_redactor_scrubs_the_json_escaped_form_in_a_body(monkeypatch):
    monkeypatch.setenv("TF_URL_SECRET", ODD_SECRET)
    body = json.dumps({"content": ODD_SECRET}).encode()
    out = safe_defaults(secret_env_vars=["TF_URL_SECRET"]).apply_response(body)
    assert json.loads(out) == {"content": REDACTED_STR}


def test_apply_url_scrubs_a_double_encoded_secret(monkeypatch):
    monkeypatch.setenv("TF_URL_SECRET", "plainSECRET/123")
    redactor = safe_defaults(secret_env_vars=["TF_URL_SECRET"])
    out = redactor.apply_url("https://h.test/k/plainSECRET%252F123/x")
    assert out == "https://h.test/k/REDACTED/x"


def test_apply_url_fails_closed_past_the_decode_bound(monkeypatch):
    monkeypatch.setenv("TF_URL_SECRET", "plainSECRET/123")
    redactor = safe_defaults(secret_env_vars=["TF_URL_SECRET"])
    form = "plainSECRET/123"
    for _ in range(12):
        form = quote(form, safe="")
    assert redactor.apply_url(f"https://h.test/k/{form}") == "https://h.test/k/REDACTED"


@pytest.mark.parametrize("host", ["h.test", "[::1]:8080"])
def test_apply_url_rewrites_only_the_segment_that_holds_a_secret(host, monkeypatch):
    monkeypatch.setenv("TF_URL_SECRET", URL_SECRET)
    redactor = safe_defaults(secret_env_vars=["TF_URL_SECRET"])
    tail = "model/arn%3Aaws%2Fx/invoke"
    out = redactor.apply_url(f"https://{host}/k/{quote(URL_SECRET, safe='')}/{tail}")
    assert out == f"https://{host}/k/REDACTED/{tail}"


def test_apply_url_scrubs_an_encoded_secret_spanning_segments(monkeypatch):
    monkeypatch.setenv("TF_URL_SECRET", "left secret/right")
    redactor = safe_defaults(secret_env_vars=["TF_URL_SECRET"])
    out = redactor.apply_url("https://h.test/left%20secret/right/x")
    assert out == "https://h.test/REDACTED/x"


# ── both spellings of the OTel content-capture variable ─────────────────────

_NEW_CAPTURE = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT"
_OLD_CAPTURE = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"


@pytest.mark.parametrize(
    ("new", "old", "captured"),
    [
        ("SPAN_ONLY", None, True),
        ("span_and_event", None, True),
        ("EVENT_ONLY", "true", True),
        ("NO_CONTENT", None, False),
        ("NO_CONTENT", "true", False),
        ("true", None, False),  # not a value of the current variable
        ("SPAN_ONLY", "false", False),
        ("", "true", True),  # empty counts as unset
        (None, "true", True),
        (None, None, False),
    ],
)
def test_content_capture_env_vars_the_private_one_wins(monkeypatch, new, old, captured):
    for name, value in ((_NEW_CAPTURE, new), (_OLD_CAPTURE, old)):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    assert with_content_redaction().content_redacted is (not captured)
