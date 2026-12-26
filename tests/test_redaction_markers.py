"""Every capture and derivation seam must leave a redaction marker on the tape,
because fork and click-to-fork refuse to assume a redactor.

Offline/$0: in-memory transports only.
"""

from __future__ import annotations

import base64
import struct
from binascii import crc32

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from tests.fakes import ScriptedFakeLLM, make_text_response
from tests.test_cli_redacted import (
    AGENT,
    ENV_SECRET,
    _fork_commands,
    _invoke,
    _saved,
    _Tail,
    agent,
)
from tracefork.bedrock_transport import BedrockTransport
from tracefork.checkpoint import CheckpointWriter, recover_checkpoint
from tracefork.eventstream import decode_messages, encode_message
from tracefork.fork import BranchSpec, ForkEngine
from tracefork.proxy import build_record_app
from tracefork.recorder import Recorder
from tracefork.redact import (
    REDACTED,
    Redactor,
    regex_redactor,
    safe_defaults,
    stored_url,
    with_content_redaction,
)
from tracefork.replay import AssumedRedactorError, verify_for_artifact
from tracefork.server import app as fastapi_app
from tracefork.server import init_fork_allowlist, init_store
from tracefork.synthetic import FakeAWSPreparedRequest, ScriptedBedrockSender
from tracefork.tape import Tape
from tracefork.tools import (
    ToolForkTransport,
    ToolTransport,
    make_result_frame,
    make_tool_call_frame,
)
from tracefork.transport import TraceforkTransport


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", ENV_SECRET)
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def tail(monkeypatch):
    _Tail.calls = 0
    monkeypatch.setattr(httpx2, "HTTPTransport", _Tail)
    return _Tail


def _client(transport: httpx2.BaseTransport | None = None) -> anthropic.Anthropic:
    fake = transport or ScriptedFakeLLM([make_text_response("a"), make_text_response("SUCCESS")])
    return anthropic.Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=fake), max_retries=0
    )


class _Crash(Exception):
    pass


def _recovered(**recorder_kwargs) -> tuple[Tape, Tape]:
    """(live tape, tape recovered after a crash)."""
    live = None
    try:
        with Recorder(_client(), checkpoint_path="cp.sqlite", **recorder_kwargs) as rec:
            live = rec.tape
            agent(rec.client)
            raise _Crash
    except _Crash:
        pass
    recovered, finalized = recover_checkpoint("cp.sqlite")
    assert not finalized
    assert live is not None
    return live, recovered


def _bare_transport() -> Tape:
    tape = Tape()
    transport = TraceforkTransport(
        "record",
        tape,
        ScriptedFakeLLM([make_text_response("a"), make_text_response("SUCCESS")]),
        redactor=safe_defaults(),
    )
    agent(_client(transport))
    return tape


def _bare_checkpoint() -> Tape:
    writer = CheckpointWriter("bare.sqlite")
    transport = TraceforkTransport(
        "record",
        Tape(),
        ScriptedFakeLLM([make_text_response("a"), make_text_response("SUCCESS")]),
        redactor=safe_defaults(),
        on_exchange=writer.append_exchange,
    )
    agent(_client(transport))
    return recover_checkpoint("bare.sqlite")[0]


def _proxy() -> Tape:
    tape = Tape()
    app = build_record_app(
        tape,
        "http://upstream.invalid",
        matcher=safe_defaults().matcher(),
        transport=httpx2.MockTransport(
            lambda request: httpx2.Response(
                200,
                headers={"content-type": "application/json"},
                content=make_text_response("a"),
            )
        ),
    )
    TestClient(app).post("/v1/messages", content=b'{"model":"claude-haiku-4-5"}')
    return tape


def _checkpoint() -> Tape:
    return _recovered(redactor=safe_defaults())[1]


@pytest.mark.parametrize("make", [_checkpoint, _proxy, _bare_transport, _bare_checkpoint])
@pytest.mark.parametrize("command", ["fork", "coalition-fork"])
def test_cli_fork_refuses_every_redactor_capture(make, command, tail):
    tape = make()
    _saved(tape)
    result = _invoke(*_fork_commands(AGENT)[command])
    assert result.exit_code == 1, result.output
    assert "redact" in result.output
    assert tail.calls == 0


@pytest.mark.parametrize("make", [_checkpoint, _proxy, _bare_transport])
def test_click_to_fork_refuses_every_redactor_capture(make, tail):
    _saved(make())
    init_store("store.db")
    init_fork_allowlist({"a": AGENT})
    try:
        resp = TestClient(fastapi_app).post(
            "/api/run/run/fork",
            json={
                "agent_name": "a",
                "step": 0,
                "mutated_response_b64": base64.b64encode(make_text_response("x")).decode(),
                "confirm": True,
            },
        )
    finally:
        init_fork_allowlist({})
    assert resp.status_code == 409, resp.text
    assert "redact" in resp.json()["detail"]
    assert tail.calls == 0


def test_a_recovered_checkpoint_can_be_forked_with_the_named_redactor(tail):
    _saved(_checkpoint())
    result = _invoke(*_fork_commands(AGENT)["fork"], "--matcher", "tracefork.redact:safe_defaults")
    assert result.exit_code == 0, result.output


def test_proxy_capture_persists_the_matcher_name():
    tape = Tape()
    app = build_record_app(
        tape,
        "http://upstream.invalid",
        transport=httpx2.MockTransport(lambda request: httpx2.Response(200, content=b"{}")),
    )
    TestClient(app).post("/v1/messages", content=b"{}")
    assert tape.provenance == {"matcher_name": "identity"}


def test_bedrock_capture_marks_the_tape():
    tape = Tape()
    transport = BedrockTransport(
        "record",
        tape,
        matcher=safe_defaults().matcher(),
        sender=ScriptedBedrockSender([b'{"ok":true}']),
    )
    transport._on_before_send(
        FakeAWSPreparedRequest(
            method="POST",
            url="https://bedrock-runtime.us-east-1.amazonaws.com/model/m/invoke",
            headers={},
            body=b"{}",
        )
    )
    assert tape.provenance["redacted"] == "true"
    assert tape.provenance["matcher_name"] == "redacted"


def test_tool_capture_marks_the_tape():
    tape = Tape()
    ToolTransport("record", tape, redactor=safe_defaults()).handle_frame(
        b'{"id":1}', inner=lambda frame: b'{"id":1}'
    )
    assert tape.provenance["redacted"] == "true"


def test_matcher_only_content_redaction_survives_a_crash():
    live, recovered = _recovered(matcher=with_content_redaction().matcher())
    assert live.content_redacted
    assert recovered.content_redacted


def test_matcher_only_redactor_also_scrubs_nondet_draws(monkeypatch):
    monkeypatch.setenv("LEAKY", ENV_SECRET)
    with Recorder(_client(), matcher=safe_defaults().matcher()) as rec:
        rec._nondet.get_env("LEAKY")  # type: ignore[union-attr]
    assert ENV_SECRET not in str(rec.tape.draws)


@pytest.mark.parametrize("step", [0, 1])
def test_fork_deltas_keep_the_parent_markers(step):
    with Recorder(_client(), redactor=safe_defaults()) as rec:
        agent(rec.client)
    branch = ForkEngine.fork(
        rec.tape,
        BranchSpec(divergence_step=step, mutated_response=make_text_response("a")),
        agent,
        matcher=safe_defaults().matcher(),
        post_fork_transport=ScriptedFakeLLM([make_text_response("SUCCESS")]),
    )
    assert branch.delta_tape.provenance["redacted"] == "true"
    assert branch.delta_tape.provenance["matcher_name"] == "redacted"


# ── tapes written before the marker existed ─────────────────────────────────


def _legacy(prompt: str) -> Tape:
    tape = Tape()
    transport = TraceforkTransport(
        "record",
        tape,
        ScriptedFakeLLM([make_text_response(prompt), make_text_response("SUCCESS")]),
    )
    agent(_client(transport))
    tape.provenance = {}
    return tape


def test_a_nameless_plain_tape_still_forks(tail):
    _saved(_legacy("a"))
    result = _invoke(*_fork_commands(AGENT)["fork"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("command", ["fork", "coalition-fork"])
def test_a_nameless_tape_showing_the_placeholder_is_refused(command, tail):
    _saved(_legacy("key REDACTED"))
    result = _invoke(*_fork_commands(AGENT)[command])
    assert result.exit_code == 1, result.output
    assert "REDACTED" in result.output
    assert tail.calls == 0


# ── AWS event streams fail closed ───────────────────────────────────────────

_EVENTSTREAM = "application/vnd.amazon.eventstream"


def _frame(header_block: bytes, payload: bytes) -> bytes:
    total = 12 + len(header_block) + len(payload) + 4
    prelude = struct.pack("!II", total, len(header_block))
    body = prelude + struct.pack("!I", crc32(prelude)) + header_block + payload
    return body + struct.pack("!I", crc32(body))


def _secret_frame() -> bytes:
    inner = base64.b64encode(f'{{"text":"{ENV_SECRET}"}}'.encode())
    return encode_message({":event-type": "chunk"}, b'{"bytes":"' + inner + b'"}')


def _leaks(stored: bytes) -> bool:
    return base64.b64encode(ENV_SECRET.encode())[:24] in stored or (
        base64.b64encode(f'{{"text":"{ENV_SECRET}'.encode())[:32] in stored
    )


_BROKEN = {
    "truncated": lambda: _secret_frame() + _secret_frame()[:-3],
    "bad-message-crc": lambda: _secret_frame()[:-1] + b"\x00",
    "bad-prelude": lambda: b"\x00" * 8 + _secret_frame(),
    "unknown-header-type": lambda: _secret_frame() + _frame(b"\x01x\x63", b"{}"),
    "bad-base64": lambda: encode_message({}, b'{"bytes":"c2stYW50 !"}'),
    "duplicate-header": lambda: _frame(
        (b"\x01h\x07\x00\x1b" + ENV_SECRET.encode()) + b"\x01h\x07\x00\x01a", b"{}"
    ),
}


@pytest.mark.parametrize("broken", _BROKEN)
def test_an_undecodable_event_stream_is_not_stored(broken):
    body = _BROKEN[broken]()
    stored = safe_defaults().apply_response(body, content_type=_EVENTSTREAM)
    if broken == "bad-base64":
        assert b"c2stYW50" not in stored
    else:
        assert stored == REDACTED


def test_every_aws_header_type_is_filtered_and_kept():
    secret = ENV_SECRET.encode()
    headers = (
        b"\x01a\x00"
        + b"\x01b\x01"
        + b"\x01c\x02\x05"
        + b"\x01d\x03\x00\x05"
        + b"\x01e\x04\x00\x00\x00\x05"
        + b"\x01f\x05"
        + b"\x00" * 8
        + b"\x01g\x06"
        + struct.pack("!H", len(secret))
        + secret
        + b"\x01h\x08"
        + b"\x00" * 8
        + b"\x01i\x09"
        + b"\x00" * 16
    )
    body = _frame(headers, b"{}") + _secret_frame()
    stored = safe_defaults().apply_response(body, content_type=_EVENTSTREAM)
    assert secret not in stored and not _leaks(stored)
    first, second = decode_messages(stored)
    assert list(first.headers) == list("abcdefghi")
    clean = _frame(headers.replace(secret, b"x" * len(secret)), b"{}")
    assert safe_defaults().apply_response(clean) == clean


def test_an_empty_filter_set_leaves_a_broken_stream_alone():
    body = _secret_frame()[:-3]
    assert Redactor().apply_response(body, content_type=_EVENTSTREAM) == body


# ── Every redactor in play applies ──────────────────────────────────────────

_OTHER = "other-secret-1234567890"


def _other_redactor() -> Redactor:
    scrub = regex_redactor(_OTHER)
    return Redactor(request_filters=(scrub,), response_filters=(scrub,))


def test_a_matcher_redactor_and_an_explicit_one_both_apply(monkeypatch):
    monkeypatch.setenv("OTHER", _OTHER)
    fake = ScriptedFakeLLM([make_text_response(f"{_OTHER} and {ENV_SECRET}")] * 2)
    with Recorder(
        _client(fake), redactor=safe_defaults(), matcher=_other_redactor().matcher()
    ) as rec:
        agent(rec.client)
        assert rec._nondet is not None
        assert rec._nondet.get_env("OTHER") == _OTHER
        tape = rec.tape
    stored = tape.to_bytes() + b"".join(b for pair in tape.exchanges for b in pair)
    stored += repr(tape.draws).encode()
    assert _OTHER.encode() not in stored
    assert ENV_SECRET.encode() not in stored


def test_nested_redactors_both_scrub_the_stored_url():
    matcher = safe_defaults().matcher(_other_redactor().matcher())
    url = stored_url(f"https://h/{_OTHER}/{ENV_SECRET}/m", matcher)
    assert url == "https://h/REDACTED/REDACTED/m"


@pytest.mark.parametrize("cut", [0, 5])
def test_a_custom_content_redactor_never_stores_a_stream(cut):
    redactor = Redactor(response_filters=safe_defaults().response_filters, content_redacted=True)
    body = _secret_frame()
    assert redactor.apply_response(body[: len(body) - cut]) == REDACTED


# ── Tool forks ──────────────────────────────────────────────────────────────


def _redacted_tool_parent() -> Tape:
    tape = Tape()
    seam = ToolTransport("record", tape, redactor=safe_defaults())
    for i in (1, 2):
        seam.handle_frame(
            make_tool_call_frame(i, "t", {"key": ENV_SECRET}),
            inner=lambda _f, i=i: make_result_frame(i, {"n": i}),
        )
    return tape


def test_a_tool_fork_scrubs_what_it_stores_and_serves_the_raw_frame():
    delta = Tape()
    tail = make_result_frame(2, {"k": ENV_SECRET})
    fork = ToolForkTransport(
        _redacted_tool_parent(),
        0,
        make_result_frame(1, {"m": ENV_SECRET}),
        delta,
        inner=lambda _f: tail,
        redactor=safe_defaults(),
    )
    fork.handle_frame(make_tool_call_frame(1, "t", {"key": ENV_SECRET}))
    assert fork.handle_frame(make_tool_call_frame(2, "t", {"key": ENV_SECRET})) == tail
    assert len(delta.tool_exchanges) == 2
    assert all(ENV_SECRET.encode() not in b for pair in delta.tool_exchanges for b in pair)


def test_a_tool_fork_of_a_redacted_tape_needs_a_redactor():
    with pytest.raises(ValueError, match="redactor"):
        ToolForkTransport(_redacted_tool_parent(), 0, b"{}", Tape())


# ── Artifacts and messages ──────────────────────────────────────────────────


def test_an_old_redacted_tape_that_diverges_writes_no_artifact():
    tape = _legacy("key REDACTED")

    def drifted(client):
        client.messages.create(
            model="claude-opus-4-8",
            max_tokens=9,
            messages=[{"role": "user", "content": f"drift {ENV_SECRET}"}],
        )

    with pytest.raises(AssumedRedactorError):
        verify_for_artifact(tape, drifted)


def test_the_refusal_for_an_identity_matcher_tape_names_the_working_remedy(tail):
    with Recorder(_client()) as rec:
        agent(rec.client)
        ToolTransport("record", rec.tape, redactor=safe_defaults()).handle_frame(
            make_tool_call_frame(1, "t", {}), inner=lambda _f: make_result_frame(1, {})
        )
        tape = rec.tape
    _saved(tape)
    result = _invoke(*_fork_commands(AGENT)["fork"])
    assert result.exit_code == 1
    assert "name='identity'" in result.output
    assert "tracefork.redact:safe_defaults" not in result.output
    assert tail.calls == 0
