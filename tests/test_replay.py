"""Replay + DriftDoctor tests — all offline, no API keys."""

import contextlib
import json
import uuid
from pathlib import Path

import anthropic
import httpx2
import pytest

from tests.fakes import ScriptedFakeLLM, make_text_response, make_tool_use_response
from tracefork.matcher import IdentityMatcher, bedrock_matcher
from tracefork.nondet import NondetSource
from tracefork.recorder import Recorder
from tracefork.redact import safe_defaults
from tracefork.replay import (
    DriftCause,
    DriftDoctor,
    ProvenanceMismatchError,
    ReplayVerifier,
    run_fixture_corpus_check,
)
from tracefork.tape import Tape
from tracefork.transport import TraceforkTransport

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "experiments" / "replay_fixtures"

TEXT_RESP = make_text_response("Done.")
TOOL_RESP = make_tool_use_response("book_flight", {"destination": "Tokyo", "seats": 1})


def _record_tape(responses: list[bytes]) -> Tape:
    """Record a tape using ScriptedFakeLLM; return tape."""
    fake = ScriptedFakeLLM(responses)
    tape = Tape()
    transport = TraceforkTransport("record", tape, fake)
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=transport),
        max_retries=0,
    )
    client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[{"role": "user", "content": "Hello"}],
    )
    return tape


def _agent_fn(client: anthropic.Anthropic) -> str:
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[{"role": "user", "content": "Hello"}],
    )
    return resp.content[0].text


def test_verifier_passes_on_exact_replay():
    tape = _record_tape([TEXT_RESP])
    result = ReplayVerifier(tape, _agent_fn).verify()
    assert result.bit_exact is True
    assert result.matched == 1
    assert result.total == 1
    assert result.fingerprints_match is True
    assert result.divergence is None


def test_provenance_mismatch_raises_distinct_error():
    """A tape recorded with matcher_name='identity' but replayed against a
    genuinely different matcher must raise a distinct ProvenanceMismatchError,
    not a generic byte-diff divergence."""
    tape = _record_tape([TEXT_RESP])
    tape.provenance = {"matcher_name": "identity"}
    with pytest.raises(ProvenanceMismatchError, match="identity"):
        ReplayVerifier(tape, _agent_fn, matcher=bedrock_matcher()).verify()


def test_provenance_matching_matcher_name_no_spurious_failure():
    tape = _record_tape([TEXT_RESP])
    tape.provenance = {"matcher_name": "identity"}
    result = ReplayVerifier(tape, _agent_fn).verify()
    assert result.bit_exact is True


def test_empty_provenance_skips_check_entirely():
    """No provenance recorded (the common case, and every pre-v5 tape) -> the
    check never fires, regardless of which matcher replay uses."""
    tape = _record_tape([TEXT_RESP])
    assert tape.provenance == {}
    try:
        ReplayVerifier(tape, _agent_fn, matcher=bedrock_matcher()).verify()
    except ProvenanceMismatchError:
        pytest.fail("ProvenanceMismatchError must not fire when tape.provenance is empty")


def test_verifier_fails_on_code_change():
    """If the agent builds a different request, replay should diverge."""
    tape = _record_tape([TEXT_RESP])

    def different_agent(client: anthropic.Anthropic) -> str:
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "Completely different prompt"}],
        )
        return resp.content[0].text

    result = ReplayVerifier(tape, different_agent).verify()
    assert result.bit_exact is False
    assert result.divergence is not None


def test_verifier_matched_count():
    """With two exchanges recorded, both must match for bit_exact=True."""
    fake_rec = ScriptedFakeLLM([TOOL_RESP, TEXT_RESP])
    tape = Tape()
    rec_transport = TraceforkTransport("record", tape, fake_rec)
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=rec_transport),
        max_retries=0,
    )

    def two_turn_agent(c: anthropic.Anthropic) -> None:
        c.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "turn1"}],
        )
        c.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[
                {"role": "user", "content": "turn1"},
                {"role": "assistant", "content": "..."},
                {"role": "user", "content": "turn2"},
            ],
        )

    two_turn_agent(client)

    result = ReplayVerifier(tape, two_turn_agent).verify()
    assert result.matched == 2
    assert result.bit_exact is True


def test_drift_doctor_classifies_code_change():
    tape = _record_tape([TEXT_RESP])

    def changed_agent(client: anthropic.Anthropic) -> str:
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "different"}],
        )
        return resp.content[0].text

    result = ReplayVerifier(tape, changed_agent).verify()
    assert result.divergence is not None
    cause = DriftDoctor.classify(result.divergence)
    assert cause == DriftCause.CODE_CHANGE


def test_fingerprints_match_on_exact_replay():
    tape = _record_tape([TEXT_RESP])
    result = ReplayVerifier(tape, _agent_fn).verify()
    assert result.fingerprints_match is True
    assert result.recorded_fingerprint == result.replayed_fingerprint


# ── run_fixture_corpus_check — replay --check's library-level gate ─────────


def test_fixture_corpus_check_passes_on_committed_corpus():
    result = run_fixture_corpus_check(FIXTURES_DIR)
    assert result.fixtures, "expected at least one committed fixture"
    assert result.all_passed, [f.reason for f in result.fixtures if not f.passed]
    for f in result.fixtures:
        assert f.reason == ""
        assert len(f.digest) == 64  # sha256 hex


def test_fixture_corpus_check_fails_on_tampered_tape(tmp_path):
    """Corrupting a committed tape's exchange bytes must fail the gate — either
    because replay is no longer bit-exact, or because the digest no longer
    matches the manifest's pinned value."""
    manifest = json.loads((FIXTURES_DIR / "manifest.json").read_text())
    entry = manifest[0]

    tamper_dir = tmp_path / "fixtures"
    tamper_dir.mkdir()
    tampered_tape_path = tamper_dir / entry["tape"]

    tape = Tape.load(str(FIXTURES_DIR / entry["tape"]))
    req, resp = tape.exchanges[0]
    tape.exchanges[0] = (req, resp + b" ")  # corrupt the recorded response bytes
    tape.save(str(tampered_tape_path))

    # Manifest keeps the ORIGINAL (now-stale) digest — exactly what a real
    # regression (or a corrupted commit) would look like.
    (tamper_dir / "manifest.json").write_text(json.dumps([entry]))

    result = run_fixture_corpus_check(tamper_dir)
    assert result.all_passed is False
    assert result.fixtures[0].passed is False
    assert result.fixtures[0].reason != ""


def test_fixture_corpus_check_passes_after_regenerating_manifest_digest(tmp_path):
    """Sanity check on the tamper test above: if the manifest digest is
    updated to match the (tampered) tape, but the agent-produced request no
    longer matches what's on the tampered tape, the bit-exactness check alone
    must still catch it."""
    manifest = json.loads((FIXTURES_DIR / "manifest.json").read_text())
    entry = manifest[0]

    tamper_dir = tmp_path / "fixtures"
    tamper_dir.mkdir()
    tampered_tape_path = tamper_dir / entry["tape"]

    tape = Tape.load(str(FIXTURES_DIR / entry["tape"]))
    req, resp = tape.exchanges[0]
    tape.exchanges[0] = (req + b" ", resp)  # corrupt the recorded REQUEST bytes
    tape.save(str(tampered_tape_path))

    tampered_entry = dict(entry)
    tampered_entry["digest"] = tape.digest()  # digest matches the tampered tape...
    (tamper_dir / "manifest.json").write_text(json.dumps([tampered_entry]))

    result = run_fixture_corpus_check(tamper_dir)
    # ...but the fixture agent no longer reproduces the (corrupted) request,
    # so replay still isn't bit-exact.
    assert result.all_passed is False


# ── structured divergence diagnostics (divergence.py integration) ──────────


def test_verifier_captures_structured_diag_on_divergence():
    """A code-change divergence must carry a structured diff identifying the
    field that changed, not just the bare fingerprint-mismatch message."""
    tape = _record_tape([TEXT_RESP])

    def different_agent(client: anthropic.Anthropic) -> str:
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "Completely different prompt"}],
        )
        return resp.content[0].text

    result = ReplayVerifier(tape, different_agent).verify()
    assert result.divergence is not None
    diag = result.divergence.diag
    assert diag is not None
    assert diag.is_real_divergence is True
    assert diag.field_diffs, "expected at least one changed field"
    assert any("content" in d.path for d in diag.field_diffs)


def test_verifier_diag_is_none_when_bit_exact():
    tape = _record_tape([TEXT_RESP])
    result = ReplayVerifier(tape, _agent_fn).verify()
    assert result.divergence is None


def test_verification_result_to_dict_bit_exact():
    from tracefork.replay import verification_result_to_dict

    tape = _record_tape([TEXT_RESP])
    result = ReplayVerifier(tape, _agent_fn).verify()
    data = verification_result_to_dict(result)
    assert data["bit_exact"] is True
    assert data["divergence"] is None
    json.dumps(data)  # JSON-safe


def test_verification_result_to_dict_with_divergence():
    from tracefork.replay import verification_result_to_dict

    tape = _record_tape([TEXT_RESP])

    def different_agent(client: anthropic.Anthropic) -> str:
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "Completely different prompt"}],
        )
        return resp.content[0].text

    result = ReplayVerifier(tape, different_agent).verify()
    data = verification_result_to_dict(result)
    assert data["bit_exact"] is False
    assert data["divergence"]["step_index"] == 0
    assert data["divergence"]["cause"] == "code_change"
    assert data["divergence"]["diag"]["is_real_divergence"] is True
    assert data["divergence"]["diag"]["field_diffs"]
    json.dumps(data)  # JSON-safe


def test_fixture_corpus_check_fails_on_an_empty_manifest(tmp_path):
    """Zero fixtures replayed proves nothing, so the gate must not pass."""
    (tmp_path / "manifest.json").write_text("[]")

    result = run_fixture_corpus_check(tmp_path)

    assert result.fixtures == []
    assert not result.all_passed


# ── replaying an agent's own nondeterminism draws ─────────────────────────────


def _record_with_recorder(agent, *, pass_nondet: bool) -> Tape:
    fake = ScriptedFakeLLM([TEXT_RESP, TEXT_RESP])
    client = anthropic.Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=fake), max_retries=0
    )
    with Recorder(client) as rec:
        if pass_nondet:
            agent(rec.client, nondet=rec.nondet)
        else:
            agent(rec.client)
    return rec.tape


def _say(client: anthropic.Anthropic, text: str) -> None:
    client.messages.create(
        model="claude-sonnet-4-6", max_tokens=10, messages=[{"role": "user", "content": text}]
    )


def _nondet_agent(client: anthropic.Anthropic, nondet: NondetSource) -> None:
    _say(client, f"at {nondet.now_iso()} id {nondet.new_uuid_hex()}")
    _say(client, f"roll {nondet.random_float()} id {uuid.uuid4().hex}")


def _uuid_agent(client: anthropic.Anthropic) -> None:
    _say(client, f"id {uuid.uuid4().hex}")


@pytest.mark.parametrize(("agent", "pass_nondet"), [(_nondet_agent, True), (_uuid_agent, False)])
def test_verifier_replays_the_agents_own_draws(agent, pass_nondet, tmp_path):
    tape = _record_with_recorder(agent, pass_nondet=pass_nondet)
    path = str(tmp_path / "t.tape.sqlite")
    tape.save(path)
    original = uuid.uuid4

    result = ReplayVerifier(Tape.load(path), agent).verify()

    assert result.bit_exact, result.divergence
    assert uuid.uuid4 is original


def test_extra_draw_is_reported_as_unrecorded_nondet_without_a_request_diff():
    tape = _record_with_recorder(_nondet_agent, pass_nondet=True)

    def drifted(client: anthropic.Anthropic, nondet: NondetSource) -> None:
        _say(client, f"at {nondet.now_iso()} id {nondet.new_uuid_hex()}")
        nondet.now_iso()

    original = uuid.uuid4
    result = ReplayVerifier(tape, drifted).verify()

    assert result.divergence is not None
    assert DriftDoctor.classify(result.divergence) is DriftCause.UNRECORDED_NONDET
    assert result.divergence.diag is None
    assert uuid.uuid4 is original


def test_unmarked_tape_leaves_uuid4_and_optional_nondet_alone():
    tape = _record_tape([TEXT_RESP])
    tape.draws = [("clock", "2026-01-01T00:00:00+00:00")]
    original = uuid.uuid4
    seen: list[object] = []

    def agent(client: anthropic.Anthropic, nondet: NondetSource | None = None) -> None:
        seen.extend([nondet, uuid.uuid4 is original])
        uuid.uuid4()
        _agent_fn(client)

    assert ReplayVerifier(tape, agent).verify().bit_exact
    assert seen == [None, True]


# ── replayed fingerprint is computed from what was requested and served ──────


def _ask(client: anthropic.Anthropic, content: str) -> None:
    client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[{"role": "user", "content": content}],
    )


def test_swallowed_extra_request_changes_the_replayed_fingerprint():
    tape = _record_tape([TEXT_RESP])

    def swallow(client):
        _agent_fn(client)
        with contextlib.suppress(Exception):
            _ask(client, "EXTRA")

    result = ReplayVerifier(tape, swallow).verify()
    assert result.bit_exact is False  # hiding the refusal does not undo it
    assert result.divergence is not None and result.divergence.step_index == 1
    assert result.fingerprints_match is False
    assert result.replayed_fingerprint not in ("", result.recorded_fingerprint)


def test_coarse_matcher_accepting_changed_bytes_changes_the_fingerprint():
    class Coarse(IdentityMatcher):
        def live_fingerprint(self, request):
            return "same"

        def stored_fingerprint(self, stored):
            return "same"

    tape = _record_tape([TEXT_RESP])
    result = ReplayVerifier(tape, lambda c: _ask(c, "Changed"), matcher=Coarse()).verify()
    assert result.bit_exact is True
    assert result.fingerprints_match is False


def test_draw_divergence_after_all_exchanges_keeps_fingerprints_matching():
    tape = _record_tape([TEXT_RESP])

    def extra_draw(client, nondet):
        _agent_fn(client)
        nondet.now_iso()

    result = ReplayVerifier(tape, extra_draw).verify()
    assert result.bit_exact is False
    assert result.fingerprints_match is True


@pytest.mark.parametrize("make", [bedrock_matcher, lambda: safe_defaults().matcher()])
def test_clean_replay_under_a_rewriting_matcher_still_matches(make):
    matcher = make()
    tape = Tape()
    transport = TraceforkTransport("record", tape, ScriptedFakeLLM([TEXT_RESP]), matcher=matcher)
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=transport),
        max_retries=0,
    )
    _agent_fn(client)

    result = ReplayVerifier(tape, _agent_fn, matcher=matcher).verify()
    assert result.bit_exact is True
    assert result.fingerprints_match is True


def test_altered_served_response_is_detected(monkeypatch):
    tape = _record_tape([TEXT_RESP])
    serve = TraceforkTransport.handle_request

    def altered(self, request):
        response = serve(self, request)
        return httpx2.Response(200, headers=response.headers, content=response.read() + b" ")

    monkeypatch.setattr(TraceforkTransport, "handle_request", altered)
    result = ReplayVerifier(tape, _agent_fn).verify()
    assert result.bit_exact is True
    assert result.fingerprints_match is False
