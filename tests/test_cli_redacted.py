"""The CLI on tapes recorded with a `Redactor`.

A tape records that a redactor was used, never its rules, so the CLI assumes
`safe_defaults()` and takes `--matcher` for anything else. Request hashes must
still match exactly: a drifted agent has to fail.

Offline/$0: record and fork tails use in-memory transports only.
"""

from __future__ import annotations

from pathlib import Path

import anthropic
import httpx2
import pytest
from typer.testing import CliRunner

from tests.fakes import ScriptedFakeLLM, make_text_response
from tracefork.cli import app
from tracefork.matcher import gemini_matcher
from tracefork.recorder import Recorder
from tracefork.redact import (
    Redactor,
    regex_redactor,
    safe_defaults,
    with_content_redaction,
)
from tracefork.store import TapeStore
from tracefork.tape import Tape

runner = CliRunner()

MOD = "tests.test_cli_redacted"
AGENT = f"{MOD}:agent"
ENV_SECRET = "sk-ant-test-env-secret-0001"
CUSTOM_SECRET = "hunter2-swordfish"
TAIL_SECRET_TEXT = f"SUCCESS key is {ENV_SECRET}"


def _ask(client: anthropic.Anthropic, content: str) -> str:
    message = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=5,
        messages=[{"role": "user", "content": content}],
    )
    return str(getattr(message.content[0], "text", ""))


SEEN: list[str] = []


def agent(client: anthropic.Anthropic) -> None:
    first = _ask(client, "hello")
    SEEN.append(_ask(client, "then " + first))


def drifted(client: anthropic.Anthropic) -> None:
    _ask(client, "CHANGED")
    _ask(client, "x")


def env_secret_agent(client: anthropic.Anthropic) -> None:
    _ask(client, f"the key is {ENV_SECRET}")
    _ask(client, "bye")


def custom_secret_agent(client: anthropic.Anthropic) -> None:
    _ask(client, f"password {CUSTOM_SECRET}")
    _ask(client, "bye")


def custom_redactor() -> Redactor:
    return Redactor(request_filters=(regex_redactor(r"hunter2-[a-z]+"),))


def gemini_redacting_matcher():
    return safe_defaults().matcher(gemini_matcher())


def content_matcher():
    return with_content_redaction().matcher()


NOT_A_MATCHER = 3


def broken_factory():
    raise RuntimeError("boom")


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", ENV_SECRET)
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    monkeypatch.chdir(tmp_path)
    SEEN.clear()


class _Tail(httpx2.BaseTransport):
    calls = 0

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        type(self).calls += 1
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            content=make_text_response(TAIL_SECRET_TEXT),
        )


@pytest.fixture
def tail(monkeypatch):
    _Tail.calls = 0
    monkeypatch.setattr(httpx2, "HTTPTransport", _Tail)
    return _Tail


def _record(agent_fn=agent, redactor=None, matcher=None) -> Tape:
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(
            transport=ScriptedFakeLLM([make_text_response("a"), make_text_response("SUCCESS")])
        ),
    )
    with Recorder(client, redactor=redactor or safe_defaults(), matcher=matcher) as rec:
        agent_fn(rec.client)
    SEEN.clear()
    return rec.tape


def _saved(tape: Tape, name: str = "run") -> str:
    path = f"{name}.tape.sqlite"
    tape.save(path)
    store = TapeStore("store.db")
    store.save_tape(tape, run_id=name)
    store.close()
    return path


def _invoke(*args: str):
    result = runner.invoke(app, list(args))
    # A clean failure raises only SystemExit, never a traceback.
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(
        result.exception
    )
    return result


def _commands(path: str, agent_spec: str) -> dict[str, list[str]]:
    return {
        "replay": ["replay", path, "-a", agent_spec],
        "verify": ["verify", path, "-a", agent_spec],
        "receipt": ["receipt", "--tape", path, "-a", agent_spec, "-o", "receipt.json"],
        "report": ["report", "--tape", path, "-a", agent_spec, "-o", "report.html"],
    }


def _write_mutation() -> None:
    Path("m.bytes").write_bytes(make_text_response("mutated"))


def _fork_commands(agent_spec: str) -> dict[str, list[str]]:
    _write_mutation()
    base = ["--store", "store.db", "-a", agent_spec]
    return {
        "fork": ["fork", "run", "--step", "0", "-r", "m.bytes", *base],
        "coalition-fork": ["coalition-fork", "run", "--intervene", "0:m.bytes", *base],
        "blame": ["blame", "run", "--k", "1", *base],
        "tournament": [
            "tournament", "run", "--k", "1", "--step", "0", "--candidate", "a:SUCCESS", *base,
        ],
    }  # fmt: skip


READ_COMMANDS = ["replay", "verify", "receipt", "report"]
SPEND_COMMANDS = ["fork", "coalition-fork", "blame", "tournament"]


@pytest.mark.parametrize("command", READ_COMMANDS)
def test_safe_defaults_tape_passes_without_matcher(command):
    path = _saved(_record())
    result = _invoke(*_commands(path, AGENT)[command])
    assert result.exit_code == 0, result.output


FORK_COMMANDS = ["fork", "coalition-fork"]
DEFAULT_MATCHER = ["--matcher", "tracefork.redact:safe_defaults"]


@pytest.mark.parametrize("command", ["blame", "tournament"])
def test_safe_defaults_tape_is_graded_without_matcher(command, tail):
    _saved(_record())
    result = _invoke(*_fork_commands(AGENT)[command])
    assert result.exit_code == 0, result.output
    assert tail.calls > 0
    # The agent reads the raw tail, not the redacted form the delta tape keeps.
    assert TAIL_SECRET_TEXT in SEEN


def _branches() -> list:
    store = TapeStore("store.db")
    rows = store.list_branches("run")
    store.close()
    return rows


@pytest.mark.parametrize("command", FORK_COMMANDS)
def test_fork_refuses_an_assumed_redactor_before_any_tail_call(command, tail):
    """A recording made with a stricter redactor must not be persisted through
    `safe_defaults()`."""
    _saved(_record())
    result = _invoke(*_fork_commands(AGENT)[command])
    assert result.exit_code == 1, result.output
    assert "--matcher tracefork.redact:safe_defaults" in result.output
    assert tail.calls == 0
    assert _branches() == []


@pytest.mark.parametrize("command", FORK_COMMANDS)
def test_fork_delta_is_redacted_but_the_agent_sees_the_raw_tail(command, tail):
    _saved(_record())
    result = _invoke(*_fork_commands(AGENT)[command], *DEFAULT_MATCHER)
    assert result.exit_code == 0, result.output
    assert SEEN == [TAIL_SECRET_TEXT]
    store = TapeStore("store.db")
    [row] = store.list_branches("run")
    delta = store.load_branch(row["branch_id"])["delta_tape"]
    store.close()
    assert all(ENV_SECRET.encode() not in req + resp for req, resp in delta.exchanges)
    assert b"REDACTED" in delta.exchanges[-1][1]


def test_prompt_containing_the_env_secret_replays():
    path = _saved(_record(env_secret_agent))
    result = _invoke("replay", path, "-a", f"{MOD}:env_secret_agent")
    assert result.exit_code == 0, result.output


def test_negative_control_drifted_agent_fails():
    path = _saved(_record())
    for command in ("replay", "verify"):
        for matcher_args in ([], ["--matcher", "tracefork.redact:safe_defaults"]):
            result = _invoke(*_commands(path, f"{MOD}:drifted")[command], *matcher_args)
            assert result.exit_code == 1, result.output
            assert "FAIL" in result.output


def test_custom_redactor_without_matcher_is_a_clean_error():
    path = _saved(_record(custom_secret_agent, custom_redactor()))
    for command in READ_COMMANDS:
        result = _invoke(*_commands(path, f"{MOD}:custom_secret_agent")[command])
        assert result.exit_code == 1, result.output
        assert "--matcher" in result.output
        assert CUSTOM_SECRET not in result.output
    assert not Path("report.html").exists()
    assert not Path("receipt.json").exists()


@pytest.mark.parametrize("command", READ_COMMANDS)
def test_custom_redactor_with_matcher_passes(command):
    path = _saved(_record(custom_secret_agent, custom_redactor()))
    result = _invoke(
        *_commands(path, f"{MOD}:custom_secret_agent")[command],
        "--matcher",
        f"{MOD}:custom_redactor",
    )
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("command", SPEND_COMMANDS)
def test_wrong_redactor_fails_before_any_tail_call(command, tail):
    _saved(_record(custom_secret_agent, custom_redactor()))
    result = _invoke(*_fork_commands(f"{MOD}:custom_secret_agent")[command])
    assert result.exit_code == 1, result.output
    assert "--matcher" in result.output
    assert CUSTOM_SECRET not in result.output
    assert tail.calls == 0


@pytest.mark.parametrize("command", SPEND_COMMANDS)
def test_spend_commands_accept_matcher(command, tail):
    _saved(_record(custom_secret_agent, custom_redactor()))
    result = _invoke(
        *_fork_commands(f"{MOD}:custom_secret_agent")[command],
        "--matcher",
        f"{MOD}:custom_redactor",
    )
    assert result.exit_code == 0, result.output
    assert tail.calls > 0


def test_wrapped_inner_matcher_via_factory():
    path = _saved(_record(matcher=gemini_matcher()))
    result = _invoke("replay", path, "-a", AGENT, "--matcher", f"{MOD}:gemini_redacting_matcher")
    assert result.exit_code == 0, result.output


def test_registered_non_redacting_matcher_name_resolves_on_replay():
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(
            transport=ScriptedFakeLLM([make_text_response("a"), make_text_response("b")])
        ),
    )
    with Recorder(client, matcher=gemini_matcher()) as rec:
        agent(rec.client)
    result = _invoke("replay", _saved(rec.tape), "-a", AGENT)
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "spec",
    [
        "identity",
        "nope",
        f"{MOD}:NOT_A_MATCHER",
        f"{MOD}:broken_factory",
        f"{MOD}:missing",
    ],
)
def test_bad_matcher_is_a_clean_error(spec):
    path = _saved(_record())
    result = _invoke("replay", path, "-a", AGENT, "--matcher", spec)
    assert result.exit_code == 1, result.output


@pytest.mark.parametrize("command", SPEND_COMMANDS)
def test_content_redacted_tape_is_refused_before_any_tail_call(command, tail):
    _saved(_record(redactor=with_content_redaction()))
    result = _invoke(*_fork_commands(AGENT)[command], "--matcher", f"{MOD}:content_matcher")
    assert result.exit_code == 1, result.output
    assert "content-redacted" in result.output
    assert tail.calls == 0


@pytest.mark.parametrize("command", ["replay", "verify"])
def test_content_redacted_tape_is_forensic_only(command):
    path = _saved(_record(redactor=with_content_redaction()))
    result = _invoke(command, path, "-a", AGENT, "--matcher", f"{MOD}:content_matcher")
    assert result.exit_code == 1, result.output
    assert "FORENSIC ONLY" in result.output
    assert "hash_matched" in result.output


def test_replay_check_reports_an_unresolvable_matcher_as_a_failed_fixture():
    import json

    tape = _record()
    tape.provenance = {"matcher_name": "somebody-elses"}
    tape.save("f.tape.sqlite")
    manifest = [{"name": "f", "tape": "f.tape.sqlite", "agent": AGENT, "digest": tape.digest()}]
    Path("manifest.json").write_text(json.dumps(manifest))
    result = _invoke("replay", "--check", ".")
    assert result.exit_code == 1, result.output
    assert "FAIL" in result.output


def test_replay_check_passes_a_safe_defaults_fixture():
    import json

    tape = _record()
    tape.save("f.tape.sqlite")
    manifest = [{"name": "f", "tape": "f.tape.sqlite", "agent": AGENT, "digest": tape.digest()}]
    Path("manifest.json").write_text(json.dumps(manifest))
    result = _invoke("verify", "--corpus", "--corpus-dir", ".")
    assert result.exit_code == 0, result.output


# ── sessions ────────────────────────────────────────────────────────────────


def _session(redactor=None, agent_fn=agent) -> str:
    """A session mixing a redacted root with a plain (identity) child."""
    root = _record(agent_fn, redactor)
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(
            transport=ScriptedFakeLLM([make_text_response("a"), make_text_response("SUCCESS")])
        ),
    )
    with Recorder(client) as rec:
        agent_fn(rec.client)
    SEEN.clear()
    _saved(root, "run")
    _saved(rec.tape, "child")
    store = TapeStore("store.db")
    session_id = store.create_session(root_run_id="run")
    store.add_spawn_edge(session_id=session_id, parent_run_id="run", child_run_id="child")
    store.close()
    return session_id


def _session_commands(session_id: str, spec: str) -> dict[str, list[str]]:
    Path("agents.json").write_text(f'{{"run": "{spec}", "child": "{spec}"}}')
    base = ["--store", "store.db"]
    return {
        "replay": ["session", "replay", session_id, "-a", spec, *base],
        "divergence": [
            "session", "divergence", session_id, "--agents-manifest", "agents.json", *base,
        ],
        "board": [
            "session", "board", session_id, "--agent-map", "agents.json", "-o", "board.html",
            *base,
        ],
    }  # fmt: skip


@pytest.mark.parametrize("command", ["replay", "divergence", "board"])
def test_mixed_session_passes(command):
    session_id = _session()
    result = _invoke(*_session_commands(session_id, AGENT)[command])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("command", ["replay", "divergence", "board"])
def test_mixed_session_with_custom_matcher(command):
    session_id = _session(custom_redactor(), custom_secret_agent)
    commands = _session_commands(session_id, f"{MOD}:custom_secret_agent")
    result = _invoke(*commands[command], "--matcher", f"{MOD}:custom_redactor")
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("command", ["replay", "divergence", "board"])
def test_session_with_wrong_redactor_is_a_clean_error(command):
    session_id = _session(custom_redactor(), custom_secret_agent)
    result = _invoke(*_session_commands(session_id, f"{MOD}:custom_secret_agent")[command])
    assert result.exit_code == 1, result.output
    assert "--matcher" in result.output
    assert CUSTOM_SECRET not in result.output
    assert not Path("board.html").exists()


@pytest.mark.parametrize(("command", "matcher_args"), [("fork", DEFAULT_MATCHER), ("blame", [])])
def test_session_fork_and_blame(command, matcher_args, tail):
    session_id = _session()
    _write_mutation()
    extra = ["--step", "0", "-r", "m.bytes"] if command == "fork" else ["--k", "1"]
    result = _invoke(
        "session", command, session_id, "run", *extra, "-a", AGENT, "--store", "store.db",
        *matcher_args,
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert tail.calls > 0


def test_session_fork_refuses_an_assumed_redactor(tail):
    session_id = _session()
    _write_mutation()
    result = _invoke(
        "session", "fork", session_id, "run", "--step", "0", "-r", "m.bytes",
        "-a", AGENT, "--store", "store.db",
    )  # fmt: skip
    assert result.exit_code == 1, result.output
    assert "--matcher" in result.output
    assert tail.calls == 0


# ── content-redacted tapes never publish a pass ─────────────────────────────

CONTENT = ["--matcher", f"{MOD}:content_matcher"]


def _content_session() -> str:
    return _session(with_content_redaction())


@pytest.mark.parametrize("command", ["replay", "divergence"])
@pytest.mark.parametrize("spec", [AGENT, f"{MOD}:drifted"])
def test_content_redacted_session_is_forensic_only(command, spec):
    session_id = _content_session()
    Path("agents.json").write_text(f'{{"run": "{spec}"}}')
    # Only the redacted root: the identity child would catch the drift by itself.
    args = _session_commands(session_id, spec)[command]
    if command == "divergence":
        Path("agents.json").write_text(f'{{"run": "{spec}"}}')
    else:
        store = TapeStore("store.db")
        session_id = store.create_session(root_run_id="run")
        store.close()
        args = _session_commands(session_id, spec)[command]
    result = _invoke(*args, *CONTENT)
    assert result.exit_code == 1, result.output
    assert "FORENSIC ONLY" in result.output
    assert "bit-exact" not in result.output
    assert "no divergence" not in result.output


@pytest.mark.parametrize("command", ["receipt", "report", "board"])
def test_content_redacted_artifacts_never_publish_bit_exact(command):
    spec = f"{MOD}:drifted"
    if command == "board":
        session_id = _content_session()
        args = _session_commands(session_id, spec)["board"]
        Path("agents.json").write_text(f'{{"run": "{spec}"}}')
        output = Path("board.html")
    else:
        path = _saved(_record(redactor=with_content_redaction()))
        args = _commands(path, spec)[command]
        output = Path("receipt.json" if command == "receipt" else "report.html")
    result = _invoke(*args, *CONTENT)
    assert result.exit_code == 0, result.output
    written = output.read_text()
    compact = written.replace(" ", "").replace("\n", "")
    assert '"bit_exact":true' not in compact
    assert '"forensic_only":true' in compact


def test_replay_check_fails_a_content_redacted_fixture():
    import json

    # The corpus gate takes no --matcher, so a fixture that would otherwise pass
    # is one whose requests are intact but whose stored content is marked redacted.
    tape = _record()
    tape.content_redacted = True
    tape.save("f.tape.sqlite")
    manifest = [{"name": "f", "tape": "f.tape.sqlite", "agent": AGENT, "digest": tape.digest()}]
    Path("manifest.json").write_text(json.dumps(manifest))
    for args in (["replay", "--check", "."], ["verify", "--corpus", "--corpus-dir", "."]):
        result = _invoke(*args)
        assert result.exit_code == 1, result.output
        assert "forensic only" in result.output
