"""CrewAI adapter — offline, no framework installed.

The framework-facing thin wrapper (``BaseEventListener`` subclass) needs the
real ``crewai`` package and is covered by a ``pytest.importorskip`` block that
skips cleanly when absent. Everything that must work with NO framework
installed — the injection into the litellm httpx2 chokepoint, the replay flow
through the bound httpx2 transport, the neutral event core, the event dispatch,
and the availability guards — is driven here with synthetic objects (``bind``
never imports ``litellm`` or ``crewai`` at all; it is duck-typed).
"""

import asyncio
import json
import socket
import threading
import types
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tracefork.adapters.crewai import (
    CrewAIAdapter,
    TraceforkCrewEventCore,
    _EventPairer,
    crewai_available,
    make_event_listener,
    require_crewai,
)
from tracefork.nondet import DivergenceError, ReplayNondet
from tracefork.tape import Tape
from tracefork.transport import TraceforkTransport

try:  # the flavour build_http_clients picks: real httpx when installed
    import httpx
except ImportError:
    import httpx2 as httpx

# ── fake litellm module (mimics the two top-level callables + client attrs) ─────


def _fake_litellm_module():
    """Mimics the ``litellm`` module's documented custom-httpx2-client surface:
    ``completion``/``acompletion`` (used only as a "this looks like litellm"
    signal) plus freely assignable ``client_session``/``aclient_session``."""
    return types.SimpleNamespace(completion=lambda **kw: None, acompletion=lambda **kw: None)


# ── bind: injection into the litellm httpx2 chokepoint ───────────────────────────


def test_bind_injects_client_session_attrs():
    tape = Tape()
    litellm = _fake_litellm_module()
    adapter = CrewAIAdapter()
    result = adapter.bind(litellm, tape, mode="replay", patch_uuid=False)
    try:
        assert set(result.injected_fields) == {"client_session", "aclient_session"}
        assert litellm.client_session is result.http_client
        assert litellm.aclient_session is result.http_async_client
        assert result.notes == ""
        assert isinstance(result.transport, TraceforkTransport)
    finally:
        adapter.teardown()


def test_bind_flushes_litellms_cached_clients():
    """litellm caches provider clients under a key that ignores client_session, so
    one built before bind would keep being used, live, during replay."""
    flushed = []
    litellm = _fake_litellm_module()
    litellm.in_memory_llm_clients_cache = types.SimpleNamespace(
        flush_cache=lambda: flushed.append(True)
    )
    adapter = CrewAIAdapter()
    adapter.bind(litellm, Tape(), mode="replay", patch_uuid=False)
    try:
        assert flushed == [True]
    finally:
        adapter.teardown()


def test_bind_replay_raises_for_a_target_it_cannot_bind():
    real_uuid4 = uuid.uuid4
    with pytest.raises(RuntimeError, match="pass the litellm module"):
        CrewAIAdapter().bind(object(), Tape(), mode="replay")
    assert uuid.uuid4 is real_uuid4


def test_bind_replay_serves_recorded_bytes_bit_exact():
    """The marquee: a run bound in replay mode serves tape bytes for $0, and a
    request that diverges from the tape is caught (proof, not assertion)."""
    tape = Tape()
    tape.append_exchange(b'{"model":"gpt-4o","messages":[]}', b'{"ok":true}')
    litellm = _fake_litellm_module()
    adapter = CrewAIAdapter()
    adapter.bind(litellm, tape, mode="replay", patch_uuid=False)
    try:
        resp = litellm.client_session.post(
            "https://api.openai.com/v1/chat/completions",
            content=b'{"model":"gpt-4o","messages":[]}',
        )
        assert resp.status_code == 200
        assert resp.content == b'{"ok":true}'
    finally:
        adapter.teardown()


def test_bind_replay_divergence_on_mismatched_request():
    tape = Tape()
    tape.append_exchange(b"RECORDED", b"RESP")
    litellm = _fake_litellm_module()
    adapter = CrewAIAdapter()
    result = adapter.bind(litellm, tape, mode="replay", patch_uuid=False)
    try:
        with pytest.raises(DivergenceError):
            result.http_client.post("https://api.openai.com/v1/x", content=b"DIFFERENT")
    finally:
        adapter.teardown()


def test_bind_replay_installs_uuid_patch_and_teardown_restores():
    tape = Tape()
    tape.draws = [("uuid", "0" * 32), ("uuid", "1" * 32)]
    litellm = _fake_litellm_module()
    adapter = CrewAIAdapter()
    result = adapter.bind(litellm, tape, mode="replay")  # patch_uuid defaults True
    try:
        assert isinstance(result.nondet, ReplayNondet)
        assert uuid.uuid4().hex == "0" * 32
        assert uuid.uuid4().hex == "1" * 32
    finally:
        adapter.teardown()
    assert isinstance(uuid.uuid4(), uuid.UUID)  # real randomness restored


def test_bind_provided_nondet_is_used():
    tape = Tape()
    supplied = ReplayNondet([("uuid", "f" * 32)])
    litellm = _fake_litellm_module()
    adapter = CrewAIAdapter()
    result = adapter.bind(litellm, tape, mode="replay", nondet=supplied)
    try:
        assert result.nondet is supplied
        assert uuid.uuid4().hex == "f" * 32
    finally:
        adapter.teardown()


# ── on_step: event-bus event -> Step, building the DAG ───────────────────────────


def test_on_step_builds_dag_across_events():
    adapter = CrewAIAdapter()
    adapter.on_step({"event": "crew_kickoff_started", "id": "crew1", "name": "my-crew"})
    adapter.on_step(
        {"event": "task_started", "id": "task1", "parent_id": "crew1", "name": "research"}
    )
    adapter.on_step(
        {"event": "llm_call_started", "id": "llm1", "parent_id": "task1", "model": "gpt-4o"}
    )
    adapter.on_step({"event": "llm_call_completed", "id": "llm1", "outputs": "answer"})
    adapter.on_step({"event": "task_completed", "id": "task1", "outputs": "done"})
    adapter.on_step({"event": "crew_kickoff_completed", "id": "crew1", "outputs": "final"})

    dag = adapter.dag
    assert [s.step_id for s in dag.steps] == ["crew1", "task1", "llm1"]
    llm = dag.by_id("llm1")
    assert llm.kind == "llm"
    assert llm.parent_id == "task1"
    assert llm.model == "gpt-4o"
    assert llm.outputs == "answer"
    assert dag.by_id("task1").outputs == "done"
    assert dag.by_id("crew1").outputs == "final"
    assert [s.step_id for s in dag.llm_steps()] == ["llm1"]


def test_on_step_tool_events():
    adapter = CrewAIAdapter()
    adapter.on_step(
        {"event": "tool_usage_started", "id": "t1", "name": "search", "inputs": "query"}
    )
    step = adapter.on_step({"event": "tool_usage_finished", "id": "t1", "outputs": "result"})
    assert step.kind == "tool"
    assert step.inputs == "query"
    assert step.outputs == "result"


def test_on_step_unknown_event_is_not_dropped():
    adapter = CrewAIAdapter()
    step = adapter.on_step({"event": "flow_started", "id": "f1", "name": "flow"})
    assert step.step_id == "f1"
    assert step.kind == "flow_started"


def test_on_step_end_event_with_no_matching_start_returns_placeholder():
    adapter = CrewAIAdapter()
    step = adapter.on_step({"event": "task_completed", "id": "ghost"})
    assert step.step_id == "ghost"
    assert step.kind == "task_completed"


# ── TraceforkCrewEventCore (direct) ──────────────────────────────────────────────


def test_event_core_start_end_roundtrip():
    core = TraceforkCrewEventCore()
    core.start("task", "t1", name="research")
    core.end("t1", outputs="done")
    step = core.dag.by_id("t1")
    assert step.name == "research"
    assert step.outputs == "done"


def test_event_core_end_without_start_is_none():
    core = TraceforkCrewEventCore()
    assert core.end("missing") is None


# ── pairing real event-bus start and end events ─────────────────────────────────
#
# SimpleNamespace events carry the fields the real ones do: event_id on every
# event, started_event_id on an end event, call_id on LLM events, and a task or
# agent object only on task and agent events.

_ns = types.SimpleNamespace


def _outputs(pairer):
    return [(s.kind, s.outputs) for s in pairer.core.dag]


def test_llm_events_pair_on_call_id():
    pairer = _EventPairer(TraceforkCrewEventCore())
    pairer.start("llm", _ns(event_id="e1", call_id="c1"), model="gpt-4o")
    pairer.end("llm", _ns(event_id="e2", call_id="c1", started_event_id="other"), "yo")
    assert _outputs(pairer) == [("llm", "yo")]


def test_tool_events_pair_on_started_event_id():
    pairer = _EventPairer(TraceforkCrewEventCore())
    pairer.start("tool", _ns(event_id="e1"), name="search")
    pairer.end("tool", _ns(event_id="e2", started_event_id="e1"), "OUT")
    assert _outputs(pairer) == [("tool", "OUT")]


def test_agent_step_does_not_overwrite_the_task_step():
    task, agent = _ns(id="t-1"), _ns(id="a-1")
    pairer = _EventPairer(TraceforkCrewEventCore())
    pairer.start("task", _ns(event_id="e1", task=task))
    pairer.start("agent", _ns(event_id="e2", task=task, agent=agent))
    pairer.end("agent", _ns(started_event_id="e2", task=task, agent=agent), "a")
    pairer.end("task", _ns(started_event_id="e1", task=task), "t")
    assert _outputs(pairer) == [("task", "t"), ("agent", "a")]


@pytest.mark.parametrize(
    ("start", "end"),
    [
        # no event ids at all
        (_ns(task=_ns(id="t-1")), _ns(task=_ns(id="t-1"))),
        # an empty scope stack: the end event carries no started_event_id
        (_ns(event_id="e1", task=_ns(id="t-1")), _ns(task=_ns(id="t-1"))),
    ],
    ids=["no-ids", "no-started-event-id"],
)
def test_events_without_ids_fall_back_to_the_object_id(start, end):
    pairer = _EventPairer(TraceforkCrewEventCore())
    pairer.start("task", start)
    pairer.end("task", end, "done")
    assert _outputs(pairer) == [("task", "done")]


def test_an_end_handled_before_its_start_is_applied_when_the_start_arrives():
    pairer = _EventPairer(TraceforkCrewEventCore())
    pairer.end("llm", _ns(call_id="c1"), "yo")
    pairer.end("tool", _ns(started_event_id="e1"), "OUT")
    pairer.start("llm", _ns(event_id="e0", call_id="c1"))
    pairer.start("tool", _ns(event_id="e1"))
    assert _outputs(pairer) == [("llm", "yo"), ("tool", "OUT")]


def test_an_end_does_not_close_a_step_of_another_kind():
    """A mismatched bus scope can hand an end event another step's id."""
    pairer = _EventPairer(TraceforkCrewEventCore())
    pairer.start("task", _ns(event_id="e1"))
    pairer.end("tool", _ns(started_event_id="e1"), "OUT")
    pairer.end("agent", _ns(started_event_id="e2"), "agent output")
    pairer.start("tool", _ns(event_id="e2"))
    assert _outputs(pairer) == [("task", None), ("tool", None)]


# ── availability guards ─────────────────────────────────────────────────────────


def test_require_crewai_matches_availability():
    if crewai_available():
        require_crewai()
    else:
        with pytest.raises(ImportError, match="crewai") as excinfo:
            require_crewai()
        assert excinfo.value.__cause__ is not None


def test_make_event_listener_guarded_or_builds():
    if not crewai_available():
        with pytest.raises(ImportError, match="crewai"):
            make_event_listener()
    else:  # pragma: no cover - only when crewai is installed
        listener = make_event_listener()
        assert hasattr(listener, "dag")


# ── real-framework smoke (skipped cleanly when the framework is absent) ─────────


def test_event_listener_registers_with_real_crewai():
    pytest.importorskip("crewai")  # pragma: no cover - needs crewai extra
    listener = make_event_listener()  # pragma: no cover
    assert hasattr(listener, "setup_listeners")  # pragma: no cover


def test_real_listener_records_llm_and_tool_outputs():
    pytest.importorskip("crewai")
    import datetime

    from crewai.events import (
        LLMCallCompletedEvent,
        LLMCallStartedEvent,
        ToolUsageFinishedEvent,
        ToolUsageStartedEvent,
        crewai_event_bus,
    )
    from crewai.events.types.llm_events import LLMCallType

    now = datetime.datetime.now()
    tool = {"tool_name": "t", "tool_args": {}, "agent_key": "k", "agent_role": "r"}
    with crewai_event_bus.scoped_handlers():
        listener = make_event_listener()
        for event in (
            LLMCallStartedEvent(model="gpt-4o", messages="hi", call_id="c1"),
            LLMCallCompletedEvent(
                model="gpt-4o", response="yo", call_type=LLMCallType.LLM_CALL, call_id="c1"
            ),
            ToolUsageStartedEvent(**tool, tool_class="X"),
            ToolUsageFinishedEvent(
                **tool, tool_class="X", started_at=now, finished_at=now, output="OUT"
            ),
        ):
            future = crewai_event_bus.emit(None, event)
            if future is not None:
                future.result(timeout=10)
    assert [(s.kind, s.outputs) for s in listener.dag] == [("llm", "yo"), ("tool", "OUT")]


# ── real litellm through bind (sockets refused) ──────────────────────────────


def _completion(text):
    return json.dumps(
        {
            "id": "c",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).encode()


class _AnyRequestMatcher:
    """Matches any request, for runs whose body the framework composes itself."""

    name = "any"

    def stored_request(self, request):
        return request.content

    def stored_fingerprint(self, request_bytes):
        return "x"

    def live_fingerprint(self, request):
        return "x"


@pytest.fixture
def real_litellm(monkeypatch):
    """The real litellm with telemetry off, no sockets beyond the ``loopback``
    server, and its globals restored."""
    for name, value in (
        # importing litellm otherwise fetches a price map from GitHub
        ("LITELLM_LOCAL_MODEL_COST_MAP", "True"),
        ("CREWAI_DISABLE_TELEMETRY", "true"),
        ("CREWAI_TRACING_ENABLED", "false"),
        ("OTEL_SDK_DISABLED", "true"),
        ("OPENAI_API_KEY", "placeholder"),
    ):
        monkeypatch.setenv(name, value)
    for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise OSError("network is blocked in this test")

    connect, resolve = socket.socket.connect, socket.getaddrinfo

    def guarded_connect(sock, address):
        # asyncio's own self-pipe, or this test's model server
        if sock.family == socket.AF_UNIX or address[1] in _LOOPBACK_PORTS:
            return connect(sock, address)
        return refuse(address)

    def guarded_getaddrinfo(host, port, *args, **kwargs):
        if port in _LOOPBACK_PORTS:
            return resolve(host, port, *args, **kwargs)
        return refuse(host, port)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    litellm = pytest.importorskip("litellm")
    monkeypatch.setattr(litellm, "client_session", None)
    monkeypatch.setattr(litellm, "aclient_session", None)
    monkeypatch.setattr(litellm, "num_retries", 0)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield litellm
    litellm.in_memory_llm_clients_cache.flush_cache()
    assert attempts == []


def _upstream_sessions(litellm, text):
    """Point litellm at an in-process upstream that answers ``text``."""
    import httpx

    def handle(request):
        return httpx.Response(
            200, content=_completion(text), headers={"content-type": "application/json"}
        )

    litellm.client_session = httpx.Client(transport=httpx.MockTransport(handle))
    litellm.aclient_session = httpx.AsyncClient(transport=httpx.MockTransport(handle))


@pytest.mark.parametrize("used_before_bind", [False, True], ids=["fresh", "used-before-bind"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_real_litellm_records_and_replays_through_bind(real_litellm, is_async, used_before_bind):
    pytest.importorskip("crewai")
    from crewai import LLM

    async def session():
        llm = LLM(model="gpt-4o", is_litellm=True)

        async def ask():
            return await llm.acall("hi") if is_async else llm.call("hi")

        tape = Tape()
        _upstream_sessions(real_litellm, "from the tape")
        adapter = CrewAIAdapter()
        adapter.bind(real_litellm, tape, mode="record", patch_uuid=False)
        assert await ask() == "from the tape"
        adapter.teardown()

        real_litellm.client_session = real_litellm.aclient_session = None
        real_litellm.in_memory_llm_clients_cache.flush_cache()
        if used_before_bind:
            _upstream_sessions(real_litellm, "live")
            assert await ask() == "live"

        result = adapter.bind(real_litellm, tape, mode="replay", patch_uuid=False)
        try:
            assert await ask() == "from the tape"
            transport = result.async_transport if is_async else result.transport
            assert transport.matched == 1
        finally:
            adapter.teardown()

    asyncio.run(session())


def test_real_crew_replays_and_every_step_has_outputs(real_litellm):
    pytest.importorskip("crewai")
    from crewai import LLM, Agent, Crew, Task
    from crewai.events import crewai_event_bus

    tape = Tape()
    for _ in range(2):
        tape.append_exchange(b"x", _completion("Final Answer: tape says hi"))
    adapter = CrewAIAdapter()
    with crewai_event_bus.scoped_handlers():
        listener = make_event_listener()
        result = adapter.bind(
            real_litellm, tape, mode="replay", patch_uuid=False, matcher=_AnyRequestMatcher()
        )
        try:
            agent = Agent(
                role="r", goal="g", backstory="b", llm=LLM(model="gpt-4o", is_litellm=True)
            )
            tasks = [
                Task(description=name, expected_output="x", agent=agent) for name in ("d1", "d2")
            ]
            assert str(Crew(agents=[agent], tasks=tasks).kickoff()) == "tape says hi"
            crewai_event_bus.flush()
        finally:
            adapter.teardown()
    assert result.transport.matched == 2
    steps = list(listener.dag)
    assert sorted(s.kind for s in steps) == ["agent", "agent", "crew", "llm", "llm", "task", "task"]
    assert [s.kind for s in steps if s.outputs is None] == []


# ── replay refuses model calls that go around the sessions ───────────────────

_DEAD = "http://127.0.0.1:9"


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "path",
    [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1beta/models/m:generateContent",
        "/ml/v1/text/chat",
        "/ml/v1/text/generation_stream",
        "/v1/projects/p/models/m:predict",
        "/v1/projects/p/models/m:serverStreamingPredict",
        "/endpoints/e/invocations",
        "/endpoints/e/invocations-response-stream",
    ],
)
def test_replay_refuses_a_model_call_on_a_real_transport_until_teardown(path, is_async):
    def post():
        if not is_async:
            with httpx.Client(trust_env=False) as client:
                return client.post(_DEAD + path)

        async def go():
            async with httpx.AsyncClient(trust_env=False) as client:
                return await client.post(_DEAD + path)

        return asyncio.run(go())

    original = httpx.HTTPTransport.handle_request
    adapter = CrewAIAdapter()
    adapter.bind(_fake_litellm_module(), Tape(), mode="replay", patch_uuid=False)
    adapter.bind(_fake_litellm_module(), Tape(), mode="replay", patch_uuid=False)
    try:
        with pytest.raises(RuntimeError, match="was refused"):
            post()
        with pytest.raises(httpx.ConnectError), httpx.Client(trust_env=False) as client:
            client.post(_DEAD + "/a-tools-own-endpoint")
    finally:
        adapter.teardown()
    assert httpx.HTTPTransport.handle_request is original
    with pytest.raises(httpx.ConnectError):
        post()


_LOOPBACK_PORTS: set[int] = set()


@pytest.fixture
def loopback(monkeypatch):
    """A loopback model server answering every POST with a chat completion, or
    with the next body queued in ``replies``."""
    for name in ("NO_PROXY", "no_proxy"):  # default clients read the proxy variables
        monkeypatch.setenv(name, "127.0.0.1")
    served, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            served.append((self.path, self.headers.get("x-mine")))
            body = replies.pop(0) if replies else _completion("from the server")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    _LOOPBACK_PORTS.add(server.server_address[1])
    yield f"http://127.0.0.1:{server.server_address[1]}", served, replies
    _LOOPBACK_PORTS.discard(server.server_address[1])
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("own_session", [False, True], ids=["default", "own-session"])
def test_record_sends_through_the_sessions_litellm_would_use(loopback, own_session):
    url, served, _ = loopback
    litellm = _fake_litellm_module()
    litellm.client_session = litellm.aclient_session = None
    if own_session:
        litellm.client_session = httpx.Client(headers={"x-mine": "1"}, trust_env=False)
        litellm.aclient_session = httpx.AsyncClient(headers={"x-mine": "1"}, trust_env=False)
    tape, adapter = Tape(), CrewAIAdapter()

    async def post():
        return await litellm.aclient_session.post(url + "/v1/chat/completions", content=b"{}")

    adapter.bind(litellm, tape, mode="record")
    try:
        litellm.client_session.post(url + "/v1/chat/completions", content=b"{}")
        assert asyncio.run(post()).status_code == 200
        assert uuid.uuid4().hex == tape.draws[-1][1]
    finally:
        adapter.teardown()
    assert len(tape.exchanges) == len(served) == 2
    assert served[0][1] == ("1" if own_session else None)


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "model", ["gpt-4o", "anthropic/claude-sonnet-4-5-litellm"], ids=["native", "other-provider"]
)
def test_real_uncaptured_providers_are_refused_in_replay(
    real_litellm, monkeypatch, model, is_async
):
    pytest.importorskip("crewai")
    from crewai import LLM

    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder")
    adapter = CrewAIAdapter()
    adapter.bind(real_litellm, Tape(), mode="replay", patch_uuid=False)
    try:
        llm = LLM(model=model, is_litellm=model != "gpt-4o")
        with pytest.raises(Exception) as info:  # each SDK wraps it its own way
            asyncio.run(llm.acall("hi")) if is_async else llm.call("hi")
    finally:
        adapter.teardown()
    assert "was refused" in _chain(info.value)


def _chain(error):
    seen = []
    while error is not None:
        seen.append(repr(error))
        error = error.__cause__ or error.__context__
    return " <- ".join(seen)


def test_real_crew_with_a_tool_records_and_replays_with_default_arguments(
    real_litellm, loopback, monkeypatch
):
    pytest.importorskip("crewai")
    from crewai import LLM, Agent, Crew, Task
    from crewai.tools import tool

    url, served, replies = loopback
    call = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    tool_call = json.loads(_completion(""))
    tool_call["choices"][0]["message"] = {
        "role": "assistant",
        "content": None,
        "tool_calls": [call],
    }
    tool_call["choices"][0]["finish_reason"] = "tool_calls"
    replies.append(json.dumps(tool_call).encode())
    monkeypatch.setenv("OPENAI_API_BASE", url + "/v1")

    @tool("lookup")
    def lookup() -> str:
        """Look something up."""
        return "found"

    def kickoff():
        agent = Agent(
            role="r",
            goal="g",
            backstory="b",
            tools=[lookup],
            llm=LLM(model="gpt-4o", is_litellm=True),
        )
        task = Task(description="d", expected_output="x", agent=agent)
        return str(Crew(agents=[agent], tasks=[task]).kickoff())

    tape = Tape()
    for mode in ("record", "replay"):
        adapter = CrewAIAdapter()
        result = adapter.bind(real_litellm, tape, mode=mode)
        try:
            assert kickoff() == "from the server"
        finally:
            adapter.teardown()
    assert len(served) == len(tape.exchanges) == 2
    assert result.transport.fully_consumed()
    assert result.nondet.fully_consumed()


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("replay_between", [False, True])
def test_real_litellm_records_twice_without_touching_the_first_tape(
    real_litellm, loopback, replay_between, is_async
):
    url, served, _ = loopback

    def call():
        ask = {
            "model": "openai/gpt-4o",
            "api_base": url + "/v1",
            "messages": [{"role": "user", "content": "hi"}],
        }
        if is_async:
            return asyncio.run(real_litellm.acompletion(**ask))
        return real_litellm.completion(**ask)

    def run(tape, mode):
        adapter = CrewAIAdapter()
        adapter.bind(real_litellm, tape, mode=mode)
        try:
            assert call().choices[0].message.content == "from the server"
        finally:
            adapter.teardown()

    real_litellm.client_session = real_litellm.aclient_session = None
    first, second = Tape(), Tape()
    run(first, "record")
    if replay_between:
        run(first, "replay")
    run(second, "record")
    assert (len(first.exchanges), len(second.exchanges), len(served)) == (1, 1, 2)
    call()  # litellm is global: later calls must not land on a finished tape
    assert (len(first.exchanges), len(second.exchanges)) == (1, 1)


def test_replay_leaves_a_requests_adapter_that_forwards_positionally_alone(loopback):
    requests = pytest.importorskip("requests")
    url, served, _ = loopback

    class Forwarding(requests.adapters.HTTPAdapter):
        def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):
            return super().send(request, stream, timeout, verify, cert, proxies)

    adapter = CrewAIAdapter()
    adapter.bind(_fake_litellm_module(), Tape(), mode="replay", patch_uuid=False)
    try:
        with requests.Session() as session:
            session.mount("http://", Forwarding())
            assert session.post(url + "/tool", data=b"{}").status_code == 200
    finally:
        adapter.teardown()
    assert len(served) == 1


def test_guards_torn_down_out_of_order_leave_nothing_refusing():
    first, second = CrewAIAdapter(), CrewAIAdapter()
    for adapter in (first, second):
        adapter.bind(_fake_litellm_module(), Tape(), mode="replay", patch_uuid=False)
    first.teardown()
    with pytest.raises(RuntimeError, match="was refused"), httpx.Client(trust_env=False) as client:
        client.post(_DEAD + "/v1/messages")
    second.teardown()
    with pytest.raises(httpx.ConnectError), httpx.Client(trust_env=False) as client:
        client.post(_DEAD + "/v1/messages")
