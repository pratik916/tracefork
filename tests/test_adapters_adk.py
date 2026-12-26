"""Google ADK adapter — offline, no framework installed.

The framework-facing thin wrapper (``BasePlugin`` subclass) needs the real
``google-adk`` package and is covered by a ``pytest.importorskip`` block that
skips cleanly when absent. Everything that must work with NO framework
installed — the candidate-path injection into a duck-typed google-genai
``BaseApiClient``, the replay flow through the bound httpx2 transport, the
neutral event core, the event dispatch, and the availability guards — is
driven here with synthetic objects (``bind`` never imports ``google.adk`` or
``google.genai`` at all; it is duck-typed).
"""

import asyncio
import socket
import uuid
from types import SimpleNamespace

import pytest

from tracefork.adapters.adk import (
    AdkAdapter,
    TraceforkAdkCore,
    adk_available,
    make_plugin,
    require_adk,
)
from tracefork.nondet import DivergenceError, ReplayNondet, find_divergence
from tracefork.tape import Tape
from tracefork.transport import TraceforkTransport

# ── fake google-genai object graph (mimics BaseApiClient/Client/Gemini/LlmAgent) ─


class _FakeBaseApiClient:
    """Mimics ``google.genai._api_client.BaseApiClient``: plain instance attrs
    ``_httpx_client`` (sync) / ``_async_httpx_client`` (async)."""

    def __init__(self):
        self._httpx_client = None
        self._async_httpx_client = None


class _FakeGenaiClient:
    """Mimics ``google.genai.Client``: wraps a ``BaseApiClient`` under ``_api_client``."""

    def __init__(self):
        self._api_client = _FakeBaseApiClient()


class _FakeGemini:
    """Mimics an ADK ``Gemini`` model wrapper: ``.api_client`` -> a genai ``Client``."""

    def __init__(self):
        self.api_client = _FakeGenaiClient()


class _FakeLlmAgent:
    """Mimics an ADK ``LlmAgent`` whose ``.model`` already holds a resolved ``Gemini``."""

    def __init__(self):
        self.model = _FakeGemini()


# ── bind: candidate-path injection into the genai BaseApiClient ─────────────────


def test_bind_injects_into_bare_base_api_client():
    """Path (): target itself is the BaseApiClient-shaped object."""
    tape = Tape()
    holder = _FakeBaseApiClient()
    adapter = AdkAdapter()
    result = adapter.bind(holder, tape, mode="replay", patch_uuid=False)
    try:
        assert set(result.injected_fields) == {"_httpx_client", "_async_httpx_client"}
        assert holder._httpx_client is result.http_client
        assert holder._async_httpx_client is result.http_async_client
        assert result.notes == ""
        assert isinstance(result.transport, TraceforkTransport)
    finally:
        adapter.teardown()


def test_bind_injects_via_genai_client_path():
    """Path (_api_client,): target is a genai.Client."""
    tape = Tape()
    client = _FakeGenaiClient()
    adapter = AdkAdapter()
    result = adapter.bind(client, tape, mode="replay", patch_uuid=False)
    try:
        assert client._api_client._httpx_client is result.http_client
        assert client._api_client._async_httpx_client is result.http_async_client
    finally:
        adapter.teardown()


def test_bind_injects_via_gemini_wrapper_path():
    """Path (api_client, _api_client): target is an ADK Gemini model wrapper."""
    tape = Tape()
    gemini = _FakeGemini()
    adapter = AdkAdapter()
    result = adapter.bind(gemini, tape, mode="replay", patch_uuid=False)
    try:
        assert gemini.api_client._api_client._httpx_client is result.http_client
        assert gemini.api_client._api_client._async_httpx_client is result.http_async_client
    finally:
        adapter.teardown()


def test_bind_injects_via_llm_agent_path():
    """Path (model, api_client, _api_client): target is an LlmAgent-shaped object."""
    tape = Tape()
    agent = _FakeLlmAgent()
    adapter = AdkAdapter()
    result = adapter.bind(agent, tape, mode="replay", patch_uuid=False)
    try:
        held = agent.model.api_client._api_client
        assert held._httpx_client is result.http_client
        assert held._async_httpx_client is result.http_async_client
    finally:
        adapter.teardown()


def test_bind_unknown_target_reports_notes():
    adapter = AdkAdapter()
    result = adapter.bind(object(), Tape(), mode="replay", patch_uuid=False)
    try:
        assert result.injected_fields == ()
        assert "nothing was injected" in result.notes
    finally:
        adapter.teardown()


def test_bind_llm_agent_with_unresolved_string_model_reports_notes():
    """An LlmAgent whose .model is still a plain string (not yet resolved to a
    Gemini instance) has no candidate path to a BaseApiClient — honest degrade."""
    adapter = AdkAdapter()
    agent = type("FakeAgent", (), {"model": "gemini-2.5-flash"})()
    result = adapter.bind(agent, Tape(), mode="replay", patch_uuid=False)
    try:
        assert result.injected_fields == ()
        assert "nothing was injected" in result.notes
    finally:
        adapter.teardown()


def test_bind_replay_serves_recorded_bytes_bit_exact():
    """The marquee: a run bound in replay mode serves tape bytes for $0, and a
    request that diverges from the tape is caught (proof, not assertion)."""
    tape = Tape()
    tape.append_exchange(
        b'{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}', b'{"candidates":[]}'
    )
    holder = _FakeBaseApiClient()
    adapter = AdkAdapter()
    adapter.bind(holder, tape, mode="replay", patch_uuid=False)
    try:
        resp = holder._httpx_client.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
            content=b'{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}',
        )
        assert resp.status_code == 200
        assert resp.content == b'{"candidates":[]}'
    finally:
        adapter.teardown()


def test_bind_replay_divergence_on_mismatched_request():
    tape = Tape()
    tape.append_exchange(b"RECORDED", b"RESP")
    holder = _FakeBaseApiClient()
    adapter = AdkAdapter()
    result = adapter.bind(holder, tape, mode="replay", patch_uuid=False)
    try:
        with pytest.raises(DivergenceError):
            result.http_client.post(
                "https://generativelanguage.googleapis.com/v1beta/models/x:generateContent",
                content=b"DIFFERENT",
            )
    finally:
        adapter.teardown()


def test_bind_replay_installs_uuid_patch_and_teardown_restores():
    tape = Tape()
    tape.draws = [("uuid", "0" * 32), ("uuid", "1" * 32)]
    holder = _FakeBaseApiClient()
    adapter = AdkAdapter()
    result = adapter.bind(holder, tape, mode="replay")  # patch_uuid defaults True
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
    holder = _FakeBaseApiClient()
    adapter = AdkAdapter()
    result = adapter.bind(holder, tape, mode="replay", nondet=supplied)
    try:
        assert result.nondet is supplied
        assert uuid.uuid4().hex == "f" * 32
    finally:
        adapter.teardown()


# ── replay must never leave the httpx path ──────────────────────────────────────
#
# google-genai picks aiohttp over httpx for async calls whenever aiohttp is
# importable and no custom async transport is configured. The fake below copies
# that rule, so these run with neither package's real client installed.

_REQUEST = b'{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}'
_RESPONSE = b'{"candidates":[]}'
_URL = "https://generativelanguage.googleapis.com/v1beta/models/m:generateContent"


class _SdkLikeApiClient(_FakeBaseApiClient):
    """``BaseApiClient`` with ``_http_options`` and the SDK's aiohttp rule."""

    def __init__(self, async_client_args=None):
        super().__init__()
        self._http_options = SimpleNamespace(
            client_args=None, async_client_args=async_client_args, httpx_async_client=None
        )

    def _use_aiohttp(self):
        args = self._http_options.async_client_args or {}
        return args.get("transport") is None and self._http_options.httpx_async_client is None

    def _use_google_auth_sync(self):  # the Vertex mTLS rule
        return not self._http_options.client_args

    def send(self):
        if self._use_google_auth_sync():
            pytest.fail("google-auth session chosen: this request would reach the live API")
        return self._httpx_client.post(_URL, content=_REQUEST).content

    async def asend(self):
        if self._use_aiohttp():
            pytest.fail("aiohttp path chosen: this request would reach the live API")
        return (await self._async_httpx_client.post(_URL, content=_REQUEST)).content


class _SdkLikeGenaiClient:
    def __init__(self, api_client=None):
        self._api_client = api_client or _SdkLikeApiClient()
        self._nextgen_client_instance = self._interactions = None
        self._webhooks = self._agents = None
        self._aio = SimpleNamespace(
            _nextgen_client_instance=None, _interactions=None, _webhooks=None, _agents=None
        )


class _SdkLikeGemini:
    def __init__(self):
        self.api_client = _SdkLikeGenaiClient()


class _SdkLikeAgent:
    """ADK ``LlmAgent`` shape: ``canonical_model`` builds a new model on every
    access while ``model`` is a string, and inherits from the parent when empty."""

    def __init__(self, name="a", model="gemini-x", sub_agents=(), tools=()):
        self.name = name
        self.model = model
        self.parent_agent = None
        self.sub_agents = list(sub_agents)
        self.tools = list(tools)
        for child in self.sub_agents:
            child.parent_agent = self

    @property
    def canonical_model(self):
        if not isinstance(self.model, str):
            return self.model
        if not self.model and self.parent_agent is not None:
            return self.parent_agent.canonical_model
        return _SdkLikeGemini()


def _api(agent_or_model):
    model = getattr(agent_or_model, "model", agent_or_model)
    return model.api_client._api_client


class _AnyRequestMatcher:
    """Matches any request, for runs whose body the framework composes itself."""

    name = "any"

    def stored_request(self, request):
        return request.content

    def stored_fingerprint(self, request_bytes):
        return "x"

    def live_fingerprint(self, request):
        return "x"


def _replay_tape(response=_RESPONSE):
    tape = Tape()
    tape.append_exchange(_REQUEST, response)
    return tape


@pytest.mark.parametrize(
    ("make_target", "holder_of"),
    [
        (_SdkLikeGenaiClient, lambda t: t._api_client),
        (_SdkLikeGemini, _api),
        (lambda: _SdkLikeAgent(model=_SdkLikeGemini()), _api),
        (_SdkLikeAgent, _api),
        (lambda: _SdkLikeAgent(model=""), _api),
    ],
    ids=["client", "gemini", "agent-with-gemini", "agent-with-string", "agent-without-model"],
)
def test_bind_replay_serves_tape_sync_and_async_without_aiohttp(make_target, holder_of):
    target = make_target()
    adapter = AdkAdapter()
    result = adapter.bind(target, _replay_tape(), mode="replay", patch_uuid=False)
    try:
        holder = holder_of(target)
        assert holder.send() == _RESPONSE
        assert asyncio.run(holder.asend()) == _RESPONSE
        assert holder._http_options.client_args["transport"] is result.transport
        assert holder._http_options.async_client_args["transport"] is result.async_transport
    finally:
        adapter.teardown()


def test_bind_covers_sub_agents_inherited_models_agent_tools_and_cycles():
    inherits = _SdkLikeAgent("inherits", model="")
    sub = _SdkLikeAgent("sub")
    tool_agent = _SdkLikeAgent("tool")
    root = _SdkLikeAgent(
        "root", sub_agents=[sub, inherits], tools=[SimpleNamespace(agent=tool_agent), len]
    )
    sub.sub_agents.append(root)  # a cycle must terminate
    adapter = AdkAdapter()
    result = adapter.bind(root, _replay_tape(), mode="replay", patch_uuid=False)
    try:
        for agent in (root, sub, inherits, tool_agent):
            assert _api(agent)._async_httpx_client is result.http_async_client, agent.name
        assert inherits.model is root.model
        assert result.injected_fields == ("_httpx_client", "_async_httpx_client")
        assert result.notes == ""
    finally:
        adapter.teardown()


def test_bind_names_the_agents_it_could_not_bind():
    other = _SdkLikeAgent("uses-another-provider", model=object())
    adapter = AdkAdapter()
    result = adapter.bind(
        _SdkLikeAgent("root", sub_agents=[other]), Tape(), mode="replay", patch_uuid=False
    )
    try:
        assert result.injected_fields
        assert "uses-another-provider" in result.notes
    finally:
        adapter.teardown()


def test_bind_drops_cached_resources_that_hold_the_old_clients():
    client = _SdkLikeGenaiClient()
    for owner in (client, client._aio):
        owner._nextgen_client_instance = owner._interactions = object()
        owner._webhooks = owner._agents = object()
    adapter = AdkAdapter()
    adapter.bind(client, Tape(), mode="replay", patch_uuid=False)
    try:
        for owner in (client, client._aio):
            assert owner._nextgen_client_instance is None
            assert owner._interactions is None
            assert owner._webhooks is None
            assert owner._agents is None
    finally:
        adapter.teardown()


def test_bind_does_not_mutate_the_callers_client_args():
    mine = {"verify": False}
    client = _SdkLikeGenaiClient(_SdkLikeApiClient(async_client_args=mine))
    adapter = AdkAdapter()
    adapter.bind(client, Tape(), mode="replay", patch_uuid=False)
    try:
        assert mine == {"verify": False}
        assert client._api_client._http_options.async_client_args["verify"] is False
    finally:
        adapter.teardown()


class _StubbornApiClient(_SdkLikeApiClient):
    """An SDK that ignores the custom transport."""

    def __init__(self):
        super().__init__()
        # Record mode needs an inner transport to wrap before the check runs.
        self._httpx_client = self._async_httpx_client = SimpleNamespace(_transport=object())

    def _use_aiohttp(self):
        return True


class _FreshClientGemini:
    """A ``Gemini`` subclass overriding ``api_client`` with a plain property."""

    @property
    def api_client(self):
        return _SdkLikeGenaiClient()


@pytest.mark.parametrize(
    ("target", "match"),
    [
        (_SdkLikeGenaiClient(_StubbornApiClient()), "_use_aiohttp"),
        (_SdkLikeAgent(model=_FreshClientGemini()), "new client on each access"),
    ],
    ids=["aiohttp-still-selected", "uncached-api-client"],
)
@pytest.mark.parametrize("mode", ["replay", "record"])
def test_bind_fails_loudly_when_it_cannot_capture(target, match, mode):
    real_uuid4 = uuid.uuid4
    adapter = AdkAdapter()
    with pytest.raises(RuntimeError, match=match):
        adapter.bind(target, Tape(), mode=mode)
    assert uuid.uuid4 is real_uuid4


# ── on_step: BasePlugin callback event -> Step, building the DAG ────────────────


def test_on_step_builds_dag_across_events():
    adapter = AdkAdapter()
    adapter.on_step({"event": "before_agent_callback", "id": "agent1", "name": "researcher"})
    adapter.on_step(
        {
            "event": "before_model_callback",
            "id": "llm1",
            "parent_id": "agent1",
            "model": "gemini-2.5-flash",
        }
    )
    adapter.on_step({"event": "after_model_callback", "id": "llm1", "outputs": "answer"})
    adapter.on_step({"event": "after_agent_callback", "id": "agent1", "outputs": "final"})

    dag = adapter.dag
    assert [s.step_id for s in dag.steps] == ["agent1", "llm1"]
    llm = dag.by_id("llm1")
    assert llm.kind == "llm"
    assert llm.parent_id == "agent1"
    assert llm.model == "gemini-2.5-flash"
    assert llm.outputs == "answer"
    assert dag.by_id("agent1").outputs == "final"
    assert [s.step_id for s in dag.llm_steps()] == ["llm1"]


def test_on_step_tool_events():
    adapter = AdkAdapter()
    adapter.on_step(
        {"event": "before_tool_callback", "id": "t1", "name": "search", "inputs": {"q": "x"}}
    )
    step = adapter.on_step({"event": "after_tool_callback", "id": "t1", "outputs": {"r": "y"}})
    assert step.kind == "tool"
    assert step.inputs == {"q": "x"}
    assert step.outputs == {"r": "y"}


def test_on_step_unknown_event_is_not_dropped():
    adapter = AdkAdapter()
    step = adapter.on_step({"event": "on_user_message_callback", "id": "u1", "name": "msg"})
    assert step.step_id == "u1"
    assert step.kind == "on_user_message_callback"


def test_on_step_end_event_with_no_matching_start_returns_placeholder():
    adapter = AdkAdapter()
    step = adapter.on_step({"event": "after_tool_callback", "id": "ghost"})
    assert step.step_id == "ghost"
    assert step.kind == "after_tool_callback"


# ── TraceforkAdkCore (direct) ────────────────────────────────────────────────────


def test_event_core_start_end_roundtrip():
    core = TraceforkAdkCore()
    core.start("tool", "t1", name="search")
    core.end("t1", outputs="done")
    step = core.dag.by_id("t1")
    assert step.name == "search"
    assert step.outputs == "done"


def test_event_core_end_without_start_is_none():
    core = TraceforkAdkCore()
    assert core.end("missing") is None


# ── availability guards ─────────────────────────────────────────────────────────


def test_require_adk_matches_availability():
    if adk_available():
        require_adk()
    else:
        with pytest.raises(ImportError, match="adk") as excinfo:
            require_adk()
        assert excinfo.value.__cause__ is not None


def test_make_plugin_guarded_or_builds():
    if not adk_available():
        with pytest.raises(ImportError, match="adk"):
            make_plugin()
    else:  # pragma: no cover - only when google-adk is installed
        plugin = make_plugin()
        assert hasattr(plugin, "dag")


# ── real-framework smoke (skipped cleanly when the framework is absent) ─────────


def test_plugin_registers_with_real_adk():
    pytest.importorskip("google.adk")  # pragma: no cover - needs adk extra
    plugin = make_plugin()  # pragma: no cover
    assert hasattr(plugin, "before_model_callback")  # pragma: no cover


# ── real google-genai / google-adk, with aiohttp reported as importable ─────────


@pytest.fixture
def real_adk(monkeypatch):
    """Real packages, the aiohttp branch switched on, and every socket refused."""
    pytest.importorskip("google.adk")
    from google.genai import _api_client

    monkeypatch.setattr(_api_client, "has_aiohttp", True)
    monkeypatch.setenv("GOOGLE_API_KEY", "placeholder")
    for name in ("GEMINI_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"):
        monkeypatch.delenv(name, raising=False)
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise OSError("network is blocked in this test")

    connect = socket.socket.connect

    def guarded_connect(sock, address):
        if sock.family == socket.AF_UNIX:  # asyncio's own self-pipe
            return connect(sock, address)
        return refuse(address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    yield
    assert attempts == []


def _gemini_body():
    from tracefork.providers import get_adapter

    return get_adapter("gemini").build_text_response(
        "hello from tape", model="gemini-2.0-flash", input_tokens=4, output_tokens=3
    )


def _record():
    """Record one Gemini call through ``bind`` against a fake upstream."""
    import httpx
    from google import genai
    from google.genai import types

    body = _gemini_body()

    def upstream(request):
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    async def aupstream(request):
        return upstream(request)

    client = genai.Client(
        http_options=types.HttpOptions(
            client_args={"transport": httpx.MockTransport(upstream)},
            async_client_args={"transport": httpx.MockTransport(aupstream)},
        )
    )
    tape = Tape()
    adapter = AdkAdapter()
    adapter.bind(client, tape, mode="record", patch_uuid=False)
    try:
        client.models.generate_content(model="gemini-2.0-flash", contents="hi")
    finally:
        adapter.teardown()
    return tape


@pytest.mark.parametrize("kind", ["client", "gemini", "agent"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_real_genai_replays_from_tape(real_adk, kind, is_async):
    from google import genai
    from google.adk.agents import LlmAgent
    from google.adk.models import Gemini

    tape = _record()
    target = {
        "client": genai.Client,
        "gemini": lambda: Gemini(model="gemini-2.0-flash"),
        "agent": lambda: LlmAgent(name="r", model="gemini-2.0-flash"),
    }[kind]()
    adapter = AdkAdapter()
    result = adapter.bind(target, tape, mode="replay", patch_uuid=False)
    try:
        if kind == "client":
            client = target
        else:
            client = (target.model if kind == "agent" else target).api_client
        kwargs = {"model": "gemini-2.0-flash", "contents": "hi"}
        if is_async:
            response = asyncio.run(client.aio.models.generate_content(**kwargs))
            assert result.async_transport.matched == 1
        else:
            response = client.models.generate_content(**kwargs)
            assert result.transport.matched == 1
        assert response.text == "hello from tape"
    finally:
        adapter.teardown()


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("touched_first", [False, True], ids=["fresh", "used-before-bind"])
def test_real_genai_interactions_stay_on_tape(real_adk, is_async, touched_first):
    from google import genai

    client = genai.Client()
    if touched_first:
        client.interactions, client.aio.interactions  # noqa: B018 - populate the caches
    adapter = AdkAdapter()
    adapter.bind(client, Tape(), mode="replay", patch_uuid=False)  # empty tape
    kwargs = {"model": "gemini-2.0-flash", "input": "hi"}
    try:
        with pytest.raises(Exception) as excinfo:
            if is_async:
                asyncio.run(client.aio.interactions.create(**kwargs))
            else:
                client.interactions.create(**kwargs)
        assert find_divergence(excinfo.value) is not None
    finally:
        adapter.teardown()


def test_real_adk_runner_with_a_string_model_agent_replays(real_adk):
    from google.adk.agents import LlmAgent
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    async def run(agent):
        runner = InMemoryRunner(agent=agent, app_name="a")
        session = await runner.session_service.create_session(app_name="a", user_id="u")
        message = types.Content(role="user", parts=[types.Part(text="hi")])
        return [
            event.content.parts[0].text
            async for event in runner.run_async(
                user_id="u", session_id=session.id, new_message=message
            )
            if event.content
        ]

    # The runner's request body is ADK's own, so match by position only.
    agent = LlmAgent(name="r", model="gemini-2.0-flash")
    tape = _replay_tape(_gemini_body())
    adapter = AdkAdapter()
    result = adapter.bind(
        agent, tape, mode="replay", patch_uuid=False, matcher=_AnyRequestMatcher()
    )
    try:
        assert asyncio.run(run(agent)) == ["hello from tape"]
        assert result.async_transport.matched == 1
    finally:
        adapter.teardown()


def test_real_adk_agent_tree_is_bound_throughout(real_adk):
    from google.adk.agents import LlmAgent
    from google.adk.tools.agent_tool import AgentTool

    sub = LlmAgent(name="sub", model="gemini-2.0-flash")
    inherits = LlmAgent(name="inherits")
    tool_agent = LlmAgent(name="tool", model="gemini-2.0-flash")
    root = LlmAgent(
        name="root",
        model="gemini-2.0-flash",
        sub_agents=[sub, inherits],
        tools=[AgentTool(agent=tool_agent)],
    )
    adapter = AdkAdapter()
    result = adapter.bind(root, Tape(), mode="replay", patch_uuid=False)
    try:
        for agent in (root, sub, inherits, tool_agent):
            held = agent.canonical_model.api_client._api_client
            assert held._async_httpx_client is result.http_async_client, agent.name
    finally:
        adapter.teardown()
