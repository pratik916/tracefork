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
import functools
import json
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

try:  # the flavour build_http_clients picks: real httpx when installed
    import httpx
except ImportError:
    import httpx2 as httpx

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


@pytest.mark.parametrize(
    "target",
    [object(), type("FakeAgent", (), {"model": "gemini-2.5-flash"})()],
    ids=["unknown-object", "unresolved-string-model"],
)
def test_bind_replay_raises_when_there_is_nothing_to_bind(target):
    real_uuid4 = uuid.uuid4
    with pytest.raises(RuntimeError, match="live API"):
        AdkAdapter().bind(target, Tape(), mode="replay")
    assert uuid.uuid4 is real_uuid4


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


def test_bind_replay_raises_naming_the_agents_it_could_not_bind():
    other = _SdkLikeAgent("uses-another-provider", model=object())
    root = _SdkLikeAgent("root", sub_agents=[other])
    with pytest.raises(RuntimeError, match="uses-another-provider"):
        AdkAdapter().bind(root, Tape(), mode="replay")
    assert _api(root)._async_httpx_client is None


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


# ── every client keeps its own network settings while recording ─────────────────


def _upstream(name, seen):
    def handle(request):
        seen.append(name)
        return httpx.Response(200, content=name.encode())

    return httpx.MockTransport(handle)


def _slow_upstream(name, seen):
    async def handle(request):
        await asyncio.sleep(0.01)
        seen.append(name)
        return httpx.Response(200, content=name.encode())

    return httpx.MockTransport(handle)


class _ConfiguredApiClient(_SdkLikeApiClient):
    """A client with its own transports, as a proxy or client certificate gives."""

    def __init__(self, name, seen):
        super().__init__()
        self._httpx_client = httpx.Client(transport=_upstream(name, seen), headers={"x-who": name})
        self._async_httpx_client = httpx.AsyncClient(transport=_slow_upstream(name, seen))


def _two_agents(seen):
    first, second = _SdkLikeGemini(), _SdkLikeGemini()
    first.api_client._api_client = _ConfiguredApiClient("first", seen)
    second.api_client._api_client = _ConfiguredApiClient("second", seen)
    sub = _SdkLikeAgent("sub", model=second)
    return _SdkLikeAgent("root", model=first, sub_agents=[sub]), sub


def test_record_sends_each_agents_calls_through_its_own_client():
    seen = []
    root, sub = _two_agents(seen)
    tape, adapter = Tape(), AdkAdapter()
    adapter.bind(root, tape, mode="record", patch_uuid=False)
    assert _api(sub).send() == b"second"
    assert _api(root).send() == b"first"
    assert asyncio.run(_api(sub).asend()) == b"second"
    assert _api(sub)._httpx_client.headers["x-who"] == "second"
    assert seen == ["second", "first", "second"]
    assert [response for _, response in tape.exchanges] == [b"second", b"first", b"second"]

    # Recording again must reach the clients directly, not through the first tape.
    again = Tape()
    adapter.bind(root, again, mode="record", patch_uuid=False)
    assert _api(sub).send() == b"second"
    assert (len(tape.exchanges), len(again.exchanges)) == (3, 1)

    adapter.bind(root, tape, mode="replay", patch_uuid=False)
    assert [_api(sub).send(), _api(root).send()] == [b"second", b"first"]
    third = Tape()
    adapter.bind(root, third, mode="record", patch_uuid=False)
    assert _api(sub).send() == b"second"
    assert len(third.exchanges) == 1


def test_record_keeps_concurrent_calls_from_two_clients_in_one_batch():
    root, sub = _two_agents([])
    tape, adapter = Tape(), AdkAdapter()
    adapter.bind(root, tape, mode="record", patch_uuid=False)

    async def both():
        return await asyncio.gather(_api(root).asend(), _api(sub).asend())

    recorded = asyncio.run(both())
    assert len(tape.async_batches) == 1
    adapter.bind(root, tape, mode="replay", patch_uuid=False)
    assert asyncio.run(both()) == recorded


# ── everything a Runner, App or Workflow holds is bound ─────────────────────────


def _runner(agent):
    return SimpleNamespace(app=SimpleNamespace(root_agent=agent), agent=agent)


def _app(agent):
    return SimpleNamespace(root_agent=agent)


def _workflow(agent):
    worker = SimpleNamespace(_node=agent)
    return SimpleNamespace(graph=SimpleNamespace(nodes=[worker]))


def _tool_node(agent):
    return SimpleNamespace(tool=SimpleNamespace(agent=agent))


def _compaction(agent):
    summarizer = SimpleNamespace(_llm=agent.model)
    return SimpleNamespace(events_compaction_config=SimpleNamespace(summarizer=summarizer))


@pytest.mark.parametrize("wrap", [_runner, _app, _workflow, _tool_node, _compaction])
def test_bind_reaches_the_models_inside_a_container(wrap):
    agent = _SdkLikeAgent(model=_SdkLikeGemini())
    adapter = AdkAdapter()
    result = adapter.bind(wrap(agent), _replay_tape(), mode="replay", patch_uuid=False)
    assert result.injected_fields == ("_httpx_client", "_async_httpx_client")
    assert _api(agent).send() == _RESPONSE


# ── a chat-completions ApigeeLlm posts through its own client ───────────────────


class _CompletionsClient:
    _base_url = "http://127.0.0.1:9"
    _headers = {"authorization": "Bearer mine"}


class _SdkLikeApigee(_SdkLikeGemini):
    def __init__(self, api_type="chat_completions"):
        super().__init__()
        self._api_type = api_type

    @functools.cached_property
    def _completions_http_client(self):
        return _CompletionsClient()

    async def post(self):
        client = self._completions_http_client._client
        return (await client.post(f"{client.base_url}/chat/completions", content=_REQUEST)).content


@pytest.mark.parametrize("wrap", [lambda m: m, lambda m: _SdkLikeAgent(model=m)])
def test_bind_replay_keeps_a_completions_model_on_the_tape(wrap):
    model = _SdkLikeApigee()
    adapter = AdkAdapter()
    result = adapter.bind(wrap(model), _replay_tape(), mode="replay", patch_uuid=False)
    assert result.injected_fields == ("_completions_http_client._client",)
    assert asyncio.run(model.post()) == _RESPONSE
    assert result.async_transport.matched == 1


def test_bind_record_sends_a_completions_model_through_its_own_client():
    seen = []
    model = _SdkLikeApigee()
    model._completions_http_client._client = httpx.AsyncClient(
        transport=_slow_upstream("mine", seen)
    )
    tape = Tape()
    AdkAdapter().bind(model, tape, mode="record", patch_uuid=False)
    assert asyncio.run(model.post()) == b"mine"
    assert seen == ["mine"] and len(tape.exchanges) == 1
    assert model._completions_http_client._client.headers["authorization"] == "Bearer mine"


def test_bind_leaves_a_genai_mode_apigee_model_on_its_genai_client():
    model = _SdkLikeApigee(api_type="genai")
    result = AdkAdapter().bind(model, _replay_tape(), mode="replay", patch_uuid=False)
    assert result.injected_fields == ("_httpx_client", "_async_httpx_client")


# ── Vertex AI replay must not refresh credentials ───────────────────────────────


class _VertexApiClient(_SdkLikeApiClient):
    vertexai = True

    def _access_token(self):
        return "fetched"

    async def _async_access_token(self):
        return "fetched"


def test_bind_replay_does_not_fetch_a_vertex_token_and_record_does():
    holder = _VertexApiClient()
    holder._httpx_client = holder._async_httpx_client = SimpleNamespace(_transport=object())
    adapter = AdkAdapter()
    adapter.bind(holder, Tape(), mode="replay", patch_uuid=False)
    assert holder._access_token() == "tracefork-replay"
    assert asyncio.run(holder._async_access_token()) == "tracefork-replay"
    adapter.bind(holder, Tape(), mode="record", patch_uuid=False)
    assert holder._access_token() == "fetched"
    assert asyncio.run(holder._async_access_token()) == "fetched"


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


def test_real_apigee_completions_model_stays_on_the_tape(real_adk):
    import httpx
    from google.adk.agents import LlmAgent
    from google.adk.models.apigee_llm import ApigeeLlm
    from google.adk.runners import InMemoryRunner

    from tracefork.providers import get_adapter

    def agent():
        model = ApigeeLlm(model="apigee/openai/gpt-4o", proxy_url="http://127.0.0.1:9")
        return LlmAgent(name="r", model=model)

    body = get_adapter("openai").build_text_response("from the tape", model="gpt-4o")
    recording = agent()
    completions = recording.model._completions_http_client
    completions._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    )
    tape = Tape()
    for mode, target in (("record", recording), ("replay", agent())):
        adapter = AdkAdapter()
        result = adapter.bind(InMemoryRunner(agent=target, app_name="a"), tape, mode=mode)
        try:
            assert _run_runner(target) == ["from the tape"]
        finally:
            adapter.teardown()
    assert result.async_transport.matched == 1


def _run_runner(agent):
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    async def run():
        runner = InMemoryRunner(agent=agent, app_name="a")
        session = await runner.session_service.create_session(app_name="a", user_id="u")
        message = types.Content(role="user", parts=[types.Part(text="hi")])
        return [
            part.text
            async for event in runner.run_async(
                user_id="u", session_id=session.id, new_message=message
            )
            if event.content
            for part in event.content.parts
            if part.text
        ]

    return asyncio.run(run())


def _tool_call_body():
    return json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"functionCall": {"name": "lookup", "args": {}}}],
                    },
                    "finishReason": "STOP",
                }
            ]
        }
    ).encode()


def test_real_adk_tool_run_records_and_replays_with_default_arguments(real_adk):
    import httpx
    from google import genai
    from google.adk.agents import LlmAgent
    from google.adk.models import Gemini
    from google.genai import types

    served = [_tool_call_body(), _gemini_body()]

    async def upstream(request):
        return httpx.Response(
            200, content=served.pop(0), headers={"content-type": "application/json"}
        )

    def lookup() -> str:
        """Look something up."""
        return uuid.uuid4().hex

    tape = Tape()
    for mode in ("record", "replay"):
        model = Gemini(model="gemini-2.0-flash")
        if mode == "record":
            options = types.HttpOptions(
                async_client_args={"transport": httpx.MockTransport(upstream)}
            )
            model.__dict__["api_client"] = genai.Client(http_options=options)
        agent = LlmAgent(name="r", model=model, tools=[lookup])
        adapter = AdkAdapter()
        result = adapter.bind(agent, tape, mode=mode)
        try:
            assert _run_runner(agent) == ["hello from tape"]
        finally:
            adapter.teardown()
    assert "uuid" in {kind for kind, _ in tape.draws}
    assert result.async_transport.fully_consumed()
    assert result.nondet.fully_consumed()


@pytest.mark.parametrize("wrapper", ["runner", "app", "workflow"])
def test_real_adk_containers_are_bound(real_adk, wrapper):
    from google.adk.agents import LlmAgent
    from google.adk.apps import App
    from google.adk.runners import InMemoryRunner
    from google.adk.workflow import START, Workflow

    agent = LlmAgent(name="r", model="gemini-2.0-flash")
    if wrapper == "workflow":
        target = Workflow(name="w", edges=[(START, agent)])
    elif wrapper == "app":
        target = App(name="a", root_agent=agent)
    else:
        target = InMemoryRunner(agent=agent, app_name="a")
    adapter = AdkAdapter()
    result = adapter.bind(target, Tape(), mode="replay", patch_uuid=False)
    nodes = target.graph.nodes if wrapper == "workflow" else [agent]
    models = [n.canonical_model for n in nodes if hasattr(n, "canonical_model")]
    assert models
    for model in models:
        assert model.api_client._api_client._async_httpx_client is result.http_async_client


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_real_vertex_replay_never_refreshes_credentials(real_adk, is_async):
    from google import genai
    from google.auth.credentials import Credentials

    class Expired(Credentials):
        def refresh(self, request):
            raise AssertionError("replay tried to refresh Google credentials")

    client = genai.Client(vertexai=True, project="p", location="us-central1", credentials=Expired())
    tape = _replay_tape(_gemini_body())
    AdkAdapter().bind(client, tape, mode="replay", patch_uuid=False, matcher=_AnyRequestMatcher())
    kwargs = {"model": "gemini-2.0-flash", "contents": "hi"}
    if is_async:
        response = asyncio.run(client.aio.models.generate_content(**kwargs))
    else:
        response = client.models.generate_content(**kwargs)
    assert response.text == "hello from tape"


def test_real_genai_record_keeps_each_clients_proxy_mounts(real_adk):
    import httpx
    from google import genai
    from google.genai import types

    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(
            200, content=_gemini_body(), headers={"content-type": "application/json"}
        )

    mounts = {"https://": httpx.MockTransport(handler)}
    client = genai.Client(http_options=types.HttpOptions(client_args={"mounts": mounts}))
    AdkAdapter().bind(client, Tape(), mode="record", patch_uuid=False)
    client.models.generate_content(model="gemini-2.0-flash", contents="hi")
    assert seen == ["generativelanguage.googleapis.com"]
