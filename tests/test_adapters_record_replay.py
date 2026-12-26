"""Record-then-replay through each adapter with default arguments, offline.

The doubles hold their HTTP client the way the real SDK clients do (under
``_client``) and call ``uuid.uuid4`` directly, as frameworks do.
"""

import sys
import types
import uuid

import httpx2
import pytest

from tracefork.adapters.adk import AdkAdapter
from tracefork.adapters.autogen import AutoGenAdapter
from tracefork.adapters.base import BaseFrameworkAdapter, BindError, build_http_clients
from tracefork.adapters.crewai import CrewAIAdapter
from tracefork.adapters.langchain import LangChainAdapter
from tracefork.adapters.openai_agents import OpenAIAgentsAdapter
from tracefork.adapters.pydantic_ai import PydanticAIAdapter
from tracefork.adapters.shepherd import ShepherdAdapter
from tracefork.nondet import (
    SDK_IDS_PROVENANCE_KEY,
    DivergenceError,
    RecordingNondet,
    UuidPatch,
)
from tracefork.recorder import Recorder
from tracefork.tape import Tape

_REAL_UUID4 = uuid.uuid4
_URL = "https://api.openai.invalid/v1/chat/completions"


def _upstream(request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, content=b'{"ok":true}')


class _SyncSDK:
    """``openai.OpenAI``-shaped: ``_client`` is the HTTP client."""

    chat = types.SimpleNamespace(completions=object())

    def __init__(self, http_client=None):
        self._client = http_client or httpx2.Client(transport=httpx2.MockTransport(_upstream))

    def copy(self, *, http_client):
        assert hasattr(http_client, "close"), "a sync SDK client needs a sync HTTP client"
        return _SyncSDK(http_client)

    async def call(self, body: bytes) -> bytes:
        return self._client.post(_URL, content=body).content


class _AsyncSDK:
    """``openai.AsyncOpenAI``-shaped."""

    chat = types.SimpleNamespace(completions=object())

    def __init__(self, http_client=None):
        self._client = http_client or httpx2.AsyncClient(transport=httpx2.MockTransport(_upstream))

    def copy(self, *, http_client):
        assert hasattr(http_client, "aclose"), "an async SDK client needs an async HTTP client"
        return _AsyncSDK(http_client)

    async def call(self, body: bytes) -> bytes:
        return (await self._client.post(_URL, content=body)).content


class _Holder:
    def __init__(self, client):
        self._client = client


_ADAPTERS = [OpenAIAgentsAdapter, AutoGenAdapter, ShepherdAdapter]


def _bindable(adapter_cls):
    """A minimal target: ADK and CrewAI refuse to replay one they cannot bind."""
    if adapter_cls is AdkAdapter:
        return types.SimpleNamespace(_httpx_client=None, _async_httpx_client=None)
    if adapter_cls is CrewAIAdapter:
        return types.SimpleNamespace(completion=None, acompletion=None)
    return object()


async def _run(holder, prompt: str = "hi") -> bytes:
    body = f'{{"prompt":"{prompt}","id":"{uuid.uuid4().hex}"}}'.encode()
    return await holder._client.call(body)


@pytest.mark.parametrize("sdk", [_SyncSDK, _AsyncSDK])
@pytest.mark.parametrize("adapter_cls", _ADAPTERS)
async def test_one_sided_target_records_then_replays_with_defaults(adapter_cls, sdk):
    tape = Tape()
    adapter, holder = adapter_cls(), _Holder(sdk())
    adapter.bind(holder, tape, mode="record")
    try:
        assert await _run(holder) == b'{"ok":true}'
    finally:
        adapter.teardown()
    assert uuid.uuid4 is _REAL_UUID4
    assert len(tape.exchanges) == 1
    assert [kind for kind, _ in tape.draws] == ["uuid"]
    assert tape.provenance[SDK_IDS_PROVENANCE_KEY] == "true"

    tape = Tape.from_bytes(tape.to_bytes())
    for prompt, diverges in (("hi", False), ("CHANGED", True)):
        adapter, holder = adapter_cls(), _Holder(sdk())
        adapter.bind(holder, tape, mode="replay")
        try:
            if diverges:
                with pytest.raises(DivergenceError):
                    await _run(holder, prompt)
            else:
                assert await _run(holder, prompt) == b'{"ok":true}'
        finally:
            adapter.teardown()


# ── build_http_clients with one side missing ────────────────────────────────


async def test_missing_async_inner_fails_only_when_used():
    tape = Tape()
    sync_c, async_c, _, _ = build_http_clients(
        tape, "record", inner=httpx2.MockTransport(_upstream)
    )
    assert sync_c.post(_URL, content=b"a").content == b'{"ok":true}'
    with pytest.raises(RuntimeError, match="no async client transport"):
        await async_c.post(_URL, content=b"b")
    assert len(tape.exchanges) == 1


async def test_missing_sync_inner_fails_only_when_used():
    tape = Tape()
    sync_c, async_c, _, _ = build_http_clients(
        tape, "record", async_inner=httpx2.MockTransport(_upstream)
    )
    assert (await async_c.post(_URL, content=b"a")).content == b'{"ok":true}'
    with pytest.raises(RuntimeError, match="no sync client transport"):
        sync_c.post(_URL, content=b"b")
    assert len(tape.exchanges) == 1


# ── uuid draws on the adapter seam ──────────────────────────────────────────


def test_record_logs_a_uuid_that_replay_returns_after_a_round_trip():
    tape, adapter = Tape(), BaseFrameworkAdapter()
    source = adapter._bind_nondet(tape, "record", None, True)
    recorded = uuid.uuid4()
    adapter.teardown()
    assert isinstance(source, RecordingNondet)

    adapter = BaseFrameworkAdapter()
    adapter._bind_nondet(Tape.from_bytes(tape.to_bytes()), "replay", None, True)
    try:
        assert uuid.uuid4() == recorded
    finally:
        adapter.teardown()


@pytest.mark.parametrize(
    "adapter_cls", [OpenAIAgentsAdapter, AutoGenAdapter, AdkAdapter, CrewAIAdapter]
)
def test_unmarked_tape_without_uuid_draws_leaves_uuid4_real(adapter_cls):
    tape = Tape()
    tape.append_exchange(b"q", b"a")
    adapter = adapter_cls()
    adapter.bind(_bindable(adapter_cls), tape, mode="replay")
    try:
        assert uuid.uuid4 is _REAL_UUID4
    finally:
        adapter.teardown()


@pytest.mark.parametrize(
    "provenance", [{SDK_IDS_PROVENANCE_KEY: "true"}, {"nondet_mode": "recording"}]
)
def test_tape_that_covered_uuids_still_rejects_an_extra_draw(provenance):
    tape = Tape()
    tape.provenance.update(provenance)
    adapter = BaseFrameworkAdapter()
    adapter._bind_nondet(tape, "replay", None, True)
    try:
        with pytest.raises(DivergenceError):
            uuid.uuid4()
    finally:
        adapter.teardown()


def test_record_does_not_start_logging_partway_through_an_unmarked_tape():
    tape = Tape()
    tape.append_exchange(b"q", b"a")
    adapter = BaseFrameworkAdapter()
    assert adapter._bind_nondet(tape, "record", None, True) is None
    assert uuid.uuid4 is _REAL_UUID4
    assert tape.provenance == {}


def test_patch_uuid_false_neither_logs_nor_marks():
    tape, adapter = Tape(), BaseFrameworkAdapter()
    adapter._bind_nondet(tape, "record", None, False)
    assert uuid.uuid4 is _REAL_UUID4
    assert tape.draws == [] and tape.provenance == {}


def test_supplied_nondet_sharing_the_tape_draws_is_installed_and_marked():
    tape, adapter = Tape(), BaseFrameworkAdapter()
    supplied = RecordingNondet()
    supplied.draws = tape.draws
    assert adapter._bind_nondet(tape, "record", supplied, True) is supplied
    try:
        uuid.uuid4()
    finally:
        adapter.teardown()
    assert len(tape.draws) == 1
    assert tape.provenance[SDK_IDS_PROVENANCE_KEY] == "true"


def test_no_double_logging_inside_recorder():
    anthropic = pytest.importorskip("anthropic")
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=httpx2.MockTransport(_upstream)),
    )
    with Recorder(client) as rec:
        adapter = BaseFrameworkAdapter()
        adapter._bind_nondet(rec.tape, "record", None, True)
        uuid.uuid4()
        adapter.teardown()
        assert len(rec.tape.draws) == 1
    assert uuid.uuid4 is _REAL_UUID4


# ── Pydantic AI: read-only ``client`` properties and client re-creation ──────


class _Provider:
    """``pydantic_ai`` ``Provider``-shaped: read-only ``client`` over ``_client``."""

    def __init__(self):
        self._client = _AsyncSDK()

    @property
    def client(self):
        return self._client

    def _set_http_client(self, http_client):
        self._client._client = http_client


class _Model:
    def __init__(self):
        self._provider = _Provider()

    @property
    def provider(self):
        return self._provider

    @property
    def client(self):
        return self._provider.client


class _Agent:
    def __init__(self):
        self.model = _Model()


@pytest.mark.parametrize(
    ("target_cls", "path", "provider_of"),
    [
        (_Provider, "_client", lambda t: t),
        (_Model, "provider._client", lambda t: t.provider),
        (_Agent, "model.provider._client", lambda t: t.model.provider),
    ],
)
def test_pydantic_bind_writes_past_read_only_client(target_cls, path, provider_of):
    target, adapter = target_cls(), PydanticAIAdapter()
    result = adapter.bind(target, Tape(), mode="replay")
    try:
        assert result.injected_fields == (path,)
        assert provider_of(target).client._client is result.http_async_client
    finally:
        adapter.teardown()


def test_pydantic_replay_survives_the_provider_recreating_its_http_client():
    provider, adapter = _Provider(), PydanticAIAdapter()
    result = adapter.bind(provider, Tape(), mode="replay")
    try:
        provider._set_http_client(httpx2.AsyncClient())
        assert provider.client._client is result.http_async_client
    finally:
        adapter.teardown()


async def test_pydantic_record_follows_the_provider_recreating_its_http_client():
    provider, adapter, tape = _Provider(), PydanticAIAdapter(), Tape()
    result = adapter.bind(provider, tape, mode="record")
    try:
        provider._set_http_client(
            httpx2.AsyncClient(
                transport=httpx2.MockTransport(lambda r: httpx2.Response(200, content=b"new"))
            )
        )
        assert provider.client._client is result.http_async_client
        assert await provider.client.call(b"q") == b"new"
    finally:
        adapter.teardown()
    assert len(tape.exchanges) == 1


# ── UuidPatch ───────────────────────────────────────────────────────────────


def _recording_patch(**kwargs):
    source = RecordingNondet(sdk_ids_excluded=True)
    return source, UuidPatch(source, **kwargs)


@pytest.fixture
def fake_framework(monkeypatch):
    """A loaded module that did ``from uuid import uuid4``."""
    module = types.ModuleType("fakefw.run_grouping")
    module.uuid4 = uuid.uuid4
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def test_uuid_patch_rebinds_and_restores_named_packages(fake_framework):
    source, patch = _recording_patch(packages=("fakefw",))
    patch.install()
    try:
        fake_framework.uuid4()
    finally:
        patch.restore()
    assert len(source.draws) == 1
    assert fake_framework.uuid4 is _REAL_UUID4


def test_uuid_patch_restores_cleanly_out_of_order(fake_framework):
    first_source, first = _recording_patch(packages=("fakefw",))
    _, second = _recording_patch(packages=("fakefw",))
    first.install()
    second.install()
    first.restore()
    second.restore()
    assert uuid.uuid4 is _REAL_UUID4
    assert fake_framework.uuid4 is _REAL_UUID4
    assert first_source.draws == []


def test_rebinding_an_adapter_without_teardown_replaces_its_patch():
    adapter = BaseFrameworkAdapter()
    first, second = Tape(), Tape()
    adapter._bind_nondet(first, "record", None, True)
    adapter._bind_nondet(second, "record", None, True)
    uuid.uuid4()
    adapter.teardown()
    assert first.draws == [] and len(second.draws) == 1
    assert uuid.uuid4 is _REAL_UUID4


def test_nested_sdk_idempotency_key_is_logged_to_neither_tape():
    outer_source, outer = _recording_patch()
    inner_source, inner = _recording_patch()
    namespace = {"__name__": "somesdk._base_client"}
    exec("import uuid\ndef _idempotency_key():\n    return uuid.uuid4()", namespace)
    outer.install()
    inner.install()
    try:
        namespace["_idempotency_key"]()
    finally:
        inner.restore()
        outer.restore()
    assert outer_source.draws == [] and inner_source.draws == []


def test_package_uuid4_reaches_a_recorder_already_logging_the_tape(fake_framework):
    tape = Tape()
    outer_source, outer = _recording_patch()
    outer_source.draws = tape.draws
    outer.install()
    try:
        adapter = BaseFrameworkAdapter()
        adapter.uuid_packages = ("fakefw",)
        adapter._bind_nondet(tape, "record", None, True)
        fake_framework.uuid4()
        adapter.teardown()
        assert len(tape.draws) == 1
        assert fake_framework.uuid4 is _REAL_UUID4
    finally:
        outer.restore()


# ── delegating wrappers and targets nothing can be injected into ────────────


class _Delegating:
    """``WrapperModel`` / ``RunnableBinding``-shaped: unknown attributes come
    from the wrapped object, so writing one only shadows it on the wrapper."""

    def __init__(self, wrapped):
        self.wrapped = wrapped

    def __getattr__(self, name):
        return getattr(self.wrapped, name)


class _WrapperModel(_Delegating):
    @property
    def provider(self):
        return self.wrapped.provider


class _WrapperAgent:
    def __init__(self):
        self.model = _WrapperModel(_Model())


@pytest.mark.parametrize(
    ("target_cls", "path"),
    [
        (lambda: _WrapperModel(_Model()), "provider._client"),
        (_WrapperAgent, "model.provider._client"),
    ],
)
async def test_pydantic_bind_reaches_through_a_delegating_wrapper(target_cls, path):
    target, adapter = target_cls(), PydanticAIAdapter()
    result = adapter.bind(target, Tape(), mode="replay")
    try:
        assert result.injected_fields == (path,)
        client = getattr(target, "model", target).client
        assert client._client is result.http_async_client
        with pytest.raises(DivergenceError):
            await client.call(b"q")
    finally:
        adapter.teardown()


class _StaleModel(_Model):
    """Keeps its own reference to the client it was built with."""

    def __init__(self):
        super().__init__()
        self._cached = self._provider.client

    @property
    def client(self):
        return self._cached


def test_pydantic_replay_bind_checks_the_client_the_model_really_uses():
    with pytest.raises(BindError):
        PydanticAIAdapter().bind(_StaleModel(), Tape(), mode="replay")
    assert uuid.uuid4 is _REAL_UUID4


class _Unrecognized:
    def __init__(self):
        self.hidden = _AsyncSDK()


class _LangChainModel:
    def __init__(self):
        self.root_client = _SyncSDK()
        self.root_async_client = _AsyncSDK()


@pytest.mark.parametrize(
    ("adapter_cls", "target_cls"),
    [(cls, _Unrecognized) for cls in [*_ADAPTERS, PydanticAIAdapter, LangChainAdapter]]
    + [(cls, lambda: _Delegating(_Holder(_AsyncSDK()))) for cls in _ADAPTERS]
    + [(LangChainAdapter, lambda: _Delegating(_LangChainModel()))],
)
def test_replay_bind_raises_when_the_original_client_stays_in_use(adapter_cls, target_cls):
    tape = Tape()
    tape.provenance[SDK_IDS_PROVENANCE_KEY] = "true"
    target, adapter = target_cls(), adapter_cls()
    try:
        with pytest.raises(BindError, match="original client"):
            adapter.bind(target, tape, mode="replay")
        assert uuid.uuid4 is _REAL_UUID4
    finally:
        adapter.teardown()


class _ChatAnthropicElsewhere:
    """``ChatAnthropicVertex``-shaped: the class name says anthropic, but the
    clients are ``client``/``async_client``, not ``_client``."""

    def __init__(self):
        self.client = _SyncSDK()
        self.async_client = _AsyncSDK()


def test_langchain_replay_refuses_an_anthropic_model_with_another_client_layout():
    target = _ChatAnthropicElsewhere()
    with pytest.raises(BindError):
        LangChainAdapter().bind(target, Tape(), mode="replay")
    assert not hasattr(target, "_client")


class _Completions:
    """A resource the caller passed in, bound to an SDK client tracefork never sees."""


def _half_foreign(side: str):
    model = _LangChainModel()
    model.client = model.async_client = None
    setattr(model, "root_client" if side == "client" else "root_async_client", None)
    setattr(model, side, _Completions())
    return model


@pytest.mark.parametrize("side", ["client", "async_client"])
def test_langchain_replay_refuses_a_model_with_a_foreign_client_on_one_side(side):
    with pytest.raises(BindError, match=f"'{side}'"):
        LangChainAdapter().bind(_half_foreign(side), Tape(), mode="replay")
    adapter = LangChainAdapter()
    result = adapter.bind(_half_foreign(side), Tape(), mode="record")
    adapter.teardown()
    assert side in result.notes


class _WebsocketProvider(_Holder):
    _responses_transport = "websocket"


class _ChatCompletionsProvider(_WebsocketProvider):
    _use_responses = False  # builds chat-completions models, which use httpx


def test_agents_bind_accepts_a_websocket_provider_that_does_not_use_responses():
    adapter = OpenAIAgentsAdapter()
    result = adapter.bind(_ChatCompletionsProvider(_AsyncSDK()), Tape(), mode="replay")
    adapter.teardown()
    assert result.injected_fields


def test_recording_a_target_bound_for_replay_says_why_it_cannot():
    holder, adapter = _Holder(_SyncSDK()), _ADAPTERS[0]()
    adapter.bind(holder, Tape(), mode="replay")
    adapter.teardown()
    with pytest.raises(BindError, match="bound for replay"):
        _ADAPTERS[0]().bind(holder, Tape(), mode="record")


class OpenAIResponsesWSModel(_Holder):
    """Named like the Agents SDK model that talks over a websocket."""


@pytest.mark.parametrize("target_cls", [_WebsocketProvider, OpenAIResponsesWSModel])
def test_agents_bind_refuses_the_websocket_transport(target_cls):
    with pytest.raises(BindError, match="websocket"):
        OpenAIAgentsAdapter().bind(target_cls(_AsyncSDK()), Tape(), mode="replay")


@pytest.mark.parametrize("sdk", [_SyncSDK, _AsyncSDK])
@pytest.mark.parametrize("adapter_cls", _ADAPTERS)
async def test_rebinding_for_record_does_not_nest_the_previous_tape(adapter_cls, sdk):
    holder, tapes = _Holder(sdk()), [Tape(), Tape()]
    for tape in tapes:
        adapter = adapter_cls()
        adapter.bind(holder, tape, mode="record")
        try:
            assert await _run(holder) == b'{"ok":true}'
        finally:
            adapter.teardown()
    assert [len(t.exchanges) for t in tapes] == [1, 1]
