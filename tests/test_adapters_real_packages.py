"""Adapters against the real framework packages: record, then replay with
default arguments. Fake transports only; each test skips when its optional
package is not installed."""

import json
import typing
import uuid

import pytest

from tracefork.adapters.autogen import AutoGenAdapter
from tracefork.adapters.base import BindError
from tracefork.adapters.langchain import LangChainAdapter
from tracefork.adapters.openai_agents import OpenAIAgentsAdapter, bind_default_client
from tracefork.adapters.pydantic_ai import PydanticAIAdapter
from tracefork.nondet import find_divergence
from tracefork.providers import get_adapter
from tracefork.tape import Tape

_REAL_UUID4 = uuid.uuid4
_JSON = {"content-type": "application/json"}


@pytest.fixture(autouse=True)
def _placeholder_keys(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "sk-fake")


def _openai_text(text: str = "yo") -> bytes:
    return get_adapter("openai").build_text_response(text, model="gpt-4o")


def _openai_tool_call(call_id: str, name: str = "lookup") -> bytes:
    body = json.loads(_openai_text())
    body["choices"][0]["message"] = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}
        ],
    }
    body["choices"][0]["finish_reason"] = "tool_calls"
    return json.dumps(body).encode()


def _mock(httpx, *bodies: bytes):
    """A transport serving ``bodies`` in order, cycling."""
    served = []

    def handler(request):
        served.append(request)
        return httpx.Response(200, content=bodies[(len(served) - 1) % len(bodies)], headers=_JSON)

    return httpx.MockTransport(handler)


def _assert_diverges(run) -> None:
    with pytest.raises(Exception) as info:  # each SDK wraps the error its own way
        run()
    assert find_divergence(info.value) is not None


# ── Pydantic AI ─────────────────────────────────────────────────────────────


def _pydantic_openai_model(*bodies: bytes):
    """A model whose provider owns its HTTP client, so re-entering the agent
    makes it build a new one."""
    httpx = pytest.importorskip("httpx")
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    provider = OpenAIProvider(api_key="sk-fake")
    transport = _mock(httpx, *bodies)
    make = provider._http_client_factory

    def factory():
        client = make()
        client._transport = transport
        return client

    provider._http_client_factory = factory
    provider._own_http_client._transport = transport
    return OpenAIChatModel("gpt-4o", provider=provider)


def _run_entered(agent, prompt: str) -> str:
    import asyncio

    async def go():
        async with agent:
            return (await agent.run(prompt)).output

    return asyncio.run(go())


@pytest.mark.parametrize(
    ("kind", "path"),
    [("model", "provider._client"), ("agent", "model.provider._client"), ("provider", "_client")],
)
@pytest.mark.parametrize("family", ["openai", "anthropic"])
def test_pydantic_ai_bind_accepts_real_objects(family, kind, path):
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent

    if family == "openai":
        model = _pydantic_openai_model(_openai_text())
    else:
        anthropic = pytest.importorskip("anthropic")
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        client = anthropic.AsyncAnthropic(api_key="sk-fake")
        model = AnthropicModel(
            "claude-sonnet-4-6", provider=AnthropicProvider(anthropic_client=client)
        )
    target = {"model": model, "agent": Agent(model), "provider": model.provider}[kind]
    adapter = PydanticAIAdapter()
    result = adapter.bind(target, Tape(), mode="replay")
    try:
        assert result.injected_fields == (path,)
        assert model.client._client is result.http_async_client
    finally:
        adapter.teardown()


def test_pydantic_ai_openai_stays_on_tracefork_across_agent_reentry():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent

    tape, adapter = Tape(), PydanticAIAdapter()
    model = _pydantic_openai_model(_openai_text())
    adapter.bind(model, tape, mode="record")
    try:
        for i in range(2):
            assert _run_entered(Agent(model), f"hi {i}") == "yo"
    finally:
        adapter.teardown()
    assert len(tape.exchanges) == 2

    adapter, model = PydanticAIAdapter(), _pydantic_openai_model(b"never served")
    result = adapter.bind(model, Tape.from_bytes(tape.to_bytes()), mode="replay")
    try:
        for i in range(2):
            assert _run_entered(Agent(model), f"hi {i}") == "yo"
        assert result.async_transport.fully_consumed()
    finally:
        adapter.teardown()


def test_pydantic_ai_generated_tool_call_id_replays():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent

    def agent_for(model):
        agent = Agent(model)

        @agent.tool_plain
        def lookup() -> str:
            return "found"

        return agent

    tape, adapter = Tape(), PydanticAIAdapter()
    model = _pydantic_openai_model(_openai_tool_call(""), _openai_text())
    adapter.bind(model, tape, mode="record")
    try:
        assert _run_entered(agent_for(model), "hi") == "yo"
    finally:
        adapter.teardown()
    assert b"pyd_ai_" in tape.exchanges[1][0]

    adapter, model = PydanticAIAdapter(), _pydantic_openai_model(b"never served")
    adapter.bind(model, tape, mode="replay")
    try:
        assert _run_entered(agent_for(model), "hi") == "yo"
    finally:
        adapter.teardown()


def test_pydantic_ai_anthropic_records_then_replays():
    pytest.importorskip("pydantic_ai")
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    # An upstream mismatch, seen with no tracefork involved: newer `anthropic`
    # makes this a Union, which older pydantic-ai tries to instantiate.
    from anthropic.types.beta import BetaMessageParam
    from pydantic_ai import Agent
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    if typing.get_origin(BetaMessageParam) is not None:
        pytest.skip("installed pydantic-ai cannot build messages for this anthropic version")

    body = get_adapter().build_text_response("yo", model="claude-sonnet-4-6")

    def model():
        client = anthropic.AsyncAnthropic(
            api_key="sk-fake", http_client=httpx2.AsyncClient(transport=_mock(httpx2, body))
        )
        return AnthropicModel(
            "claude-sonnet-4-6", provider=AnthropicProvider(anthropic_client=client)
        )

    tape = Tape()
    for mode in ("record", "replay"):
        adapter, m = PydanticAIAdapter(), model()
        adapter.bind(m, tape, mode=mode)
        try:
            assert _run_entered(Agent(m), "hi") == "yo"
        finally:
            adapter.teardown()
    assert len(tape.exchanges) == 1


def _counting_openai_model(hits: list):
    """A real model whose original client counts every request it sends."""
    httpx = pytest.importorskip("httpx")
    import openai
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    def handler(request):
        hits.append(request)
        return httpx.Response(200, content=_openai_text(), headers=_JSON)

    client = openai.AsyncOpenAI(
        api_key="sk-fake",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return OpenAIChatModel("gpt-4o", provider=OpenAIProvider(openai_client=client))


@pytest.mark.parametrize("through_agent", [False, True])
@pytest.mark.parametrize("wrapper_name", ["wrapper.WrapperModel", "instrumented.InstrumentedModel"])
def test_pydantic_ai_wrapped_model_records_and_replays(wrapper_name, through_agent):
    pytest.importorskip("pydantic_ai")
    import importlib

    from pydantic_ai import Agent

    module, name = wrapper_name.split(".")
    wrapper = getattr(importlib.import_module(f"pydantic_ai.models.{module}"), name)

    def run(tape, mode, hits):
        adapter, model = PydanticAIAdapter(), wrapper(_counting_openai_model(hits))
        agent = Agent(model)
        adapter.bind(agent if through_agent else model, tape, mode=mode)
        try:
            return agent.run_sync("hi").output
        finally:
            adapter.teardown()

    tape, hits = Tape(), []
    assert run(tape, "record", hits) == "yo"
    assert (len(hits), len(tape.exchanges)) == (1, 1)

    hits = []
    assert run(tape, "replay", hits) == "yo"
    _assert_diverges(lambda: run(Tape(), "replay", hits))
    assert hits == []


def test_pydantic_ai_rebinding_for_record_leaves_the_first_tape_alone():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import Agent

    hits: list = []
    model, tapes = _counting_openai_model(hits), [Tape(), Tape()]
    for tape in tapes:
        adapter = PydanticAIAdapter()
        adapter.bind(model, tape, mode="record")
        try:
            assert Agent(model).run_sync("hi").output == "yo"
        finally:
            adapter.teardown()
    assert [len(t.exchanges) for t in tapes] == [1, 1]


# ── OpenAI Agents SDK ───────────────────────────────────────────────────────


@pytest.fixture
def agents_sdk():
    agents = pytest.importorskip("agents")
    agents.set_tracing_disabled(True)
    return agents


def _agents_model(agents, *bodies: bytes):
    httpx = pytest.importorskip("httpx")
    import openai

    client = openai.AsyncOpenAI(
        api_key="sk-fake",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=_mock(httpx, *bodies)),
    )
    return agents.OpenAIChatCompletionsModel(model="gpt-4o", openai_client=client)


def _agents_run(agents, model, prompt: str, cache_key: str | None = None) -> str:
    @agents.function_tool
    def lookup() -> str:
        return uuid.uuid4().hex

    kwargs = {}
    if cache_key is not None:
        kwargs["model_settings"] = agents.ModelSettings(extra_args={"prompt_cache_key": cache_key})
    agent = agents.Agent(name="a", model=model, tools=[lookup], **kwargs)
    return agents.Runner.run_sync(agent, prompt).final_output


def _agents_record(agents, **run_kwargs) -> Tape:
    tape, adapter = Tape(), OpenAIAgentsAdapter()
    model = _agents_model(agents, _openai_tool_call("c1"), _openai_text())
    adapter.bind(model, tape, mode="record")
    try:
        assert _agents_run(agents, model, "hi", **run_kwargs) == "yo"
    finally:
        adapter.teardown()
    assert len(tape.exchanges) == 2
    return Tape.from_bytes(tape.to_bytes())


def _agents_replay(agents, tape, prompt: str, **run_kwargs) -> str:
    adapter = OpenAIAgentsAdapter()
    model = _agents_model(agents, b"never served")
    result = adapter.bind(model, tape, mode="replay")
    try:
        output = _agents_run(agents, model, prompt, **run_kwargs)
        assert result.async_transport.fully_consumed()
        assert result.nondet.fully_consumed()
        return output
    finally:
        adapter.teardown()


def test_agents_two_turn_tool_run_replays(agents_sdk):
    from agents.run_internal import run_grouping

    tape = _agents_record(agents_sdk)
    assert b"prompt_cache_key" in tape.exchanges[0][0]
    assert _agents_replay(agents_sdk, tape, "hi") == "yo"
    assert uuid.uuid4 is _REAL_UUID4
    assert run_grouping.uuid4 is _REAL_UUID4
    _assert_diverges(lambda: _agents_replay(agents_sdk, tape, "CHANGED"))


def test_agents_changed_cache_key_diverges(agents_sdk):
    tape = _agents_record(agents_sdk, cache_key="one")
    assert _agents_replay(agents_sdk, tape, "hi", cache_key="one") == "yo"
    _assert_diverges(lambda: _agents_replay(agents_sdk, tape, "hi", cache_key="two"))


def test_agents_default_client_with_adapter_replays(agents_sdk):
    httpx = pytest.importorskip("httpx")
    agents_sdk.set_default_openai_api("chat_completions")
    tape = Tape()
    for mode in ("record", "replay"):
        adapter = OpenAIAgentsAdapter()
        inner = _mock(httpx, _openai_text()) if mode == "record" else None
        result = bind_default_client(tape, mode, async_inner=inner, adapter=adapter)
        try:
            agent = agents_sdk.Agent(name="a", model="gpt-4o")
            assert agents_sdk.Runner.run_sync(agent, "hi").final_output == "yo"
            assert result.nondet is not None
        finally:
            adapter.teardown()
    assert len(tape.exchanges) == 1


def test_agents_replay_refuses_the_websocket_model(agents_sdk):
    import openai

    model = agents_sdk.OpenAIResponsesWSModel(
        model="gpt-4o", openai_client=openai.AsyncOpenAI(api_key="sk-fake")
    )
    with pytest.raises(BindError, match="websocket"):
        OpenAIAgentsAdapter().bind(model, Tape(), mode="replay")


def test_agents_default_client_refuses_the_websocket_transport(agents_sdk):
    agents_sdk.set_default_openai_api("responses")
    agents_sdk.set_default_openai_responses_transport("websocket")
    try:
        with pytest.raises(BindError, match="websocket"):
            bind_default_client(Tape(), "replay")
    finally:
        agents_sdk.set_default_openai_responses_transport("http")


# ── AutoGen ─────────────────────────────────────────────────────────────────


def test_autogen_records_then_replays():
    models = pytest.importorskip("autogen_ext.models.openai", exc_type=ImportError)
    httpx = pytest.importorskip("httpx")
    import asyncio

    from autogen_core.models import UserMessage

    tape = Tape()
    for mode in ("record", "replay"):
        client = models.OpenAIChatCompletionClient(
            model="gpt-4o",
            api_key="sk-fake",
            http_client=httpx.AsyncClient(transport=_mock(httpx, _openai_text())),
        )
        adapter = AutoGenAdapter()
        adapter.bind(client, tape, mode=mode)
        try:
            result = asyncio.run(client.create([UserMessage(content="hi", source="u")]))
            assert result.content == "yo"
        finally:
            adapter.teardown()
    assert len(tape.exchanges) == 1


def test_autogen_replay_refuses_a_cache_wrapper():
    models = pytest.importorskip("autogen_ext.models.openai", exc_type=ImportError)
    cache = pytest.importorskip("autogen_ext.models.cache", exc_type=ImportError)

    client = models.OpenAIChatCompletionClient(model="gpt-4o", api_key="sk-fake")
    with pytest.raises(BindError):
        AutoGenAdapter().bind(cache.ChatCompletionCache(client), Tape(), mode="replay")


# ── LangChain ───────────────────────────────────────────────────────────────


def test_langchain_openai_records_then_replays():
    langchain_openai = pytest.importorskip("langchain_openai")
    httpx = pytest.importorskip("httpx")

    tape = Tape()
    for mode in ("record", "replay"):
        model = langchain_openai.ChatOpenAI(
            model="gpt-4o",
            api_key="sk-fake",
            max_retries=0,
            http_client=httpx.Client(transport=_mock(httpx, _openai_text())),
        )
        adapter = LangChainAdapter()
        adapter.bind(model, tape, mode=mode)
        try:
            assert model.invoke("hi").content == "yo"
        finally:
            adapter.teardown()
    assert len(tape.exchanges) == 1


def test_langchain_anthropic_records_then_replays():
    langchain_anthropic = pytest.importorskip("langchain_anthropic")
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    body = get_adapter().build_text_response("yo", model="claude-sonnet-4-6")

    tape = Tape()
    for mode in ("record", "replay"):
        model = langchain_anthropic.ChatAnthropic(
            model="claude-sonnet-4-6", api_key="sk-fake", max_retries=0, max_tokens=100
        )
        if mode == "record":
            client = anthropic.Anthropic(
                api_key="sk-fake",
                max_retries=0,
                http_client=httpx2.Client(transport=_mock(httpx2, body)),
            )
            object.__setattr__(model, "_client", client)
        adapter = LangChainAdapter()
        adapter.bind(model, tape, mode=mode)
        try:
            assert model.invoke("hi").content == "yo"
        finally:
            adapter.teardown()
    assert len(tape.exchanges) == 1


@pytest.mark.parametrize("wrap", ["bind_tools", "with_config", "with_fallbacks", "with_retry"])
@pytest.mark.parametrize("package", ["openai", "anthropic"])
def test_langchain_replay_refuses_a_wrapped_model(package, wrap):
    module = pytest.importorskip(f"langchain_{package}")
    if package == "openai":
        model = module.ChatOpenAI(model="gpt-4o", api_key="sk-fake")
    else:
        model = module.ChatAnthropic(model="claude-sonnet-4-6", api_key="sk-fake")
    arguments = {
        "bind_tools": ([{"name": "f", "description": "d", "parameters": {}}],),
        "with_config": ({"tags": ["t"]},),
        "with_fallbacks": ([model],),
        "with_retry": (),
    }[wrap]
    with pytest.raises(BindError):
        LangChainAdapter().bind(getattr(model, wrap)(*arguments), Tape(), mode="replay")


@pytest.mark.parametrize("side", ["client", "async_client"])
def test_langchain_replay_refuses_a_caller_supplied_client(side):
    langchain_openai = pytest.importorskip("langchain_openai")
    import httpx
    import openai

    hits = []

    def live(request):
        hits.append(request)
        return httpx.Response(200, content=_openai_text(), headers=_JSON)

    is_async = side == "async_client"
    http = (httpx.AsyncClient if is_async else httpx.Client)(transport=httpx.MockTransport(live))
    sdk = (openai.AsyncOpenAI if is_async else openai.OpenAI)(api_key="sk-fake", http_client=http)
    model = langchain_openai.ChatOpenAI(model="gpt-4o", **{side: sdk.chat.completions})
    with pytest.raises(BindError, match=side):
        LangChainAdapter().bind(model, Tape(), mode="replay")
    assert not hits
