"""Optional Google ADK (Agent Development Kit) adapter.

Two seams, both reusing tracefork's *existing* byte capture — never a second one:

* **``bind``** routes an ADK agent's underlying ``google.genai.Client`` through a
  ``TraceforkTransport``. ADK's model calls never touch httpx directly — they go
  through the ``google-genai`` SDK, whose ``Client`` wraps a private
  ``BaseApiClient`` that stores its transport as two plain instance attributes,
  ``_httpx_client`` (sync) and ``_async_httpx_client`` (async) — see
  ``google.genai._api_client.BaseApiClient.__init__`` (verified against the SDK's
  own source; not exposed as `httpx.Client`/`AsyncClient` fields in any public
  type). Those two attributes are not documented as a frozen public API (ADK's
  own ``Gemini`` docstring instead documents *subclassing* ``Gemini`` and
  overriding its ``api_client`` cached property to reach ``google.genai.Client``
  options ADK doesn't expose as fields), so ``bind`` walks a short list of
  candidate attribute paths — the target itself, a ``genai.Client``
  (``._api_client``), an ADK ``Gemini`` model wrapper (``.api_client._api_client``),
  or an ``LlmAgent``-shaped object whose ``.model`` already holds a resolved
  ``Gemini`` instance (``.model.api_client._api_client``) — and swaps in
  tracefork's own sync/async httpx clients wherever it finds an object exposing
  ``_httpx_client``/``_async_httpx_client``. This is the same "transport
  injection at the httpx boundary" move every other adapter makes (mirroring
  ``client.copy(http_client=…)`` for the openai-shaped adapters), just without a
  ``.copy()`` convenience method — ``google.genai``'s ``BaseApiClient`` takes the
  swap as a plain attribute assignment instead. The wire bytes that cross this
  seam are the same Gemini ``generateContent`` JSON ``providers/gemini.py``
  already parses.

  An ``ApigeeLlm`` in chat-completions mode ignores that client and posts
  through its own ``_completions_http_client``, so ``bind`` swaps that client's
  httpx client too. In record mode every bound client keeps its own proxy, TLS
  and transport settings while all of them record into one tape
  (``adapters/_upstream.py``).

  google-genai only uses those two attributes when it actually picks httpx: it
  prefers aiohttp for async calls whenever aiohttp is importable, and google-auth
  for sync Vertex mTLS. ``bind`` therefore also sets the SDK's custom-transport
  option (``client_args``/``async_client_args`` ``["transport"]``) and raises if
  the SDK would still go around httpx.

  In replay, a Vertex AI project/location client gets a placeholder access token
  instead of refreshing Google credentials.

  Not covered: the Live/bidi API (``Gemini.connect``, ``client.aio.live``) uses
  websockets, so ``bind`` cannot record or replay it; run a replay under
  ``BoundaryGuard(confinement=...)`` to block it. Neither can it see models that
  code constructs during the run (dynamic workflow nodes, plugins), or the
  credential lookup google-genai makes while constructing a Vertex client that
  was given no project.

  Caveat (ADK/google-genai design, not a tracefork limitation): ADK's ``Gemini``
  stores its client under a ``functools.cached_property`` named ``api_client``
  that *lazily constructs* a real ``google.genai.Client`` on first access, and
  that construction requires some credential-shaped value to be present (a real
  or placeholder API key, or Vertex AI project/location) even though no network
  call happens until a request is actually sent — so a caller must ensure their
  ``LlmAgent``/``Gemini`` can construct a client at all (e.g. a placeholder
  ``GOOGLE_API_KEY`` env var is sufficient for pure replay) before calling
  ``bind``, or hand ``bind`` the already-constructed ``google.genai.Client``
  directly.

* **``on_step`` / ``make_plugin``** turn ADK's documented ``BasePlugin`` hooks
  (``before_agent_callback``/``after_agent_callback``,
  ``before_model_callback``/``after_model_callback``,
  ``before_tool_callback``/``after_tool_callback`` — see
  ``google.adk.plugins.base_plugin.BasePlugin``) into neutral ``Step``s.
  ``BasePlugin`` is the cleaner documented seam versus ADK's per-agent
  ``before_model_callback=``/... constructor kwargs: a plugin is registered
  *once* on the ``Runner`` (``Runner(..., plugins=[plugin])``) and observes
  every agent/model/tool boundary across the whole run, rather than needing to
  be threaded through every individual ``LlmAgent``. The plugin is
  OBSERVER-ONLY here — every callback returns ``None`` (ADK's contract for
  "just observe"; a non-``None`` return short-circuits execution, which this
  adapter never does) — so it feeds the step-DAG, never a second capture path
  (the design invariant in ``adapters/base.py``).

Honesty note: ADK's ``CallbackContext``/``ToolContext`` (verified against
``google.adk.agents.readonly_context.ReadonlyContext``) expose ``invocation_id``
(one id per top-level run) and ``agent_name`` (one name per agent *type*, not
per call) — neither is a unique id per model/tool invocation the way
LangChain's callback ``run_id`` is. So ``make_plugin``'s real-event id
derivation is best-effort: a LIFO stack keyed by ``(kind, invocation_id,
agent_name)`` pairs each ``before_*``/``after_*`` call, which is correct for the
common case (an agent's model/tool calls inside one invocation are sequential,
not concurrently interleaved) but not a verified unique-id contract — the same
class of best-effort ``TraceforkCrewEventCore``/``TraceforkInterventionCore``
already document for CrewAI/AutoGen. The framework-neutral core
(``TraceforkAdkCore``) and its ``on_step`` dict dispatch are fully
offline-tested against explicit ``id``/``parent_id`` events — the DAG-building
logic itself is proven; only the real-event-to-dict mapping inside the guarded
``make_plugin`` factory is unverified without the real package installed
(import-guarded, ``pytest.importorskip`` in the test suite). Honesty over
coverage: this is a synthetic-interface validation of the binding logic, not a
live-framework integration test.

``google-adk`` is OPTIONAL (the ``adk`` extra, which pulls in ``google-genai``
transitively). Nothing here imports it at module load: the availability guard
and ``make_plugin`` are the only places a real import happens, so
``import tracefork`` and the whole offline test suite run with it NOT
installed. ``bind``'s candidate-path injection never imports ``google.adk`` or
``google.genai`` either — it is duck-typed, exactly like the CrewAI/AutoGen/
OpenAI-Agents adapters' ``bind``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..nondet import NondetSource
from ..tape import Tape
from ._upstream import UpstreamRouter, original_client, routed_client
from .base import (
    BaseFrameworkAdapter,
    BindResult,
    Step,
    StepDAG,
    build_http_clients,
    register_framework_adapter,
)

ADK_IMPORT_HINT = "Google ADK support needs the optional 'adk' extra: pip install 'tracefork[adk]'"


# ── availability guard (mirrors adapters/langchain.py) ──────────────────────


def adk_available() -> bool:
    """Whether the optional ``google.adk`` package is importable."""
    try:
        import google.adk  # noqa: F401
    except ImportError:
        return False
    return True


def require_adk() -> None:
    """Raise a helpful ``ImportError`` if ``google.adk`` is missing.

    Attempts the import itself (rather than delegating to ``adk_available()``)
    and chains the real cause via ``from exc``, so an installed-but-broken
    ``google.adk`` surfaces its own error instead of being masked as "not
    installed".
    """
    try:
        import google.adk  # noqa: F401
    except ImportError as exc:
        raise ImportError(ADK_IMPORT_HINT) from exc


# ── defensive extractors (work on dict-or-object payloads) ─────────────────────


def _get(obj: Any, *keys: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        for key in keys:
            if key in obj:
                return obj[key]
        return default
    for key in keys:
        if hasattr(obj, key):
            return getattr(obj, key)
    return default


def _set_attr(obj: Any, name: str, value: Any) -> None:
    """Assign ``obj.name = value``, falling back through pydantic's guardrails."""
    try:
        setattr(obj, name, value)
    except Exception:  # pragma: no cover - pydantic-version dependent
        object.__setattr__(obj, name, value)


# ── bind: candidate-path injection into the google-genai BaseApiClient ─────────

# Attribute-hop paths tried, in order, to find an object exposing
# ``_httpx_client``/``_async_httpx_client`` (a google-genai ``BaseApiClient``):
# the target itself, a ``genai.Client``, an ADK ``Gemini`` model wrapper, or an
# ``LlmAgent``-shaped object whose ``.model`` already holds a resolved ``Gemini``.
# Not a frozen public API on any of these — see the module docstring.
_HOLDER_PATHS: tuple[tuple[str, ...], ...] = (
    (),
    ("_api_client",),
    ("api_client", "_api_client"),
    ("model", "api_client", "_api_client"),
)


def _walk(target: Any, path: tuple[str, ...]) -> Any:
    obj = target
    for attr in path:
        obj = getattr(obj, attr, None)
        if obj is None:
            return None
    return obj


def _find_holder_and_owner(target: Any) -> tuple[Any, Any]:
    """The ``BaseApiClient``-shaped holder under ``target`` and the object one hop
    above it (the ``genai.Client``), or ``None`` for either when there is none."""
    for path in _HOLDER_PATHS:
        holder = _walk(target, path)
        if holder is not None and hasattr(holder, "_httpx_client"):
            return holder, (_walk(target, path[:-1]) if path else None)
    return None, None


def _find_holder(target: Any) -> Any:
    return _find_holder_and_owner(target)[0]


def _children(node: Any) -> list[Any]:
    """What an agent, ``Runner``, ``App`` or ``Workflow`` node holds that may call a model."""
    children = list(getattr(node, "sub_agents", None) or ())
    children += [getattr(tool, "agent", None) for tool in getattr(node, "tools", None) or ()]
    # Runner.app / .agent, App.root_agent, a tool node's tool, a parallel worker's node.
    for name in ("app", "agent", "root_agent", "_node"):
        children.append(getattr(node, name, None))
    children.append(getattr(getattr(node, "tool", None), "agent", None))
    children += list(getattr(getattr(node, "graph", None), "nodes", None) or ())
    compaction = getattr(node, "events_compaction_config", None)
    children.append(getattr(getattr(compaction, "summarizer", None), "_llm", None))
    return [child for child in children if child is not None]


def _agent_tree(target: Any) -> list[Any]:
    """``target`` plus everything reachable through ``_children``, depth first,
    parents before children, cycle safe."""
    nodes: list[Any] = []
    seen: set[int] = set()
    stack = [target]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        nodes.append(node)
        stack.extend(reversed(_children(node)))
    return nodes


def _resolve_model(agent: Any) -> None:
    """Pin a string (or empty) ``LlmAgent.model`` to one model instance.

    ADK's ``canonical_model`` builds a new ``Gemini``, with a new client, on every
    access while ``model`` is a string, so there is nothing stable to inject into
    until the resolved instance is assigned back. An empty ``model`` resolves
    through the parent, which is why parents are resolved first.
    """
    # Looked up on the type: touching the property itself would construct a model.
    if isinstance(getattr(agent, "model", None), str) and hasattr(type(agent), "canonical_model"):
        _set_attr(agent, "model", agent.canonical_model)


def _completions_client(node: Any) -> Any:
    """The ``CompletionsHTTPClient`` a chat-completions ``ApigeeLlm`` sends through
    instead of its genai client, or ``None``."""
    for model in (node, getattr(node, "model", None)):
        # Looked up on the type, so nothing is constructed for other models.
        if model is None or not hasattr(type(model), "_completions_http_client"):
            continue
        if getattr(model, "_api_type", None) != "chat_completions":
            continue
        client = model._completions_http_client
        if model._completions_http_client is not client:
            raise _uncached(node, "_completions_http_client")
        return client
    return None


def _uncached(node: Any, attribute: str) -> RuntimeError:
    return RuntimeError(
        f"tracefork cannot bind {type(node).__name__}: its model builds a new client "
        f"on each access ({attribute} is not cached), so injected transports would be "
        "dropped and requests would reach the live API. Nothing would be recorded "
        "or replayed."
    )


def _collect_holders(
    nodes: list[Any],
) -> tuple[list[tuple[Any, Any]], list[Any], list[str]]:
    """``(holder, owner)`` pairs for the tree, its chat-completions clients, and
    the agents that have neither."""
    holders: list[tuple[Any, Any]] = []
    completions: list[Any] = []
    unbound: list[str] = []
    seen: set[int] = set()
    for node in nodes:
        _resolve_model(node)
        client = _completions_client(node)
        if client is not None:
            # Its genai client is never used, and may not even be constructible.
            if id(client) not in seen:
                seen.add(id(client))
                completions.append(client)
            continue
        holder, owner = _find_holder_and_owner(node)
        if holder is None:
            if getattr(node, "model", None) is not None:
                unbound.append(str(getattr(node, "name", "") or type(node).__name__))
            continue
        if _find_holder(node) is not holder:
            raise _uncached(node, "api_client")
        if id(holder) not in seen:
            seen.add(id(holder))
            holders.append((holder, owner))
    return holders, completions, unbound


def _force_httpx(holder: Any, sync_client: Any, async_client: Any) -> None:
    """Make google-genai send through httpx, or raise if it still would not.

    ``client_args``/``async_client_args`` ``["transport"]`` is the SDK's documented
    custom-transport option; without the async one it sends async requests with
    aiohttp whenever that is importable, and without the sync one Vertex mTLS uses
    google-auth's session. Both read the option per request. New dicts are
    assigned because the SDK's options are a shallow copy of the caller's.
    """
    options = getattr(holder, "_http_options", None)
    for field, client in (("client_args", sync_client), ("async_client_args", async_client)):
        if options is not None and hasattr(options, field):
            merged = {**(getattr(options, field) or {}), "transport": client._transport}
            setattr(options, field, merged)
    for probe in ("_use_aiohttp", "_use_google_auth_sync"):
        bypasses_httpx = getattr(holder, probe, None)
        if callable(bypasses_httpx) and bypasses_httpx():
            raise RuntimeError(
                f"tracefork cannot bind this google-genai client: {probe}() still selects a "
                "non-httpx transport, so requests would reach the live API. Nothing would "
                "be recorded or replayed."
            )


# genai.Client / AsyncClient cache these resources, each built around the httpx
# client that existed on first access.
_CACHED_RESOURCES = ("_nextgen_client_instance", "_interactions", "_webhooks", "_agents")


def _reset_client_caches(client: Any) -> None:
    for owner in (client, getattr(client, "_aio", None)):
        for name in _CACHED_RESOURCES:
            if getattr(owner, name, None) is not None:
                _set_attr(owner, name, None)


_CLIENT_FIELDS = ("_httpx_client", "_async_httpx_client")
_TOKEN_METHODS = ("_access_token", "_async_access_token")
_REPLAY_TOKEN = "tracefork-replay"


def _replay_token() -> str:
    return _REPLAY_TOKEN


async def _async_replay_token() -> str:
    return _REPLAY_TOKEN


def _stub_vertex_auth(holder: Any, mode: str) -> None:
    """Replay a Vertex AI client without refreshing Google credentials: the SDK
    fetches a token before every request, over the network once it expires."""
    stubs = (_replay_token, _async_replay_token)
    for name, stub in zip(_TOKEN_METHODS, stubs, strict=True):
        if getattr(holder, "__dict__", {}).get(name) in stubs:
            del holder.__dict__[name]  # left by an earlier replay
        if mode == "replay" and getattr(holder, "vertexai", False) and hasattr(holder, name):
            _set_attr(holder, name, stub)


def _completions_httpx(completions: Any, client_cls: Any, transport: Any) -> Any:
    """``CompletionsHTTPClient``'s own client settings on ``transport``."""
    return client_cls(
        transport=transport,
        base_url=getattr(completions, "_base_url", None) or "",
        headers=getattr(completions, "_headers", None),
        timeout=None,
        follow_redirects=True,
    )


def _inject(
    holders: list[tuple[Any, Any]],
    completions: list[Any],
    sync_client: Any,
    async_client: Any,
    router_on: tuple[Any, Any] | None,
) -> tuple[list[str], list[tuple[Any, str, Any]]]:
    """``(field names, (object, attribute, client) assignments)``. In record mode
    ``router_on`` is the shared transport pair, and each client gets its own
    wrapper so it keeps its own network settings."""
    names: list[str] = []
    assignments: list[tuple[Any, str, Any]] = []
    for holder, _ in holders:
        for field, client, index in zip(
            _CLIENT_FIELDS, (sync_client, async_client), (0, 1), strict=True
        ):
            if not hasattr(holder, field):
                continue
            upstream = original_client(holder, field, getattr(holder, field))
            if router_on is not None:
                client = routed_client(type(client), router_on[index], upstream)
            assignments.append((holder, field, client))
            names.append(field)
    for owner in completions:
        current = owner.__dict__.get("_client")
        client = _completions_httpx(owner, type(async_client), async_client._transport)
        upstream = original_client(owner, "_client", current)
        if router_on is not None:
            if upstream is None:  # never built: what the model would have built
                upstream = type(async_client)(timeout=None, follow_redirects=True)
            client = routed_client(type(async_client), router_on[1], upstream)
            client.base_url = getattr(owner, "_base_url", None) or ""
            client.headers.update(getattr(owner, "_headers", None) or {})
        assignments.append((owner, "_client", client))
        names.append("_completions_http_client._client")
    return list(dict.fromkeys(names)), assignments


# ── framework-independent event core (fully offline-testable) ──────────────────


class TraceforkAdkCore:
    """Accumulate a ``StepDAG`` from ADK ``BasePlugin`` callback events, framework-free.

    ``start``/``end`` mirror a before/after callback pair (agent, model, or tool
    boundary); nothing here imports ``google.adk``, so a test drives these
    directly with explicit step ids.
    """

    def __init__(self, dag: StepDAG | None = None) -> None:
        self.dag = dag if dag is not None else StepDAG()

    def start(
        self,
        kind: str,
        step_id: Any,
        parent_id: Any = None,
        *,
        name: str = "",
        model: str | None = None,
        inputs: Any = None,
        metadata: Any = None,
    ) -> Step:
        step = Step(
            step_id=str(step_id),
            parent_id=str(parent_id) if parent_id is not None else None,
            kind=kind,
            name=name,
            model=model,
            inputs=inputs,
            metadata=dict(metadata) if isinstance(metadata, Mapping) else {},
        )
        return self.dag.add(step)

    def end(self, step_id: Any, outputs: Any = None) -> Step | None:
        step = self.dag.by_id(str(step_id))
        if step is not None:
            step.outputs = outputs
        return step


# Event-type name -> Step kind, for the "before" half of each callback pair.
_START_KINDS = {
    "before_agent_callback": "agent",
    "before_model_callback": "llm",
    "before_tool_callback": "tool",
}
_END_EVENTS = frozenset({"after_agent_callback", "after_model_callback", "after_tool_callback"})


class _EventCore(TraceforkAdkCore):
    """Dispatch a single dict-shaped ``BasePlugin`` callback event onto the event core."""

    def dispatch(self, event: Mapping[str, Any]) -> Step:
        etype = str(event.get("event") or event.get("type") or "")
        step_id = event.get("id")
        if etype in _START_KINDS:
            if step_id is None:
                step_id = id(event)
            return self.start(
                _START_KINDS[etype],
                step_id,
                event.get("parent_id"),
                name=str(event.get("name", "") or ""),
                model=event.get("model"),
                inputs=event.get("inputs"),
                metadata=event.get("metadata"),
            )
        if etype in _END_EVENTS:
            if step_id is not None:
                step = self.end(step_id, event.get("outputs"))
                if step is not None:
                    return step
            return Step(step_id=str(step_id if step_id is not None else id(event)), kind=etype)
        # Unknown event: record a neutral step so nothing is silently dropped.
        resolved_id = step_id if step_id is not None else id(event)
        return self.dag.add(
            Step(step_id=str(resolved_id), kind=etype or "unknown", name=str(event.get("name", "")))
        )


def make_plugin(core: TraceforkAdkCore | None = None) -> Any:
    """Build a real ``BasePlugin`` that forwards ADK callback events to a ``TraceforkAdkCore``.

    Guarded: raises ``ImportError`` (install hint) if ``google.adk`` is missing.
    The returned plugin carries ``.core``/``.dag`` for inspection; pass it to
    ``Runner(..., plugins=[plugin])`` yourself. Every callback is
    OBSERVER-ONLY (always returns ``None``) — see the module docstring for the
    best-effort id-pairing this uses (ADK gives no unique per-call id).
    """
    require_adk()
    from google.adk.plugins.base_plugin import BasePlugin

    the_core = core if core is not None else TraceforkAdkCore()

    class TraceforkAdkPlugin(BasePlugin):  # pragma: no cover - needs google-adk
        """Thin ADK adapter: every callback forwards to the neutral core, observer-only."""

        def __init__(self) -> None:
            super().__init__(name="tracefork")
            self.core = the_core
            self.dag = the_core.dag
            self._open: dict[tuple[str, str, str], list[str]] = {}

        def _ids(self, ctx: Any) -> tuple[str, str]:
            invocation_id = str(_get(ctx, "invocation_id", default="") or "")
            agent_name = str(_get(ctx, "agent_name", default="") or "")
            return invocation_id, agent_name

        def _push(self, kind: str, invocation_id: str, agent_name: str, **start_kwargs: Any) -> str:
            key = (kind, invocation_id, agent_name)
            open_ids = self._open.setdefault(key, [])
            step_id = f"{invocation_id}:{agent_name}:{kind}:{len(open_ids)}"
            open_ids.append(step_id)
            self.core.start(kind, step_id, parent_id=invocation_id or None, **start_kwargs)
            return step_id

        def _pop(self, kind: str, invocation_id: str, agent_name: str) -> str | None:
            open_ids = self._open.get((kind, invocation_id, agent_name))
            return open_ids.pop() if open_ids else None

        async def before_agent_callback(self, *, agent: Any, callback_context: Any) -> None:
            invocation_id, agent_name = self._ids(callback_context)
            self._push("agent", invocation_id, agent_name, name=agent_name)
            return None

        async def after_agent_callback(self, *, agent: Any, callback_context: Any) -> None:
            invocation_id, agent_name = self._ids(callback_context)
            step_id = self._pop("agent", invocation_id, agent_name)
            if step_id is not None:
                self.core.end(step_id)
            return None

        async def before_model_callback(self, *, callback_context: Any, llm_request: Any) -> None:
            invocation_id, agent_name = self._ids(callback_context)
            model = _get(llm_request, "model", default=None)
            inputs = _get(llm_request, "contents", default=None)
            self._push("llm", invocation_id, agent_name, model=model, inputs=inputs)
            return None

        async def after_model_callback(self, *, callback_context: Any, llm_response: Any) -> None:
            invocation_id, agent_name = self._ids(callback_context)
            step_id = self._pop("llm", invocation_id, agent_name)
            if step_id is not None:
                self.core.end(step_id, outputs=_get(llm_response, "content", default=None))
            return None

        async def before_tool_callback(
            self, *, tool: Any, tool_args: Any, tool_context: Any
        ) -> None:
            invocation_id, agent_name = self._ids(tool_context)
            name = str(_get(tool, "name", default="") or "")
            self._push("tool", invocation_id, agent_name, name=name, inputs=tool_args)
            return None

        async def after_tool_callback(
            self, *, tool: Any, tool_args: Any, tool_context: Any, result: Any
        ) -> None:
            invocation_id, agent_name = self._ids(tool_context)
            step_id = self._pop("tool", invocation_id, agent_name)
            if step_id is not None:
                self.core.end(step_id, outputs=result)
            return None

    return TraceforkAdkPlugin()


# ── the adapter ────────────────────────────────────────────────────────────────


class AdkAdapter(BaseFrameworkAdapter):
    """Bind an ADK agent's google-genai client to tracefork's transport + annotate its run."""

    name = "adk"

    def bind(
        self,
        target: Any,
        tape: Tape,
        mode: str = "replay",
        *,
        nondet: NondetSource | None = None,
        patch_uuid: bool = True,
        matcher: Any = None,
        redactor: Any = None,
        **kwargs: Any,
    ) -> BindResult:
        """Route ``target`` (a genai ``BaseApiClient``/``Client``/ADK ``Gemini``/
        ``LlmAgent``-shaped object) through tracefork.

        A ``Runner``, ``App``, ``Workflow`` or agent is bound together with
        everything it holds (sub-agents, agent tools, graph nodes, an explicit
        compaction summarizer), and a string or empty ``model`` is replaced by the
        resolved instance, which stays on the agent after ``teardown``. So do the
        injected clients, so a later call still cannot reach the network.

        Raises ``RuntimeError``, in either mode, when google-genai would send
        around the injected transport, and in replay mode when nothing was found
        to bind or any agent's model cannot be bound (record mode reports those in
        ``notes``). A resource saved before ``bind``
        (``interactions = client.interactions``) keeps the old clients; read it
        from the client again. Agents added to the tree after ``bind`` are not
        covered.

        ``replay`` mode needs no inner transport and no live client; ``record``
        mode sends each bound client's calls out through that client's own
        settings. With ``patch_uuid=True``, ``uuid.uuid4`` draws are logged to
        the tape in record mode and served from it in replay.
        """
        holders, completions, unbound = _collect_holders(_agent_tree(target))
        if mode == "replay" and (unbound or not (holders or completions)):
            what = (
                "agents " + ", ".join(unbound)
                if unbound
                else f"target ({type(target).__name__}): no model client found"
            )
            raise RuntimeError(
                f"tracefork cannot bind {what}. Their calls would reach the live API during replay."
            )
        router = UpstreamRouter() if mode == "record" and (holders or completions) else None

        # Always google-genai's BaseApiClient -- real-httpx-based (its own
        # `httpx` dependency, not anthropic's httpx2 fork; see
        # build_http_clients's docstring and pyproject.toml's CAP <1 note).
        sync_client, async_client, sync_t, async_t = build_http_clients(
            tape,
            mode,
            inner=router,
            async_inner=router,
            matcher=matcher,
            redactor=redactor,
            client_lib="httpx",
        )
        injected, assignments = _inject(
            holders,
            completions,
            sync_client,
            async_client,
            (sync_t, async_t) if mode == "record" else None,
        )
        installed = {(id(obj), name): client for obj, name, client in assignments}
        # Every holder is checked before any client is swapped or uuid4 patched.
        for holder, _ in holders:
            _force_httpx(
                holder,
                installed.get((id(holder), "_httpx_client"), sync_client),
                installed.get((id(holder), "_async_httpx_client"), async_client),
            )
        for _, owner in holders:
            _reset_client_caches(owner)
        for holder, _ in holders:
            _stub_vertex_auth(holder, mode)
        for obj, name, client in assignments:
            _set_attr(obj, name, client)
        if mode == "record" and assignments:
            sync_client = next(
                (c for _, n, c in assignments if n == _CLIENT_FIELDS[0]), sync_client
            )
            async_client = next(
                (c for _, n, c in assignments if n != _CLIENT_FIELDS[0]), async_client
            )

        active_nondet = self._bind_nondet(tape, mode, nondet, patch_uuid, matcher, redactor)

        notes = ""
        if not injected:
            notes = (
                "no google-genai BaseApiClient (_httpx_client/_async_httpx_client) found on "
                f"target ({type(target).__name__}) via the known candidate paths; "
                "nothing was injected"
            )
        elif unbound:
            notes = "not bound, their calls are neither recorded nor replayed: agents " + ", ".join(
                unbound
            )
        return BindResult(
            mode=mode,
            http_client=sync_client,
            http_async_client=async_client,
            transport=sync_t,
            async_transport=async_t,
            nondet=active_nondet,
            injected_fields=tuple(injected),
            notes=notes,
        )

    def on_step(self, event: Mapping[str, Any]) -> Step:
        """Map one ADK ``BasePlugin`` callback event (as a dict) to a neutral ``Step``.

        ``event["event"]`` is the callback name (``"before_model_callback"``,
        ``"after_tool_callback"``, ...); the rest are its payload fields.
        """
        core = _EventCore(self.dag)
        return core.dispatch(event)


# Register the built-in adapter at import time (never via the entry-point path).
register_framework_adapter(AdkAdapter())


__all__ = [
    "ADK_IMPORT_HINT",
    "AdkAdapter",
    "TraceforkAdkCore",
    "adk_available",
    "make_plugin",
    "require_adk",
]
