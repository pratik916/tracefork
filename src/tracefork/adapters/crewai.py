"""Optional CrewAI adapter.

Two seams, both reusing tracefork's *existing* byte capture — never a second one:

* **``bind``** targets CrewAI's actual httpx chokepoint. CrewAI never touches
  httpx directly — every model call goes through LiteLLM
  (``litellm.completion``/``litellm.acompletion``), which exposes a documented
  global customization point for exactly this: the module-level
  ``litellm.client_session`` (sync, ``httpx.Client``) and
  ``litellm.aclient_session`` (async, ``httpx.AsyncClient``) attributes (see
  LiteLLM's "Custom HTTP Handler" docs). ``bind`` sets both to httpx clients
  wrapping the *existing* ``TraceforkTransport``. ``target`` is the ``litellm``
  module itself (or a duck-typed stand-in exposing ``completion``/
  ``acompletion`` — used only to confirm the target looks like litellm before
  mutating it — plus assignable ``client_session``/``aclient_session``
  attributes); ``bind`` never imports ``litellm`` itself. It also flushes
  litellm's client cache, so a client built before ``bind`` is not reused.

  **Limits.** Only calls that go through litellm's OpenAI and Azure paths are
  captured: those read ``client_session``/``aclient_session``. CrewAI 1.x sends
  ``LLM(model="gpt-4o")`` through its own native provider class, which ``bind``
  does not touch: construct the LLM with ``is_litellm=True``.

  Because ``bind`` is global it cannot inspect the LLMs a crew will use. So from
  a replay ``bind`` until ``teardown``, a model-API request leaving through a real
  httpx, httpx2, aiohttp, requests or botocore transport (native providers, other
  litellm providers) raises ``RuntimeError`` before anything is sent. Such a
  request is recognised by its URL path (``_MODEL_API_PATH``). It is NOT blocked:
  on other paths, over websockets or gRPC, from a subprocess, or after
  ``teardown``. Record mode does not warn about uncaptured providers. For a hard
  guarantee run the replay under ``BoundaryGuard(confinement=...)``.
* **``on_step`` / ``make_event_listener``** turn ``crewai_event_bus`` events
  (crew/agent/task/tool/LLM-call boundaries) into neutral ``Step``s. The event
  bus is OBSERVER-ONLY here — it feeds the step-DAG, never a second capture
  path (the design invariant in ``adapters/base.py``).

Honesty note: CrewAI's event payloads carry no run_id/parent_run_id pair the way
LangChain's callbacks do, so the real listener leaves steps unparented (a flat
structure, not a verified tree) and does not handle error events. Start and end
events are paired by ``_EventPairer``; ``TraceforkCrewEventCore`` and its
``on_step`` dict dispatch take explicit ``id``/``parent_id`` events instead.

``crewai`` is OPTIONAL, and on its own does not install ``litellm``; tracefork's
``crewai`` extra asks for ``crewai[litellm]``. Nothing here imports it at module
load: the availability guard and ``make_event_listener`` are the only places a
real import happens, so ``import tracefork`` and the whole offline test suite run
with it NOT installed.
"""

from __future__ import annotations

import importlib
import re
import sys
import threading
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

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

CREWAI_IMPORT_HINT = (
    "CrewAI support needs the optional 'crewai' extra: pip install 'tracefork[crewai]'"
)

# The two litellm top-level callables bind() checks for before mutating a
# target, to confirm it actually looks like the litellm module.
_LITELLM_SIGNATURE_ATTRS = ("completion", "acompletion")


# ── availability guard (mirrors adapters/langchain.py) ──────────────────────


def crewai_available() -> bool:
    """Whether the optional ``crewai`` package is importable."""
    try:
        import crewai  # noqa: F401
    except ImportError:
        return False
    return True


def require_crewai() -> None:
    """Raise a helpful ``ImportError`` if ``crewai`` is missing.

    Attempts the import itself (rather than delegating to
    ``crewai_available()``) and chains the real cause via ``from exc``, so an
    installed-but-broken ``crewai`` surfaces its own error instead of being
    masked as "not installed".
    """
    try:
        import crewai  # noqa: F401
    except ImportError as exc:
        raise ImportError(CREWAI_IMPORT_HINT) from exc


# ── framework-independent event core (fully offline-testable) ──────────────────


class TraceforkCrewEventCore:
    """Accumulate a ``StepDAG`` from CrewAI event-bus events, framework-free.

    ``start``/``end`` mirror a start/end event pair (crew kickoff, agent
    execution, task, tool usage, LLM call); nothing here imports CrewAI, so a
    test drives these directly with explicit step ids.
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


# Start-event type name -> Step kind; end events are listed in _END_EVENTS.
_START_KINDS = {
    "crew_kickoff_started": "crew",
    "agent_execution_started": "agent",
    "task_started": "task",
    "tool_usage_started": "tool",
    "llm_call_started": "llm",
}
_END_EVENTS = frozenset(
    {
        "crew_kickoff_completed",
        "agent_execution_completed",
        "task_completed",
        "tool_usage_finished",
        "llm_call_completed",
    }
)


class _EventCore(TraceforkCrewEventCore):
    """Dispatch a single dict-shaped event-bus event onto the event core."""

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


# ── pairing real start and end events (framework-free) ─────────────────────────


def _object_key(kind: str, event: Any) -> str | None:
    """``agent:<id>`` / ``task:<id>`` from the event's sub-object, when it has one.

    The kind prefix keeps apart an agent step and the task step it runs under:
    agent events carry both objects.
    """
    ident = getattr(getattr(event, kind, None), "id", None)
    return f"{kind}:{ident}" if ident is not None else None


def _call_key(kind: str, event: Any) -> str | None:
    call_id = getattr(event, "call_id", None)
    return f"llm:{call_id}" if kind == "llm" and call_id else None


class _EventPairer:
    """Match each end event to the step its start event opened.

    An LLM call pairs on ``call_id``; everything else on the end event's
    ``started_event_id``, which the bus sets to the start event's ``event_id``.
    Events without those (older releases, or an empty scope stack) pair on the
    agent/task object id; a tool event without them stays unpaired. The bus runs
    sync handlers in a thread pool, so an end can be handled before its start:
    its output is held until the start arrives.
    """

    def __init__(self, core: TraceforkCrewEventCore) -> None:
        self.core = core
        self._lock = threading.Lock()
        self._step_ids: dict[str, str] = {}
        self._pending: dict[str, tuple[str, Any]] = {}

    def start(self, kind: str, event: Any, **fields: Any) -> None:
        primary = _call_key(kind, event) or getattr(event, "event_id", None)
        keys = [str(k) for k in (primary, _object_key(kind, event)) if k]
        step_id = keys[0] if keys else str(id(event))
        with self._lock:
            step = self.core.start(kind, step_id, **fields)
            for key in keys:
                self._step_ids[key] = step_id
                pending = self._pending.pop(key, None)
                if pending is not None and pending[0] == kind:
                    step.outputs = pending[1]

    def end(self, kind: str, event: Any, outputs: Any) -> None:
        # One key only: falling back after a primary miss would close an earlier
        # run of the same agent or task while this run's start is still queued.
        key = (
            _call_key(kind, event)
            or getattr(event, "started_event_id", None)
            or _object_key(kind, event)
        )
        if not key:
            return
        with self._lock:
            step_id = self._step_ids.get(str(key))
            if step_id is None:
                self._pending[str(key)] = (kind, outputs)
                return
            step = self.core.dag.by_id(step_id)
            # A mismatched bus scope can hand back another step's event id.
            if step is not None and step.kind == kind:
                step.outputs = outputs


def make_event_listener(core: TraceforkCrewEventCore | None = None) -> Any:
    """Build a real ``BaseEventListener`` that forwards ``crewai_event_bus`` events.

    Guarded: raises ``ImportError`` (install hint) if ``crewai`` is missing. The
    returned listener carries ``.core``/``.dag`` for inspection. Registers a
    representative set of crew/agent/task/tool/LLM-call boundary events
    (``crewai.events``). Steps are left unparented — see the module docstring.
    """
    require_crewai()
    from crewai.events import (
        AgentExecutionCompletedEvent,
        AgentExecutionStartedEvent,
        BaseEventListener,
        CrewKickoffCompletedEvent,
        CrewKickoffStartedEvent,
        LLMCallCompletedEvent,
        LLMCallStartedEvent,
        TaskCompletedEvent,
        TaskStartedEvent,
        ToolUsageFinishedEvent,
        ToolUsageStartedEvent,
    )

    the_core = core if core is not None else TraceforkCrewEventCore()

    pairer = _EventPairer(the_core)

    class TraceforkEventListener(BaseEventListener):  # pragma: no cover - needs crewai
        """Thin CrewAI adapter: every handler forwards to the neutral core."""

        def __init__(self) -> None:
            super().__init__()
            self.core = the_core
            self.dag = the_core.dag

        def setup_listeners(self, event_bus: Any) -> None:
            @event_bus.on(CrewKickoffStartedEvent)
            def _crew_started(source: Any, event: Any) -> None:
                name = str(getattr(event, "crew_name", "") or "")
                pairer.start("crew", event, name=name)

            @event_bus.on(CrewKickoffCompletedEvent)
            def _crew_completed(source: Any, event: Any) -> None:
                pairer.end("crew", event, getattr(event, "output", None))

            @event_bus.on(AgentExecutionStartedEvent)
            def _agent_started(source: Any, event: Any) -> None:
                agent = getattr(event, "agent", None)
                pairer.start("agent", event, name=str(getattr(agent, "role", "") or ""))

            @event_bus.on(AgentExecutionCompletedEvent)
            def _agent_completed(source: Any, event: Any) -> None:
                pairer.end("agent", event, getattr(event, "output", None))

            @event_bus.on(TaskStartedEvent)
            def _task_started(source: Any, event: Any) -> None:
                task = getattr(event, "task", None)
                description = str(getattr(task, "description", "") or "")
                pairer.start("task", event, name=description)

            @event_bus.on(TaskCompletedEvent)
            def _task_completed(source: Any, event: Any) -> None:
                pairer.end("task", event, getattr(event, "output", None))

            @event_bus.on(ToolUsageStartedEvent)
            def _tool_started(source: Any, event: Any) -> None:
                pairer.start("tool", event, name=str(getattr(event, "tool_name", "") or ""))

            @event_bus.on(ToolUsageFinishedEvent)
            def _tool_finished(source: Any, event: Any) -> None:
                pairer.end("tool", event, getattr(event, "output", None))

            @event_bus.on(LLMCallStartedEvent)
            def _llm_started(source: Any, event: Any) -> None:
                pairer.start("llm", event, model=getattr(event, "model", None))

            @event_bus.on(LLMCallCompletedEvent)
            def _llm_completed(source: Any, event: Any) -> None:
                pairer.end("llm", event, getattr(event, "response", None))

    return TraceforkEventListener()


# ── replay: refuse model calls that bypass the bound sessions ──────────────────

# Chat/completion/embedding endpoints of the providers crewai and litellm speak to.
_MODEL_API_PATH = re.compile(
    r"(/chat/completions|/completions|/responses|/embeddings|/v\d+(beta)?/messages"
    r"|:(g|streamG)enerateContent|:(r|streamR)awPredict|/converse(-stream)?"
    r"|/invoke(-with-response-stream)?|/api/(chat|generate)|/v\d+/chat"
    r"|/text/(chat|generation)(_stream)?|:(p|serverStreamingP)redict"
    r"|/invocations(-response-stream)?)$"
)


def _refuse_model_call(method: Any, url: Any) -> None:
    parts = urlsplit(str(url))
    if str(method).upper() == "POST" and _MODEL_API_PATH.search(parts.path):
        raise RuntimeError(
            f"tracefork replay: a model call to {parts.hostname}{parts.path} went around "
            "litellm's client_session and was refused. Only litellm's OpenAI and Azure "
            "paths replay; construct the LLM with is_litellm=True."
        )


def _from_request(request: Any, *_: Any, **__: Any) -> tuple[Any, Any]:
    return request.method, request.url


# (module, class, method, is_async, how to read (method, url) off the arguments)
_REAL_TRANSPORTS: tuple[tuple[str, str, str, bool, Callable[..., tuple[Any, Any]]], ...] = (
    ("httpx", "HTTPTransport", "handle_request", False, _from_request),
    (
        "httpx",
        "AsyncHTTPTransport",
        "handle_async_request",
        True,
        _from_request,
    ),
    ("httpx2", "HTTPTransport", "handle_request", False, _from_request),
    (
        "httpx2",
        "AsyncHTTPTransport",
        "handle_async_request",
        True,
        _from_request,
    ),
    ("aiohttp", "ClientSession", "_request", True, lambda method, url, *_, **__: (method, url)),
    ("requests.adapters", "HTTPAdapter", "send", False, _from_request),
    (
        "botocore.httpsession",
        "URLLib3Session",
        "send",
        False,
        _from_request,
    ),
)


def _guarded(original: Any, is_async: bool, read: Callable[..., tuple[Any, Any]]) -> Any:
    if is_async:

        async def send_async(self: Any, *args: Any, **kwargs: Any) -> Any:
            if send_async.live:  # type: ignore[attr-defined]
                _refuse_model_call(*read(*args, **kwargs))
            return await original(self, *args, **kwargs)

        send_async.live = True  # type: ignore[attr-defined]
        return send_async

    def send(self: Any, *args: Any, **kwargs: Any) -> Any:
        if send.live:  # type: ignore[attr-defined]
            _refuse_model_call(*read(*args, **kwargs))
        return original(self, *args, **kwargs)

    send.live = True  # type: ignore[attr-defined]
    return send


def _guard_real_transports() -> list[tuple[Any, str, Any, Any]]:
    """Patch every installed real transport; returns what ``_unguard`` undoes."""
    patched: list[tuple[Any, str, Any, Any]] = []
    for module_name, class_name, method, is_async, read in _REAL_TRANSPORTS:
        try:
            cls = getattr(importlib.import_module(module_name), class_name)
        except (ImportError, AttributeError):
            continue
        original = cls.__dict__[method]
        wrapper = _guarded(original, is_async, read)
        setattr(cls, method, wrapper)
        patched.append((cls, method, original, wrapper))
    return patched


def _unguard(patched: list[tuple[Any, str, Any, Any]]) -> None:
    for cls, method, original, wrapper in reversed(patched):
        # A wrapper another guard has since wrapped stays in place, switched off.
        wrapper.live = False
        if cls.__dict__.get(method) is wrapper:
            setattr(cls, method, original)


def _litellm_default_client(target: Any, client_cls: Any, is_async: bool) -> Any:
    """The client litellm would build when the session is unset."""
    utils = sys.modules.get("litellm.llms.openai.common_utils")
    litellm: Any = sys.modules.get("litellm")
    if utils is not None and target is litellm:
        factory = utils.BaseOpenAILLM
        build = factory._get_async_http_client if is_async else factory._get_sync_http_client
        # The factories return the current session when one is set, which after an
        # earlier bind is a tracefork client still recording to that bind's tape.
        sessions = target.client_session, target.aclient_session
        target.client_session = target.aclient_session = None
        try:
            return build()
        finally:
            target.client_session, target.aclient_session = sessions
    return client_cls(follow_redirects=True)


# ── the adapter ────────────────────────────────────────────────────────────────


def _flush_client_cache(target: Any) -> None:
    """litellm caches its provider clients under a key that ignores
    ``client_session``: one built earlier would keep being used."""
    cache = getattr(target, "in_memory_llm_clients_cache", None)
    if cache is not None:
        cache.flush_cache()


class CrewAIAdapter(BaseFrameworkAdapter):
    """Bind CrewAI's LiteLLM httpx chokepoint to tracefork + annotate its run."""

    name = "crewai"

    def __init__(self) -> None:
        super().__init__()
        self._guard: list[tuple[Any, str, Any, Any]] = []
        self._recording: tuple[Any, dict[str, tuple[Any, Any]]] | None = None

    def _end_recording(self) -> None:
        """Give litellm its own sessions back: it is global, so calls made after
        a recording ends would otherwise keep landing on the finished tape."""
        if self._recording is None:
            return
        target, sessions = self._recording
        self._recording = None
        for name, (ours, original) in sessions.items():
            if getattr(target, name, None) is ours:
                setattr(target, name, original)
        _flush_client_cache(target)

    def teardown(self) -> None:
        self._end_recording()
        _unguard(self._guard)
        self._guard = []
        super().teardown()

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
        """Route ``target`` (the ``litellm`` module, or a duck-typed stand-in) through tracefork.

        ``replay`` mode needs no inner transport, raises ``RuntimeError`` for any
        other target (a ``Crew``, ``Agent`` or ``LLM``), and refuses model calls
        that bypass the sessions until ``teardown`` (see the module docstring).
        ``record`` mode sends each call out through the session ``target`` held,
        or litellm's default client when it held none. With ``patch_uuid=True``,
        ``uuid.uuid4`` draws are logged to the tape in record mode and served from
        it in replay.
        """
        self._end_recording()
        looks_like_litellm = all(hasattr(target, attr) for attr in _LITELLM_SIGNATURE_ATTRS)
        if mode == "replay" and not looks_like_litellm:
            raise RuntimeError(
                f"tracefork cannot bind {type(target).__name__}: CrewAI is bound globally, "
                "so pass the litellm module. Otherwise its calls would reach the live API "
                "during replay."
            )

        router = UpstreamRouter() if mode == "record" and looks_like_litellm else None

        # litellm.client_session/aclient_session are documented (see this
        # method's own docstring above) as real httpx.Client/AsyncClient --
        # never anthropic's httpx2 fork (litellm hard-depends on real httpx
        # itself; see build_http_clients's docstring and pyproject.toml's
        # CAP <1 note).
        sync_client, async_client, sync_t, async_t = build_http_clients(
            tape,
            mode,
            inner=router,
            async_inner=router,
            matcher=matcher,
            redactor=redactor,
            client_lib="httpx",
        )

        injected: list[str] = []
        if looks_like_litellm:
            if router is not None:
                upstream, async_upstream = (
                    original_client(target, name, getattr(target, name, None))
                    or _litellm_default_client(target, type(client), is_async)
                    for name, client, is_async in (
                        ("client_session", sync_client, False),
                        ("aclient_session", async_client, True),
                    )
                )
                sync_client = routed_client(type(sync_client), sync_t, upstream)
                async_client = routed_client(type(async_client), async_t, async_upstream)
            else:
                for name in ("client_session", "aclient_session"):
                    original_client(target, name, getattr(target, name, None))
            _flush_client_cache(target)
            if router is not None:
                self._recording = (
                    target,
                    {
                        name: (ours, original_client(target, name, getattr(target, name, None)))
                        for name, ours in (
                            ("client_session", sync_client),
                            ("aclient_session", async_client),
                        )
                    },
                )
            target.client_session = sync_client
            target.aclient_session = async_client
            injected = ["client_session", "aclient_session"]

        _unguard(self._guard)
        self._guard = _guard_real_transports() if mode == "replay" else []
        active_nondet = self._bind_nondet(tape, mode, nondet, patch_uuid, matcher, redactor)

        notes = (
            ""
            if injected
            else (
                "target does not look like the litellm module (missing "
                "completion/acompletion); nothing was injected"
            )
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
        """Map one CrewAI event-bus event (as a dict) to a neutral ``Step``.

        ``event["event"]`` is the event type name (``"task_started"``,
        ``"llm_call_completed"``, ...); the rest are its payload fields.
        """
        core = _EventCore(self.dag)
        return core.dispatch(event)


# Register the built-in adapter at import time (never via the entry-point path).
register_framework_adapter(CrewAIAdapter())


__all__ = [
    "CREWAI_IMPORT_HINT",
    "CrewAIAdapter",
    "TraceforkCrewEventCore",
    "crewai_available",
    "make_event_listener",
    "require_crewai",
]
