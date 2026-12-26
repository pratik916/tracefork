"""Framework adapter seam: route a framework's LLM client through tracefork,
and overlay a framework-neutral **step-DAG** (annotation only).

Design invariant (see the repo ``CLAUDE.md`` and the feature research): the
byte seam stays at the httpx2 transport (``transport.py``). A framework's
tracing/callback API is **observer-only** here — it feeds a structure/annotation
layer (``Step`` / ``StepDAG``), never a second capture path. An adapter's real
job is ``bind()``: point the framework's underlying LLM client at tracefork's
*existing* ``TraceforkTransport`` (+ optional ``NondetSource``), reusing the
record/replay seam rather than re-capturing at the framework layer. That is what
keeps a framework run **bit-exact and $0** on replay — the same contract every
other seam in tracefork inherits from ``transport.py``.

Nothing in this module imports any third-party framework; it is pure, offline,
and fully testable with synthetic callback events and a fake LLM client. The
concrete adapters (``adapters/langchain.py``, ``openai_agents.py``,
``crewai.py``, ``autogen.py``, ``adk.py``, ``pydantic_ai.py``,
``shepherd.py``) guard their framework imports and register themselves here.
"""

from __future__ import annotations

import inspect
import uuid as _uuid_module
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx2

from ..matcher import RequestMatcher
from ..nondet import (
    SDK_IDS_PROVENANCE_KEY,
    NondetSource,
    RecordingNondet,
    ReplayNondet,
    UuidPatch,
    replay_nondet,
)
from ..plugins import ADAPTER_GROUP, Registry
from ..redact import Redactor, capture_redactor
from ..tape import Tape
from ..transport import AsyncTraceforkTransport, TraceforkTransport

__all__ = [
    "LLM_STEP_KINDS",
    "Step",
    "StepDAG",
    "BindError",
    "BindResult",
    "build_http_clients",
    "sdk_transports",
    "inject_sdk_clients",
    "set_attr",
    "owns_attr",
    "require_injection",
    "FrameworkAdapter",
    "BaseFrameworkAdapter",
    "register_framework_adapter",
    "get_framework_adapter",
    "registered_framework_adapters",
    "load_adapter_entry_points",
]


# LLM-flavoured step kinds — the two the blame/report seam treats as model calls.
LLM_STEP_KINDS = ("llm", "chat_model")


@dataclass
class Step:
    """One framework-neutral node in a run's step-DAG (a tape *annotation*).

    A ``Step`` is structure only — it never carries the bit-exact request/response
    bytes (those live in the tape's ``exchanges``). ``tape_index`` links an LLM
    step to the tape exchange it produced, so the report/blame seam can line up a
    framework's chain/tool structure with the raw byte record.
    """

    step_id: str
    parent_id: str | None = None
    kind: str = ""
    name: str = ""
    model: str | None = None
    tape_index: int | None = None
    inputs: Any = None
    outputs: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def is_llm(self) -> bool:
        """Whether this step is a model call (``"llm"`` or ``"chat_model"``)."""
        return self.kind in LLM_STEP_KINDS


@dataclass
class StepDAG:
    """An ordered, parent-linked overlay of a framework run.

    Steps are held in insertion order (a run's natural, deterministic order);
    parent/child structure is recovered from each step's ``parent_id``. This is
    the single normalized shape every framework adapter targets, so downstream
    consumers (report, blame annotation) never learn one framework's run-tree
    schema.
    """

    steps: list[Step] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self) -> Any:
        return iter(self.steps)

    def add(self, step: Step) -> Step:
        """Append ``step`` (overwriting any existing step with the same id)."""
        for i, existing in enumerate(self.steps):
            if existing.step_id == step.step_id:
                self.steps[i] = step
                return step
        self.steps.append(step)
        return step

    def by_id(self, step_id: str) -> Step | None:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def children(self, step_id: str) -> list[Step]:
        return [s for s in self.steps if s.parent_id == step_id]

    def roots(self) -> list[Step]:
        """Steps whose parent is absent from the DAG (top-level nodes)."""
        ids = {s.step_id for s in self.steps}
        return [s for s in self.steps if s.parent_id is None or s.parent_id not in ids]

    def of_kind(self, kind: str) -> list[Step]:
        return [s for s in self.steps if s.kind == kind]

    def llm_steps(self) -> list[Step]:
        """Every model-call step, in order — the ones that map to tape exchanges."""
        return [s for s in self.steps if s.is_llm()]

    def assign_tape_indices(self) -> None:
        """Number the LLM steps 0..n in DAG order, mirroring tape exchange order.

        The byte seam records one exchange per model call in the order the agent
        made them; a single-process framework run makes them in DAG order, so
        this is the annotation-to-tape linkage the report/blame seam reads.
        """
        for i, step in enumerate(self.llm_steps()):
            step.tape_index = i

    @classmethod
    def from_steps(cls, steps: Iterable[Step]) -> StepDAG:
        dag = cls()
        for step in steps:
            dag.add(step)
        return dag

    @classmethod
    def from_run_tree(
        cls,
        tree: Any,
        *,
        parent_id: str | None = None,
        _dag: StepDAG | None = None,
    ) -> StepDAG:
        """Flatten a framework run tree (nested nodes) into one ordered step-DAG.

        Accepts a single root node, or an iterable of root nodes, where each node
        is either a mapping or an object exposing the LangChain/LangSmith run-tree
        surface: an id (``id`` / ``step_id`` / ``run_id``), a kind
        (``kind`` / ``run_type``), a ``name``, an optional ``model``, and nested
        children under ``children`` / ``child_runs``. Depth-first, preserving each
        node's child order, so the flattening is deterministic.
        """
        dag = _dag if _dag is not None else cls()
        if tree is None:
            return dag
        if _is_node_sequence(tree):
            for node in tree:
                cls.from_run_tree(node, parent_id=parent_id, _dag=dag)
            return dag
        step = _node_to_step(tree, parent_id)
        dag.add(step)
        for child in _node_children(tree):
            cls.from_run_tree(child, parent_id=step.step_id, _dag=dag)
        return dag


def _is_node_sequence(tree: Any) -> bool:
    return isinstance(tree, (list, tuple))


def _node_get(node: Any, *keys: str, default: Any = None) -> Any:
    """Read the first present attribute/key from ``node`` (mapping or object)."""
    if isinstance(node, Mapping):
        for key in keys:
            if key in node:
                return node[key]
        return default
    for key in keys:
        if hasattr(node, key):
            return getattr(node, key)
    return default


def _node_children(node: Any) -> list[Any]:
    children = _node_get(node, "children", "child_runs", default=None)
    return list(children) if children else []


def _node_to_step(node: Any, parent_id: str | None) -> Step:
    raw_id = _node_get(node, "id", "step_id", "run_id", default=None)
    step_id = str(raw_id) if raw_id is not None else _uuid_module.uuid4().hex
    explicit_parent = _node_get(node, "parent_id", "parent_run_id", default=None)
    kind = _node_get(node, "kind", "run_type", default="") or ""
    return Step(
        step_id=step_id,
        parent_id=str(explicit_parent) if explicit_parent is not None else parent_id,
        kind=str(kind),
        name=str(_node_get(node, "name", default="") or ""),
        model=_node_get(node, "model", default=None),
        metadata=_node_get(node, "metadata", "extra", default=None) or {},
    )


@dataclass
class BindResult:
    """What ``FrameworkAdapter.bind`` injected — returned for inspection/teardown.

    ``http_client`` / ``http_async_client`` are the clients (wrapping a
    ``TraceforkTransport``) that were routed into the framework's LLM client —
    ``httpx2.Client``/``AsyncClient`` for an Anthropic-SDK-shaped target, or real
    ``httpx.Client``/``AsyncClient`` for an openai/google-genai/litellm-shaped one
    (see ``build_http_clients``'s ``client_lib`` parameter); ``nondet`` is the
    ``NondetSource`` the caller should hand the framework for its own clock/id
    draws (replay mode installs a ``ReplayNondet`` from the tape).
    ``injected_fields`` names what ``bind`` mutated, and ``notes`` records
    anything the adapter could not fully wire (honest, not silent). A replay
    ``bind`` that injects nothing raises ``BindError`` instead, unless there is
    no target to leak through (see ``require_injection``).
    """

    mode: str
    http_client: Any | None = None
    http_async_client: Any | None = None
    transport: TraceforkTransport | None = None
    async_transport: AsyncTraceforkTransport | None = None
    nondet: NondetSource | None = None
    injected_fields: tuple[str, ...] = ()
    notes: str = ""


class BindError(RuntimeError):
    """``bind`` cannot promise that the target's requests go through tracefork."""


class _MissingInner:
    """Record-mode stand-in for the sync or async side a target does not have."""

    def __init__(self, side: str) -> None:
        self._side = side

    def handle_request(self, request: Any) -> Any:
        raise RuntimeError(
            f"record mode: the bound target has no {self._side} client transport to record through"
        )

    async def handle_async_request(self, request: Any) -> Any:
        return self.handle_request(request)


def set_attr(obj: Any, name: str, value: Any) -> None:
    """Assign ``obj.name = value``, falling back through pydantic's guardrails."""
    try:
        setattr(obj, name, value)
    except Exception:  # pragma: no cover - pydantic-version dependent
        object.__setattr__(obj, name, value)


def owns_attr(obj: Any, name: str) -> bool:
    """Whether ``obj`` declares ``name`` itself. A name reached only through
    ``__getattr__`` belongs to a wrapped object: writing it on ``obj`` would
    leave that object, which sends the requests, on its original client."""
    missing = object()
    if inspect.getattr_static(obj, name, missing) is not missing:
        return True
    # Pydantic private attributes live outside the instance dict.
    return name in inspect.getattr_static(type(obj), "__private_attributes__", {})


def require_injection(injected: Sequence[str], mode: str, target: Any, detail: str = "") -> None:
    """Raise ``BindError`` when a replay ``bind`` replaced no client on
    ``target``: its requests would still reach the real provider. ``None`` or a
    bare ``object()`` holds no client, so it passes and the caller wires the
    returned clients itself."""
    if injected or mode != "replay" or target is None or type(target) is object:
        return
    raise BindError(
        f"replay: nothing was injected into {type(target).__name__}, so its requests "
        "would still go through the original client. Bind the model that holds the SDK "
        "client, and give it an explicit client if it builds one lazily. " + detail
    )


def _sdk_clients(
    target: Any, async_attrs: Sequence[str], sync_attrs: Sequence[str]
) -> list[tuple[str, Any, bool]]:
    """``(attribute, client, is_async)`` for the first SDK client under each
    name list. The client's own HTTP client decides ``is_async``, since a sync
    one may sit under an async-sounding name; the list is only the fallback."""
    found: list[tuple[str, Any, bool]] = []
    for names, listed_async in ((async_attrs, True), (sync_attrs, False)):
        for name in names:
            client = getattr(target, name, None)
            if client is None or not hasattr(client, "copy") or not owns_attr(target, name):
                continue
            http = getattr(client, "_client", None)
            if hasattr(http, "aclose"):
                is_async = True
            elif hasattr(http, "close"):
                is_async = False
            else:
                is_async = listed_async
            found.append((name, client, is_async))
            break
    return found


def sdk_transports(
    target: Any, async_attrs: Sequence[str], sync_attrs: Sequence[str]
) -> tuple[Any, Any]:
    """Best-effort ``(sync, async)`` inner transports of a target's SDK clients,
    for record mode."""
    transports: dict[bool, Any] = {False: None, True: None}
    for _name, client, is_async in _sdk_clients(target, async_attrs, sync_attrs):
        http = getattr(client, "_client", None)
        transports[is_async] = transports[is_async] or getattr(http, "_transport", None)
    return transports[False], transports[True]


def inject_sdk_clients(
    target: Any,
    sync_client: Any,
    async_client: Any,
    async_attrs: Sequence[str],
    sync_attrs: Sequence[str],
) -> list[str]:
    """Swap each found SDK client for a copy on the matching tracefork client;
    returns the attribute names replaced."""
    injected: list[str] = []
    for name, client, is_async in _sdk_clients(target, async_attrs, sync_attrs):
        http_client = async_client if is_async else sync_client
        replacement = client.copy(http_client=http_client)
        set_attr(target, name, replacement)
        if getattr(target, name) is replacement:
            injected.append(name)
    return injected


# Marks the transports built here, so a `Recorder`'s own transport is left alone.
_ADAPTER_TRANSPORT = "_tracefork_adapter"


def _below_adapter_transports(inner: Any) -> Any:
    while getattr(inner, _ADAPTER_TRANSPORT, False) is True:
        inner = inner.inner
    return inner


def build_http_clients(
    tape: Tape,
    mode: str,
    *,
    inner: Any | None = None,
    async_inner: Any | None = None,
    matcher: RequestMatcher | None = None,
    redactor: Redactor | None = None,
    client_lib: str = "httpx2",
) -> tuple[Any, Any, TraceforkTransport, AsyncTraceforkTransport]:
    """Build the sync+async http clients an adapter injects into a framework.

    This is the one place adapters reuse the existing capture seam: each client
    wraps a ``TraceforkTransport``/``AsyncTraceforkTransport`` in exactly the
    mode/matcher/redactor contract ``transport.py`` already owns. ``replay`` mode
    needs no inner transport (an unrecorded request is a hard error, per
    ``transport.py``); ``record`` mode requires the framework client's current
    transport as ``inner`` so live calls still reach the network. A target with
    only a sync or only an async client may leave the other inner ``None``: that
    side raises ``RuntimeError`` if it is ever used (both ``None`` still raises
    ``ValueError`` here).

    Recording an already-bound object again records through the transport
    underneath the earlier bind, so the earlier tape stops growing.

    ``client_lib`` picks which transport library the returned clients are built
    from — ``"httpx2"`` (default, unchanged from before this parameter existed)
    for a target whose own SDK is Anthropic's (``anthropic>=1`` requires a real
    ``httpx2.Client`` — see the ``CAP <1`` note in ``pyproject.toml``), or
    ``"httpx"`` for a target whose own SDK is still real-httpx-based (openai,
    google-genai, litellm — every non-Anthropic adapter in this package).
    **Every caller must pass the flavor its OWN target actually needs** — mixing
    them up reintroduces exactly the bug this parameter exists to fix: openai's
    ``.copy(http_client=...)`` isinstance-checks its argument against real
    ``httpx.Client`` specifically and raises ``TypeError`` on an ``httpx2.Client``
    (verified against the installed ``openai`` 2.x), the same failure class the
    ``CAP <1`` note documents on the Anthropic side. Passing ``"httpx"`` needs
    real ``httpx`` importable; when it genuinely is not (never true for a REAL
    openai/google-genai/litellm client, since each hard-depends on ``httpx``
    itself — only ever true for a permissive test double that does not care
    which flavor it receives), this transparently falls back to the ``"httpx2"``
    clients rather than raising, so the offline adapter test suite (no framework
    extra installed) is unaffected.

    Both flavors reuse ``transport.py``'s SAME capture/replay/matching/redaction
    logic unchanged — ``TraceforkTransport``/``AsyncTraceforkTransport`` accept a
    ``response_cls`` for exactly this (see their docstrings); this is one
    canonical byte seam with two library-flavored outputs, never a second
    capture path.
    """
    if client_lib not in ("httpx2", "httpx"):
        raise ValueError(f"client_lib must be 'httpx2' or 'httpx', got {client_lib!r}")

    client_module: Any = httpx2
    response_cls: Any = httpx2.Response
    if client_lib == "httpx":
        try:
            import httpx as _httpx
        except ImportError:
            _httpx = None  # see docstring: only reachable with no real SDK in play
        if _httpx is not None:
            client_module = _httpx
            response_cls = _httpx.Response

    if mode == "record":
        had_client = inner is not None or async_inner is not None
        inner = _below_adapter_transports(inner)
        async_inner = _below_adapter_transports(async_inner)
        if had_client and inner is None and async_inner is None:
            raise BindError(
                "record: the target is still bound for replay and its original client is "
                "gone; record with a fresh model or client"
            )

    if mode == "record" and (inner is None) != (async_inner is None):
        inner = inner or _MissingInner("sync")
        async_inner = async_inner or _MissingInner("async")

    sync_transport = TraceforkTransport(
        mode, tape, inner, matcher=matcher, redactor=redactor, response_cls=response_cls
    )
    async_transport = AsyncTraceforkTransport(
        mode, tape, async_inner, matcher=matcher, redactor=redactor, response_cls=response_cls
    )
    for transport in (sync_transport, async_transport):
        setattr(transport, _ADAPTER_TRANSPORT, True)
    return (
        client_module.Client(transport=sync_transport),
        client_module.AsyncClient(transport=async_transport),
        sync_transport,
        async_transport,
    )


@runtime_checkable
class FrameworkAdapter(Protocol):
    """Bind a framework's LLM client to tracefork, and annotate its run.

    Three responsibilities, matching the design (byte seam at httpx2, callbacks as
    annotation):

    * ``bind`` — route the framework's underlying LLM client through
      ``TraceforkTransport`` (+ a ``NondetSource``), returning a ``BindResult``.
    * ``on_step`` — turn one framework callback/tracing event into a neutral
      ``Step`` (a tape annotation), for assembling a ``StepDAG``.
    * ``teardown`` — undo anything global ``bind`` installed (e.g. a uuid patch).
    """

    name: str

    def bind(self, target: Any, tape: Tape, mode: str = "replay", **kwargs: Any) -> BindResult: ...

    def on_step(self, event: Mapping[str, Any]) -> Step: ...

    def teardown(self) -> None: ...


class BaseFrameworkAdapter:
    """Shared plumbing for concrete adapters (uuid patch lifecycle + a DAG).

    Subclasses implement ``bind`` (framework-specific injection) and ``on_step``
    (framework-specific event mapping); everything else — the ``StepDAG`` an
    adapter accumulates, the optional uuid patch, and ``teardown`` — is handled
    here so each concrete adapter stays small. Call ``teardown`` after record as
    well as replay: both patch ``uuid.uuid4``. ``teardown`` leaves the bound
    target on tracefork's clients; bind it again to move it to another tape. A
    target bound for replay cannot be recorded afterwards: its original client is
    gone, so use a fresh one.
    """

    name = "base"
    #: Packages whose modules did ``from uuid import uuid4`` for ids that reach
    #: a request body.
    uuid_packages: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.dag = StepDAG()
        self._uuid_patch: UuidPatch | None = None

    def _replay_nondet(self, tape: Tape) -> ReplayNondet:
        return replay_nondet(tape.draws, tape.provenance)

    def _install_uuid_patch(self, nondet: NondetSource | None) -> None:
        """Replace this adapter's uuid patch. A replay source whose tape never
        logged uuids leaves ``uuid4`` real."""
        if self._uuid_patch is not None:
            self._uuid_patch.restore()
            self._uuid_patch = None
        if not getattr(nondet, "covers_uuids", True):
            return
        self._uuid_patch = UuidPatch(nondet, packages=self.uuid_packages)
        self._uuid_patch.install()

    def _bind_nondet(
        self,
        tape: Tape,
        mode: str,
        nondet: NondetSource | None,
        patch_uuid: bool,
        matcher: RequestMatcher | None = None,
        redactor: Redactor | None = None,
    ) -> NondetSource | None:
        """The ``NondetSource`` for ``BindResult``, with ``uuid4`` patched when
        ``patch_uuid``: replay serves the tape's draws, record logs to them."""
        if mode == "replay":
            if nondet is None:
                nondet = self._replay_nondet(tape)
            if patch_uuid:
                self._install_uuid_patch(nondet)
            return nondet
        if mode != "record" or not patch_uuid:
            return nondet
        if self._uuid_patch is not None:
            self._uuid_patch.restore()
            self._uuid_patch = None
        # A caller's own source is used only when it writes to this tape.
        if nondet is not None and getattr(nondet, "draws", None) is not tape.draws:
            return nondet
        if UuidPatch.logging_to(tape.draws):  # e.g. inside a `Recorder`
            if self.uuid_packages:
                self._install_uuid_patch(None)
            return nondet
        marked = tape.provenance.get(SDK_IDS_PROVENANCE_KEY) == "true"
        # Never start partway through: the earlier uuids are already missing.
        if not marked and (tape.exchanges or tape.draws):
            return nondet
        if nondet is None:
            capture = capture_redactor(matcher, redactor)
            nondet = RecordingNondet(redact_fn=capture.apply_request if capture else None)
            nondet.draws = tape.draws
        nondet.sdk_ids_excluded = True  # type: ignore[attr-defined]
        tape.provenance[SDK_IDS_PROVENANCE_KEY] = "true"
        self._install_uuid_patch(nondet)
        return nondet

    def record_step(self, step: Step) -> Step:
        """Add ``step`` to this adapter's accumulated DAG (and return it)."""
        return self.dag.add(step)

    def bind(self, target: Any, tape: Tape, mode: str = "replay", **kwargs: Any) -> BindResult:
        raise NotImplementedError

    def on_step(self, event: Mapping[str, Any]) -> Step:
        raise NotImplementedError

    def teardown(self) -> None:
        if self._uuid_patch is not None:
            self._uuid_patch.restore()
            self._uuid_patch = None


# ── registry ──────────────────────────────────────────────────────────────────
#
# Same generic `Registry` (see `plugins.py`) every other tracefork seam uses.
# Built-ins register directly at import time (never via the entry-point path);
# third-party adapters are opt-in and security-gated by `load_adapter_entry_points`.

_REGISTRY: Registry[FrameworkAdapter] = Registry(ADAPTER_GROUP, kind="framework adapter")


def register_framework_adapter(adapter: FrameworkAdapter, *, name: str | None = None) -> None:
    """Register ``adapter`` under ``name`` (defaults to ``adapter.name``)."""
    _REGISTRY.register(name or adapter.name, adapter)


def get_framework_adapter(name: str) -> FrameworkAdapter:
    """Look up a registered framework adapter by name."""
    return _REGISTRY.get_or_raise(name)


def registered_framework_adapters() -> list[str]:
    """Sorted names of all registered framework adapters."""
    return _REGISTRY.names()


def load_adapter_entry_points(
    *, allow: frozenset[str] | set[str] | None = None, allow_all: bool = False
) -> list[str]:
    """Opt-in: discover third-party framework adapters advertised under the
    ``tracefork.adapters`` entry-point group (see ``plugins.py`` for the
    security-gating contract — nothing loads unless explicitly allowlisted).
    """
    return _REGISTRY.load_entry_points(allow=allow, allow_all=allow_all)
