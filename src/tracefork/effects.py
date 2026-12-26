"""Pluggable tool-effect extraction + cross-branch conflict detection.

Read-only report layer over an already-loaded `Tape` (same shape as
`coverage.py`): no engine/digest changes. It normalizes two independent
"tool call" representations already recorded on any tape into one `Effect`
shape:

1. Tool calls the model requested in `Tape.exchanges` response bytes
   (`recorded_tool_uses`): Anthropic, OpenAI Chat and Responses, Gemini and
   Bedrock, plain or streamed (SSE, JSON array or AWS event stream, split by
   `pricing._objects`). A response that cannot be fully read is reported as an
   `UnreadableResponse`, never silently counted as "no tool calls". Tools the
   provider runs itself (`server_tool_use`, `web_search_call`, `mcp_call`)
   are not reported.
2. JSON-RPC `tools/call` request frames inside `Tape.tool_exchanges`
   (`{"method": "tools/call", "params": {"name": ..., "arguments": {...}}}`,
   see `tools.py`).

A per-tool-name pluggable registry (`EFFECT_EXTRACTOR_REGISTRY`,
`register_effect_extractor()`) maps a tool's arguments to a comparable
resource string. This is deliberately a lightweight `dict` registry, NOT
`plugins.py`'s heavier entry-point `Registry` (the one `blame.py`'s
`ORACLE_REGISTRY` uses) -- this seam never needs cross-package
distribution, only same-process registration. An unregistered tool falls
back to a small default key-probe (`path`/`file_path`/`filename`/`url`/
`uri`/`key`/`resource`/`id`), and if none of those match, to a canonical
`json.dumps(arguments, sort_keys=True)` string so byte-identical calls still
compare equal without inventing a false resource identity.

`extract_effects(tape)` needs no step-range slicing: `fork.py` already
guarantees a `Branch.delta_tape` "holds only the exchanges from the
divergence step onward", so calling it directly on a store-reloaded
branch's `delta_tape` (`store.py`'s `TapeStore.load_branch()["delta_tape"]`)
already scopes to exactly that branch's post-divergence writes --
`extract_effects`/`diff_effects` are decoupled from `TapeStore`/`Branch`
themselves, exactly like `diff.py`'s `branch_diff`/`tape_diff` (which take
plain `Tape` objects).

`diff_effects(tape_a, tape_b)` computes both sides' effects and flags every
`(tool_name, resource)` pair present on both as an `EffectOverlap` --
read-only, no merge/apply logic. Scoped to the reviewer-sanity signal this
is meant to give: "did these two branches' post-divergence tool activity
touch the same thing", not an automatic merge/rebase decision.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import pricing
from .tape import Tape

__all__ = [
    "SOURCE_LLM_TOOL_USE",
    "SOURCE_TOOL_FRAME",
    "ToolUse",
    "UnreadableResponse",
    "recorded_tool_uses",
    "Effect",
    "EffectExtractor",
    "EFFECT_EXTRACTOR_REGISTRY",
    "register_effect_extractor",
    "extract_effects",
    "EffectOverlap",
    "ConflictReport",
    "diff_effects",
]


#: `Effect.source` for a call found as an Anthropic `tool_use` content block
#: inside `Tape.exchanges` response bytes.
SOURCE_LLM_TOOL_USE = "llm_tool_use"
#: `Effect.source` for a call found as a JSON-RPC `tools/call` request frame
#: inside `Tape.tool_exchanges`.
SOURCE_TOOL_FRAME = "tool_frame"

#: Default key-probe order for an unregistered tool's resource extraction --
#: the first of these keys present in `arguments` (in this order) resolves
#: the resource. Deliberately small and generic; a tool with richer/nested
#: identity should register its own extractor instead of stretching this list.
_DEFAULT_RESOURCE_KEYS: tuple[str, ...] = (
    "path",
    "file_path",
    "filename",
    "url",
    "uri",
    "key",
    "resource",
    "id",
)


@dataclass(frozen=True)
class ToolUse:
    """One tool call a recorded response requested."""

    tool_name: str
    arguments: dict[str, Any]
    tool_use_id: str
    exchange_index: int


@dataclass(frozen=True)
class UnreadableResponse:
    """A recorded response whose tool calls could not all be read."""

    exchange_index: int
    reason: str


@dataclass(frozen=True)
class Effect:
    """One normalized tool-call effect: a tool touching a resource.

    `index` is the call's position within its OWN source's ordered log
    (encounter order of `tool_use` blocks across `Tape.exchanges`, or
    `Tape.tool_exchanges` index respectively) -- not a shared/global index
    across both sources. `resource_is_fallback` is `True` when neither a
    registered extractor nor the default key-probe matched, so `resource`
    is the canonical-JSON fallback of the raw arguments (see `_resource_for`).
    """

    source: str
    index: int
    tool_name: str
    resource: str
    resource_is_fallback: bool = False


#: A tool's resolved (JSON-decoded) arguments -> a resource string, or `None`
#: to defer to the default key-probe / canonical-JSON fallback.
EffectExtractor = Callable[[dict[str, Any]], "str | None"]

#: Pluggable per-tool-name resource-extractor registry. A plain `dict` --
#: see the module docstring for why this is intentionally NOT `plugins.py`'s
#: `Registry`.
EFFECT_EXTRACTOR_REGISTRY: dict[str, EffectExtractor] = {}


def register_effect_extractor(tool_name: str, extractor: EffectExtractor) -> None:
    """Register `extractor` to resolve `tool_name`'s arguments to a resource
    string, overriding the default key-probe/canonical-JSON fallback for that
    tool name. `extractor` may itself return `None` to defer to the fallback
    for a particular call (e.g. missing an expected field)."""
    EFFECT_EXTRACTOR_REGISTRY[tool_name] = extractor


def _default_resource(arguments: dict[str, Any]) -> str | None:
    """The first `_DEFAULT_RESOURCE_KEYS` entry present in `arguments`,
    stringified (verbatim if already a string, else canonical JSON)."""
    for key in _DEFAULT_RESOURCE_KEYS:
        if key in arguments:
            value = arguments[key]
            return value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return None


def _resource_for(tool_name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
    """Resolve `arguments` to `(resource, resource_is_fallback)` for
    `tool_name`: a registered extractor wins if it returns non-`None`;
    otherwise the default key-probe; otherwise the canonical-JSON fallback
    (`resource_is_fallback=True`)."""
    extractor = EFFECT_EXTRACTOR_REGISTRY.get(tool_name)
    if extractor is not None:
        resolved = extractor(arguments)
        if resolved is not None:
            return resolved, False
    default = _default_resource(arguments)
    if default is not None:
        return default, False
    return json.dumps(arguments, sort_keys=True), True


#: OpenAI Responses items that ask the client to run something from free-form
#: input, which cannot be normalized into a name and JSON arguments.
_FREE_FORM_ITEMS = frozenset(
    {"custom_tool_call", "local_shell_call", "shell_call", "apply_patch_call", "computer_call"}
)


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _int(value: Any, default: int = 0) -> int:
    return value if type(value) is int else default


# How each provider says the output ended at a token limit.
_CUT_OFF = frozenset(
    {"max_tokens", "model_context_window_exceeded", "length", "incomplete", "MAX_TOKENS"}
)


@dataclass
class _Call:
    """One tool call being assembled from a response."""

    name: Any = None
    tool_use_id: Any = None
    arguments: Any = None
    fragments: list[str] = field(default_factory=list)
    closed: bool = False
    choice: int | None = None

    def add(self, fragment: Any) -> None:
        if isinstance(fragment, str):
            self.fragments.append(fragment)


class _Response:
    """The tool calls in one recorded response body. One walk over its events
    (`pricing._objects`) covers plain and streamed shapes of every provider."""

    def __init__(self) -> None:
        self.calls: dict[Any, _Call] = {}
        self.problems: list[str] = []
        self.stopped = False  # a stream-wide end marker was seen
        self.cut_off = False  # the output ended at the token limit
        self.choices: dict[int, bool] = {}  # OpenAI choice -> finished
        self.candidates: dict[int, bool] = {}  # Gemini candidate -> finished

    def _note_cut_off(self, event: dict[str, Any]) -> None:
        holders = [event, _dict(event.get("delta")), _dict(event.get("response"))]
        ends = [h.get(k) for h in holders for k in ("stop_reason", "stopReason", "status")]
        for key, end in (("choices", "finish_reason"), ("candidates", "finishReason")):
            ends += [_dict(item).get(end) for item in _list(event.get(key))]
        self.cut_off |= any(isinstance(end, str) and end in _CUT_OFF for end in ends)

    @property
    def finished(self) -> bool:
        per_item = (self.choices, self.candidates)
        return self.stopped or any(d and all(d.values()) for d in per_item)

    def call(self, key: Any, name: Any = None, tool_use_id: Any = None) -> _Call:
        call = self.calls.setdefault(key, _Call())
        call.name = call.name or name
        call.tool_use_id = call.tool_use_id or tool_use_id
        return call

    def whole_call(self, key: Any, name: Any, tool_use_id: Any, arguments: Any) -> None:
        """A call that arrived complete; replaces anything held under `key`."""
        self.calls[key] = _Call(name, tool_use_id, arguments, closed=True)

    def event(self, event: Any) -> None:
        if not isinstance(event, dict):
            return
        self._note_cut_off(event)
        kind = event.get("type")
        kind = kind if isinstance(kind, str) else ""
        if kind == "error":
            self.problems.append("the stream reported an error")
        if "choices" in event:
            self._chat(event)
        elif "candidates" in event or "promptFeedback" in event:
            self._gemini(event)
        elif kind.startswith("response."):
            self._responses_event(kind, event)
        elif "contentBlockIndex" in event:
            self._converse_block(event)
        elif kind.startswith("content_block_"):
            self._anthropic_block(kind, event)
        elif isinstance(event.get("output"), list):
            self._responses_output(event["output"])
        else:
            if kind == "message_stop" or "stopReason" in event:
                self.stopped = True
            self._message(event)

    def _message(self, event: dict[str, Any]) -> None:
        """A whole Anthropic or Bedrock Converse message body."""
        for block in _list(event.get("content")):
            if _dict(block).get("type") == "tool_use":
                key = ("block", len(self.calls))
                self.whole_call(key, block.get("name"), block.get("id"), block.get("input"))
        message = _dict(_dict(event.get("output")).get("message"))
        for block in _list(message.get("content")):
            use = _dict(block).get("toolUse")
            if isinstance(use, dict) and use.get("type") != "server_tool_use":
                key = ("converse", len(self.calls))
                self.whole_call(key, use.get("name"), use.get("toolUseId"), use.get("input"))

    def _anthropic_block(self, kind: str, event: dict[str, Any]) -> None:
        key = ("anthropic", _int(event.get("index")))
        if kind == "content_block_start":
            block = _dict(event.get("content_block"))
            if block.get("type") == "tool_use":
                call = self.call(key, block.get("name"), block.get("id"))
                call.arguments = block.get("input")
        elif key in self.calls:  # an unknown index is a server tool's block
            if kind == "content_block_stop":
                self.calls[key].closed = True
            elif _dict(event.get("delta")).get("type") == "input_json_delta":
                self.calls[key].add(event["delta"].get("partial_json"))

    def _converse_block(self, event: dict[str, Any]) -> None:
        key = ("converse", _int(event.get("contentBlockIndex")))
        start = _dict(_dict(event.get("start")).get("toolUse"))
        delta = _dict(_dict(event.get("delta")).get("toolUse"))
        if start:
            if start.get("type") != "server_tool_use":
                self.call(key, start.get("name"), start.get("toolUseId"))
        elif delta:
            if key in self.calls:
                self.calls[key].add(delta.get("input"))
            else:
                self.problems.append("tool input without a tool call")
        elif "delta" not in event and key in self.calls:
            self.calls[key].closed = True

    def _chat(self, event: dict[str, Any]) -> None:
        for position, choice in enumerate(_list(event.get("choices"))):
            choice = _dict(choice)
            index = _int(choice.get("index"), position)
            done = bool(choice.get("finish_reason"))
            self.choices[index] = self.choices.get(index, False) or done
            message = _dict(choice.get("message") or choice.get("delta"))
            calls = [
                (_int(_dict(c).get("index"), i), _dict(c))
                for i, c in enumerate(_list(message.get("tool_calls")))
            ]
            if isinstance(message.get("function_call"), dict):  # legacy
                calls.append((-1, {"function": message["function_call"]}))
            for i, entry in calls:
                if entry.get("type") == "custom":
                    self.problems.append("custom tool call with free-form input")
                    continue
                function = _dict(entry.get("function"))
                call = self.call(("chat", index, i), function.get("name"), entry.get("id"))
                call.choice = index
                call.add(function.get("arguments"))

    def _responses_event(self, kind: str, event: dict[str, Any]) -> None:
        if kind == "response.output_item.done":
            self._responses_item(_int(event.get("output_index")), event.get("item"))
        elif kind in ("response.completed", "response.incomplete"):
            self.stopped = True
            self._responses_output(_list(_dict(event.get("response")).get("output")))

    def _responses_output(self, output: list[Any]) -> None:
        for index, item in enumerate(output):
            self._responses_item(index, item)

    def _responses_item(self, index: int, item: Any) -> None:
        item = _dict(item)
        kind = item.get("type")
        if kind == "function_call":
            key = ("responses", index)
            self.whole_call(key, item.get("name"), item.get("call_id"), item.get("arguments"))
        elif kind in _FREE_FORM_ITEMS:
            self.problems.append(f"{kind} with free-form input")

    def _gemini(self, event: dict[str, Any]) -> None:
        if _dict(event.get("promptFeedback")).get("blockReason"):
            self.stopped = True
        for position, candidate in enumerate(_list(event.get("candidates"))):
            candidate = _dict(candidate)
            index = _int(candidate.get("index"), position)
            done = bool(candidate.get("finishReason"))
            self.candidates[index] = self.candidates.get(index, False) or done
            for part in _list(_dict(candidate.get("content")).get("parts")):
                function = _dict(part).get("functionCall")
                if function is None:
                    continue
                function = _dict(function)
                if "partialArgs" in function or function.get("willContinue"):
                    self.problems.append("function call with partial arguments")
                    continue
                key = ("gemini", len(self.calls))
                self.whole_call(key, function.get("name"), function.get("id"), function.get("args"))


def _arguments(value: Any) -> dict[str, Any] | None:
    """`value` as an arguments object, or `None` if it is not one. Providers
    send `""` or nothing for a no-argument tool."""
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    return value if isinstance(value, dict) else None


def _read_response(body: bytes) -> tuple[list[tuple[str, dict[str, Any], str]], list[str]]:
    """``(calls, problems)`` for one response body; a call is ``(name,
    arguments, id)``. Any problem means the call list may be incomplete."""
    response = _Response()
    document = False
    if body.lstrip().startswith(b"{"):
        try:
            json.loads(body)
            document = True
        except (ValueError, RecursionError):
            pass
    events = 0
    for event in pricing._objects(body, on_skip=response.problems.append):
        events += 1
        response.event(event)
    finished = document or response.finished
    if not events:
        response.problems.append("no readable content")
    elif not finished:
        response.problems.append("the stream has no finish marker")

    if response.cut_off and response.calls:
        response.problems.append("the output was cut off by the token limit")

    calls: list[tuple[str, dict[str, Any], str]] = []
    for call in response.calls.values():
        text = "".join(call.fragments)
        closed = call.closed or finished or response.choices.get(call.choice or 0, False)
        if not text and not closed:
            continue  # its arguments may not have arrived yet
        arguments = _arguments(text or call.arguments)
        if response.cut_off and not arguments:
            continue  # the limit may have come before its arguments
        if not isinstance(call.name, str) or not call.name:
            response.problems.append("a tool call has no name")
        elif arguments is None:
            response.problems.append(f"arguments of {call.name!r} are not a JSON object")
        else:
            tool_use_id = call.tool_use_id if isinstance(call.tool_use_id, str) else ""
            calls.append((call.name, arguments, tool_use_id))
    return calls, list(dict.fromkeys(response.problems))


def recorded_tool_uses(
    tape: Tape,
) -> tuple[tuple[ToolUse, ...], tuple[UnreadableResponse, ...]]:
    """Every tool call the model requested in `tape.exchanges`, in order, plus
    the responses that could not be fully read. Exchanges with an error status
    carry no model output and are skipped. A request is not evidence that the
    call was executed."""
    uses: list[ToolUse] = []
    unreadable: list[UnreadableResponse] = []
    for i, (_request, response) in enumerate(tape.exchanges):
        if tape.exchange_status(i) >= 400:
            continue
        calls, problems = _read_response(response)
        uses += [ToolUse(name, arguments, use_id, i) for name, arguments, use_id in calls]
        if problems:
            unreadable.append(UnreadableResponse(i, "; ".join(problems)))
    return tuple(uses), tuple(unreadable)


def _effects_from_tool_uses(uses: tuple[ToolUse, ...]) -> list[Effect]:
    effects: list[Effect] = []
    for index, use in enumerate(uses):
        resource, is_fallback = _resource_for(use.tool_name, use.arguments)
        effects.append(
            Effect(
                source=SOURCE_LLM_TOOL_USE,
                index=index,
                tool_name=use.tool_name,
                resource=resource,
                resource_is_fallback=is_fallback,
            )
        )
    return effects


def _effects_from_tool_frames(tape: Tape) -> list[Effect]:
    """Every JSON-RPC `tools/call` request frame across `tape.tool_exchanges`,
    in tape order."""
    effects: list[Effect] = []
    for index, (request, _response) in enumerate(tape.tool_exchanges):
        try:
            obj = json.loads(request)
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(obj, dict) or obj.get("method") != "tools/call":
            continue
        params = obj.get("params")
        if not isinstance(params, dict):
            continue
        tool_name = params.get("name")
        if not isinstance(tool_name, str):
            continue
        arguments = params.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}
        resource, is_fallback = _resource_for(tool_name, arguments)
        effects.append(
            Effect(
                source=SOURCE_TOOL_FRAME,
                index=index,
                tool_name=tool_name,
                resource=resource,
                resource_is_fallback=is_fallback,
            )
        )
    return effects


def extract_effects(tape: Tape) -> tuple[Effect, ...]:
    """Normalize both tool-call representations recorded on `tape` into one
    `Effect` shape -- see the module docstring for the two source kinds.

    Read-only: only reads `tape.exchanges`/`tape.tool_exchanges` -- never
    touches `digest()`/`to_bytes()`/`from_bytes()`. No step-range slicing:
    pass an already-scoped tape (e.g. a branch's `delta_tape`) to limit the
    result to that scope.
    """
    uses, _unreadable = recorded_tool_uses(tape)
    return tuple(_effects_from_tool_uses(uses) + _effects_from_tool_frames(tape))


@dataclass(frozen=True)
class EffectOverlap:
    """One `(tool_name, resource)` pair touched by BOTH tapes in a
    `diff_effects` comparison, citing one matching `Effect` from each side."""

    tool_name: str
    resource: str
    effect_a: Effect
    effect_b: Effect


@dataclass(frozen=True)
class ConflictReport:
    """Read-only tool-effect overlap report between two tapes."""

    effects_a: tuple[Effect, ...]
    effects_b: tuple[Effect, ...]
    overlaps: tuple[EffectOverlap, ...] = field(default_factory=tuple)
    unreadable_a: tuple[UnreadableResponse, ...] = ()
    unreadable_b: tuple[UnreadableResponse, ...] = ()

    @property
    def inconclusive(self) -> bool:
        """`True` when no overlap was found but some response could not be
        read, so "no conflict" is not established."""
        return not self.overlaps and bool(self.unreadable_a or self.unreadable_b)

    @property
    def has_conflict(self) -> bool:
        """`True` iff at least one `(tool_name, resource)` pair is touched by
        both sides."""
        return len(self.overlaps) > 0


def diff_effects(tape_a: Tape, tape_b: Tape) -> ConflictReport:
    """Compute both tapes' effects (via `extract_effects`) and flag every
    `(tool_name, resource)` pair present on both as an `EffectOverlap`.

    Read-only reviewer-sanity signal -- no merge/apply logic. Typically
    called on two branches' post-divergence `delta_tape`s (see the module
    docstring), but takes plain `Tape` objects so it works on any pair.
    """
    uses_a, unreadable_a = recorded_tool_uses(tape_a)
    uses_b, unreadable_b = recorded_tool_uses(tape_b)
    effects_a = tuple(_effects_from_tool_uses(uses_a) + _effects_from_tool_frames(tape_a))
    effects_b = tuple(_effects_from_tool_uses(uses_b) + _effects_from_tool_frames(tape_b))
    first_b_by_key: dict[tuple[str, str], Effect] = {}
    for effect in effects_b:
        key = (effect.tool_name, effect.resource)
        first_b_by_key.setdefault(key, effect)

    overlaps: list[EffectOverlap] = []
    seen_keys: set[tuple[str, str]] = set()
    for effect in effects_a:
        key = (effect.tool_name, effect.resource)
        if key in seen_keys:
            continue
        match = first_b_by_key.get(key)
        if match is not None:
            overlaps.append(
                EffectOverlap(
                    tool_name=effect.tool_name,
                    resource=effect.resource,
                    effect_a=effect,
                    effect_b=match,
                )
            )
            seen_keys.add(key)
    return ConflictReport(
        effects_a=effects_a,
        effects_b=effects_b,
        overlaps=tuple(overlaps),
        unreadable_a=unreadable_a,
        unreadable_b=unreadable_b,
    )
