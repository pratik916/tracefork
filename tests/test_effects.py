"""effects.py -- tool-effect extraction + cross-branch conflict tests.

Offline, no fork/store dependency: tapes are built directly with
`wire.make_tool_use_response` (LLM `tool_use` blocks) and
`tools.make_tool_call_frame`/`make_result_frame` (JSON-RPC tool frames).
"""

from __future__ import annotations

import json

import pytest

from tests.toolwire import anthropic_events, frames, invoke_frames, sse
from tracefork import pricing
from tracefork.effects import (
    EFFECT_EXTRACTOR_REGISTRY,
    ConflictReport,
    Effect,
    diff_effects,
    extract_effects,
    recorded_tool_uses,
    register_effect_extractor,
)
from tracefork.tape import Tape
from tracefork.tools import make_result_frame, make_tool_call_frame
from tracefork.wire import make_tool_use_response

# ── extract_effects: llm_tool_use source ────────────────────────────────────


def test_extract_effects_finds_one_per_tool_use_block():
    tape = Tape()
    tape.append_exchange(b"{}", make_tool_use_response("read_file", {"path": "a.txt"}))
    tape.append_exchange(b"{}", make_tool_use_response("read_file", {"path": "b.txt"}))

    effects = extract_effects(tape)

    assert len(effects) == 2
    assert all(isinstance(e, Effect) for e in effects)
    assert all(e.source == "llm_tool_use" for e in effects)
    assert [e.index for e in effects] == [0, 1]
    assert effects[0].tool_name == "read_file"
    assert effects[0].resource == "a.txt"
    assert effects[1].resource == "b.txt"


def test_extract_effects_ignores_text_only_exchanges():
    tape = Tape()
    tape.append_exchange(b"{}", b'{"type": "message", "content": [{"type": "text", "text": "hi"}]}')

    assert extract_effects(tape) == ()


# ── extract_effects: tool_frame source ──────────────────────────────────────


def test_extract_effects_finds_one_per_tool_frame():
    tape = Tape()
    tape.append_tool_exchange(
        make_tool_call_frame(1, "fetch_url", {"url": "http://x/1"}),
        make_result_frame(1, {"ok": True}),
    )
    tape.append_tool_exchange(
        make_tool_call_frame(2, "fetch_url", {"url": "http://x/2"}),
        make_result_frame(2, {"ok": True}),
    )

    effects = extract_effects(tape)

    assert len(effects) == 2
    assert all(e.source == "tool_frame" for e in effects)
    assert [e.index for e in effects] == [0, 1]
    assert effects[0].tool_name == "fetch_url"
    assert effects[0].resource == "http://x/1"
    assert effects[1].resource == "http://x/2"


def test_extract_effects_combines_both_sources():
    tape = Tape()
    tape.append_exchange(b"{}", make_tool_use_response("read_file", {"path": "a.txt"}))
    tape.append_tool_exchange(
        make_tool_call_frame(1, "fetch_url", {"url": "http://x/1"}),
        make_result_frame(1, {"ok": True}),
    )

    effects = extract_effects(tape)

    assert {e.source for e in effects} == {"llm_tool_use", "tool_frame"}
    assert len(effects) == 2


# ── default resource key-probe ───────────────────────────────────────────────


def test_default_extractor_pulls_path_key():
    tape = Tape()
    tape.append_exchange(
        b"{}", make_tool_use_response("write", {"path": "out.txt", "content": "hi"})
    )

    effect = extract_effects(tape)[0]

    assert effect.resource == "out.txt"
    assert effect.resource_is_fallback is False


def test_default_extractor_pulls_url_key():
    tape = Tape()
    tape.append_exchange(b"{}", make_tool_use_response("web", {"url": "http://example"}))

    effect = extract_effects(tape)[0]

    assert effect.resource == "http://example"
    assert effect.resource_is_fallback is False


# ── register_effect_extractor ────────────────────────────────────────────────


def test_register_effect_extractor_overrides_resolution():
    def extractor(arguments):
        return f"db:{arguments['table']}"

    register_effect_extractor("query_db", extractor)
    try:
        tape = Tape()
        tape.append_exchange(
            b"{}", make_tool_use_response("query_db", {"table": "users", "path": "ignored"})
        )

        effect = extract_effects(tape)[0]

        assert effect.resource == "db:users"
        assert effect.resource_is_fallback is False
    finally:
        EFFECT_EXTRACTOR_REGISTRY.pop("query_db", None)


def test_registered_extractor_returning_none_falls_back_to_default_key_probe():
    def extractor(arguments):
        return None

    register_effect_extractor("maybe_tool", extractor)
    try:
        tape = Tape()
        tape.append_exchange(b"{}", make_tool_use_response("maybe_tool", {"path": "fallback.txt"}))

        effect = extract_effects(tape)[0]

        assert effect.resource == "fallback.txt"
        assert effect.resource_is_fallback is False
    finally:
        EFFECT_EXTRACTOR_REGISTRY.pop("maybe_tool", None)


# ── canonical-JSON fallback ───────────────────────────────────────────────────


def test_unregistered_tool_no_matched_key_uses_canonical_json_fallback():
    tape = Tape()
    tape.append_exchange(b"{}", make_tool_use_response("compute", {"a": 1, "b": 2}))
    # Same arguments, different key order -- must canonicalize equal.
    tape.append_exchange(b"{}", make_tool_use_response("compute", {"b": 2, "a": 1}))
    # Different arguments -- must canonicalize different.
    tape.append_exchange(b"{}", make_tool_use_response("compute", {"a": 9, "b": 2}))

    effects = extract_effects(tape)

    assert all(e.resource_is_fallback for e in effects)
    assert effects[0].resource == effects[1].resource
    assert effects[0].resource != effects[2].resource


# ── diff_effects / ConflictReport ────────────────────────────────────────────


def test_diff_effects_has_conflict_true_when_same_tool_and_resource():
    tape_a = Tape()
    tape_a.append_exchange(b"{}", make_tool_use_response("read_file", {"path": "shared.txt"}))
    tape_b = Tape()
    tape_b.append_exchange(b"{}", make_tool_use_response("read_file", {"path": "shared.txt"}))

    report = diff_effects(tape_a, tape_b)

    assert isinstance(report, ConflictReport)
    assert report.has_conflict is True
    assert len(report.overlaps) == 1
    overlap = report.overlaps[0]
    assert overlap.tool_name == "read_file"
    assert overlap.resource == "shared.txt"
    assert overlap.effect_a.source == "llm_tool_use"
    assert overlap.effect_b.source == "llm_tool_use"


def test_diff_effects_has_conflict_false_when_resources_differ():
    tape_a = Tape()
    tape_a.append_exchange(b"{}", make_tool_use_response("read_file", {"path": "a.txt"}))
    tape_b = Tape()
    tape_b.append_exchange(b"{}", make_tool_use_response("read_file", {"path": "b.txt"}))

    report = diff_effects(tape_a, tape_b)

    assert report.has_conflict is False
    assert report.overlaps == ()
    assert len(report.effects_a) == 1
    assert len(report.effects_b) == 1


def test_diff_effects_no_conflict_when_same_resource_different_tool():
    tape_a = Tape()
    tape_a.append_exchange(b"{}", make_tool_use_response("read_file", {"path": "shared.txt"}))
    tape_b = Tape()
    tape_b.append_exchange(b"{}", make_tool_use_response("write_file", {"path": "shared.txt"}))

    report = diff_effects(tape_a, tape_b)

    assert report.has_conflict is False


def test_diff_effects_across_tool_frame_source():
    tape_a = Tape()
    tape_a.append_tool_exchange(
        make_tool_call_frame(1, "fetch_url", {"url": "http://x/shared"}),
        make_result_frame(1, {"ok": True}),
    )
    tape_b = Tape()
    tape_b.append_tool_exchange(
        make_tool_call_frame(1, "fetch_url", {"url": "http://x/shared"}),
        make_result_frame(1, {"ok": True}),
    )

    report = diff_effects(tape_a, tape_b)

    assert report.has_conflict is True
    assert report.overlaps[0].effect_a.source == "tool_frame"


# ── recorded_tool_uses: plain and streamed wire formats ─────────────────────

_ARGS = {"path": "/x/y", "content": "hi"}
_ARGS_JSON = json.dumps(_ARGS)
_A, _B = _ARGS_JSON[:9], _ARGS_JSON[9:]


def _chat_chunk(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def _chat_call(index, args, name=None):
    function = {"arguments": args} if name is None else {"name": name, "arguments": args}
    return {"index": index, "function": function}


_RESPONSES_CALL = {
    "type": "function_call",
    "call_id": "c1",
    "name": "write_file",
    "arguments": _ARGS_JSON,
}

_GEMINI_DOC = {
    "candidates": [
        {
            "content": {"parts": [{"functionCall": {"name": "write_file", "args": _ARGS}}]},
            "finishReason": "STOP",
        }
    ]
}

_CONVERSE_DOC = {
    "output": {
        "message": {
            "content": [{"toolUse": {"toolUseId": "t", "name": "write_file", "input": _ARGS}}]
        }
    },
    "stopReason": "tool_use",
}

_WIRES = {
    "anthropic": make_tool_use_response("write_file", _ARGS),
    "anthropic-sse": sse(*anthropic_events(("write_file", _ARGS_JSON))),
    "bedrock-invoke-stream": invoke_frames(*anthropic_events(("write_file", _ARGS_JSON))),
    "openai-chat": json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {"function": {"name": "write_file", "arguments": _ARGS_JSON}}
                        ]
                    }
                }
            ]
        }
    ).encode(),
    "openai-chat-legacy": json.dumps(
        {
            "choices": [
                {"message": {"function_call": {"name": "write_file", "arguments": _ARGS_JSON}}}
            ]
        }
    ).encode(),
    "openai-chat-sse": sse(
        _chat_chunk({"tool_calls": [_chat_call(0, _A, "write_file")]}),
        _chat_chunk({"tool_calls": [_chat_call(0, _B)]}),
        _chat_chunk({}, "tool_calls"),
        tail=b"data: [DONE]\n\n",
    ),
    "openai-chat-legacy-sse": sse(
        _chat_chunk({"function_call": {"name": "write_file", "arguments": _A}}),
        _chat_chunk({"function_call": {"arguments": _B}}),
        _chat_chunk({}, "function_call"),
    ),
    "openai-responses": json.dumps({"output": [_RESPONSES_CALL]}).encode(),
    "openai-responses-sse": sse(
        {"type": "response.output_item.done", "output_index": 0, "item": _RESPONSES_CALL},
        {"type": "response.completed", "response": {"output": [_RESPONSES_CALL]}},
    ),
    "gemini": json.dumps(_GEMINI_DOC).encode(),
    "gemini-sse": sse(_GEMINI_DOC),
    "gemini-array": json.dumps([_GEMINI_DOC]).encode(),
    "converse": json.dumps(_CONVERSE_DOC).encode(),
    "converse-stream": frames(
        {"role": "assistant"},
        {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "t", "name": "write_file"}}},
        {"contentBlockIndex": 0, "delta": {"toolUse": {"input": _A}}},
        {"contentBlockIndex": 0, "delta": {"toolUse": {"input": _B}}},
        {"contentBlockIndex": 0},
        {"stopReason": "tool_use"},
    ),
}


def _tape_of(*responses: bytes) -> Tape:
    tape = Tape()
    for response in responses:
        tape.append_exchange(b"{}", response)
    return tape


@pytest.mark.parametrize("wire", _WIRES)
def test_recorded_tool_uses_reads_every_wire_format(wire):
    uses, unreadable = recorded_tool_uses(_tape_of(_WIRES[wire]))

    assert unreadable == ()
    assert [(u.tool_name, u.arguments, u.exchange_index) for u in uses] == [
        ("write_file", _ARGS, 0)
    ]
    (effect,) = extract_effects(_tape_of(_WIRES[wire]))
    assert (effect.tool_name, effect.resource) == ("write_file", "/x/y")


def test_parallel_streamed_calls_are_assembled_by_index():
    stream = sse(*anthropic_events(("a", '{"path": "/a"}'), ("b", '{"path": "/b"}')))
    chat = sse(
        _chat_chunk({"tool_calls": [_chat_call(0, '{"path"', "a"), _chat_call(1, '{"path"', "b")]}),
        _chat_chunk({"tool_calls": [_chat_call(1, ': "/b"}'), _chat_call(0, ': "/a"}')]}),
        _chat_chunk({}, "tool_calls"),
    )

    for response in (stream, chat):
        uses, unreadable = recorded_tool_uses(_tape_of(response))
        assert unreadable == ()
        assert [(u.tool_name, u.arguments) for u in uses] == [
            ("a", {"path": "/a"}),
            ("b", {"path": "/b"}),
        ]


def test_two_identical_streams_without_message_stop_conflict_and_are_unreadable():
    stream = sse(*anthropic_events(("write_file", '{"path": "/same"}'), stop=False)[:-1])

    report = diff_effects(_tape_of(stream), _tape_of(stream))

    assert report.has_conflict and not report.inconclusive
    assert len(report.effects_a) == len(report.effects_b) == 1
    assert [u.exchange_index for u in report.unreadable_a] == [0]
    assert len(report.unreadable_b) == 1


_UNREADABLE = {
    "truncated-sse": sse(*anthropic_events(("w", "{}")))[:-30],
    "corrupt-line": sse({"type": "message_start"}, tail=b"data: {nope\n\n")
    + sse({"type": "message_stop"}),
    "bad-crc": _WIRES["converse-stream"][:-1] + b"\x00",
    "cut-arguments": sse(*anthropic_events(("w", '{"path": "/a'))),
    "non-object-arguments": sse(*anthropic_events(("w", "[1]"))),
    "opaque": b"\x89\x00\xffnot a response",
    "empty": b"",
    "truncated-json": _WIRES["anthropic"][:-10],
    "custom-tool-call": json.dumps(
        {"output": [{"type": "custom_tool_call", "name": "apply", "input": "rm"}]}
    ).encode(),
    "gemini-partial-args": sse(
        {
            "candidates": [
                {
                    "content": {"parts": [{"functionCall": {"name": "w", "partialArgs": []}}]},
                    "finishReason": "STOP",
                }
            ]
        }
    ),
    "nameless-call": json.dumps({"content": [{"type": "tool_use", "input": {}}]}).encode(),
}


@pytest.mark.parametrize("case", _UNREADABLE)
def test_unparseable_responses_are_reported_not_dropped(case):
    report = diff_effects(_tape_of(_UNREADABLE[case]), _tape_of(b"{}"))

    assert [u.exchange_index for u in report.unreadable_a] == [0]
    assert report.unreadable_a[0].reason
    assert report.inconclusive


def test_call_with_no_arguments_yet_in_an_unfinished_stream_is_not_guessed():
    stream = sse(*anthropic_events(("w", "{}"), stop=False)[:2])

    uses, unreadable = recorded_tool_uses(_tape_of(stream))

    assert uses == ()
    assert len(unreadable) == 1


@pytest.mark.parametrize(
    "response",
    [
        sse(
            _chat_chunk({"content": "hi"}),
            _chat_chunk({}, "stop"),
            tail=b"data:\n\ndata: [DONE]\n\n",
        ),
        sse({"type": "message_start", "message": {"content": []}}, {"type": "message_stop"}),
        b'{"data": [{"embedding": [0.1]}]}',
        sse({"promptFeedback": {"blockReason": "SAFETY"}}),
    ],
)
def test_finished_text_only_responses_are_clean(response):
    assert recorded_tool_uses(_tape_of(response)) == ((), ())


def test_error_status_exchange_is_ignored():
    tape = Tape()
    tape.append_exchange(b"{}", b"<html>oops</html>", response_status=500)

    assert recorded_tool_uses(tape) == ((), ())


def test_objects_without_on_skip_is_unchanged_and_reports_skips_with_it():
    body = sse({"a": 1}, tail=b"data: {nope\n\ndata: [DONE]\n\ndata:\n\n")
    skipped: list[str] = []

    assert list(pricing._objects(body)) == [{"a": 1}]
    assert list(pricing._objects(body, on_skip=skipped.append)) == [{"a": 1}]
    assert len(skipped) == 1


def _cut_off_responses():
    call = {"id": "c", "type": "function", "function": {"name": "rm", "arguments": ""}}
    use = {"type": "tool_use", "id": "t", "name": "rm", "input": {}}
    stream = anthropic_events(("rm", ""), stop=False)
    stream += [{"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}]
    item = {"type": "function_call", "name": "rm", "call_id": "c", "arguments": ""}
    responses = {"status": "incomplete", "output": [item]}
    part = {"functionCall": {"name": "rm", "args": {}}}
    return {
        "anthropic": json.dumps({"stop_reason": "max_tokens", "content": [use]}).encode(),
        "anthropic-sse": sse(*stream, {"type": "message_stop"}),
        "chat": json.dumps(
            {"choices": [{"finish_reason": "length", "message": {"tool_calls": [call]}}]}
        ).encode(),
        "responses": json.dumps(responses).encode(),
        "responses-sse": sse({"type": "response.incomplete", "response": responses}),
        "gemini": json.dumps(
            {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [part]}}]}
        ).encode(),
        "converse": json.dumps(
            {
                "stopReason": "max_tokens",
                "output": {
                    "message": {
                        "content": [{"toolUse": {"toolUseId": "t", "name": "rm", "input": {}}}]
                    }
                },
            }
        ).encode(),
    }


@pytest.mark.parametrize("wire", sorted(_cut_off_responses()))
def test_a_call_cut_off_by_the_token_limit_is_unreadable_not_complete(wire):
    uses, unreadable = recorded_tool_uses(Tape(exchanges=[(b"{}", _cut_off_responses()[wire])]))
    assert uses == ()
    assert "token limit" in unreadable[0].reason


def test_a_complete_call_before_the_token_limit_is_kept_but_marked():
    block = {"type": "tool_use", "id": "t", "name": "rm", "input": {"path": "/x"}}
    body = json.dumps({"stop_reason": "max_tokens", "content": [block]}).encode()
    uses, unreadable = recorded_tool_uses(Tape(exchanges=[(b"{}", body)]))
    assert [u.arguments for u in uses] == [{"path": "/x"}]
    assert unreadable
    text = json.dumps({"stop_reason": "max_tokens", "content": [{"type": "text", "text": "a"}]})
    assert recorded_tool_uses(Tape(exchanges=[(b"{}", text.encode())])) == ((), ())
