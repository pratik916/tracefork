"""Offline tests for tracefork-bge.52: the cost/profile dashboard panel.

`compute_cost_profile`/`cost_profile_to_dict` (src/tracefork/cost_profile.py)
are built entirely on the existing `providers.get_adapter`/`pricing.get_rates`
seams `blame.BudgetGovernor.estimate` already uses -- these tests price
exchanges the same way `test_blame.py::test_budget_governor_estimates` does.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tracefork import server
from tracefork.blame import exchange_costs
from tracefork.cli import app
from tracefork.constants import SONNET
from tracefork.cost_profile import compute_cost_profile, cost_profile_to_dict
from tracefork.pricing import get_rates
from tracefork.providers import get_adapter
from tracefork.providers.anthropic import AnthropicAdapter
from tracefork.report import generate_report
from tracefork.store import TapeStore
from tracefork.tape import Tape

runner = CliRunner()


def _extract_data(content: str) -> dict:
    marker = "window.__TRACEFORK_DATA__ = "
    start = content.find(marker) + len(marker)
    end = content.find(";\n", start)
    return json.loads(content[start:end])


def test_compute_cost_profile_groups_by_model_and_prices_correctly():
    adapter = AnthropicAdapter()
    tape = Tape(agent_name="t")
    tape.append_exchange(
        b"{}", adapter.build_text_response("hi", model=SONNET, input_tokens=100, output_tokens=20)
    )
    tape.append_exchange(
        b"{}", adapter.build_text_response("bye", model=SONNET, input_tokens=50, output_tokens=10)
    )

    profile = compute_cost_profile(tape)
    assert len(profile.by_model) == 1
    model_cost = profile.by_model[0]
    assert model_cost.model == SONNET
    assert model_cost.n_exchanges == 2
    assert model_cost.input_tokens == 150
    assert model_cost.output_tokens == 30

    in_rate, out_rate = get_rates(SONNET)
    expected = 150 * in_rate + 30 * out_rate
    assert abs(model_cost.total_cost_usd - expected) < 1e-9
    assert abs(profile.total_cost_usd - expected) < 1e-9


def test_compute_cost_profile_groups_by_tool_name():
    adapter = AnthropicAdapter()
    tape = Tape(agent_name="t")
    tape.append_exchange(
        b"{}",
        adapter.build_tool_use_response(
            "search", {"q": "x"}, model=SONNET, input_tokens=80, output_tokens=15
        ),
    )

    profile = compute_cost_profile(tape)
    assert len(profile.by_tool) == 1
    tool_cost = profile.by_tool[0]
    assert tool_cost.tool_name == "search"
    assert tool_cost.n_calls == 1

    in_rate, out_rate = get_rates(SONNET)
    expected = 80 * in_rate + 15 * out_rate
    assert abs(tool_cost.total_cost_usd - expected) < 1e-9


def test_compute_cost_profile_multi_tool_exchange_attributes_full_cost_to_each_tool():
    """A single exchange invoking >1 distinct tool name attributes its FULL
    modeled cost to each (documented over-count, see the module docstring)."""
    adapter = AnthropicAdapter()
    resp = adapter.build_tool_use_response(
        "search", {"q": "x"}, model=SONNET, input_tokens=80, output_tokens=15
    )
    # Craft a response with two distinct tool_use blocks by hand -- the
    # adapter builder only emits one, so patch content directly.
    data = json.loads(resp)
    data["content"].append({"type": "tool_use", "id": "toolu_2", "name": "browse", "input": {}})
    resp2 = json.dumps(data).encode()

    tape = Tape(agent_name="t")
    tape.append_exchange(b"{}", resp2)
    profile = compute_cost_profile(tape)
    by_tool = {t.tool_name: t for t in profile.by_tool}
    assert set(by_tool) == {"search", "browse"}
    assert by_tool["search"].total_cost_usd == by_tool["browse"].total_cost_usd
    assert by_tool["search"].total_cost_usd == profile.total_cost_usd


def test_compute_cost_profile_empty_tape_returns_zeroed_profile():
    tape = Tape(agent_name="empty")
    profile = compute_cost_profile(tape)
    assert profile.by_model == ()
    assert profile.by_tool == ()
    assert profile.total_cost_usd == 0.0


def test_cost_profile_to_dict_round_trips_through_json():
    adapter = AnthropicAdapter()
    tape = Tape(agent_name="t")
    tape.append_exchange(b"{}", adapter.build_text_response("hi", model=SONNET))
    profile = compute_cost_profile(tape)
    d = cost_profile_to_dict(profile)
    parsed = json.loads(json.dumps(d))
    assert parsed["total_cost_usd"] == d["total_cost_usd"]
    assert parsed["by_model"][0]["model"] == d["by_model"][0]["model"] == SONNET
    assert parsed["by_tool"] == d["by_tool"] == []


def test_report_embeds_cost_profile_and_defaults_to_empty_dict():
    adapter = AnthropicAdapter()
    tape = Tape(agent_name="t")
    tape.append_exchange(b"{}", adapter.build_text_response("hi", model=SONNET))
    profile_dict = cost_profile_to_dict(compute_cost_profile(tape))

    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "report.html"
        generate_report(tape, out, cost_profile=profile_dict)
        content = out.read_text()
        data = _extract_data(content)
        assert data["cost_profile"]["by_model"][0]["model"] == SONNET
        assert "renderCostProfile" in content

        out2 = Path(tmpdir) / "report2.html"
        generate_report(tape, out2)
        data2 = _extract_data(out2.read_text())
        assert data2["cost_profile"] == {}


def test_cli_report_auto_embeds_cost_profile(tmp_path):
    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    adapter = AnthropicAdapter()
    tape = Tape(agent_name="t")
    resp = adapter.build_text_response("hi", model=SONNET, input_tokens=10, output_tokens=5)
    tape.append_exchange(b"{}", resp)
    run_id = store.save_tape(tape, run_id="run1")
    store.close()

    out = tmp_path / "report.html"
    result = runner.invoke(app, ["report", run_id, "--store", str(db), "-o", str(out)])
    assert result.exit_code == 0, result.output
    data = _extract_data(out.read_text())
    assert data["cost_profile"]["by_model"][0]["n_exchanges"] == 1


def _text_response_with_cache(
    adapter: AnthropicAdapter,
    text: str,
    *,
    model: str = SONNET,
    input_tokens: int,
    output_tokens: int,
    cache_read_input_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
) -> bytes:
    """Same pattern the multi-tool test above already uses: build a normal
    response then patch in the two cache usage fields the shared builder
    doesn't accept (providers/ is outside this wave's file ownership --
    see planning/HANDOFF.md and pricing.parse_cache_tokens's docstring)."""
    raw = adapter.build_text_response(
        text, model=model, input_tokens=input_tokens, output_tokens=output_tokens
    )
    data = json.loads(raw)
    data["usage"]["cache_read_input_tokens"] = cache_read_input_tokens
    data["usage"]["cache_creation_input_tokens"] = cache_creation_input_tokens
    return json.dumps(data).encode()


def test_compute_cost_profile_accounts_for_cache_tokens_at_cached_rate():
    """The bead's own literal acceptance criterion: cost_profile.py's per-
    model aggregation must price cache_read_input_tokens/
    cache_creation_input_tokens at the cached rate, folded into
    total_cost_usd, not silently ignored."""
    from tracefork.pricing import get_cache_rates

    adapter = AnthropicAdapter()
    tape = Tape(agent_name="t")
    tape.append_exchange(
        b"{}",
        _text_response_with_cache(
            adapter,
            "hi",
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=5000,
            cache_creation_input_tokens=1000,
        ),
    )

    profile = compute_cost_profile(tape)
    model_cost = profile.by_model[0]
    assert model_cost.cache_read_tokens == 5000
    assert model_cost.cache_creation_tokens == 1000

    in_rate, out_rate = get_rates(SONNET)
    cache_read_rate, cache_write_rate = get_cache_rates(SONNET)
    expected_cache_cost = 5000 * cache_read_rate + 1000 * cache_write_rate
    expected_base_cost = 100 * in_rate + 20 * out_rate
    assert abs(model_cost.cache_cost_usd - expected_cache_cost) < 1e-9
    assert abs(model_cost.total_cost_usd - (expected_base_cost + expected_cache_cost)) < 1e-9
    assert abs(profile.total_cost_usd - (expected_base_cost + expected_cache_cost)) < 1e-9
    # Cache cost must be a real, nonzero addition -- not silently dropped.
    assert model_cost.cache_cost_usd > 0


def test_compute_cost_profile_zero_cache_tokens_is_byte_identical_to_before():
    """Regression guard: a tape with no cache activity at all must produce
    EXACTLY the same total_cost_usd as before this fix -- the new fields
    default to 0/0.0 and contribute nothing."""
    adapter = AnthropicAdapter()
    tape = Tape(agent_name="t")
    tape.append_exchange(
        b"{}", adapter.build_text_response("hi", model=SONNET, input_tokens=100, output_tokens=20)
    )
    profile = compute_cost_profile(tape)
    model_cost = profile.by_model[0]
    assert model_cost.cache_read_tokens == 0
    assert model_cost.cache_creation_tokens == 0
    assert model_cost.cache_cost_usd == 0.0

    in_rate, out_rate = get_rates(SONNET)
    expected = 100 * in_rate + 20 * out_rate
    assert abs(model_cost.total_cost_usd - expected) < 1e-9


def test_cost_profile_to_dict_includes_cache_fields():
    adapter = AnthropicAdapter()
    tape = Tape(agent_name="t")
    tape.append_exchange(
        b"{}",
        _text_response_with_cache(
            adapter,
            "hi",
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=200,
            cache_creation_input_tokens=50,
        ),
    )
    d = cost_profile_to_dict(compute_cost_profile(tape))
    parsed = json.loads(json.dumps(d))  # JSON round-trip safety
    row = parsed["by_model"][0]
    assert row["cache_read_tokens"] == 200
    assert row["cache_creation_tokens"] == 50
    assert row["cache_cost_usd"] > 0


def test_server_get_run_includes_cost_profile(tmp_path):
    from fastapi.testclient import TestClient

    from tracefork.server import app as fastapi_app
    from tracefork.server import init_store

    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    adapter = AnthropicAdapter()
    tape = Tape(agent_name="t")
    tape.append_exchange(b"{}", adapter.build_text_response("hi", model=SONNET))
    run_id = store.save_tape(tape, run_id="run1")
    store.close()

    init_store(str(db))
    client = TestClient(fastapi_app)
    resp = client.get(f"/api/run/{run_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["cost_profile"]["total_cost_usd"] > 0


# ── each exchange is priced by its own provider, model and recorded usage ────

_GEMINI_URL = "https://x/v1beta/models/gemini-1.5-flash:generateContent"
_BEDROCK_URL = "https://h/model/anthropic.claude-haiku-4-5-20251001-v1%3A0/invoke"
_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
_HAIKU = "claude-haiku-4-5-20251001"


def _built(provider: str, model: str | None, tokens: int = 1000) -> bytes:
    return get_adapter(provider).build_text_response(
        "hi", model=model, input_tokens=tokens, output_tokens=tokens
    )


def _exchanges(*rows: tuple[bytes, bytes, str]) -> Tape:
    tape = Tape(agent_name="t")
    for req, resp, url in rows:
        tape.append_exchange(req, resp, request_url=url)
    return tape


def _gemini_tape() -> Tape:
    row = (b'{"contents":[]}', _built("gemini", "gemini-1.5-flash"), _GEMINI_URL)
    return _exchanges(row, row, row)


def _rows(profile):
    return [(m.model, m.input_tokens, m.output_tokens) for m in profile.by_model]


def test_cost_profile_prices_gemini_by_url_and_recorded_usage():
    profile = compute_cost_profile(_gemini_tape())
    assert _rows(profile) == [("gemini-1.5-flash", 3000, 3000)]
    assert profile.total_cost_usd == pytest.approx(0.001125)


@pytest.mark.parametrize("provider", [None, "bedrock"])
def test_cost_profile_prices_bedrock_haiku(provider):
    req = b'{"anthropic_version":"bedrock-2023-05-31","messages":[]}'
    resp = (
        b'{"type":"message","role":"assistant","content":[{"type":"text","text":"hi"}],'
        b'"usage":{"input_tokens":1000,"output_tokens":1000}}'
    )
    row = (req, resp, _BEDROCK_URL)
    profile = compute_cost_profile(_exchanges(row, row, row), provider=provider)
    assert [m.input_tokens for m in profile.by_model] == [3000]
    assert "haiku" in profile.by_model[0].model
    assert profile.total_cost_usd == pytest.approx(0.018)


def test_cost_profile_prices_openai():
    req = b'{"model":"gpt-4o-mini","messages":[]}'
    row = (req, _built("openai", "gpt-4o-mini"), _OPENAI_URL)
    profile = compute_cost_profile(_exchanges(row, row, row))
    assert _rows(profile) == [("gpt-4o-mini", 3000, 3000)]
    assert profile.total_cost_usd == pytest.approx(0.00225)


def test_cost_profile_mixed_tape_has_one_row_per_model():
    tape = _exchanges(
        (b"{}", _built("anthropic", SONNET), ""),
        (b'{"contents":[]}', _built("gemini", "gemini-1.5-flash"), _GEMINI_URL),
        (b'{"model":"gpt-4o-mini"}', _built("openai", "gpt-4o-mini"), _OPENAI_URL),
    )
    profile = compute_cost_profile(tape)
    assert _rows(profile) == [
        (SONNET, 1000, 1000),
        ("gemini-1.5-flash", 1000, 1000),
        ("gpt-4o-mini", 1000, 1000),
    ]
    assert profile.total_cost_usd == pytest.approx(sum(exchange_costs(tape)))


def test_cost_profile_reads_streamed_gemini_and_anthropic_usage():
    gemini = (
        b'data: {"modelVersion":"gemini-1.5-flash",'
        b'"usageMetadata":{"promptTokenCount":40,"candidatesTokenCount":7}}\n\n'
    )
    anthropic_sse = (
        b'data: {"type":"message_start","message":{"model":"' + SONNET.encode() + b'",'
        b'"usage":{"input_tokens":11,"output_tokens":1}}}\n\n'
        b'data: {"type":"message_delta","usage":{"output_tokens":9}}\n\n'
    )
    tape = _exchanges((b'{"contents":[]}', gemini, _GEMINI_URL), (b"{}", anthropic_sse, ""))
    assert _rows(compute_cost_profile(tape)) == [(SONNET, 11, 9), ("gemini-1.5-flash", 40, 7)]


def test_cost_profile_alias_request_is_priced_at_the_listed_response_model():
    tape = _exchanges((b'{"model":"claude-haiku-4-5"}', _built("anthropic", _HAIKU), ""))
    profile = compute_cost_profile(tape)
    assert [m.model for m in profile.by_model] == [_HAIKU]
    assert profile.total_cost_usd == pytest.approx(sum(exchange_costs(tape)))


def test_cost_profile_never_labels_an_unnamed_gemini_exchange_sonnet():
    resp = b'{"candidates":[],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":4}}'
    profile = compute_cost_profile(_exchanges((b'{"contents":[]}', resp, "")))
    assert _rows(profile) == [("unknown", 3, 4)]


def test_cost_profile_attributes_gemini_function_calls_to_tools():
    resp = get_adapter("gemini").build_tool_use_response("lookup", {}, model="gemini-1.5-flash")
    profile = compute_cost_profile(_exchanges((b'{"contents":[]}', resp, _GEMINI_URL)))
    assert [(t.tool_name, t.n_calls) for t in profile.by_tool] == [("lookup", 1)]


def test_server_and_cli_report_price_a_gemini_tape(tmp_path):
    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    store.save_tape(_gemini_tape(), run_id="gem")
    store.close()

    server.init_store(str(db))
    served = TestClient(server.app).get("/api/run/gem").json()["cost_profile"]
    assert served["by_model"][0]["model"] == "gemini-1.5-flash"

    out = tmp_path / "report.html"
    result = runner.invoke(app, ["report", "gem", "--store", str(db), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert _extract_data(out.read_text())["cost_profile"]["by_model"][0]["input_tokens"] == 3000
