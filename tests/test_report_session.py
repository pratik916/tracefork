"""Offline unit tests for tracefork-bge.33's report_session.py:
`_session_to_data`/`generate_session_report` against a real 2-tape
parent->child spawn-edge session fixture."""

from __future__ import annotations

import json

import anthropic
import httpx2

from tests.fakes import ScriptedFakeLLM, make_text_response
from tracefork.fixtures import single_turn_agent
from tracefork.report_session import _session_to_data, generate_session_report
from tracefork.store import TapeStore
from tracefork.tape import Tape
from tracefork.transport import TraceforkTransport

TEXT_RESP = make_text_response("4")


def _record(agent_fn, responses: list[bytes]) -> Tape:
    fake = ScriptedFakeLLM(responses)
    tape = Tape()
    transport = TraceforkTransport("record", tape, fake)
    client = anthropic.Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=transport), max_retries=0
    )
    agent_fn(client)
    return tape


def _seeded_session(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    store.save_tape(_record(single_turn_agent, [TEXT_RESP]), run_id="root")
    store.save_tape(_record(single_turn_agent, [TEXT_RESP]), run_id="child")
    session_id = store.create_session(root_run_id="root")
    store.add_spawn_edge(session_id=session_id, parent_run_id="root", child_run_id="child")
    return store, session_id


def _extract_session_data(content: str) -> dict:
    marker = "window.__TRACEFORK_SESSION_DATA__ = "
    start = content.find(marker) + len(marker)
    end = content.find(";\n", start)
    return json.loads(content[start:end])


def test_lanes_appear_in_session_tapes_bfs_order(tmp_path):
    store, session_id = _seeded_session(tmp_path)
    try:
        data = _session_to_data(store, session_id)
        run_ids = [lane["run_id"] for lane in data["lanes"]]
        assert run_ids == store.session_tapes(session_id)
        assert run_ids == ["root", "child"]
    finally:
        store.close()


def test_lane_spawn_lineage_matches_store(tmp_path):
    store, session_id = _seeded_session(tmp_path)
    try:
        data = _session_to_data(store, session_id)
        by_run_id = {lane["run_id"]: lane for lane in data["lanes"]}
        assert by_run_id["root"]["spawn_parent"] == store.spawn_parent("root")
        assert by_run_id["root"]["spawn_children"] == store.spawn_children("root")
        assert by_run_id["child"]["spawn_parent"] == store.spawn_parent("child")
        assert by_run_id["child"]["spawn_children"] == store.spawn_children("child")
        assert by_run_id["root"]["spawn_parent"] is None
        assert by_run_id["child"]["spawn_parent"] == "root"
    finally:
        store.close()


def test_run_id_absent_from_agent_map_yields_falsy_replay(tmp_path):
    store, session_id = _seeded_session(tmp_path)
    try:
        data = _session_to_data(store, session_id, agent_map={})
        for lane in data["lanes"]:
            assert lane["replay"] == {}
    finally:
        store.close()


def test_run_id_present_in_agent_map_yields_real_replay_receipt(tmp_path):
    store, session_id = _seeded_session(tmp_path)
    try:
        data = _session_to_data(
            store, session_id, agent_map={"root": single_turn_agent, "child": single_turn_agent}
        )
        by_run_id = {lane["run_id"]: lane for lane in data["lanes"]}
        assert by_run_id["root"]["replay"]["bit_exact"] is True
        assert by_run_id["child"]["replay"]["bit_exact"] is True
    finally:
        store.close()


def test_session_report_template_wires_lane_run_id_link_to_its_own_report(tmp_path):
    """v1.0.0 readiness item 45: the session board was unreachable from
    either of the other two report surfaces AND itself linked nowhere --
    each lane's run_id now renders as a link to `/?run_id=<id>`, matching
    the query-param contract report.html's loadData reads. This is a JS
    template-literal assertion (the link is built client-side from
    `lane.run_id`, see the module docstring's static-only scope note) --
    generate a real report and read the STATIC TEMPLATE source (not the
    injected data blob) for the rendering wire-up."""
    store, session_id = _seeded_session(tmp_path)
    try:
        out = tmp_path / "board.html"
        generate_session_report(store, session_id, out)
        content = out.read_text()
        assert 'href="/?run_id=${encodeURIComponent(lane.run_id)}"' in content
        assert 'class="lane-run-id"' in content
        # a real run_id from this session actually appears in the injected data
        data = _extract_session_data(content)
        assert any(lane["run_id"] == "root" for lane in data["lanes"])
    finally:
        store.close()


def test_generate_session_report_escapes_attribute_breakout_in_run_id(tmp_path):
    """v1.0.0 readiness item 41: web/session_report.html's escape() omitted
    `"`, which is interpolated into (now four, after tracefork-sis.29 added
    a title="..." attribute -- all still covered by the same fix)
    double-quoted HTML attributes. Reachable via bundle.import_bundle
    (a tape/bundle from someone else feeding an attacker-controlled run_id
    into the rendered session board). A run_id carrying a `"` plus an
    attribute-breakout payload must never let that payload land as a real
    HTML attribute in the output."""
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        evil_run_id = 'r1" onmouseover="alert(1)'
        store.save_tape(_record(single_turn_agent, [TEXT_RESP]), run_id=evil_run_id)
        session_id = store.create_session(root_run_id=evil_run_id)

        out = tmp_path / "board.html"
        generate_session_report(store, session_id, out)
        content = out.read_text()

        # the raw payload must never appear verbatim (that would mean it
        # broke out of the attribute it was placed in)
        assert 'r1" onmouseover="alert(1)' not in content
        # the STATIC TEMPLATE now routes run_id through escapeAttr at every
        # attribute-context interpolation site
        assert 'data-run-id="${escapeAttr(lane.run_id)}"' in content
        assert 'id="lane-detail-${escapeAttr(lane.run_id)}"' in content
        # the escaped quote character is present somewhere in escapeAttr's
        # own implementation (regression pin: escape() alone never did this)
        assert "function escapeAttr(s)" in content
        assert "replace(/\"/g, '&quot;')" in content
        # and the raw run_id (with its literal quote) still round-trips
        # correctly into the injected DATA payload (JSON-escaped, a
        # different -- already-safe -- context)
        data = _extract_session_data(content)
        assert data["lanes"][0]["run_id"] == evil_run_id
    finally:
        store.close()


def test_generate_session_report_escapes_script_breakout(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        evil = make_text_response("</script><img src=x onerror=alert(1)>")
        tape = _record(single_turn_agent, [evil])
        store.save_tape(tape, run_id="root")
        session_id = store.create_session(root_run_id="root")

        out = tmp_path / "board.html"
        generate_session_report(store, session_id, out)
        content = out.read_text()
        marker = "window.__TRACEFORK_SESSION_DATA__ = "
        start = content.find(marker)
        end = content.find(";\n", start)
        injected = content[start:end]
        assert "</script" not in injected
        data = _extract_session_data(content)
        preview = data["lanes"][0]["exchanges"][0]["preview"]
        assert preview == "</script><img src=x onerror=alert(1)>"
    finally:
        store.close()


def test_lane_lineage_stays_inside_the_session(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        for rid in ("root", "a", "x", "other"):
            store.save_tape(Tape(), run_id=rid)
        mine = store.create_session(root_run_id="root")
        # `x` is unreachable from the root, so its edge to `a` is not on the board.
        store.add_spawn_edge(session_id=mine, parent_run_id="x", child_run_id="a")
        store.add_spawn_edge(session_id=mine, parent_run_id="root", child_run_id="a")
        theirs = store.create_session(root_run_id="other")
        store.add_spawn_edge(session_id=theirs, parent_run_id="other", child_run_id="root")
        store.add_spawn_edge(session_id=theirs, parent_run_id="a", child_run_id="x")

        lanes = {lane["run_id"]: lane for lane in _session_to_data(store, mine)["lanes"]}

        assert list(lanes) == ["root", "a"]
        assert lanes["root"]["spawn_parent"] is None
        assert lanes["a"]["spawn_parent"] == "root"
        assert lanes["a"]["spawn_children"] == []
    finally:
        store.close()
