"""The live checkpoint tail in web/report.html, executed for real in Node
against stubbed `document`/`EventSource` (no headless browser in this suite,
same convention as test_report_fork_tree_render.py). Skipped without node."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(_NODE is None, reason="node not installed")

_REPORT = (Path(__file__).resolve().parent.parent / "web" / "report.html").read_text(
    encoding="utf-8"
)

_STUB = """
const elements = {};
function element() {
  return { innerHTML: '', textContent: '', className: '', hidden: false, disabled: false,
    value: '0', max: '0', scrollTop: 0, scrollHeight: 0, clientHeight: 0, tabIndex: -1,
    classList: { add() {}, remove() {}, toggle() {} }, setAttribute() {},
    getAttribute: () => null,
    insertAdjacentHTML(_where, html) { this.innerHTML += html; } };
}
const document = {
  getElementById: (id) => (elements[id] ||= element()),
  querySelector: () => null,
  querySelectorAll: () => [],
};
const listeners = {};
const window = { __TRACEFORK_SERVER_URL__: '',
  addEventListener: (name, fn) => { listeners[name] = fn; } };
const location = { search: '?checkpoint=%2Ftmp%2Fc.db' };
const sources = [];
class EventSource {
  constructor(url) { this.url = url; this.closed = false; this.on = {}; sources.push(this); }
  addEventListener(name, fn) { this.on[name] = fn; }
  close() { this.closed = true; }
  emit(name, data) { this.on[name]({ data: JSON.stringify(data) }); }
}
const frames = [];
const requestAnimationFrame = (fn) => { frames.push(fn); };
const flushFrames = () => { while (frames.length) frames.shift()(); };
let DATA = null, _selected = -1, _scrubberTimer = null, _detailRequest = 0;
const selections = [];
const renderForkTree = () => {}, renderCostProfile = () => {};
"""

_PREAMBLE = """
const src = () => sources[sources.length - 1];
const el = (id) => document.getElementById(id);
const row = (seq, preview) => ({ seq, role: 'assistant', preview: preview || 'p' + seq,
  request: {}, response_preview: {} });
const rows = () => [...el('timeline-content').innerHTML.matchAll(/class="preview">([^<]*)</g)]
  .map(m => m[1]);
"""


def _function(name: str) -> str:
    one_line = re.search(rf"^function {name}\(.*\}}$", _REPORT, re.MULTILINE)
    if one_line:
        return one_line.group(0)
    return re.search(rf"^function {name}\(.*?^\}}$", _REPORT, re.MULTILINE | re.DOTALL).group(0)


def _app_source() -> str:
    names = (
        "escape",
        "escapeAttr",
        "syntaxHighlight",
        "_timelineRowHtml",
        "shapleyQuadrantHtml",
        "tickPosition",
        "_timestampRange",
        "renderScrubber",
        "_scrubberTicksHtml",
        "updateScrubberPosition",
        "_prefersReducedMotion",
        "selectExchange",
        "renderDivergencePanel",
        "renderForkUi",
    )
    start = _REPORT.index("// ── live tail ─")
    tail = _REPORT[start : _REPORT.index("// ── end live tail", start)]
    return "\n".join([*map(_function, names), tail])


def _run(tmp_path: Path, body: str, setup: str = ""):
    script = "\n".join(
        [
            _STUB,
            setup,
            _app_source(),
            _PREAMBLE,
            "let out;",
            body,
            "console.log(JSON.stringify(out));",
        ]
    )
    path = tmp_path / "live_tail.js"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run([_NODE, str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


_START = "startLiveTail(liveTailPath());"


def test_rows_append_in_order_and_duplicate_seq_is_ignored(tmp_path):
    out = _run(
        tmp_path,
        _START
        + """
src().emit('exchange', row(1));
src().emit('exchange', row(2));
src().emit('exchange', row(2, 'again'));
src().emit('exchange', row(3));
out = [rows(), el('live-tail-count').textContent, el('scrubber-slider').max, src().url,
       el('mode-tag').textContent, el('run-meta').textContent, el('fork-ui').innerHTML];
""",
    )
    assert out[:3] == [["p1", "p2", "p3"], "3 exchange(s)", "2"]
    assert out[3] == "/api/checkpoint/tail?path=%2Ftmp%2Fc.db&since_seq=0"
    assert out[4:6] == ["live tail", "/tmp/c.db"]
    assert "forking needs a saved run" in out[6]


def test_later_events_do_not_move_the_selection(tmp_path):
    out = _run(
        tmp_path,
        _START
        + """
src().emit('exchange', row(1));
src().emit('exchange', row(2));
selectExchange(1);
const detail = el('detail-content').innerHTML;
src().emit('exchange', row(3));
out = [_selected, el('detail-content').innerHTML === detail, el('scrubber-slider').value];
""",
    )
    assert out == [1, True, "1"]


@pytest.mark.parametrize(
    "emitted,status",
    [(1, "recording finished"), (0, "no exchanges recorded")],
    ids=["with-rows", "empty"],
)
def test_done_closes_and_hides_the_button(tmp_path, emitted, status):
    out = _run(
        tmp_path,
        _START
        + f"""
if ({emitted}) src().emit('exchange', row(1));
src().emit('done', {{ exchange_count: {emitted} }});
out = [src().closed, el('live-tail-status').textContent, el('live-tail-toggle').hidden,
       sources.length];
""",
    )
    assert out == [True, status, True, 1]


def test_error_before_open_closes_and_names_the_likely_causes(tmp_path):
    out = _run(
        tmp_path,
        _START
        + """
src().emit('error');
out = [src().closed, el('live-tail-status').textContent, el('live-tail-toggle').textContent,
       sources.length];
""",
    )
    assert out[0] is True
    assert "--allow-checkpoint-dir" in out[1]
    assert out[2:] == ["Resume", 1]


@pytest.mark.parametrize(
    "stop,status",
    [
        ("src().emit('error');", "connection lost"),
        ("el('live-tail-toggle').onclick();", "stopped watching"),
        ("listeners.pagehide();", "stopped watching"),
    ],
    ids=["error", "stop", "pagehide"],
)
def test_interrupted_tail_resumes_from_the_last_seq(tmp_path, stop, status):
    out = _run(
        tmp_path,
        _START
        + f"""
src().emit('exchange', row(1));
src().emit('exchange', row(2));
const first = src();
{stop}
const before = [first.closed, el('live-tail-status').textContent,
                el('live-tail-toggle').textContent];
el('live-tail-toggle').onclick();
first.emit('exchange', row(9, 'stale'));
out = [before, src().url.split('since_seq=')[1], src() !== first, rows()];
""",
    )
    assert out == [[True, status, "Resume"], "2", True, ["p1", "p2"]]


def test_failed_resume_names_the_likely_causes(tmp_path):
    out = _run(
        tmp_path,
        f"""{_START}
        src().emit('open'); src().emit('exchange', row(1)); src().emit('error');
        const first = el('live-tail-status').textContent;
        toggleLiveTail(); src().emit('error');
        out = [first, el('live-tail-status').textContent];""",
    )
    assert out[0] == "connection lost"
    assert "--allow-checkpoint-dir" in out[1]


def test_a_burst_of_rows_refreshes_the_ticks_once(tmp_path):
    out = _run(
        tmp_path,
        f"""{_START}
        src().emit('open');
        for (let s = 1; s <= 50; s++) src().emit('exchange', row(s));
        const pending = frames.length;
        flushFrames();
        const ticks = () => (el('scrubber-ticks').innerHTML.match(/scrubber-tick"/g) || []).length;
        const burst = ticks();
        src().emit('exchange', row(51)); flushFrames();
        out = {{ pending, burst, after: ticks(), max: el('scrubber-slider').max }};""",
    )
    assert out == {"pending": 1, "burst": 50, "after": 51, "max": "50"}


def test_tick_positions_use_timestamps_only_when_all_are_numeric(tmp_path):
    out = _run(
        tmp_path,
        """const html = (ts) =>
          _scrubberTicksHtml({ exchanges: ts.map(t => ({ timestamp: t })) });
        const left = (ts) => [...html(ts)
          .matchAll(/left:([0-9.]+)%/g)].map(m => Number(m[1]));
        out = [left([10, 11, 20]), left([10, null, 20]), left([5, 5, 5]), left([7])];""",
    )
    assert out == [[0, 10, 100], [0, 50, 100], [0, 50, 100], [0]]


def test_hostile_strings_never_reach_the_markup_raw(tmp_path):
    out = _run(
        tmp_path,
        """
const hostile = '"><img src=x onerror=alert(1)>';
startLiveTail(hostile);
const exchange = { seq: 1, role: hostile, preview: hostile, request: { a: hostile },
  response_preview: { b: hostile } };
src().emit('exchange', exchange);
out = [Object.values(elements).map(e => e.innerHTML).join(''), src().url];
""",
    )
    assert "<img" not in out[0]
    assert "<img" not in out[1]


@pytest.mark.parametrize(
    "setup",
    [
        "window.__TRACEFORK_DATA__ = {};",
        "window.__TRACEFORK_DATA_GZIP_B64__ = 'x';",
        "delete window.__TRACEFORK_SERVER_URL__;",
        "location.search = '?run_id=r&checkpoint=c';",
        "location.search = '';",
    ],
    ids=["static", "static-gzip", "no-server", "run-id-wins", "no-param"],
)
def test_tail_mode_is_off(tmp_path, setup):
    assert _run(tmp_path, "out = liveTailPath();", setup=setup) is None


def test_missing_event_source_shows_a_message_instead_of_throwing(tmp_path):
    out = _run(
        tmp_path,
        "EventSource = undefined;\n"
        + _START
        + "out = [el('live-tail-status').textContent, el('live-tail-toggle').hidden];",
        setup="",
    )
    assert "EventSource" in out[0]
    assert out[1] is True
