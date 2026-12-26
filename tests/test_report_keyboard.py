"""Global keyboard shortcuts in web/report.html and web/session_report.html,
executed for real in Node: one event object runs the focused widget's container
listener and then the document listener, as the browser would. Skipped, not
failed, when node is missing."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(_NODE is None, reason="node not installed")

_WEB = Path(__file__).resolve().parent.parent / "web"
_REPORT = (_WEB / "report.html").read_text(encoding="utf-8")
_BOARD = (_WEB / "session_report.html").read_text(encoding="utf-8")


def _block(source: str, start: str, end: str) -> str:
    """From `start` through the first `end` after it."""
    i = source.index(start)
    return source[i : source.index(end, i) + len(end)]


# `press` returns the names of the actions one key press performed.
_DISPATCH = """
const docListeners = [];
let log = [];
function element(tag, attrs = {}) {
  const el = { tagName: tag, isContentEditable: false, ...attrs };
  el.closest = (selector) => selector.split(',').map(s => s.trim()).some(s => {
    const role = s.match(/^\\[role="(.*)"\\]$/);
    return role ? el.role === role[1] : s === el.tagName.toLowerCase();
  }) ? el : null;
  return el;
}
const body = element('BODY');
function press(key, { target = body, container, ...mods } = {}) {
  log = [];
  const e = {
    key, target, ctrlKey: false, metaKey: false, altKey: false, shiftKey: false,
    isComposing: false, defaultPrevented: false, ...mods,
    preventDefault() { this.defaultPrevented = true; },
  };
  if (container) container(e);
  docListeners.forEach(fn => fn(e));
  return { log, prevented: e.defaultPrevented };
}
"""

_REPORT_STUB = """
let _selected = 0;
let focused = 0;
let DATA = { exchanges: [{}, {}, {}, {}, {}] };
const tabs = ['blame', 'forks', 'cost'].map((name, i) => ({
  classList: { contains: () => i === 0 }, getAttribute: () => name, focus() {},
}));
const document = {
  addEventListener: (type, fn) => docListeners.push(fn),
  querySelectorAll: () => tabs,
  querySelector: (sel) => ({ focus() { focused = Number(sel.match(/data-i="(\\d+)"/)[1]); } }),
};
function selectExchange(i) { _selected = i; log.push('select ' + i); }
function playPause(stop) { log.push(stop ? 'stop' : 'playPause'); }
function jumpToDivergence() { log.push('divergence'); }
function selectRailTab(name) { log.push('tab ' + name); }
function toggleRail(side) { log.push('rail ' + side); }
function toggleShortcutsOverlay(show) { log.push(show === false ? 'close' : 'overlay'); }
"""


def _report_source() -> str:
    return "\n".join(
        [
            "const TF = {",
            _block(_REPORT, "  keys: {\n", "\n  },\n"),
            "};",
            _block(_REPORT, "function stepScrubber(", "\n}"),
            _block(_REPORT, "function _onTablistKeydown(", "\n}"),
            _block(_REPORT, "function _onTimelineKeydown(", "\n}"),
            _block(_REPORT, "const KEY_BINDINGS = [", "\n];"),
            _block(_REPORT, "(function initKeyboardShortcuts()", "\n})();"),
        ]
    )


_BOARD_STUB = """
const document = { addEventListener: (type, fn) => docListeners.push(fn) };
let DATA = { lanes: [] };
function maxExchangeCount() { return 5; }
function stepBoard(delta) { log.push('step ' + delta); }
function setIndex(i) { log.push('index ' + i); }
function playPause() { log.push('playPause'); }
"""


def _board_source() -> str:
    return "\n".join(
        [
            _block(_BOARD, "function _boardKeydown(", "\n}"),
            "document.addEventListener('keydown', _boardKeydown);",
        ]
    )


def _run(tmp_path: Path, stub: str, source: str, body: str):
    """Run `body` (JS ending in `out = ...`) against the page source."""
    script = f"{_DISPATCH}\n{stub}\n{source}\nlet out;\n{body}\nconsole.log(JSON.stringify(out));\n"
    path = tmp_path / "keys.js"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run([_NODE, str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _report(tmp_path: Path, body: str):
    return _run(tmp_path, _REPORT_STUB, _report_source(), body)


def _board(tmp_path: Path, body: str):
    return _run(tmp_path, _BOARD_STUB, _board_source(), body)


_ROW = "element('DIV', { role: 'option' })"
_QUIET = {"log": [], "prevented": False}


def test_arrows_in_the_focused_timeline_move_one_exchange(tmp_path):
    out = _report(
        tmp_path,
        f"""
        const row = {{ target: {_ROW}, container: _onTimelineKeydown }};
        out = ['ArrowDown', 'ArrowDown', 'ArrowUp', 'End', 'Home'].map(key => {{
          press(key, row);
          return [_selected, focused];
        }});
        """,
    )
    assert out == [[1, 1], [2, 2], [1, 1], [4, 4], [0, 0]]


def test_tablist_keys_do_not_move_the_timeline(tmp_path):
    out = _report(
        tmp_path,
        """
        _selected = 3;
        const tab = element('BUTTON', { role: 'tab' });
        out = press('Home', { target: tab, container: _onTablistKeydown }).log;
        """,
    )
    assert out == ["tab blame"]


def test_space_is_left_to_focused_controls(tmp_path):
    out = _report(
        tmp_path,
        f"""
        out = [
          element('BUTTON'), element('BUTTON', {{ role: 'tab' }}), element('SUMMARY'),
          body, {_ROW}, element('A'),
        ].map(target => press(' ', {{ target }}));
        """,
    )
    toggles = {"log": ["playPause"], "prevented": True}
    assert out == [_QUIET, _QUIET, _QUIET, toggles, toggles, toggles]


def test_arrows_still_step_while_a_button_has_focus(tmp_path):
    out = _report(tmp_path, "out = press('ArrowDown', { target: element('BUTTON') }).log;")
    assert out == ["select 1"]


@pytest.mark.parametrize("mod", ["ctrlKey", "metaKey", "altKey"])
def test_browser_chords_are_ignored(tmp_path, mod):
    out = _report(
        tmp_path,
        f"""
        const chord = {{ {mod}: true }};
        out = ['ArrowDown', 'ArrowLeft', 'Home', 'End', 'j', 'd', '1', ' ']
          .map(key => press(key, chord));
        out.push(press('ArrowLeft', {{ ...chord, container: _onTablistKeydown }}));
        out.push(press('Home', {{ ...chord, container: _onTimelineKeydown }}));
        """,
    )
    assert out == [_QUIET] * 10


def test_brackets_typed_with_alt_or_altgr_still_toggle_the_rails(tmp_path):
    out = _report(
        tmp_path,
        """
        out = [{ altKey: true }, { altKey: true, ctrlKey: true }, { metaKey: true },
               { ctrlKey: true }].map(mods => press('[', mods).log);
        """,
    )
    assert out == [["rail left"], ["rail left"], [], []]


@pytest.mark.parametrize(
    "target",
    [
        "element('INPUT')",
        "element('TEXTAREA')",
        "element('SELECT')",
        "element('DIV', { isContentEditable: true })",
    ],
)
def test_typing_targets_are_ignored(tmp_path, target):
    out = _report(
        tmp_path,
        f"out = ['j', ' ', 'ArrowDown', '?'].map(key => press(key, {{ target: {target} }}));",
    )
    assert out == [_QUIET] * 4


def test_composing_and_already_handled_keys_are_ignored(tmp_path):
    out = _report(
        tmp_path,
        "out = [{ isComposing: true }, { defaultPrevented: true }]"
        ".map(state => press('j', state).log);",
    )
    assert out == [[], []]


def test_every_documented_key_still_fires_from_the_body(tmp_path):
    out = _report(
        tmp_path,
        """
        DATA.replay = {};
        _selected = 2;
        out = KEY_BINDINGS.flatMap(b => b.keys).map(key => {
          _selected = 2;
          return [key, press(key, { shiftKey: key === '?' }).log];
        });
        """,
    )
    assert dict(out) == {
        "j": ["select 3"],
        "ArrowDown": ["select 3"],
        "k": ["select 1"],
        "ArrowUp": ["select 1"],
        "Home": ["select 0"],
        "End": ["select 4"],
        " ": ["playPause"],
        "d": ["divergence"],
        "1": ["tab blame"],
        "2": ["tab forks"],
        "3": ["tab cost"],
        "[": ["rail left"],
        "]": ["rail right"],
        "?": ["overlay"],
    }


def test_session_board_leaves_space_to_buttons_and_ignores_chords(tmp_path):
    out = _board(
        tmp_path,
        """
        out = {
          button: press(' ', { target: element('BUTTON') }),
          body: press(' '),
          chords: ['ctrlKey', 'metaKey', 'altKey'].flatMap(mod =>
            ['ArrowDown', 'Home', ' ', 'j'].map(key => press(key, { [mod]: true }).log)),
          input: press(' ', { target: element('INPUT') }),
          handled: press('j', { defaultPrevented: true }).log,
          plain: ['j', 'ArrowDown', 'k', 'ArrowUp', 'Home', 'End'].map(key => press(key).log),
          onButton: press('ArrowDown', { target: element('BUTTON') }).log,
        };
        """,
    )
    assert out["button"] == _QUIET
    assert out["body"] == {"log": ["playPause"], "prevented": True}
    assert out["chords"] == [[]] * 12
    assert out["input"] == _QUIET
    assert out["handled"] == []
    assert out["plain"] == [
        ["step 1"],
        ["step 1"],
        ["step -1"],
        ["step -1"],
        ["index 0"],
        ["index 4"],
    ]
    assert out["onButton"] == ["step 1"]
