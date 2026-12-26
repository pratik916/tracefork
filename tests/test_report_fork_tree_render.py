"""The multi-level fork tree in web/report.html, executed for real in Node
against a minimal `document` stub (no headless browser in this suite, same
convention as test_web_ui.py). Skipped, not failed, when node is missing."""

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
const content = { innerHTML: '', querySelectorAll: () => [] };
const detail = { innerHTML: '' };
const document = {
  getElementById: (id) => (id === 'detail-content' ? detail : content),
};
const window = {};
let DATA = null;
"""


def _between(start: str, end: str) -> str:
    i = _REPORT.index(start)
    return _REPORT[i : _REPORT.index(end, i)]


def _app_source() -> str:
    escapes = [
        re.search(rf"^function {name}\(s\) .*$", _REPORT, re.MULTILINE).group(0)
        for name in ("escape", "escapeAttr")
    ]
    fork = _between("const _forkCollapsed", "// ── Panel 5")
    return "\n".join([*escapes, fork])


def _run(tmp_path: Path, data: dict, body: str):
    """Run `body` (JS ending in `out = ...`) with DATA=data; return `out`."""
    script = (
        _STUB
        + _app_source()
        + f"\nDATA = {json.dumps(data)};\nlet out;\n{body}\n"
        + "Promise.resolve(out).then(v => console.log(JSON.stringify(v)));\n"
    )
    path = tmp_path / "fork_tree.js"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run([_NODE, str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _b(branch_id: str, step: int = 0, parent: str | None = None, **extra) -> dict:
    row = {"branch_id": branch_id, "divergence_step": step, **extra}
    if parent is not None:
        row["parent_run_id"] = parent
    return row


_THREE_LEVELS = {
    "run_id": "root",
    "branches": [_b("b", 2), _b("a", 1)],
    "nested_branches": [_b("a2", 3, "a"), _b("a1", 1, "a"), _b("a1x", 0, "a1")],
}

_ROWS = "flattenForkTree(DATA, new Set()).map(r => [r.branch.branch_id, r.depth, r.cycle])"


def test_preorder_depth_and_sibling_order(tmp_path):
    out = _run(tmp_path, _THREE_LEVELS, f"out = {_ROWS};")
    assert out == [
        ["a", 1, False],
        ["a1", 2, False],
        ["a1x", 3, False],
        ["a2", 2, False],
        ["b", 1, False],
    ]


def test_collapsing_hides_the_whole_subtree(tmp_path):
    html = _run(
        tmp_path,
        _THREE_LEVELS,
        "_forkCollapsed.add('a'); renderForkTree(DATA); out = content.innerHTML;",
    )
    assert re.findall(r'data-branch-id="([^"]*)"', html) == ["a", "b"]
    assert 'aria-expanded="false"' in html


@pytest.mark.parametrize(
    "data,expected",
    [
        (
            {"run_id": "root", "branches": [_b("a")], "nested_branches": [_b("a", 0, "a")]},
            [["a", 1, False], ["a", 2, True]],
        ),
        (
            {
                "run_id": "root",
                "branches": [_b("a")],
                "nested_branches": [_b("b", 0, "a"), _b("root", 0, "b")],
            },
            [["a", 1, False], ["b", 2, False], ["root", 3, True]],
        ),
        (
            {
                "run_id": None,
                "branches": [_b("__proto__")],
                "nested_branches": [_b("c", 0, "__proto__")],
            },
            [["__proto__", 1, False], ["c", 2, False]],
        ),
    ],
    ids=["self-cycle", "back-to-root", "proto-id"],
)
def test_cycles_terminate_and_odd_ids_work(tmp_path, data, expected):
    out = _run(
        tmp_path,
        data,
        f"renderForkTree(DATA); out = [{_ROWS}, content.innerHTML.includes('↺ cycle')];",
    )
    assert out == [expected, any(row[2] for row in expected)]


def test_stored_strings_never_reach_the_markup_raw(tmp_path):
    hostile = '"><img onerror=alert(1)>'
    row = _b(hostile, mutation_desc=hostile, branch_digest=hostile)
    data = {"run_id": "root", "branches": [row], "nested_branches": []}
    html = _run(tmp_path, data, "renderForkTree(DATA); out = content.innerHTML;")
    assert "<img" not in html
    assert '"><' not in html.split("data-branch-id=")[1].split("tabindex")[0]


def test_heatmap_classes_apply_to_direct_branches_only(tmp_path):
    data = {
        "run_id": "root",
        "branches": [_b("direct", 1)],
        "nested_branches": [_b("nested", 1, "direct")],
        "causal_edges": [{"method": "blame", "step_index": 1, "responsible": True}],
    }
    html = _run(tmp_path, data, "renderForkTree(DATA); out = content.innerHTML;")
    direct, nested = html.split('data-fork-row="')[1:]
    assert "forktree-node-responsible" in direct
    assert "forktree-node-responsible" not in nested


def test_one_tab_stop_and_width_grows_with_depth(tmp_path):
    chain = [_b(f"n{i}", 0, f"n{i - 1}") for i in range(1, 15)]
    body = "renderForkTree(DATA); out = content.innerHTML;"
    shallow = _run(tmp_path, {"run_id": "r", "branches": [_b("n0")]}, body)
    deep = _run(tmp_path, {"run_id": "r", "branches": [_b("n0")], "nested_branches": chain}, body)

    def width(html: str) -> int:
        return int(re.search(r'<svg width="(\d+)"', html).group(1))

    assert deep.count('tabindex="0"') == 1
    assert width(deep) > width(shallow)


def test_nested_diff_uses_the_parent_runs_exchanges(tmp_path):
    def ex(text: str) -> dict:
        return {"role": "assistant", "preview": text}

    data = {"run_id": "root", "exchanges": [ex("FROM-ROOT")]}
    branch = {
        "divergence_step": 0,
        "parent_run_id": "<p>",
        "parentExchanges": [ex("FROM-PARENT")],
        "exchanges": [ex("FROM-BRANCH")],
    }
    html = _run(tmp_path, data, f"out = renderBranchDetailHtml('n', {json.dumps(branch)});")
    assert "FROM-PARENT" in html
    assert "FROM-ROOT" not in html
    assert "parent (&lt;p&gt;)" in html
    assert "vs. parent run" in html


def test_key_handler_stops_propagation_only_for_handled_keys(tmp_path):
    body = """
renderForkTree(DATA);
const press = (key, extra) => {
  let stopped = false, prevented = false;
  const rowEl = { getAttribute: () => '0' };
  _onForkTreeKeydown({ key, ...extra, target: { closest: () => rowEl },
    preventDefault: () => { prevented = true; }, stopPropagation: () => { stopped = true; } });
  return [stopped, prevented];
};
out = [press('ArrowDown'), press('End'), press('j'), press('ArrowDown', { ctrlKey: true })];
"""
    out = _run(tmp_path, _THREE_LEVELS, body)
    assert out == [[True, True], [True, True], [False, False], [False, False]]


@pytest.mark.parametrize("ok", [True, False])
def test_a_late_fetch_never_overwrites_a_newer_selection(tmp_path, ok):
    data = {
        "run_id": "root",
        "exchanges": [],
        "branches": [_b("direct")],
        "nested_branches": [_b("nested", parent="direct")],
        "branch_details": {"direct": {"error": "fork_point_drift", "detail": "newer"}},
    }
    out = _run(
        tmp_path,
        data,
        f"""
window.__TRACEFORK_SERVER_URL__ = '';
let release;
globalThis.fetch = () => new Promise(resolve => {{ release = resolve; }});
onForkNodeClick('nested');
onForkNodeClick('direct');
const newer = detail.innerHTML;
release({{ ok: {json.dumps(ok)}, status: 500, json: () => ({{ parent_run_id: 'root' }}) }});
out = new Promise(resolve => setTimeout(() => resolve([newer, detail.innerHTML]), 20));
""",
    )
    assert "newer" in out[0]
    assert out[1] == out[0]
