"""The static `report <run_id>` path and live `GET /api/run/{id}` build a run's
fields from the same store rows, so both must show the same persisted results."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tests.test_report_causal_forktree import _extract_data, _make_tape
from tracefork.blame import BlameReport, CIMethod, FlipRateResult, ShapleyReport, ShapleyResult
from tracefork.cli import app
from tracefork.server import app as fastapi_app
from tracefork.server import init_store
from tracefork.store import TapeStore

runner = CliRunner()

# Every key that comes from the store (or the tape's cost profile).
_STORE_KEYS = (
    "run_id",
    "branches",
    "nested_branches",
    "causal_edges",
    "blame",
    "shapley",
    "cost_profile",
    "causal_closure",
    "branch_details",
)


def _seed(db: Path) -> str:
    store = TapeStore(str(db))
    try:
        tape = _make_tape()
        store.save_tape(tape, run_id="run1")
        flip = FlipRateResult(
            step_index=0,
            flip_rate=0.9,
            ci_lo=0.7,
            ci_hi=0.98,
            flips=9,
            trials=10,
            p_value=0.01,
            q_value=0.02,
            responsible=True,
        )
        store.save_blame_report(
            "run1",
            BlameReport(results=[flip], k=10, total_forks=10, ci_method=CIMethod.WILSON),
        )
        shapley = ShapleyResult(
            step_index=0,
            shapley_value=0.5,
            ci_lo=0.1,
            ci_hi=0.9,
            n_samples=2,
            necessity=True,
            necessity_score=0.75,
            sufficiency=True,
            sufficiency_score=0.25,
        )
        store.save_shapley_report(
            "run1",
            ShapleyReport(results=[shapley], n_permutation_samples=2, k=3, total_forks=6),
        )
        good = store.save_branch(
            parent_run_id="run1", divergence_step=0, delta_tape=tape, mutation_desc="good"
        )
        store.save_tape(tape, run_id=good)
        store.save_branch(
            parent_run_id=good, divergence_step=0, delta_tape=tape, mutation_desc="nested"
        )
        store.save_branch(
            parent_run_id="run1",
            divergence_step=0,
            delta_tape=tape,
            mutation_desc="drifted",
            parent_tape_digest="not-the-real-digest",
        )
    finally:
        store.close()
    return "run1"


def _static(db: Path, out: Path, *extra: str) -> dict:
    result = runner.invoke(app, ["report", "run1", "--store", str(db), "-o", str(out), *extra])
    assert result.exit_code == 0, result.output
    return _extract_data(out.read_text())


def test_cli_report_by_run_id_shows_persisted_blame_and_shapley(tmp_path):
    db = tmp_path / "store.db"
    _seed(db)
    data = _static(db, tmp_path / "r.html")
    assert data["blame"]["0"]["flip_rate"] == 0.9
    assert data["shapley"]["0"]["necessity_score"] == 0.75


def test_static_report_and_live_api_agree_on_every_store_field(tmp_path):
    db = tmp_path / "store.db"
    _seed(db)
    static = _static(db, tmp_path / "r.html")
    init_store(str(db))
    live = TestClient(fastapi_app).get("/api/run/run1").json()
    for key in _STORE_KEYS:
        assert static[key] == live[key], key
    errors = [d.get("error") for d in static["branch_details"].values()]
    assert sorted(errors, key=str) == [None, "fork_point_drift"]


@pytest.mark.parametrize(
    ("flag", "key", "other"),
    [("--blame-report", "blame", "shapley"), ("--shapley-report", "shapley", "blame")],
)
@pytest.mark.parametrize("results", [[{"step_index": 7, "marker": "from-file"}], []])
def test_explicit_report_file_overrides_only_its_own_method(tmp_path, flag, key, other, results):
    db = tmp_path / "store.db"
    _seed(db)
    path = tmp_path / "explicit.json"
    path.write_text(json.dumps({"results": results}), encoding="utf-8")
    data = _static(db, tmp_path / "r.html", flag, str(path))
    assert data[key] == {str(r["step_index"]): r for r in results}
    assert data[other]["0"]["method"] == other


# ── stored values that reach a shareable file are escaped ─────────────────────

_NODE = shutil.which("node")
_REPORT = (Path(__file__).resolve().parent.parent / "web" / "report.html").read_text(
    encoding="utf-8"
)
_HOSTILE = "<img src=x onerror=alert(1)>"


def _function(name: str) -> str:
    """The source of one top-level function, one-liners included."""
    start = _REPORT.index(f"\nfunction {name}(") + 1
    line = _REPORT[start : _REPORT.index("\n", start)]
    if line.rstrip().endswith("}"):
        return line
    return _REPORT[start : _REPORT.index("\n}", start) + 2]


@pytest.mark.skipif(_NODE is None, reason="node not installed")
def test_stored_strings_in_blame_and_branch_diff_are_escaped(tmp_path):
    names = (
        "escape",
        "escapeAttr",
        "renderBlame",
        "renderTrustFlags",
        "evidenceBadgeHtml",
        "blameStatsHtml",
        "blameCiBarHtml",
        "branchDiffRows",
        "_exchangeSignature",
        "_diffCellHtml",
        "renderBranchDiffTableHtml",
    )
    hostile = json.dumps(_HOSTILE)
    script = "\n".join(
        [
            "const out = { innerHTML: '' };",
            "const document = { getElementById: () => out };",
            "let DATA = { exchanges: [] };",
            *[_function(n) for n in names],
            f"const h = {hostile};",
            "const info = { flip_rate: 0.5, ci_lo: 0.1, ci_hi: 0.9, divergence_rate: 0 };",
            "renderBlame({ blame: { [h]: { ...info, undefined: h, trials: h } } });",
            # A non-numeric divergence_step yields no rows, so hand the cell one.
            "branchDiffRows = () => [{ step: h, changed: true }];",
            "const table = renderBranchDiffTableHtml('b', { divergence_step: 0 });",
            "console.log(JSON.stringify([out.innerHTML, table]));",
        ]
    )
    path = tmp_path / "escape.js"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run([_NODE, str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    blame_html, table_html = json.loads(result.stdout)
    assert _HOSTILE not in blame_html
    assert blame_html.count("&lt;img") == 3  # step, undefined, trials
    assert _HOSTILE not in table_html
    assert "&lt;img" in table_html


@pytest.mark.skipif(_NODE is None, reason="node not installed")
def test_replay_tags_warn_when_the_fingerprint_differs(tmp_path):
    board = (Path(__file__).resolve().parent.parent / "web" / "session_report.html").read_text(
        encoding="utf-8"
    )
    start = board.index("\nfunction replayBadgeHtml(") + 1
    badge = board[start : board.index("\n}", start) + 2]
    script = "\n".join(
        [
            "const el = {};",
            "const document = { getElementById: () => el };",
            "const escape = (s) => s;",
            _function("renderReplayBadge"),
            badge,
            "const out = [];",
            "for (const fp of [false, true, undefined]) {",
            "  const replay = { bit_exact: true, matched: 2, total: 2, fingerprints_match: fp };",
            "  renderReplayBadge({ replay });",
            "  out.push([el.textContent, el.className, replayBadgeHtml(replay)]);",
            "}",
            "console.log(JSON.stringify(out));",
        ]
    )
    path = tmp_path / "tags.js"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run([_NODE, str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    differs, match, older = json.loads(result.stdout)
    message = "replay 2/2 matched, fingerprint differs"
    assert differs == [message, "tag tag-warn", f'<span class="tag tag-neutral">{message}</span>']
    for text, class_name, html in (match, older):
        assert text == "replay 2/2 bit-exact"
        assert class_name == "tag tag-pass"
        assert "tag-pass" in html
