"""Run and branch ids are free text: they must survive the trip through every
URL the report builds and every route or redirect the server answers with."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

import pytest
from fastapi.testclient import TestClient

from tests.fakes import make_text_response
from tests.test_server import _seed_last_step_fork_tape
from tracefork.interop import build_otel_trace
from tracefork.server import app, init_fork_allowlist, init_store
from tracefork.store import TapeStore

_IDS = ["xss run&#1", "a/b", "50%25 é+&x=1#z", "a/fork"]
_AGENT = {"fork_ui_agent": "tests.fixtures.fork_ui_agent:run_agent"}


async def _as_served(scope, receive, send):
    """The app as uvicorn calls it. `TestClient` percent-decodes the path twice,
    which would mangle an id that itself contains `%25`."""
    if scope["type"] == "http":
        scope = {**scope, "path": unquote(scope["raw_path"].decode("ascii"))}
    await app(scope, receive, send)


@pytest.fixture(autouse=True)
def _reset_fork_allowlist():
    init_fork_allowlist({})
    yield
    init_fork_allowlist({})


def _seed(tmp_path, run_id: str):
    """A forkable one-exchange run stored under `run_id`, served by the app."""
    db, seeded, tape = _seed_last_step_fork_tape(tmp_path)
    store = TapeStore(str(db))
    store.save_tape(tape, run_id=run_id)
    store.close()
    init_store(str(db))
    return db, tape


@pytest.mark.parametrize("run_id", _IDS)
def test_run_routes_accept_any_encoded_id(tmp_path, run_id):
    _seed(tmp_path, run_id)
    init_fork_allowlist(_AGENT)
    client = TestClient(_as_served)
    url = f"/api/run/{quote(run_id, safe='')}"

    got = client.get(url)
    assert got.status_code == 200, got.text
    assert got.json()["run_id"] == run_id

    body = {
        "agent_name": "fork_ui_agent",
        "step": 0,
        "mutated_response_b64": base64.b64encode(make_text_response("mutated")).decode(),
    }
    estimate = client.post(f"{url}/fork/estimate", json=body)
    assert estimate.status_code == 200, estimate.text
    forked = client.post(f"{url}/fork", json={**body, "confirm": True, "max_usd": 0.01})
    assert forked.status_code == 200, forked.text
    assert forked.json()["parent_run_id"] == run_id


@pytest.mark.parametrize("branch_id", _IDS)
def test_branch_routes_accept_any_encoded_id(tmp_path, branch_id):
    db, tape = _seed(tmp_path, "parent")
    store = TapeStore(str(db))
    store.save_branch(
        parent_run_id="parent", divergence_step=0, delta_tape=tape, branch_id=branch_id
    )
    store.close()
    client = TestClient(_as_served)
    url = f"/api/branch/{quote(branch_id, safe='')}"

    got = client.get(url)
    assert got.status_code == 200, got.text
    assert got.json()["branch_id"] == branch_id
    related = client.get(f"{url}/related")
    assert related.status_code == 200, related.text
    assert related.json()["run_id"] == branch_id
    assert related.json()["ancestors"] == ["parent"]


@pytest.mark.parametrize("run_id", _IDS)
def test_otel_redirects_carry_the_id_and_step_exactly(tmp_path, run_id):
    db, _, tape = _seed_last_step_fork_tape(tmp_path)
    store = TapeStore(str(db))
    # A store holding only this id, so the trace id resolves to it.
    only = str(tmp_path / "only.db")
    store.close()
    store = TapeStore(only)
    store.save_tape(tape, run_id=run_id)
    store.close()
    init_store(only)
    spans = build_otel_trace(tape)["resourceSpans"][0]["scopeSpans"][0]["spans"]
    trace_id, span_id = spans[0]["traceId"], spans[1]["spanId"]
    client = TestClient(app, follow_redirects=False)

    for path, extra in ((trace_id, {}), (f"{trace_id}/{span_id}", {"step": ["0"]})):
        location = urlsplit(client.get(f"/otel/{path}").headers["location"])
        assert location.path == "/"
        assert location.fragment == ""
        assert parse_qs(location.query) == {"run_id": [run_id], **extra}


_NODE = shutil.which("node")
_REPORT = (Path(__file__).resolve().parent.parent / "web" / "report.html").read_text(
    encoding="utf-8"
)


def _source(start: str) -> str:
    i = _REPORT.index(start)
    return _REPORT[i : _REPORT.index("\n}", i) + 2]


@pytest.mark.skipif(_NODE is None, reason="node not installed")
@pytest.mark.parametrize("run_id", _IDS)
def test_report_requests_the_encoded_run_url(tmp_path, run_id):
    """`loadData`, `_postFork` and `confirmFork`, run against a recording fetch."""
    helper = _source("function _runApiUrl(") if "function _runApiUrl(" in _REPORT else ""
    search = f"'?run_id=' + encodeURIComponent({json.dumps(run_id)})"
    script = "\n".join(
        [
            f"const location = {{ search: {search} }};",
            "const window = { __TRACEFORK_SERVER_URL__: '' };",
            "const el = { value: 'agent', textContent: '', innerHTML: '' };",
            "const document = { getElementById: () => el };",
            "const urls = [];",
            "const fetch = async (url) => { urls.push(url); "
            "return { ok: true, json: async () => ({ branch_id: 'b' }) }; };",
            "let DATA = null;",
            "function renderForkTree() {}",
            "function _forkResponseBytesBase64() { return ''; }",
            "function escape(s) { return String(s); }",
            helper,
            _source("async function loadData("),
            _source("async function _postFork("),
            _source("async function confirmFork("),
            "(async () => { await loadData(); await _postFork('/fork/estimate', 0); "
            "await confirmFork(0); console.log(JSON.stringify(urls)); })();",
        ]
    )
    path = tmp_path / "urls.js"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run([_NODE, str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    loaded, estimate, fork, reload = json.loads(result.stdout)
    base = f"/api/run/{quote(run_id, safe='')}"
    assert [loaded, estimate, fork, reload] == [base, f"{base}/fork/estimate", f"{base}/fork", base]
