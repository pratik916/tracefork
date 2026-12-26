"""Fork-endpoint input validation (tracefork-68m.53)."""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from tests.test_fork_credentials import AGENT, _record
from tracefork.server import app as fastapi_app
from tracefork.server import init_fork_allowlist, init_store
from tracefork.store import TapeStore
from tracefork.tape import Tape
from tracefork.wire import make_text_response

GOOD_B64 = base64.b64encode(make_text_response("FAIL changed")).decode()


@pytest.fixture(autouse=True)
def _allowlist():
    init_fork_allowlist({"a": AGENT})
    yield
    init_fork_allowlist({})


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "store.db"
    store = TapeStore(str(path))
    store.save_tape(_record(), run_id="run1")
    store.close()
    init_store(str(path))
    return path


def _post(suffix: str, step: int = 2, b64: str = GOOD_B64, agent: str = "a", run: str = "run1"):
    return TestClient(fastapi_app, raise_server_exceptions=False).post(
        f"/api/run/{run}/fork{suffix}",
        json={"agent_name": agent, "step": step, "mutated_response_b64": b64, "confirm": True},
    )


def _branches(db) -> list:
    store = TapeStore(str(db))
    try:
        return store.list_branches("run1")
    finally:
        store.close()


@pytest.mark.parametrize("suffix", ["/estimate", ""])
@pytest.mark.parametrize("step", [-1, 3, 999])
def test_out_of_range_step_is_400(db, suffix, step):
    resp = _post(suffix, step=step)
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == f"step {step} is out of range; this run has steps 0 to 2"
    assert _branches(db) == []


@pytest.mark.parametrize("suffix", ["/estimate", ""])
@pytest.mark.parametrize("b64", ["a", "!!!!", "é"])
def test_bad_base64_is_400(db, suffix, b64):
    resp = _post(suffix, b64=b64)
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == "mutated_response_b64 is not valid base64"
    assert _branches(db) == []


@pytest.mark.parametrize("suffix", ["/estimate", ""])
def test_line_wrapped_base64_is_accepted(db, suffix):
    wrapped = "\n".join(GOOD_B64[i : i + 20] for i in range(0, len(GOOD_B64), 20)) + "\n"
    resp = _post(suffix, b64=wrapped)
    assert resp.status_code == 200, resp.text


@pytest.mark.parametrize("suffix", ["/estimate", ""])
def test_empty_tape_is_400(db, suffix):
    store = TapeStore(str(db))
    store.save_tape(Tape(), run_id="empty")
    store.close()
    resp = _post(suffix, step=0, run="empty")
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == "run has no exchanges to fork"


@pytest.mark.parametrize("suffix", ["/estimate", ""])
def test_unallowlisted_agent_with_bad_input_is_still_403(db, suffix):
    assert _post(suffix, step=999, b64="a", agent="nope").status_code == 403


# ── a replacement that is not a model response (tracefork-68m.65) ────────────

NOT_A_RESPONSE = (
    "mutated_response_b64 is not a model response (expected a JSON object or an SSE stream)"
)
SECRET = "sk-ant-test-echoed-0003"


def leaky_agent(client) -> None:
    raise RuntimeError(f"upstream said {SECRET}")


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


@pytest.mark.parametrize("suffix", ["/estimate", ""])
@pytest.mark.parametrize(
    "raw",
    [b"", b"not json", b"[]", b'"x"', b"null", b"\xff\xfe\x00", b"[" * 100_000],
    ids=["empty", "text", "array", "string", "null", "bad-utf8", "deep"],
)
def test_replacement_that_is_not_an_object_or_sse_is_400(db, suffix, raw):
    resp = _post(suffix, b64=_b64(raw))
    assert resp.status_code == 400, resp.text
    assert resp.json()["detail"] == NOT_A_RESPONSE
    assert _branches(db) == []


@pytest.mark.parametrize("step", [0, 2])
@pytest.mark.parametrize("raw", [b"{}", b'{"a":1}'])
def test_replacement_the_agent_cannot_use_is_422(db, step, raw):
    resp = _post("", step=step, b64=_b64(raw))
    assert resp.status_code == 422, resp.text
    assert resp.json()["detail"].startswith("the agent failed while running the fork (")
    assert _branches(db) == []


def test_agent_error_text_is_not_echoed_or_logged(db, caplog):
    init_fork_allowlist({"a": "tests.test_fork_validation:leaky_agent"})
    resp = _post("")
    assert resp.status_code == 422, resp.text
    assert resp.json()["detail"] == (
        "the agent failed while running the fork (RuntimeError); check that "
        "the replacement is a complete model response, or see the server log"
    )
    assert SECRET not in resp.text
    assert SECRET not in caplog.text
    assert "in leaky_agent" in caplog.text  # the operator can still find the bug


def test_sse_replacement_passes_the_estimate(db):
    resp = _post("/estimate", b64=_b64(b"event: message_start\ndata: {}\n\n"))
    assert resp.status_code == 200, resp.text
