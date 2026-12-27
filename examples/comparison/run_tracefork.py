"""The scenario through tracefork: record, replay, drift, tamper, fork, blame."""

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

import anthropic
import httpx2
import zstandard
from agent import DRIFTED, STEPS, refund_agent
from fake_model import FakeModel, message

from tracefork import Recorder, ReplayVerifier, Tape
from tracefork.blame import BlameEngine, StringMatchOracle
from tracefork.fork import BranchSpec, ForkEngine

PERTURBATIONS = (
    "Order 1042 was delivered 44 days ago.",
    "The refund window is 90 days.",
    "REFUND APPROVED",
)


def agent(client, stamp="", steps=STEPS):
    def ask(messages):
        reply = client.messages.create(model="claude-sonnet-4-6", max_tokens=64, messages=messages)
        return reply.content[0].text

    return refund_agent(ask, stamp, steps)


def drifted_agent(client):
    return agent(client, steps=DRIFTED)


def early_stop_agent(client):
    return agent(client, steps=STEPS[:2])


class Loopback(httpx2.BaseTransport):
    """Sends a fork's new requests to the fake model, whatever host the SDK chose."""

    def __init__(self, url):
        self.url = httpx2.URL(url)
        self.inner = httpx2.HTTPTransport(trust_env=False)

    def handle_request(self, request):
        return self.inner.handle_request(
            httpx2.Request(
                "POST",
                self.url.copy_with(path="/v1/messages"),
                headers={"content-type": "application/json"},
                content=request.read(),
            )
        )


def record(url, stamp=""):
    client = anthropic.Anthropic(
        api_key="not-a-key",
        base_url=url,
        max_retries=0,
        http_client=httpx2.Client(trust_env=False),
    )
    with Recorder(client) as recorder:
        answer = agent(recorder.client, stamp)
    return answer, recorder.tape


def edit_blobs(path, old, new):
    """Edit stored response payloads in a saved tape and leave their hashes alone."""
    db = sqlite3.connect(path)
    edited = 0
    for digest, data in db.execute("select hash, data from blobs").fetchall():
        raw = zstandard.ZstdDecompressor().decompress(data)
        if raw.startswith(b'{"id"') and old in raw:
            data = zstandard.ZstdCompressor().compress(raw.replace(old, new))
            db.execute("update blobs set data = ? where hash = ?", (data, digest))
            edited += 1
    db.commit()
    db.close()
    return edited


def rehash(tape, step, old, new):
    """Copy `tape` with one response rewritten, so that saving it recomputes the hashes."""
    copy = Tape.from_bytes(tape.to_bytes())
    request, response = copy.exchanges[step]
    assert old in response
    copy.exchanges[step] = (request, response.replace(old, new))
    return Tape.from_bytes(copy.to_bytes())


def fork_step_two(tape, url):
    response = json.dumps(message(PERTURBATIONS[1], 99)).encode()
    return ForkEngine.fork(tape, BranchSpec(1, response), agent, post_fork_transport=Loopback(url))


def blame(tape, url, k=10):
    def perturb(step):
        return json.dumps(message(PERTURBATIONS[step], 99)).encode(), Loopback(url)

    oracle = StringMatchOracle(success_re="APPROVED", failure_re="DENIED")
    return BlameEngine.rank(tape, agent, oracle, perturb_factory=perturb, k=k)


def show(name, value):
    print(f"{name}: {value}")


def main():
    with tempfile.TemporaryDirectory() as tmp, FakeModel() as model:
        answer, tape = record(model.url)
        path = str(Path(tmp) / "run.db")
        tape.save(path)
        show("record", f"{answer}, {len(tape.exchanges)} exchanges, {model.calls} model calls")

        before = model.calls
        result = ReplayVerifier(Tape.load(path), agent).verify()
        show(
            "replay",
            f"bit_exact={result.bit_exact} {result.matched}/{result.total}, "
            f"{model.calls - before} model calls",
        )

        result = ReplayVerifier(Tape.load(path), drifted_agent).verify()
        diag = result.divergence.diag
        show(
            "drift, prompt changed at step 2",
            f"bit_exact={result.bit_exact}, diverged at step {result.divergence.step_index + 1}",
        )
        for diff in diag.field_diffs:
            show("  field diff", f"{diff.path}: recorded {diff.recorded!r}, live {diff.live!r}")

        _, stamped = record(model.url, " [2026-01-01T00:00:00Z]")
        result = ReplayVerifier(stamped, lambda c: agent(c, " [2026-01-02T00:00:00Z]")).verify()
        show("drift, timestamp only", f"bit_exact={result.bit_exact} {result.matched}/3")

        result = ReplayVerifier(Tape.load(path), early_stop_agent).verify()
        show("drift, agent stops early", f"bit_exact={result.bit_exact} {result.matched}/3")

        edits = ((1, b"30 days", b"90 days"), (2, b"REFUND DENIED", b"REFUND APPROVED"))
        for step, old, new in edits:
            copy = str(Path(tmp) / f"edited{step}.db")
            shutil.copy(path, copy)
            label = f"edit response {step + 1}, hash unchanged: blobs edited"
            show(label, edit_blobs(copy, old, new))
            try:
                Tape.load(copy)
                show("  load", "not detected")
            except Exception as error:
                show("  load", f"{type(error).__name__}: {error}")

            forged = rehash(tape, step, old, new)
            result = ReplayVerifier(forged, agent).verify()
            show(
                f"edit response {step + 1}, hashes recomputed",
                f"loads, bit_exact={result.bit_exact} {result.matched}/{result.total}, "
                f"digest unchanged={forged.digest() == tape.digest()}",
            )

        before = model.calls
        branch = fork_step_two(tape, model.url)
        final = json.loads(branch.delta_tape.exchanges[-1][1])["content"][0]["text"]
        show(
            "fork, step 2 says 90 days",
            f"{final}, {branch.prefix_replayed} replayed, {branch.tail_recorded} new, "
            f"{model.calls - before} model calls",
        )

        before = model.calls
        report = blame(tape, model.url)
        show("blame, k=10", f"{model.calls - before} model calls")
        for row in sorted(report.results, key=lambda r: r.step_index):
            show(
                f"  step {row.step_index + 1}",
                f"flip_rate={row.flip_rate} ci95=[{row.ci_lo:.3f}, {row.ci_hi:.3f}] "
                f"valid_trials={row.valid_trials} responsible={row.responsible}",
            )


if __name__ == "__main__":
    main()
