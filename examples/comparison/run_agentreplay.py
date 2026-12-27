"""The scenario through AgentReplay (gadda00/agentreplay): the same cases where it has them."""

import json
import pathlib
import shutil
import subprocess
import tempfile
import urllib.request

import agentreplay
from agent import DRIFTED, STEPS, refund_agent
from agentreplay import Cassette, Mode, Recorder, Replayer
from agentreplay.errors import DivergenceError
from agentreplay.mutate import mutate_and_replay
from fake_model import FakeModel, message


class Client:
    """A client that returns plain dicts, recorded through `wrap_custom_client`."""

    def __init__(self, url):
        self.url = url

    def complete(self, **body):
        request = urllib.request.Request(
            self.url, json.dumps(body).encode(), {"content-type": "application/json"}
        )
        return json.load(urllib.request.urlopen(request))


class Dead:
    def complete(self, **body):
        raise SystemExit("live client called during replay")


def agent(session, client, stamp="", steps=STEPS):
    wrapped = session.wrap_custom_client(client)

    def ask(messages):
        reply = wrapped.complete(messages=messages, model="claude-sonnet-4-6", max_tokens=64)
        return reply["content"][0]["text"]

    return refund_agent(ask, stamp, steps)


def show(name, value):
    print(f"{name}: {value}")


def attempt(root, **kwargs):
    try:
        answer = agent(Replayer.open(root, mode=Mode.REPLAY), Dead(), **kwargs)
        return f"no error, answer {answer!r}"
    except DivergenceError as error:
        return f"DivergenceError at {error.step_id}"


def edit_blobs(root, old, new):
    edited = 0
    for path in (root / "blobs").rglob("*"):
        if path.is_file():
            text = path.read_text()
            if '"id":"msg' in text and old in text:
                path.write_text(text.replace(old, new))
                edited += 1
    return edited


def main():
    tmp = pathlib.Path(tempfile.mkdtemp())
    with FakeModel() as model:
        root = tmp / "run"
        with Recorder.create(root) as recorder:
            answer = agent(recorder, Client(model.url))
        events = len(recorder.cassette.events)
        show("record", f"{answer}, {events} events, {model.calls} model calls")

        before = model.calls
        show("replay", attempt(root))
        show("  model calls", model.calls - before)
        show("drift, prompt changed at step 2", attempt(root, steps=DRIFTED))
        show("drift, agent stops early", attempt(root, steps=STEPS[:2]))
        with Recorder.create(tmp / "stamped") as recorder:
            agent(recorder, Client(model.url), " [2026-01-01T00:00:00Z]")
        show("drift, timestamp only", attempt(tmp / "stamped", stamp=" [2026-01-02T00:00:00Z]"))

        for step, old, new in ((1, "30 days", "90 days"), (2, "REFUND DENIED", "REFUND APPROVED")):
            copy = tmp / f"edited{step}"
            shutil.copytree(root, copy)
            label = f"edit response {step + 1}, hash unchanged: blobs edited"
            show(label, edit_blobs(copy, old, new))
            show("  replay", attempt(copy))
            doctor = subprocess.run(
                ["agentreplay", "doctor", str(copy)], capture_output=True, text=True
            )
            show("  doctor", f"rc={doctor.returncode} {doctor.stdout.splitlines()[0]}")

        before = model.calls
        forked = mutate_and_replay(
            root,
            agent_run=lambda replayer: agent(replayer, Client(model.url)),
            new_response=message("The refund window is 90 days.", 99),
            seq=1,
            target_root=tmp / "forked",
        )
        saved = Cassette.open(forked["cassette"].root)
        last = saved.resolve_response(list(saved.events)[-1])["content"][0]["text"]
        show(
            "fork, step 2 says 90 days",
            f"{forked['result']}, {model.calls - before} model calls, "
            f"divergences={forked['divergences']}",
        )
        show("  events in saved fork", len(list(saved.events)))
        show("  last response in saved fork", last)

        words = ("blame", "attrib", "cause", "shap")
        names = [n for n in dir(agentreplay) if any(w in n.lower() for w in words)]
        show("top-level names that suggest cause attribution", names)

        # The Anthropic SDK client, which returns typed objects rather than dicts.
        try:
            import anthropic

            with Recorder.create(tmp / "sdk") as recorder:
                sdk = recorder.wrap_anthropic(
                    anthropic.Anthropic(api_key="not-a-key", base_url=model.url, max_retries=0)
                )
                answer = refund_agent(
                    lambda messages: (
                        sdk.messages.create(
                            model="claude-sonnet-4-6", max_tokens=64, messages=messages
                        )
                        .content[0]
                        .text
                    )
                )
            show("Anthropic SDK client record", answer)
        except Exception as error:
            show("Anthropic SDK client record", f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
