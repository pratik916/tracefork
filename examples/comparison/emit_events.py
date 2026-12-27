"""Run the agent and print agent-replay `record` events (its native JSONL protocol).

agent-replay does not intercept model calls, so this producer is ours.

    --drift             change the step 2 prompt
    --tool-call         report step 2 as a `tool_call` step instead of an `llm_call`
    --resume TRACE_ID   continue a fork of step 1: step 2 answers "90 days"
"""

import json
import sys
import urllib.request

from agent import DRIFTED, STEPS, refund_agent
from fake_model import FakeModel


def emit(**event):
    print(json.dumps({"v": 1, **event}))


def main(argv):
    drift, tool_call = "--drift" in argv, "--tool-call" in argv
    resume = argv[argv.index("--resume") + 1] if "--resume" in argv else None
    trace = resume or ("drift" if drift else "base") + ("-tool" if tool_call else "")
    if not resume:
        agent_name = "refund-tool" if tool_call else "refund"
        emit(
            type="trace_start",
            trace_id=trace,
            agent_name=agent_name,
            input={"task": "refund 1042"},
        )
    step = 0

    with FakeModel() as model:

        def ask(messages):
            nonlocal step
            step += 1
            if resume and step == 1:
                return "Order 1042 was delivered 45 days ago."  # copied into the fork
            body = {"model": "claude-sonnet-4-6", "max_tokens": 64, "messages": messages}
            if resume and step == 2:
                text = "The refund window is 90 days."
            else:
                request = urllib.request.Request(
                    model.url, json.dumps(body).encode(), {"content-type": "application/json"}
                )
                text = json.load(urllib.request.urlopen(request))["content"][0]["text"]
            event = {
                "type": "step",
                "trace_id": trace,
                "step_number": step,
                "step_type": "tool_call" if tool_call and step == 2 else "llm_call",
                "name": f"ask-{step}",
                "input": {"messages": messages},
                "output": {"text": text},
                "model": body["model"],
            }
            if step > 1:
                event["caused_by_step"] = step - 1
            emit(**event)
            return text

        answer = refund_agent(ask, steps=DRIFTED if drift else STEPS)
        emit(type="trace_end", trace_id=trace, status="completed", output={"text": answer})
        print(f"model calls {model.calls}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
