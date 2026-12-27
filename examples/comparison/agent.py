"""The agent under test. `ask(messages) -> str` is the only thing each tool adapts."""

STEPS = (
    "Step 1: look up the order.",
    "Step 2: quote the refund policy.",
    "Step 3: decide. Answer REFUND APPROVED or REFUND DENIED.",
)
DRIFTED = (STEPS[0], "Step 2: quote the refund policy briefly.", STEPS[2])


def refund_agent(ask, stamp="", steps=STEPS):
    messages, answer = [], ""
    for prompt in steps:
        messages.append({"role": "user", "content": prompt + stamp})
        answer = ask(list(messages))
        messages.append({"role": "assistant", "content": answer})
    return answer
