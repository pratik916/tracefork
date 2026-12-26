# Joint cross-tape coalition blame (two-tape prototype)

Status: a prototype (`src/tracefork/joint_blame.py`), validated on **one synthetic two-tape
fixture** (`src/tracefork/joint_validate.py`). It is not a general multi-agent engine. It
follows [`session-cross-tape-design-spike.md`](session-cross-tape-design-spike.md).

## Question it answers

A parent run delegates to a child run and then answers. Which calls, in either tape, caused the
parent's final answer to flip, including causes that only act together across the two tapes?

## Relaxed assumptions

`fork.CoalitionForkTransport` assumes one linear causal order. It is not modified; the
prototype has its own transport per run, with these differences.

| `CoalitionForkTransport` | Joint prototype |
|---|---|
| A step is a position in one list | A step is `RunRef(run_id, step_index)`, so an extra child call cannot shift the parent's steps |
| A step's predecessors are its own tape's prefix | Its own prefix, plus one declared cross-tape edge each way: the spawn task into the child, the child's result into the parent |
| Everything after the first intervention has diverged and is live | A run diverges only when its own forced response differs from the recorded one, or the value crossing the edge changed. Until then it is request-checked and replayed for $0 |

So a fault the child keeps to itself costs the parent no calls.

## Contract

- **Session.** Exactly two runs, one spawn edge with a recorded `spawn_step_index`, at least one
  parent call after the spawn, no redacted tape. Anything else is refused (`ValueError`).
- **Agents.** `parent(client, spawn)`, `spawn(task) -> str`, `child(client, task) -> str`, plus
  `nondet=` on the same rule as replay. `task` and the result are the only values allowed to
  cross. A value passed any other way shows up as a request that moved without a cause
  (`DivergenceError`) when it changes a request of an undiverged run.
- **Spawn.** Called exactly once, after the parent's recorded call number `spawn_step_index`.
- **Recording.** Record the two runs separately (a `Recorder` nested in the parent's would log
  the child's ids on the parent tape too), save both, and add the spawn edge.
- **Draws.** Each run has its own `BranchNondet`: its recorded draws until it diverges, fresh
  ones after.
- **Gate.** Before any trial, a no-intervention joint replay must match every request on both
  tapes and spawn at the recorded step.

## Attribution

The session's steps are flattened in `session_topological_order` (parent up to the spawn, the
child, the rest of the parent) and passed to the existing `BlameEngine.shapley_rank` with the
conjunction check on. A `coalition_fork` hook runs each coalition as a joint trial and returns
the parent's counterfactual tape, whose last response is graded. The walk, intervals, but-for
check, undefined-trial accounting and `BudgetGovernor` estimate are unchanged. As for a single
tape, the estimate comes from recorded usage and is not a hard cap.

## Validation

Shape: parent P0, spawn, child C0 and C1, parent P1 and P2. The tail fails the run if the final
request holds the fault marker, or both the gate and the payload marker. A scenario passes only
if the credited (`necessity`) set equals the planted set.

| Scenario | Planted | Credited |
|---|---|---|
| none | nothing | nothing |
| child only | C0, or C1 | exactly that step |
| parent only | P0, or P1 | exactly that step |
| conjunction, child then parent | C0 + P1 | both |
| conjunction, parent then child | P0 + C1 | both |
| half conjunction | C0 (gate only) | nothing |
| contained fault | C0, never reported | nothing |

The test suite also breaks the engine three ways (child result not propagated, child
interventions ignored, conjunction check off) and requires the validation to fail each time.

## Not done

- More than two runs, nested or repeated spawns, a child running concurrently with its parent.
- A live tail: `fork_joint` needs a tail transport and never calls a provider.
- Redacted tapes, `BoundaryGuard`/confinement, tool side effects (tool exchanges are ignored).
- Agents or frameworks that cannot expose `spawn`.
- A CLI command, and saving results to `causal_edges`.
- The limits of `shapley_rank` itself: one pivot, and interchangeable causes are not credited.
- Related but separate: per-step precision in `session_cost.py`, and a replay driver for
  `session_chaos.py`.
