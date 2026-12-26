"""Eval cases built from recorded runs: a versioned dataset, a runner, a gate.

A **dataset** is a committable directory holding ``dataset.json`` plus
``tapes/<digest>.tape``. Each case names a tape, a ``start_step``, an
oracle and a human-written expected behaviour. The format is plain data: nothing
in a dataset names code to import or run, and the agent is always supplied by
the caller.

**Running a case** re-runs the agent from the start. Exchanges
``[0:start_step)`` are served from the tape for $0 (``TraceforkTransport``'s
``new_episodes`` mode), everything from ``start_step`` on is fresh, and the last
fresh response is graded. A trial that raises, diverges inside the recorded
prefix, makes no fresh call or grades as ambiguous is *undefined*.

**Nondeterminism.** The agent gets the case tape's draws up to ``start_step``
and fresh ones after it (``nondet.BranchNondet``), as ``ReplayVerifier`` does.

**Saved tapes** are minimised: only what a run reads is written (see
``_minimise_tape``; env and file draws are never written). Prompts and responses
are kept verbatim, because prefix matching needs them, so a human has to check
them for secrets.

**Statistics.** A case passes only if all ``k`` trials succeed (an undefined
trial is not a success, here and in the comparison), and the dataset
pass rate is a proportion CI over *cases* (trials within a case are clustered,
so they are never pooled). Two reports of the same dataset are compared with a
one-sided Fisher exact test per case plus an exact sign test over cases, all in
one Benjamini-Hochberg family.

**Budget.** Priced (live) runs are estimated through ``blame.exchange_costs`` before
the first trial and the actual spend is re-checked between trials. A single
runaway trial can still overshoot the budget.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import anthropic
import httpx2

from .blame import (
    BudgetExceededError,
    CIMethod,
    Oracle,
    StringMatchOracle,
    _outcome_text,
    benjamini_hochberg,
    binom_sf_ge,
    exchange_costs,
    proportion_ci,
)
from .blame import (
    fisher_min_p as _fisher_min_p,
)
from .blame import (
    fisher_worse as _fisher_worse,
)
from .errors import TraceforkError
from .field_oracle import FieldDiffOracle
from .fork import describe_api_error, find_api_error
from .matcher import get_matcher, registered_matchers
from .nondet import (
    SDK_IDS_PROVENANCE_KEY,
    BranchNondet,
    find_divergence,
    run_with_nondet,
)
from .redact import mark_derived
from .tape import Tape, bare_url
from .transport import TraceforkTransport

__all__ = [
    "DATASET_KIND",
    "REPORT_KIND",
    "FORMAT_VERSION",
    "MIN_VALID_FRACTION",
    "EvalDatasetError",
    "EvalCase",
    "EvalDataset",
    "CaseResult",
    "EvalReport",
    "CaseComparison",
    "Comparison",
    "Gate",
    "load_dataset",
    "add_case",
    "propose_case",
    "build_oracle",
    "dataset_fingerprint",
    "estimate_cost",
    "run_dataset",
    "report_to_dict",
    "load_report",
    "check_comparable",
    "compare_reports",
    "sample_size_problem",
    "detection_warning",
    "gate",
]

DATASET_KIND = "tracefork.eval-dataset"
REPORT_KIND = "tracefork.eval-report"
FORMAT_VERSION = 1
#: A case is trustworthy when at least this fraction of its trials were valid
#: (the same default ``BlameEngine.rank`` uses).
MIN_VALID_FRACTION = 0.5

_DATASET_FILE = "dataset.json"
_CASE_KEYS = frozenset(
    {
        "id",
        "status",
        "tape",
        "tape_digest",
        "start_step",
        "expected_behavior",
        "oracle",
        "input",
        "recorded_verdict",
        "provenance",
    }
)
_PROVENANCE_KEYS = frozenset({"run_id", "method", "flip_rate", "ci_lo", "ci_hi", "q_value"})
_ORACLE_KEYS = {
    "string_match": frozenset({"type", "success_re", "failure_re"}),
    "field_diff": frozenset({"type", "success_re", "failure_re", "field_path"}),
}
_STATUSES = ("draft", "confirmed")


class EvalDatasetError(TraceforkError):
    """A dataset or eval report is malformed, unsafe or inconsistent."""


@dataclass
class EvalCase:
    id: str
    status: str
    tape_path: str
    tape_digest: str
    start_step: int
    expected_behavior: str
    oracle: dict[str, str]
    input: Any
    recorded_verdict: bool
    provenance: dict[str, Any]
    tape: Tape


@dataclass
class EvalDataset:
    path: Path
    cases: list[EvalCase]

    def confirmed(self) -> list[EvalCase]:
        return [c for c in self.cases if c.status == "confirmed"]


@dataclass
class CaseResult:
    id: str
    k: int
    successes: int
    valid: int
    undefined: int
    divergences: int
    pass_rate: float
    ci_lo: float
    ci_hi: float
    trustworthy: bool
    passed: bool
    first_error: str | None = None


@dataclass
class EvalReport:
    dataset_fingerprint: str
    k: int
    mode: str
    ci_method: str
    confidence: float
    cases: list[CaseResult]
    cases_passed: int
    n_cases: int
    pass_rate: float
    ci_lo: float
    ci_hi: float
    drafts_skipped: int = 0
    spend_usd: float = 0.0


@dataclass
class CaseComparison:
    id: str
    baseline: str
    candidate: str
    p_value: float
    q_value: float = 1.0
    in_family: bool = False
    regressed: bool = False


@dataclass
class Comparison:
    fdr_q: float
    cases: list[CaseComparison]
    worse: int
    better: int
    overall_p: float
    overall_q: float = 1.0
    overall_in_family: bool = False
    overall_regressed: bool = False
    excluded: list[str] = field(default_factory=list)

    @property
    def regressed(self) -> bool:
        return self.overall_regressed or any(c.regressed for c in self.cases)


@dataclass
class Gate:
    exit_code: int
    messages: list[str]


# ── Dataset format ──────────────────────────────────────────────────────────


def build_oracle(spec: Any) -> Oracle:
    """Build an oracle from its plain-data spec. The set of types is closed:
    a dataset file never selects an arbitrary registry entry."""
    if not isinstance(spec, dict):
        raise EvalDatasetError("oracle must be an object")
    kind = spec.get("type")
    if kind == "llm_judge":
        raise EvalDatasetError(
            "oracle type 'llm_judge' is not supported in eval datasets: judge calls are "
            "not priced by the budget check"
        )
    if not isinstance(kind, str) or kind not in _ORACLE_KEYS:
        raise EvalDatasetError(f"unknown oracle type {kind!r}; use one of {sorted(_ORACLE_KEYS)}")
    _require_keys(spec, _ORACLE_KEYS[kind], "oracle")
    if not all(isinstance(v, str) for v in spec.values()):
        raise EvalDatasetError("oracle values must be strings")
    try:
        if kind == "field_diff":
            return FieldDiffOracle(
                field_path=spec["field_path"],
                success_re=spec["success_re"],
                failure_re=spec["failure_re"],
            )
        return StringMatchOracle(success_re=spec["success_re"], failure_re=spec["failure_re"])
    except re.error as exc:
        raise EvalDatasetError(f"invalid regex in oracle: {exc}") from exc


def _require_keys(obj: dict[str, Any], keys: frozenset[str], what: str) -> None:
    unknown = sorted(set(obj) - keys)
    missing = sorted(keys - set(obj))
    if unknown or missing:
        raise EvalDatasetError(f"{what}: unknown keys {unknown}, missing keys {missing}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_fields(raw: Any) -> None:
    """Validate one case object's shape (everything that needs no tape)."""
    if not isinstance(raw, dict):
        raise EvalDatasetError("each case must be an object")
    _require_keys(raw, _CASE_KEYS, f"case {raw.get('id')!r}")
    what = f"case {raw['id']!r}"
    for key in ("id", "status", "tape", "tape_digest", "expected_behavior"):
        if not isinstance(raw[key], str):
            raise EvalDatasetError(f"{what}: {key} must be a string")
    if not raw["id"]:
        raise EvalDatasetError("case id must not be empty")
    if raw["status"] not in _STATUSES:
        raise EvalDatasetError(f"{what}: status must be one of {list(_STATUSES)}")
    if raw["status"] == "confirmed" and not raw["expected_behavior"].strip():
        raise EvalDatasetError(f"{what}: a confirmed case needs a non-blank expected_behavior")
    if not _is_int(raw["start_step"]):
        raise EvalDatasetError(f"{what}: start_step must be an integer")
    if not isinstance(raw["recorded_verdict"], bool):
        raise EvalDatasetError(f"{what}: recorded_verdict must be true or false")
    provenance = raw["provenance"]
    if not isinstance(provenance, dict) or set(provenance) - _PROVENANCE_KEYS:
        raise EvalDatasetError(
            f"{what}: provenance must be an object with keys from {sorted(_PROVENANCE_KEYS)}"
        )
    build_oracle(raw["oracle"])


def _check_tape(case_id: str, tape: Tape, digest: str, start_step: int) -> None:
    if tape.digest() != digest:
        raise EvalDatasetError(f"case {case_id!r}: tape digest does not match tape_digest")
    if tape.content_redacted:
        raise EvalDatasetError(
            f"case {case_id!r}: tape is content-redacted, so its prompts and responses are "
            "placeholders that cannot be replayed or graded; record without content redaction"
        )
    n = len(tape.exchanges)
    if n == 0:
        raise EvalDatasetError(f"case {case_id!r}: tape has no exchanges")
    if not 0 <= start_step < n:
        raise EvalDatasetError(f"case {case_id!r}: start_step {start_step} out of range [0, {n})")
    matcher = tape.provenance.get("matcher_name")
    if matcher and matcher not in registered_matchers():
        raise EvalDatasetError(f"case {case_id!r}: tape needs unregistered matcher {matcher!r}")


def _load_case(root: Path, raw: Any) -> EvalCase:
    _check_fields(raw)
    case_id = raw["id"]
    relative = Path(raw["tape"])
    if relative.is_absolute():
        raise EvalDatasetError(f"case {case_id!r}: tape path must be relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise EvalDatasetError(f"case {case_id!r}: tape path leaves the dataset directory")
    if not path.is_file():
        raise EvalDatasetError(f"case {case_id!r}: tape {raw['tape']!r} is missing")
    try:
        tape = Tape.load(str(path))
    except (OSError, sqlite3.OperationalError) as exc:
        # SQLITE_ERROR is a readable file without our tables, e.g. an empty one.
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_ERROR:
            raise EvalDatasetError(f"case {case_id!r}: corrupt tape ({exc})") from exc
        # SQLite needs to create its -wal/-shm files next to the tape.
        raise EvalDatasetError(
            f"case {case_id!r}: cannot open tape {raw['tape']!r} ({exc}); "
            "check that the file and its directory are readable and writable"
        ) from exc
    except Exception as exc:
        raise EvalDatasetError(f"case {case_id!r}: corrupt tape ({exc})") from exc
    _check_tape(case_id, tape, raw["tape_digest"], raw["start_step"])
    return EvalCase(
        id=case_id,
        status=raw["status"],
        tape_path=raw["tape"],
        tape_digest=raw["tape_digest"],
        start_step=raw["start_step"],
        expected_behavior=raw["expected_behavior"],
        oracle=raw["oracle"],
        input=raw["input"],
        recorded_verdict=raw["recorded_verdict"],
        provenance=raw["provenance"],
        tape=tape,
    )


def _read_document(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvalDatasetError(f"cannot read {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise EvalDatasetError(f"{path}: expected a JSON object")
    return document


def load_dataset(directory: str | os.PathLike[str]) -> EvalDataset:
    """Load and fully validate a dataset directory, including every tape."""
    root = Path(directory).resolve()
    document = _read_document(root / _DATASET_FILE)
    _require_keys(document, frozenset({"kind", "format_version", "cases"}), "dataset")
    if document["kind"] != DATASET_KIND:
        raise EvalDatasetError(f"not an eval dataset (kind={document['kind']!r})")
    version = document["format_version"]
    if not _is_int(version) or version != FORMAT_VERSION:
        raise EvalDatasetError(f"unknown dataset format_version {version!r}")
    if not isinstance(document["cases"], list):
        raise EvalDatasetError("cases must be a list")
    cases = [_load_case(root, raw) for raw in document["cases"]]
    ids = [c.id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise EvalDatasetError(f"duplicate case ids: {duplicates}")
    return EvalDataset(path=root, cases=cases)


def _temp_path(directory: Path) -> Path:
    handle, name = tempfile.mkstemp(dir=directory, suffix=".tmp")
    os.close(handle)
    return Path(name)


def _minimise_tape(tape: Tape, start_step: int) -> Tape:
    """The part of ``tape`` that loading, running and pricing a case read:
    exchanges, response status and content type, bare request URLs (the model
    id of some providers is in the path), the matcher name, and the boundary and
    content-redaction markers. Tool exchanges and all other metadata are left
    out. Nondeterminism draws are kept, with the SDK-id marker that reads them,
    only for a case that replays a prefix (``start_step > 0``) and only if none
    holds an env value or file content, which must not reach a committed
    dataset."""
    kept = _prefix_tape(tape, len(tape.exchanges))
    kept.agent_name = ""
    kept.request_urls = [bare_url(url) for url in kept.request_urls]
    mark_derived(kept, tape)
    if (
        start_step > 0
        and tape.draws
        and not any(kind in ("env", "read_file") for kind, _ in tape.draws)
    ):
        kept.draws = list(tape.draws)
        marker = tape.provenance.get(SDK_IDS_PROVENANCE_KEY)
        if marker is not None:
            kept.provenance[SDK_IDS_PROVENANCE_KEY] = marker
    return kept


def _tape_metadata(tape: Tape) -> tuple[object, ...]:
    return (tape.request_urls, tape.response_status, tape.response_content_type, tape.provenance)


def add_case(directory: str | os.PathLike[str], case: dict[str, Any], tape: Tape) -> Path:
    """Append ``case`` (without its ``tape``/``tape_digest`` keys) to a dataset,
    creating it if absent. Only a minimised copy of ``tape`` is saved, and
    ``tape_digest`` is that copy's digest. An existing dataset is validated first and is never
    rewritten if it is invalid. Returns the ``dataset.json`` path."""
    root = Path(directory).resolve()
    target = root / _DATASET_FILE
    existing = load_dataset(root).cases if target.exists() else []
    if any(c.id == case["id"] for c in existing):
        raise EvalDatasetError(f"case id {case['id']!r} already exists in {target}")

    tape = _minimise_tape(tape, case["start_step"])
    digest = tape.digest()
    relative = f"tapes/{digest}.tape"
    entry = {**case, "tape": relative, "tape_digest": digest}
    _check_fields(entry)
    _check_tape(entry["id"], tape, digest, entry["start_step"])

    tapes = root / "tapes"
    tapes.mkdir(parents=True, exist_ok=True)
    if not tapes.resolve().is_relative_to(root):
        raise EvalDatasetError(f"{tapes} leaves the dataset directory")
    # The digest covers bodies only, so a shared file must also agree on the rest.
    shared = next((c.tape for c in existing if c.tape_path == relative), None)
    if shared is not None:
        if _tape_metadata(shared) != _tape_metadata(tape):
            raise EvalDatasetError(
                f"case {entry['id']!r}: {relative} already holds a tape with the same bodies but a "
                "different response status, content type, request URL or matcher"
            )
    else:
        temp = _temp_path(tapes)
        tape.save(str(temp))
        os.replace(temp, root / relative)

    raw_cases = _read_document(target)["cases"] if target.exists() else []
    document = {
        "kind": DATASET_KIND,
        "format_version": FORMAT_VERSION,
        "cases": [*raw_cases, entry],
    }
    temp = _temp_path(root)
    temp.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, target)
    return target


def propose_case(
    tape: Tape,
    edges: list[dict[str, Any]],
    *,
    run_id: str,
    oracle: dict[str, str],
    step: int | None = None,
    case_id: str | None = None,
    expected_behavior: str = "",
    input_value: Any = None,
) -> dict[str, Any]:
    """Draft a case from a run's persisted blame ``causal_edges`` rows.

    Never re-runs blame. The draft is always ``status: "draft"``; a human
    confirms it by editing the dataset.
    """
    blame = [e for e in edges if e["method"] == "blame"]
    if not blame:
        raise EvalDatasetError(
            f"no blame results stored for run {run_id!r}; run 'tracefork blame' first"
        )
    responsible = [e for e in blame if e["responsible"]]
    if step is None:
        if not responsible:
            raise EvalDatasetError(
                f"blame found no responsible step for run {run_id!r}; pass --step to choose one"
            )
        step = min(responsible, key=lambda e: (-e["flip_rate"], e["step_index"]))["step_index"]
    edge = next((e for e in responsible if e["step_index"] == step), None)
    provenance: dict[str, Any] = {"run_id": run_id, "method": "manual"}
    if edge is not None:
        provenance = {
            "run_id": run_id,
            "method": "blame",
            **{key: edge[key] for key in ("flip_rate", "ci_lo", "ci_hi", "q_value")},
        }

    grader = build_oracle(oracle)
    if not tape.exchanges:
        raise EvalDatasetError(f"run {run_id!r} has no exchanges")
    verdict = grader.grade(_outcome_text(tape.exchanges[-1][1]))
    if verdict is None:
        raise EvalDatasetError(
            "the oracle grades the recorded final output as ambiguous, so it cannot see the "
            "outcome; adjust --success-re/--failure-re/--field"
        )
    return {
        "id": case_id if case_id is not None else f"{run_id}-step{step}",
        "status": "draft",
        "start_step": step,
        "expected_behavior": expected_behavior,
        "oracle": oracle,
        "input": input_value,
        "recorded_verdict": verdict,
        "provenance": provenance,
    }


def dataset_fingerprint(dataset: EvalDataset) -> str:
    """sha256 over what determines a confirmed case's measurement."""
    cases = [
        {
            "id": c.id,
            "tape_digest": c.tape_digest,
            "start_step": c.start_step,
            "oracle": c.oracle,
            "input": c.input,
        }
        for c in sorted(dataset.confirmed(), key=lambda c: c.id)
    ]
    canonical = json.dumps(cases, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


# ── Running ─────────────────────────────────────────────────────────────────


def _calls_cost(tape: Tape, indices: range, *, k: int, model: str | None) -> float:
    """Price ``k`` calls of each listed exchange from its recorded usage."""
    costs = exchange_costs(tape, model)
    return k * sum(costs[i] for i in indices)


def estimate_cost(dataset: EvalDataset, *, k: int, model: str | None = None) -> float:
    """Pre-flight estimate for the fresh calls of every confirmed case."""
    return sum(
        _calls_cost(c.tape, range(c.start_step, len(c.tape.exchanges)), k=k, model=model)
        for c in dataset.confirmed()
    )


def _prefix_tape(tape: Tape, length: int) -> Tape:
    prefix = Tape(boundary=tape.boundary, agent_name=tape.agent_name)
    for i in range(length):
        request, response = tape.exchange(i)
        prefix.append_exchange(
            request,
            response,
            request_url=tape.request_urls[i] if i < len(tape.request_urls) else None,
            response_status=tape.exchange_status(i),
            response_content_type=tape.exchange_content_type(i),
        )
    return prefix


def _past_prefix(fresh: Tape, start_step: int) -> Callable[[], bool]:
    """Whether a trial has left the recorded prefix (see `nondet.BranchNondet`)."""
    return lambda: start_step == 0 or len(fresh.exchanges) > start_step


def run_dataset(
    dataset: EvalDataset,
    agent_fn: Callable[..., Any],
    transport_factory: Callable[[str, int], httpx2.BaseTransport],
    *,
    k: int,
    mode: str = "transport",
    priced: bool = False,
    budget_usd: float = 5.0,
    model: str | None = None,
    api_key: str | None = "sk-ant-eval",
    ci_method: CIMethod = CIMethod.WILSON,
    confidence: float = 0.95,
    progress: Callable[[int, int], None] | None = None,
) -> EvalReport:
    """Run every confirmed case ``k`` times.

    ``agent_fn`` is called as ``agent_fn(client)``, or ``agent_fn(client,
    input)`` for a case with a non-null ``input``, plus ``nondet=`` on the same
    rule as replay: the case tape's recorded draws up to ``start_step``, fresh
    ones after it. ``priced`` turns on the
    budget checks and raises ``BudgetExceededError``.
    """
    cases = dataset.confirmed()
    if not cases:
        raise EvalDatasetError("the dataset has no confirmed cases")
    if k < 1:
        raise ValueError("k must be >= 1")
    if priced:
        estimate = estimate_cost(dataset, k=k, model=model)
        if estimate > budget_usd:
            raise BudgetExceededError(
                f"estimated eval cost ${estimate:.4f} exceeds budget ${budget_usd:.4f}; "
                "raise --budget or lower --k"
            )

    spend = 0.0
    done = 0
    results: list[CaseResult] = []
    for case in cases:
        oracle = build_oracle(case.oracle)
        matcher_name = case.tape.provenance.get("matcher_name")
        matcher = get_matcher(matcher_name) if matcher_name else None
        successes = valid = divergences = 0
        first_error: str | None = None
        for trial in range(k):
            if priced and spend > budget_usd:
                raise BudgetExceededError(
                    f"stopped after {done} trial(s): spend ${spend:.4f} exceeds budget "
                    f"${budget_usd:.4f}"
                )
            fresh = _prefix_tape(case.tape, case.start_step)
            inner: httpx2.BaseTransport | None = None
            graded: bool | None = None
            error: str | None = None
            try:
                inner = transport_factory(case.id, trial)
                transport = TraceforkTransport("new_episodes", fresh, inner, matcher=matcher)
                client = anthropic.Anthropic(
                    api_key=api_key,
                    http_client=httpx2.Client(transport=transport),
                    max_retries=0,
                )
                extra = () if case.input is None else (json.loads(json.dumps(case.input)),)
                nondet = BranchNondet(
                    case.tape.draws,
                    case.tape.provenance,
                    diverged=_past_prefix(fresh, case.start_step),
                    lenient=True,
                )
                run_with_nondet(
                    agent_fn,
                    client,
                    *extra,
                    nondet=nondet,
                    patch_uuid=nondet.sdk_ids_excluded,
                    scoped=True,
                )
                if len(fresh.exchanges) <= case.start_step:
                    error = "the agent made no call past the recorded prefix"
                else:
                    graded = oracle.grade(_outcome_text(fresh.exchanges[-1][1]))
                    if graded is None:
                        error = "the oracle graded the output as ambiguous"
            except Exception as exc:
                diverged = find_divergence(exc)
                if diverged is not None:
                    divergences += 1
                    error = (
                        f"prefix divergence: {diverged} (start_step > 0 needs the agent to "
                        "rebuild the same prefix requests; for a prompt change use "
                        "start_step 0, e.g. 'eval propose --step 0')"
                    )
                elif (api_error := find_api_error(exc)) is not None:
                    # Saved in the report: an upstream may echo the credential back.
                    error = describe_api_error(api_error)
                else:
                    error = f"{type(exc).__name__}: {exc}"
            finally:
                if inner is not None:
                    inner.close()
            if priced:
                spend += _calls_cost(
                    fresh, range(case.start_step, len(fresh.exchanges)), k=1, model=model
                )
            if graded is not None:
                valid += 1
                successes += int(graded)
            first_error = first_error or error
            done += 1
            if progress is not None:
                progress(done, len(cases) * k)

        lo, hi = proportion_ci(successes, valid, method=ci_method, confidence=confidence)
        results.append(
            CaseResult(
                id=case.id,
                k=k,
                successes=successes,
                valid=valid,
                undefined=k - valid,
                divergences=divergences,
                pass_rate=successes / valid if valid else 0.0,
                ci_lo=lo,
                ci_hi=hi,
                trustworthy=_trustworthy(valid, k),
                passed=successes == k,
                first_error=first_error,
            )
        )

    passed = sum(r.passed for r in results)
    lo, hi = proportion_ci(passed, len(results), method=ci_method, confidence=confidence)
    return EvalReport(
        dataset_fingerprint=dataset_fingerprint(dataset),
        k=k,
        mode=mode,
        ci_method=ci_method.value,
        confidence=confidence,
        cases=results,
        cases_passed=passed,
        n_cases=len(results),
        pass_rate=passed / len(results),
        ci_lo=lo,
        ci_hi=hi,
        drafts_skipped=len(dataset.cases) - len(cases),
        spend_usd=spend,
    )


def _trustworthy(valid: int, k: int) -> bool:
    return valid > 0 and valid / k >= MIN_VALID_FRACTION


# ── Reports ─────────────────────────────────────────────────────────────────


def report_to_dict(report: EvalReport) -> dict[str, Any]:
    return {"kind": REPORT_KIND, "format_version": FORMAT_VERSION, **asdict(report)}


def load_report(path: str | os.PathLike[str]) -> EvalReport:
    """Load a report written by ``eval run --output`` for use as a baseline."""
    document = _read_document(Path(path))
    if document.get("kind") != REPORT_KIND:
        raise EvalDatasetError(f"{path}: not an eval report")
    version = document.get("format_version")
    if not _is_int(version) or version != FORMAT_VERSION:
        raise EvalDatasetError(f"{path}: unknown report format_version {version!r}")
    fields = {
        key: value
        for key, value in document.items()
        if key not in ("kind", "format_version", "gate")
    }
    try:
        fields["cases"] = [CaseResult(**c) for c in fields["cases"]]
        report = EvalReport(**fields)
    except (KeyError, TypeError) as exc:
        raise EvalDatasetError(f"{path}: malformed eval report ({exc})") from exc
    for c in report.cases:
        counts = (c.successes, c.valid, c.k)
        if not all(_is_int(n) for n in counts) or not 0 <= c.successes <= c.valid <= c.k:
            raise EvalDatasetError(f"{path}: inconsistent counts for case {c.id!r}")
        if c.k != report.k:
            raise EvalDatasetError(f"{path}: case {c.id!r} has a different k than the report")
    return report


def check_comparable(
    baseline: EvalReport, *, fingerprint: str, case_ids: list[str], k: int, mode: str
) -> None:
    """Refuse a baseline that did not measure the same thing."""
    for name, old, new in (
        ("dataset fingerprint", baseline.dataset_fingerprint, fingerprint),
        ("k", baseline.k, k),
        ("mode", baseline.mode, mode),
    ):
        if old != new:
            raise EvalDatasetError(f"baseline {name} differs ({old!r} vs {new!r})")
    if sorted(str(c.id) for c in baseline.cases) != sorted(case_ids):
        raise EvalDatasetError("baseline case ids differ from this run's")


# ── Comparison ──────────────────────────────────────────────────────────────


def compare_reports(baseline: EvalReport, candidate: EvalReport, *, fdr_q: float) -> Comparison:
    """Per-case Fisher tests and an overall sign test in one BH family.

    A test joins the family only if its smallest attainable p is ``<= fdr_q``,
    which depends on sample sizes and not on the pass/fail split. Each test counts
    successes out of ``k``, so an undefined trial counts against the version that
    had it. Cases that are untrustworthy (mostly undefined) on either side are
    excluded.
    """
    check_comparable(
        baseline,
        fingerprint=candidate.dataset_fingerprint,
        case_ids=[c.id for c in candidate.cases],
        k=candidate.k,
        mode=candidate.mode,
    )
    old = {c.id: c for c in baseline.cases}

    cases: list[CaseComparison] = []
    excluded: list[str] = []
    pvalues: list[float] = []
    worse = better = 0
    for new in candidate.cases:
        base = old[new.id]
        if not (_trustworthy(base.valid, base.k) and _trustworthy(new.valid, new.k)):
            excluded.append(new.id)
            continue
        comparison = CaseComparison(
            id=new.id,
            baseline=f"{base.successes}/{base.k}",
            candidate=f"{new.successes}/{new.k}",
            p_value=_fisher_worse(base.successes, base.k, new.successes, new.k),
            in_family=_fisher_min_p(base.k, new.k) <= fdr_q,
        )
        cases.append(comparison)
        if comparison.in_family:
            pvalues.append(comparison.p_value)
        base_passed, new_passed = base.successes == base.k, new.successes == new.k
        worse += int(base_passed and not new_passed)
        better += int(new_passed and not base_passed)

    overall_p = binom_sf_ge(worse, worse + better, 0.5)
    overall_in_family = bool(cases) and 0.5 ** len(cases) <= fdr_q
    if overall_in_family:
        pvalues.append(overall_p)
    selected, qvalues = benjamini_hochberg(pvalues, fdr_q)
    position = 0
    for comparison in cases:
        if comparison.in_family:
            comparison.q_value = qvalues[position]
            comparison.regressed = position in selected
            position += 1
    result = Comparison(
        fdr_q=fdr_q,
        cases=cases,
        worse=worse,
        better=better,
        overall_p=overall_p,
        overall_in_family=overall_in_family,
        excluded=excluded,
    )
    if overall_in_family:
        result.overall_q = qvalues[-1]
        result.overall_regressed = len(pvalues) - 1 in selected
    return result


def sample_size_problem(
    *,
    n_cases: int,
    k: int,
    baseline: EvalReport | None,
    min_pass_rate: float | None,
    fdr_q: float,
    ci_method: CIMethod = CIMethod.WILSON,
    confidence: float = 0.95,
) -> str | None:
    """Why the requested gate can never succeed at this sample size, or ``None``.

    Checked before any trial (and so before any spend).
    """
    if baseline is not None:
        per_case = _fisher_min_p(k, k) <= fdr_q
        if not per_case and 0.5**n_cases > fdr_q:
            needed_k = next((i for i in range(1, 200) if _fisher_min_p(i, i) <= fdr_q), None)
            needed_n = next((i for i in range(1, 2000) if 0.5**i <= fdr_q), None)
            return (
                f"sample too small: no regression could be significant at q={fdr_q} with "
                f"{n_cases} case(s) and k={k}; use k>={needed_k} (and re-save the baseline) "
                f"or at least {needed_n} confirmed cases"
            )
    if min_pass_rate is not None:

        def floor(n: int) -> float:
            return proportion_ci(n, n, method=ci_method, confidence=confidence)[0]

        if floor(n_cases) < min_pass_rate:
            needed = next((i for i in range(1, 2001) if floor(i) >= min_pass_rate), None)
            hint = f"needs at least {needed} cases" if needed else "needs more than 2000 cases"
            return (
                f"sample too small: even {n_cases}/{n_cases} passing cases cannot put the CI "
                f"lower bound at {min_pass_rate}; {hint}"
            )
    return None


def detection_warning(comparison: Comparison) -> str | None:
    """Warn when a regression confined to one case could not be detected."""
    size = sum(c.in_family for c in comparison.cases) + int(comparison.overall_in_family)
    base_and_candidate = [
        (int(c.baseline.split("/")[1]), int(c.candidate.split("/")[1])) for c in comparison.cases
    ]
    if not base_and_candidate:
        return None
    weakest = max(_fisher_min_p(a, b) for a, b in base_and_candidate)
    if weakest * size > comparison.fdr_q:
        return (
            f"a regression confined to one case may be undetectable at this k "
            f"(minimum p {weakest:.3g}, family of {size}, q={comparison.fdr_q})"
        )
    return None


def gate(
    report: EvalReport, comparison: Comparison | None, *, min_pass_rate: float | None = None
) -> Gate:
    """Exit code 0 (passed or report-only), 1 (failed) or 3 (inconclusive)."""
    failures: list[str] = []
    inconclusive: list[str] = []
    notes: list[str] = []
    if comparison is not None:
        if comparison.regressed:
            names = [c.id for c in comparison.cases if c.regressed]
            if comparison.overall_regressed:
                names.append("overall")
            failures.append(f"significant regression: {', '.join(names)}")
        else:
            notes.append("no significant regression detected")
    if min_pass_rate is not None:
        interval = f"[{report.ci_lo:.3f}, {report.ci_hi:.3f}]"
        if report.ci_hi < min_pass_rate:
            failures.append(f"pass-rate CI {interval} is below {min_pass_rate}")
        elif report.ci_lo < min_pass_rate:
            inconclusive.append(f"pass-rate CI {interval} straddles {min_pass_rate}")
        else:
            notes.append(f"pass-rate CI {interval} meets {min_pass_rate}")
    untrusted = {c.id for c in report.cases if not c.trustworthy}
    if comparison is not None:
        untrusted.update(comparison.excluded)
    if untrusted:
        inconclusive.append(f"too few valid trials in: {', '.join(sorted(untrusted))}")
    if comparison is None and min_pass_rate is None:
        notes.append("report only: no --baseline or --min-pass-rate, so nothing was gated")
    messages = [
        *(f"FAIL: {m}" for m in failures),
        *(f"INCONCLUSIVE: {m}" for m in inconclusive),
        *notes,
    ]
    return Gate(exit_code=1 if failures else 3 if inconclusive else 0, messages=messages)
