"""Verified replay: run an agent on a recorded tape and assert bit-exactness.

`ReplayVerifier` loads a tape, runs the caller's agent function with a
`TraceforkTransport("replay", tape)`, and returns a `VerificationResult`
describing whether the replay was bit-exact. `DriftDoctor` classifies why
a divergence happened when it wasn't.

**The agent's own draws.** For a tape marked `sdk_ids_excluded` (made by
`Recorder`) that has draws, `uuid.uuid4` serves them while the agent runs. An
agent with a `nondet` parameter is called as `agent_fn(client, nondet=...)` with
the tape's `ReplayNondet` (on an unmarked tape only if the parameter is
required). `bit_exact` speaks of requests only: draws left over do not fail it.

**The replayed fingerprint** is `Tape.digest()` over the requests the agent made
(in the matcher's stored form) and the responses it was served, so it can differ
from the recorded digest while `bit_exact` is true: changed bytes a coarse matcher
accepted. (A refused extra request is a divergence even if the agent hides the
error.) It covers LLM requests and responses only. Draws and tool frames are copied from the
recording, because this verifier does not re-execute them.

Before replaying, an opt-in provenance check
(`ProvenanceMismatchError`) compares the tape's recorded `matcher_name` (see
`tape.Tape.provenance`) against the matcher this replay is actually using,
firing only when the tape carries a non-empty provenance block.

`run_fixture_corpus_check()` extends this into a replay-as-regression gate
(the `validate --check` idea, applied to plain replay): given a directory of
committed tapes + a `manifest.json` pinning each tape's agent and expected
`digest()`, it replays every fixture and asserts both bit-exact replay *and*
a digest match — so a future change that silently alters tape encoding,
request canonicalization, or a fixture agent's own behavior fails loudly.
"""

from __future__ import annotations

import enum
import importlib
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import anthropic
import httpx2

from .certificate import ReplayCertificate
from .divergence import DivergenceDiagnostic, diagnose, diagnostic_to_dict
from .errors import TraceforkError
from .matcher import IDENTITY_MATCHER, RequestMatcher, get_matcher, registered_matchers
from .nondet import DivergenceError, ReplayNondet, UuidPatch, find_divergence, replay_nondet
from .observability import instrument
from .redact import capture_redactor, safe_defaults, shows_redaction
from .tape import Tape
from .transport import TraceforkTransport

__all__ = [
    "DriftCause",
    "ProvenanceMismatchError",
    "AssumedRedactorError",
    "ASSUMED_REDACTOR_NOTE",
    "matcher_for_tape",
    "is_forensic_only",
    "verify_for_artifact",
    "DivergenceReport",
    "VerificationResult",
    "ReplayVerifier",
    "DriftDoctor",
    "verification_result_to_dict",
    "FixtureResult",
    "CorpusCheckResult",
    "run_fixture_corpus_check",
]


class DriftCause(enum.Enum):
    UNRECORDED_NONDET = "unrecorded_nondet"
    CODE_CHANGE = "code_change"
    BOUNDARY_VIOLATION = "boundary_violation"


class ProvenanceMismatchError(RuntimeError, TraceforkError):
    """Raised when a tape's recorded `provenance` (see `tape.Tape.provenance`)
    disagrees with the replay-time configuration — currently just whether the
    same `RequestMatcher` is in use. Opt-in: only fires when the tape's
    `provenance` is non-empty *and* recorded a `matcher_name`; a tape with no
    provenance (every pre-v5 tape, or a caller that never populated it) skips
    the check entirely instead of raising."""


#: `Redactor.matcher()`'s default name, as recorded in `Tape.provenance`.
_REDACTED_MATCHER_NAME = "redacted"

ASSUMED_REDACTOR_NOTE = (
    "this tape was recorded with a redactor. Its rules are never stored on a tape, so "
    "safe_defaults() was tried. If another redactor was used, pass --matcher module:fn "
    "(a function returning it) with the same environment."
)


def is_forensic_only(tape: Tape, matcher: RequestMatcher | None) -> bool:
    """True when stored content is placeholders, so matching every request cannot
    show that a prompt is unchanged and no replay of `tape` may count as a pass."""
    redactor = getattr(matcher, "redactor", None)
    return tape.content_redacted or bool(getattr(redactor, "content_redacted", False))


class AssumedRedactorError(RuntimeError, TraceforkError):
    """Replay diverged under an assumed redactor, so nothing derived from it may
    be written out: a divergence diff would show live text that the recording's
    own redactor may have hidden."""


def matcher_for_tape(
    tape: Tape, supplied: RequestMatcher | None = None
) -> tuple[RequestMatcher | None, bool]:
    """The matcher to replay or fork `tape` with, and whether it was assumed.

    A tape names its matcher (`provenance["matcher_name"]`) but never holds a
    redactor's rules. For a redacted tape with no `supplied` matcher this assumes
    `safe_defaults()`. Hashes must still match exactly, so a different redactor
    that altered a request shows up as a divergence, not a false pass.

    Raises `ProvenanceMismatchError` if `supplied` has another name, or if the
    recorded name is one only the caller can supply.
    """
    recorded = tape.provenance.get("matcher_name")
    if recorded is None:
        return supplied, False
    if supplied is not None:
        if supplied.name != recorded:
            raise ProvenanceMismatchError(
                f"tape was recorded with matcher {recorded!r} but the supplied matcher "
                f"is {supplied.name!r}"
            )
        return supplied, False
    if recorded in registered_matchers():
        return get_matcher(recorded), False
    if recorded == _REDACTED_MATCHER_NAME:
        return safe_defaults().matcher(), True
    raise ProvenanceMismatchError(
        f"tape was recorded with matcher {recorded!r}, which is not registered; "
        "supply it (--matcher module:fn on the command line)"
    )


@dataclass
class DivergenceReport:
    step_index: int
    cause_hint: str  # raw message from DivergenceError
    error: DivergenceError
    # Structured request diff (see `divergence.py`), best-effort: `None` when
    # there's no corresponding recorded exchange to diff against (e.g. the
    # live run made an unrecorded request past the end of the tape).
    diag: DivergenceDiagnostic | None = None


@dataclass
class VerificationResult:
    bit_exact: bool
    matched: int
    total: int
    fingerprints_match: bool
    recorded_fingerprint: str
    replayed_fingerprint: str
    divergence: DivergenceReport | None = None
    # Additive/opt-in: `None` unless a caller explicitly attaches a
    # `ReplayCertificate` (see `certificate.certificate_from_verification`).
    # Never set by `ReplayVerifier.verify()` itself, so every existing caller
    # of `verify()` sees byte-identical `VerificationResult` behavior.
    certificate: ReplayCertificate | None = None
    # Every request matched, but `is_forensic_only` holds: not a pass.
    forensic_only: bool = False


class _LastRequestTransport(httpx2.BaseTransport):
    """Captures the most recent live `httpx2.Request` before delegating to
    `inner`, so a `DivergenceError` raised from inside `handle_request` can
    still be paired with the request that triggered it — `TraceforkTransport`
    itself doesn't retain that request after raising it. Also logs in `served`
    what was requested and returned, for the replayed fingerprint; a refused
    request stays there with an empty response. Purely observational: every
    call is delegated unchanged, so this introduces no behavior difference in
    what is sent, returned, or raised.
    """

    def __init__(self, inner: TraceforkTransport) -> None:
        self._inner = inner
        self.last_request: httpx2.Request | None = None
        self.served: list[tuple[bytes, bytes]] = []
        #: The first request replay refused, even if the agent hid the error.
        self.refused: tuple[DivergenceError, httpx2.Request] | None = None

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        self.last_request = request
        stored = self._inner.matcher.stored_request(request)
        index = len(self.served)
        self.served.append((stored, b""))
        # `TraceforkTransport.handle_request` is typed `Any` (it can also
        # return a real `httpx.Response` — see its docstring), but this class
        # is only ever constructed here wrapping the default-flavored
        # (httpx2) transport, so the cast is accurate, not just convenient.
        try:
            response = self._inner.handle_request(request)
        except DivergenceError as exc:
            self.refused = self.refused or (exc, request)
            raise
        # Served: a later divergence (a draw) is not about this request.
        self.last_request = None
        self.served[index] = (stored, response.read())
        return cast("httpx2.Response", response)


def _takes_nondet(agent_fn: Callable[..., Any], *, marked: bool) -> bool:
    """Whether to call `agent_fn(client, nondet=...)`. An optional `nondet` is
    only filled for a tape whose draws are known to be the agent's own."""
    try:
        param = inspect.signature(agent_fn).parameters.get("nondet")
    except (TypeError, ValueError):
        return False
    if param is None or param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
        return False
    return marked or param.default is param.empty


class ReplayVerifier:
    """Replay a tape and report whether the agent reproduced it bit-exactly."""

    def __init__(
        self,
        tape: Tape,
        agent_fn: Callable[..., Any],
        *,
        api_key: str = "sk-ant-replay",
        matcher: RequestMatcher | None = None,
    ) -> None:
        self._tape = tape
        self._agent_fn = agent_fn
        self._api_key = api_key
        self._matcher = matcher

    @instrument("tracefork.replay.verify")
    def verify(self) -> VerificationResult:
        self._check_provenance()
        inner = TraceforkTransport("replay", self._tape, matcher=self._matcher)
        transport = _LastRequestTransport(inner)
        client = anthropic.Anthropic(
            api_key=self._api_key,
            http_client=httpx2.Client(transport=transport),
            max_retries=0,
        )

        divergence: DivergenceReport | None = None
        try:
            self._run_agent(client)
        except DivergenceError as e:
            divergence = DivergenceReport(
                step_index=inner._i,
                cause_hint=str(e),
                error=e,
                diag=self._diagnose(inner._i, transport.last_request),
            )
        except Exception as e:
            div = find_divergence(e)
            if div is not None:
                divergence = DivergenceReport(
                    step_index=inner._i,
                    cause_hint=str(div),
                    error=div,
                    diag=self._diagnose(inner._i, transport.last_request),
                )
            else:
                raise

        if divergence is None and transport.refused is not None:
            error, request = transport.refused
            divergence = DivergenceReport(
                step_index=inner._i,
                cause_hint=str(error),
                error=error,
                diag=self._diagnose(inner._i, request),
            )

        recorded_fp = self._tape.digest()

        replayed = Tape(
            draws=list(self._tape.draws),
            exchanges=list(transport.served),
            tool_exchanges=list(self._tape.tool_exchanges),
        )
        replayed_fp = replayed.digest()

        bit_exact = divergence is None and inner.fully_consumed()
        fingerprints_match = recorded_fp == replayed_fp

        return VerificationResult(
            bit_exact=bit_exact,
            matched=inner.matched,
            total=len(self._tape.exchanges),
            fingerprints_match=fingerprints_match,
            recorded_fingerprint=recorded_fp,
            replayed_fingerprint=replayed_fp,
            divergence=divergence,
            forensic_only=bit_exact and is_forensic_only(self._tape, self._matcher),
        )

    def _run_agent(self, client: anthropic.Anthropic) -> None:
        """Call the agent with this tape's draws available (see the module docstring)."""
        nondet: ReplayNondet = replay_nondet(self._tape.draws, self._tape.provenance)
        marked = nondet.sdk_ids_excluded
        # An unmarked or draw-less tape leaves `uuid4` real.
        patch = UuidPatch(nondet) if marked and self._tape.draws else None
        if patch is not None:
            patch.install()
        try:
            if _takes_nondet(self._agent_fn, marked=marked):
                self._agent_fn(client, nondet=nondet)
            else:
                self._agent_fn(client)
        finally:
            if patch is not None:
                patch.restore()

    def _check_provenance(self) -> None:
        """Opt-in: if `self._tape.provenance` is non-empty and recorded a
        `matcher_name` (see `Recorder`/`AsyncRecorder` in `recorder.py`),
        compare it against the matcher this verifier will actually replay
        with. A mismatch means the tape was recorded under a different
        `RequestMatcher` than is being used to replay it — a configuration
        bug that would otherwise surface only as a generic byte-diff
        divergence — so this raises the distinct `ProvenanceMismatchError`
        instead. Skipped entirely when `provenance` is empty (every pre-v5
        tape, or a caller that never populated it)."""
        recorded = self._tape.provenance
        if not recorded:
            return
        recorded_matcher = recorded.get("matcher_name")
        if recorded_matcher is None:
            return
        actual_matcher = (self._matcher or IDENTITY_MATCHER).name
        if recorded_matcher != actual_matcher:
            raise ProvenanceMismatchError(
                f"tape was recorded with matcher {recorded_matcher!r} but replay "
                f"is using {actual_matcher!r} — record and replay must use the "
                "same RequestMatcher (see matcher.py)"
            )

    def _diagnose(
        self, step_index: int, live_request: httpx2.Request | None
    ) -> DivergenceDiagnostic | None:
        """Best-effort structured diff for the divergence at `step_index`.
        `None` when there's no live request captured (the divergence came from
        a nondeterminism draw, not a request) or no corresponding recorded exchange (see
        `divergence.diagnose`)."""
        if live_request is None:
            return None
        return diagnose(self._tape, step_index, live_request, matcher=self._matcher)


def verify_for_artifact(
    tape: Tape,
    agent_fn: Callable[..., Any],
    supplied: RequestMatcher | None = None,
) -> VerificationResult:
    """`ReplayVerifier` for results that get written to a file (report, receipt,
    session board): raises `AssumedRedactorError` instead of returning a
    divergence found under an assumed redactor, or without one on a tape that
    shows redaction. The diff would hold the live request."""
    matcher, assumed = matcher_for_tape(tape, supplied)
    result = ReplayVerifier(tape, agent_fn, matcher=matcher).verify()
    if not result.bit_exact:
        if assumed:
            raise AssumedRedactorError(f"replay diverged: {ASSUMED_REDACTOR_NOTE}")
        if capture_redactor(matcher) is None and shows_redaction(tape):
            raise AssumedRedactorError(
                "replay diverged, and the tape shows redaction but was replayed without a "
                "redactor. Name it with --matcher module:fn"
            )
    return result


class DriftDoctor:
    """Classifies why a replay diverged from the tape."""

    @staticmethod
    def classify(report: DivergenceReport) -> DriftCause:
        msg = report.cause_hint.lower()
        if "unrecorded" in msg or "exhausted" in msg or "draw" in msg:
            return DriftCause.UNRECORDED_NONDET
        if "extra" in msg or "boundary" in msg:
            return DriftCause.BOUNDARY_VIOLATION
        # Default: request bytes diverged — agent code changed
        return DriftCause.CODE_CHANGE


def verification_result_to_dict(result: VerificationResult) -> dict[str, Any]:
    """JSON-safe view of a `VerificationResult` for the web report / CLI —
    the replay-report data `report.py`'s `_tape_to_data` embeds as
    `data["replay"]`. A forensic-only result is published with `bit_exact`
    false and `forensic_only` true."""
    divergence: dict[str, Any] | None = None
    if result.divergence is not None:
        cause = DriftDoctor.classify(result.divergence)
        divergence = {
            "step_index": result.divergence.step_index,
            "cause": cause.value,
            "message": result.divergence.cause_hint,
            "diag": (
                diagnostic_to_dict(result.divergence.diag)
                if result.divergence.diag is not None
                else None
            ),
        }
    data: dict[str, Any] = {
        "bit_exact": result.bit_exact and not result.forensic_only,
        "matched": result.matched,
        "total": result.total,
        "fingerprints_match": result.fingerprints_match,
        "divergence": divergence,
    }
    if result.forensic_only:
        data["forensic_only"] = True
    return data


@dataclass
class FixtureResult:
    """Outcome of replaying one fixture from a committed corpus."""

    name: str
    tape_path: str
    agent: str
    passed: bool
    reason: str  # "" when passed
    digest: str


@dataclass
class CorpusCheckResult:
    fixtures: list[FixtureResult]

    @property
    def all_passed(self) -> bool:
        """`False` for an empty corpus: replaying nothing proves nothing."""
        return bool(self.fixtures) and all(f.passed for f in self.fixtures)


def run_fixture_corpus_check(fixtures_dir: Path) -> CorpusCheckResult:
    """Replay every fixture tape named in ``fixtures_dir/manifest.json`` and
    assert both bit-exact replay and a ``digest()`` match against the
    manifest's pinned value — a replay-as-regression gate for a small,
    committed tape corpus (mirrors ``validate --check``'s regression idea).

    ``manifest.json`` is a JSON list of objects::

        [{"name": "...", "tape": "foo.tape.sqlite",
          "agent": "pkg.mod:fn", "digest": "<sha256 hex>"}, ...]

    Raises ``FileNotFoundError`` if the manifest is missing (the corpus
    directory doesn't exist or wasn't set up).
    """
    manifest_path = fixtures_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    results: list[FixtureResult] = []
    for entry in manifest:
        name = entry["name"]
        tape_file = fixtures_dir / entry["tape"]
        agent_path = entry["agent"]
        expected_digest = entry["digest"]

        tape = Tape.load(str(tape_file))
        module_path, fn_name = agent_path.rsplit(":", 1)
        agent_fn = getattr(importlib.import_module(module_path), fn_name)

        actual_digest = tape.digest()
        mismatch = ""
        try:
            matcher, _assumed = matcher_for_tape(tape)
            verification = ReplayVerifier(tape, agent_fn, matcher=matcher).verify()
        except ProvenanceMismatchError as exc:
            mismatch = str(exc)

        if mismatch:
            reason = mismatch
        elif not verification.bit_exact:
            hint = verification.divergence.cause_hint if verification.divergence else "unknown"
            reason = f"replay not bit-exact: {hint}"
        elif verification.forensic_only:
            reason = "forensic only: content was redacted, so a changed prompt cannot be detected"
        elif actual_digest != expected_digest:
            reason = f"digest mismatch: expected {expected_digest[:12]}…, got {actual_digest[:12]}…"
        else:
            reason = ""

        results.append(
            FixtureResult(
                name=name,
                tape_path=str(tape_file),
                agent=agent_path,
                passed=reason == "",
                reason=reason,
                digest=actual_digest,
            )
        )
    return CorpusCheckResult(fixtures=results)
