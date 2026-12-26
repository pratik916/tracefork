#!/usr/bin/env python3
"""scripts/mutation_summary.py — offline summarizer of `mutmut
export-cicd-stats` (tracefork-bge.49).

`mutmut` (see the optional `mutation` extra + `[tool.mutmut]` in
`pyproject.toml`) mutates `transport.py`/`tape.py`/`matcher.py`/`blame.py` and
writes its counts to `mutants/mutmut-cicd-stats.json`. This script prints them
with a `killed / checked` mutation score.

Surviving mutants are informational: without `--fail-under` they exit 0. A
broken tool is not: `mutmut run` can exit 0 having tested nothing, so a
missing or malformed report, or one in which no mutant was tested, exits 1.

Offline/$0 — pure local file parsing.

    uv run python scripts/mutation_summary.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_STATS = Path("mutants/mutmut-cicd-stats.json")

#: mutmut's `total` also counts mutants it never ran; the rest add up to it.
_COUNTS = (
    "killed",
    "survived",
    "no_tests",
    "skipped",
    "suspicious",
    "timeout",
    "check_was_interrupted_by_user",
    "segfault",
)


class MutationSummaryError(RuntimeError):
    """Raised when the mutmut stats report can't be read as evidence."""


@dataclass(frozen=True)
class MutationSummary:
    """Counts from `mutmut export-cicd-stats`, plus the derived `not_checked`."""

    total: int
    killed: int
    survived: int
    no_tests: int
    skipped: int
    suspicious: int
    timeout: int
    check_was_interrupted_by_user: int
    segfault: int

    @property
    def not_checked(self) -> int:
        return self.total - sum(getattr(self, name) for name in _COUNTS)

    @property
    def tested(self) -> int:
        """Mutants a test run actually gave a verdict on."""
        return self.killed + self.survived + self.timeout + self.suspicious + self.segfault

    @property
    def score(self) -> float:
        """`killed / checked`, leaving out skipped mutants; 0.0 when none."""
        checked = self.total - self.not_checked - self.skipped
        return self.killed / checked if checked else 0.0


def summarize_mutmut_stats(path: Path) -> MutationSummary:
    """Read the stats JSON at `path`.

    Raises `MutationSummaryError` if it is missing or malformed, never
    returning an empty summary in its place.
    """
    if not path.is_file():
        raise MutationSummaryError(f"mutmut stats report not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        counts = {name: data[name] for name in ("total", *_COUNTS)}
    except (ValueError, KeyError, TypeError) as exc:
        raise MutationSummaryError(f"mutmut stats report is malformed: {path} ({exc!r})") from exc
    if not all(type(value) is int for value in counts.values()):
        raise MutationSummaryError(f"mutmut stats report is malformed: {path} (non-integer)")
    return MutationSummary(**counts)


def format_summary(summary: MutationSummary) -> str:
    """Render a `MutationSummary` as one human-readable line."""
    return (
        f"mutation summary: total={summary.total}, killed={summary.killed}, "
        f"survived={summary.survived}, no tests={summary.no_tests}, "
        f"timeout={summary.timeout}, suspicious={summary.suspicious}, "
        f"segfault={summary.segfault}, not checked={summary.not_checked}, "
        f"score={summary.score:.2%}"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code (0 or 1)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stats",
        type=Path,
        default=DEFAULT_STATS,
        help=f"path to the mutmut stats JSON (default: {DEFAULT_STATS})",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="optional mutation-score floor (0.0-1.0); exit 1 if the observed score is "
        "lower. Omitted by default, keeping surviving mutants informational.",
    )
    args = parser.parse_args(argv)

    try:
        summary = summarize_mutmut_stats(args.stats)
    except MutationSummaryError as exc:
        print(f"mutation summary: {exc}", file=sys.stderr)
        return 1

    print(format_summary(summary))

    if not summary.tested:
        print("mutation summary: FAILED (no mutant was tested)", file=sys.stderr)
        return 1

    if args.fail_under is not None and summary.score < args.fail_under:
        print(
            f"mutation summary: FAILED (score {summary.score:.2%} < "
            f"--fail-under {args.fail_under:.2%})",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
