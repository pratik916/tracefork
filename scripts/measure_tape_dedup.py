"""Measure what deduplicating tape bytes would save (backs docs/hosted-data-model.md).

Compares, per corpus: (a) one object per tape envelope, as stored today; (b) one
zstd object per unique sha256 blob; (c) one zstd stream per tape with an 8 MiB
window and long-distance matching. (b) and (c) leave out any header or manifest,
which flatters both. Generated text is seeded random words, not real traffic.

Offline and $0. Prints a markdown table and writes nothing in the repository.
Run: ``uv run python scripts/measure_tape_dedup.py``
"""

from __future__ import annotations

import random
import shutil
import tempfile
from pathlib import Path

import anthropic
import httpx2
import zstandard as zstd

from tracefork.competing_faults import build_competing_fault_tape
from tracefork.synthetic import ScriptedFakeLLM
from tracefork.tape import Tape, sha256_hex
from tracefork.transport import TraceforkTransport
from tracefork.wire import make_text_response

FIXTURES = Path(__file__).resolve().parent.parent / "experiments" / "replay_fixtures"


def _words() -> list[str]:
    rng = random.Random(0)
    letters = "abcdefghijklmnopqrstuvwxyz"
    return ["".join(rng.choices(letters, k=rng.randint(2, 9))) for _ in range(3000)]


def _generated(turns: int, seed: int) -> Tape:
    """A multi-turn agent run: every request resends the system prompt and history."""
    words = _words()
    rng = random.Random(seed)
    system = " ".join(random.Random(1).choices(words, k=1500))  # shared by every run

    def text() -> str:
        return " ".join(rng.choices(words, k=300))

    tape = Tape(agent_name="generated")
    llm = ScriptedFakeLLM([make_text_response(text()) for _ in range(turns)])
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=TraceforkTransport("record", tape, llm)),
        max_retries=0,
    )
    messages: list[anthropic.types.MessageParam] = []
    for _ in range(turns):
        messages.append({"role": "user", "content": text()})
        reply = client.messages.create(
            model="claude-sonnet-4-6", max_tokens=99, system=system, messages=messages
        )
        block = reply.content[0]
        assert isinstance(block, anthropic.types.TextBlock)
        messages.append({"role": "assistant", "content": block.text})
    return tape


def _committed_fixtures() -> list[Tape]:
    # Load a copy: opening a tape file switches it to WAL, which modifies it.
    with tempfile.TemporaryDirectory() as tmp:
        return [
            Tape.load(shutil.copy(path, tmp)) for path in sorted(FIXTURES.glob("*.tape.sqlite"))
        ]


def _row(name: str, tapes: list[Tape]) -> str:
    compress = zstd.ZstdCompressor(level=3).compress
    long_window = zstd.ZstdCompressor(
        compression_params=zstd.ZstdCompressionParameters.from_level(
            3, window_log=23, enable_ldm=True
        )
    )
    raw = envelopes = streams = 0
    blobs: dict[str, bytes] = {}
    for tape in tapes:
        envelopes += len(tape.to_bytes())
        parts = [b for pair in (*tape.exchanges, *tape.tool_exchanges) for b in pair]
        raw += sum(map(len, parts))
        blobs.update((sha256_hex(b), b) for b in parts)
        streams += len(long_window.compress(b"".join(parts)))
    per_blob = sum(len(compress(b)) for b in blobs.values())
    return (
        f"| {name} | {len(tapes)} | {raw} | {envelopes} | {per_blob} | {streams} "
        f"| {per_blob / envelopes:.3f} | {streams / envelopes:.3f} |"
    )


def main() -> None:
    print(
        "| Corpus | Tapes | Raw bytes | (a) envelopes | (b) unique blobs "
        "| (c) one stream | b/a | c/a |"
    )
    print("|---|---|---|---|---|---|---|---|")
    print(_row("committed replay fixtures", _committed_fixtures()))
    print(_row("competing-fault fixture", [build_competing_fault_tape()]))
    for turns in (5, 20, 50):
        runs = [_generated(turns, seed) for seed in range(10)]
        print(_row(f"generated, {turns} turns, shared system prompt", runs))
    print(_row("identical 20-turn rerun", [_generated(20, 1) for _ in range(10)]))


if __name__ == "__main__":
    main()
