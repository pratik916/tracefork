"""Per-call overhead of recording, against a loopback server. Offline, $0.

    uv run python scripts/bench_production_overhead.py [--seconds 30]

Arms are interleaved round by round so that load on the machine hits all of them
alike. Latency is wall time of `messages.create`; `run_ms` is entering and leaving
the run; CPU is this process's, including background spooling and export (the
server runs in its own process). The numbers describe one machine at one moment.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import anthropic
import httpx2

from tracefork import Recorder
from tracefork.production import DirectoryExporter, ProductionSDK
from tracefork.wire import make_text_response

CALLS_PER_RUN = 10

SERVER = """
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
BODY = bytes.fromhex(sys.argv[1])
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    def log_message(self, *a): pass
    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY)
httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
print(httpd.server_port, flush=True)
httpd.serve_forever()
"""


class SlowExporter(DirectoryExporter):
    def export(self, batch) -> None:
        time.sleep(0.2)
        super().export(batch)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=30.0)
    args = parser.parse_args()
    seconds = min(args.seconds, 60.0)

    server = subprocess.Popen(
        [sys.executable, "-c", SERVER, make_text_response("ok").hex()],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert server.stdout is not None
    url = f"http://127.0.0.1:{int(server.stdout.readline())}"
    client = anthropic.Anthropic(
        api_key="sk-ant-fake", base_url=url, http_client=httpx2.Client(trust_env=False)
    )
    question = "x" * 2000

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def sdk(name: str, exporter: type[DirectoryExporter], rate: float) -> ProductionSDK:
            return ProductionSDK(root / name, exporter(root / f"{name}-out"), sample_rate=rate)

        unsampled = sdk("off", DirectoryExporter, 0.0)
        sampled = sdk("on", DirectoryExporter, 1.0)
        slow = sdk("slow", SlowExporter, 1.0)
        counter = iter(range(10**9))
        arms = {
            "raw": (lambda: contextlib.nullcontext(client), None),
            "recorder_checkpoint": (
                lambda: Recorder(client, checkpoint_path=str(root / f"{next(counter)}.ckpt")),
                None,
            ),
            "production_unsampled": (lambda: unsampled.run(client), unsampled),
            "production_sampled": (lambda: sampled.run(client), sampled),
            "production_slow_exporter": (lambda: slow.run(client), slow),
        }
        latency: dict[str, list[float]] = {a: [] for a in arms}
        run_cost: dict[str, list[float]] = {a: [] for a in arms}
        cpu: dict[str, float] = dict.fromkeys(arms, 0.0)
        names = list(arms)
        rounds, deadline = 0, time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            for name in names[rounds % len(names) :] + names[: rounds % len(names)]:
                make, owner = arms[name]
                cpu_before = time.process_time()
                started = time.perf_counter()
                context = make()
                entered = context.__enter__()
                setup = time.perf_counter() - started
                target = client if name == "raw" else entered.client
                for _ in range(CALLS_PER_RUN):
                    before = time.perf_counter()
                    target.messages.create(
                        model="claude-sonnet-4-6",
                        max_tokens=16,
                        messages=[{"role": "user", "content": question}],
                    )
                    latency[name].append((time.perf_counter() - before) * 1000)
                before = time.perf_counter()
                context.__exit__(None, None, None)
                run_cost[name].append((setup + time.perf_counter() - before) * 1000)
                if owner is not None:
                    owner.flush(20)  # charge the background work to its own arm
                cpu[name] += time.process_time() - cpu_before
            rounds += 1
        drained = all(s.shutdown(20) for s in (unsampled, sampled, slow))
        stats = {
            "production_sampled": sampled.stats(),
            "production_slow_exporter": slow.stats(),
        }
    server.terminate()
    server.wait(10)

    raw_p50 = statistics.median(latency["raw"])
    raw_p99 = percentile(latency["raw"], 0.99)
    report = {
        "machine": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "anthropic": anthropic.__version__,
        "httpx2": httpx2.__version__,
        "rounds": rounds,
        "calls_per_run": CALLS_PER_RUN,
        "drained": drained,
        "arms": {
            name: {
                "calls": len(latency[name]),
                "p50_ms": round(statistics.median(latency[name]), 3),
                "p99_ms": round(percentile(latency[name], 0.99), 3),
                "added_p50_ms": round(statistics.median(latency[name]) - raw_p50, 3),
                "added_p99_ms": round(percentile(latency[name], 0.99) - raw_p99, 3),
                "run_p50_ms": round(statistics.median(run_cost[name]), 3),
                "cpu_ms_per_call": round(cpu[name] * 1000 / len(latency[name]), 3),
            }
            for name in names
        },
        "counters": {
            name: {k: v for k, v in values.items() if v} for name, values in stats.items()
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
