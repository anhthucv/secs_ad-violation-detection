"""Load test for T26: throughput, latency, failures and GPU memory at several concurrency levels."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import percentile  # noqa: E402
from eval.run_benchmark import SYSTEMS, add_system_args, build_runner, hardware_info, load_rows, system_config  # noqa: E402


def read_gpu(index: int) -> tuple[int, int] | None:
    """`(memory used in MB, utilization %)` of the whole GPU, including other people's jobs."""
    cmd = ["nvidia-smi", f"--id={index}", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True).stdout
        used, util = out.strip().split(",")
        return int(used), int(util)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


class GpuSampler:
    def __init__(self, index: int, interval: float = 0.5) -> None:
        self.index, self.interval = index, interval
        self.samples: list[tuple[int, int]] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self.stop.is_set():
            sample = read_gpu(self.index)
            if sample is None:
                return
            self.samples.append(sample)
            self.stop.wait(self.interval)

    def __enter__(self) -> "GpuSampler":
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self.thread.join()


def run_level(runner: Any, rows: Sequence[dict[str, Any]], concurrency: int, gpu_index: int = 0) -> dict[str, Any]:
    def timed(row: dict[str, Any]) -> tuple[float, Any]:
        t0 = time.perf_counter()
        pred = runner.predict_one(row)
        return (time.perf_counter() - t0) * 1000.0, pred

    with GpuSampler(gpu_index) as gpu, ThreadPoolExecutor(concurrency) as pool:
        t0 = time.perf_counter()
        results = list(pool.map(timed, rows))
        wall_s = time.perf_counter() - t0
    ok = [(ms, p) for ms, p in results if not p.error]
    latencies = [ms for ms, _ in ok]
    return {
        "concurrency": concurrency,
        "items": len(rows),
        "error_rate": round(1 - len(ok) / len(rows), 4),
        "wall_s": round(wall_s, 2),
        "items_per_s": round(len(ok) / wall_s, 2),
        "tokens_per_s": round(sum(p.total_tokens for _, p in ok) / wall_s, 1),
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "p99_ms": percentile(latencies, 0.99),
        "gpu_peak_mb": max((m for m, _ in gpu.samples), default=None),
        "gpu_mean_util_pct": round(sum(u for _, u in gpu.samples) / len(gpu.samples), 1) if gpu.samples else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure one system under concurrent load.")
    add_system_args(ap)
    ap.add_argument("--system", choices=SYSTEMS, default="cascade", metavar="SYSTEM")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--gpu-index", type=int, default=0, help="GPU that runs vLLM, as numbered by nvidia-smi.")
    ap.add_argument("--out", type=Path, default=Path("eval/outputs/bench_system.json"))
    args = ap.parse_args(argv)

    if args.out.exists():
        raise SystemExit(f"{args.out} already exists. Use another --out.")
    rows = load_rows(args.system, args)
    runner = build_runner(args.system, args)
    for row in rows[: args.warmup]:
        runner.predict_one(row)
    idle = read_gpu(args.gpu_index)
    levels = [run_level(runner, rows, c, args.gpu_index) for c in args.concurrency]
    report = {
        "system": args.system,
        "config": system_config(args.system, args),
        **hardware_info(),
        "gpu_mb_before": idle[0] if idle else None,
        "levels": levels,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(levels, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
