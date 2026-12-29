#!/usr/bin/env python3
"""Pipe vs POSIX SHM transport benchmark for det_rt_act_bridge.

Uses the mock backend: this measures IPC + framing + Python-side encode/decode
round trip only, NOT model inference. Each frame carries the real ACT payload
(921,600 B RGB + 14 float state -> 100x14 action block).

Run: python3 experiments/closed_loop/bench_bridge_transport.py [--frames 300]
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from runtime_worker import RuntimeWorker  # noqa: E402


def make_obs(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "observation.images.top": rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8),
        "observation.state": np.linspace(-0.3 + seed * 0.1, 0.4, 14, dtype=np.float32).reshape(1, 14),
    }


def percentile(values: list[int], q: float) -> int:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[index]


def bench(bridge: str, kind: str, frames: int, warmup: int) -> list[int]:
    name = None
    if kind != "pipe":
        name = f"/det_rt_bench_{os.getpid()}_{kind}"
    kwargs = {"use_eventfd": kind != "shm_poll"} if kind != "pipe" else {}
    worker = RuntimeWorker([bridge, "--backend", "mock", "--warmup", "0"], timeout=30.0, shm_name=name, **kwargs)
    samples: list[int] = []
    try:
        task = ["mock"]
        for index in range(frames + warmup):
            obs = make_obs(index)
            started = time.perf_counter_ns()
            actions, _infer_ms = worker.infer(obs, task, timeout=30.0)
            elapsed = time.perf_counter_ns() - started
            if index >= warmup:
                samples.append(elapsed)
            assert actions.shape == (100, 14)
    finally:
        worker.close()
    return samples


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bridge", default=str(REPO / "build-act-linux" / "det_rt_act_bridge"))
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()
    bridge = args.bridge
    if not os.path.isfile(bridge):
        print(f"[SKIP] bridge not found: {bridge}")
        return 0
    print(f"host={platform.node()} kernel={platform.release()} python={platform.python_version()} frames={args.frames} warmup={args.warmup}")
    print("payload: RGB 480x640x3 = 921600 B + state 14 x float32; mock backend (IPC only, no model inference)")
    for kind, label in (("pipe", "stdin/stdout pipe"), ("shm", "POSIX SHM + eventfd"), ("shm_poll", "POSIX SHM + 50us poll")):
        samples = bench(bridge, kind, args.frames, args.warmup)
        seconds = sum(samples) / 1e9
        print(
            f"{kind:9s} {label:22s} n={len(samples)} "
            f"mean_ms={seconds / len(samples) * 1e3:.3f} p50_ms={percentile(samples, 0.50) / 1e6:.3f} "
            f"p95_ms={percentile(samples, 0.95) / 1e6:.3f} p99_ms={percentile(samples, 0.99) / 1e6:.3f} "
            f"max_ms={max(samples) / 1e6:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
