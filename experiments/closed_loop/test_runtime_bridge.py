#!/usr/bin/env python3
"""端到端验证 C++ ACT 运行时接入闭环：

1. det_rt_act_bridge 常驻进程：用 tests/fixtures/act/env_seed1000 的 raw RGB+state 请求两次，
   与 PyTorch 参考导出的 expected.f32 比对（容差 1e-3），验证协议与数值一致；
2. ClosedLoopRunner(run_realtime) + ORT 后端 + 假环境：确认事件循环真的消费 C++ Runtime 输出；
3. ClosedLoopRunner(run_simulated) + ORT 后端 + 假环境：确认仿真时钟路径同样可用。

需要 numpy、已构建的 build-act-ort/det_rt_act_bridge 与 act-baseline 的 ONNX（缺任何一项打印 SKIP）。
运行：python3 test_runtime_bridge.py            # 若默认 python3 没有 numpy，用 ACT venv 的 python
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

try:
    import numpy as np
except ImportError:  # pragma: no cover - environment dependent
    print("[SKIP] numpy not installed; cannot run the runtime bridge test")
    raise SystemExit(0)

PASS = 0


def check(name: str, cond: bool) -> None:
    global PASS
    if not cond:
        print(f"[FAIL] {name}")
        raise SystemExit(1)
    print(f"[PASS] {name}")
    PASS += 1


def default_onnx_path() -> Path | None:
    env = os.environ.get("ACT_BASELINE_DIR")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env) / "export" / "act_aloha_fp32.onnx")
    candidates += [
        REPO.parent / "act-baseline" / "export" / "act_aloha_fp32.onnx",
        REPO.parent / "支撑资料" / "act-baseline" / "export" / "act_aloha_fp32.onnx",
        REPO / "act-baseline" / "export" / "act_aloha_fp32.onnx",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


class FakeEnv:
    """离线假环境：每步回同一帧真实相机图；只用于验证事件循环接线，不代表 MuJoCo 任务结果。"""

    def __init__(self, rgb: np.ndarray):
        self.rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self.state = np.zeros((1, 14), dtype=np.float32)

    def reset(self, seed=None):
        return {"observation.images.top": self.rgb, "observation.state": self.state.copy()}, {}

    def call(self, name):
        return ["AlohaTransferCube-v0"]

    def step(self, action):
        _ = np.asarray(action, dtype=np.float32)  # 保持接口形状；假环境不推进物理状态
        obs = {"observation.images.top": self.rgb, "observation.state": self.state.copy()}
        return obs, np.array([0.0], dtype=np.float32), np.array([False]), np.array([False]), {"is_success": [False]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bridge", default=str(REPO / "build-act-ort" / "det_rt_act_bridge"))
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    bridge = Path(args.bridge)
    onnx = Path(args.onnx) if args.onnx else default_onnx_path()
    if not bridge.is_file():
        print(f"[SKIP] bridge not found: {bridge}（先运行 ./build_act.sh）")
        return 0
    if onnx is None or not onnx.is_file():
        print("[SKIP] ONNX model not found（设置 ACT_BASELINE_DIR 或传 --onnx）")
        return 0

    sys.path.insert(0, str(HERE))
    import run_closed_loop as cl
    from runtime_worker import RuntimeWorker

    fixture_dir = REPO / "tests" / "fixtures" / "act"
    rgb = np.fromfile(fixture_dir / "env_seed1000.rgb", dtype=np.uint8).reshape(480, 640, 3)
    state = np.fromfile(fixture_dir / "env_seed1000.state.f32", dtype="<f4").reshape(1, 14)
    expected = np.fromfile(fixture_dir / "env_seed1000.expected.f32", dtype="<f4").reshape(100, 14)

    cmd = [str(bridge), "--backend", "ort", "--model", str(onnx), "--threads", str(args.threads)]
    worker = RuntimeWorker(cmd)
    obs = {"observation.images.top": rgb, "observation.state": state}
    chunk, infer_ms = worker.infer(obs, [])
    max_abs = float(np.max(np.abs(chunk - expected)))
    check("bridge fixture shape (100,14) float32", chunk.shape == (100, 14) and chunk.dtype == np.float32)
    check(f"bridge fixture parity max_abs={max_abs:.3e} <= 1e-3 (infer {infer_ms:.1f} ms)", max_abs <= 1e-3)
    check("bridge output finite", bool(np.isfinite(chunk).all()))
    chunk2, _ = worker.infer(obs, [])
    check("persistent bridge serves a second request identically", float(np.max(np.abs(chunk2 - chunk))) <= 1e-6)
    worker.close()

    # 事件循环接线：真实 C++ Runtime 作为 worker，假环境只提供观测格式与步进接口。
    runner = cl.ClosedLoopRunner(threads=args.threads, verbose=False, policy_backend="ort",
                                 onnx_path=onnx, bridge_path=bridge)
    runner._envs = {110: FakeEnv(rgb)}
    cfg_rt = cl.EpisodeConfig(name="ort_realtime_fake_env", mode="realtime", strategy="timestamped", seed=0,
                              episode_length=110, extra_ms=0.0, request_period=100)
    res_rt = runner.run_realtime(cfg_rt)
    check("run_realtime(ort): 110 steps executed by fake env", res_rt["steps"] == 110)
    check(f"run_realtime(ort): applied {res_rt['steps_applied']} steps from C++ chunk", res_rt["steps_applied"] > 0)
    check("run_realtime(ort): no expired chunk rejected on this run", res_rt["expired_chunks_rejected"] == 0)
    check("run_realtime(ort): tracking proxy finite", isinstance(res_rt["tracking_error_proxy_mean"], float)
          and math.isfinite(res_rt["tracking_error_proxy_mean"]))
    check(
        "run_realtime(ort): wall timestamps ordered obs_done <= send <= response",
        bool(res_rt["chunks"])
        and all(
            c["obs_done_ns"] <= c["send_ns"] <= c["response_ns"]
            for c in res_rt["chunks"]
            if c.get("response_ns") is not None
        ),
    )
    check(
        "run_realtime(ort): wall observation-age aggregate recorded separately",
        isinstance(res_rt["obs_age_wall_ms_mean"], float)
        and math.isfinite(res_rt["obs_age_wall_ms_mean"])
        and res_rt["obs_age_wall_ms_mean"] >= 0.0,
    )
    check(
        "run_realtime(ort): wall infer bound is not below reported infer",
        isinstance(res_rt["infer_wall_ms_mean"], float)
        and res_rt["infer_wall_ms_mean"] >= res_rt["infer_ms_mean"] - 0.5,
    )

    cfg_sim = cl.EpisodeConfig(name="ort_sim_fake_env", mode="simulated", strategy="timestamped", seed=0,
                               episode_length=110, extra_ms=0.0, latency_seq=[80.0], request_period=100)
    res_sim = runner.run_simulated(cfg_sim)
    check("run_simulated(ort): 80ms latency -> 96 applied steps (s=4..99)", res_sim["steps_applied"] == 96)
    check("run_simulated(ort): chunk marked expired at tick 100", res_sim["chunks_expired"] == 1)
    check("run_simulated(ort): no expired-rejected chunks", res_sim["expired_chunks_rejected"] == 0)
    runner.close()

    print(f"ALL PASS ({PASS} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
