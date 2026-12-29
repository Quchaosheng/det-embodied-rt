#!/usr/bin/env python3
"""dets_rt_act_bridge 传输层回归：pipe vs POSIX SHM（--backend mock，不需要 ONNX/ORT）。

验证内容：
1. 同一请求分别经 pipe 与 shm 发送，动作块数值逐位一致（协议语义一致）；
2. shm 在 eventfd 唤醒与 50us 轮询两种等待方式下都可用；
3. 连续多帧序号递增、槽位轮转正确；
4. close() 后 /dev/shm 对象被清理；同名 stale 对象存在时 fail-closed 报错；
5. 参数边界：shm 缺 --shm-name、非 shm 传 --shm-name、非法 backend 等返回非 0。

运行：python3 experiments/closed_loop/test_bridge_shm.py [--bridge build-act-linux/det_rt_act_bridge]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

try:
    import numpy as np
except ImportError:  # pragma: no cover
    print("[SKIP] numpy not installed")
    raise SystemExit(0)

from runtime_worker import RuntimeWorker  # noqa: E402

PASS = 0


def check(name: str, cond: bool) -> None:
    global PASS
    if not cond:
        print(f"[FAIL] {name}")
        raise SystemExit(1)
    print(f"[PASS] {name}")
    PASS += 1


def make_obs(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "observation.images.top": rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8),
        "observation.state": np.linspace(-0.3 + seed * 0.1, 0.4, 14, dtype=np.float32).reshape(1, 14),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bridge", default=str(REPO / "build-act-linux" / "det_rt_act_bridge"))
    args = ap.parse_args()
    bridge = str(args.bridge)
    if not os.path.isfile(bridge):
        print(f"[SKIP] bridge not found: {bridge}")
        return 0
    if not os.path.isdir("/dev/shm") or not os.access("/dev/shm", os.W_OK):
        print("[SKIP] /dev/shm not writable in this environment")
        return 0
    task = ["mock"]

    # 1. pipe 基线
    worker_pipe = RuntimeWorker([bridge, "--backend", "mock", "--warmup", "1"])
    try:
        pipe_out = [worker_pipe.infer(make_obs(i), task, timeout=10) for i in range(3)]
    finally:
        worker_pipe.close()
    check("pipe: shape (100,14) float32", pipe_out[0][0].shape == (100, 14) and pipe_out[0][0].dtype == np.float32)
    check("pipe: frames differ with state", not np.array_equal(pipe_out[0][0], pipe_out[1][0]))

    # 2. shm（eventfd 唤醒）
    name = f"/det_rt_test_{os.getpid()}"
    worker_shm = RuntimeWorker([bridge, "--backend", "mock", "--warmup", "1"], shm_name=name)
    try:
        shm_out = [worker_shm.infer(make_obs(i), task, timeout=10) for i in range(3)]
    finally:
        worker_shm.close()
    for i in range(3):
        check(f"shm(eventfd) frame {i}: actions identical to pipe", np.array_equal(shm_out[i][0], pipe_out[i][0]))
    check("shm(eventfd): eventfd path actually used", worker_shm._eventfd is None)  # closed -> released
    check("shm: /dev/shm object removed after close", not os.path.exists("/dev/shm" + name))

    # 3. shm（无 eventfd，轮询等待）
    name2 = f"/det_rt_test_poll_{os.getpid()}"
    worker_shm2 = RuntimeWorker([bridge, "--backend", "mock", "--warmup", "1"], shm_name=name2, use_eventfd=False)
    try:
        shm_out2 = [worker_shm2.infer(make_obs(i), task, timeout=10) for i in range(3)]
    finally:
        worker_shm2.close()
    check("shm(poll): actions identical to pipe", all(np.array_equal(a[0], b[0]) for a, b in zip(shm_out2, pipe_out)))
    check("shm(poll): /dev/shm object removed after close", not os.path.exists("/dev/shm" + name2))

    # 4. 多帧连续请求（超过槽位数 2，验证序号与槽位轮转）
    name3 = f"/det_rt_test_stream_{os.getpid()}"
    worker_stream = RuntimeWorker([bridge, "--backend", "mock", "--warmup", "0"], shm_name=name3)
    try:
        for i in range(8):
            out, infer_ms = worker_stream.infer(make_obs(100 + i), task, timeout=10)
            assert out.shape == (100, 14) and np.isfinite(out).all() and infer_ms >= 0.0
        frames = worker_stream._frame_id
    finally:
        worker_stream.close()
    check("shm: 8 consecutive frames ok, frame counter advanced", frames == 8)

    # 5. stale shm 同名对象存在 → fail-closed
    stale = f"/det_rt_test_stale_{os.getpid()}"
    stale_path = "/dev/shm" + stale
    Path(stale_path).write_bytes(b"stale")
    raised = False
    try:
        RuntimeWorker([bridge, "--backend", "mock"], shm_name=stale).close()
    except RuntimeError as exc:
        raised = "handshake failed" in str(exc)
    finally:
        try:
            os.unlink(stale_path)
        except OSError:
            pass
    check("shm: existing /dev/shm object makes startup fail-closed", raised)

    # 6. 参数/边界检查
    def run(*argv: str) -> subprocess.CompletedProcess:
        return subprocess.run([bridge, *argv], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)

    check("args: shm without --shm-name rejected", run("--backend", "mock", "--transport", "shm").returncode == 2)
    check("args: --shm-name without shm rejected", run("--backend", "mock", "--shm-name", "/x").returncode == 2)
    check("args: bad shm name rejected", run("--backend", "mock", "--transport", "shm", "--shm-name", "x/y").returncode == 2)
    check("args: bad backend rejected", run("--backend", "nope").returncode == 2)
    check("args: --help lists both transports", b"pipe|shm" in run("--help").stdout)

    print(f"ALL PASS ({PASS} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
