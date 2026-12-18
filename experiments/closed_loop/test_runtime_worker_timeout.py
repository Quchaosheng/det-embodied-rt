#!/usr/bin/env python3
"""RuntimeWorker 端到端超时与回收自检（不需要 ONNX / ORT，只需要 numpy）。

用假的 bridge 子进程验证：
1. infer(timeout=...) 是绝对期限：桥先 READY、读走请求、只回响应头再停住 → 仍在期限附近抛错；
2. 超时后子进程已被回收（不再存活），而不是留下僵尸；
3. 响应体慢于期限同样失败；
4. 正常成功路径和错误消息路径保持可用；错误消息后 bridge 进程被回收。

运行：<带 numpy 的 python> experiments/closed_loop/test_runtime_worker_timeout.py
"""
from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

try:
    import numpy as np
except ImportError:  # pragma: no cover - environment dependent
    print("[SKIP] numpy not installed; cannot run the runtime worker timeout test")
    raise SystemExit(0)

from runtime_worker import DOF, REQ_HEADER, RESP_HEADER, RESP_MAGIC, STEPS, RuntimeWorker

FAKE_BRIDGE = textwrap.dedent(
    """
    import struct, sys, time
    REQ_HEADER = struct.Struct("<4sII4xQQ14f")
    RESP_HEADER = struct.Struct("<4sII4xQIId")
    RESP_MAGIC = b"ACTR"
    mode = sys.argv[1]
    sys.stdout.write("READY 1.25\\n"); sys.stdout.flush()
    if mode == "silent_no_read":
        # 从不读 stdin：900 KiB 请求填满管道，阻塞写会永远卡住；带期限的 send 必须按时返回。
        time.sleep(60)
    # 读一帧完整请求（88 字节头 + RGB 480*640*3 + 无边 bytes）；fread 足够。
    data = sys.stdin.buffer
    head = data.read(REQ_HEADER.size)
    magic, ver, flags, frame_id, capture_ns = struct.unpack("<4sII4xQQ", head[:32])
    data.read(480 * 640 * 3)
    if mode == "hang":
        time.sleep(60)
    elif mode == "header_then_body_stall":
        sys.stdout.buffer.write(RESP_HEADER.pack(RESP_MAGIC, 0, 0, frame_id, 100, 14, 2.0))
        sys.stdout.buffer.write(bytes(64))
        sys.stdout.buffer.flush()
        time.sleep(60)
    elif mode == "slow_ok":
        time.sleep(0.3)
        sys.stdout.buffer.write(RESP_HEADER.pack(RESP_MAGIC, 0, 0, frame_id, 100, 14, 3.5))
        sys.stdout.buffer.write(struct.pack("<" + "f" * (100 * 14), *([0.5] * (100 * 14))))
        sys.stdout.buffer.flush()
        time.sleep(60)
    elif mode == "headers_only":
        sys.stdout.buffer.write(RESP_HEADER.pack(RESP_MAGIC, 0, 0, frame_id, 100, 14, 2.0))
        sys.stdout.buffer.flush()
        time.sleep(60)
    elif mode == "body_stall":
        sys.stdout.buffer.write(RESP_HEADER.pack(RESP_MAGIC, 0, 0, frame_id, 100, 14, 2.0))
        sys.stdout.buffer.write(bytes(64))  # 只回 64 字节的响应体，其余卡住
        sys.stdout.buffer.flush()
        time.sleep(60)
    elif mode == "error":
        msg = b"infer exploded"
        sys.stdout.buffer.write(RESP_HEADER.pack(RESP_MAGIC, 1, len(msg), frame_id, 0, 0, 0.0))
        sys.stdout.buffer.write(msg)
        sys.stdout.buffer.flush()
        time.sleep(60)
    elif mode == "ok":
        sys.stdout.buffer.write(RESP_HEADER.pack(RESP_MAGIC, 0, 0, frame_id, 100, 14, 3.5))
        sys.stdout.buffer.write(struct.pack("<" + "f" * (100 * 14), *([0.5] * (100 * 14))))
        sys.stdout.buffer.flush()
        time.sleep(60)
    """
).strip()

OBS = {
    "observation.images.top": np.zeros((480, 640, 3), dtype=np.uint8),
    "observation.state": np.zeros((14,), dtype=np.float32),
}


def alive(proc: subprocess.Popen) -> bool:
    """True while the child has not been reaped by the parent (Popen.poll is not set)."""
    return proc.poll() is None


def run_case(bridge: str, mode: str, timeout: float) -> tuple[float, RuntimeError | None, RuntimeWorker]:
    worker = RuntimeWorker([sys.executable, bridge, mode])
    t0 = time.monotonic()
    error = None
    try:
        worker.infer(OBS, [], timeout=timeout)
    except RuntimeError as exc:  # 超时/失败统一 fail-closed
        error = exc
    elapsed = time.monotonic() - t0
    return elapsed, error, worker


def main() -> int:
    checks = 0
    with tempfile.TemporaryDirectory(prefix="act-worker-") as tmp:
        bridge = str(Path(tmp) / "fake_bridge.py")
        Path(bridge).write_text(FAKE_BRIDGE, encoding="utf-8")

        # 1) 响应头都没来：必须在绝对期限附近失败，并且子进程已回收
        elapsed, error, worker = run_case(bridge, "headers_only", 0.6)
        assert error is not None and "timeout" in str(error).lower(), error
        assert elapsed < 1.8, elapsed
        assert not alive(worker.proc), "bridge process must be reaped after timeout"
        checks += 1
        print(f"[PASS] headers_only timeout in {elapsed:.2f}s and bridge reaped")

        # 2) 响应体卡住：不能让 body 单独再等 30s
        elapsed, error, worker = run_case(bridge, "body_stall", 0.6)
        assert error is not None and "timeout" in str(error).lower(), error
        assert elapsed < 1.8, elapsed
        assert not alive(worker.proc)
        checks += 1
        print(f"[PASS] body_stall timeout in {elapsed:.2f}s and bridge reaped")

        # 3) bridge 完全静默
        elapsed, error, worker = run_case(bridge, "hang", 0.6)
        assert error is not None and elapsed < 1.8, (error, elapsed)
        assert not alive(worker.proc)
        checks += 1
        print(f"[PASS] hang timeout in {elapsed:.2f}s and bridge reaped")

        # 4) 错误消息路径：返回错误并回收
        elapsed, error, worker = run_case(bridge, "error", 2.0)
        assert error is not None and "infer exploded" in str(error), error
        assert not alive(worker.proc)
        checks += 1
        print("[PASS] error response surfaces message and reaps bridge")

        # 5) 正常成功路径不回归
        worker = RuntimeWorker([sys.executable, bridge, "ok"])
        try:
            chunk, infer_ms = worker.infer(OBS, [], timeout=2.0)
            assert chunk.shape == (100, 14) and chunk.dtype == np.float32
            assert abs(float(chunk[0, 0]) - 0.5) < 1e-6 and abs(infer_ms - 3.5) < 1e-9
            assert worker.load_ms == 1.25
        finally:
            worker.close()
        checks += 1
        print("[PASS] ok path returns actions and infer_ms")

        # 6) 实时路径 send：bridge 从不读 stdin，900 KiB 请求超过管道容量，阻塞写会卡死；带期限必须按时失败并回收进程。
        worker = RuntimeWorker([sys.executable, bridge, "silent_no_read"])
        t0 = time.monotonic()
        try:
            worker.send(OBS, [], deadline=time.monotonic() + 0.6)
        except RuntimeError as exc:
            assert "timeout" in str(exc).lower(), exc
        else:
            raise AssertionError("send must time out when the bridge never drains stdin")
        elapsed = time.monotonic() - t0
        assert elapsed < 1.8, elapsed
        assert not alive(worker.proc), "bridge process must be reaped after send timeout"
        checks += 1
        print(f"[PASS] realtime send deadline {elapsed:.2f}s and bridge reaped")

        # 7) 实时路径 recv：头到了、体卡住；带期限必须按时失败并回收进程。
        worker = RuntimeWorker([sys.executable, bridge, "header_then_body_stall"])
        deadline = time.monotonic() + 0.6
        worker.send(OBS, [], deadline=deadline)
        assert worker.poll(0.6)
        t0 = time.monotonic()
        try:
            worker.recv(deadline=deadline)
        except RuntimeError as exc:
            assert "timeout" in str(exc).lower(), exc
        else:
            raise AssertionError("recv must time out when the response body stalls")
        elapsed = time.monotonic() - t0
        assert elapsed < 1.8, elapsed
        assert not alive(worker.proc), "bridge process must be reaped after recv timeout"
        checks += 1
        print(f"[PASS] realtime recv deadline {elapsed:.2f}s and bridge reaped")

        # 8) 未到期限的慢响应必须成功返回（不能把慢但合法的推理判成失败）。
        worker = RuntimeWorker([sys.executable, bridge, "slow_ok"])
        try:
            deadline = time.monotonic() + 2.0
            worker.send(OBS, [], deadline=deadline)
            assert worker.poll(2.0)
            msg = worker.recv(deadline=deadline)
            assert msg[0] == "ok" and msg[1].shape == (100, 14) and abs(msg[2] - 3.5) < 1e-9
        finally:
            worker.close()
        checks += 1
        print("[PASS] realtime send/recv within deadline returns actions")
    print(f"runtime worker timeout: {checks} checks PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
