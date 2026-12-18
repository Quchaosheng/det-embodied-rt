"""常驻 C++ ACT 运行时客户端：与 det_rt_act_bridge 的 stdin/stdout 二进制协议。

接口与 PolicyWorker 对齐（send / poll / recv / infer / close），
所以 ClosedLoopRunner 的仿真时钟路径和实时路径都可以原样消费 C++ Runtime 的输出。
协议定义见 `src/act_runtime_bridge.cpp` 文件头（小端主机）。
"""
from __future__ import annotations

import os
import select
import struct
import subprocess
import time

import numpy as np

REQ_HEADER = struct.Struct("<4sII4xQQ14f")
RESP_HEADER = struct.Struct("<4sII4xQIId")
REQ_MAGIC = b"DETR"
RESP_MAGIC = b"ACTR"
RGB_H, RGB_W, RGB_C = 480, 640, 3
RGB_BYTES = RGB_H * RGB_W * RGB_C
STEPS = 100
DOF = 14
assert REQ_HEADER.size == 88 and RESP_HEADER.size == 40


def encode_request(obs: dict, frame_id: int, capture_ns: int) -> bytes:
    """把一帧仿真观测转成请求字节：raw RGB HWC uint8 + raw state float32[14]。"""
    image = obs.get("observation.images.top")
    if image is None:
        image = (obs.get("pixels") or {}).get("top")
    if image is None and "pixels.top" in obs:
        image = obs["pixels.top"]
    if image is None:
        raise ValueError("observation has no 'observation.images.top' / 'pixels.top' / 'pixels.top' camera frame")
    img = np.asarray(image)
    if img.ndim == 4 and img.shape[0] == 1:
        img = img[0]
    if img.shape != (RGB_H, RGB_W, RGB_C):
        raise ValueError(f"expected RGB HWC {(RGB_H, RGB_W, RGB_C)}, got {img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"expected uint8 RGB frame, got dtype {img.dtype}")
    raw_state = obs.get("observation.state")
    if raw_state is None:
        raw_state = obs.get("agent_pos")
    if raw_state is None:
        raise ValueError("observation has no 'observation.state' / 'agent_pos' state")
    state = np.asarray(raw_state, dtype=np.float32).reshape(-1)
    if state.size != DOF:
        raise ValueError(f"expected {DOF}-dim state, got {state.size}")
    header = REQ_HEADER.pack(REQ_MAGIC, 1, 0, int(frame_id), int(capture_ns), *[float(v) for v in state])
    return header + np.ascontiguousarray(img).tobytes()


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


class RuntimeWorker:
    """Persistent bridge process exposing the same minimal API as PolicyWorker."""

    def __init__(self, bridge_cmd: list[str], timeout: float = 180.0):
        self.proc = subprocess.Popen(
            bridge_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        self._out_fd = self.proc.stdout.fileno()
        self._in_fd = self.proc.stdin.fileno()
        self._frame_id = 0
        self._pending: int | None = None
        line = self._read_line(timeout)
        text = line.decode("utf-8", errors="replace").strip()
        if not text.startswith("READY "):
            message = text
            self.close()
            raise RuntimeError(f"ACT runtime bridge failed to start: {message}")
        try:
            self.load_ms = float(text.split()[1])
        except (IndexError, ValueError):
            self.close()
            raise RuntimeError(f"bad bridge handshake: {line!r}")

    # ---- low level -----------------------------------------------------
    def _readline_raw(self, timeout: float, limit: int = 4096) -> bytes:
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while b"\n" not in buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self._out_fd], [], [], max(remaining, 0.0))[0]:
                raise TimeoutError("ACT runtime bridge handshake timeout")
            chunk = os.read(self._out_fd, 1)
            if not chunk:
                break
            buf += chunk
            if len(buf) >= limit:
                break
        return bytes(buf)

    def _read_line(self, timeout: float) -> bytes:
        return self._readline_raw(timeout)

    def _read_exact(self, size: int, timeout: float) -> bytes:
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while len(buf) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self._out_fd], [], [], max(remaining, 0.0))[0]:
                raise TimeoutError("ACT runtime bridge response timeout")
            chunk = os.read(self._out_fd, size - len(buf))
            if not chunk:
                raise RuntimeError("ACT runtime bridge closed stdout unexpectedly")
            buf += chunk
        return bytes(buf)

    # ---- PolicyWorker-compatible API ----------------------------------
    def send(self, obs_copy: dict, task: list[str], *, capture_ns: int | None = None) -> None:
        frame_id = self._frame_id
        self._frame_id += 1
        # capture_ns is the observation's acquisition timestamp from the caller.
        # Do not invent it from send time: that hides observation age.
        payload = encode_request(obs_copy, frame_id, time.perf_counter_ns() if capture_ns is None else int(capture_ns))
        _write_all(self._in_fd, payload)
        self._pending = frame_id

    def poll(self, timeout: float = 0.0) -> bool:
        return bool(select.select([self._out_fd], [], [], timeout)[0])

    def recv(self):
        header = self._read_exact(RESP_HEADER.size, timeout=180.0)
        magic, status, msg_len, frame_id, steps, dof, infer_ms = RESP_HEADER.unpack(header)
        if magic != RESP_MAGIC:
            raise RuntimeError(f"bad bridge response magic: {magic!r}")
        if self._pending is not None and frame_id != self._pending:
            raise RuntimeError(f"bridge response frame mismatch: got {frame_id}, pending {self._pending}")
        self._pending = None
        if status != 0:
            message = self._read_exact(msg_len, timeout=30.0).decode("utf-8", errors="replace") if msg_len else "infer failed"
            return ("error", message)
        if steps != STEPS or dof != DOF:
            raise RuntimeError(f"bad bridge output shape: steps={steps} dof={dof}")
        raw = self._read_exact(steps * dof * 4, timeout=30.0)
        actions = np.frombuffer(raw, dtype="<f4").reshape(steps, dof).copy()
        return ("ok", actions, float(infer_ms))

    def infer(self, obs_copy: dict, task: list[str], timeout: float = 30.0) -> tuple[np.ndarray, float]:
        self.send(obs_copy, task)
        if not self.poll(timeout):
            raise TimeoutError("ACT runtime bridge inference timeout")
        msg = self.recv()
        if msg[0] != "ok":
            raise RuntimeError(msg[1])
        return msg[1], msg[2]

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
