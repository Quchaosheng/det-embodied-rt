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


def _write_all(fd: int, data: bytes, deadline: float | None = None) -> None:
    view = memoryview(data)
    if deadline is None:
        while view:
            n = os.write(fd, view)
            view = view[n:]
        return
    # A blocking pipe write can sleep long after select() reported "writable"
    # when the payload is larger than the pipe buffer (RGB frame ~900 KiB).
    # Switch the fd to non-blocking for the duration of this deadline-bounded
    # write so a stuck bridge can never hold the caller past its deadline.
    os.set_blocking(fd, False)
    try:
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
                raise subprocess.TimeoutExpired("det_rt_act_bridge", 0)
            try:
                n = os.write(fd, view)
            except BlockingIOError:
                continue
            view = view[n:]
    finally:
        os.set_blocking(fd, True)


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
        try:
            line = self._read_line(timeout)
        except (TimeoutError, OSError) as exc:
            self.close()
            raise RuntimeError(f"ACT runtime bridge handshake failed: {exc}") from exc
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
    def send(self, obs_copy: dict, task: list[str], *, capture_ns: int | None = None,
             deadline: float | None = None) -> None:
        # capture_ns is the observation's acquisition timestamp from the caller.
        # Do not invent it from send time: that hides observation age.
        payload = self._encode_next(obs_copy, task, capture_ns=capture_ns)
        try:
            _write_all(self._in_fd, payload, deadline)
        except subprocess.TimeoutExpired:
            self._fail("ACT runtime bridge send timeout (bridge terminated)")
        except OSError as exc:
            self._fail(f"ACT runtime bridge send failed: {exc}")

    def poll(self, timeout: float = 0.0) -> bool:
        return bool(select.select([self._out_fd], [], [], timeout)[0])

    def recv(self, *, deadline: float | None = None, timeout: float = 180.0):
        """Read one response. With `deadline` (monotonic) the whole response —
        header + body — must arrive before it, otherwise the bridge is killed
        and RuntimeError is raised. Without it the legacy 180s bound applies."""
        self._check_alive()
        if deadline is None:
            try:
                return self._recv_with_timeout(timeout, None)
            except TimeoutError:
                self._fail("ACT runtime bridge response timeout (bridge terminated)")
        try:
            msg = self._recv_with_timeout(max(deadline - time.monotonic(), 0.0), deadline)
        except TimeoutError:
            self._fail("ACT runtime bridge response timeout (bridge terminated)")
        except (OSError, RuntimeError, ValueError) as exc:
            self._fail(f"ACT runtime bridge failed: {exc}")
        return msg

    def _recv_with_timeout(self, timeout: float, deadline: float | None):
        if deadline is None:
            deadline = time.monotonic() + timeout

        def step_limit(_fallback: float) -> float:
            return max(deadline - time.monotonic(), 0.0)

        header = self._read_exact(RESP_HEADER.size, step_limit(timeout))
        magic, status, msg_len, frame_id, steps, dof, infer_ms = RESP_HEADER.unpack(header)
        if magic != RESP_MAGIC:
            self._fail(f"bad bridge response magic: {magic!r}")
        if self._pending is not None and frame_id != self._pending:
            self._fail(f"bridge response frame mismatch: got {frame_id}, pending {self._pending}")
        self._pending = None
        if status != 0:
            message = self._read_exact(msg_len, step_limit(30.0)).decode("utf-8", errors="replace") if msg_len else "infer failed"
            return ("error", message)
        if steps != STEPS or dof != DOF:
            self._fail(f"bad bridge output shape: steps={steps} dof={dof}")
        raw = self._read_exact(steps * dof * 4, step_limit(30.0))
        actions = np.frombuffer(raw, dtype="<f4").reshape(steps, dof).copy()
        return ("ok", actions, float(infer_ms))

    def infer(self, obs_copy: dict, task: list[str], timeout: float = 30.0,
              *, capture_ns: int | None = None) -> tuple[np.ndarray, float]:
        # One absolute deadline covers send + wait + header/body read; any failure kills the bridge.
        # capture_ns is the observation acquisition timestamp when the caller has it; omitting it
        # falls back to send time (the old behaviour) and must not be mistaken for a measured age.
        deadline = time.monotonic() + timeout
        try:
            payload = self._encode_next(obs_copy, task, capture_ns=capture_ns)
            _write_all(self._in_fd, payload, deadline)
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.poll(remaining):
                raise TimeoutError("ACT runtime bridge inference timeout")
            self._check_alive()
            msg = self._recv_with_timeout(max(deadline - time.monotonic(), 0.0), deadline)
        except subprocess.TimeoutExpired as exc:
            self._fail(f"ACT runtime bridge send timeout: {exc}")
        except TimeoutError as exc:
            self._fail(f"{exc} (bridge terminated)")
        except (OSError, RuntimeError, ValueError) as exc:
            self._fail(f"ACT runtime bridge failed: {exc}")
        if msg[0] != "ok":
            self._fail(f"ACT runtime bridge: {msg[1]}")
        return msg[1], msg[2]

    def _encode_next(self, obs_copy: dict, task: list[str], *, capture_ns: int | None = None) -> bytes:
        frame_id = self._frame_id
        payload = encode_request(obs_copy, frame_id, time.perf_counter_ns() if capture_ns is None else int(capture_ns))
        self._frame_id += 1
        self._pending = frame_id
        return payload

    def _check_alive(self):
        if self.proc.poll() is not None:
            raise RuntimeError(f"ACT runtime bridge process exited with code {self.proc.returncode}")

    def _fail(self, message: str):
        self._terminate()
        raise RuntimeError(message)

    def abort(self, message: str) -> None:
        """Terminate the bridge and raise fail-closed; used when a caller-owned deadline expires."""
        self._fail(message)

    def _terminate(self) -> None:
        """Kill a stuck bridge immediately (timeout path must not wait 5 s)."""
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        try:
            if self.proc.stdout is not None:
                self.proc.stdout.close()
        except Exception:
            pass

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
                self.proc.wait()
        try:
            if self.proc.stdout is not None:
                self.proc.stdout.close()
        except Exception:
            pass
