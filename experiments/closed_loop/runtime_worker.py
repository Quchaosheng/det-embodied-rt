"""常驻 C++ ACT 运行时客户端：与 det_rt_act_bridge 的 stdin/stdout 二进制协议。

接口与 PolicyWorker 对齐（send / poll / recv / infer / close），
所以 ClosedLoopRunner 的仿真时钟路径和实时路径都可以原样消费 C++ Runtime 的输出。
协议定义见 `src/act_runtime_bridge.cpp` 文件头（小端主机）。
"""
from __future__ import annotations

import mmap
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


def encode_request_parts(obs: dict, frame_id: int, capture_ns: int):
    """校验并拆分一帧观测：返回 (88 字节请求头, 连续 uint8 RGB ndarray)。"""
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
    return header, np.ascontiguousarray(img)


def encode_request(obs: dict, frame_id: int, capture_ns: int) -> bytes:
    """把一帧仿真观测转成请求字节：raw RGB HWC uint8 + raw state float32[14]。"""
    header, img = encode_request_parts(obs, frame_id, capture_ns)
    return header + img.tobytes()


def _encode_request_legacy(obs: dict, frame_id: int, capture_ns: int) -> bytes:
    """旧实现（保留作为 encode_request 的字节级对照，测试用）。"""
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


class ShmChannel:
    """与 det_rt_act_bridge --transport shm 共享的双槽 POSIX SHM 通道。

    控制块偏移与 det-embodied-rt/include/det_rt/act_bridge_shm.hpp 一一对应（128 字节）：
      0 magic u32, 4 version u32, 8 slots u32, 12 server_pid u32,
      16 req_off u64, 24 resp_off u64, 32 req_stride u64, 40 resp_stride u64,
      48 total_bytes u64, 56 reserved u64, 64 req_seq u32, 68 resp_seq u32, 72 stop u32.
    请求槽位 = RequestHeader(88B) + RGB(921600B)；响应槽位 = ResponseHeader(40B) + payload。
    每帧只在 Python 侧做一次写入 SHM 的拷贝，bridge 直接引用 SHM 中的 RGB 指针送预处理。
    """

    SHM_MAGIC = 0x4D485344  # 'DSHM' little-endian
    SHM_VERSION = 1
    CTRL_BYTES = 128
    OFF_MAGIC = 0
    OFF_VERSION = 4
    OFF_SLOTS = 8
    OFF_REQ_OFF = 16
    OFF_RESP_OFF = 24
    OFF_REQ_STRIDE = 32
    OFF_RESP_STRIDE = 40
    OFF_TOTAL_BYTES = 48
    OFF_REQ_SEQ = 64
    OFF_RESP_SEQ = 68
    OFF_STOP = 72

    def __init__(self, name: str, eventfd: int | None = None):
        self.name = name
        self.eventfd = eventfd
        self.path = "/dev/shm/" + name.lstrip("/")
        self._fd = os.open(self.path, os.O_RDWR)
        size = os.fstat(self._fd).st_size
        self._mm = mmap.mmap(self._fd, size, access=mmap.ACCESS_WRITE)
        magic, version = struct.unpack_from("<II", self._mm, 0)
        if magic != self.SHM_MAGIC or version != self.SHM_VERSION:
            self.close(unlink=False)
            raise RuntimeError(f"bad shm control header magic={magic:#x} version={version}")
        self.slots = struct.unpack_from("<I", self._mm, self.OFF_SLOTS)[0]
        self.req_off, self.resp_off, self.req_stride, self.resp_stride = struct.unpack_from(
            "<4Q", self._mm, self.OFF_REQ_OFF
        )
        self._sent = 0

    def resp_seq(self) -> int:
        return struct.unpack_from("<I", self._mm, self.OFF_RESP_SEQ)[0]

    def request_stop(self) -> None:
        if self._mm is not None:
            struct.pack_into("<I", self._mm, self.OFF_STOP, 1)

    def send(self, header: bytes, image: np.ndarray) -> int:
        if not image.flags["C_CONTIGUOUS"]:
            image = np.ascontiguousarray(image)
        seq = self._sent + 1
        # 双槽协议：未完成请求数必须 < slots，避免覆盖服务端未消费的请求槽。
        while seq - self.resp_seq() > self.slots:
            time.sleep(0)
        slot = (seq - 1) % self.slots
        base = self.req_off + slot * self.req_stride
        self._mm[base:base + len(header)] = header
        rgb = memoryview(image).cast("B")
        start = base + REQ_HEADER.size
        self._mm[start:start + len(rgb)] = rgb
        struct.pack_into("<I", self._mm, self.OFF_REQ_SEQ, seq)
        self._sent = seq
        return seq

    def wait(self, seq: int, timeout: float) -> bool:
        deadline = time.monotonic() + max(timeout, 0.0)
        while True:
            if self.resp_seq() >= seq:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            if self.eventfd is not None:
                ready, _, _ = select.select([self.eventfd], [], [], min(remaining, 0.05))
                if ready:
                    try:
                        os.eventfd_read(self.eventfd)
                    except (BlockingIOError, OSError):
                        pass
            else:
                time.sleep(min(remaining, 0.00005))

    def read(self, seq: int):
        slot = (seq - 1) % self.slots
        base = self.resp_off + slot * self.resp_stride
        magic, status, msg_len, frame_id, steps, dof, infer_ms = RESP_HEADER.unpack_from(self._mm, base)
        if magic != RESP_MAGIC:
            return frame_id, -1, f"bad shm response magic: {magic!r}", 0.0, None
        if status != 0:
            message = (
                bytes(self._mm[base + RESP_HEADER.size:base + RESP_HEADER.size + msg_len]).decode("utf-8", errors="replace")
                if msg_len
                else "infer failed"
            )
            return frame_id, status, message, float(infer_ms), None
        if steps != STEPS or dof != DOF:
            return frame_id, -2, f"bad shm output shape: steps={steps} dof={dof}", 0.0, None
        offset = base + RESP_HEADER.size
        actions = np.frombuffer(self._mm, dtype="<f4", count=steps * dof, offset=offset).reshape(steps, dof).copy()
        return frame_id, 0, None, float(infer_ms), actions

    def close(self, *, unlink: bool = True) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if getattr(self, "_fd", None) is not None:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = None
        if unlink:
            try:
                os.unlink(self.path)
            except OSError:
                pass


class RuntimeWorker:
    """Persistent bridge process exposing the same minimal API as PolicyWorker.

    transport:
      - 默认 pipe：stdin/stdout 二进制协议（既有行为）。
      - 当 bridge_cmd 含 `--transport shm --shm-name /x`，或显式传 shm_name=... 时走双槽 POSIX SHM；
        若系统支持 os.eventfd，还会创建 eventfd 并通过 pass_fds + `--shm-eventfd <fd>` 交给 bridge，
        客户端用 select 等待唤醒，避免忙等。
    """

    def __init__(self, bridge_cmd: list[str], timeout: float = 180.0, *, shm_name: str | None = None,
                 use_eventfd: bool = True):
        cmd = list(bridge_cmd)
        transport = "pipe"
        name: str | None = None
        for i, tok in enumerate(cmd[:-1]):
            if tok == "--transport":
                transport = cmd[i + 1]
            elif tok == "--shm-name":
                name = cmd[i + 1]
        if shm_name is not None:
            transport = "shm"
            name = shm_name
        self._eventfd: int | None = None
        self._shm: ShmChannel | None = None
        self._pending_seq: int | None = None
        pass_fds: tuple[int, ...] = ()
        if transport == "shm":
            if "--transport" not in cmd:
                cmd += ["--transport", "shm"]
            if "--shm-name" not in cmd:
                name = name or f"/det_rt_act_bridge_{os.getpid()}_{abs(id(self)) & 0xFFFF:04x}"
                cmd += ["--shm-name", name]
            if use_eventfd and hasattr(os, "eventfd") and "--shm-eventfd" not in cmd:
                self._eventfd = os.eventfd(0, os.EFD_NONBLOCK)
                pass_fds = (self._eventfd,)
                cmd += ["--shm-eventfd", str(self._eventfd)]
        shm_path_name = name
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
            pass_fds=pass_fds,
        )
        self._out_fd = self.proc.stdout.fileno()
        self._in_fd = self.proc.stdin.fileno()
        self._frame_id = 0
        self._pending: int | None = None
        try:
            line = self._read_line(timeout)
            if transport == "shm":
                if not line.startswith(b"READY "):
                    text = line.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"ACT runtime bridge failed to start: {text}")
                self._shm = ShmChannel(str(shm_path_name), self._eventfd)
        except (TimeoutError, OSError, RuntimeError, ValueError) as exc:
            self._terminate()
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
        if self._shm is not None:
            try:
                header, image = encode_request_parts(
                    obs_copy, self._frame_id, time.perf_counter_ns() if capture_ns is None else int(capture_ns)
                )
                seq = self._shm.send(header, image)
            except Exception as exc:
                self._fail(f"ACT runtime bridge shm send failed: {exc}")
            self._pending = self._frame_id
            self._pending_seq = seq
            self._frame_id += 1
            return
        payload = self._encode_next(obs_copy, task, capture_ns=capture_ns)
        try:
            _write_all(self._in_fd, payload, deadline)
        except subprocess.TimeoutExpired:
            self._fail("ACT runtime bridge send timeout (bridge terminated)")
        except OSError as exc:
            self._fail(f"ACT runtime bridge send failed: {exc}")

    def poll(self, timeout: float = 0.0) -> bool:
        if self._shm is not None:
            return self._pending_seq is not None and self._shm.wait(self._pending_seq, timeout)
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
        if self._shm is not None:
            return self._recv_shm(deadline)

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

    def _recv_shm(self, deadline: float):
        assert self._shm is not None
        seq = self._pending_seq
        if seq is None:
            raise RuntimeError("ACT runtime bridge has no pending shm request")
        while self._shm.resp_seq() < seq:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("ACT runtime bridge response timeout")
            # 切片等待以便 bridge 崩溃时尽快失败（eventfd 未触发也能发现子进程退出）
            if not self._shm.wait(seq, min(remaining, 0.05)):
                self._check_alive()
        frame_id, status, message, infer_ms, actions = self._shm.read(seq)
        if frame_id != self._pending:
            self._fail(f"bridge response frame mismatch: got {frame_id}, pending {self._pending}")
        self._pending = None
        self._pending_seq = None
        if status == 0:
            return ("ok", actions, infer_ms)
        if status > 0:
            return ("error", message or "infer failed")
        self._fail(str(message))

    def infer(self, obs_copy: dict, task: list[str], timeout: float = 30.0,
              *, capture_ns: int | None = None) -> tuple[np.ndarray, float]:
        # One absolute deadline covers send + wait + header/body read; any failure kills the bridge.
        # capture_ns is the observation acquisition timestamp when the caller has it; omitting it
        # falls back to send time (the old behaviour) and must not be mistaken for a measured age.
        deadline = time.monotonic() + timeout
        try:
            if self._shm is not None:
                header, image = encode_request_parts(
                    obs_copy, self._frame_id, time.perf_counter_ns() if capture_ns is None else int(capture_ns)
                )
                self._pending = self._frame_id
                self._pending_seq = self._shm.send(header, image)
                self._frame_id += 1
            else:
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

    def _release_shm(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None
        if self._eventfd is not None:
            try:
                os.close(self._eventfd)
            except Exception:
                pass
            self._eventfd = None
        self._pending_seq = None

    def _terminate(self) -> None:
        """Kill a stuck bridge immediately (timeout path must not wait 5 s)."""
        if self._shm is not None:
            try:
                self._shm.request_stop()
            except Exception:
                pass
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
        self._release_shm()

    def close(self) -> None:
        if self._shm is not None:
            try:
                self._shm.request_stop()
            except Exception:
                pass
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
        self._release_shm()
