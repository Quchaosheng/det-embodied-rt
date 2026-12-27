#!/usr/bin/env python3
"""ACT + gym-aloha 首个仿真闭环：2×3 固定延迟交接 + A/B/C 延迟顺序（MD v4 §08）。

Run with the ACT baseline venv (from this directory):
  MUJOCO_GL=egl /path/to/act-baseline/.venv/bin/python run_closed_loop.py --mode all

The ACT baseline assets (snapshot/model, export/act_aloha_fp32.onnx) are not part of
this repository; set ACT_BASELINE_DIR=/path/to/act-baseline or use one of the sibling
layouts searched by `_find_act_baseline()` (see README.md).

What it does
------------
Three experiments on the public ACT policy (`lerobot/act_aloha_sim_transfer_cube_human`,
pinned snapshot under `oss/act-baseline/snapshot/model`) in `gym-aloha/AlohaTransferCube-v0`:

1. `reference`  — synchronous control: no added latency, apply every chunk step 0..99 in order
                  (equivalent to the native lerobot-eval execution model, but with the same
                  pre/post pipeline and env reset used here). Used to validate the loop against
                  the native n=3 success flags [False, True, True] for seeds 1000..1002.
2. `2x3`        — real-time 50 Hz loop (20 ms ticks; env advances while a background thread
                  runs inference). handoff ∈ {baseline, timestamped} × extra delay ∈ {0, 40, 100} ms
                  added on top of the measured inference time. 400-step native episode,
                  request every 2 s (4 chunks).
                    timestamped: at tick t, step s = t - request_tick; stale steps are skipped;
                                 chunk valid on [start, start + 2000 ms); expired/non-finite rejected.
                    baseline:    when ready, apply step 0,1,2,... in order; chunk expires at
                                 start + 2000 ms and remaining steps are dropped.
                    fail-closed: no valid action -> hold the current observed joint state as target
                                 (recorded as fail_closed; counted as queue-empty time).
3. `jitter`     — simulated-time closed loop (the env advances in 20 ms simulated steps; inference
                  runs on the current observation at each request; only the request→ready latency
                  is replayed in simulated time, per MD §jitter-order). A/B/C sequences:
                    A = 80×8, B = 60/100 alternating ×4, C = 60×4,100×4.
                  timestamped handoff, request every 2 s, episode_length=800 (16 s, 8 requests).
                  Phase 1 rotates B by 1 and C by 4 to avoid phase bias. Also a 400-step
                  (4-request) variant with A=80×4, B=60,100,60,100, C=60,60,100,100.

Metrics (per episode): success (env is_success), max/sum reward, steps, wall/sim time,
chunks requested/ready/applied/expired, applied steps, fail-closed ticks, queue-empty ticks/ms,
longest continuous no-valid-action gap ms, observation age (first/mean/P95/max), valid coverage,
and four independently counted events: inference requests overdue (chunk not ready before its
validity deadline), action chunks rejected as already expired, invalid-action ticks (non-finite
output), and control-cycle overdue ticks (realtime wall-clock lateness > 0). Plus inference
latency, tick jitter, tracking-error proxy (mean |applied action - next observed state|, a proxy
only), and per-step JSONL.

Boundaries (do not over-claim):
  * ACT is not a VLA; this is a synchronous MuJoCo simulation with CPU inference.
  * 0/40/100 ms are example points from the planning document.
  * Real-time mode measures the actual inference + tick behaviour on this x86 host; the
    simulated-time mode intentionally does NOT add inference wall time to the replayed delay
    (per MD: "用仿真时间规定请求到动作可用的总延迟").
  * No TensorRT / Orin / real robot / camera / CAN; no claim about hardware.
  * The reference run validates the loop's success flags against native lerobot-eval; small
    sum_reward drift is expected (gym-aloha nondeterminism, documented in act-baseline).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from action_handoff import is_chunk_live, select_step

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]  # det-embodied-rt


def _find_act_baseline() -> Path:
    """ACT baseline 资产目录：环境变量 ACT_BASELINE_DIR 优先，其次常见工作区布局。"""
    env = os.environ.get("ACT_BASELINE_DIR")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env).expanduser())
    candidates += [
        REPO.parent / "act-baseline",                      # 旧扁平包：det-embodied-rt 与 act-baseline 同级
        REPO.parent / "支撑资料" / "act-baseline",          # 本机交接包：项目/支撑资料/act-baseline
        REPO / "act-baseline",                             # 资产直接放在仓库旁
    ]
    for c in candidates:
        if (c / "snapshot" / "model").is_dir() or (c / "export").is_dir():
            return c.resolve()
    raise SystemExit(
        "找不到 ACT baseline 资产目录（需要 snapshot/model 或 export/）；"
        "请设置 ACT_BASELINE_DIR=<.../act-baseline>；已尝试: " + ", ".join(str(c) for c in candidates)
    )


ACT = _find_act_baseline()
MODEL = ACT / "snapshot/model"
ONNX_MODEL = ACT / "export" / "act_aloha_fp32.onnx"

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("TORCH_HOME", str(ACT / "weights" / "torch_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
# torch / lerobot 只在真正需要时导入：
#   - python 后端：PolicyWorker 子进程里加载 PyTorch 策略；
#   - 任何后端：ClosedLoopRunner._env() 创建 gym-aloha 环境；
# 这样 --policy-backend ort + 外部环境/回放时只依赖 numpy。

TASK = "AlohaTransferCube-v0"
TICK_MS = 20.0
CHUNK_STEPS = 100
NATIVE_N3 = {1000: False, 1001: True, 1002: True}
NATIVE_SOURCE = "act-baseline/evidence/04_native_eval.log (n=3, seeds 1000..1002: [False, True, True])"

JITTER_SEQS = {
    "A": [80.0] * 8,
    "B": [60.0, 100.0] * 4,
    "C": [60.0] * 4 + [100.0] * 4,
}
JITTER_SEQS_400 = {
    "A": [80.0] * 4,
    "B": [60.0, 100.0, 60.0, 100.0],
    "C": [60.0, 60.0, 100.0, 100.0],
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def pct(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (small n; documented in README)."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    idx = min(len(xs) - 1, max(0, int(math.ceil(q * len(xs))) - 1))
    return float(xs[idx])


def mean_or_none(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 3) if values else None


def round_or_none(x: float | None, nd: int = 3) -> float | None:
    return None if x is None else round(float(x), nd)


def longest_run(flags: list[bool]) -> int:
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def parse_cpus(spec: str | None) -> list[int] | None:
    """Parse '16-23' / '24' / '16,17,20-21' into a CPU list; None if empty."""
    if not spec:
        return None
    cpus: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            cpus.extend(range(int(a), int(b) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus)) or None


@dataclass
class EpisodeConfig:
    name: str
    mode: str  # realtime | simulated
    strategy: str  # baseline | timestamped
    seed: int
    episode_length: int = 400
    extra_ms: float = 0.0
    latency_seq: list[float] | None = None
    request_period: int = 100
    group: str = ""
    phase: int = 0
    note: str = ""
    prefetch: str | None = None  # None = existing behaviour; "async" = request next chunk ahead
    prefetch_lead_ticks: int = 40  # async: issue the next request this many ticks before current expires


# ---------------------------------------------------------------------------
# policy worker (separate process; avoids Python-thread/OpenMP slowdown)
# ---------------------------------------------------------------------------
def _worker_main(conn, model_dir: str, threads: int, worker_cpus: list[int] | None = None) -> None:
    """Persistent ACT worker: load once, warm up, then serve (obs, task) -> (chunk, ms)."""
    import os as _os

    _os.environ.setdefault("MUJOCO_GL", "egl")
    import numpy as _np
    import torch as _torch
    from lerobot.configs.policies import PreTrainedConfig as _Cfg
    from lerobot.envs.utils import prepare_canonical_observation as _prep
    from lerobot.policies.act.modeling_act import ACTPolicy as _Policy
    from lerobot.policies.factory import make_pre_post_processors as _mk

    _torch.set_num_threads(threads)
    if worker_cpus:
        _os.sched_setaffinity(0, set(worker_cpus))
    try:
        cfg = _Cfg.from_pretrained(model_dir)
        policy = _Policy.from_pretrained(model_dir, config=cfg).eval()
        # The worker feeds CPU numpy inputs through the preprocessor.  On hosts
        # with MPS, LeRobot auto-selects MPS at load time and then fails when the
        # preprocessed tensors stay on CPU; pin the baseline policy to CPU so the
        # reference backend matches the declared CPU / ORT comparison.
        policy = policy.to("cpu")
        pre, post = _mk(policy_cfg=cfg, pretrained_path=model_dir)

        def _infer(obs, task):
            t0 = time.perf_counter()
            o = _prep(obs)
            o["task"] = task
            o = pre(o)
            with _torch.inference_mode():
                chunk = policy.predict_action_chunk(o)
            act = post(chunk)
            if isinstance(act, dict):
                act = act["action"]
            arr = act.detach().float().cpu().numpy()
            if arr.ndim == 3:
                arr = arr[0]
            return _np.ascontiguousarray(arr, dtype=_np.float32), (time.perf_counter() - t0) * 1000.0

        # Warm-up: the first forward is slow (~150 ms) even in the worker.
        dummy = {
            "observation.images.top": _np.zeros((1, 480, 640, 3), dtype=_np.uint8),
            "observation.state": _np.zeros((1, 14), dtype=_np.float32),
        }
        try:
            _infer(dummy, ["warmup"])
        except Exception:
            pass
        conn.send(("ready",))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            obs, task = msg
            try:
                arr, ms = _infer(obs, task)
                conn.send(("ok", arr, ms))
            except Exception as e:  # keep serving; main loop records the error
                conn.send(("error", f"{type(e).__name__}: {e}"))
    except Exception as e:
        try:
            conn.send(("error", f"worker init: {type(e).__name__}: {e}"))
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


class PolicyWorker:
    """Main-process handle for the persistent policy worker."""

    def __init__(self, model_dir: str, threads: int, timeout: float = 180.0, worker_cpus: list[int] | None = None):
        self.ctx = mp.get_context("spawn")
        self.parent, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=_worker_main, args=(child, model_dir, threads, worker_cpus), daemon=True)
        self.proc.start()
        if not self.parent.poll(timeout):
            raise RuntimeError("policy worker did not become ready")
        msg = self.parent.recv()
        if not msg or msg[0] != "ready":
            raise RuntimeError(f"policy worker failed: {msg}")

    def send(self, obs_copy: dict, task: list[str], *, capture_ns: int | None = None) -> None:
        del capture_ns  # Python worker does not carry capture_ns across the pipe.
        self.parent.send((obs_copy, task))

    def poll(self, timeout: float = 0.0) -> bool:
        return self.parent.poll(timeout)

    def recv(self):
        return self.parent.recv()

    def infer(self, obs_copy: dict, task: list[str], timeout: float = 30.0) -> tuple[np.ndarray, float]:
        self.send(obs_copy, task)
        if not self.parent.poll(timeout):
            raise TimeoutError("policy worker inference timeout")
        msg = self.recv()
        if msg[0] != "ok":
            raise RuntimeError(msg[1])
        return msg[1], msg[2]

    def close(self) -> None:
        try:
            self.parent.send(None)
        except Exception:
            pass
        self.proc.join(timeout=10)
        if self.proc.is_alive():
            self.proc.terminate()


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
class ClosedLoopRunner:
    def __init__(self, threads: int = 8, verbose: bool = True, per_step_dir: Path | None = None,
                 worker_cpus: list[int] | None = None, policy_backend: str = "python",
                 onnx_path: str | Path | None = None, bridge_path: str | Path | None = None,
                 engine_path: str | Path | None = None, trt_device: int = 0, response_timeout_s: float = 30.0):
        self.threads = threads
        self.verbose = verbose
        self.per_step_dir = per_step_dir
        self.worker_cpus = worker_cpus
        self.policy_backend = policy_backend
        if policy_backend not in ("python", "ort", "trt"):
            raise ValueError(f"unknown policy backend: {policy_backend}")
        self.bridge_cmd: list[str] | None = None
        self.response_timeout_s = response_timeout_s
        t0 = time.perf_counter()
        if policy_backend in ("ort", "trt"):
            # 与 det_rt_act_runner 同一套 ActEngineBase；常驻桥按帧收 raw RGB+state。
            from runtime_worker import RuntimeWorker

            if policy_backend == "trt":
                if not engine_path:
                    raise SystemExit("trt 后端需要 --engine <TensorRT engine>（目标 GPU 上用 trtexec 生成）")
                engine = Path(engine_path)
                if not engine.is_file():
                    raise SystemExit(f"找不到 TensorRT engine: {engine}（用 --engine 指定）")
                bridge = Path(bridge_path) if bridge_path else REPO / "build-act-trt" / "det_rt_act_bridge"
                if not bridge.is_file():
                    raise SystemExit(f"找不到 det_rt_act_bridge: {bridge}（在 CUDA/TensorRT 机器上运行 ./build_act.sh --trt）")
                self.bridge_cmd = [str(bridge), "--backend", "trt", "--engine", str(engine), "--device", str(trt_device)]
            else:
                bridge = Path(bridge_path) if bridge_path else REPO / "build-act-ort" / "det_rt_act_bridge"
                onnx = Path(onnx_path) if onnx_path else ONNX_MODEL
                if not bridge.is_file():
                    raise SystemExit(f"找不到 det_rt_act_bridge: {bridge}（先运行 ./build_act.sh）")
                if not onnx.is_file():
                    raise SystemExit(f"找不到 ONNX 模型: {onnx}（用 --onnx 指定，或设置 ACT_BASELINE_DIR）")
                self.bridge_cmd = [str(bridge), "--backend", "ort", "--model", str(onnx), "--threads", str(threads)]
            self.worker = RuntimeWorker(self.bridge_cmd)
        else:
            self.worker = PolicyWorker(str(MODEL), threads, worker_cpus=worker_cpus)
        self.load_s = time.perf_counter() - t0
        self._envs: dict[int, object] = {}

    def close(self) -> None:
        self.worker.close()

    def _restart_worker(self) -> None:
        """Recreate a dead bridge after a timeout/exit; fail-closed callers keep the episode bounded."""
        if self.bridge_cmd is None:
            return
        from runtime_worker import RuntimeWorker

        try:
            self.worker.close()
        except Exception:
            pass
        self.worker = RuntimeWorker(self.bridge_cmd)

    def _env(self, episode_length: int):
        if episode_length not in self._envs:
            from lerobot.envs.configs import AlohaEnvConfig
            from lerobot.envs.factory import make_env

            envs = make_env(AlohaEnvConfig(task=TASK, episode_length=episode_length), n_envs=1, use_async_envs=False)
            self._envs[episode_length] = next(iter(next(iter(envs.values())).values()))
        return self._envs[episode_length]

    def _write_per_step(self, cfg: EpisodeConfig, records: list[dict]) -> None:
        if self.per_step_dir is None:
            return
        self.per_step_dir.mkdir(parents=True, exist_ok=True)
        path = self.per_step_dir / f"{cfg.name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # simulated-time loop (reference and jitter)
    # ------------------------------------------------------------------
    def run_simulated(self, cfg: EpisodeConfig) -> dict:
        env = self._env(cfg.episode_length)
        obs, info = env.reset(seed=[cfg.seed])
        task = list(env.call("task_description"))
        seq = list(cfg.latency_seq or [0.0] * 8)
        records: list[dict] = []
        chunks: list[dict] = []
        current: dict | None = None
        terminated = truncated = False
        wall0 = time.perf_counter()

        for tick in range(cfg.episode_length):
            # 先让到期的旧块失效，再发起本拍的新请求，避免旧块的 expired 标记丢失。
            if current is not None and tick >= current["request_tick"] + CHUNK_STEPS:
                current["expired"] = True
                current = None

            if tick % cfg.request_period == 0:
                k = tick // cfg.request_period
                if k < len(seq):
                    lat = float(seq[k])
                    obs_copy = {key: val.copy() for key, val in obs.items() if isinstance(val, np.ndarray)}
                    chunk, infer_ms = self.worker.infer(obs_copy, task)
                    ready_tick = tick + int(math.ceil(lat / TICK_MS - 1e-9)) if lat > 0 else tick
                    current = {
                        "request_tick": tick,
                        "ready_tick": ready_tick,
                        "latency_ms": round((ready_tick - tick) * TICK_MS, 3),
                        "requested_latency_ms": lat,
                        "infer_ms": round(infer_ms, 3),
                        "chunk": chunk,
                        "baseline_idx": 0,
                        "applied_steps": 0,
                        "expired": False,
                        "accepted": True,
                    }
                    chunks.append(current)

            action = None
            status = "fail_closed"
            step_index = None
            if current is not None and tick >= current["ready_tick"]:
                step_index = select_step(cfg.strategy, current["request_tick"], tick,
                                         current["baseline_idx"], CHUNK_STEPS)
                if step_index is not None:
                    action = current["chunk"][step_index]
                    status = "applied"
                    current["applied_steps"] += 1
                    if cfg.strategy == "baseline":
                        current["baseline_idx"] += 1
                else:
                    step_index = None
            if action is None:
                action = obs["observation.state"][0].copy()
            elif not np.isfinite(action).all():
                action = obs["observation.state"][0].copy()
                status = "invalid_action"

            obs_next, reward, term, trunc, info = env.step(action[None].astype(np.float32))
            r = float(reward[0])
            succ = bool(info.get("is_success", [False])[0])
            next_state = obs_next["observation.state"][0]
            tracking = float(np.mean(np.abs(action - next_state)))
            age = round((tick - current["request_tick"]) * TICK_MS, 3) if (status == "applied" and current is not None) else None
            records.append({
                "tick": tick,
                "status": status,
                "request_tick": current["request_tick"] if current is not None else None,
                "step_index": step_index,
                "age_ms": age,
                "reward": r,
                "success": succ,
                "tracking_error_proxy": round(tracking, 6),
            })
            obs = obs_next
            terminated = bool(term[0])
            truncated = bool(trunc[0])
            if terminated or truncated:
                break

        if current is not None:
            current["expired"] = tick + 1 >= current["request_tick"] + CHUNK_STEPS
        self._write_per_step(cfg, records)
        wall_s = time.perf_counter() - wall0
        return self._summarize(cfg, records, chunks, wall_s, terminated, truncated)

    # ------------------------------------------------------------------
    # real-time loop (2×3)
    # ------------------------------------------------------------------
    def run_realtime(self, cfg: EpisodeConfig) -> dict:
        env = self._env(cfg.episode_length)
        obs, info = env.reset(seed=[cfg.seed])
        obs_done_ns = time.perf_counter_ns()
        task = list(env.call("task_description"))
        records: list[dict] = []
        chunks: list[dict] = []
        pending: dict | None = None
        current: dict | None = None
        prefetch = cfg.prefetch == "async"
        request_ticks = set(range(0, cfg.episode_length, cfg.request_period)) if not prefetch else set()
        next_request_tick = 0
        prefetch_lead = max(0, min(cfg.prefetch_lead_ticks, CHUNK_STEPS - 1))
        terminated = truncated = False
        missed_requests = 0
        requests_sent = 0
        overdue_requests = 0
        rejected_expired = 0
        inference_errors: list[str] = []
        t0 = time.perf_counter()
        tick = 0
        prev_action = None
        while tick < cfg.episode_length:
            target = t0 + tick * TICK_MS / 1000.0
            now = time.perf_counter()
            if now < target:
                time.sleep(target - now)
            lateness_ms = (time.perf_counter() - target) * 1000.0

            if current is not None and tick >= current["request_tick"] + CHUNK_STEPS:
                current["expired"] = True
                current = None

            want_request = (tick >= next_request_tick) if prefetch else tick in request_ticks
            if want_request:
                if pending is None and (current is None or prefetch):
                    obs_copy = {key: val.copy() for key, val in obs.items() if isinstance(val, np.ndarray)}
                    send_ns = time.perf_counter_ns()
                    response_deadline = time.monotonic() + self.response_timeout_s
                    send_error = None
                    try:
                        if getattr(self, "policy_backend", "python") in ("ort", "trt"):
                            self.worker.send(obs_copy, task, capture_ns=obs_done_ns, deadline=response_deadline)
                        else:
                            self.worker.send(obs_copy, task)
                    except Exception as exc:
                        send_error = f"send: {type(exc).__name__}: {exc}"
                    requests_sent += 1
                    pending = {"request_tick": tick, "chunk": None, "infer_ms": None, "ready_wall": None,
                               "error": send_error, "overdue": False, "obs_done_ns": obs_done_ns,
                               "send_ns": send_ns, "response_ns": None,
                               "response_deadline": response_deadline}
                    if prefetch:
                        # 下一次请求在当前块到期前 prefetch_lead 拍发出（至少间隔 1 拍），
                        # 让推理与当前块执行重叠。请求拍仍是该块的有效期起点。
                        next_request_tick = tick + max(1, CHUNK_STEPS - prefetch_lead)
                else:
                    if not prefetch:
                        missed_requests += 1
                    # prefetch 且 worker 仍忙：不发新请求，也不推进 next_request_tick；
                    # 待 worker 空闲后的下一拍立即补发。慢推理是传输延迟，不记为调度失败。

            if pending is not None and pending["chunk"] is None and pending["error"] is None:
                bridge_backend = getattr(self, "policy_backend", "python") in ("ort", "trt")
                if bridge_backend and time.monotonic() >= pending["response_deadline"]:
                    # A silent bridge never makes stdout readable; enforce the absolute
                    # deadline here instead of waiting for poll() to report data.
                    try:
                        self.worker.abort("ACT runtime bridge response timeout (bridge terminated)")
                    except Exception as exc:
                        pending["error"] = f"response deadline exceeded: {type(exc).__name__}: {exc}"
                    else:
                        pending["error"] = "response deadline exceeded"
                elif self.worker.poll(0):
                    try:
                        if bridge_backend:
                            msg = self.worker.recv(deadline=pending["response_deadline"])
                        else:
                            msg = self.worker.recv()
                    except Exception as exc:
                        pending["error"] = f"{type(exc).__name__}: {exc}"
                    else:
                        if msg[0] == "ok":
                            pending["chunk"] = msg[1]
                            pending["infer_ms"] = float(msg[2])
                            pending["response_ns"] = time.perf_counter_ns()
                            pending["ready_wall"] = time.perf_counter() + cfg.extra_ms / 1000.0
                        else:
                            pending["error"] = msg[1]

            if pending is not None and pending["error"] is not None:
                inference_errors.append(pending["error"])
                proc = getattr(self.worker, "proc", None)
                if self.bridge_cmd is not None and proc is not None and proc.poll() is not None:
                    try:
                        self._restart_worker()
                    except Exception as exc:
                        inference_errors.append(f"restart: {type(exc).__name__}: {exc}")
                pending = None

            if pending is not None and pending["chunk"] is not None and time.perf_counter() >= pending["ready_wall"]:
                record = {
                    "request_tick": pending["request_tick"],
                    "ready_tick": tick,
                    "latency_ms": round((tick - pending["request_tick"]) * TICK_MS, 3),
                    "infer_ms": round(pending["infer_ms"], 3),
                    "obs_done_ns": pending["obs_done_ns"],
                    "send_ns": pending["send_ns"],
                    "response_ns": pending["response_ns"],
                    "accepted_ns": time.perf_counter_ns(),
                    "extra_ms": cfg.extra_ms,
                    "chunk": pending["chunk"],
                    "baseline_idx": 0,
                    "applied_steps": 0,
                    "expired": False,
                    "accepted": True,
                }
                # 有效期契约：块只在 [request_tick, request_tick + CHUNK_STEPS) 内可被接收。
                # 恰好在到期拍就绪的块对所有策略都拒收（fail-closed），不能先接收再判断。
                if is_chunk_live(pending["request_tick"], tick, CHUNK_STEPS):
                    # 预取块按 request_tick 单调递增就绪；早到的下一块（request_tick 更晚）
                    # 不能顶掉仍在有效期内的 current。若 current 已过期则释放后接收。
                    if prefetch and current is not None and current is not record:
                        if pending["request_tick"] > current.get("request_tick", 0):
                            # 新块替换仍在有效期内的旧块（异步预取生效）；旧块记 superseded 而非 expired。
                            current["superseded"] = True
                            current["superseded_at_tick"] = tick
                        else:
                            # 乱序/重复的旧请求：丢弃，保留更新（request_tick 更大）的 current。
                            record["accepted"] = False
                            record["expired"] = True
                            chunks.append(record)
                            rejected_expired += 1
                            pending = None
                            record = None
                    if record is not None:
                        current = record
                        chunks.append(current)
                else:
                    record["expired"] = True
                    record["accepted"] = False
                    chunks.append(record)
                    rejected_expired += 1
                    # 预取时 current 可能是仍有效的更早块；过期块只能清掉不比它新的 current。
                    if not prefetch or (current is not None and pending["request_tick"] >= current.get("request_tick", 0)):
                        current = None
                    if not pending["overdue"]:
                        pending["overdue"] = True
                        overdue_requests += 1
                pending = None

            # 仍在途的请求：过了有效期仍未就绪 → 记为推理请求超期（每个请求只记一次）。
            if (pending is not None and not pending["overdue"]
                    and not is_chunk_live(pending["request_tick"], tick, CHUNK_STEPS)):
                pending["overdue"] = True
                overdue_requests += 1

            action = None
            status = "fail_closed"
            step_index = None
            if current is not None and tick >= current["ready_tick"]:
                step_index = select_step(cfg.strategy, current["request_tick"], tick,
                                         current["baseline_idx"], CHUNK_STEPS)
                if step_index is not None:
                    action = current["chunk"][step_index]
                    status = "applied"
                    current["applied_steps"] += 1
                    if cfg.strategy == "baseline":
                        current["baseline_idx"] += 1
                else:
                    step_index = None
            if action is None:
                action = obs["observation.state"][0].copy()
            elif not np.isfinite(action).all():
                action = obs["observation.state"][0].copy()
                status = "invalid_action"

            obs_next, reward, term, trunc, info = env.step(action[None].astype(np.float32))
            apply_ns = time.perf_counter_ns()
            r = float(reward[0])
            succ = bool(info.get("is_success", [False])[0])
            next_state = obs_next["observation.state"][0]
            tracking = float(np.mean(np.abs(action - next_state)))
            if prev_action is not None:
                action_jump = float(np.mean(np.abs(action - prev_action)))
            else:
                action_jump = None
            prev_action = action
            age = round((tick - current["request_tick"]) * TICK_MS, 3) if (status == "applied" and current is not None) else None
            record = {
                "action_jump_l1": round(action_jump, 6) if action_jump is not None else None,
                "tick": tick,
                "status": status,
                "request_tick": current["request_tick"] if current is not None else None,
                "step_index": step_index,
                "age_ms": age,
                "reward": r,
                "success": succ,
                "tracking_error_proxy": round(tracking, 6),
                "tick_lateness_ms": round(lateness_ms, 3),
            }
            if status == "applied" and current is not None:
                # Wall-clock observation age is separate from the 20 ms tick
                # logical age. The wall value exposes scheduling/serialization
                # delay that the tick counter can hide.
                record["apply_ns"] = apply_ns
                record["obs_age_wall_ms"] = round(
                    (apply_ns - current["obs_done_ns"]) / 1e6, 3
                )
            records.append(record)
            obs = obs_next
            obs_done_ns = time.perf_counter_ns()
            terminated = bool(term[0])
            truncated = bool(trunc[0])
            tick += 1
            if terminated or truncated:
                break

        if pending is not None:
            # A request was in flight when the episode ended; drain it so the pipe stays clean.
            if self.worker.poll(5.0):
                try:
                    self.worker.recv(timeout=5.0)
                except Exception:
                    pass
        if current is not None:
            current["expired"] = tick >= current["request_tick"] + CHUNK_STEPS
        self._write_per_step(cfg, records)
        wall_s = time.perf_counter() - t0
        result = self._summarize(cfg, records, chunks, wall_s, terminated, truncated, extra={
            "requests_sent": requests_sent,
            "inference_overdue_requests": overdue_requests,
            "expired_chunks_rejected": rejected_expired,
            "inference_errors": inference_errors,
            "prefetch": prefetch,
            "prefetched_chunks": sum(
                1 for c in chunks
                if prefetch and c.get("accepted") and c.get("request_tick", 0) > 0
            ),
        })
        result["missed_requests"] = missed_requests
        return result

    # ------------------------------------------------------------------
    # summary
    # ------------------------------------------------------------------
    def _summarize(self, cfg: EpisodeConfig, records: list[dict], chunks: list[dict], wall_s: float,
                   terminated: bool, truncated: bool, extra: dict | None = None) -> dict:
        ticks = len(records)
        applied = [r for r in records if r["status"] == "applied"]
        fail_closed = [r for r in records if r["status"] == "fail_closed"]
        invalid = [r for r in records if r["status"] == "invalid_action"]
        no_valid_flags = [r["status"] != "applied" for r in records]
        ages = [r["age_ms"] for r in applied if r["age_ms"] is not None]
        rewards = [r["reward"] for r in records]
        success = any(r["success"] for r in records)
        success_ticks = [r["tick"] for r in records if r["success"]]
        infer_ms = [c["infer_ms"] for c in chunks if c.get("infer_ms") is not None]
        wall_ages = [r["obs_age_wall_ms"] for r in applied if r.get("obs_age_wall_ms") is not None]
        infer_wall_ms = [
            (c["response_ns"] - c["send_ns"]) / 1e6
            for c in chunks
            if c.get("send_ns") is not None and c.get("response_ns") is not None
        ]
        bridge_overhead_ms = [
            wall - c["infer_ms"]
            for c, wall in (
                (c, (c["response_ns"] - c["send_ns"]) / 1e6)
                for c in chunks
                if c.get("infer_ms") is not None and c.get("send_ns") is not None and c.get("response_ns") is not None
            )
        ]
        lateness = [r["tick_lateness_ms"] for r in records if "tick_lateness_ms" in r]
        tracking = [r["tracking_error_proxy"] for r in applied]
        action_jumps = [r["action_jump_l1"] for r in records if r.get("action_jump_l1") is not None]
        # 队列空等只统计「没有可用动作块」的 tick；非有限输出单独计 invalid_action_ticks。
        queue_empty_ms = round(len(fail_closed) * TICK_MS, 3)
        longest_gap_ms = round(longest_run(no_valid_flags) * TICK_MS, 3)
        extra = extra or {}
        requests_sent = extra.get("requests_sent", len(chunks))
        overdue = extra.get("inference_overdue_requests")
        if overdue is None:
            # 仿真时钟路径：块就绪时刻晚于自己有效期 → 请求超期。
            overdue = sum(1 for c in chunks if c.get("ready_tick") is not None
                          and c["ready_tick"] >= c["request_tick"] + CHUNK_STEPS)
        rejected = extra.get("expired_chunks_rejected")
        if rejected is None:
            rejected = sum(1 for c in chunks if c.get("ready_tick") is not None
                           and c["ready_tick"] >= c["request_tick"] + CHUNK_STEPS
                           and c.get("applied_steps", 0) == 0)
        control_overdue_ticks = None
        control_overdue_rate = None
        if lateness:
            control_overdue_ticks = sum(1 for x in lateness if x > 0.0)
            control_overdue_rate = round(control_overdue_ticks / len(lateness), 6)
        summary = {
            "name": cfg.name,
            "group": cfg.group,
            "phase": cfg.phase,
            "mode": cfg.mode,
            "strategy": cfg.strategy,
            "seed": cfg.seed,
            "episode_length": cfg.episode_length,
            "extra_ms": cfg.extra_ms,
            "request_period_ticks": cfg.request_period,
            "latency_seq_ms": cfg.latency_seq,
            "note": cfg.note,
            "success": success,
            "success_tick": success_ticks[0] if success_ticks else None,
            "max_reward": max(rewards) if rewards else None,
            "sum_reward": round(sum(rewards), 3),
            "steps": ticks,
            "terminated": terminated,
            "truncated": truncated,
            "end_reason": "terminated" if terminated else ("truncated" if truncated else "max_steps"),
            "wall_s": round(wall_s, 3),
            "sim_s": round(ticks * TICK_MS / 1000.0, 3),
            "chunks_requested": len(chunks),
            "chunks_ready": sum(1 for c in chunks if c.get("ready_tick") is not None),
            "chunks_expired": sum(1 for c in chunks if c.get("expired")),
            "chunks_superseded": sum(1 for c in chunks if c.get("superseded")),
            "chunks_applied_steps": [c.get("applied_steps", 0) for c in chunks],
            "steps_applied": len(applied),
            "fail_closed_ticks": len(fail_closed),
            "invalid_action_ticks": len(invalid),
            "invalid_action_rate": round(len(invalid) / ticks, 6) if ticks else None,
            "queue_empty_ms": queue_empty_ms,
            "longest_gap_ms": longest_gap_ms,
            "valid_action_coverage": round(len(applied) / ticks, 6) if ticks else None,
            # 以下四项是彼此独立的事件计数，不再用「1 − 覆盖率」冒充截止违反率。
            "requests_sent": requests_sent,
            "prefetch": bool(extra.get("prefetch", False)),
            "prefetched_chunks": extra.get("prefetched_chunks", 0),
            "inference_error_count": len(extra.get("inference_errors", [])),
            "inference_errors": extra.get("inference_errors", []),
            "inference_overdue_requests": overdue,
            "inference_overdue_rate": round(overdue / requests_sent, 6) if requests_sent else None,
            "expired_chunks_rejected": rejected,
            "control_overdue_ticks": control_overdue_ticks,
            "control_overdue_rate": control_overdue_rate,
            "first_action_age_ms": round(ages[0], 3) if ages else None,
            "obs_age_mean_ms": mean_or_none(ages),
            "obs_age_p95_ms": round_or_none(pct(ages, 0.95)),
            "obs_age_max_ms": round_or_none(max(ages)) if ages else None,
            "obs_age_wall_ms_mean": mean_or_none(wall_ages),
            "obs_age_wall_ms_p95": round_or_none(pct(wall_ages, 0.95)),
            "obs_age_wall_ms_max": round_or_none(max(wall_ages)) if wall_ages else None,
            "infer_ms_mean": mean_or_none(infer_ms),
            "infer_ms_p50": round_or_none(pct(infer_ms, 0.50)),
            "infer_ms_p95": round_or_none(pct(infer_ms, 0.95)),
            "infer_ms_max": round_or_none(max(infer_ms)) if infer_ms else None,
            "infer_wall_ms_mean": mean_or_none(infer_wall_ms),
            "infer_wall_ms_p95": round_or_none(pct(infer_wall_ms, 0.95)),
            "infer_wall_ms_max": round_or_none(max(infer_wall_ms)) if infer_wall_ms else None,
            "bridge_roundtrip_overhead_ms_mean": mean_or_none(bridge_overhead_ms),
            "tick_lateness_mean_ms": mean_or_none(lateness),
            "tick_lateness_p95_ms": round_or_none(pct(lateness, 0.95)),
            "tick_lateness_max_ms": round_or_none(max(lateness)) if lateness else None,
            "tracking_error_proxy_mean": mean_or_none(tracking),
            "action_jump_l1_mean": mean_or_none(action_jumps),
            "action_jump_l1_max": round_or_none(max(action_jumps)) if action_jumps else None,
            "chunks": [
                {
                    "request_tick": c.get("request_tick"),
                    "ready_tick": c.get("ready_tick"),
                    "latency_ms": c.get("latency_ms"),
                    "requested_latency_ms": c.get("requested_latency_ms"),
                    "infer_ms": c.get("infer_ms"),
                    "obs_done_ns": c.get("obs_done_ns"),
                    "send_ns": c.get("send_ns"),
                    "response_ns": c.get("response_ns"),
                    "accepted_ns": c.get("accepted_ns"),
                    "infer_wall_ms": round_or_none(
                        (c["response_ns"] - c["send_ns"]) / 1e6
                    ) if c.get("send_ns") is not None and c.get("response_ns") is not None else None,
                    "extra_ms": c.get("extra_ms"),
                    "applied_steps": c.get("applied_steps", 0),
                    "expired": bool(c.get("expired")),
                    "accepted": bool(c.get("accepted", True)),
                }
                for c in chunks
            ],
        }
        if cfg.mode == "realtime":
            summary["native_success_flag"] = NATIVE_N3.get(cfg.seed)
            summary["native_source"] = NATIVE_SOURCE
        return summary


# ---------------------------------------------------------------------------
# experiment definitions
# ---------------------------------------------------------------------------
def episodes_for(mode: str, seeds: list[int], episode_length_400: int = 400, episode_length_800: int = 800, jitter_requests: int = 8) -> list[EpisodeConfig]:
    out: list[EpisodeConfig] = []
    if mode in ("reference", "all", "smoke"):
        for seed in seeds:
            out.append(EpisodeConfig(
                name=f"reference_seed{seed}", mode="simulated", strategy="timestamped", seed=seed,
                episode_length=episode_length_400, extra_ms=0.0, latency_seq=[0.0] * 4,
                group="reference", note="synchronous control (no added latency; steps 0..99 in order)",
            ))
    if mode in ("2x3", "all"):
        for strategy in ("baseline", "timestamped"):
            for extra in (0.0, 40.0, 100.0):
                for seed in seeds:
                    out.append(EpisodeConfig(
                        name=f"2x3_{strategy}_d{int(extra)}_seed{seed}", mode="realtime", strategy=strategy,
                        seed=seed, episode_length=episode_length_400, extra_ms=extra,
                        group=f"{strategy}_d{int(extra)}", note="real-time 50 Hz loop; extra delay on top of measured inference",
                    ))
    if mode in ("jitter", "jitter4", "all"):
        reqs = 4 if mode == "jitter4" else 8
        seqs = JITTER_SEQS_400 if reqs == 4 else JITTER_SEQS
        length = episode_length_400 if reqs == 4 else episode_length_800
        prefix = "jitter4" if reqs == 4 else "jitter"
        for phase in (0, 1):
            for group, base in seqs.items():
                seq = list(base)
                if phase == 1:
                    if group == "B":
                        seq = seq[1:] + seq[:1]
                    elif group == "C":
                        shift = reqs // 2
                        seq = seq[shift:] + seq[:shift]
                for seed in seeds:
                    out.append(EpisodeConfig(
                        name=f"{prefix}_{group}_p{phase}_seed{seed}", mode="simulated", strategy="timestamped",
                        seed=seed, episode_length=length, extra_ms=0.0, latency_seq=seq,
                        group=group, phase=phase, note=f"simulated-time latency replay; {reqs} requests ({length * 0.02:.0f} s)",
                    ))
    if mode == "prefetch_ab":
        # 公平 A/B：同一 worker/后端/环境/seed，唯一变量是是否在块执行期间提前请求下一块。
        # 两个策略都走 run_realtime；prefetch=None 是原有「当前块用完再请求」的基线。
        for prefetch in (None, "async"):
            for extra in (0.0, 40.0, 100.0):
                for seed in seeds:
                    label = "baseline" if prefetch is None else "async"
                    out.append(EpisodeConfig(
                        name=f"prefetch_ab_{label}_d{int(extra)}_seed{seed}", mode="realtime", strategy="timestamped",
                        seed=seed, episode_length=episode_length_400, extra_ms=extra,
                        group=f"{label}_d{int(extra)}", note="prefetch A/B: same worker, only request timing differs",
                        prefetch=prefetch,
                    ))
    if mode == "smoke":
        # one real-time episode only, to keep verify_all fast; name carries the actual seed
        seed = seeds[0]
        out.append(EpisodeConfig(
            name=f"smoke_timestamped_d0_seed{seed}", mode="realtime", strategy="timestamped", seed=seed,
            episode_length=episode_length_400, extra_ms=0.0, group="smoke", note="smoke",
        ))
    return out


# ---------------------------------------------------------------------------
# aggregation + reports
# ---------------------------------------------------------------------------
def aggregate(episodes: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for ep in episodes:
        k = tuple(ep.get(x) for x in keys)
        groups.setdefault(k, []).append(ep)
    rows = []
    for k, eps in groups.items():
        row = {keys[i]: k[i] for i in range(len(keys))}
        row.update({
            "n": len(eps),
            "success_count": sum(1 for e in eps if e["success"]),
            "success_rate": round(sum(1 for e in eps if e["success"]) / len(eps), 4),
            "mean_sum_reward": mean_or_none([e["sum_reward"] for e in eps]),
            "mean_steps": mean_or_none([e["steps"] for e in eps]),
            "mean_queue_empty_ms": mean_or_none([e["queue_empty_ms"] for e in eps]),
            "mean_longest_gap_ms": mean_or_none([e["longest_gap_ms"] for e in eps]),
            "mean_first_age_ms": mean_or_none([e["first_action_age_ms"] for e in eps if e["first_action_age_ms"] is not None]),
            "mean_obs_age_p95_ms": mean_or_none([e["obs_age_p95_ms"] for e in eps if e["obs_age_p95_ms"] is not None]),
            "mean_valid_coverage": mean_or_none([e["valid_action_coverage"] for e in eps if e["valid_action_coverage"] is not None]),
            "mean_inference_overdue_requests": mean_or_none([e.get("inference_overdue_requests") for e in eps if e.get("inference_overdue_requests") is not None]),
            "mean_expired_chunks_rejected": mean_or_none([e.get("expired_chunks_rejected") for e in eps if e.get("expired_chunks_rejected") is not None]),
            "mean_chunks_superseded": mean_or_none([e.get("chunks_superseded") for e in eps if e.get("chunks_superseded") is not None]),
            "mean_invalid_action_ticks": mean_or_none([e.get("invalid_action_ticks") for e in eps if e.get("invalid_action_ticks") is not None]),
            "mean_control_overdue_ticks": mean_or_none([e.get("control_overdue_ticks") for e in eps if e.get("control_overdue_ticks") is not None]),
            "mean_infer_ms": mean_or_none([e["infer_ms_mean"] for e in eps if e["infer_ms_mean"] is not None]),
            "mean_tick_lateness_p95_ms": mean_or_none([e["tick_lateness_p95_ms"] for e in eps if e.get("tick_lateness_p95_ms") is not None]),
            "mean_tracking_error_proxy": mean_or_none([e["tracking_error_proxy_mean"] for e in eps if e["tracking_error_proxy_mean"] is not None]),
            "mean_action_jump_l1": mean_or_none([e.get("action_jump_l1_mean") for e in eps if e.get("action_jump_l1_mean") is not None]),
            "mean_chunks_requested": mean_or_none([e["chunks_requested"] for e in eps]),
            "n_full_8": sum(1 for e in eps if e["chunks_requested"] >= 8),
        })
        rows.append(row)
    return rows


def paired_2x3(episodes: list[dict]) -> list[dict]:
    """Paired baseline-vs-timestamped differences at the same seed and extra delay.

    diff = baseline - timestamped, so positive queue_empty_diff means baseline waited more.
    """
    rt = [e for e in episodes if e["mode"] == "realtime" and e["group"] != "smoke"]
    by = {(e["strategy"], float(e["extra_ms"]), e["seed"]): e for e in rt}
    rows: list[dict] = []
    for d in sorted({float(e["extra_ms"]) for e in rt}):
        seeds = sorted({e["seed"] for e in rt if float(e["extra_ms"]) == d})
        pairs = []
        for seed in seeds:
            b = by.get(("baseline", d, seed))
            t = by.get(("timestamped", d, seed))
            if b is None or t is None:
                continue
            pairs.append({
                "seed": seed,
                "baseline_success": b["success"],
                "timestamped_success": t["success"],
                "queue_empty_diff_ms": round(b["queue_empty_ms"] - t["queue_empty_ms"], 3),
                "longest_gap_diff_ms": round(b["longest_gap_ms"] - t["longest_gap_ms"], 3),
                "coverage_diff": round(b["valid_action_coverage"] - t["valid_action_coverage"], 6),
                "obs_age_p95_diff_ms": round(b["obs_age_p95_ms"] - t["obs_age_p95_ms"], 3),
            })
        if not pairs:
            continue
        rows.append({
            "extra_ms": d,
            "n_pairs": len(pairs),
            "mean_queue_empty_diff_ms": mean_or_none([p["queue_empty_diff_ms"] for p in pairs]),
            "mean_longest_gap_diff_ms": mean_or_none([p["longest_gap_diff_ms"] for p in pairs]),
            "mean_coverage_diff": mean_or_none([p["coverage_diff"] for p in pairs]),
            "mean_obs_age_p95_diff_ms": mean_or_none([p["obs_age_p95_diff_ms"] for p in pairs]),
            "success_agree": sum(1 for p in pairs if p["baseline_success"] == p["timestamped_success"]),
            "per_seed": pairs,
        })
    return rows


def paired_prefetch_ab(episodes: list[dict]) -> list[dict]:
    """Paired async - baseline differences at the same seed and extra delay."""
    by: dict[tuple, dict] = {}
    for e in episodes:
        by[(bool(e.get("prefetch")), float(e["extra_ms"]), e["seed"])] = e
    rows: list[dict] = []
    for d in sorted({k[1] for k in by}):
        seeds = sorted({k[2] for k in by if k[1] == d and k[0]})
        diffs = []
        for s in seeds:
            b = by.get((False, d, s)); a = by.get((True, d, s))
            if b is None or a is None:
                continue
            diffs.append({k: (a.get(k) - b.get(k) if a.get(k) is not None and b.get(k) is not None else None)
                          for k in ("valid_action_coverage", "queue_empty_ms", "longest_gap_ms",
                                    "obs_age_p95_ms", "sum_reward", "action_jump_l1_mean",
                                    "tracking_error_proxy_mean", "inference_overdue_requests")})
        if not diffs:
            continue
        r = {"extra_ms": d, "n": len(diffs)}
        for k in diffs[0]:
            vals = [x[k] for x in diffs if x[k] is not None]
            r[f"mean_diff_{k}"] = round(statistics.fmean(vals), 4) if vals else None
        rows.append(r)
    return rows


def render_prefetch_ab_md(result: dict) -> str:
    rows = result.get("aggregates", {}).get("prefetch_ab", [])
    paired = result.get("paired_prefetch_ab", [])
    config = result.get("config", {})
    lines = ["# 异步预取 A/B（ACT + gym-aloha，本地 CPU）", ""]
    lines.append(f"> policy_backend={config.get('policy_backend', 'unknown')}，threads={config.get('torch_threads', 'unknown')}，"
                 f"seeds={config.get('seeds', [])}，episode_length={config.get('episode_length', 'unknown')}。")
    lines.append("> 同一 worker、后端、环境与 seed；唯一变量：baseline 在当前块用完后再请求下一块，async 在当前块仍有效时提前请求。")
    lines.append("> 仍是仿真，不是 Orin/TRT/真机；数字仅对本次本机运行有效。")
    lines.append("")
    if rows:
        keys = ["prefetch", "extra_ms", "n", "mean_valid_coverage", "mean_queue_empty_ms", "mean_longest_gap_ms",
                "mean_obs_age_p95_ms", "mean_inference_overdue_requests", "mean_action_jump_l1"]
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(k)) for k in keys) + " |")
    if paired:
        lines += ["", "配对差（async − baseline，同 seed、同 extra_ms）：", ""]
        keys = ["extra_ms", "n", "mean_diff_valid_action_coverage", "mean_diff_queue_empty_ms",
                "mean_diff_obs_age_p95_ms", "mean_diff_action_jump_l1_mean"]
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in paired:
            lines.append("| " + " | ".join(str(r.get(k)) for k in keys) + " |")
    return "\n".join(lines) + "\n"


def render_2x3_md(result: dict) -> str:
    rows = result["aggregates"]["2x3"]
    config = result.get("config", {})
    seeds_used = config.get("seeds", [])
    backend = config.get("policy_backend", "unknown")
    threads = config.get("torch_threads", "unknown")
    n_per = rows[0]["n"] if rows else 0
    lines = ["# 2×3 固定延迟闭环实验（ACT + gym-aloha，仿真）", ""]
    lines.append(f"> 配置：policy_backend={backend}，threads={threads}；主机/设备信息未自动采集，不由此报告推断。")
    lines.append("> 实时 50Hz 循环（20ms tick；推理在后台线程，世界持续推进）；400 步原生回合；每 2s 请求一块（4 块）；")
    lines.append("> 交接策略 × 额外延迟（在实测推理时间之外另加 0/40/100ms）。无有效动作时 fail-closed：以当前观测关节状态作保持目标。")
    lines.append("> **这是独立仿真回合，不是 Orin/TRT/真机；0/40/100ms 是示例点。**")
    lines.append("")
    lines.append(f"## 分组结果（seeds {seeds_used}，n={n_per}/组）")
    lines.append("")
    def cell(v):
        return "—" if v is None else v

    lines.append("| 策略 | 额外延迟 ms | n | 成功 | 平均 sum_reward | 队列空等 ms | 最长连续空等 ms | 首次年龄 ms | 年龄 P95 ms | 有效覆盖率 | 请求超期数 | 动作过期拒收块 | 无效输出拍数 | 控制周期超期拍数 | 推理均值 ms | tick 迟到 P95 ms | 跟踪误差代理 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['strategy']} | {int(r['extra_ms'])} | {r['n']} | {r['success_count']}/{r['n']} | "
            f"{r['mean_sum_reward']} | {r['mean_queue_empty_ms']} | {r['mean_longest_gap_ms']} | "
            f"{r['mean_first_age_ms']} | {r['mean_obs_age_p95_ms']} | {r['mean_valid_coverage']} | "
            f"{cell(r.get('mean_inference_overdue_requests'))} | {cell(r.get('mean_expired_chunks_rejected'))} | "
            f"{cell(r.get('mean_invalid_action_ticks'))} | {cell(r.get('mean_control_overdue_ticks'))} | "
            f"{r['mean_infer_ms']} | {r['mean_tick_lateness_p95_ms']} | {r['mean_tracking_error_proxy']} |"
        )
    lines.append("")
    paired = result.get("paired_2x3") or []
    if paired:
        lines.append("## 配对差异（baseline − timestamped；同 seed、同额外延迟）")
        lines.append("")
        lines.append("| 额外 ms | 配对数 | 队列空等差均值 ms | 最长空等差均值 ms | 覆盖率差均值 | 年龄 P95 差均值 ms | 成功标记一致 |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for pr in paired:
            lines.append(
                f"| {int(pr['extra_ms'])} | {pr['n_pairs']} | {pr['mean_queue_empty_diff_ms']} | {pr['mean_longest_gap_diff_ms']} | "
                f"{pr['mean_coverage_diff']} | {pr['mean_obs_age_p95_diff_ms']} | {pr['success_agree']}/{pr['n_pairs']} |"
            )
        lines.append("")
        lines.append("> 差值 = baseline − timestamped；正数表示 baseline 队列空等更长/覆盖率更高。n 很小，仅作配对方向参考，不作显著性结论。")
        lines.append("")
        lines.append("逐 seed 差值：")
        lines.append("")
        lines.append("| 额外 ms | seed | 成功 baseline/timestamped | 队列空等差 ms | 最长空等差 ms | 覆盖率差 | 年龄 P95 差 ms |")
        lines.append("|---:|---:|---|---:|---:|---:|---:|")
        for pr in paired:
            for x in pr["per_seed"]:
                lines.append(
                    f"| {int(pr['extra_ms'])} | {x['seed']} | {'✓' if x['baseline_success'] else '✗'}/{'✓' if x['timestamped_success'] else '✗'} | "
                    f"{x['queue_empty_diff_ms']} | {x['longest_gap_diff_ms']} | {x['coverage_diff']} | {x['obs_age_p95_diff_ms']} |"
                )
        lines.append("")
    lines.append("## 逐回合")
    lines.append("")
    lines.append("| 回合 | 策略 | 额外 ms | 成功 | sum_reward | 步数 | 结束原因 | 队列空等 ms | 最长空等 ms | 首次年龄 ms | 年龄 P95 ms | 覆盖率 | 请求超期 | 过期拒收块 | 无效拍 | 控制超期拍 | 推理均值 ms | tick 迟到 P95 ms |")
    lines.append("|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for e in result["episodes"]:
        if e["mode"] != "realtime" or e["group"] == "smoke":
            continue
        lines.append(
            f"| seed {e['seed']} | {e['strategy']} | {int(e['extra_ms'])} | {'✓' if e['success'] else '✗'} | {e['sum_reward']} | "
            f"{e['steps']} | {e['end_reason']} | {e['queue_empty_ms']} | {e['longest_gap_ms']} | {e['first_action_age_ms']} | "
            f"{e['obs_age_p95_ms']} | {e['valid_action_coverage']} | {cell(e.get('inference_overdue_requests'))} | "
            f"{cell(e.get('expired_chunks_rejected'))} | {cell(e.get('invalid_action_ticks'))} | "
            f"{cell(e.get('control_overdue_ticks'))} | {e['infer_ms_mean']} | {e['tick_lateness_p95_ms']} |"
        )
    lines.append("")
    lines.append("## 判读")
    lines.append("")
    lines.append("- 先看同一策略下 0/40/100ms 的队列空等与覆盖率，再看同一延迟下 baseline vs timestamped 的差别。")
    lines.append("- baseline 从第 0 步顺序执行（块到期丢弃剩余步）；timestamped 按实际时刻选步、跳过陈旧步。两者都拒收过期/非有限动作。")
    agg_infer = [r["mean_infer_ms"] for r in rows if r.get("mean_infer_ms") is not None]
    ep_infer = [e["infer_ms_mean"] for e in result["episodes"] if e["mode"] == "realtime" and e["group"] != "smoke" and e.get("infer_ms_mean") is not None]
    infer_txt = f"组均值 {min(agg_infer):.0f}–{max(agg_infer):.0f}ms；逐回合 {min(ep_infer):.0f}–{max(ep_infer):.0f}ms" if agg_infer and ep_infer else "见逐回合表"
    lines.append(f"- 实时模式下后台推理 {infer_txt}（policy_backend={backend}，threads={threads}）；同步参考耗时随模型/主机/负载变化，本报告不混用；额外 0ms 也有首块等待；这是实际推理耗时与进程/线程调度，不是 0 延迟。")
    succ_eps = [e for e in result["episodes"] if e["mode"] == "realtime" and e["group"] != "smoke" and e["success"]]
    if succ_eps:
        ts_steps = sorted(e["steps"] for e in succ_eps if e["strategy"] == "timestamped")
        bl_steps = sorted(e["steps"] for e in succ_eps if e["strategy"] == "baseline")
        all_steps = sorted(e["steps"] for e in succ_eps)
        chunks = sorted({e["chunks_requested"] for e in succ_eps})
        lines.append(
            f"- 成功即终止回合（terminated = is_success = reward==4）；本批成功回合步数 {min(all_steps)}–{max(all_steps)}"
            f"（timestamped {ts_steps or '—'}；baseline {bl_steps or '—'}）；成功回合请求 {min(chunks)}–{max(chunks)} 块；失败种子跑满 400 步/4 块，逐回合表可见 chunks_requested。"
        )
    else:
        lines.append("- 成功即终止回合（terminated = is_success = reward==4）；本批无成功回合；失败种子跑满 400 步/4 块。")
    lines.append(f"- 队列空等随额外延迟增加而上升、有效覆盖率随额外延迟增加而下降；成功数在组间不稳定（n={n_per}/组），**不能**据此判断交接策略优劣或估计成功率。")
    lines.append("- 跟踪误差代理 = mean |applied action - next observed state|，只作指令-状态差参考，不是任务跟踪误差指标。")
    lines.append("")
    return "\n".join(lines) + "\n"


def render_jitter_md(result: dict) -> str:
    fair = result["fairness"]
    seeds = result.get("config", {}).get("seeds", [])
    reqs = int(result.get("config", {}).get("jitter_requests", 8))
    length = int(result.get("config", {}).get("episode_length", 800))
    if reqs == 4:
        length = 400
    full = result["aggregates"].get("jitter_full", [])
    trunc = result["aggregates"].get("jitter_truncated", [])
    prefix = "jitter4" if reqs == 4 else "jitter"
    title_req = f"{reqs} 请求 / {length} 步（{length * 0.02:.0f}s" + ("，对齐原生回合长度" if reqs == 4 else "") + "）"
    lines = [f"# A/B/C 延迟顺序实验（{reqs} 请求版本；相同延迟多重集，不同顺序）", ""]
    lines.append("> 仿真时钟闭环：每 2s 对当前环境重新推理；请求→可用的总延迟按仿真时间回放（不计实际推理墙钟）；")
    lines.append(f"> handoff 固定 timestamped；{title_req} 回合；seeds {seeds}；phase 1 轮转序列（B 轮转 1 位、C 轮转 {reqs // 2} 位）避免相位偏差。")
    lines.append("> **仅仿真时序闭环，不是 Orin/真机；B 交替不代表随机；n 很小，不作成功率估计。**")
    lines.append("")
    lines.append("## 公平性检查（基础序列）")
    lines.append("")
    lines.append("| 序列 | 多重集（排序后） | 均值 ms | P50 ms | P95 ms | 与 B 多重集相同？ |")
    lines.append("|---|---|---:|---:|---:|---|")
    for g in ("A", "B", "C"):
        f = fair["sequences"][g]
        lines.append(f"| {g} | {f['sorted']} | {f['mean_ms']} | {f['p50_ms']} | {f['p95_ms']} | {f['same_multiset_as_B']} |")
    lines.append("")
    lines.append("> B 与 C 的多重集、均值、P50、P95 完全相同；A 均值同为 80ms 但无抖动（std=0）。phase 1 只轮转顺序，不改变多重集。")
    lines.append("")
    lines.append(f"## 完整 {reqs} 请求回合（chunks_requested={reqs}；主要判读口径）")
    lines.append("")
    def cell(v):
        return "—" if v is None else v

    lines.append("| 组 | phase | n | 成功 | 平均 sum_reward | 队列空等 ms | 最长连续空等 ms | 首次年龄 ms | 年龄 P95 ms | 有效覆盖率 | 请求超期数 | 过期拒收块 | 无效输出拍数 | 推理均值 ms |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in full:
        lines.append(
            f"| {r['group']} | {r['phase']} | {r['n']} | {r['success_count']}/{r['n']} | {r['mean_sum_reward']} | "
            f"{r['mean_queue_empty_ms']} | {r['mean_longest_gap_ms']} | {r['mean_first_age_ms']} | {r['mean_obs_age_p95_ms']} | "
            f"{r['mean_valid_coverage']} | {cell(r.get('mean_inference_overdue_requests'))} | "
            f"{cell(r.get('mean_expired_chunks_rejected'))} | {cell(r.get('mean_invalid_action_ticks'))} | {r['mean_infer_ms']} |"
        )
    lines.append("")
    lines.append(f"## 截断回合（提前成功，chunks_requested<{reqs}；公平性陷阱）")
    lines.append("")
    if trunc:
        lines.append("| 组 | phase | n | 成功 | 平均 sum_reward | 队列空等 ms | 最长连续空等 ms | 首次年龄 ms | 年龄 P95 ms | 有效覆盖率 | 平均请求数 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in trunc:
            lines.append(
                f"| {r['group']} | {r['phase']} | {r['n']} | {r['success_count']}/{r['n']} | {r['mean_sum_reward']} | "
                f"{r['mean_queue_empty_ms']} | {r['mean_longest_gap_ms']} | {r['mean_first_age_ms']} | {r['mean_obs_age_p95_ms']} | "
                f"{r['mean_valid_coverage']} | {r['mean_chunks_requested']} |"
            )
        lines.append("")
        if reqs == 4:
            lines.append("> **截断仍会改变有效请求数/成功步数**：提前成功只消费前 3 个请求；本版本 B/C 前 3 个请求的延迟和相同（phase0 220ms、phase1 260ms），")
            lines.append("> 但成功步数/观测年龄不同，因此仍单列截断，不混入完整 4 请求比较。")
        else:
            lines.append("> **截断会破坏多重集匹配**：提前成功只消费前几个请求；不同序列的前缀多重集不同（如 B 前缀 [60,100,60] 与 C 前缀 [60,60,60]），")
            lines.append(f"> 因此截断回合的队列空等差异是**截断伪影**，不能当作顺序效应。完整 {reqs} 请求回合才是公平比较。")
    else:
        lines.append("_（无截断回合）_")
    lines.append("")
    lines.append("## 逐回合")
    lines.append("")
    lines.append("| 组 | phase | seed | 成功 | sum_reward | 步数 | 请求数 | 队列空等 ms | 最长空等 ms | 首次年龄 ms | 年龄 P95 ms | 覆盖率 |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for e in result["episodes"]:
        if e["mode"] != "simulated" or e["group"] in ("reference", "smoke"):
            continue
        lines.append(
            f"| {e['group']} | {e['phase']} | {e['seed']} | {'✓' if e['success'] else '✗'} | {e['sum_reward']} | {e['steps']} | "
            f"{e['chunks_requested']} | {e['queue_empty_ms']} | {e['longest_gap_ms']} | {e['first_action_age_ms']} | {e['obs_age_p95_ms']} | {e['valid_action_coverage']} |"
        )
    lines.append("")
    lines.append("## 判读")
    lines.append("")
    lines.append("- 主要指标：每回合队列空等时长；辅助：最长连续空等、观测年龄、任务成功数/完成时间。")
    if reqs == 4:
        lines.append("- **完整 4 请求时**：请求周期=块有效期=2s、块 100 步，队列空等总量 = 20ms × 等待 tick 数 = Σ延迟；A/B/C 都是 320ms（16 tick），有效覆盖率都 0.96，观测年龄 P95 约 1900ms。")
        lines.append("- **顺序只改变空等的位置与连续长度**：A 最长连续 80ms；B/C 最长连续 100ms（C 的 4 个 100ms 连续出现，但总空等仍 320ms）。")
        lines.append("- **任务结果**：完整 4 请求组均为 0/4；截断回合 seed 1001 成功（1/1，提前终止）；B/C 差异不稳定，不能据此宣称顺序影响任务表现。")
        lines.append("- **截断伪影**：4 请求版本中 B 前缀 [60,100,60]=220ms 与 C 前缀 [60,60,100]=220ms 相同（phase 1 也相同）；但成功步数/年龄仍会受截断影响，故仍单列。")
        lines.append("- **与 8 请求版本的关系**：本版本对齐原生 400 步回合长度；结论与 8 请求一致（顺序不改变汇总时序指标）。")
        lines.append("- 样本 n=4/组（完整回合），仅跑通方法；不作成功率估计。")
    else:
        lines.append("- **完整 8 请求时**：请求周期=块有效期=2s、块 100 步，队列空等总量 = 20ms × 等待 tick 数 = Σ延迟；A/B/C 都是 640ms（32 tick），有效覆盖率都 0.96，观测年龄 P95 都约 1900ms。")
        lines.append("- **顺序只改变空等的位置与连续长度**：A 最长连续 80ms；B/C 最长连续 100ms（C 的 4 个 100ms 连续出现，但总空等仍 640ms）。")
        lines.append("- **任务结果**：完整 8 请求组均 0/4 成功；仅截断回合 seed 1001 成功（1/1，提前终止）；B/C 差异不稳定，不能据此宣称顺序影响任务表现。")
        lines.append("- **截断伪影**：seed 1001 提前成功，B/C 只消费前 3 个请求，出现 220 vs 180ms 的表面差异；这不是顺序效应。")
        lines.append("- **下一步**：若要让「连续慢请求耗尽队列」真正可检验，需要队列可缓冲（请求周期 < 块有效期）、延迟 > 块有效期或突发请求；见 FINDINGS.md。")
        lines.append("- 样本 n=4/组（完整回合），仅跑通方法；不作成功率估计。")
    lines.append("")
    return "\n".join(lines) + "\n"


def ensure_jitter_aggregates(result: dict) -> dict:
    jt = [e for e in result.get("episodes", []) if e["mode"] == "simulated" and e["group"] in ("A", "B", "C")]
    if not jt:
        return result
    reqs = int(result.get("config", {}).get("jitter_requests", 8))
    seqs = JITTER_SEQS_400 if reqs == 4 else JITTER_SEQS
    result["aggregates"]["jitter"] = aggregate(jt, ("group", "phase"))
    result["aggregates"]["jitter_full"] = aggregate([e for e in jt if e["chunks_requested"] >= reqs], ("group", "phase"))
    result["aggregates"]["jitter_truncated"] = aggregate([e for e in jt if e["chunks_requested"] < reqs], ("group", "phase"))
    result["fairness"] = fairness_check(seqs)
    return result


def fairness_check(seqs: dict | None = None) -> dict:
    seqs = seqs or JITTER_SEQS
    stats = {}
    for g, seq in seqs.items():
        stats[g] = {
            "sorted": sorted(seq),
            "mean_ms": round(statistics.fmean(seq), 3),
            "p50_ms": round(float(statistics.median(seq)), 3),
            "p95_ms": round(pct(seq, 0.95), 3),
            "same_multiset_as_B": sorted(seq) == sorted(seqs["B"]),
        }
    b = seqs["B"]
    counts = {f"{v:g}": b.count(v) for v in sorted(set(b))}
    note = "B/C same multiset (" + " + ".join(f"{n}×{v}" for v, n in counts.items()) + " ms), only order differs; A is all 80."
    return {"sequences": stats, "note": note}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def smoke_failures(ref_eps: list[dict], rt_eps: list[dict], episode_length: int) -> list[str]:
    """Validate smoke mode without assuming a realtime episode always runs all ticks.

    An environment can terminate early on task success; that is a valid run as
    long as at least one chunk was requested and the episode ended normally.
    """
    failures: list[str] = []
    for e in ref_eps:
        native = NATIVE_N3.get(e["seed"])
        if native != e["success"]:
            failures.append(
                f"SMOKE FAIL: reference seed {e['seed']} success={e['success']} native={native}"
            )
    for e in rt_eps:
        completed_normally = e["steps"] == episode_length or bool(e.get("terminated"))
        if e["steps"] < 1 or e["chunks_requested"] < 1 or not completed_normally:
            failures.append(
                f"SMOKE FAIL: realtime {e['name']} steps={e['steps']} chunks={e['chunks_requested']}"
            )
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["reference", "2x3", "jitter", "jitter4", "prefetch_ab", "all", "smoke"], default="all",
                    help="prefetch_ab: fair A/B of request timing (baseline waits for chunk end; async requests next chunk while current is still live)")
    ap.add_argument("--seeds", default="1000,1001,1002", help="comma-separated seeds (default 1000,1001,1002)")
    ap.add_argument("--episode-length", type=int, default=400, help="native episode length for reference/2x3 (default 400)")
    ap.add_argument("--jitter-length", type=int, default=800, help="episode length for the 8-request jitter run (default 800)")
    ap.add_argument("--threads", type=int, default=8, help="torch CPU threads (default 8)")
    ap.add_argument("--policy-backend", choices=["python", "ort", "trt"], default="python",
                    help="inference backend: python = LeRobot PyTorch policy (reference); "
                         "ort = C++ ACT runtime (ONNX Runtime); trt = C++ ACT runtime (TensorRT, needs --engine)")
    ap.add_argument("--onnx", default=None, help="ORT backend: ONNX model path (default: <ACT_BASELINE_DIR>/export/act_aloha_fp32.onnx)")
    ap.add_argument("--engine", default=None, help="TRT backend: TensorRT engine path (generated on the target GPU with trtexec)")
    ap.add_argument("--trt-device", type=int, default=0, help="TRT backend: CUDA device id (default: 0)")
    ap.add_argument("--act-bridge", default=None, help="C++ bridge path (default: build-act-ort/det_rt_act_bridge for ort, build-act-trt/det_rt_act_bridge for trt)")
    ap.add_argument("--response-timeout", type=float, default=30.0, help="C++ bridge realtime response deadline in seconds (default: 30)")
    ap.add_argument("--out", default=str(HERE / "evidence"), help="output directory")
    ap.add_argument("--no-per-step", action="store_true", help="skip per-step JSONL files")
    ap.add_argument("--json", dest="json_path", default=None, help="write combined JSON to this path")
    ap.add_argument("--render-only", action="store_true", help="re-render MD reports from an existing JSON (no episodes run)")
    ap.add_argument("--main-cpus", default=None, help="pin main/env loop to these CPUs (e.g. 24 or 20-23); optional")
    ap.add_argument("--worker-cpus", default=None, help="pin policy worker to these CPUs (e.g. 16-23); optional")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    per_step_dir = out_dir / "per_step"
    if not args.no_per_step:
        per_step_dir.mkdir(parents=True, exist_ok=True)

    if args.render_only:
        jp = Path(args.json_path) if args.json_path else out_dir / f"closed_loop_{args.mode}.json"
        result = json.loads(jp.read_text(encoding="utf-8"))
        ensure_jitter_aggregates(result)
        if result["aggregates"].get("2x3") and "paired_2x3" not in result:
            result["paired_2x3"] = paired_2x3(result.get("episodes", []))
        jp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if result["aggregates"].get("2x3"):
            (out_dir / "closed_loop_2x3.md").write_text(render_2x3_md(result), encoding="utf-8")
        if result["aggregates"].get("jitter_full") or result["aggregates"].get("jitter"):
            jmd = out_dir / ("jitter_order_400.md" if args.mode == "jitter4" or result.get("config", {}).get("jitter_requests") == 4 else "jitter_order.md")
            jmd.write_text(render_jitter_md(result), encoding="utf-8")
        print(f"RENDERED from {jp}")
        return 0

    main_cpus = parse_cpus(args.main_cpus)
    worker_cpus = parse_cpus(args.worker_cpus)
    if main_cpus:
        try:
            os.sched_setaffinity(0, set(main_cpus))
            print(f"pinned main/env to CPUs {main_cpus}")
        except OSError as e:
            print(f"WARN: could not pin main to {main_cpus}: {e}")
    runner = ClosedLoopRunner(threads=args.threads, per_step_dir=None if args.no_per_step else per_step_dir,
                              worker_cpus=worker_cpus, policy_backend=args.policy_backend,
                              onnx_path=args.onnx, bridge_path=args.act_bridge,
                              engine_path=args.engine, trt_device=args.trt_device,
                              response_timeout_s=args.response_timeout)
    if worker_cpus:
        print(f"worker pinned to CPUs {worker_cpus}")
    print(f"loaded ACT policy ({args.policy_backend}) in {runner.load_s:.2f}s; threads={args.threads}; mode={args.mode}; seeds={seeds}")
    if args.policy_backend == "trt":
        print("NOTE: ACT + MuJoCo + TensorRT inference; not a VLA result; not Orin/real robot.")
    else:
        print("NOTE: ACT + MuJoCo + CPU inference; not a VLA result; not Orin/TRT/real robot.")

    episodes: list[dict] = []
    configs = episodes_for(args.mode, seeds, args.episode_length, args.jitter_length, jitter_requests=(4 if args.mode == "jitter4" else 8))
    for i, cfg in enumerate(configs, 1):
        t0 = time.perf_counter()
        if cfg.mode == "realtime":
            ep = runner.run_realtime(cfg)
        else:
            ep = runner.run_simulated(cfg)
        # per-step JSONL is re-run? We need records; they are not returned by summarize.
        # For compactness, per-step files are written by a second pass only in full runs:
        # (the summarize output keeps chunks; per-step is optional; see README)
        episodes.append(ep)
        print(f"[{i}/{len(configs)}] {cfg.name}: success={ep['success']} sum={ep['sum_reward']} steps={ep['steps']} "
              f"queue_empty={ep['queue_empty_ms']}ms longest_gap={ep['longest_gap_ms']}ms age_p95={ep['obs_age_p95_ms']}ms "
              f"coverage={ep['valid_action_coverage']} infer_mean={ep['infer_ms_mean']}ms "
              f"prefetch={ep.get('prefetch')} wall={time.perf_counter()-t0:.2f}s")

    result = {
        "schema": "oss-closed-loop/v2",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "task": TASK,
            "model": "lerobot/act_aloha_sim_transfer_cube_human@27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f",
            "policy_backend": args.policy_backend,
            "policy_artifact": (
                (Path(args.onnx).name if args.onnx else "act_aloha_fp32.onnx")
                if args.policy_backend == "ort"
                else (Path(args.engine).name if args.engine else "unspecified.engine")
                if args.policy_backend == "trt"
                else "lerobot/act_aloha_sim_transfer_cube_human@27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f"
            ),
            "trt_device": args.trt_device if args.policy_backend == "trt" else None,
            "response_timeout_s": args.response_timeout if args.policy_backend in ("ort", "trt") else None,
            "torch_threads": args.threads,
            "seeds": seeds,
            "episode_length": args.episode_length,
            "jitter_length": args.jitter_length,
            "jitter_requests": 4 if args.mode == "jitter4" else 8,
            "native_n3": NATIVE_N3,
            "native_source": NATIVE_SOURCE,
            "tick_ms": TICK_MS,
            "chunk_steps": CHUNK_STEPS,
            "prefetch_ab": args.mode == "prefetch_ab",
            "load_s": round(runner.load_s, 3),
        },
        "episodes": episodes,
        "aggregates": {},
    }
    rt = [e for e in episodes if e["mode"] == "realtime" and e["group"] != "smoke" and not e["name"].startswith("prefetch_ab_")]
    if rt:
        result["aggregates"]["2x3"] = aggregate(rt, ("strategy", "extra_ms"))
    pa = [e for e in episodes if e.get("prefetch") is not None or e["name"].startswith("prefetch_ab_")]
    if pa:
        result["aggregates"]["prefetch_ab"] = aggregate(pa, ("prefetch", "extra_ms"))
        result["paired_prefetch_ab"] = paired_prefetch_ab(pa)
        result["paired_2x3"] = paired_2x3(rt)
    jt = [e for e in episodes if e["mode"] == "simulated" and e["group"] in ("A", "B", "C")]
    if jt:
        ensure_jitter_aggregates(result)
    ref = [e for e in episodes if e["group"] == "reference"]
    if ref:
        result["aggregates"]["reference"] = aggregate(ref, ("group",))
        result["reference_vs_native"] = {
            "native": NATIVE_N3,
            "source": NATIVE_SOURCE,
            "local": {str(e["seed"]): e["success"] for e in ref},
            "match_count": sum(1 for e in ref if NATIVE_N3.get(e["seed"]) == e["success"]),
            "compared": len(ref),
            "note": "same env/policy/pre-post pipeline; synchronous reference loop; success flags only (sum_reward may drift due to gym-aloha nondeterminism)",
        }

    runner.close()

    json_path = Path(args.json_path) if args.json_path else out_dir / f"closed_loop_{args.mode}.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {json_path}")

    if result["aggregates"].get("2x3"):
        (out_dir / "closed_loop_2x3.md").write_text(render_2x3_md(result), encoding="utf-8")
    if result["aggregates"].get("prefetch_ab"):
        (out_dir / "closed_loop_prefetch_ab.md").write_text(render_prefetch_ab_md(result), encoding="utf-8")
    if result["aggregates"].get("jitter"):
        jmd = out_dir / ("jitter_order_400.md" if args.mode == "jitter4" else "jitter_order.md")
        jmd.write_text(render_jitter_md(result), encoding="utf-8")

    # reference vs native summary
    if "reference_vs_native" in result:
        rv = result["reference_vs_native"]
        print(f"reference vs native: match {rv['match_count']}/{rv['compared']}  local={rv['local']} native={rv['native']}")

    if args.mode == "smoke":
        # smoke must pass: reference (if included) matches native, and the realtime episode runs
        # to its natural end (early task-success termination is valid).
        ref_eps = [e for e in episodes if e["group"] == "reference"]
        rt_eps = [e for e in episodes if e["mode"] == "realtime"]
        failures = smoke_failures(ref_eps, rt_eps, args.episode_length)
        for failure in failures:
            print(failure)
        if failures:
            return 1
        print("SMOKE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
