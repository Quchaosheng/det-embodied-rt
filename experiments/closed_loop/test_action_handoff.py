#!/usr/bin/env python3
"""动作块有效期边界回归（不需要模型 / venv / numpy）。

覆盖：恰好到期（第 99/100/101 拍）、跨回合迟到、timestamped 陈旧前缀、
baseline 顺序执行、未知策略；以及用假环境/假 worker 直接跑真实 `run_realtime`
循环，确认第 100/101 拍就绪的块不会被当成第 0 步执行。
运行：python3 test_action_handoff.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

from action_handoff import is_chunk_live, select_step

PASS = 0


def check(name: str, cond: bool) -> None:
    global PASS
    if not cond:
        print(f"[FAIL] {name}")
        raise SystemExit(1)
    print(f"[PASS] {name}")
    PASS += 1


class _Arr(list):
    """最小数组替身：只覆盖 run_closed_loop 实时循环用到的方法。"""

    def copy(self):
        return _Arr(self)

    def __getitem__(self, idx):
        if idx is None:
            return self
        value = super().__getitem__(idx)
        return _Arr(value) if isinstance(value, list) else value

    def astype(self, dtype=None):
        return self

    def __sub__(self, other):
        return _Arr([a - b for a, b in zip(self, other)])

    def __abs__(self):
        return _Arr([abs(x) for x in self])

    def all(self):
        return all(self)


class _FakeEnv:
    def __init__(self, episode_length: int):
        self.episode_length = episode_length

    def reset(self, seed=None):
        return {"observation.state": [_Arr([0.0] * 14)]}, {}

    def call(self, name):
        return ["task"]

    def step(self, action):
        state = _Arr([float(x) for x in action])
        return {"observation.state": [state]}, _Arr([0.0]), _Arr([False]), _Arr([False]), {"is_success": [False]}


class _FakeWorker:
    """发送后第 `ready_tick + 1` 次 poll 就绪，模拟推理在指定拍才返回。"""

    def __init__(self, ready_tick: int):
        self.ready_after_polls = ready_tick + 1
        self.polls = 0
        self.outstanding = False

    def send(self, obs, task, **_kwargs):
        self.outstanding = True
        self.polls = 0

    def poll(self, timeout):
        self.polls += 1
        return self.outstanding and self.polls >= self.ready_after_polls

    def recv(self, **_kwargs):
        self.outstanding = False
        return ("ok", [_Arr([0.0] * 14) for _ in range(100)], 1.0)

    def close(self):
        pass


def _install_stubs() -> None:
    """在导入 run_closed_loop 前替换 numpy/torch/lerobot，测试不需要真实依赖。"""
    baseline = os.environ.get("ACT_BASELINE_DIR")
    if not baseline or not Path(baseline).is_dir():
        stub = Path(tempfile.mkdtemp(prefix="act-baseline-stub-")) / "export"
        stub.mkdir(parents=True)
        os.environ["ACT_BASELINE_DIR"] = str(stub.parent)
    np_stub = types.ModuleType("numpy")
    np_stub.ndarray = _Arr
    np_stub.float32 = float
    np_stub.isfinite = lambda value: _Arr([True] * len(value))
    np_stub.abs = lambda value: abs(value)
    np_stub.mean = lambda value: sum(value) / len(value)
    sys.modules["numpy"] = np_stub
    sys.modules["torch"] = types.ModuleType("torch")

    lerobot = types.ModuleType("lerobot")
    lerobot.__path__ = []
    sys.modules["lerobot"] = lerobot
    for pkg in ("configs", "configs.policies", "envs", "envs.configs", "envs.factory", "envs.utils",
                "policies", "policies.act", "policies.act.modeling_act", "policies.factory"):
        module = types.ModuleType(f"lerobot.{pkg}")
        module.__path__ = []
        sys.modules[f"lerobot.{pkg}"] = module
    for name, attrs in {
        "lerobot.configs.policies": {"PreTrainedConfig": type("PreTrainedConfig", (), {})},
        "lerobot.envs.configs": {"AlohaEnvConfig": type("AlohaEnvConfig", (), {})},
        "lerobot.envs.factory": {"make_env": lambda *a, **k: {}},
        "lerobot.envs.utils": {"prepare_canonical_observation": lambda obs: obs},
        "lerobot.policies.act.modeling_act": {"ACTPolicy": type("ACTPolicy", (), {})},
        "lerobot.policies.factory": {"make_pre_post_processors": lambda *a, **k: (None, None)},
    }.items():
        for key, value in attrs.items():
            setattr(sys.modules[name], key, value)


def _run_realtime(strategy: str, ready_tick: int) -> dict:
    _install_stubs()
    import run_closed_loop as cl

    cl.TICK_MS = 0.0  # 去掉真实 20ms 睡眠，测试只验证选步与过期边界
    runner = cl.ClosedLoopRunner.__new__(cl.ClosedLoopRunner)
    runner.response_timeout_s = 30.0
    runner.worker = _FakeWorker(ready_tick)
    runner.per_step_dir = None
    runner.verbose = False
    captured: list[dict] = []
    runner._write_per_step = lambda cfg, records: captured.extend(records)
    episode_length = 110
    runner._envs = {episode_length: _FakeEnv(episode_length)}
    cfg = cl.EpisodeConfig(name=f"boundary_{strategy}_{ready_tick}", mode="realtime", strategy=strategy,
                           seed=0, episode_length=episode_length, extra_ms=0.0, request_period=100)
    summary = runner.run_realtime(cfg)
    summary["_records"] = captured
    return summary


def _records(summary: dict) -> list[dict]:
    return summary["_records"]


def test_runner_wiring() -> None:
    # 第 99 拍就绪：两种策略都应执行（baseline 第 0 步；timestamped 第 99 步）。
    for strategy, step in (("baseline", 0), ("timestamped", 99)):
        summary = _run_realtime(strategy, ready_tick=99)
        rec = _records(summary)
        check(f"{strategy}: runner applies step at tick 99", rec[99]["status"] == "applied" and rec[99]["step_index"] == step)
        check(f"{strategy}: tick 100 fail-closed after expiry", rec[100]["status"] == "fail_closed")

    # 第 100/101 拍才就绪：块已过期，任何策略都不许执行第 0 步。
    for ready_tick in (100, 101):
        for strategy in ("baseline", "timestamped"):
            summary = _run_realtime(strategy, ready_tick=ready_tick)
            rec = _records(summary)
            check(f"{strategy}: ready at tick {ready_tick} rejected (no step applied)",
                  rec[ready_tick]["status"] == "fail_closed" and rec[ready_tick]["step_index"] is None)
            check(f"{strategy}: ready at tick {ready_tick} counted as expired chunk",
                  summary["expired_chunks_rejected"] == 1)
            check(f"{strategy}: ready at tick {ready_tick} counted as overdue request",
                  summary["inference_overdue_requests"] >= 1)


def test_smoke_validation() -> None:
    _install_stubs()
    import run_closed_loop as cl

    ref_ok = [{"seed": 1001, "success": True}]
    early_success = [{"name": "smoke", "steps": 234, "chunks_requested": 3, "terminated": True}]
    check("smoke: early task-success termination accepted", cl.smoke_failures(ref_ok, early_success, 400) == [])
    early_stop = [{"name": "smoke", "steps": 2, "chunks_requested": 1, "terminated": False}]
    check("smoke: unexplained early stop rejected", len(cl.smoke_failures(ref_ok, early_stop, 400)) == 1)


def main() -> int:
    # 第 99 拍仍有效，第 100 拍（恰好到期）与第 101 拍必须 fail-closed。
    for strategy in ("baseline", "timestamped"):
        check(
            f"{strategy}: tick 99 valid",
            select_step(strategy, request_tick=0, tick=99, baseline_idx=0) == (99 if strategy == "timestamped" else 0),
        )
        check(
            f"{strategy}: tick 100 exactly expired is rejected",
            select_step(strategy, request_tick=0, tick=100, baseline_idx=0) is None,
        )
        check(
            f"{strategy}: tick 101 expired is rejected",
            select_step(strategy, request_tick=0, tick=101, baseline_idx=0) is None,
        )

    # baseline 从第 0 步顺序推进；到期后即使还有剩余步也不能执行。
    check(
        "baseline: sequential steps 0,1,2",
        [select_step("baseline", 10, 10 + i, i) for i in (0, 1, 2)] == [0, 1, 2],
    )
    check("baseline: no step after expiry", select_step("baseline", 10, 110, 100) is None)

    # timestamped 直接映射到 step = tick - request_tick，支持跳过陈旧前缀。
    check("timestamped: stale prefix skipped", select_step("timestamped", 10, 14, 0) == 4)
    check("timestamped: last valid step 99", select_step("timestamped", 10, 109, 0) == 99)
    check("timestamped: step 100 rejected", select_step("timestamped", 10, 110, 0) is None)

    # 跨回合/迟到结果：request 0 的块在第 150 拍才可用，仍必须拒收；
    # 第 100 拍发起的新块只在自己的窗口内有效。
    check("cross-episode: late chunk from request 0 rejected", not is_chunk_live(0, 150))
    check("cross-episode: late chunk cannot be applied", select_step("baseline", 0, 150, 0) is None)
    check("next request: tick 100 live", is_chunk_live(100, 100))
    check("next request: tick 199 still live", is_chunk_live(100, 199))
    check("next request: tick 200 expired", not is_chunk_live(100, 200))

    # 未知策略必须显式报错，不能默默按 baseline 处理。
    try:
        select_step("typo", 0, 0, 0)
    except ValueError:
        check("unknown strategy rejected", True)
    else:
        check("unknown strategy rejected", False)

    test_runner_wiring()
    test_smoke_validation()
    test_async_prefetch()

    print(f"ALL PASS ({PASS} checks)")
    return 0


# --- async prefetch (opt-in) regression -------------------------------------
class _DelayedWorker:
    """Ready after `latency_ticks` poll() calls after each send; records every send."""

    def __init__(self, latency_ticks: int):
        self.ready_after_polls = latency_ticks + 1
        self.polls = 0
        self.outstanding = False
        self.sent = 0
        self.sent_while_busy = 0

    def send(self, obs, task, **_kwargs):
        if self.outstanding:
            self.sent_while_busy += 1
        self.outstanding = True
        self.polls = 0
        self.sent += 1

    def poll(self, timeout):
        self.polls += 1
        return self.outstanding and self.polls >= self.ready_after_polls

    def recv(self, **_kwargs):
        self.outstanding = False
        return ("ok", [_Arr([float(self.sent)] * 14) for _ in range(100)], 1.0)

    def close(self):
        pass


def _run_prefetch(strategy: str, latency_ticks: int, episode_length: int = 410,
                  request_period: int = 100) -> tuple[dict, _DelayedWorker, list[dict]]:
    _install_stubs()
    import run_closed_loop as cl

    cl.TICK_MS = 0.0
    runner = cl.ClosedLoopRunner.__new__(cl.ClosedLoopRunner)
    runner.response_timeout_s = 30.0
    runner.worker = worker = _DelayedWorker(latency_ticks)
    runner.per_step_dir = None
    runner.verbose = False
    captured: list[dict] = []
    runner._write_per_step = lambda cfg, records: captured.extend(records)
    runner._envs = {episode_length: _FakeEnv(episode_length)}
    cfg = cl.EpisodeConfig(name=f"prefetch_{strategy}_{latency_ticks}", mode="realtime", strategy=strategy,
                           seed=0, episode_length=episode_length, extra_ms=0.0, request_period=request_period,
                           prefetch="async")
    summary = runner.run_realtime(cfg)
    return summary, worker, captured


def test_async_prefetch() -> None:
    _install_stubs()
    import run_closed_loop as cl

    # With zero latency the request for chunk B is issued at tick 60 (lead=40 before
    # chunk A's window ends at 100) while chunk A is still live, and B is applied at once.
    summary, worker, rec = _run_prefetch("timestamped", latency_ticks=0)
    request_ticks = [c["request_tick"] for c in summary["chunks"]]
    check("prefetch: next request issued while current chunk still live",
          request_ticks[:3] == [0, 60, 120] and worker.sent_while_busy == 0)
    check("prefetch: tick 60 applies new chunk from request tick 60", rec[60]["status"] == "applied"
          and rec[60]["request_tick"] == 60 and summary["prefetch"] is True)
    check("prefetch: superseded chunk counted instead of expired",
          summary["chunks_superseded"] >= 1 and summary["chunks_expired"] == 0)
    check("prefetch: no queue-empty ticks when inference finishes in time", summary["fail_closed_ticks"] == 0)
    check("prefetch: chunk ready at its own request tick",
          all(c["ready_tick"] == c["request_tick"] for c in summary["chunks"]))

    # A slow inference (120 ticks) overlaps execution of chunk A: the request is
    # issued at tick 100 but does not arrive before chunk A expires at tick 200.
    # The old baseline would only request at tick 200; with prefetch the request
    # went out at tick 100, so a 120-tick latency finishes at tick 220 -> it is
    # still expired/rejected (no stale action ever applied), but the request
    # started earlier. This is the "prefetch did not help enough" case.
    summary, worker, rec = _run_prefetch("timestamped", latency_ticks=120, episode_length=430)
    check("prefetch slow: no stale chunk ever applied",
          all(r["status"] == "fail_closed" or r["request_tick"] is not None and r["tick"] < r["request_tick"] + 100
              for r in rec))
    check("prefetch slow: chunk B arrived expired and was rejected", summary["expired_chunks_rejected"] >= 1)

    # Mid latency: the async strategy issues chunk B's request while chunk A is still
    # inside its lifetime (tick 60 < 0+100), so when A expires at tick 100 the request
    # is already 40 ticks old and B arrives at tick 90... but B's request_tick=60 means
    # its valid window is [60,160); with 30-tick latency it is applied from tick 90 on.
    mid_summary, _, mid_rec = _run_prefetch("timestamped", latency_ticks=30, episode_length=300,
                                            request_period=100)
    check("prefetch mid: requests issued while current chunk still live",
          mid_summary["requests_sent"] >= 4 and mid_summary["fail_closed_ticks"] == 30)
    check("prefetch mid: every applied tick lies inside its chunk's valid window",
          all(r["status"] != "applied" or r["tick"] < r["request_tick"] + 100 for r in mid_rec))
    check("prefetch mid: no failure after first chunk arrives",
          all(r["status"] == "applied" for r in mid_rec if r["tick"] >= 30))

    # Ablation on the same fake worker: without prefetch the same request_period=60 and
    # 30-tick latency produces more queue-empty ticks (only one request per 60 ticks, no overlap).
    _install_stubs()
    runner = cl.ClosedLoopRunner.__new__(cl.ClosedLoopRunner)
    runner.response_timeout_s = 30.0
    runner.worker = _DelayedWorker(30)
    runner.per_step_dir = None
    runner.verbose = False
    captured: list[dict] = []
    runner._write_per_step = lambda cfg, records: captured.extend(records)
    runner._envs = {300: _FakeEnv(300)}
    cfg = cl.EpisodeConfig(name="baseline_100", mode="realtime", strategy="timestamped", seed=0,
                           episode_length=300, extra_ms=0.0, request_period=100, prefetch=None)
    baseline = runner.run_realtime(cfg)
    check("prefetch ablation: fewer queue-empty ticks than non-prefetch",
          mid_summary["fail_closed_ticks"] < baseline["fail_closed_ticks"])


if __name__ == "__main__":
    sys.exit(main())
