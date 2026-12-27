"""动作块有效期契约（纯标准库，方便离线回归测试）。

契约：请求于 `request_tick` 发起，动作块只在
`[request_tick, request_tick + chunk_steps)` 这些 tick 上有效（hold_last=0）。
第 `request_tick + chunk_steps` 拍及以后，块已过期，任何策略都不得再使用。

两种交接策略共用同一条有效期边界：
- `timestamped`：按 `tick - request_tick` 选步，跳过陈旧前缀；
- `baseline`：从第 0 步顺序执行，直到块到期。
"""
from __future__ import annotations

DEFAULT_CHUNK_STEPS = 100


def is_chunk_live(request_tick: int, tick: int, chunk_steps: int = DEFAULT_CHUNK_STEPS) -> bool:
    """块在 [request_tick, request_tick + chunk_steps) 内有效。"""
    return 0 <= tick - request_tick < chunk_steps


def select_step(
    strategy: str,
    request_tick: int,
    tick: int,
    baseline_idx: int,
    chunk_steps: int = DEFAULT_CHUNK_STEPS,
) -> int | None:
    """返回该 tick 应执行的步号；块已过期或步号越界时返回 None（fail-closed）。"""
    if strategy not in ("baseline", "timestamped"):
        raise ValueError(f"unknown handoff strategy: {strategy}")
    if not is_chunk_live(request_tick, tick, chunk_steps):
        return None
    step = tick - request_tick if strategy == "timestamped" else baseline_idx
    return step if 0 <= step < chunk_steps else None
