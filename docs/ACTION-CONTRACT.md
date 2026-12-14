# 动作块时间契约（ACTION-CONTRACT）

对应规划文档 §04「第一个必须讲清的时间问题」、§05「先修已有证据缺口」与 P0「时间契约与测试」、
§14 的纸上练习。实现：`include/det_rt/rtc_controller.hpp`；确定性演示：`src/det_rt_timeline_demo.cpp`；
回归测试：`tests/test_core.cpp` 里 `test_rtc_controller`、`test_time_contract_50hz`、
`test_late_chunk_rejected`、`test_old_generation_and_invalid_chunks`、`test_timeout_and_clock_backwards`、
`test_continuous_vs_outage_timeline`、`test_paper_exercise_ages`、`test_zero_alloc_steady_state`。

**一句话契约：动作块不是"最近收到的就照第 0 步执行"，而是带参考时刻、策略步长、步数和有效期的时标数据；
控制环在每次伺服拍按实际应用时刻选步；块在 ready 时已过期就必须拒收，旧块到有效期终点就失效，末项默认不保持。**

## 1. 两个周期与三个时刻

| 名字 | 字段 | 含义 | 50Hz 例子 |
|---|---|---|---|
| 策略动作步长 | `Chunk::step_period_ns` | 一个策略动作步覆盖的时长；第 `s` 步代表 `[start + s·P, start + (s+1)·P)` | `P = 20 ms`（50Hz 策略） |
| 伺服周期 | `tick(..., servo_period_ns, ...)` | 控制环调用 `tick()` 的节拍；1ms 伺服只是在一个策略步里采样 20 次 | `1 ms` |
| 动作参考时刻 | `Chunk::start_ns` | 第 0 步的参考时刻，应是**观测采集 / 动作起点**，不是推理开始时刻 | `0 ms` |
| 推理开始 | `Chunk::infer_start_ns` | 诊断用；必须 `≤ ready_ns`，不参与选步 | `0 ms` |
| 就绪时刻 | `Chunk::ready_ns` | 控制器可以拿到该块的时刻 | `80 ms` |
| 有效期终点 | 派生 `end_ns` | `start + steps·P + hold_last_ns`，默认 `hold_last_ns = 0` | `1000 ms` |

`Chunk` 还带 `generation`（输出代次，须严格递增）、`source_frame_id`（来源观测帧号）、
`steps`（有效步数 `1..Horizon`，用于缩短实际执行长度）、`hold_last_ns`（显式末项保持，默认 0）。
块内 `q[Horizon][Dof]` 全区域都必须有限；未使用行带 NaN/Inf 也按整块无效处理。

## 2. 选步规则：按实际应用时刻，而不是按推理耗时

```
s = floor((now - start) / step_period)
```

- `now` 是本次 `tick()` 的实际应用时刻；`s` 落在哪个步的有效区间，就应用哪个步。
- `s >= steps` 且仍 `< end` 只可能发生在显式 `hold_last_ns > 0` 的保持区间，此时钳到末步并单独计 `held_ticks`。
- **推理耗时不是信息年龄**。年龄 = `now - start`，包含采集前的排队、推理、交接和步内保持；
  若生产者把 `start_ns` 填成 `infer_start_ns`，排队时间会被隐藏。本契约要求 `start_ns` 填观测采集/动作参考时刻。
- 块未就绪（`now < ready`）或参考起点在未来（`now < start`，预取）时，不应用该块；旧块若仍有效则继续用旧块。

## 3. 50Hz 例子：晚到 80ms 到底发生了什么

策略 50Hz（`P = 20ms`）、50 步/块（覆盖 `0–1000ms`）、伺服 1ms、观测在 `0ms` 采集、推理+交接 `80ms`：

- `80ms / 20ms = 4` 个策略间隔，`80ms / 1ms = 80` 个控制节拍；晚到 80ms **不是**丢弃 80 个动作。
- 0–3 步（0–80ms）已经过去，不再重放；`ready=80ms` 时从**第 4 步**开始，而不是丢掉整块，也不是从第 0 步把机器人往回拽。
- 应用序列：`80ms → 步 4`（覆盖 80–100ms）、`100ms → 步 5`、`120ms → 步 6`、`140ms → 步 7`……
- 第 49 步覆盖 `980–1000ms`；`1000ms` 起块过期，`tick()` 返回 `false` 且**不写 `out`**。
  默认 `hold_last_ns=0` 时末项**不保持**；要保持在块里显式写 `hold_last_ns`（例如 20ms 则覆盖到 1020ms），
  且仍受 `timeout_ns`（若设置）约束。
- 同一拍先处理新块再判断旧块过期：若下一块恰在 `1000ms` ready，`1000ms` 这一拍直接切到新块第 4 步，不出现失败拍。

### 为什么旧实现错

旧实现用 `delay_steps = latency / servo_period` 并把结果 `min(delay_steps, Horizon-1)` 钳到末步。
50 步 × 1ms、延迟 57ms 时，`delay_steps` 被钳到 49，块在 `57ms` 才 ready、有效期只有 `0–50ms`，
旧实现仍返回第 49 步。"末项钳位不代表仍有效"。新契约在 ready 时比较 `now >= end`，直接按 `late` 拒收。

## 4. 纸上练习：80 / 100 / 120 / 140ms

来源：规划文档 §14 第一篇的纸上练习。一块动作来自 `0ms` 采集的观测，策略步长 20ms，推理+交接 80ms，
在 `80、100、120、140ms` 依次应用四个策略步：

| 应用时刻 | 步编号 | 信息年龄 `now - start` |
|---|---|---|
| 80ms | 4 | 80ms |
| 100ms | 5 | 100ms |
| 120ms | 6 | 120ms |
| 140ms | 7 | 140ms |

**首次使用年龄 = 80ms；四步平均年龄 = (80+100+120+140)/4 = 110ms。**
即使期间队列一直有动作，`140ms` 那一步仍然来自 `0ms` 的观测，年龄 140ms；块完整执行到末步时，
第 49 步在 `980–1000ms` 被应用，最坏信息年龄到 `999ms`（连续时间上界 <1000ms）。

### 降低推理延迟 vs 缩短每块实际执行长度

| 做法 | 首次使用年龄 | 四步 80/100/120/140 与均值 110ms | 尾部 / 其他 |
|---|---|---|---|
| 基准 `L=80ms`、`P=20ms`、`N=50` | 80ms | 80/100/120/140，均值 110ms | 末步 980–1000ms，最坏 999ms |
| 降低延迟 `L=80→40ms` | **40ms** | **40/60/80/100，均值 70ms** | 若仍把 50 步用完，末步仍在 980–1000ms，最坏仍约 999ms；降低延迟改变的是首用和早期步的年龄，不自动缩短整块跨度 |
| 缩短每块实际执行长度（只用到第 4 步，即 `80–159ms`） | 80ms（不变） | **80/100/120/140，均值 110ms（不变）** | 尾部从 999ms 降到 159ms；长期均值从约 539.5ms（50 步全程）降到约 119.5ms（每 80ms 换一块、队列不断供） |
| 缩短块覆盖长度 `N=8`（160ms） | 80ms | 80/100/120/140，均值 110ms | 末步 140–160ms，最坏 159ms；要拿满 4 步需覆盖 ≥ `L + 4P = 160ms` |
| 缩得过短 `N=4`（覆盖 80ms） | — | — | `ready=80ms` 恰好等于 `end`，**整块 late 拒收**，一拍都用不了 |

结论（按契约和仿真）：

1. **降低推理延迟**直接改变这两个数：`80→40ms`、均值 `110→70ms`（前提是采集/排队没有同时占掉这 40ms）。
2. **缩短每块实际执行长度**不改变前四步的 `80/100/120/140` 和均值 110ms——只要队列不断供、步长仍是 20ms，
   第 k 个被应用的步仍然比第一步旧 `k·20ms`。它改变的是**尾部/最坏年龄**与**换块频率/长期均值**：
   把最旧的尾部截掉，而不是让第一拍变新。
3. 缩短到覆盖长度 ≤ 延迟时，块到达即过期，必须拒收；这时不是"年龄变好"，而是没有可用动作。
4. 如果采集后还在队列里等（`start` 到 `infer_start` 的排队时间 Q），首用年龄是 `Q + L`；只降 L 不会消掉 Q。

这些数字由 `test_paper_exercise_ages` 断言，`det_rt_timeline_demo` 打印 80/100/120/140 四步。

## 5. 两条时间线：持续供给 vs 中途断供

统一参数：50Hz 策略、50 步/块、`P=20ms`、`start=0` 起的观测、推理 80ms、1kHz 伺服、3 秒 = 3000 拍、
`timeout_ns=0`（只由块有效期决定）、默认 `hold=0`。块只在 `ready` 时刻交给控制器。

### A. 持续供给

每 920ms 请求一块（`1s 覆盖 - 80ms 推理`）：`start = 0/920/1840/2760ms`，`ready = 80/1000/1920/2840ms`。
下一块恰好在前一块到期的 `1000/1920/2840ms` ready。

| 指标 | 值 | 含义 |
|---|---|---|
| `expected_returns` | 3000 | 3000 个伺服拍都期望得到一次决策 |
| `actual_returns` | 2920 | 前 80 拍块未就绪；`80–2999ms` 全部有效 |
| `ticks_no_chunk` | 80 | 启动期 0–79ms 无块就绪，fail-closed |
| `ticks_expired` / 各拒收 | 0 | 持续供给下没有过期、没有 late/old/invalid |
| `chunks_accepted` | 4 | 代次 1–4 依次接受，`last_generation=4` |
| `steps_applied` | 146 | 每块实际用到第 4..49 步（前 3 块各 46 步 + 末块 8 步） |
| `first_age_ns` / `max_age_ns` | 80ms / 999ms | 首次使用年龄 80ms；每块末步最坏 999ms |
| `held_ticks` | 0 | 默认不保持末项 |
| 下游确认 | 2920 条有限指令 = `actual_returns` | 仿真控制环实际收到的指令数；末次应用 2999ms |

前四步仍是 `80/100/120/140ms`（均值 110ms）；`t=980ms` 用第 49 步、`t=999ms` 仍在用（年龄 999ms）、
`t=1000ms` 旧块到期同刻切到新块第 4 步（年龄回到 80ms）。

### B. 中途断供

同样的前两块（`0/920ms` 请求，`80/1000ms` ready），之后不再发块：

- 块 1（`gen=1, start=0`）用到 `999ms`；块 2（`gen=2, start=920`）在 `1000ms` 接续，用到 `1919ms`。
- `1920ms` 块 2 到达有效期终点 → 从这一拍起 `tick()` 返回 `false`；`1920–2999ms` 共 1080 拍 fail-closed。
- 旧块**不再复用**，末项**不保持**；`last_applied_ns=1919ms`、`last_step=49`、`last_generation=2`。

| 指标 | 值 |
|---|---|
| `expected_returns` | 3000 |
| `actual_returns` | 1840（80–1919ms） |
| `ticks_no_chunk` | 80（0–79ms 启动期） |
| `ticks_expired` | 1080（1920–2999ms） |
| `chunks_accepted` | 2 |
| `steps_applied` | 92（两块各 46 步） |
| `max_age_ns` | 999ms |
| 下游确认 | 1840 条有限指令 = `actual_returns` |
| 恒等式 | `expected = actual + no_chunk + expired` → `3000 = 1840 + 80 + 1080` |

**何时接受**：`ready <= now < end`，且代次严格递增、字段合法、数值有限、未超 `timeout_ns`、时间未倒挂。
**何时必须拒收**：`ready` 时已 `now >= end`（late）；代次 ≤ 已接受代次（old）；NaN/Inf 或字段非法（invalid）；
超过 `timeout_ns`（stale）；`tick` 时间回退（clock backwards）；旧块到 `end`（expired）。
任何 `false` 拍都**不写 `out`**，调用方必须走 fail-closed/刹停。

**怎样确认下游真的执行了**：本仓库能提供的是控制环侧证据——`expected/actual`、`steps_applied`、
`last_generation`、`last_step`、`last_applied_ns`、`first/max_age`，以及 demo 里下游循环实际收到的有限指令数
（`downstream_commands == actual_returns`）。**这不是机器人真机执行证据**；真机上还需要 Workbench 记录
"收到 → 采纳 → 应用 → 完成/取消"以及关节状态/任务反馈，才能说动作真的被伺服执行。本仓库没有板端数据。

## 6. 拒收矩阵与计数

| 情形 | 处理 | 计数 |
|---|---|---|
| 持续供给正常 | 接受并按 `floor((now-start)/P)` 选步 | `chunks_accepted`、`steps_applied`、`actual_returns` |
| 块未就绪（在途） | 若旧块有效继续用旧块；否则 fail-closed | `ticks_not_ready`（无旧块时）/ 正常返回（旧块有效时） |
| 启动期无块 | fail-closed，不写 `out` | `ticks_no_chunk` |
| 中途断供 / 块到期 | 到 `end` 立刻失效；之后每拍 fail-closed，不复用 | `ticks_expired`；`last_fail=Expired` |
| 迟到块 `ready >= end` | 整块拒收，绝不返回末项 | `chunks_rejected_late`、`ticks_late` |
| 乱序 / 旧代次 / 重复代次 | 拒收；旧块仍有效则继续 | `chunks_rejected_old` |
| NaN / Inf（任意行、任意关节） | 整块无效拒收；旧块仍有效则继续 | `chunks_rejected_invalid` |
| `step_period=0` / `steps=0` / `steps>Horizon` / `ready<infer_start` | 字段非法拒收 | `chunks_rejected_invalid` |
| 超过 `timeout_ns`（从 ready 起算） | 未接受则拒收；已接受则丢弃并 fail-closed | `chunks_rejected_stale` / `ticks_stale` |
| `tick` 时间回退 | fail-closed，状态不变；时间恢复后继续 | `ticks_clock_backwards` |
| `servo_period_ns = 0` | 配置非法，fail-closed | `ticks_invalid` |
| 预取块 `ready < start` | 等到 `start` 才可用；等待期间旧块有效则继续 | `ticks_not_ready`（无旧块时） |
| 显式 `hold_last_ns > 0` | 末步在 `[start+N·P, end)` 内钳到末步并计数 | `held_ticks` |

具体反例（均有断言，`det_rt_timeline_demo` 打印）：

- **50 步 × 1ms、延迟 57ms**：`start=0`、`ready=57ms`、`end=50ms` → `late` 拒收；10 拍全部 `false`，
  `actual_returns=0`、`chunks_rejected_late=1`、`ticks_late=10`；`out` 不被写。旧实现会返回第 49 步。
- **50Hz、ready=1000ms**：`end=1000ms` → `late` 拒收；`ready=999ms` 时第 49 步仍可用（边界）。
- **50 步 × 20ms、ready=80ms**：`s=floor(80/20)=4` → 从第 4 步起，`first_age=80ms`。
- **旧代次 gen=1 在 gen=2 之后** → `old` 拒收，继续 gen=2；**NaN** → `invalid` 拒收，继续 gen=2。
- **默认 hold=0**：`1000ms` 过期；**显式 `hold_last_ns=20ms`**：`1000–1019ms` 保持 20 拍，`1020ms` 过期。

## 7. 零分配口径：只对有效路径宣称

旧 `test_zero_alloc_steady_state` 用固定 `ready_ns=10ms` 的同一块跑 10 万次 `tick`：第一拍起有效，
到 `timeout=50ms` 后其余全部 fail-closed；按旧逻辑实际只有 **51 拍**返回有效动作（`ready+0..50ms`）。
在那种路径上说"稳态 10 万拍零分配"是不诚实的：它主要测的是 fail-closed 路径。

新测试改成真实持续供给时间线：50Hz/50 步/步长 20ms、推理 80ms、每 920ms 发一块，从首块 ready 的
`80ms` 起跑 `100000` 个 1kHz 伺服拍，并断言：

| 断言 | 值 |
|---|---|
| `returns`（循环内实际返回） | 100000 |
| `expected_returns` / `actual_returns` | 100000 / 100000 |
| `ticks_no_chunk` / `ticks_expired` / 各拒收 | 0 |
| `chunks_accepted` | 109 |
| `steps_applied` | 5000 |
| `first_age_ns` / `max_age_ns` | 80ms / 999ms |
| `operator new` allocations / violations | 0 / 0 |

附加窗口（不是主宣称）：旧代次、NaN、迟到各拒收一次，同时旧块仍有效继续出指令；
3 拍返回都有效且 `operator new` 仍为 0。**零分配只覆盖 `operator new`（含对齐版本）**；
`malloc` 直调由 `tools/` 的 `LD_PRELOAD` 变体在 Linux 上单独自测（`tools/build_guard.sh` 的
`SELFTEST PASS`），默认构建不启用，也不代表 Orin 实测。

## 8. API 摘要

```cpp
template <std::size_t Dof, std::size_t Horizon, std::size_t BlendTicks = 8>
class RtcController {
public:
    struct Chunk {
        std::uint64_t generation, source_frame_id;
        std::uint64_t start_ns, step_period_ns;
        std::uint64_t infer_start_ns, ready_ns, hold_last_ns;
        std::size_t steps;
        std::array<std::array<float, Dof>, Horizon> q;
    };
    void publish(const Chunk&) noexcept;
    bool tick(std::uint64_t now_ns, std::uint64_t servo_period_ns,
              std::uint64_t timeout_ns, std::array<float, Dof>& out) noexcept;
    const Stats& stats() const noexcept;
    std::size_t cursor() const noexcept;
    std::uint64_t generation() const noexcept;
    bool has_active() const noexcept;
    std::uint64_t active_end_ns() const noexcept;
    void reset_stats() noexcept;
};
```

`Stats` 主要字段：`expected_returns`、`actual_returns`、`chunks_received/accepted`、
`chunks_rejected_{late,stale,old,invalid}`、`ticks_{no_chunk,not_ready,expired,stale,late,invalid,clock_backwards}`、
`steps_applied`、`held_ticks`、`last_generation`、`first/last_applied_ns`、`first/max/sum_age_ns`、`last_step`。

## 9. 已知边界（不粉饰）

- 只支持单一时钟域（单调 `now_ns`）；仿真时钟、主机单调时钟、设备时钟的跨域对齐/残差不在本实现内。
- 不插值：策略步在有效区间内保持；跨块用 8 拍余弦窗口从切换瞬间的实际指令过渡。
  `BlendTicks` 按 `tick()` 调用次数推进，要求按伺服周期调用；跳拍调用会把过渡拉长，但选步仍按实际时刻。
- `start_ns`/`ready_ns`/`infer_start_ns` 由生产者填写，控制器只做顺序与有限性检查；采集时间本身无法独立验证。
- `timeout_ns=0` 表示只信块有效期；若生产者声明很长的 `steps`/`hold_last_ns`，控制器会按声明执行，需上层约束。
- 三缓冲是 latest-wins：同一伺服拍之间发布多块时，控制器只看到最新块；被覆盖的中间块不计数也不逐块拒收（生产者若需审计要自己记录）。
- 测试与 demo 都是确定性仿真（虚拟时间），**没有真实 VLA 模型、没有 Orin/板端数字**；
  "下游执行"在仓库内只到"控制环发出有限指令"，没有关节/任务反馈。
- `operator new` 门禁不覆盖 `malloc` 直调；`LD_PRELOAD` 变体仅 Linux 自测。
- 旧实现里的 `delay_steps` 语义已移除；README/ARCHITECTURE 中的旧"前缀冻结"表述已改为"按实际应用时刻选步"。
