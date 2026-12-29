# det-embodied-rt — 跨环境智能体执行运行时（CUA + RUA）

**C++20 跨环境智能体执行运行时（Computer Use and Robot Use）**，服务 Computer Use Agent（CUA，浏览器/桌面操作）与 Robot-Use Agent（RUA，机器人技能）共用的执行管理：上层规划与工具选择可以不确定，交给执行层的生命周期必须可判定——有界调度、明确期限、重复请求不重复执行、取消/过期必须等后端确认、失败与终态结果可追踪。

> 仓库名保留 `det-embodied-rt`。这里统一的是**执行管理协议**（`SkillRequest → SkillResult`），不是底层动作控制：CUA 的点击/键入/页面操作由 CUA 后端实现，RUA 的机器人技能由 RUA 后端实现，两种动作空间不混在一起；**工具授权与参数合法性由 Workbench/策略层负责**，运行时不做授权。旧 ACT/ORT 推理与 RTC 时间契约完整保留，作为可选技能后端与验证路径。

**当前边界**：跨环境技能执行器本身是 C++20 头文件状态机 + 确定性 backend 单测；**已通过编译后的 `det_rt_skill_runner` 子进程与 Workbench 的 `SkillRuntimeGate` 真实联调**（Workbench 的规划/世界仍是 scripted provider + ConsoleWorld，**未接真实 LLM、真实仿真器或机器人/硬件**；未接真实异步后端，无真机证据）。旧 ACT 路径的实测记录只适用于旧路径，详见下文与 [ACT-BACKEND](docs/ACT-BACKEND.md)。完整协议说明见 **[docs/SKILL-PROTOCOL.md](docs/SKILL-PROTOCOL.md)**。

## 跨环境技能执行运行时：CUA/RUA 共用的最小确定性协议（新增）

`include/det_rt/skill_runtime.hpp`（header-only，仅用 C++20 标准库）把「上层提议的技能」和「后端实际执行」隔开，让规划的不确定性不直接进入实时控制：

| 边界 | 内容 |
|---|---|
| 运行时负责 | 有界 FIFO 排队、单在途派发、期限判定、跨领域共享的 `request_id` 去重、取消/过期请求送达与重试、后端终态确认、失败隔离、记录/终态结果/事件查询 |
| 统一协议 | `SkillRequest{request_id, skill_id, deadline_ns, domain}` → `SkillResult{request_id, domain, skill_id, state, result_code, finished_ns, cancel_cause}`。`SkillDomain` = `Unspecified`（默认，兼容既有三字段调用）/ `ComputerUse` / `RobotUse`；`domain` 随请求透传到记录、事件与结果。`result(request_id)` 仅对保留的终态记录返回 `std::optional<SkillResult>` |
| 运行时不做 | 技能规划/选择、**工具授权与参数校验（Workbench/策略层负责）**、重试策略、持久化、线程/锁、真实时钟、技能参数解释、底层动作控制（CUA 动作/机器人关节控制）；不接模型或浏览器，不碰 `RtcController` / `SyntheticEngine` / ACT 引擎 |
| 后端接口 `SkillBackend` | `start(request)`：`true` = 已受理并将异步汇报终态，`false` = 同步拒绝（记 `Failed`，`result_code = kSkillStartRejectedCode`）；`request_cancel(id)`：`true` 只表示取消请求已送达，**不表示已停止**，`false` 时由 `tick()` / `cancel()` 重试。CUA 后端与 RUA 后端都实现此接口 |
| 容量模板参数 | `SkillRuntime<QueueCapacity=8, HistoryCapacity=16, EventCapacity=64>`：排队 ≤ Q；活跃记录（排队 + 在途）永不淘汰；终态记录最多保留最近 H 条；事件日志最多保留最近 E 条（`events_dropped()` 计数）；去重窗口 = 全部活跃记录 + 最近 H 条终态记录 |

### 状态机（终态只由后端报告或从未入队的到期/取消决定）

```
  (无记录) ── submit(now < deadline) ──► Queued
  Queued ── tick(): backend.start() == true ──► Running
  Queued ── tick(now >= deadline) / cancel(now >= deadline) ──► Expired（后端从未收到，cause = Deadline）
  Queued ── cancel(now < deadline) ──► Canceled（后端从未收到，cause = User）
  Queued ── tick(): backend.start() == false ──► Failed（result_code = kSkillStartRejectedCode）
  Running ── tick(now >= deadline) / cancel() ──► CancelRequested（非终态；cause = Deadline / User）
  Running ── report(Canceled)（后端自行停止，cause = None）──► Canceled
  CancelRequested ── report(Canceled) ──► Expired（cause = Deadline）或 Canceled（cause = User）
  Running / CancelRequested ── report(Completed) ──► Completed（即使已请求取消/越过期限，也照实记录）
  Running / CancelRequested ── report(Failed) ──► Failed（记录后端 code）
```

规则逐条（均由 `tests/test_skill_runtime.cpp` 断言）：

- **提交**：`submit(request, now)` 只入队，不启动、不触碰后端；拒绝返回值 `Duplicate` / `Expired` / `QueueFull` 显式可查，优先级 `Duplicate > Expired > QueueFull`。被拒绝且从未入队的提交不建记录、不进去重表，只追加事件（`RejectedDuplicate` / `RejectedExpired` / `RejectedQueueFull`）。去重键 `request_id`、队列容量与在途槽位在 CUA/RUA 间**共享**：同一 id 即使换领域提交也返回 `Duplicate` 且不覆盖原记录；不设领域优先级或配额。
- **超时边界**：`now_ns >= deadline_ns` 即过期（等于也过期，`deadline` 前 1ns 仍有效）。提交时已过期 → `Expired` 拒绝；排队中到期 → `tick()` 扫描整个队列，记 `Expired(cause=Deadline)` 并移出，**绝不交给后端**；运行中到期 → 进入 `CancelRequested(cause=Deadline)` 并调用 `backend.request_cancel()`。排队中用户取消记 `Canceled(cause=User)`。
- **后端的真实报告优先**：已请求取消后到达的 `Completed` / `Failed` 仍按后端报告记 `Completed` / `Failed`（不改写成 `Canceled` / `Expired`；记录保留 `cancel_cause` 与 `finished_ns`，上层可据 `finished_ns >= deadline_ns` 识别迟到完成）。`Completed` / `Failed` / `Canceled` 只接受当前在途 `request_id` 的报告；排队项、非在途、未知 id、终态后的迟到/重复、非法 kind 一律忽略并记 `ReportIgnored`。
- **不自动重试/不自动重放**：`start()` 同步被拒记 `Failed` 并在同一拍尝试下一个；异步 `Failed` 后下一次 `tick()` 继续后面的技能；没有任何自动重试。后端完成确认丢失时，运行时保持 `CancelRequested`（fail-closed），不重发、不把下一个技能当已取消、不自动派发下一个；只有后端确认停止才释放调度器。
- **有界与可查询**：`find(request_id)` 返回保留的 `SkillRecord`（状态、`cancel_cause`、`cancel_delivered`、`submitted_ns` / `started_ns` / `finished_ns`、`result_code`）；`result(request_id)` 只对保留的终态记录返回 `SkillResult`（`Queued` / `Running` / `CancelRequested` / 未知 / 已淘汰返回 `std::nullopt`）；`in_flight()`、`queued()`；`event(i)`（按发生顺序保留最近 `EventCapacity` 条，全局单调 `seq`，含 `domain`）、`event_count()`、`events_dropped()`。终态历史超过 `HistoryCapacity` 时淘汰最旧终态并记 `RecordEvicted`。
- **已知上限**：去重不跨进程、不持久化；终态记录被淘汰后同一 `request_id` 会被当成新请求（有界内存的直接代价，需要更长窗口时调大 `HistoryCapacity` 或由上层持久化去重）；`now_ns` 单调非递减由调用方保证；运行时单线程、不加锁；后端不报告终态就会一直占着在途槽位。

最小用法（完整语义见 [docs/SKILL-PROTOCOL.md](docs/SKILL-PROTOCOL.md) 与头文件注释）：

```cpp
#include "det_rt/skill_runtime.hpp"

class MyBackend final : public det_rt::SkillBackend { /* start / request_cancel */ };

MyBackend backend;
det_rt::SkillRuntime<> rt(backend);                                   // 8 排队 / 16 终态历史 / 64 事件
rt.submit({/*request_id=*/1, /*skill_id=*/7, /*deadline_ns=*/now + 50'000'000,
           det_rt::SkillDomain::ComputerUse}, now);                   // RUA 换成 RobotUse
rt.tick(now);                                                         // 派发到对应后端（Queued -> Running）
rt.report({1, det_rt::SkillReportKind::Completed, 0}, now + 1'000'000);
if (const std::optional<det_rt::SkillResult> result = rt.result(1)) {
    // result->domain == ComputerUse，result->state == Completed，result->result_code == 0
}
```

验证（零第三方依赖、确定性 fake backend、无线程/模型/硬件/墙钟）：

```bash
./build.sh                                        # 同时构建并运行 test_core / test_act_adapter / test_skill_runtime
./build/test_skill_runtime                        # 17 组 / 798 条 CHECK
# 或 CMake 可用时：cmake -S . -B build && cmake --build build && ctest --test-dir build -V
```

覆盖场景：有界 FIFO 队列与三种拒绝优先级、提交/排队/运行三处 `deadline` 边界、运行中过期/用户取消的送达重试与确认、确认前不终态且不派发下一个、完成/失败报告与取消竞态、`start` 同步拒绝与异步失败后调度器继续、重复 `request_id` 在排队/运行/等待确认/终态均不重跑（`id=0` 合法）、终态历史淘汰与去重窗口、事件日志有界有序、排队/未知/不匹配/非法/迟到报告被忽略、确认丢失时不自动重放；以及默认 `domain=Unspecified` 的兼容性、`result()` 仅终态可查、CUA/RUA 共用队列/去重/期限/取消/事件、CUA 取消/失败后 RUA 继续派发（及反向对称）、`domain` 与 `SkillResult` 逐字段审计。

**尚未验证（不要在联调前当成已有能力）**：Workbench 侧走真实 LLM/技能规划器或真实仿真器的闭环、CUA 真实浏览器/桌面后端（截图/DOM/坐标动作均未实现）、RUA 真实机器人/硬件执行与反馈、真实异步执行后端（线程/进程/远程调用，Workbench gate 侧的异步派发不等同于运行时内置线程）、真实时钟与抖动下的期限表现、跨进程去重与持久化、ACT/ORT 后端经 `SkillBackend` 适配、工具授权（属 Workbench/策略层职责，运行时不实现）。与 Workbench 的实际联调仅到 `SkillRuntimeGate` 子进程协议（scripted provider + ConsoleWorld，见 `workbench-mobile-home-robot/apps/rua-console`）。

## 旧 ACT/ORT 路径：可选的技能后端与验证路径（保留，语义未改）

- 旧主线（ACT 推理 + RTC 时间契约 + 合成回归）完整保留，作为跨环境技能执行器（CUA/RUA）的**可选推理后端与验证资产**；本次未修改 `RtcController`、`SyntheticEngine`、ACT 适配器/引擎的语义，也未把 ACT 接入 `SkillRuntime`。
- 不接多模型、不做训练、不做 Web UI、不做模型转换脚本。
- 旧路径只接 1 个模型：公开 ACT 基线（50Hz、100×14 动作块）。**已接入两条路径**：合成/兼容 `SyntheticEngine`（50×14，回归与压测用）
  与 **ACT 路径**（raw RGB 480×640 + state 14 → `ActAdapter` 归一化 → `IActEngine`：**ORT C++ CPU 已实测** / **TensorRT 仅板端** → 反归一化 → 100×14）。
  稳定后再考虑 SmolVLA；换模型只换 `IActEngine`/`IEngine` 的一个实现。
- 旧路径的可判定性质：静态显存可复现、持续供给有效路径 10 万拍 0 堆分配、动作块按实际时刻选步、跨块跳变有上界、到期/超时必然 fail-closed。（以下旧 ACT/ORT 与 RTC 的实测数字均属于这条可选路径，不代表 CUA/RUA 技能执行运行时。）

## 分层（每层都能单独验证）

| 层 | 职责 | 代码 | 怎么验证 |
|---|---|---|---|
| 技能执行层（CUA/RUA 共用，新增） | 有界 FIFO 队列、期限/过期、去重、取消确认、后端终态、`SkillResult` 查询、有界事件与记录 | `skill_runtime.hpp` + `SkillBackend` | `./build/test_skill_runtime`（17 组 / 798 CHECK） |
| 接入层 | 一帧观测：合成 `ObsFrame{frame_id, capture_ns, camera_means[3]}`；ACT `ActObs{raw RGB 480×640 HWC uint8 + raw state[14] + capture_ns}`（真机换 `V4L2`/`dma-buf` 句柄） | `engine.hpp`、`act_adapter.hpp` | 合成路径已跑；**真实 V4L2/dma-buf 未实现**，需板端 |
| 引擎层 | 观测 → 动作块：合成 50×14 / ACT 100×14（归一化→后端→反归一化）；不碰控制环 | `IEngine`/`SyntheticEngine`、`IActEngine`（`OrtActEngine` / `TrtActEngine`） | `./build/det_rt_demo`；ACT：`./build_act.sh` + `det_rt_act_runner --parity/--benchmark/--timeline/--live` |
| 衔接层 | 时间契约（策略步长 vs 伺服周期、按实际时刻选步、有效期/迟到/乱序/NaN 计数）+ 8 拍余弦过渡 + fail-closed；三缓冲 latest-wins | `rtc_controller.hpp` + `triple_buffer.hpp` + `act_chunk_to_rtc()` | `det_rt_timeline_demo` + 7 组时间契约测试；ACT：`--timeline` |
| 执行安全层 | 三阶 Jerk 限幅 + 四态看门狗（急停锁存） | `jerk_limiter.hpp` + `safety_fsm.hpp` | demo + 2 组测试 |
| 资源层 | 静态显存规划、Prefix-KV 复用、分位数、零分配门禁、engine 缓存 | `liveness_arena.hpp` 等 4 个 + `engine_cache.hpp` | 4 组测试 + `det_rt_bench` |

## 架构图

![det 分层架构：合成 50×14 与 ACT 100×14 两条路径共用 1kHz 控制环](docs/diagrams/02-det-architecture.svg)

![时间契约：50Hz/20ms、ACT 100 步、迟到拒收、两条时间线](docs/diagrams/03-time-contract.svg)

> 仓内图源：交付包 `oss/docs/diagrams/src/`（`02-det-architecture.dot`、`03-time-contract.dot`）；本仓 `docs/diagrams/` 为自动复制的 SVG/PNG。
> 其他相关图：`docs/diagrams/01-system-overview.svg`（系统总览）、`docs/diagrams/05-act-pipeline.svg`（ACT 流水线）、`docs/diagrams/06-board-runflow.svg`（板端流程）。
> 重绘：`cd oss/docs/diagrams && ./build.sh`。

## 旧路径 · ACT 后端与板端入口（可选；本机 ORT CPU 已测，TensorRT 仅板端）

- **ACT 后端**：`include/det_rt/act_{aloha_stats,adapter,engine}.hpp`、`src/act_{ort,trt}_engine.cpp`、`src/det_rt_act_runner.cpp`、`src/act_runtime_bridge.cpp`、`build_act.sh`。
  数据流：raw RGB 480×640 HWC uint8 + state 14 → 归一化（ImageNet mean/std + eps 1e-8）→ ORT/TensorRT → `actions[1,100,14]` 归一化 →
  反归一化（x·std+mean，无 eps、不 clip）→ `ActActionChunk`（100×14、20ms/步、2s、hold=0）→ `RtcController<14,100,8>` 1kHz → Safety/Jerk。
  契约、CLI、JSON schema 与实测数字见 **[docs/ACT-BACKEND.md](docs/ACT-BACKEND.md)**。
- **一键构建与运行**（本机 ORT）：

  ```bash
  ./build_act.sh                 # ORT C++（Linux x64/aarch64、macOS arm64/x86_64；首次自动获取到 third_party/，不入库）
                                 # → build-act-ort/{det_rt_act_runner,det_rt_act_bridge} + ctest + parity
  BIN=./build-act-ort/det_rt_act_runner; FIX=tests/fixtures/act
  # ONNX 模型不在仓库：ACT_BASELINE_DIR 或 ../act-baseline、../支撑资料/act-baseline 任一布局自动查找
  MODEL=../act-baseline/export/act_aloha_fp32.onnx
  $BIN --backend ort --model "$MODEL" --fixtures "$FIX" --parity
  $BIN --backend ort --model "$MODEL" --fixtures "$FIX" --benchmark --iterations 20 --warmup 3
  $BIN --backend ort --model "$MODEL" --fixtures "$FIX" --timeline --latency-ms 80 --chunks 4
  $BIN --backend ort --model "$MODEL" --fixtures "$FIX" --live --seconds 5
  ```

- **TensorRT（板端）**：`./build_act.sh --trt --engine PATH`；engine 必须目标机现场用 `trtexec` 构建（fp32 parity / fp16 perf）。
  本机无 GPU/CUDA/TensorRT SDK：**未链接、未运行、未做 CMake TRT 全量构建**；仅对 `act_trt_engine.cpp` 做过头文件级编译检查（见 ACT-BACKEND §8）。
- **板端全流程**：交付包内 [`../board/BOARD-RUNBOOK.md`](../board/BOARD-RUNBOOK.md) 与 `../board/run_board.sh`（00→06）。
  > 该相对链接**仅在本地交付包 `oss/` 内有效**；本仓库单独推 GitHub 时没有 `board/`，板端步骤看 `docs/ACT-BACKEND.md` §7 或交付包。
- 产物与边界：ONNX `../act-baseline/export/act_aloha_fp32.onnx`（131.38 MiB，不入库）、fixtures `tests/fixtures/act/`（8 文件，1.88 MB，入库）；`*.onnx`/`*.engine`/`third_party/`/`build-act*/` 已忽略。
- **常驻推理桥 `det_rt_act_bridge`**：把同一 `ActEngineBase`（ORT/TensorRT）通过 stdin/stdout 二进制协议暴露给外部循环，
  `experiments/closed_loop/` 的 `--policy-backend ort` 用它让仿真消费 C++ Runtime 输出（实测 fixture parity
  `max_abs = 9.69e-7`；协议见 [experiments/closed_loop/README.md](experiments/closed_loop/README.md)）。
  桥默认在 `READY` 前做 1 次零输入完整 `infer()` 预热（`--warmup 0` 可关闭，用于冷启动实验）；
  本机实测首个真实请求 `infer_ms` 从约 89 ms 降到 48–56 ms，稳态约 45 ms（成本移到启动阶段，不减少稳态计算）。
  ORT 输入/输出复用的 A/B 实验为**负结果**（无可测收益，改动未保留），记录见
  [docs/ORT-IO-REUSE-EXPERIMENT.md](docs/ORT-IO-REUSE-EXPERIMENT.md)。

## 跑一遍旧路径 demo（3 秒）

```bash
./build.sh && ./build/det_rt_demo
```

```
det-embodied-rt 端到端演示（30Hz 引擎 → 1kHz 控制环）
  引擎发块      : 45 块（10ms 推理 + 0~2ms 抖动，1.5s 后停发）
  控制环        : 3000 拍，有效 2442 拍，fail-closed 558 拍（expected 3000 / actual 2442）
  时间契约      : 接受 45 块 / 拒收 0（late 0, old 0, invalid 0），末代次 45，末步 49，最大信息年龄 999.9 ms
  包络实测      : max|a| = 6.00 rad/s^2（限 6.0）  max|Δa|/dt = 60.0 rad/s^3（限 60）
  末态          : ESTOP_LATCHED（锁存需显式 acknowledge）
  acknowledge() : 成功复位
```

一次代表性墙钟运行（数字会有少量波动）。引擎线程 1.5 秒后停发，控制环靠旧块在自己声明的有效期内继续跑；
旧块到期（不是靠"末项保持"）后整条链路自己走到 `ESTOP_LATCHED`——这不是断言，是真跑出来的状态机迁移。

```
        ┌──────────── 启动期一次 ────────────┐
        │ plan_static_arena() 区间图着色      │  64 张激活张量 → 一张静态偏移表
        │ StaticBumpAllocator  锁死后禁分配   │  稳态任何再分配 = 违例
        └────────────────┬───────────────────┘
                         ▼
 [推理线程 10–30Hz] ──WaitFreeTripleBuffer──► [控制线程 1kHz]
   Chunk{gen, start_ns, step_period_ns,         RtcController
         steps, ready_ns, q[50][14]}             ├─ 按实际应用时刻选步 s=floor((now-start)/P)
                         │                        ├─ 有效期 end=start+steps·P+hold；到 end 即过期
                         │                        ├─ 8 拍余弦过渡：跨块不跳变
                         │                        └─ late/old/invalid/stale/时钟倒挂 → false（fail-closed）
                         ▼
                 SafetySupervisor   NOMINAL → EXTRAPOLATE → DAMPED_BRAKE → ESTOP_LATCHED
                         ▼
                 JerkLimiter  位置/速度/加速度/加加速度四重包络
```

## 已验证（`./build.sh`：38 组 / 488 条 `CHECK` + 36 条 `CHECK_NEAR`，另加 ACT adapter 单测 64 条 `CHECK` + 9 条 `CHECK_NEAR`，以及 skill runtime 单测 17 组 / 798 条 `CHECK`，全绿；本轮新增的 skill runtime 单测在本机 macOS clang++ 与 g++ 下验证；旧数字与 ACT 后端 ORT CPU 实测另见下）

| 不变量 | 证据 |
|---|---|
| 时间重叠的张量永不共用地址 | `test_arena`：8 张量规划后两两检查（时间重叠 ∧ 内存重叠）恒假 |
| 静态复用真的省显存 | `test_arena`：压缩率 > 50%（bench 实测 83.3%） |
| 零分配只对有效路径宣称 | `test_zero_alloc_steady_state`：50Hz/50 步/20ms、每 920ms 一块的持续供给，10 万拍 `expected=actual=100000`，`operator new=0`；旧固定 `ready_ns` 版本实际只有 51 拍有效，已废弃 |
| 按实际应用时刻选步 | `test_time_contract_50hz`：80ms ready → 第 4 步；80/100/120/140ms 四步均值 110ms；末步 980–1000ms |
| 迟到块必须拒收，不返回末项 | `test_late_chunk_rejected`：50 步×1ms、57ms ready → 整块 `late` 拒收，`actual=0`，末项 42 不返回；50Hz ready=1000ms 边界同样拒收 |
| 末项默认不保持 | `test_time_contract_50hz`：默认 `hold=0` 在 1000ms 过期；显式 `hold_last_ns=20ms` 才保持 20 拍、1020ms 过期 |
| 持续供给 vs 中途断供 | `test_continuous_vs_outage_timeline`：3000 拍里 actual 2920 / 过期 0 vs actual 1840 / 过期 1080；`expected=actual+no_chunk+expired` |
| 乱序/旧代次/NaN·Inf 拒收 | `test_old_generation_and_invalid_chunks`：old/invalid 分别计数；旧块仍有效时继续，不被坏块打断 |
| 超时/时钟倒挂 fail-closed | `test_timeout_and_clock_backwards`：21ms 超时、`now` 回退均返回 `false` 且不写 `out` |
| 三缓冲不撕裂、不阻塞 | `test_triple_buffer_stress`：20 万次双线程 SPSC，读值单调、末值必达最新 |
| 跨块切换有界 | `test_rtc_controller`：90 的指令跳变被 8 拍余弦窗口摊到单拍 < 20 |
| 到期/超时必然刹停 | `test_rtc_controller` / `test_time_contract_50hz`：到有效期终点或超时窗口外 `tick()` 返回 false |
| 四态看门狗只升不降 | `test_safety_fsm`：只能显式 `acknowledge()` 退出急停锁存 |
| 三阶包络不越界 | `test_jerk_limiter`：3000 拍内 \|Δa\| ≤ jmax·dt、\|a\| ≤ amax、\|v\| ≤ vmax |
| 分位数精确 | `test_histogram`：1..1000 的 P50/P99/P99.9 = 501/991/1000 |
| 每个张量用自己的对齐 | `test_arena_alignment`：4096 / 256 / 默认三种混排，偏移都落在各自边界 |
| 前馈真的降低跟踪滞后 | `test_jerk_feedforward`：0.5 rad/s 斜坡上滞后 < 0.02（无前馈约 0.2） |
| 块表与引用计数 | `test_kv_pool`：同前缀共享块、归零进缓存、满了按 LRU 淘汰 |
| **ACT 路径（ORT C++ CPU，本机）** | `--parity`：`dataset_ep0_f0` max_abs `4.76837e-07`、`env_seed1000` `7.45058e-07`，cosine `1.0`，`PARITY PASS`（tol 1e-3）；`--benchmark` 20 次单次运行 p50 `51.7ms` / p99 `56.1ms`（同机多次 p50 约 47–56ms、p99 约 49–61ms，随负载波动，见 ACT-BACKEND §5）；`--timeline --latency-ms 80 --chunks 4`：expected `7760` / actual `7680` / no_chunk `80` / expired `0`，first_age `80ms`、max_age `1999ms`、accepted `4/4`、steps_applied `384`；`--live --seconds 5`：ticks `5000`、actual `4922–4957`（98.4–99.1%，多次示例）；`test_act_adapter` 64 CHECK + 9 CHECK_NEAR（[ACT-BACKEND](docs/ACT-BACKEND.md) §5） |
| **ACT live 实时隔离（2026-12-29，本机 Linux）** | `--live --ctrl-cpu 2 --infer-cpu 3 --mlock --export-trace`：8 s×5 组（绑核/未绑定 × idle/同核 stress-ng 抢占），控制线程全程 `thread_local malloc_guard` 0 次堆分配；绑核 idle tick jitter p99 57.3 µs vs 未绑定 idle 84.5 µs，推理核被抢占时 infer p50 303→581 ms 而控制 p99 仍 55.7 µs；`--timeline` 输出 blend/jerk 4 组合对比；bridge `--transport shm`（双槽 POSIX SHM）round-trip p50 1.44→1.02 ms（mock，仅 IPC）。无 SCHED_FIFO/isolcpus/板端/GPU 证据，详见 [REALTIME-EVIDENCE](docs/REALTIME-EVIDENCE.md) |

## 时间契约：先回答「动作块到底哪一拍有效」

规划文档 §04 的必须讲清项，完整推导与拒收矩阵见 [docs/ACTION-CONTRACT.md](docs/ACTION-CONTRACT.md)。
`tick()` 现在按**实际应用时刻**选步，而不是按推理耗时把 cursor 往后挪：

```
P = step_period_ns（策略步长）   servo = servo_period_ns（伺服周期，1ms）
s = floor((now - start) / P)     有效期 [start, start + steps·P + hold_last_ns)
```

50Hz 策略、50 步/块、步长 20ms、伺服 1ms、观测 0ms 采集、推理 80ms：

- 80ms 是 4 个策略间隔、80 个控制节拍；`ready=80ms` 时从**第 4 步**开始，丢掉已过期的 0–3 步，
  不丢整块、也不从第 0 步重放；
- 四步在 `80/100/120/140ms` 应用，信息年龄分别为 `80/100/120/140ms`，首次 80ms、均值 **110ms**；
- 末步覆盖 `980–1000ms`；`1000ms` 起过期 fail-closed，默认 `hold_last_ns=0` **不保持末项**；
- 50 步 × 1ms、延迟 57ms 的块在 `ready=57ms` 时已越过 `end=50ms` → 整块 `late` 拒收，
  **绝不把 cursor 钳到 49 返回末项**。
- **ACT 路径**：100 步/块、20ms/步、覆盖 `0–2000ms`，`RtcController<14,100,8>`；80ms 就绪同样从**第 4 步**开始，
  末步 `1980–2000ms`，默认 `hold_last_ns=0` 在 `2000ms` 过期。`--timeline --latency-ms 80 --chunks 4` 实测
  `expected=7760 / actual=7680 / no_chunk=80 / expired=0`，`first_age=80ms`、`max_age=1999ms`（[ACT-BACKEND](docs/ACT-BACKEND.md) §5.3）。

纸上练习「降低推理延迟 vs 缩短每块实际执行长度」的答案（`test_paper_exercise_ages` 断言）：

| 做法 | 首次使用年龄 | 四步年龄 / 均值 | 尾部 |
|---|---|---|---|
| 基准 L=80ms, P=20ms, N=50 | 80ms | 80/100/120/140，均值 110ms | 末步 980–1000ms，最坏 999ms |
| 降低推理延迟 L=80→40ms | **40ms** | **40/60/80/100，均值 70ms** | 仍用完 50 步则末步仍在 980–1000ms |
| 缩短实际执行长度（只用到第 4 步） | 80ms | **80/100/120/140，均值 110ms 不变** | 尾部降到 159ms；长期均值约 539.5→119.5ms |
| 缩短块覆盖到 N=4（80ms） | — | — | `ready=80ms == end` → 整块迟到拒收 |

两条时间线（确定性仿真，虚拟时间、无墙钟/随机）：

```bash
./build/det_rt_timeline_demo
```

| 时间线 | expected | actual | 说明 |
|---|---|---|---|
| A 持续供给（每 920ms 一块，下一块恰在前块到期时 ready） | 3000 | 2920 | 启动 80 拍无块；`80–2999ms` 全有效；过期 0、拒收 0；末代次 4；最大年龄 999ms |
| B 中途断供（只发前两块） | 3000 | 1840 | 用到 1919ms；`1920–2999ms` 共 1080 拍过期 fail-closed；旧块不复用、末项不保持 |

「下游真的执行了吗」在仓库里的证据是控制环侧计数：`expected/actual returns`、`steps_applied`、
`last_generation`、`last_step`、`last_applied_ns`，以及 demo 里下游循环收到的有限指令数（= `actual_returns`）。
真机还需要 Workbench 的采纳/应用/完成与关节反馈；本仓库没有板端数据。

## 决策链：七个模块串成一次真闭环

```bash
./build/det_rt_pipeline_demo
```

一次跑的完整输出（真算，不是打印假数据）：

```
[1 传输模型] 固定开销 5.0 us + 每字节 5.000e-05 us（等效 20 GB/s）
[2 图分区  ] 2 段（加速器 2 个算子 / CPU 5 个），估计 281.4 us vs 全 CPU 413.0 us

帧    剩余预算us 准入        量化误   门禁   控制环
12    4500.0      RunReduced  0.0000   Pass   ok      ← 带宽被挤压，降级
30    1000.0      Reject      -        -      -       ← 预算不足

汇总
  帧数      40（满配 36 / 降级 3 / 拒绝 1）
  量化误差  0.000006（等于理论上界 scale/2）
  门禁      Pass 39 / Fail 0
  控制环    成功 39 拍（expected 39 / actual 39，末代次 40）
  批处理    FIFO 1 miss / EDF 0 miss
  端到端P99 19000 us（各段相加口径 23000 us，高估 21%）
```

一条链上每个环节都能单独解释：**搬运多贵 → 哪些算子该上加速器 → 这帧要不要降级 →
量化后还对不对 → 控制环这一拍能不能出**。

## 数值等价门禁：换了推理后端之后，"对不对"要能判定

`parity.hpp` 三个指标一起看，缺一个都会漏：

| 指标 | 抓什么 | 漏掉会怎样 |
|---|---|---|
| `max_abs` | 单点尖峰 | 偶发的大偏差被平均掉 |
| `max_rel` | 小值上的失真 | 关节接近零位时误差被绝对值掩盖 |
| `cosine` | 整体轨迹漂移 | 每点误差都不大，但动作方向已经偏了 |

三态而不是二态：输入有 NaN/Inf 或长度不一致 → `InsufficientEvidence`，
不能因为"没算出差"就当 Pass。

## 动作块量化：传输带宽最直接的优化

`action_codec.hpp` 用对称量化把 50×14 的 float 动作块压成 int16——**直接省一半带宽**。
对称的好处是 0 映射到 0（关节零位不产生偏置），代价是取值范围不对称时浪费一点精度。
误差有硬上界：`scale/2`，测试里验算过。

## 流水线重叠：首帧延迟和稳态周期是两件事

`pipeline.hpp` 把阶段按资源归类（CPU / GPU / BUS），算出两个不同的数：

- **首帧延迟** = 所有阶段串一遍（重叠不减少它）
- **稳态周期** = 每个资源每帧工作量取最大（重叠只改善这个）

实测（`test_pipeline`：采集 CPU 2ms → 推理 GPU 10ms → 控制 CPU 1ms）：

```
串行 13ms | 首帧 13ms | 稳态 10ms（GPU 是瓶颈）| CPU 侧只占 3ms
→ 10ms 周期 = 100Hz；要求 1ms 节拍时直接判定跟不上
```

这条区分很重要：很多人拿"首帧延迟"去估吞吐，或者拿"稳态周期"去承诺首次响应。

## 传输成本模型：把"搬一次要多久"变成两个可优化的数

`transfer_model.hpp` 用最小二乘把实测点拟合成 `t = 固定开销 + 斜率 × bytes`：

- **固定开销**靠减少搬运次数优化（合批、合并小张量）
- **每字节成本**靠减少字节数优化（量化、零拷贝、dtype 收窄）

两者优化手段完全不同，混在一起谈就只会说"传输很慢"。斜率还能反推出等效带宽
（`1e-3 us/byte` = `1 GB/s`，测试里验算过）。

## 引擎产物缓存：版本不匹配不是"慢一点"，是直接失败

`engine_cache.hpp` 对应 TensorRT 的真实行为：序列化 engine 与 **模型、形状、TensorRT
主版本、目标架构、精度** 强绑定，任一不符就必须重建——反序列化版本不匹配的 engine 会
直接报错。判定做成 6 个枚举值而不是 bool，是为了日志能说清"为什么重建"。

## 准入控制：在超时之前降级

`admission.hpp` 用历史分布预测"这次会不会赶不上"：P99 × 安全系数 × 队列深度，
够满配就满配，不够就降级（少步去噪 / 降分辨率），再不够就拒绝。
**故意保守**——1kHz 控制环上，多降级一次只是精度差一点，炸一次是动作块断层。

## 连续批处理：批内并行、批间串行

`batching.hpp` 按 TensorRT-LLM / vLLM 的 in-flight batching 结构实现：每轮把"当前已到达"
的请求拼一批一起跑，跑完立刻开下一轮，不等凑满。代价模型是 `开销 + 批内最慢那个`。

实测（`test_batching`，2 个请求、`max_batch=1`）：

| 策略 | 顺序 | miss |
|---|---|---|
| FIFO | 长任务(500us 截止) → 急任务(50us 截止) | **1** |
| EDF | 急任务 → 长任务 | **0** |

## Roofline 自动标定：别手填 spec

`calibrate.hpp` 从一批实测点反推峰值：取实测达到过的最大带宽与最大算力。
**输出恒为下界**（`lower_bound=true`）——你没跑出更快的，不代表机器更快。
想要真峰值得看 spec 或厂商工具；这个函数的作用是把"凭感觉填"换成"凭数据填"。

## 尾延迟预算：为什么不能把各段 P99 相加

单测构造场景（`test_latency_budget`：两段各 1% 的尖峰，且**不在同一帧**；不是真实模型实测）：

```
q=0.500  真实端到端=20 ns   各段相加=20 ns   高估 0%
q=0.950  真实端到端=20 ns   各段相加=20 ns   高估 0%
q=0.990  真实端到端=210 ns  各段相加=300 ns  高估 43%
```

道理很直接：尖峰错开时，端到端只有一帧同时踩到两边。所以**尾延迟预算必须按帧求和后再取分位**，
不能各段分位相加——后者会让你白留 40% 的余量，或者反过来按错误的预算去砍某一段。

## A/B 检验：别拿两个均值下结论

`ab_test.hpp` 用百分位 bootstrap（默认 2000 次重采样、95% 置信区间、确定性随机源），
区间跨 0 就判"没有证据说明有差异"。延迟数据是长尾的，t 检验在这里前提不成立。

## 确定性回放：先证明行为等价，再谈快慢

`replay_verify.hpp` 把每帧事件链 + 帧号压成 SHA-256 指纹（`sha256.hpp` 是 FIPS 180-4
自实现，用 `"abc"` / 空串 / 448 字节串三个已知向量自测）。三态判定而不是二态：

| 判定 | 含义 |
|---|---|
| `Confirmed` | 指纹逐帧一致 |
| `Refuted` | 有帧不一致，并指出第一处不一致的帧号 |
| `InsufficientEvidence` | 帧数对不上或有空记录——重放不完整，**不能下结论** |

帧号也参与哈希，所以"帧错位但内容相同"会被判 Refuted，不会被误判成一致。

## CPU–GPU 协同：Roofline 定界 + 放置决策 + UMA 争抢实测

三个真东西，不依赖 NVIDIA 卡也能验证：

1. **`roofline.hpp`**：给定机器峰值（带宽 / 算力）与一次计算的实测量，算出算术强度、
   机器平衡点、带宽利用率，判断这段是**带宽受限**还是**算力受限**——决定该去减字节数
   （融合 / 量化 / 零拷贝）还是去优化算子。`test_roofline` 覆盖两种受限类型与非法输入。
2. **`placement.hpp`**：估算「放 CPU」和「放加速器」各自耗时（加速器侧含启动开销 +
   H2D/D2H 往返 + 计算），在能满足截止时间的方案里挑快的。**搬运成本经常吃掉加速比**，
   这就是 CPU–GPU 协同调度最核心的一句话。`test_placement` 覆盖"大搬运留 CPU"、
   "小搬运大算力上加速器"、"只有 CPU 满足截止时间"、"搬运带宽为 0 的加速器永不选中"。
3. **`det_rt_uma_bench`**：早期在 M5 上验证过 UMA 带宽争抢（与 Jetson Orin 同属统一内存架构）。
   当前验证机是 Ubuntu 24.04 x86_64，可重跑但数字与 M5 不同；下面 M5 数字标为历史记录。

```bash
./build/det_rt_uma_bench            # 默认 4 线程风暴 / 3 秒
./build/det_rt_uma_bench 8 3 512    # 8 线程 / 3 秒 / 512 KiB 工作集
```

早期 macOS/M5 一次实跑（历史记录，非当前验证机）：

```
[带宽] 单线程 STREAM（64 MiB 缓冲，read+write）
  1 线程  88.6 GB/s
[带宽] 并发线程（各自 64 MiB，测全机饱和带宽）
  4 线程  115.4 GB/s（合计，每线程 28.9 GB/s）
[Roofline] 以 115.4 GB/s 为上限：搬运 128.0 MiB 的理论下限 = 1.163 ms
[结论] 挤压下反而更快（33%）：这台机器在被压满时升频，DVFS 的收益盖过了带宽争抢的损失
```

**诚实结论**：M5 上的带宽数字（88.6 / 115.4 GB/s）当时可复现；**控制环延迟与"缓存被挤出"的
测量在 macOS 上不可信**——DVFS 升频与调度器噪声都能盖过争抢效应（同一台机器重复跑
P99.9 能差一个量级）。要拿到干净对照，必须上 Linux 并把频率钉死：
`cpupower frequency-set -g performance`。这一点写进了 bench 的输出里，不粉饰。

## 本机实测（Ubuntu 24.04 x86_64 / clang 18，**不是 Orin 数据**）

`./build/det_rt_bench` 一次代表性运行：

```
[arena ] tensors=64  naive=1152.0 MiB  arena=192.0 MiB  compression=83.3%
[rtc   ] 60000 ticks @1kHz  avg=673.6 ns/tick  最差 1000 拍批均=826.4 ns/tick
[rtc   ] 跨块切换单拍最大指令跳变=0.001827 rad（8 拍余弦窗口）
[rtc   ] expected=60000 actual=60000 接受=1818 拒收=0 末代次=1818 最大信息年龄=42.0 ms
[triple] 1000000 publish+consume  38.9 ns/op
[kv    ] 1000000 acquire/release  63.1 ns/op  hit=100.0%  evict=0  cached=48  free=16
[jerk  ] max|da/dt|=56.89 (限 60)  max|a|=4.00 (限 8)  max|v|=1.50 (限 1.5)
[rtc   ] 稳态单拍（持续供给，每 33 拍一块）=236.2 ns/tick
[alloc ] 稳态有效路径 200,000 拍 实际返回=200000  expected=200000  operator new=0  违例=0
```

读法（当前 Linux 机器）：

- 同一二进制连续跑会明显波动：多次实测 avg 674–978 ns/tick、持续供给稳态单拍 152–501 ns/tick、
  triple 39–52 ns/op、kv 50–63 ns/op。只作相对定位，**不要当性能承诺**；更不要跨机器/跨系统直接比。
- `avg` 里包含每 33 拍一次的 2.8KB 块拷贝、700 次 `sin` 造块和 700 个浮点有限性校验，
  不是纯 `tick()` 成本。稳态单拍也按**持续供给**口径（每 33 拍一块），旧版"一块无限复用"的
  5.8 ns 口径在时间契约下已不成立。
- 早期 macOS/M5 的历史数字（avg 61–67 ns/tick、triple 2.2 ns/op、kv 11.9 ns/op）与当前 Linux
  机器整体差一个量级且噪声大，两组数字不能直接对比。

## 构建

```bash
./build.sh                     # 只用 clang++，无需 cmake；依次跑 test_core / test_act_adapter / test_skill_runtime
# 或
cmake -S . -B build && cmake --build build && ctest --test-dir build -V
```

`build.sh` 会编译并直接跑测试；`./build/det_rt_bench` 打印上表；
`./build/det_rt_timeline_demo` 打印持续供给/中途断供两条时间线与拒收矩阵；
`./build/det_rt_pipeline_demo` 打印七模块决策链。
默认 CMake 构建新增 `test_skill_runtime`（ctest 名 `det_rt_skill_runtime`）。

**ACT 后端（可选，默认构建不变）**：

```bash
./build_act.sh                    # ORT C++ CPU：获取/复用 ORT → build-act-ort/ → ctest 3 项 → 自动 parity
./build_act.sh --trt [--engine PATH --tolerance X]   # 板端：需要系统 TensorRT/CUDA；本机无 CUDA 会明确报错退出 1
```

`test_act_adapter` 与 `test_skill_runtime`（均零第三方依赖）默认构建：`./build.sh` 与默认 CMake/ctest 都会跑；`DET_RT_ENABLE_ONNXRUNTIME` 默认 OFF，启用后新增 `det_rt_act_runner`（ORT/TensorRT），核心 38 组回归不变。
推送到 GitHub 后 `.github/workflows/ci.yml` 会用同一条 `./build.sh` 在 ubuntu-24.04 + clang 上复跑。

## 没验证的部分（别当成已完成）

| 项 | 状态 |
|---|---|
| 跨环境智能体执行运行时（`skill_runtime.hpp`，CUA/RUA 协议） | C++20 单线程状态机 + 确定性 backend 单测（17 组 / 798 CHECK）；已通过 `det_rt_skill_runner` 子进程与 Workbench `SkillRuntimeGate` 联调（scripted provider + ConsoleWorld，未接真实模型/仿真器/硬件）；CUA 未接真实浏览器/桌面，未接真实异步后端，无真机或实时期限证据；工具授权不在运行时内 |
| CUDA 12.4+ Green Contexts SM 切片（`sm_partition.hpp`） | 只有 `DET_RT_ENABLE_CUDA=ON` 才编译；本机无 NVIDIA 驱动，**未编译过**，Linux + Orin 上首次构建需核对 CUDA 头文件 |
| TensorRT 真实引擎 | **ACT 路径**：`TrtActEngine`（TensorRT 10 反序列化 .engine + `setTensorAddress` + `enqueueV3`）代码与板端命令已就绪（[ACT-BACKEND](docs/ACT-BACKEND.md) §6–§8），但本机无 GPU/CUDA/TRT SDK：**未链接、未运行、未做 CMake TRT 全量构建**（仅头文件级编译检查）；旧 `examples/tensorrt_engine/` 与 `trt_gpu_allocator.hpp` 仍未编译 |
| Jetson Orin（`aarch64`）实测 | 未做；README 里没有任何 Orin 数字 |
| `V4L2` / `dma-buf` 零拷贝输入 | 未实现（依赖 Linux 相机栈） |
| 进程级 malloc 拦截（`tools/`） | Linux 版 `tools/build_guard.sh` 在本机 Ubuntu 24.04 自测通过（`SELFTEST PASS`）；默认构建不启用；macOS 的 dyld 插桩与自定义 malloc 两条路仍不通（启动期崩溃 / 调用不绑定） |
| 真实 VLA 模型 / 板端动作执行 | ACT 模型已以 ORT CPU 在本机跑通 parity/bench/timeline/live（`ActAdapter` + `RtcController<14,100,8>`），但**尚未与原生 `lerobot-eval` 同 seed 做闭环成功/奖励对照**；没有真机关节/任务反馈；2×3 联合实验未开始 |
| 真实相机 / dma-buf / CAN | 未实现；ACT 输入目前由 fixtures（raw RGB + state）或板端流程提供，不是真实相机零拷贝 |
| Orin / 板端 | 未做；无 Orin/TRT 数字；功耗/温频/EMC 未采集 |
| 跨时钟域对齐（仿真/主机/设备时钟） | 未实现；契约只支持单一单调 `now_ns` 域 |
| 真实引擎接入后的时间契约 | 合成路径 50Hz 回归仍由 `SyntheticEngine` 覆盖；ACT 路径用实测 ORT 延迟跑过 `--timeline`/`--live`；**TRT 引擎的 100 步时间线待板端复跑** |

## 代码地图

| 文件 | 职责 |
|---|---|
| `include/det_rt/skill_runtime.hpp` | 跨环境智能体执行运行时（CUA/RUA 共用协议）：`SkillDomain` / `SkillRequest` / `SkillResult`、有界 FIFO、期限/过期、去重、取消确认、单在途、有界事件与记录（header-only） |
| `docs/SKILL-PROTOCOL.md` | CUA/RUA 共用的 `SkillRequest → SkillResult` 执行管理协议：类型、状态机、domain 行为、容量/去重窗口、测试映射与未验证边界 |
| `tests/test_skill_runtime.cpp` | 跨环境技能执行运行时单测：17 组 / 798 CHECK（含 4 组 CUA/RUA 跨环境测试），确定性 fake backend，无线程/模型/硬件 |
| `include/det_rt/engine.hpp` | 引擎层边界：`ObsFrame` / `ActionChunkOut` / `IEngine` + 无依赖替身 |
| `include/det_rt/roofline.hpp` | Roofline 定界：算术强度 vs 机器平衡点，判断带宽受限还是算力受限 |
| `include/det_rt/placement.hpp` | CPU/加速器放置决策：搬运成本 + 启动开销 vs 截止时间 |
| `include/det_rt/graph_partition.hpp` | 计算图按后端分区（DP + 显存预算修剪），对标 ORT EP / ggml backend sched |
| `include/det_rt/latency_budget.hpp` | 尾延迟预算：端到端 P99 ≠ 各段 P99 之和（单测构造场景高估 43%），按热点帧分解切预算 |
| `include/det_rt/ab_test.hpp` | 百分位 bootstrap A/B 检验：判"优化到底有没有效"，不假设正态 |
| `include/det_rt/sha256.hpp` | FIPS 180-4 的 SHA-256（已知向量自测），给证据链用 |
| `include/det_rt/replay_verify.hpp` | 确定性回放三态判定：Confirmed / Refuted / InsufficientEvidence |
| `include/det_rt/admission.hpp` | 准入控制：按历史 P99 预测会不会超期，提前降级而不是等超时 |
| `include/det_rt/batching.hpp` | 连续批处理调度（FIFO / EDF），批内并行、批间串行 |
| `include/det_rt/calibrate.hpp` | Roofline 自动标定：用实测点反推带宽/算力**下界**，不靠手填 spec |
| `include/det_rt/ring_buffer.hpp` | SPSC 无锁环形队列（保留每条事件，满了拒收不覆盖） |
| `include/det_rt/engine_cache.hpp` | 推理引擎产物复用判定：模型/形状/版本/架构/精度逐项比对 |
| `include/det_rt/pipeline.hpp` | 流水线重叠分析：首帧延迟 ≠ 稳态周期，按资源算瓶颈 |
| `include/det_rt/transfer_model.hpp` | 传输成本模型：最小二乘分离固定开销与每字节成本 |
| `include/det_rt/parity.hpp` | 数值等价门禁：max-abs / max-rel / 余弦三指标，三态判定 |
| `include/det_rt/action_codec.hpp` | 动作块对称量化：int16 传输省一半带宽，误差有上界 |
| `src/det_rt_uma_bench.cpp` | UMA 带宽争抢实测（历史 M5 与 Orin 同为统一内存架构；当前 Linux x86_64 可重跑，数字不同） |
| `include/det_rt/liveness_arena.hpp` | 区间图着色静态显存规划 + 锁死分配器 |
| `include/det_rt/rtc_controller.hpp` | 动作块时间契约：策略步长 vs 伺服周期 / 按实际时刻选步 / 有效期与拒绝计数 / 余弦过渡 |
| `include/det_rt/act_aloha_stats.hpp` | ACT 常量与统计量：kActDof=14、kActHorizon=100、3×480×640、20ms、2000ms、eps=1e-8、ImageNet/state/action 统计 |
| `include/det_rt/act_adapter.hpp` | `ActObs` / `ActActionChunk` / `ActRtcController=RtcController<14,100,8>`；`act_normalize_image/state`、`act_unnormalize_actions`、`act_chunk_to_rtc` |
| `include/det_rt/act_engine.hpp` | `IActEngine` / `ActEngineBase` / `create_ort_act_engine` / `create_trt_act_engine`；输入校验与计时 |
| `src/act_ort_engine.cpp` | `OrtActEngine`：ORT C++ CPU provider，按名绑定 image/state → actions，固定 shape/float32 校验 |
| `src/act_trt_engine.cpp` | `TrtActEngine`：TensorRT 10 反序列化 .engine + `setTensorAddress` + `enqueueV3` + pinned host + stream（**仅板端**；本机未链接/运行） |
| `src/det_rt_act_runner.cpp` | ACT CLI：`--parity / --benchmark / --timeline / --live`，`--json` 输出（schema `det-rt-act-runner/1`） |
| `src/act_runtime_bridge.cpp` | 常驻 ACT 推理桥：stdin/stdout 二进制协议（READY 握手 + 88B 请求头/RGB + 40B 响应头/100×14 动作），供仿真闭环按帧调用 |
| `src/det_rt_skill_runner.cpp` | CUA/RUA `SkillRuntime` 的 stdin/stdout 行协议入口（同工作区的 Workbench RUA/CUA Console 位于独立仓库 `workbench-mobile-home-robot`，其 `SkillRuntimeGate` 以子进程方式调用本二进制做 live 门禁；`./build.sh` 编译为 `build/det_rt_skill_runner`） |
| `experiments/closed_loop/` | ACT + gym-aloha 仿真闭环：动作块有效期契约、`--policy-backend python|ort`、回归测试（旧 evidence 不入库） |
| `docs/ORT-IO-REUSE-EXPERIMENT.md` | ORT 输入/输出预分配复用 A/B 实验（macOS arm64 + ORT 1.32.0；负结果，改动已撤销） |
| `tests/test_act_adapter.cpp` | 归一化/反归一化/RTC 适配：64 CHECK + 9 CHECK_NEAR |
| `build_act.sh` | ACT 后端构建（ORT 自动获取 / `--trt` 板端） |
| `tests/fixtures/act/` | ACT parity fixtures（8 文件，1.88 MB）：raw RGB + raw state + 已反归一化 expected + manifest |
| `include/det_rt/triple_buffer.hpp` | Wait-Free SPSC 三缓冲（双方各一次 atomic exchange） |
| `include/det_rt/jerk_limiter.hpp` | 单关节三阶包络限幅 |
| `include/det_rt/safety_fsm.hpp` | 四态看门狗，急停锁存需显式复位 |
| `include/det_rt/paged_kv_pool.hpp` | 定长块前缀 KV 复用池（LRU 淘汰，零分配） |
| `include/det_rt/histogram.hpp` | 固定窗口精确分位数 |
| `include/det_rt/sm_partition.hpp` | CUDA Green Contexts SM 切片（可选） |
| `include/det_rt/trt_gpu_allocator.hpp` | `nvinfer1::IGpuAllocator` 适配器：TRT 的每次申请都从 arena 切（**未编译**） |
| `src/malloc_guard.cpp` | 稳态零分配门禁（拦 `operator new`；计数/lock 为 `thread_local`，支持多线程隔离验证） |
| `tests/test_core.cpp` | 38 组不变量测试（488 条 `CHECK` + 36 条 `CHECK_NEAR`） |
| `src/det_rt_bench.cpp` | 本机基准，产出上面那张表 |
| `src/det_rt_demo.cpp` | 端到端演示：30Hz 引擎线程 → 1kHz 控制环 → fail-closed |
| `src/det_rt_pipeline_demo.cpp` | 七模块决策链：传输模型 → 图分区 → 准入 → 量化 → 门禁 → 控制环 |
| `src/det_rt_timeline_demo.cpp` | 确定性时间线：持续供给 vs 中途断供 + 迟到/旧代次/NaN/hold 拒收矩阵 |
| `docs/ACTION-CONTRACT.md` | 时间契约：选步/有效期/拒绝矩阵/80-110ms 练习/两条时间线/零分配口径 |
| `docs/ACT-BACKEND.md` | ACT 后端：数据流、CLI/JSON schema、本机实测、构建、板端 TRT 步骤与边界 |
| `docs/REALTIME-EVIDENCE.md` | 1 kHz 零堆分配、CPU 绑核/抢占 A/B、块间过渡/jerk、真实 trace 与 pipe/SHM 实测（2026-12-29，原始输出在 `docs/evidence/`） |
| `docs/diagrams/` | 架构图副本（02 分层、03 时间契约、01 总览、05 ACT 流水线、06 板端流程；由 `oss/docs/diagrams/build.sh` 复制） |
| `docs/ARCHITECTURE.md` | 设计取舍与已知上限 |
| `docs/ORIN-CHECKLIST.md` | 上 Orin 板照做的实测清单（含要填的表） |
| `docs/BATCH-STATUS.md` | 五批交付逐项对账：已完成 / 部分 / 未做 |
| `docs/MAC-LIMITS.md` | Mac 上能做什么、不能做什么、最短补齐路径 |
| `docs/OSS-DESIGNS.md` | 对照成熟开源项目：哪些设计抄了、哪些没抄、为什么 |
| `tools/malloc_guard_preload.c` | 进程级 malloc 拦截（**仅 Linux**，macOS 上 dyld 插桩实测会崩） |
| `examples/tensorrt_engine/` | `TensorRtEngine : IEngine` 实现（**未编译**，需 Linux + TRT 10） |

## 下一步

1. **CUA/RUA 联调**：Workbench 侧已完成的只是 `SkillRuntimeGate` 子进程协议接入（scripted provider + ConsoleWorld）；后续把真实异步后端实现为 `SkillBackend` 并回喂 `SkillReport`，消费 `result(request_id)` 与事件流，补端到端追踪；在接真实浏览器/桌面或硬件前不宣称已打通。
2. **板端 TRT**：上 Orin / x86 GPU 后按 [ACT-BACKEND](docs/ACT-BACKEND.md) §7 与交付包 `board/BOARD-RUNBOOK.md` 构建 fp32 parity / fp16 perf engine，
   跑 `--parity`（1e-3）、`--benchmark`、`--timeline`、`--live`；板端结果回填 `BOARD-EVIDENCE.md`，未实测前不写 TRT/Orin 数字。
3. **ACT 闭环对齐**：同 seed 对比 det 引擎路径与原生 `lerobot-eval` 的 success/max_reward/视频；再进 2×3 联合实验（见交付包 `act-baseline/README.md` §8）。
4. **CUDA/Green Contexts**：在有 NVIDIA 卡的 Linux 上 `DET_RT_ENABLE_CUDA=ON` 编过 `sm_partition.hpp`、`trt_gpu_allocator.hpp`，补失败路径单测。
5. **真实相机/板端**：接 `V4L2`/`dma-buf` 句柄与真实采集/推理/交接时间戳，核对 `start_ns` 是否真为观测采集时刻；跑 Orin `det_rt_bench`/`det_rt_uma_bench`（与 M5 历史记录分开标注）。
