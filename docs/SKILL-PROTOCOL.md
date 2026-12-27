# SKILL-PROTOCOL：CUA / RUA 共用的 SkillRequest → SkillResult 执行管理协议

状态：最小确定性切片，header-only [`include/det_rt/skill_runtime.hpp`](../include/det_rt/skill_runtime.hpp)，C++20 标准库，零第三方依赖。  
适用：Computer Use Agent（CUA，浏览器/桌面操作）与 Robot-Use Agent（RUA，机器人技能）共用同一套技能执行管理。

> 一句话：**统一的是执行管理协议，不是底层动作控制。** CUA 与 RUA 只在「怎样排队、何时过期、怎样取消、结果怎样确认和查询」上共用一套规则；动作本身、工具授权和规划仍由各自的后端与上层负责。

## 1. 统一什么、不统一什么

| | 内容 |
|---|---|
| 协议统一 | `SkillRequest` 生命周期：有界 FIFO 排队 → 单在途执行 → 终态；跨领域共享的 `request_id` 去重；`now_ns >= deadline_ns` 期限判定；取消/过期的送达与后端确认；后端终态报告；终态 `SkillResult`；有界 `SkillEvent` 审计 |
| 协议不统一 / 不负责 | 底层动作控制（CUA 的点击/键入/滚动、RUA 的关节/末端动作由各自后端定义）；技能规划与选择；**工具授权与参数合法性校验（由 Workbench/策略层在提交前完成）**；重试策略；持久化；真实时钟；线程/锁；领域优先级或配额 |
| 当前证据 | 仅 C++20 单线程状态机 + 确定性 `FakeBackend` 单测（[`tests/test_skill_runtime.cpp`](../tests/test_skill_runtime.cpp)，17 组 / 798 条 `CHECK`） |
| 尚未接入 | **CUA 尚未接真实浏览器/桌面**；RUA 尚未接真实模型/机器人/硬件；尚未与 Workbench 真实联调；没有真机或实时期限证据 |

## 2. 协议类型（均在 `namespace det_rt`）

### `SkillDomain`：显式领域标识

```cpp
enum class SkillDomain : std::uint8_t {
    Unspecified = 0,  // 通用/未指定（默认值，不破坏未声明领域的既有三字段 SkillRequest 聚合初始化）
    ComputerUse,      // CUA：浏览器/桌面操作（仅协议占位；本仓库未接真实浏览器/桌面）
    RobotUse,         // RUA：机器人技能（仅协议占位；本仓库未接真实模型/硬件）
};
```

### `SkillRequest`：提交给运行时的统一请求

```cpp
struct SkillRequest {
    std::uint64_t request_id = 0;   // 去重键，CUA/RUA 共用同一命名空间；0 也是合法 id
    std::uint64_t skill_id = 0;     // 不透明技能/参数标识，运行时只透传，不解释动作或参数
    std::uint64_t deadline_ns = 0;  // 绝对单调时刻；now_ns >= deadline_ns 即过期
    SkillDomain domain = SkillDomain::Unspecified;  // 领域，默认 Unspecified（位于末尾以兼容旧聚合初始化）
};
```

`SkillRequest{request_id, skill_id, deadline_ns}` 三字段写法保持可用；新调用可写第四字段显式声明领域。

### `SkillBackend`：可注入的异步执行后端

```cpp
class SkillBackend {
public:
    virtual ~SkillBackend() = default;
    virtual bool start(const SkillRequest& request) noexcept = 0;
    virtual bool request_cancel(std::uint64_t request_id) noexcept = 0;
};
```

- `start(request)`：`true` = 后端已受理并将执行（之后必须汇报一次终态）；`false` = 同步拒绝，运行时记 `Failed`，`result_code = kSkillStartRejectedCode`（`-1`），不自动重试。
- `request_cancel(id)`：`true` 只表示取消请求已送达/被后端接受，**不表示已经停止**；`false` 表示未送达，`tick()` / `cancel()` 会重试。返回 `true` 后后端仍须汇报终态：已停止报 `Canceled`；若已实际完成/失败则报 `Completed` / `Failed`。
- 后端负责按 `request.domain`（或等价的上层路由）执行真实动作；本仓库尚未提供任何真实后端。回调声明为 `noexcept`，不得抛异常。

### `SkillReport`：后端异步终态报告

```cpp
enum class SkillReportKind : std::uint8_t { Completed, Failed, Canceled };
struct SkillReport {
    std::uint64_t request_id = 0;
    SkillReportKind kind = SkillReportKind::Failed;
    std::int32_t code = 0;  // 后端结果/错误码，原样写入记录、事件与 SkillResult
};
```

### `SkillState` / `SkillCancelCause`

- `SkillState`：`Queued`、`Running`、`CancelRequested`（非终态）、`Completed`、`Failed`、`Canceled`、`Expired`；`is_terminal()` 只对后四个返回 `true`。
- `SkillCancelCause`：`None` / `User` / `Deadline`。触发取消/过期的来源：排队中用户取消=`User`、排队中到期=`Deadline`、运行中用户取消=`User`、运行中到期=`Deadline`；正常完成/失败、同步被拒、后端自行报告 `Canceled` 为 `None`。首次写入后不再改写。

### `SkillResult`：公开终态结果

```cpp
struct SkillResult {
    std::uint64_t request_id = 0;
    SkillDomain domain = SkillDomain::Unspecified;
    std::uint64_t skill_id = 0;
    SkillState state = SkillState::Failed;  // 必为终态：Completed / Failed / Canceled / Expired
    std::int32_t result_code = 0;
    std::uint64_t finished_ns = 0;          // 运行时观察到终态的时刻（tick/cancel/report 的 now_ns）
    SkillCancelCause cancel_cause = SkillCancelCause::None;
};
```

查询入口：

```cpp
std::optional<SkillResult> result(std::uint64_t request_id) const noexcept;
```

- **仅终态记录返回**：`Queued` / `Running` / `CancelRequested` 返回 `std::nullopt`；未知 id、已被历史淘汰的记录也返回 `std::nullopt`。
- 保留 `SkillRecord`（`find(request_id)`）仍可查 `cancel_delivered`、`submitted_ns`、`started_ns` 等过程字段；`SkillResult` 是给上层的稳定终态视图。
- 已请求取消/过期后若后端报告 `Completed` / `Failed`，结果按后端事实记该终态，`finished_ns` 可能 `>= deadline_ns`、`cancel_cause` 保留触发原因，上层可据此识别迟到完成。

### `SkillEvent`：有界审计事件

```cpp
struct SkillEvent {
    std::uint64_t seq = 0;  // 全局单调序号；日志丢弃旧事件不回退
    std::uint64_t at_ns = 0;
    std::uint64_t request_id = 0;
    SkillDomain domain = SkillDomain::Unspecified;  // 请求/记录的领域；未知请求为 Unspecified
    std::int32_t code = 0;  // CancelRequested=SkillCancelCause；RecordEvicted=被淘汰终态；其余=result_code 等
    SkillEventKind kind = SkillEventKind::Accepted;
};
```

事件种类：`Accepted`、`RejectedDuplicate`、`RejectedExpired`、`RejectedQueueFull`、`RecordEvicted`、`Started`、`StartRejected`、`CancelRequested`、`CancelDelivered`、`Completed`、`Failed`、`Canceled`、`Expired`、`ReportIgnored`。`RejectedDuplicate` 等被拒事件记录的是**被拒提交自身**的 `domain`。

### `SkillRuntime<QueueCapacity=8, HistoryCapacity=16, EventCapacity=64>`

公开入口：`submit(request, now)`、`tick(now)`、`cancel(request_id, now)`、`report(report, now)`；查询：`find(id)`、`result(id)`、`in_flight()`、`queued()`、`event(i)`、`event_count()`、`events_dropped()`。所有公开入口 `noexcept`，单线程、不加锁、无动态分配。

## 3. 状态机

| 当前状态 | 触发 | 下一状态 | 说明 |
|---|---|---|---|
| 无记录 | `submit`，`now < deadline` 且队列未满、id 未保留 | `Queued` | 只入队不启动 |
| 无记录 | `submit`，id 仍在保留记录中 | 无（拒绝 `Duplicate`） | 优先级最高，跨领域同样去重 |
| 无记录 | `submit`，`now >= deadline` | 无（拒绝 `Expired`） | 不建记录、不进去重表、不触碰后端 |
| 无记录 | `submit`，队列满 | 无（拒绝 `QueueFull`） | 不建记录、不进去重表、不触碰后端 |
| `Queued` | `tick`，`now >= deadline` | `Expired` | `cause=Deadline`，后端从未收到 |
| `Queued` | `cancel`，`now >= deadline` | `Expired` | 返回 `ExpiredQueued`，`cause=Deadline` |
| `Queued` | `cancel`，`now < deadline` | `Canceled` | 返回 `QueuedCanceled`，`cause=User`，后端从未收到 |
| `Queued` | `tick` 派发，`backend.start()==true` | `Running` | 成为唯一在途 |
| `Queued` | `tick` 派发，`backend.start()==false` | `Failed` | `result_code=kSkillStartRejectedCode`，同一拍尝试下一个 |
| `Running` | `tick`，`now >= deadline` | `CancelRequested` | `cause=Deadline`，请求后端取消（送达失败后续拍重试） |
| `Running` | `cancel`，`now < deadline` / `now >= deadline` | `CancelRequested` | `cause=User` / `Deadline` |
| `Running` / `CancelRequested` | `report(Completed)` | `Completed` | 后端事实优先；`cancel_cause` 保留既有值 |
| `Running` / `CancelRequested` | `report(Failed)` | `Failed` | `code` 来自报告 |
| `CancelRequested` | `report(Canceled)` | `Expired`（`cause=Deadline`）或 `Canceled`（`cause=User`） | 后端确认已停止；此前不得报告终态 |
| `Running` | `report(Canceled)` | `Canceled` | 后端自行停止，`cause=None` |
| 任何非在途/终态 | 任意 `report` | 不变 | 记 `ReportIgnored`，不改写记录、不重启 |

不变量：

- `now_ns >= deadline_ns` 即过期（等于也过期，`deadline-1ns` 仍有效）；`now_ns` 由调用方保证单调非递减。
- `submit` 只入队；`tick` 才派发；`report` 只收敛后端终态，不自动派发下一个；`cancel` 只处理目标请求。
- 取消/过期不假终态：`CancelRequested` 期间 `result()` 为空，`tick()` 不派发下一个，重复提交同一 `request_id` 返回 `Duplicate`。
- 无自动重试、无自动重放：`Failed` 不重试；后端完成/停止确认丢失时一直停在 `CancelRequested`（fail-closed），直到后端报告终态。

## 4. 领域（domain）行为

- **透传审计**：`domain` 随 `SkillRequest` 写入 `SkillRecord.request.domain`、`SkillBackend::start` 收到的请求、`SkillEvent.domain` 与 `SkillResult.domain`。
- **共享去重**：`request_id` 只有一张全局去重表；同一 id 即使换领域/技能提交也返回 `Duplicate`，原记录与领域不被覆盖。被拒绝且从未入队的提交不进去重表。
- **共享容量与顺序**：CUA 与 RUA 共用 `QueueCapacity` 排队槽和唯一在途槽；按提交顺序 FIFO 派发，不按领域排序。
- **无领域优先级/抢占/配额**：CUA 在途时 RUA 不改期不抢占；CUA 到期取消只进入 `CancelRequested`，收到后端确认后，后续 `tick()` 才派发队首（不论 CUA/RUA）。CUA 失败（同步拒绝或异步 `Failed`）后，下一个 `tick()`/同一拍继续派发后续 RUA；反向同理。
- **领域由上层决定**：`Unspecified` 可用于通用技能或未迁移调用；运行时不对 `ComputerUse` / `RobotUse` 做额外授权或行为差异，工具授权由 Workbench/策略层负责。

## 5. 容量、淘汰与去重窗口

- 排队 ≤ `QueueCapacity`；活跃记录（排队 + 在途）永不淘汰；终态记录最多保留最近 `HistoryCapacity` 条，超出时淘汰最旧终态并记 `RecordEvicted`（`code` = 被淘汰终态，`domain` 为被淘汰请求的领域）。
- 事件日志最多保留最近 `EventCapacity` 条（按发生顺序，全局 `seq` 单调），被丢弃条数由 `events_dropped()` 计数。
- 去重窗口 = 全部活跃记录 + 最近 `HistoryCapacity` 条终态记录。终态记录被淘汰后，其 `request_id` 不再被记住（可被当作新请求接受），`result()`/`find()` 也不再返回它。需要更长窗口时调大 `HistoryCapacity` 或由上层持久化去重。

## 6. 最小用法

```cpp
#include "det_rt/skill_runtime.hpp"

class MyBackend final : public det_rt::SkillBackend {
public:
    bool start(const det_rt::SkillRequest& /*request*/) noexcept override { return true; }
    bool request_cancel(std::uint64_t /*request_id*/) noexcept override { return true; }
};

MyBackend backend;
det_rt::SkillRuntime<> rt(backend);
const std::uint64_t now = /* 调用方单一单调时钟 */ 0;

rt.submit({/*request_id=*/1, /*skill_id=*/7, /*deadline_ns=*/now + 50'000'000,
           det_rt::SkillDomain::ComputerUse}, now);
rt.tick(now);  // 派发给 CUA 后端（Queued -> Running）
rt.report({1, det_rt::SkillReportKind::Completed, 0}, now + 1'000'000);
if (const std::optional<det_rt::SkillResult> result = rt.result(1)) {
    // result->domain == det_rt::SkillDomain::ComputerUse
    // result->state == det_rt::SkillState::Completed
}
```

RUA 请求只是把 `domain` 换成 `SkillDomain::RobotUse`；其余排队/期限/取消/结果规则完全相同。

### CLI 行协议桥（供 Workbench「RUA / CUA Console」联动调用）

`./build.sh` 同时编译 `build/det_rt_skill_runner`（[`src/det_rt_skill_runner.cpp`](../src/det_rt_skill_runner.cpp)）。它把同一个 `SkillRuntime<>` 包成 stdin/stdout 行协议，供外部调用方逐行传入请求并解析返回的 JSON。本文档提到的 `apps/rua-console/serve.py` 属于同工作区的独立仓库 `workbench-mobile-home-robot`，不在本仓库内；本仓库只提供这份行协议契约，尚未与该 Console 做过真实联调：

```text
SUBMIT <request_id> <skill_id> <deadline_ns> <CUA|RUA|GENERIC> <now_ns>
TICK <now_ns>
CANCEL <request_id> <now_ns>
REPORT <request_id> <COMPLETED|FAILED|CANCELED> <code> <now_ns>
```

- 每行输出一个 JSON：`ok / status / queued / inflight / new_events / results / starts / cancel_requests`；后端确定性受理 `start()` 与 `request_cancel()`，终态由调用方 `REPORT` 驱动（不是真实浏览器/机器人后端）。
- Workbench 前端联动时，后端将 `RobotUseAgent` 实际派发的 `grasp/place/observe` 步骤映射为 `RUA` 请求；`CUA+RUA 队列用例` 另演示同 id 重复提交、CUA 完成后 RUA 取消等待后端确认、确认后才派发下一条。
- 回归：`python3 tests/test_skill_runner.py`（2 个场景；stdin/stdout 真实子进程 + JSON 校验）。`build.sh` 的 C++ 单测仍为 `17 groups / 798 CHECK`。

## 7. 验证

```bash
./build.sh                                  # test_core / test_act_adapter / test_skill_runtime 全部运行
./build/test_skill_runtime                  # 17 组 / 798 条 CHECK
# CMake 可用时：cmake -S . -B build && cmake --build build && ctest --test-dir build -V
#   （注册名 det_rt_skill_runtime；2026-12-17 用临时 cmake/临时构建目录实测 3/3 通过）
```

跨环境相关测试（[`tests/test_skill_runtime.cpp`](../tests/test_skill_runtime.cpp)）：

| 测试组 | 覆盖 |
|---|---|
| `domain_default_and_terminal_result_query` | 三字段聚合初始化兼容、默认 `Unspecified`、四字段显式领域；`result()` 仅对终态返回；Queued/Running/CancelRequested/未知 id 返回空；排队/运行到期、排队/运行取消、同步 `Failed` 的 `SkillResult` 字段与 `cancel_cause` |
| `cross_environment_shared_lifecycle_and_audit` | CUA 与 RUA 共用 FIFO 队列、容量、去重表与期限；跨领域重复提交被拒且不覆盖；CUA 到期取消需确认、RUA 之后才派发；排队 CUA 到期不启动；事件（15 条）领域逐条审计与 `result()` 审计 |
| `cua_cancel_and_failures_do_not_block_rua` | CUA 运行中被取消（确认后 RUA 正常派发并完成）、CUA `start` 同步被拒（同一拍继续 RUA）、CUA 异步失败（下一次 `tick` 继续 RUA）；只取消过 CUA，RUA 结果可查 |
| `rua_cancel_then_cua_dispatches` | 反向对称：RUA 到期取消确认后派发 CUA；已终态 CUA 结果跨领域重复提交仍为 `Duplicate` 且不被覆盖 |

其余 13 组覆盖基础生命周期与安全不变量：有界队列与拒绝优先级、三处 deadline 边界、取消送达重试与确认、取消竞态、失败隔离、重复 `request_id`、历史淘汰窗口、事件有界有序、迟到/不匹配/非法报告被忽略、确认丢失不重放。

## 8. 未验证边界与下一步

- **未接真实 CUA**：没有浏览器/桌面自动化后端、截图/DOM/坐标动作、真机或桌面端到端测试；`ComputerUse` 目前只是协议领域与审计字段。
- **未接真实 RUA**：没有真实模型、机器人、硬件或 ACT/ORT 适配；RTC/合成模块语义未改。
- **未接 Workbench / 策略层**：未做真实工具调用映射、工具授权、参数校验、可观测性接入；这些属于上层职责，运行时只提供执行管理协议。
- **未验证的运行时条件**：真实时钟抖动、多线程/多进程后端与并发调用、跨进程去重与持久化、真实后端确认丢失后的恢复流程。
- 下一步才考虑：用真实异步后端实现 `SkillBackend`（先 CUA 还是 RUA 由上层决定），并补端到端追踪；在联调通过前不宣称任何真实环境已验证。
