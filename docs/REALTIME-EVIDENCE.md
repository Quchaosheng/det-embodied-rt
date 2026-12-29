# 实时隔离、零堆分配、抖动对比与真实 trace 证据（2026-12-29）

这份文档记录 `det_rt_act_runner --live` 上的一次真实 Linux 实测：**1 kHz 控制线程零堆分配验证**、
**绑核隔离 vs 未绑定 + `stress-ng` 同核抢占的抖动 A/B**、**`jerk_limiter` / 块间过渡对比**、**真实
CLOCK_MONOTONIC trace 导出**，以及 `det_rt_act_bridge` 的 **pipe vs POSIX SHM 传输对比**。原始输出与
trace 在 [`docs/evidence/`](evidence/)，本文所有数字都来自该目录的文件（本机单次测量，不是跨机器基线）。

## 1. 这次改了什么

| 位置 | 改动 |
|---|---|
| `include/det_rt/malloc_guard.hpp` / `src/malloc_guard.cpp` | 计数与 lock 从全局原子改为 **`thread_local`**：`lock()` 只校验当前线程，推理线程在 ORT 里的分配不会污染控制线程的零分配证据；新增 `ScopedThreadGuard` RAII |
| `src/det_rt_act_runner.cpp` `run_live()` | 进入 1 kHz 循环前一次性 `reserve` `jitter_us` / `period_ms` / ctrl trace 事件；控制循环全程在 `malloc_guard::lock()` 下运行并输出 `ctrl_guard_alloc` / `ctrl_guard_viol` |
| `src/det_rt_act_runner.cpp` | 新增 `--ctrl-cpu ID` / `--infer-cpu ID`（Linux `pthread_setaffinity_np`，推理线程绑定失败直接报错、控制线程绑定失败终止）、`--mlock`（尽力 `mlockall(MCL_CURRENT)`，失败告警不中断）、`--jerk-limiter` |
| `src/det_rt_act_runner.cpp` | 新增 `--export-trace <path>`：把推理线程 `obs_capture` / `infer_start` / `infer_end` / `publish` 与控制线程 `servo_wake` / `rtc_tick` / `cmd_emit` 写成 NDJSON（`CLOCK_MONOTONIC` 纳秒） |
| `src/det_rt_act_runner.cpp` | 新增 `tick_jitter_p999_us`（nearest-rank 99.9 分位），live stdout 与 `--json` 均有 |
| `src/act_runtime_bridge.cpp` / `experiments/closed_loop/runtime_worker.py` | bridge 新增可选 `--transport shm --shm-name /<name>`（双槽 POSIX SHM + 可选继承 `--shm-eventfd` 唤醒），默认 `pipe` 保持不变；`RuntimeWorker(..., shm_name=...)` 自动走 SHM |
| `experiments/closed_loop/bench_bridge_transport.py` | pipe / SHM(eventfd) / SHM(50us poll) 往返延迟对比脚本（mock backend，只测 IPC，不测模型） |
| `experiments/live_ab/run_live_ab.sh` | 一键复跑 5 组 live A/B |

当前能力边界：**没有 RT 调度优先级（`SCHED_FIFO` / `chrt` 未用）**，没有 NUMA/大页/CPU 隔离（`isolcpus`），
没有板端（Orin）实测，也没有 GPU 证据。以下“隔离”仅指线程 CPU 亲和性 + 可选 `mlockall`。

## 2. 环境与复跑

主机 `chaosheng-ASUS-TUF-Gaming-F16-FX607JV-FX607JV`，Intel i9-13980HX（32 逻辑核），Ubuntu 24.04，
内核 `7.0.0-44-generic`，ONNX Runtime C++ 1.32.0（CPU，`--threads 1`），g++ 13.3.0。

```bash
# 构建（已有 build-act-linux 可直接复用；重建见 build_act.sh）
./build.sh                                  # 核心库 + test_core
cmake --build build-act-linux -j"$(nproc)"  # runner / bridge（配置见 docs/ACT-BACKEND.md §5）

# 5 组 live A/B（每组 8 s；输出到 docs/evidence/live_*.{out,ndjson}）
bash experiments/live_ab/run_live_ab.sh /path/to/act_aloha_fp32.onnx 8

# 过渡 / jerk 对比（4 种组合由 runner 一次输出；--jerk-limiter 影响实际下发指令，不影响过渡指标）
./build-act-linux/det_rt_act_runner --backend ort --model /path/to/act_aloha_fp32.onnx \
  --fixtures tests/fixtures/act --timeline --latency-ms 80 --chunks 4 [--jerk-limiter]

# SHM / pipe 传输基准（mock backend，非模型推理）
python3 experiments/closed_loop/bench_bridge_transport.py --frames 300
```

## 3. live A/B：绑核隔离 vs 未绑定 + 同核抢占（8 s / 组，ORT 1 线程）

`stress-ng --cpu 1 --taskset <CPU>` 在指定核上跑 1 个忙循环 worker，覆盖整段 live 窗口。
“绑定”= 控制线程 CPU 2、推理线程 CPU 3。所有组都开 `--mlock`（`mlock_ok=1`）、都开 `--export-trace`。

| 组 | 绑定 | 同核抢占 | tick jitter mean / p99 / p99.9 / max (µs) | actual/expected | valid_ratio | infer p50 / p99 (ms) | trace 事件 |
|---|---|---|---|---|---|---|---|
| A `live_bound_idle` | ctrl=2, infer=3 | 无 | 55.343 / 57.269 / 60.170 / 840.727 | 7697/8000 | 0.962125 | 302.831 / 305.437 | 23805 |
| B `live_bound_stress_infer` | ctrl=2, infer=3 | CPU 3（推理核） | 54.387 / 55.691 / 61.485 / 2000.710 | 7410/8000 | 0.926250 | 581.002 / 589.156 | 23466 |
| C `live_bound_stress_ctrl` | ctrl=2, infer=3 | CPU 2（控制核） | 54.817 / 55.322 / 998.368 / 1000.396 | 7601/8000 | 0.950125 | 395.719 / 401.318 | 23685 |
| D `live_unbound_idle` | 无 | 无 | 75.042 / 84.519 / 146.218 / 863.646 | 7720/8000 | 0.965000 | 267.717 / 279.700 | 23840 |
| E `live_unbound_stress` | 无 | CPU 2 | 72.060 / 96.473 / 158.119 / 165.477 | 7716/8000 | 0.964500 | 280.606 / 283.347 | 23832 |

五组的 `ctrl_guard_alloc=0` / `ctrl_guard_viol=0`：在 `--export-trace` 打开（每拍 2–3 个 trace 事件）
的情况下，1 kHz 控制循环（含 trace 事件 push_back）没有触发任何 `operator new`；`reserve` 都在
`lock()` 之前。`pin_ok=1`、`mlock=1`。

怎么读：

- **绑核 idle（A）vs 未绑定 idle（D）**：p99 57.3 µs vs 84.5 µs，p99.9 60.2 µs vs 146.2 µs；
  未绑定时推理线程与控制线程可能共享核/跨核迁移，tail 更长。两组都有单次数百 µs 的离群值（max
  841 / 864 µs），说明 `SCHED_OTHER` 下即使绑核也没有硬实时保证。
- **推理核被抢占（B）**：infer p50 从 ~303 ms 涨到 ~581 ms（同核 `stress-ng` 抢 CPU），而控制线程
  p99 / p99.9 仍是 55.7 / 61.5 µs（与 A 同量级）——这是隔离想证明的事：**推理变慢不会直接变成
  控制拍抖动**，代价是推理供给变慢、`valid_ratio` 下降（0.926）与信息年龄变大。B 的 max 2000.7 µs
  三次左右落在 1000/2000 µs 附近，单次离群未被分位数覆盖。
- **控制核被抢占（C）**：控制线程和 `stress-ng` 抢同一个核，p99.9 升到 ~998 µs（约一整拍），max
  1000.4 µs；此时 p99 仍是 55.3 µs——影响的正是尾部。这说明绑核**不能替代**优先级/CPU 隔离/核独占，
  本机没有用 `chrt`/`isolcpus`，不要把 A/B 当成“绑核后就不会被打断”的结论。
- `actual/expected` 是 RTC 有效返回拍数（`valid_ratio`），`fail_closed` 为 `expected - actual`：
  启动首块就绪前的空拍 + 所有 `fail_closed` 拍；它不是丢帧计数。推理在 B 中变慢导致窗口内只完成
  14 块，启动空窗 + 供给速度下降使有效拍比例降到 0.926。
- 以上每组只有 1 次 8 s 运行，单机单次；不同次运行之间 p99.9 与 max 会明显波动（例如另一轮未开
  trace 的 bound idle 曾出现 2133 µs max）。`docs/evidence/live_*.out` 是这一轮的原样输出，不做挑选。

证据文件：`docs/evidence/live_*.out`（stdout 原样）、`docs/evidence/live_*.ndjson.gz`（该组完整 trace，
gzip 压缩；`gzip -dc` 后用 RoboTraceOpt 的转换器读取）。

## 4. 块间过渡 / jerk limiter 对比（`--timeline --latency-ms 80 --chunks 4`）

`--timeline` 固定 4 块、每次块边界换步。下表两组输出取自 `docs/evidence/timeline_on.out` /
`timeline_off.out`（同一命令加/不加 `--jerk-limiter`，过渡指标本身在两种模式下都会计算）：

| blend（8 拍余弦过渡） | jerk limiter | boundary_max_abs_delta_q | boundary_max_jerk | max_abs_delta_q | max_jerk | max_tracking_error |
|---|---|---|---|---|---|---|
| 关 | 关 | 0.927719 | 1.85544e9 | 0.927719 | 1.85544e9 | 0 |
| 开 | 关 | 0.177511 | 3.53092e7 | 0.177511 | 2.21655e8 | 0 |
| 关 | 开 | 0.000505239 | 357.628 | 0.00100005 | 4917.38 | 0.871361 |
| 开 | 开 | 0.000505269 | 357.628 | 0.00100005 | 4917.38 | 0.871604 |

- `boundary_max_abs_delta_q` / `boundary_max_jerk` = 块边界处的最大指令跳变 / 加加速度；`max_*` 为
  整个 timeline 的最大值（含每拍常规变化）。
- 8 拍余弦过渡把边界跳变从 0.928 降到 0.178（≈5.2×）、边界 jerk 从 1.86e9 降到 3.53e7（≈52×），
  且不引入跟踪误差；打开 jerk limiter 后指令变化率被硬限制（max_jerk 4917），代价是跟踪误差升到
  ~0.87 rad（这是限幅器按设计牺牲跟踪换平滑；两者可叠加，组合时 boundary_max_abs_delta_q ≈5e-4）。
- 这些是 `--timeline` 的确定性虚拟时钟结果（输入为真实推理输出的动作块，不含墙钟抖动），**不是**
  真实机器人关节/电机数据。`limits` 取 `det_rt::MotionLimits` 默认值。

## 5. 真实 trace（`--export-trace`）

每行一个 JSON（`CLOCK_MONOTONIC` 纳秒，`write_trace_ndjson` 按 `ts_ns` 稳定排序）：

```json
{"ts_ns":10576875873321,"end_ns":10576875873321,"name":"obs_capture","thread":"infer","frame_id":1,"generation":0,"cpu":3,"pid":34079,"ok":true}
{"ts_ns":10576875875953,"end_ns":10576875875953,"name":"servo_wake","thread":"ctrl","frame_id":0,"generation":0,"cpu":2,"pid":34079,"ok":true}
{"ts_ns":10576875876101,"end_ns":10576875876478,"name":"rtc_tick","thread":"ctrl","frame_id":0,"generation":0,"cpu":2,"pid":34079,"ok":false}
```

- 控制线程每拍：`servo_wake`（瞬时）→ `rtc_tick`（实际跨度 `tick_begin..tick_end`）→ `cmd_emit`（仅在
  本拍真正产出有限指令时）。
- 推理线程每帧：`obs_capture`、`infer_start`、`infer_end`、`publish`。`frame_id` 为推理帧序号（从 1
  递增），`generation` 为当前 RTC 代次（publish 时是发布后的代次），`cpu`/`pid` 为打点时刻 CPU/进程。
- trace 事件都先在 `ctrl_events` / `infer_events` vector 内缓冲，循环/线程结束后统一排序写文件——
  不在 1 kHz 热路径上做文件 IO；控制线程的 vector 已预分配。
- 这些 trace 可直接给 RoboTraceOpt：`python3 tools/det_trace_to_agent_events.py --input <trace> --output <agent.ndjson>`
  后 `./build/rtopt_cli --agent-events <agent.ndjson> --trace <perfetto.json>`（映射与限制见
  RoboTraceOpt `docs/AGENT-TRACE.md`）。注意转换只把真实边界配对成分段，不补缺失阶段、不生成因果流。

## 6. `det_rt_act_bridge`：pipe vs POSIX SHM（mock backend，300 帧，IPC 往返）

`--transport shm --shm-name /<name>` 使用 `/dev/shm` 上的双槽共享内存（控制块含 `req_seq` /
`resp_seq` 等），C++ 端把请求槽里的 RGB 指针直接交给预处理（`req_slot + sizeof(RequestHeader)`），
不在桥内再拷贝一次；Python 端仍要把 RGB 序列化拷贝进 SHM 槽位一次。可选 `--shm-eventfd <fd>` 由
bridge 在每次响应后写 1 唤醒客户端，否则客户端 50 µs 轮询。

测试：`python3 experiments/closed_loop/test_bridge_shm.py` → **16 checks PASS**（pipe/SHM 动作逐位一致、
eventfd 与轮询两条路径、8 帧连续序号轮转、close 后 `/dev/shm` 清理、stale 同名对象启动 fail-closed、
参数边界）。`test_runtime_worker_timeout.py` 13 checks PASS；`test_runtime_bridge.py` 因本机无
`../act-baseline` ONNX 打印 SKIP（本次未验证真实模型下的 SHM 数值，只验证 mock 协议一致）。

延迟（`experiments/closed_loop/bench_bridge_transport.py --frames 300`，perf_counter_ns 包住
`RuntimeWorker.infer()` 的发送+等待+接收全程，含 Python 编码/解码；mock backend 无模型前向）：

| 传输 | mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |
|---|---|---|---|---|---|
| pipe（stdin/stdout） | 1.470 | 1.444 | 1.720 | 2.140 | 3.621 |
| SHM + eventfd | 1.037 | 1.023 | 1.079 | 1.963 | 2.010 |
| SHM + 50 µs 轮询 | 0.964 | 0.949 | 1.050 | 1.923 | 1.947 |

- p50 降约 29%（1.444 → 1.023 ms）；p99 的差距小（2.14 → 1.96 ms）且单次运行有波动：300 帧样本里
  p99 只对应 3 个样本，不要把它当稳定结论。这个基准测的是“协议 + 编码/解码 + 进程间数据搬运”，
  不是模型推理；真实模型推理时 IPC 会被推理耗时掩盖。
- 端到端延迟的大头在 Python 侧编码（RGB uint8 数组 → bytes/SHM 槽）和响应解码，不是 pipe 本身；
  SHM 省掉的是管道内核拷贝和内核锁竞争，**不是** Python 端零拷贝。SHM 的完整语义见
  `experiments/closed_loop/README.md`。

## 7. 证据文件索引

| 文件 | 内容 |
|---|---|
| `docs/evidence/live_bound_idle.{out,ndjson.gz}` | A：绑核 idle，trace 23805 事件 |
| `docs/evidence/live_bound_stress_infer.{out,ndjson.gz}` | B：推理核被 `stress-ng` 抢占 |
| `docs/evidence/live_bound_stress_ctrl.{out,ndjson.gz}` | C：控制核被 `stress-ng` 抢占 |
| `docs/evidence/live_unbound_idle.{out,ndjson.gz}` | D：未绑定 idle |
| `docs/evidence/live_unbound_stress.{out,ndjson.gz}` | E：未绑定 + CPU 2 抢占 |
| `docs/evidence/timeline_on.out` / `timeline_off.out` | `--timeline` 的 4 种 blend/jerk 组合输出 |

`docs/evidence/` 里的 `.out` 是 `det_rt_act_runner` 原样 stdout（含绝对模型路径）；`.ndjson.gz` 是
同一轮导出的完整 trace。每次重跑 PID/CPU/时间戳都不同，不要把本轮数字当固定基线。
