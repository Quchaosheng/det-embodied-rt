# ACT 后端（ACT-BACKEND）：Model Adapter + ONNX Runtime / TensorRT + C++ runner

本文档说明 `det-embodied-rt` 如何把公开 ACT 模型
`lerobot/act_aloha_sim_transfer_cube_human@27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f`
真正接进运行时：归一化/反归一化、ONNX Runtime C++（本机 CPU 实测）与 TensorRT 10（板端路径）
后端、`det_rt_act_runner` 预检/parity/benchmark/timeline/live CLI、构建脚本、JSON schema、
本地实测数字与板端命令、已知边界。

> 口径：本文所有性能/parity 数字均来自本机 x86_64 CPU（Intel i9-13980HX, 32 逻辑核, Linux 7.0.0,
> Ubuntu 24.04, g++ 13.3.0 / clang++ 18.1.3, ONNX Runtime C++ 1.32.0 CPU provider, **无 GPU**）。
> **TensorRT 后端未在本机链接、未运行**，板上数字尚未采集；见 §8 编译验证状态与 §9 已知边界。
> 核心 `det-embodied-rt` 的 50×14 合成路径（`include/det_rt/engine.hpp`）保持不动，默认
> `./build.sh`（38 组 / 488 CHECK + 36 CHECK_NEAR）与默认 CMake 构建不受本功能影响。

## 1. 交付物与职责

| 文件 | 职责 |
|---|---|
| `include/det_rt/act_aloha_stats.hpp` | 模型常量：`kActDof=14`、`kActHorizon=100`、图像 3×480×640、`20ms/步`、`2000ms/块`、`eps=1e-8`；ImageNet 图像统计量与 state/action 归一化统计量（与 `tests/fixtures/act/manifest.json`、`act-baseline/reference/act_test_vector.npz` 逐值一致） |
| `include/det_rt/act_adapter.hpp` | `ActObs`（`frame_id/capture_ns/rgb/width/height/state[14]`）、`ActActionChunk`（`generation/source_frame_id/start_ns/infer_start_ns/ready_ns/step_period_ns=20ms/steps=100/hold_last_ns=0/q[100][14]`）、`ActRtcController = RtcController<14,100,8>`；`act_normalize_image`（RGB HWC uint8 → /255 → NCHW → `(x-mean)/(std+eps)`）、`act_normalize_state`（`(x-mean)/(std+eps)`）、`act_unnormalize_actions`（`x*std+mean`，无 eps、不 clip）、`act_chunk_is_finite`/`act_obs_is_valid`、`act_chunk_to_rtc` |
| `include/det_rt/act_engine.hpp` | 后端抽象：`IActEngine`、`ActEngineBase`（预处理/反归一化/计时/时间契约字段/有限性检查/错误处理只写一次）、`ActEngineStats`（`load_ms/first_forward_ms/last_forward_ms/forwards/forward_ns_total/infer_calls/infer_failures/infer_ns_total/last_error`）、工厂声明 `create_ort_act_engine` / `create_trt_act_engine` |
| `src/act_ort_engine.cpp` | `OrtActEngine`（`DET_RT_HAS_ONNXRUNTIME`）：ONNX Runtime C++ CPU provider；按名校验并绑定 `image`/`state` 输入与 `actions` 输出；校验固定 shape 与 float32；`Ort::Session::Run`；不泄漏（RAII + 关闭 1DS 遥测） |
| `src/act_trt_engine.cpp` | `TrtActEngine`（`DET_RT_HAS_TENSORRT`）：TensorRT 10 反序列化 `.engine`；`getNbIOTensors/getIOTensorName/getTensorIOMode/getTensorDataType/getTensorShape` 校验张量名/方向/形状；一次性 `cudaMalloc` 设备缓冲 + `cudaMallocHost` pinned host + stream；`setTensorAddress` + `enqueueV3` + 异步 H2D/D2H + `cudaStreamSynchronize`；析构按 context→engine→runtime→stream/buffer 释放；无 CUDA Graph（原因见 §9） |
| `src/det_rt_act_runner.cpp` | 固定 CLI 的 C++ runner：`--parity` / `--benchmark` / `--timeline` / `--live` / `--json`（详见 §3–§5） |
| `tests/test_act_adapter.cpp` | 零依赖单测（64 CHECK + 9 CHECK_NEAR）：归一化/反归一化公式与 eps、无 clip、有限性、`ActActionChunk→RtcController::Chunk`、100×20ms/1kHz/hold=0、80ms→第 4 步、2000ms 过期、57ms/50×1ms 迟到拒收 |
| `build_act.sh` | 一键构建：默认 ORT（自动下载 ORT 1.32.0 x64/aarch64 到 `third_party/`，CMake 配置 `build-act-ort`，构建+ctest+parity）；`--trt` 板端 TensorRT 构建（`build-act-trt`）；`--help` |
| `CMakeLists.txt` | 新增 `DET_RT_ENABLE_ONNXRUNTIME`（默认 OFF）、`ONNXRUNTIME_ROOT`、`TENSORRT_ROOT`；仅当启用 ORT/TRT 时才新增 `det_rt_act_runner` 与 `test_act_adapter` 目标 |
| `.gitignore` | 新增 `third_party/`、`build-act*/`、`models/`、`*.onnx`、`*.engine`、`*.plan`，并 `!tests/fixtures/act/manifest.json` 放行 fixtures manifest |
| `tests/fixtures/act/` | 2 个 case（`dataset_ep0_f0`、`env_seed1000`）的 `*.rgb`（921600B）/`*.state.f32`（56B）/`*.expected.f32`（5600B）+ `manifest.json` + `README.md`，共约 1.9MB，入库 |

数据来源与哈希：

- ONNX：`../act-baseline/export/act_aloha_fp32.onnx`（137,760,342 字节，sha256
  `8952564c9383df49b318328be310bb9bb98e94f451eba1b6b81e6dd196bc8354`，opset 17，fixed shapes：
  `image` float32 `[1,3,480,640]`、`state` float32 `[1,14]` → `actions` float32 `[1,100,14]`）。
  ONNX 137MB 不入 det 仓（`.gitignore`），由 `act-baseline` 导出；板端拷贝 ONNX 或直接拷贝
  engine，见 `../act-baseline/export/README.md` 与 `../board/BOARD-RUNBOOK.md`。
- fixtures：`dataset_ep0_f0` / `env_seed1000`，哈希见 `tests/fixtures/act/manifest.json` 与
  `tests/fixtures/act/README.md`。`.rgb` 是**原始未归一化** RGB HWC uint8；`.state.f32` 是**原始未归一化**
  14 维 float32 LE；`.expected.f32` 是**已反归一化**的 100×14 float32 LE（`x*std+mean`，无 eps、不 clip），
  **不要再反归一化一次**。
- 语义：ACT 50Hz、`step_period=20ms`、chunk 100×14（覆盖 2.0s）、绝对关节目标；`start_ns` = 观测采集
  时刻（`ActObs.capture_ns`）、`infer_start_ns` = 模型前向开始、`ready_ns` = 块就绪、`hold_last_ns=0`、
  `steps=100`、`generation = frame_id + 1`。成功判定与闭环指标见 `../act-baseline/README.md` §6；
  **本轮不跑闭环/不宣称任务成功率**。

## 2. 架构与数据流

```
                    fixtures/<case>.rgb + .state.f32
                              │
                              ▼
  ┌────────────────────── ActEngineBase::infer() ──────────────────────┐
  │ act_normalize_image : RGB HWC uint8 → /255 → NCHW → (x-mean)/(std+1e-8) │  [3,480,640] f32
  │ act_normalize_state : (x-mean)/(std+1e-8)                             │  [14] f32
  │                         │                                              │
  │                         ▼                                              │
  │   IActEngine backend: OrtActEngine (ORT C++ CPU) 或 TrtActEngine (TRT 10) │
  │       actions_norm [100,14] f32  (归一化，无 eps/no clip)              │
  │                         │                                              │
  │ act_unnormalize_actions : x * action_std + action_mean（无 eps、不 clip）│  q[100][14] (绝对关节目标)
  │                         ▼                                              │
  │ ActActionChunk: generation=frame_id+1, source_frame_id=frame_id,       │
  │   start_ns=capture_ns, infer_start_ns=前向开始, ready_ns=完成,          │
  │   step_period_ns=20ms, steps=100, hold_last_ns=0                     │
  └──────────────────────────────────────────────────────────────────────┘
                              │ act_chunk_to_rtc()
                              ▼
        RtcController<14,100,8>（1kHz 伺服、step_period 与 servo 分离）
          ├─ 按实际应用时刻选步 s = floor((now - start_ns) / 20ms)
          ├─ 旧块到期（start + 100*20ms + hold_last=2000ms）即 fail-closed
          ├─ 乱序/旧代次/NaN/时间戳倒挂 → 拒收并计数
          └─ 新块 ready 时先处理新块，再判旧块过期（2000ms 边界无缝切换）
```

与核心 50×14 合成路径的关系：

| | 核心合成路径（不动） | ACT 路径（本轮新增） |
|---|---|---|
| 观测 | `ObsFrame{frame_id, capture_ns, camera_means[3]}` | `ActObs{frame_id, capture_ns, rgb[480*640*3], state[14]}` |
| 引擎 | `SyntheticEngine`（`engine.hpp`，确定轨迹） | `OrtActEngine` / `TrtActEngine`（真实模型） |
| chunk | 50×14，演示中 1ms/步 | **100×14，20ms/步，覆盖 2s，hold_last=0** |
| 控制器 | `RtcController<14,50,8>` | `RtcController<14,100,8>`（同一模板） |
| 用途 | 核心 demo/bench/timeline 回归（38 组） | ACT 真模型预检、parity、延迟、时间线、live |

两条路径共享同一套时间契约（`docs/ACTION-CONTRACT.md`、`include/det_rt/rtc_controller.hpp`），
ACT 没有把核心 `kActionHorizon=50` 改掉，也没有静默截断 100 步；horizon 在类型层面分开。

## 3. CLI 约定（`det_rt_act_runner`，board 脚本依赖，保持不变）

```
det_rt_act_runner --backend ort|trt (--model <onnx> | --engine <engine>) --fixtures <dir>
                  [--case NAME|all] [--tolerance 1e-3]
                  [--parity] [--benchmark [--iterations N] [--warmup W]]
                  [--timeline [--latency-ms X] [--chunks K]]
                  [--live [--seconds S]]
                  [--live --ctrl-cpu ID --infer-cpu ID] [--mlock]
                  [--jerk-limiter] [--export-trace <out.ndjson>]
                  [--json <path>] [--threads N] [--device N]
```

- `--backend ort` 必须配 `--model <onnx>`；`--backend trt` 必须配 `--engine <engine>`；互斥校验。
- `--fixtures <dir>` 必填；`manifest.json` 必须存在；runner 会校验 manifest 的 `cases` 与磁盘
  `*.expected.f32` 一致，并校验 manifest 中 `image_mean_chw/image_std_chw/state_mean/state_std/
  action_mean/action_std/eps` 与编译期常量一致（不一致直接报错退出 2，避免用错模型/统计量）。
- `--case NAME|all`：默认 `all`；`--parity` 遍历所选 case；`--benchmark/--timeline/--live` 用第一个
  选中的 case。`--case` 不存在报错并列出可选 case。
- `--tolerance`：parity 的 `max_abs` 容差；未指定时取 manifest `tolerances.fp32.max_abs`（=1e-3）；
  cosine 下限取 manifest `tolerances.cosine_min`（=0.9999）。PASS 条件：
  `有限 && max_abs <= tolerance && cosine >= cosine_min`。
- 模式可组合，按 `--parity → --benchmark → --timeline → --live` 顺序执行；`--json <path>` 把本次
  实际执行的模式写进**同一个** JSON 对象（未执行模式省略）。
- `--benchmark`：默认 `--iterations 20 --warmup 3`；每次 `infer()` 为真实模型前向（含预处理/反归一化）。
- `--timeline`：默认延迟 = 预热 2 次后 5 次真实 `infer()` 的均值；`--latency-ms X` 可指定；
  要求 `0 < latency < 2000ms`；默认 `--chunks 4`。
- `--live`：默认 `--seconds 5`；真实时钟 1kHz 控制线程 + 后台推理线程持续供给。
- `--ctrl-cpu ID` / `--infer-cpu ID`（仅 Linux，`pthread_setaffinity_np`）：控制线程/推理线程分别绑到
  指定逻辑核；推理线程绑定失败直接报错退出 2，控制线程绑定失败终止。未指定则两者都不绑定（旧行为）。
- `--mlock`（Linux）：尝试 `mlockall(MCL_CURRENT)`，失败打印 `WARN mlockall failed` 并继续（不中断）。
- `--jerk-limiter`（timeline/live）：对每个 tick 的指令变化率按 `MotionLimits` 做 jerk 限幅。
- `--export-trace <path>`（仅 `--live`，否则报错退出 2）：把推理线程 `obs_capture`/`infer_start`/
  `infer_end`/`publish` 和控制线程 `servo_wake`/`rtc_tick`/`cmd_emit` 以 `CLOCK_MONOTONIC` 纳秒写
  NDJSON（每行一个 JSON）；事件在内存中缓冲，运行结束后排序一次性写文件，不在控制热路径做 IO。
  格式与真实 A/B 证据见 [REALTIME-EVIDENCE](REALTIME-EVIDENCE.md)。
- `--threads N`：ORT intra-op 线程数（0 = ORT 默认；仅 ort）；`--device N`：TRT 设备号（默认 0）。
- `--help`/`-h`：列出全部参数与示例，退出 0。
- 退出码：`0` 成功；`1` parity 不通过；`2` 用法/IO/manifest/模型加载/运行错误。
- stdout 固定摘要行（供脚本 grep）：
  - `PARITY case=<name> max_abs=<v> mean_abs=<v> cosine=<v>`（逐 case）+ 末行 `PARITY PASS` / `PARITY FAIL`
  - `BENCH backend=ort iterations=20 warmup=3 load_ms=... first_infer_ms=... forward_mean_ms=... min_ms=... mean_ms=... p50_ms=... p95_ms=... p99_ms=... max_ms=...`
  - `TIMELINE latency_ms=... source=measured|specified supply_period_ms=... chunk_span_ms=2000.000 servo_period_ms=1.000 chunks=4 ticks=... expected=... actual=... valid_ratio=... no_chunk=... not_ready=... expired=... chunks_received=... chunks_accepted=... steps_applied=... first_age_ms=... max_age_ms=... mean_age_ms=... held_ticks=... downstream=... nonfinite=... last_generation=... last_step=...`
  - `LIVE backend=ort seconds=5.000 ticks=... expected=... actual=... valid_ratio=... fail_closed=... chunks_inferred=... chunks_published=... chunks_accepted=... infer_failures=... infer_p50_ms=... infer_p95_ms=... infer_p99_ms=... infer_mean_ms=... tick_jitter_mean_us=... tick_jitter_p99_us=... tick_jitter_p999_us=... tick_jitter_max_us=... first_age_ms=... max_age_ms=... mean_age_ms=... held_ticks=... downstream=... nonfinite=... ctrl_cpu=... infer_cpu=... pin_attempted=... pin_ok=... mlock=... jerk_limiter=... ctrl_guard_alloc=... ctrl_guard_viol=... trace_events=... boundaries=... boundary_max_abs_delta_q=... boundary_max_jerk=...`
  - 首行：`ACT runner: backend=... artifact=... fixtures=... cases=... tolerance=... cosine_min=... load_ms=...`
  - 写 JSON 成功时末行：`JSON written: <path>`

## 4. JSON schema（`schema = "det-rt-act-runner/1"`）

`--json <path>` 写单个 JSON 对象（2 空格缩进，`python3 -m json.tool`/`json.load` 可读；NaN/Inf 写
`null`）。顶层固定键：

| 键 | 类型 | 含义 |
|---|---|---|
| `schema` | string | `"det-rt-act-runner/1"` |
| `tool` | string | `"det_rt_act_runner"` |
| `backend` | string | `"ort"` 或 `"trt"` |
| `model` | string | ONNX 路径（ort）或 `.engine` 路径（trt） |
| `fixtures` | string | fixtures 目录 |
| `case` | string | 请求的 case 选择（`all` 或具体名） |
| `tolerance` | number | 本次 parity 使用的 `max_abs` 容差（CLI 或 manifest） |
| `cosine_min` | number | 本次 parity 使用的 cosine 下限（manifest，默认 0.9999） |
| `capabilities` | object | `{"ort": bool, "trt": bool}`：本二进制编译进了哪些后端 |
| `load_ms` | number | 模型/引擎加载耗时（构造期；多次运行取最后一次统计，同进程一致） |
| `first_forward_ms` | number | 进程内首次模型前向耗时（含 ORT/TRT 一次性初始化） |
| `parity` | object | 仅当 `--parity`；见下 |
| `benchmark` | object | 仅当 `--benchmark`；见下 |
| `timeline` | object | 仅当 `--timeline`；见下 |
| `live` | object | 仅当 `--live`；见下 |

### 4.1 `parity`

```json
{
  "pass": true,
  "tolerance": 0.001,
  "cosine_min": 0.9999,
  "max_abs": 7.45058059692e-07,
  "mean_abs": 6.07137501772e-08,
  "cosine": 1.0,
  "cases": [
    {"name": "dataset_ep0_f0", "max_abs": 4.76837158203e-07, "mean_abs": 5.25851334844e-08,
     "cosine": 1.0, "finite": true, "tolerance": 0.001, "cosine_min": 0.9999, "pass": true}
  ]
}
```

- 比较对象是**反归一化后的 100×14 chunk**与 `.expected.f32`（逐元素、按 1400 个值）。
- `max_abs = max |a-b|`；`mean_abs = sum|a-b| / 1400`；`cosine = dot/(||a||·||b||)`。
- 汇总：`max_abs` = 各 case 最大值；`mean_abs` = 各 case 的 `mean_abs` 等权均值；
  `cosine` = 各 case 最小值；`pass` = 全部 case 通过。`finite=false` 时指标写 `null`、`pass=false`。
- 注意：`.expected.f32` 已是反归一化结果，runner 内部只做一次反归一化（模型归一化输出 → q），
  不把 expected 再反归一化。

### 4.2 `benchmark`

```json
{
  "iterations": 20, "warmup": 3,
  "load_ms": 456.978, "first_infer_ms": 48.958, "forward_mean_ms": 50.116,
  "model_forwards": 23,
  "latency_ms": {"min": 47.185, "mean": 51.632, "p50": 51.668, "p95": 55.798, "p99": 56.100, "max": 56.100},
  "samples_ms": [ ... N 个逐次样本 ... ]
}
```

- `latency_ms`：每次完整 `infer()`（图像/状态归一化 + 模型前向 + 反归一化 + 时间戳）的墙钟耗时
  （`steady_clock`，毫秒）；统计仅含 N 次实测，不含 warmup。`min/mean/max` 为最小/均值/最大；
  `p50/p95/p99` 用 **nearest-rank**：排序后取 `idx = ceil(p/100*N) - 1`（0-based，clamp）。
- `first_infer_ms`：benchmark 内第一次 `infer()` 的耗时（warmup 第一次或 N 第一次）；`forward_mean_ms`：
  实测 N 次中纯模型前向（不含预处理/反归一化）的均值（由 `ActEngineStats.forward_ns_total` 差值算）；
  `model_forwards`：进程累计成功前向次数（含 warmup/其他模式，诊断用）；`load_ms` 同顶层。
- `samples_ms`：N 个样本原值，便于复核分位数。

### 4.3 `timeline`

```json
{
  "latency_ms": 80.0, "latency_source": "specified",
  "supply_period_ms": 1920.0, "chunk_span_ms": 2000.0, "servo_period_ms": 1.0,
  "chunks": 4, "ticks": 7760, "duration_ms": 7760.0,
  "expected_returns": 7760, "actual_returns": 7680, "valid_ratio": 0.989690721649,
  "no_chunk": 80, "not_ready": 0, "expired": 0,
  "chunks_received": 4, "chunks_accepted": 4,
  "chunks_rejected_late": 0, "chunks_rejected_stale": 0, "chunks_rejected_old": 0,
  "chunks_rejected_invalid": 0,
  "steps_applied": 384,
  "first_age_ms": 80.0, "max_age_ms": 1999.0, "mean_age_ms": 1039.5,
  "held_ticks": 0, "last_generation": 4, "last_step": 99,
  "downstream_commands": 7680, "nonfinite_commands": 0,
  "jerk_limiter": false, "boundaries": 3, "boundary_window_ms": 8.0,
  "max_abs_delta_q": 0.927719, "boundary_max_abs_delta_q": 0.927719,
  "max_jerk": 1.85544e9, "boundary_max_jerk": 1.85544e9,
  "max_tracking_error": 0.0,
  "transition_compare": [
    {"blend": true, "jerk_limiter": false, "boundaries": 3, "downstream_commands": 7680,
     "nonfinite_commands": 0, "max_abs_delta_q": 0.177511, "boundary_max_abs_delta_q": 0.177511,
     "max_jerk": 2.21655e8, "boundary_max_jerk": 3.53092e7, "max_tracking_error": 0.0}
  ]
}
```

仿真规则（确定性，无墙钟/随机）：

- 实时推理产出 K 块真实动作内容；虚拟时间覆盖为：第 `i` 块 `start_ns = i * supply_period_ns`、
  `ready_ns = start_ns + latency_ns`、`generation = i+1`；`supply_period_ns = 2000ms - latency`。
- `servo_period = 1ms`；从 `t=0` 到 `end = (K-1)*supply_period + 2000ms`（不含 `end`）每 1ms 调一次
  `RtcController<14,100,8>::tick(t, 1ms, 0, out)`；块在 `t >= ready_ns` 时 `publish`。
- `chunks_received/accepted/rejected_*`、`ticks_no_chunk/not_ready/expired`、`steps_applied`、
  `first_age/max_age/mean_age`、`held_ticks`、`last_generation/last_step` 直接取自控制器 `Stats`；
  `expected_returns = ticks`；`actual_returns` = 返回 true 的拍数；`valid_ratio = actual/expected`；
  `mean_age_ms = sum_age_ns / actual_returns / 1e6`；`downstream_commands` = 收到有限指令的拍数
  （=actual）；`nonfinite_commands` 应为 0。
- `latency_source`：`"measured"`（默认，预热 2 + 5 次真实推理均值）或 `"specified"`（`--latency-ms`）。

- 指令过渡/限幅字段：`boundaries` = 块边界数（`chunks - 1`），`boundary_window_ms` = 边界前
  `kBoundaryWindowTicks`（8 拍）窗口；`boundary_max_abs_delta_q` / `boundary_max_jerk` 只统计边界
  窗口内的相邻指令差/加加速度，`max_abs_delta_q` / `max_jerk` 为整个 timeline 的最大值；
  `max_tracking_error` = 限幅后指令与原始动作块的最大偏差（未开 `--jerk-limiter` 时为 0）。
  timeline 顶层这组字段对应「块间余弦过渡开启 + 当前 `--jerk-limiter` 设置」；`transition_compare`
  数组总是额外给出同一块序列上 4 种组合（`blend` × `jerk_limiter`）的完整对比，供 `--timeline`
  一次跑出“开/关过渡”的实测数据。实测见 [REALTIME-EVIDENCE](REALTIME-EVIDENCE.md) §4。

### 4.4 `live`

```json
{
  "seconds": 5.0, "servo_period_ms": 1.0, "ticks": 5000,
  "expected_returns": 5000, "actual_returns": 4922, "valid_ratio": 0.9844,
  "fail_closed_ticks": 78,
  "chunks_inferred": 91, "chunks_published": 91, "chunks_accepted": 90, "chunks_received": 90,
  "chunks_rejected_late": 0, "chunks_rejected_stale": 0, "chunks_rejected_old": 0,
  "chunks_rejected_invalid": 0, "infer_failures": 0,
  "steps_applied": 342,
  "first_age_ms": 78.037, "max_age_ms": 137.039, "mean_age_ms": 82.710,
  "held_ticks": 0, "last_generation": 90,
  "tick_jitter_us": {"mean": 144.120, "p99": 1462.972, "p999": 1462.972, "max": 3438.451},
  "tick_period_ms": {"min": 0.076, "mean": 1.0001, "max": 5.1},
  "infer_latency_ms": {"min": 46.3, "mean": 55.037, "p50": 53.783, "p95": 60.078, "p99": 77.896, "max": 77.896},
  "infer_samples": 91,
  "downstream_commands": 4922, "nonfinite_commands": 0,
  "ctrl_cpu": 2, "infer_cpu": 3, "pin_attempted": true, "pin_ok": true,
  "mlock_requested": true, "mlock_ok": true, "jerk_limiter": false,
  "ctrl_guard_allocations": 0, "ctrl_guard_violations": 0, "trace_events": 0,
  "boundaries": 0, "boundary_window_ms": 8.0,
  "max_abs_delta_q": 0.0, "boundary_max_abs_delta_q": 0.0,
  "max_jerk": 0.0, "boundary_max_jerk": 0.0, "max_tracking_error": 0.0
}
```

- `ctrl_cpu` / `infer_cpu`：`-1` 表示未绑定；`pin_attempted` / `pin_ok`：是否请求绑定与全部绑定是否成功；
  `mlock_requested` / `mlock_ok`：是否请求与 `mlockall` 是否成功；`ctrl_guard_allocations` /
  `ctrl_guard_violations`：控制线程在 `thread_local` `malloc_guard` 下的堆分配次数 / 违规次数
  （正常应为 0；`reserve` 在 `lock()` 之前）；`trace_events`：`--export-trace` 写出的事件数
  （未开时为 0）；`boundaries` / `boundary_window_ms` 与 `max_abs_delta_q` 等过渡字段在 live 与
  timeline 共用（live 里统计所有已发布块边界，未开 `--jerk-limiter` 时 `max_tracking_error` 为 0）。

- 结构：预热 1 次 `infer()`（不发布，移出 live 窗口）；控制线程按 `steady_clock` 绝对目标
  `start_ns + k*1ms` 用 `sleep_until` 定时，`tick(actual_now, 1ms, 0, out)`；推理线程在后台循环
  `capture_ns=now → infer → rtc.publish(chunk)`（单写者/单读者，三缓冲无锁）；运行 `--seconds` 后
  停推理线程并 join，再读控制器统计。
- `chunks_inferred` = 推理线程尝试次数；`chunks_published` = 成功发布次数；`chunks_accepted` =
  控制器接受代次数（最后一两块可能在窗口结束前发布/未被下一拍消费，故 published 可与 accepted
  差 1）；`fail_closed_ticks = expected - actual`（启动首块就绪前的拍 + 任何断供/拒收拍）；
  `first_age_ms = first_age_ns/1e6`（首次有效指令的信息年龄 = 首个 ready 拍时刻 - 该块 `start_ns`）；
  `max_age_ms` = 窗口内最大信息年龄；`mean_age_ms = sum_age_ns/actual/1e6`。
- `tick_jitter_us`：每拍 `|actual - target|`（µs）的 mean/p99/max；`tick_period_ms`：相邻实际拍间隔
  的 min/mean/max——**min 可能极小**：若某拍因调度迟到（如 jitter > 1ms），下一拍目标已在过去，
  `sleep_until` 立即返回形成 catch-up 拍，两拍间隔可远小于 1ms；这是真实 1kHz 循环行为，`max`
  反映最长停顿。`infer_latency_ms`：后台线程每次完整 `infer()` 墙钟耗时（nearest-rank 分位数）。
- live 是**持续供给**压力测试：推理一旦完成就发布下一块（不按 2s 节拍限速）；因为本机单次推理
  ~50–55ms << 2s，窗口内每 ~55ms 就有新代次，信息年龄 ≈ 推理延迟 + 拍内相位，valid_ratio ~98–99%。
  2s 供给节拍与块到期/接续边界由 `--timeline` 覆盖。

## 5. 本地实测（本机 x86_64 CPU + ORT C++ 1.32.0，无 GPU；可复跑）

环境：Linux 7.0.0-44-generic x86_64；Intel i9-13980HX（32 逻辑核）；Ubuntu 24.04；g++ 13.3.0 /
clang++ 18.1.3；cmake 3.28.3；ONNX Runtime C++ 1.32.0（`third_party/onnxruntime-linux-x64-1.32.0`，
`libonnxruntime.so` 34.8MB）；ORT 未指定 `--threads`（默认线程池）。

复跑命令（在 `det-embodied-rt/` 下）：

```bash
./build_act.sh    # 下载/复用 ORT → CMake 配置 build-act-ort → 编译全部 → ctest → parity
# 或手动：
cmake -S . -B build-act-ort -DCMAKE_BUILD_TYPE=Release \
      -DDET_RT_ENABLE_ONNXRUNTIME=ON \
      -DONNXRUNTIME_ROOT="$PWD/third_party/onnxruntime-linux-x64-1.32.0"
cmake --build build-act-ort -j"$(nproc)"
ctest --test-dir build-act-ort --output-on-failure

BIN=./build-act-ort/det_rt_act_runner
MODEL=../act-baseline/export/act_aloha_fp32.onnx
FIX=tests/fixtures/act
$BIN --backend ort --model "$MODEL" --fixtures "$FIX" --parity  --json build-act-ort/evidence/parity.json
$BIN --backend ort --model "$MODEL" --fixtures "$FIX" --benchmark --iterations 20 --warmup 3 --json build-act-ort/evidence/bench.json
$BIN --backend ort --model "$MODEL" --fixtures "$FIX" --timeline --latency-ms 80 --chunks 4 --json build-act-ort/evidence/timeline80.json
$BIN --backend ort --model "$MODEL" --fixtures "$FIX" --timeline --json build-act-ort/evidence/timeline_measured.json
$BIN --backend ort --model "$MODEL" --fixtures "$FIX" --live --seconds 5 --json build-act-ort/evidence/live.json
```

上述证据 JSON/日志保存在 `build-act-ort/evidence/`（构建目录已 `.gitignore`，不入库；命令可复跑）。
最终一次实测（2026-12-14，本机）：

### 5.1 parity（`--parity`，容差 1e-3，cosine_min 0.9999）

| case | max_abs | mean_abs | cosine | 判定 |
|---|---|---|---|---|
| `dataset_ep0_f0` | `4.76837e-07` | `5.25851e-08` | `1.000000000` | PASS |
| `env_seed1000` | `7.45058e-07` | `6.88424e-08` | `1.000000000` | PASS |

`PARITY PASS`，退出码 0；加载 ONNX 约 0.46s（138MB，CPU session 含图优化）。与 Python ORT 独立
端到端校验（`act-baseline/evidence/07_fixtures_to_ort_e2e.log`：dataset `4.768e-07` / env `7.451e-07`）
同量级/同值，说明 C++ 预处理、归一化统计量、反归一化与 fixtures 语义一致。

FAIL 路径验证：`--tolerance 1e-9` 时输出 `PARITY FAIL`、退出码 1（不伪造通过）。

### 5.2 benchmark（`--benchmark --iterations 20 --warmup 3`）

| 指标 | ms |
|---|---|
| load_ms | 456.978 |
| first_infer_ms（含首次分配/预热） | 48.958 |
| forward_mean_ms（纯模型前向，20 次） | 50.116 |
| min | 47.185 |
| mean | 51.632 |
| P50 | 51.668 |
| P95 | 55.798 |
| P99 | 56.100 |
| max | 56.100 |

同机多次运行：完整 `infer()` p50 约 47–52ms、mean 约 47–56ms、P99 约 49–61ms（min 47.2–49.1ms）；
轻载 dry-run（见 `board/out/latest/BOARD-EVIDENCE.md`）约 p50 47.0–47.1 / P95 48.3–49.8 / P99 48.8–50.1ms。波动来自共享
CPU/线程池调度。**这些是 x86 CPU 数字，不是 Orin/GPU 数字**；板端 TRT 应显著更低（待实测）。

### 5.3 timeline（`--latency-ms 80 --chunks 4`，确定性）

| 字段 | 值 | 说明 |
|---|---|---|
| latency_ms / source | 80.000 / specified | 用指定延迟驱动虚拟时间线 |
| supply_period_ms | 1920.000 | = 2000 - 80 |
| chunk_span_ms / servo_period_ms | 2000 / 1 | 100 步 × 20ms；1kHz 伺服 |
| chunks / ticks | 4 / 7760 | `end = 3*1920+2000 = 7760ms` |
| expected / actual / valid_ratio | 7760 / 7680 / 0.989691 | 启动 80 拍无块 → fail-closed |
| no_chunk / not_ready / expired | 80 / 0 / 0 | 持续供给无断供、无过期 |
| chunks_received / accepted | 4 / 4 | 拒绝 late/stale/old/invalid 均 0 |
| steps_applied | 384 | 每块从第 4 步到第 99 步 = 96 步 × 4 |
| first_age_ms | 80.000 | 80ms 就绪 → 首次应用年龄 80ms（第 4 步） |
| max_age_ms | 1999.000 | 末步 1980–2000ms 内最大年龄 1999ms |
| mean_age_ms | 1039.500 | 窗口内平均信息年龄 |
| held_ticks | 0 | `hold_last_ns=0`，末项不保持 |
| downstream / nonfinite | 7680 / 0 | 下游收到指令数 = actual，全部有限 |

默认实测延迟（`--timeline`）：`latency_ms=54.997`（source=measured），`supply_period_ms=1945.003`，
`ticks=7836`，`actual=7781`，`no_chunk=55`，`expired=0`，`accepted=4/4`，`steps_applied=392`
（每块从第 2 步到第 99 步 = 98 步 × 4），`first_age_ms=55.000`，`max_age_ms=1999.997`，
`mean_age_ms=1027.621`，`held_ticks=0`。2000ms 边界接续由控制器"新块先处理、旧块后判过期"
保证：块在 `ready=start+latency` 时接受，下一块 `ready = 上一块 end = 2000ms`，无空拍。

### 5.4 live（`--live --seconds 5`）

| 字段 | 值 |
|---|---|
| ticks / expected / actual / valid_ratio | 5000 / 5000 / 4922 / 0.984400 |
| fail_closed_ticks | 78（首个 chunk 就绪前；`first_age_ms=78.037`） |
| chunks_inferred / published / accepted / received | 91 / 91 / 90 / 90 |
| infer_failures / chunks_rejected_* | 0 / 全 0 |
| infer_latency_ms min/mean/P50/P95/P99/max | 46.3 / 55.037 / 53.783 / 60.078 / 77.896 / 77.896 |
| tick_jitter_us mean/P99/max | 144.120 / 1462.972 / 3438.451 |
| first_age_ms / max_age_ms / mean_age_ms | 78.037 / 137.039 / 82.710 |
| steps_applied / held_ticks | 342 / 0 |
| downstream / nonfinite | 4922 / 0 |

同机另一次 5s 运行：actual=4950、valid=0.99、first_age=50.04ms、infer P50=53.07/P95=58.54/P99=63.24ms、
jitter mean=143.6/P99=1734.7/max=5225.0µs。轻载 dry-run（多次）：actual 4954–4957/5000（99.1%）、fail_closed 43–46、
infer P50/P95/P99 约 44–45ms、jitter P99 65–75µs、chunks 112–114。可见 x86 共享机调度抖动较大（p99 1.5–1.7ms、偶发 3–5ms
停顿），且 ORT 默认线程池与 1kHz 控制线程争核；板端应绑核/隔离（如 `taskset`、`chrt`/`SCHED_FIFO`
若权限允许）后再采集 live 数字，并与本表分开报告。`chunks_accepted=90` vs `published=91` 是最后一
块在窗口末尾发布、未被后续 tick 消费，不是丢块。

### 5.5 测试与构建回归

- 核心 `./build.sh`：38 组 / 488 CHECK + 36 CHECK_NEAR，全绿（未改动 `tests/test_core.cpp` 与
  `engine.hpp`/`rtc_controller.hpp` 核心路径）。
- 默认 CMake + ctest：`cmake -S . -B build-cmake && cmake --build build-cmake -j && ctest --test-dir build-cmake`
  → 1/1 `det_rt_core` Passed；默认选项下不新增目标、不引入依赖。
- ACT CMake（`build-act-ort`）ctest：3/3 Passed —— `det_rt_core`（0.09s）、`det_rt_act_adapter`
  （64 CHECK + 9 CHECK_NEAR，0.02s）、`det_rt_act_cli_help`。
- `clang++ -std=c++20 -O2 -Wall -Wextra -Werror` 语法检查：`src/act_ort_engine.cpp`、
  `src/det_rt_act_runner.cpp`、`src/act_trt_engine.cpp` 均通过（TRT 见 §8）；CMake 用 g++ 13.3
  `-Wall -Wextra -Werror` 编译通过。
- 源码/测试/工具目录 grep `\bTODO\b|\bFIXME\b`：无。
- 失败路径自测：未知参数/缺 `--backend`/缺模式/缺 `--model`/缺 fixtures/不存在的 case/未编译 TRT
  后端 → 均打印明确错误并退出 2；`--tolerance 1e-9` → `PARITY FAIL` 退出 1。

## 6. 构建（ORT 本地 / 板端）

### 6.1 ORT（本机 x86_64 与板端 aarch64 通用）

```bash
./build_act.sh                # 自动识别 x86_64→linux-x64 / aarch64→linux-aarch64
```
脚本行为：
1. 若 `third_party/onnxruntime-<arch>-1.32.0/include/onnxruntime_cxx_api.h` 与 `lib/libonnxruntime.so`
   不存在，则从 GitHub Release 下载
   `https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-<arch>-1.32.0.tgz`
   （x64 约 12.8MB）到 `third_party/`（已 `.gitignore`）；已存在则复用；`curl -C -` 支持断点续传。
2. `cmake -S . -B build-act-ort -DCMAKE_BUILD_TYPE=Release -DDET_RT_ENABLE_ONNXRUNTIME=ON
   -DONNXRUNTIME_ROOT=<dir>`；构建全部目标（核心 + `test_act_adapter` + `det_rt_act_runner`）。
3. `ctest --test-dir build-act-ort --output-on-failure`（3 项）。
4. 若 `../act-baseline/export/act_aloha_fp32.onnx` 与 `tests/fixtures/act/manifest.json` 存在，自动跑
   `--parity` 并写 `build-act-ort/act_parity.json`；否则打印 SKIP（不失败）。用 `--no-run` 可跳过。

选项：`--model <onnx>`、`--fixtures <dir>`、`--tolerance <float>`、`--ort-root <dir>`、`--clean`、
`--jobs <N>`、`--backend ort|trt`、`--help`。构建目录 RPATH 指向 ORT `lib/`，构建树内直接运行
无需 `LD_LIBRARY_PATH`；若把二进制拷到别处，需同时带 `libonnxruntime.so*` 或设
`LD_LIBRARY_PATH=<ort>/lib`。`third_party/`、`build-act*/` 均不入库；板端可重新下载或用
`--ort-root` 指向已有目录。

### 6.2 TensorRT（板端；x86 GPU 亦可）

前提：目标机有 CUDA Toolkit（`nvcc` 或 `/usr/local/cuda`）与 TensorRT 10（`NvInfer.h` + `libnvinfer.so`）。
Jetson Orin（JetPack）通常系统路径已有：`/usr/include/aarch64-linux-gnu/NvInfer.h`、
`/usr/lib/aarch64-linux-gnu/libnvinfer.so`、`/usr/local/cuda`。

```bash
# 一键（自动用系统路径；可加 --trt-root / --cuda-root 指定非标准路径）
./build_act.sh --trt
# 构建后直接用指定 engine 跑 parity（fp32 引擎 1e-3；fp16 引擎建议 5e-2 起）
./build_act.sh --trt --engine act_aloha_fp32.engine --tolerance 1e-3
```
等价手动 CMake：

```bash
cmake -S . -B build-act-trt -DCMAKE_BUILD_TYPE=Release \
      -DDET_RT_ENABLE_TENSORRT=ON \
      [-DTENSORRT_ROOT=/path/to/tensorrt] \
      [-DCUDAToolkit_ROOT=/usr/local/cuda]
cmake --build build-act-trt -j"$(nproc)"
ctest --test-dir build-act-trt --output-on-failure
./build-act-trt/det_rt_act_runner --backend trt --engine act_aloha_fp32.engine \
      --fixtures tests/fixtures/act --parity --tolerance 1e-3 --json parity-trt.json
```
CMake 侧：`DET_RT_ENABLE_TENSORRT=ON` 时 `find_package(CUDAToolkit REQUIRED)`、`find_library(nvinfer)`；
`TENSORRT_ROOT` 非空时在 `${TENSORRT_ROOT}/lib`、`lib64` 找 `libnvinfer`，include 目录取
`${TENSORRT_ROOT}/include`；同时给 `det_rt_act_runner` 编入 `src/act_trt_engine.cpp` 与
`DET_RT_HAS_TENSORRT=1`。`src/act_trt_engine.cpp` 直接 `#include <NvInfer.h>` 与
`<cuda_runtime_api.h>`，链接 `CUDA::cudart` + `nvinfer`（经 `det_rt_core` 的 INTERFACE 传递）。
本机无 CUDA/TensorRT 时 `./build_act.sh --trt` 会先检测 `nvcc`/`/usr/local/cuda` 并打印清晰错误退出 1
（已实测）；若不传 `--cuda-root` 且系统没有 CUDA，直接跳过。
**不需要**也**不允许**在 x86 上为 Orin 生成 `.engine`（TensorRT 引擎与 TRT 版本、GPU 架构绑定）。

## 7. 板端 TensorRT 引擎生成与运行（Orin / x86 GPU）

在目标板 `det-embodied-rt/` 下（ONNX 从 `act-baseline/export/act_aloha_fp32.onnx` 拷到板端，或按
`board/make_bundle.sh` 打包）：

```bash
# 1) fp32 parity engine（--fp32；老版本 trtexec 若无 --fp32 则省略，默认即 fp32；不要加 --fp16/--int8/--best）
trtexec --onnx=../act-baseline/export/act_aloha_fp32.onnx \
        --saveEngine=act_aloha_fp32.engine --fp32
# 2) fp16 性能 engine（精度口径不同；fp16 只用于性能，fp32 parity 才是门禁；容差从 5e-2 起，记录实测后收紧）
trtexec --onnx=../act-baseline/export/act_aloha_fp32.onnx \
        --saveEngine=act_aloha_fp16.engine --fp16

# 3) 构建 TRT runner（板端系统 TensorRT/CUDA）
./build_act.sh --trt

# 4) fp32 parity（必须 1e-3 内通过）
./build-act-trt/det_rt_act_runner --backend trt --engine act_aloha_fp32.engine \
    --fixtures tests/fixtures/act --parity --tolerance 1e-3 --json parity-fp32.json
# 5) fp16 parity（参考，容差 5e-2 起；记录实际 max_abs，不要冒充 1e-3）
./build-act-trt/det_rt_act_runner --backend trt --engine act_aloha_fp16.engine \
    --fixtures tests/fixtures/act --parity --tolerance 5e-2 --json parity-fp16.json
# 6) 延迟/时间线/live（数值含义同 §5，仅将 backend 换 trt + engine 换成对应 engine）
./build-act-trt/det_rt_act_runner --backend trt --engine act_aloha_fp16.engine \
    --fixtures tests/fixtures/act --benchmark --iterations 20 --warmup 3 --json bench-trt.json
./build-act-trt/det_rt_act_runner --backend trt --engine act_aloha_fp16.engine \
    --fixtures tests/fixtures/act --timeline --latency-ms 80 --chunks 4 --json timeline-trt.json
./build-act-trt/det_rt_act_runner --backend trt --engine act_aloha_fp16.engine \
    --fixtures tests/fixtures/act --live --seconds 5 --json live-trt.json
```

板端注意：
- 若 `trtexec` 生成 engine 时用了 `--fp16`，配合 `--tolerance 5e-2` 仅作参考；**fp32 engine 必须
  1e-3 通过**。若 fp16 parity 超 5e-2 或 fp32 超 1e-3：先查 engine 是否用错 ONNX/张量名/精度，再查
  TRT 版本/功耗墙/降频；不要改容差掩盖问题。
- 引擎张量名必须为 `image`、`state`（输入）与 `actions`（输出），类型 float32，形状固定
  `[1,3,480,640]` / `[1,14]` / `[1,100,14]`；不匹配时 `TrtActEngine` 在加载期返回错误并打印具体
  张量名/形状（退出 2），不做隐式重排/动态 shape。
- TRT 后端错误（engine 反序列化失败、CUDA 分配/`enqueueV3`/同步失败）会写 stderr 并返回 false；
  runner 退出非 0。engine 必须与板端 TensorRT 版本、GPU 架构匹配（在别处生成会反序列化失败）。
- 板端权限/功耗：`nvpmodel -q`、`jetson_clocks`、`tegrastats` 观察降频/温度；live 控制线程与推理
  线程争核时可用 `taskset` 绑核；如需 `SCHED_FIFO` 需相应权限（无权限时如实记录，不伪造）。
- 完整板端流程与证据采集见 `../board/BOARD-RUNBOOK.md` 与 `../board/run_board.sh`。

## 8. TensorRT 后端本地编译验证状态（诚实边界）

本机无 GPU、无 CUDA Toolkit、无 TensorRT SDK，因此**没有链接、没有运行 TensorRT 后端，也没有
跑通 CMake 的 `DET_RT_ENABLE_TENSORRT=ON` 全量构建**（CMake 该分支 `find_package(CUDAToolkit REQUIRED)`
在无 CUDA 的机器上会按预期失败；`build_act.sh --trt` 实测提前报错退出 1）。

为了尽量提前发现 API/类型错误，做了如下**头文件级编译检查**（仅编译 `src/act_trt_engine.cpp`
为对象文件，不链接、不运行）：

- TensorRT 头文件：NVIDIA/TensorRT OSS `release/10.13` 分支的 `include/`：
  `NvInfer.h`、`NvInferRuntime.h`、`NvInferRuntimeBase.h`、`NvInferRuntimeCommon.h`、
  `NvInferImpl.h`、`NvInferVersion.h`、`NvInferLegacyDims.h`、`NvInferPluginBase.h`、
  `NvInferRuntimePlugin.h`、`NvInferPluginUtils.h`（与 pip `tensorrt-cu12==10.13.3.9` 同版本线）。
- CUDA 头文件：`nvidia-cuda-runtime-cu12` wheel（12.9）的 `cuda_runtime_api.h` 等（来自本机 pip 缓存）。
  pip 包缺少 toolkit 的 `crt/host_defines.h`，检查时用了一个仅含 `__host__/__device__/__align__/
  __builtin_align__/CUDARTAPI` 等空宏/属性宏的 host 端 shim；**板端使用 JetPack 真 CUDA Toolkit，
  不需要也不应使用该 shim**。
- 命令：`g++ 13.3` 与 `clang++ 18.1`，`-std=c++20 -O2 -Wall -Wextra -Werror -Iinclude`（TRT/CUDA
  头目录用 `-isystem`）`-DDET_RT_HAS_TENSORRT=1 -fsyntax-only` 与 `-c`，两者均通过（`-c` 产物
  约 66KB/54KB）。本轮检查实际抓出并修复了 `cudaMallocHost` 需要 `void**`、`check_io` 误用
  `static` 两处真实编译错误。
- 仍需板端首编核对：`libnvinfer.so`/`CUDA::cudart` 链接、`createInferRuntime` 与引擎反序列化、
  `enqueueV3` 运行时行为、实际 engine 张量名/形状、以及 CMake `find_package(CUDAToolkit)`/
  `find_library(nvinfer)` 在 JetPack 上的路径发现（必要时用 `-DTENSORRT_ROOT`/`-DCUDAToolkit_ROOT`）。
- 结论：**TRT 后端 = 代码已按 TRT 10 API 实现 + 本机头文件级编译检查通过；未链接/未运行/无板端
  性能或 parity 数字**。板端首次构建如遇 API/路径差异，按编译错误与 `/usr/include/*/NvInfer.h`、
  `libnvinfer.so` 实际位置调整 `--trt-root`/`--cuda-root` 或 CMake 参数。

## 9. 已知边界与设计取舍

1. **TRT 未实跑**：所有 GPU/Orin 数字待板端采集；本文档不给出任何 TRT 延迟或 fp16 parity 实测值。
   fp16 容差 5e-2 仅来自 manifest 建议（纯 fp16 量化 expected chunk 的误差上界约 4.88e-4，网络内
   fp16 激活会放大；从 5e-2 起步、记录实测后收紧，不得用 5e-2 冒充 1e-3）。
2. **无 CUDA Graph**：单次 `enqueueV3`（含 H2D/kernel/D2H）在 ACT 的 20ms/步、2s/块时间尺度下
   CPU 提交开销很小；CUDA Graph 需固定输入地址与捕获/重放生命周期，会引入额外状态机与首帧捕获
   延迟，本轮不引入。若板端实测 CPU 提交成为瓶颈，再评估 Graph/持久 kernel。
3. **ORT 仅 CPU provider**：`src/act_ort_engine.cpp` 使用默认 CPU EP；未启用 CUDA/TensorRT EP。
   ORT 默认线程池（未指定 `--threads`）在本机 32 逻辑核上会占多核；板端跑 ORT 时可加 `--threads N`
   控制，且与 TRT 路径互不影响。ORT 首次前向/加载含图优化与分配（load ~0.46s、first_forward ~45ms），
   后续前向 ~50ms；`benchmark` 的 warmup 用于把首帧开销移出统计。
4. **horizon=100 与核心 50 分离**：`engine.hpp` 的 `kActionHorizon=50` 及 `SyntheticEngine` 保持不动；
   ACT 用 `RtcController<14,100,8>`、20ms 步长、100 步=2s；没有静默截断 100 步，也没有让核心 demo
   改成 100。核心 38 组回归不依赖 ACT/ORT。
5. **时间契约**：`start_ns` 必须填观测采集时刻（`ActObs.capture_ns`），不是推理开始；`infer_start_ns`
   仅诊断。晚到按实际应用时刻选步（80ms → 第 4 步），旧块到期即 fail-closed，末项默认不保持
   （`hold_last_ns=0`）。`--timeline` 用虚拟时间验证供给节拍；`--live` 用真实时钟验证 1kHz 控制线程，
   两者互补。
6. **live 持续供给不等于 2s 节拍**：后台推理线程完成即发布新块（压力测试），因此信息年龄 ≈ 推理
   延迟而非 2s 块尾年龄；真实策略按 2s 节奏重规划时应看 `--timeline`（80ms 延迟下 first_age=80ms、
   max_age≈1999ms）。`chunks_published - chunks_accepted` 通常 ≤1（窗口末尾发布未被消费）。
7. **x86 共享机调度抖动**：`--live` 的 tick jitter（mean ~0.14ms、p99 1.5–1.7ms、偶发 3–5ms）反映
   本机共享 CPU 与 ORT 线程池争核；`tick_period_ms.min` 可能极小（迟到后的 catch-up 拍）。板端应
   记录独立数字并注明是否绑核/隔离，不与 x86 混比。
8. **数据路径**：fixtures 从文件读入内存后归一化/拷贝；未接真实相机（V4L2/dma-buf/零拷贝）；
   图像归一化在 CPU（921600 像素，约 1–2ms 量级，已含在 `infer()` 总延迟内）；未做多 batch/多流。
9. **无闭环/成功率**：本轮只做模型前向 parity、延迟与时间契约验证；不跑 gym-aloha 闭环，不宣称
   任务成功率（成功判定见 `../act-baseline/README.md` §6）。
10. **fixtures/ONNX 版本绑定**：`act_aloha_fp32.onnx`（sha256 `8952564c…8354`）与 fixtures
    manifest 的统计量/哈希绑定；更换模型/导出/统计量后需同时重建 fixtures 与 manifest，runner 会
    校验 manifest 统计量与编译期常量一致（不一致拒绝运行）。
11. **runner 线程模型**：一个 `IActEngine` 实例/一个 TRT execution context 只由一个推理线程调用
    （live 中为后台线程；控制线程只调 `RtcController::tick`，块经无锁三缓冲从推理线程传给控制
    线程）；不要并发调用同一 engine 的 `infer()`（ORT Session/TRT context 非并发安全）。
12. **构建依赖**：默认核心零第三方依赖；ACT 路径依赖 ORT（自动下载到 `third_party/`，不入库）或
    板端 TensorRT/CUDA；ONNX（137MB）与 `.engine` 不入库。`docs/ACT-BACKEND.md` 与源码无
    `TODO/FIXME` 占位。

## 10. 相关文档

- `../act-baseline/README.md`：模型/revision/权重哈希、归一化语义、参考运行与 §6 成功判定。
- `../act-baseline/export/README.md`、`../act-baseline/export/ONNX_MANIFEST.json`：ONNX 导出与
  Python ORT parity。
- `tests/fixtures/act/README.md`：fixtures 文件、哈希、manifest 字段。
- `docs/ACTION-CONTRACT.md`：动作块时间契约（20ms/50 步例子、80/100/120/140ms 练习、持续/断供）。
- `../board/BOARD-RUNBOOK.md`、`../board/run_board.sh`：板端 preflight → build → engine → parity →
  bench/timeline/live → 证据采集（本 runner 的 CLI/JSON 被其调用）。
- `docs/ARCHITECTURE.md`、仓内 `docs/diagrams/` 与 `../../docs/diagrams/`：架构图（含 ACT pipeline /
  det architecture / time contract / board runflow）。
- `docs/REALTIME-EVIDENCE.md`：1 kHz 零堆分配、CPU 绑核/抢占 A/B、块间过渡/jerk、真实 trace 与
  pipe/SHM 传输实测（2026-12-29，原始输出在 `docs/evidence/`）。

## 11. 常驻推理桥与仿真接入（2026-12-17）

`det_rt_act_runner` 仍是预检/parity/benchmark/timeline/live CLI；新增 `det_rt_act_bridge`
（`src/act_runtime_bridge.cpp`，同一 `ActEngineBase`/`IActEngine`）把逐帧推理暴露给外部循环：

- 启动后输出一行 `READY <load_ms>`；之后每次请求 = 88 字节头（`DETR`、version=1、frame_id、
  capture_ns、raw state[14]）+ 921600 字节 raw RGB；响应 = 40 字节头（`ACTR`、status、msg_len、
  frame_id、steps=100、dof=14、infer_ms）+ 100×14 float32 反归一化动作（错误时接 UTF-8 消息）。
- `experiments/closed_loop/runtime_worker.py` 用同一协议实现与 `PolicyWorker` 对齐的
  `send/poll/recv/infer/close`；`run_closed_loop.py --policy-backend ort` 让仿真时钟与实时两条
  路径都消费 C++ Runtime 输出（`--policy-backend python` 保留 PyTorch 参考路径）。
- 桥支持 `--warmup N`（默认 1，`--warmup 0` 关闭）：在输出 `READY` 前用零输入走一次完整
  `ActEngineBase::infer()`（归一化→后端→反归一化），预热失败按启动失败退出 2。2026-12-17
  本机 macOS arm64 / ORT CPU / `--threads 1` / env_seed1000 fixture 实测：改动前 3 个新进程首个真实
  `infer_ms` = 89.2 / 89.2 / 89.4 ms，稳态中位 wall ≈ 44.1–44.6 ms；默认预热后首请求 = 48.4–55.9 ms，
  稳态 `infer_ms` 中位 ≈ 44.6–44.9 ms；对照 `--warmup 0` 首请求仍为 90.6 ms。代价是 `READY`
  握手（以及 `RuntimeWorker.load_s`）等量增加约一次前向的启动时间，**不减少稳态计算**，也不是任务效果证据。
- 2026-12-17 本机 macOS arm64 + ORT 1.32.0 osx-arm64 实测：`./build_act.sh` 构建 runner/bridge
  成功（5 个 ctest 全过，含 skill runtime）；`--parity` 两个 fixture `max_abs = 9.53574e-07 / 9.68575e-07`
  （与 Linux x86 记录同量级）；`test_runtime_bridge.py` 用真实 bridge + 真实 ONNX + 假环境验证
  `run_realtime` / `run_simulated` 接线通过（14 checks；新增真实墙钟时间戳顺序、`obs_age_wall_ms_mean` 聚合与 `infer_wall_ms_mean` 下界断言；仍为假环境接线，不是完整 MuJoCo 回合或任务效果证据）。
- 2026-12-17 真实 MuJoCo smoke（macOS arm64 CPU，MUJOCO_GL=glfw，临时 ACT venv，seed 1001，
  ORT 与 Python 各一次 `--mode smoke --threads 1`）：两后端 reference+realtime 均成功并 `SMOKE PASS`；
  ORT 实时回合 234 步/成功，`infer_ms_mean=57.39`、`obs_age_wall_ms_mean=951.75`，Python 实时 237 步/成功、
  `infer_ms_mean=103.40`、`obs_age_wall_ms_mean=975.78`。同次修复了 smoke 把“成功提前终止”误判失败、
  以及 Apple Silicon 上 Python worker 自动选 MPS 导致 CPU 张量报错（显式 `policy.to("cpu")`）。
  另跑 `--mode reference --seeds 1000,1001,1002 --policy-backend ort --threads 1`：真实 MuJoCo reference 成功标记
  `[False, True, True]` 与历史 native **3/3 一致**（步数 400/241/264；历史 native 400/229/281，reward/步数不逐位复现）。
  另跑一次本地真实 MuJoCo 2×3（`--mode 2x3 --seeds 1000,1001,1002,1005,1009 --policy-backend ort --threads 1`，30 回合）：
  无过期拒收/无效拍/超期请求；额外延迟升高时队列空等上升、覆盖率下降；成功数不稳定，不作交接策略/成功率结论。
  以上均为本地小样本 CPU 运行，不能作受控实时性能或成功率结论，详见 [REAL-MUJOCO-SMOKE-2026-12-17.md](../experiments/closed_loop/REAL-MUJOCO-SMOKE-2026-12-17.md)。
- 边界：本地真实 MuJoCo 实验矩阵已完成并归档（ORT 2×3 两批、Python 2×3、两后端 reference3、两后端 jitter4、ORT 线程 t1/t4/t8 交错 18 次 reference、6 次无/有 CPU 负载 smoke、ORT/Python 实时交错 smoke 各 4 次；详情见同一记录）。
  关键观察：同配置 ORT 两批成功标记仅一致 27/30（总成功 11/30→8/30），说明共享主机小样本实时任务结果不稳定；线程交错中 t1/t4/t8
  运行均值约 47.06/46.27/52.90ms 且全部 3/3 reference 对齐，无可宣称胜者；8 个 `yes` 负载下 3 次 smoke infer 均值约 95.98ms vs 无负载 65.74ms
  （queue 320 vs 213ms），但无负载一次 tick lateness P95 异常 846ms，调度迟到对照无结论；ORT/Python 实时交错 8/8 成功、infer 均值 90.33 vs 99.36ms 区间重叠。
  以上均为本地共享主机经验，不能外推稳定倍率/后端排名/成功率；尚未做随机交错更多批次、Linux 受控复测或置信区间，TRT/Orin/ROS 2/真机未验证。
- `build_act.sh` 现在按 `uname -s`+`uname -m` 选择 ORT 发行包（linux-x64 / linux-aarch64 /
  osx-arm64 / osx-x86_64）并检查对应 `.so`/`.dylib`；默认 ONNX 路径按 `ACT_BASELINE_DIR` →
  `../act-baseline` → `../支撑资料/act-baseline` 自动查找。
