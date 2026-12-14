# 架构与设计取舍（det-embodied-rt）

> 图：分层架构 [diagrams/02-det-architecture.svg](diagrams/02-det-architecture.svg)、时间契约 [diagrams/03-time-contract.svg](diagrams/03-time-contract.svg)、
> ACT 流水线 [diagrams/05-act-pipeline.svg](diagrams/05-act-pipeline.svg)、板端流程 [diagrams/06-board-runflow.svg](diagrams/06-board-runflow.svg)。
> 图源在交付包 `oss/docs/diagrams/src/`，由 `oss/docs/diagrams/build.sh` 重绘并复制到本仓 `docs/diagrams/`（不要手改副本）。

## 0. 两条引擎路径与分层

| 层 | 合成/兼容路径（保留，37 组回归） | ACT 路径（部署路径） |
|---|---|---|
| 接入层 | `ObsFrame{frame_id, capture_ns, camera_means[3]}` | `ActObs`：raw RGB 480×640 HWC uint8 + raw state[14] + capture_ns |
| 引擎层 | `SyntheticEngine : IEngine` → `ActionChunkOut` 50×14 | `ActEngineBase` 归一化 → `IActEngine`（`OrtActEngine` / `TrtActEngine`）→ 反归一化 → `ActActionChunk` 100×14 |
| 衔接层 | `RtcController<14,50,8>`（1000ms 块） | `RtcController<14,100,8>`（2000ms 块）；`act_chunk_to_rtc()` |
| 执行安全层 | `SafetySupervisor` + `JerkLimiter`（两路共用） | 同左 |
| 资源层 | 静态 arena / KV 池 / 零分配门禁 / `engine_cache`（共用） | 同左 |

- **合成路径**是 50Hz/50 步/20ms 步长的兼容例子，也是 37 组 / 470 CHECK 回归与 `det_rt_demo`/`det_rt_timeline_demo` 的载体；
  它保留不动（不因接 ACT 而改 `engine.hpp`/`rtc_controller.hpp` 核心路径）。
- **ACT 路径**是真实模型部署路径：100 步/块、20ms/步、覆盖 `0–2000ms`、默认 `hold_last_ns=0`；后端通过 `IActEngine` 抽象，
  换 ORT/TensorRT/未来模型只换来后端实现。ACT 实测见 [ACT-BACKEND.md](ACT-BACKEND.md)。


## 1. 为什么用区间图着色而不是"预分配一个够大的池"

朴素预分配只是把峰值累加搬到启动期：64 张激活张量线性累加 1152 MiB，其中绝大多数张量的生命周期只重叠两三步。按生命周期区间做贪心着色（尺寸降序、最低可容纳地址）后同一份图只要 192 MiB（-83.3%）。

约束是硬的：**只要两张张量在时间上重叠，它们的地址区间就不能重叠**。`test_arena` 对规划结果做 O(n²) 两两校验，这条性质坏掉测试立刻红。

上限：贪心不是最优（区间图着色是 NP-hard 的，最优解需要 ILP）。够用即可——差几个百分点不影响能否塞进 24GB 切片。

## 2. 为什么三缓冲而不是无锁队列 / 双缓冲

控制环要的是**最新一帧**，不是每一帧。队列会在生产者快于消费者时堆积，双缓冲需要读写双方互相等。三缓冲让写端只写自己独占的槽、读端只读自己独占的槽，交接靠一次 `atomic exchange`：两端都是 wait-free，最坏执行时间 O(1)，读端不会因为写端忙而重试。

代价：中间值会被覆盖（对"要最新指令"的控制环是特性，不是缺陷）。

## 3. 为什么按实际应用时刻选步（取代 `delay_steps` 钳位）

策略动作步长 `step_period_ns` 与伺服周期 `servo_period_ns` 是两件事。第 `s` 步覆盖
`[start + s·P, start + (s+1)·P)`；伺服拍只是在这个区间里采样。`tick()` 每次按
`s = floor((now - start) / P)` 选步：

- 推理 10ms、策略/伺服都是 1ms：`ready=10ms` 时从第 10 步开始（旧实现 `delay_steps=10` 的结果碰巧相同）；
- 50Hz 策略、50 步/块、步长 20ms、推理 80ms：`ready=80ms` 时从第 4 步开始——`80/20=4` 个策略间隔、
  `80/1=80` 个控制节拍；丢掉已经过期的 0–3 步，但**不丢整块**，也不从第 0 步重放；
- 块带显式有效期 `[start, start + steps·P + hold_last_ns)`。默认 `hold_last_ns=0`：50Hz 例的末步只覆盖
  `980–1000ms`，`1000ms` 起过期 fail-closed，旧块不可无限复用、末项不无限保持；
- **末项钳位不代表仍有效**：50 步 × 1ms、延迟 57ms 的块，`ready=57ms` 已超过 `end=50ms`，旧实现把
  `delay_steps` 钳到 49 并返回末项；新实现按 `late` 拒收整块，`out` 不被写。
- **ACT 100 步/20ms**：同一套规则套在 `RtcController<14,100,8>` 上——`ready=80ms` 从第 4 步开始、步 4/5/6/7 在
  `80/100/120/140ms` 应用（首次 80ms、均值 110ms）；末步覆盖 `1980–2000ms`，默认 `hold=0` 在 `2000ms` 过期；
  若只消费前 K 步，必须显式设 `steps=K` 并声明每块实际时长/再查询周期，不得截成 50 步后称整块等价。

完整契约、80/100/120/140ms 纸上练习与持续供给/中途断供两条时间线见
[ACTION-CONTRACT.md](ACTION-CONTRACT.md)。`test_time_contract_50hz` / `test_late_chunk_rejected` /
`test_old_generation_and_invalid_chunks` / `test_continuous_vs_outage_timeline` 等回归覆盖旧 bug；
`det_rt_timeline_demo` 以虚拟时间打印两条时间线与拒收矩阵。

## 4. 为什么过渡基准是"切换瞬间的指令"而不是"上一拍输出"

第一版实现用上一拍输出做插值基准，结果 8 拍过渡里误差被反复放大：90 的跳变在第 3 拍就冲到 23/拍。正确做法是在切换瞬间把当前指令快照到 `blend_from_`，整段过渡都从同一个基准插值——单拍最大跳变降到 14.7（理论值 90 × 0.163）。这个 bug 是 `test_rtc_controller` 抓出来的。

## 5. 为什么 fail-closed 而不是"尽力而为"

控制环只有两种合法输出：可执行的指令，或者明确的"没有指令"。后者由上层转入阻尼刹停。
因此 `tick()` 在无块 / 未就绪 / 块到期 / 超时 / 迟到 / 旧代次 / NaN·Inf / 时间戳倒挂时返回 `false`，
且**不写 `out`**，绝不返回上一次的指令或末项假装正常——静默复用旧指令在真机上等于失联。
拒收原因与拍级失败原因分别计数，见 `Stats`；被拒收的新块不打断仍在有效期内的旧块，旧块过期后没有任何兜底。

## 6. 已知上限（写在这里，避免面试被问穿）

- `plan_static_arena` 是 best-fit 贪心，不是最优解（区间图着色 NP-hard），差几个百分点；也不支持 in-place 别名（两张张量共享同一块内存）。
- `PagedKvPool` 的前缀索引是线性扫（块数上百以内够用），上千块要换哈希；共享前缀块只读，写新 token 前必须显式分配新块（没有 copy-on-write）。
- `JerkLimiter` 是二阶跟踪 + 加速度变化率钳制，带速度前馈但**不是时间最优**（Ruckig 那种闭式解）；优点是零依赖、零分配、行为可预测。
- `sm_partition.hpp` 的 Green Contexts 路径未在本机编译过。
- 时间契约只支持单一时钟域；跨时钟域对齐/残差不在本实现内。`BlendTicks` 按 `tick()` 调用次数推进，要求按伺服周期调用；不插值，策略步在区间内保持。
- 零分配口径只覆盖**有效路径**：新 `test_zero_alloc_steady_state` 断言 10 万拍全部返回有效动作
  （`expected=actual=100000`）时 `operator new=0`；旧测试固定 `ready_ns` 实际只有约 51 拍有效。
  门禁只拦 `operator new`（含对齐版）；`malloc` 直调由 `tools/` 的 `LD_PRELOAD` 变体在 Linux 上单独自测通过，默认构建不启用。
- 测试/demo 的**合成路径**是确定性仿真的虚拟时间；**ACT 路径**用真实 ONNX 模型 + ORT CPU 实测（parity/bench/timeline/live），
  但 TRT/CUDA、Orin、真实相机/dma-buf 与真机闭环反馈仍未验证（见 §8）。
- `TrtActEngine` 代码按 TensorRT 10 API（反序列化 `.engine`、`setTensorAddress`、`enqueueV3`、pinned host）实现并做过头文件级编译检查，
  但本机无 CUDA/TensorRT SDK：**未链接、未运行、未做 CMake TRT 全量构建**；板端首次构建需现场核对。
- ACT 100 步块默认 `hold_last_ns=0`；若下游依赖末项保持，必须显式写 `hold_last_ns` 并承担到期语义，不能假设“末项一直有效”。
- ACT 与原生 `lerobot-eval` 的同 seed 闭环一致性与 2×3 联合实验**尚未做**；ACT 输入目前来自 fixtures / 板端流程，不是真实相机零拷贝。

## 7. ACT 路径：后端抽象与 100-horizon / 20ms

```
raw RGB 480×640 HWC uint8 + raw state[14] (+ capture_ns)
  → ActEngineBase：/255 → NCHW (1,3,480,640) → ImageNet mean/std + eps 1e-8；state (x−mean)/(std+1e-8) → 1×14
  → IActEngine：image [1,3,480,640] + state [1,14] → actions [1,100,14]（归一化，固定 shape、float32，按名绑定）
       ├─ OrtActEngine：ONNX Runtime C++ CPU provider（本机已测）
       └─ TrtActEngine：TensorRT 10 .engine（反序列化 + setTensorAddress + enqueueV3 + pinned host + stream；仅板端）
  → act_unnormalize_actions：x·std + mean（无 eps、不 clip）→ 绝对关节目标
  → ActActionChunk：100×14、20ms/步、2s、start=观测采集、ready=就绪、hold_last_ns=0
  → act_chunk_to_rtc() → RtcController<14,100,8>（1kHz 伺服）→ SafetySupervisor → JerkLimiter
```

- **后端抽象**：`IActEngine` 只负责「归一化输入 → 归一化动作块」，预处理/反归一化/时间契约都在适配层与控制器；
  `engine_cache` 的绑定语义（模型/形状/TRT 版本/架构/精度）仍适用：TRT `.engine` 与 TensorRT 版本 + GPU arch 强绑定，必须目标机现场构建。
- **形状与容差**：`image 1×3×480×640`、`state 1×14`、`actions 1×100×14`；fp32 parity `max_abs ≤ 1e-3`、`cosine ≥ 0.9999`；
  本机 C++ ORT 实测 `dataset_ep0_f0` `4.76837e-07`、`env_seed1000` `7.45058e-07`；fp16 仅板端参考（tolerance 5e-2 起，未实测）。
- **时间线**：`--timeline --latency-ms 80 --chunks 4`：expected `7760` / actual `7680` / no_chunk `80` / expired `0`；
  `--live --seconds 5`：ticks `5000` / actual `4922–4950`（98.4–99.0%）；x86 共享机抖动大，板端应绑核/隔离后再采 live 数字。
- CLI/JSON schema/构建与板端 TRT 命令见 [ACT-BACKEND.md](ACT-BACKEND.md)。

## 8. 板端数据流与边界

- **板端流程**（详见交付包 `oss/board/BOARD-RUNBOOK.md` 与图 `diagrams/06-board-runflow.svg`）：
  `00_preflight`（环境/GPU/TRT/权限/功耗）→ `01_build`（det 37 组 + ACT runner + RoboTrace）→
  `02_prepare_model`（ONNX sha256；TRT 现场建 fp32 parity + fp16 perf engine）→ `03_parity`（ORT 1e-3 / TRT fp32 1e-3 / fp16 5e-2 参考）→
  `04_bench`（det 核心 + ACT `--benchmark/--timeline/--live` + RoboTrace；Orin 采 tegrastats）→
  `05_root_trace`（root：PMU/eBPF/ftrace）→ `06_collect_evidence`（`BOARD-EVIDENCE.md` + `evidence.json` + RunManifest 口径 `run-meta.env`）。
- **板端数据流**：相机/状态采集（目标：V4L2/dma-buf + 同刻 state）→ `ActObs` → 归一化 → ORT/TensorRT → `ActActionChunk` →
  `RtcController<14,100,8>` → Safety/Jerk → 下游执行（目标：CAN/关节）；`05_root_trace` 对同一条链做 7 跳观测。
- **边界**：本仓已实测的是**本机 x86 CPU + ORT**路径；TensorRT/CUDA、Orin/aarch64、真实相机/dma-buf/CAN、真机关节与任务反馈、
  跨时钟域、root 端 eBPF/PMU 真实短链都**未验证**。板端步骤写成“板端待测/未运行”，未实测数字不写进文档/简历。
- **不夸大**：`--timeline` 是 RtcController 时间契约仿真（延迟来自实测/指定）；`--live` 是真实时钟 1kHz 控制线程 + 后台推理线程，
  但仍是本机测试，不是 Orin/真机；`--parity` 只证明数值等价，不代表闭环任务成功率。
