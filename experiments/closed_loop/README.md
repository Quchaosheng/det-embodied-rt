# experiments/closed_loop — ACT + gym-aloha 仿真闭环

把「观测 → 推理 → 动作块 → 按时间应用 → 环境反馈」闭起来的实验脚本。
2026-12-17 从本地交接包 `项目/支撑资料/experiments/closed_loop/` 迁入本仓库；
历史 evidence（JSON/MD/视频/图）与图表脚本留在本地，不入库。

> **范围**：ACT（不是 VLA）+ MuJoCo 仿真 + CPU 推理；小样本（n=4~5/组），
> 只用于验证时间契约/交接策略与方法，不作成功率估计或显著性结论。

## 文件

| 文件 | 作用 |
|---|---|
| `run_closed_loop.py` | 主脚本：`reference`、`2x3`、`jitter`（8 请求）、`jitter4`（4 请求）、`prefetch_ab`、`smoke`；JSON/MD/per-step 输出；`--policy-backend python|ort|trt` |
| `action_handoff.py` | 动作块有效期契约 `[request_tick, request_tick+100)` 与选步纯函数（两种策略共用） |
| `runtime_worker.py` | 常驻 C++ 运行时客户端：与 `det_rt_act_bridge` 的 stdin/stdout 二进制协议，接口对齐 `PolicyWorker` |
| `test_action_handoff.py` | 离线回归（纯标准库）：第 99/100/101 拍、跨回合迟到、两种策略、异步预取；用假环境直接跑 `run_realtime` |
| `test_runtime_worker_timeout.py` | 实时路径期限回归：bridge 不读 stdin（管道写阻塞）、静默 stdout、响应体卡住、慢但在期限内成功、abort 回收与 runner 重启 |
| `test_runtime_bridge.py` | 端到端（需 numpy + 已构建 bridge + ONNX）：fixture 对齐 PyTorch 参考，并验证 `run_realtime` / `run_simulated` 消费 C++ Runtime 输出 |

## 外部资产（不入库）

仓库不含模型权重、ONNX 或 MuJoCo/LeRobot 依赖。按以下顺序找 ACT baseline 资产目录（含 `snapshot/model` 或 `export/`）：

1. 环境变量 `ACT_BASELINE_DIR`；
2. `det-embodied-rt` 同级 `../act-baseline`（旧扁平交付包）；
3. `../支撑资料/act-baseline`（本机交接包布局）；
4. `det-embodied-rt/act-baseline`。

完整 `reference/2x3/jitter` 需要 ACT venv（torch + lerobot + gym-aloha + mujoco）；
本仓库只要求 Python 3.9+ 与 numpy 即可跑 `ort` 后端的接线测试。

## 两种推理后端（同一仿真环境分别消费）

```bash
# 0) 构建 C++ ACT 运行时 + 常驻桥（首次联网获取 ORT C++；ORT 模型路径自动查找，也可 --model / ACT_BASELINE_DIR）
./build_act.sh

cd experiments/closed_loop

# 1) 参考后端：LeRobot PyTorch 策略（默认；需 ACT venv）
MUJOCO_GL=egl ../../../支撑资料/act-baseline/.venv/bin/python run_closed_loop.py \
  --mode smoke --seeds 1000 --out /tmp/closed_loop_python

# 2) C++ Runtime 后端：det_rt_act_bridge → ActEngineBase → OrtActEngine（与 det_rt_act_runner 同一实现）
MUJOCO_GL=egl ../../../支撑资料/act-baseline/.venv/bin/python run_closed_loop.py \
  --mode smoke --seeds 1000 --policy-backend ort --threads 1 --out /tmp/closed_loop_ort
```

### TensorRT 后端（目标 GPU 机器）

`--policy-backend trt` 需要 `--engine PATH`（在目标 GPU 上用 `trtexec` 生成的 engine）与已构建的
`build-act-trt/det_rt_act_bridge`（`./build_act.sh` 的 TensorRT 分支，或 `--act-bridge` 指定）。
入口会先校验 engine 文件存在；本机无 CUDA/TensorRT，未实测，仅验证了参数校验与缺省 bridge 的报错路径。
`--trt-device N` 选 CUDA 设备（默认 0）。`--response-timeout S`（默认 30s，ort/trt 生效）是实时路径
一次请求从发出到完整响应（头+动作体）的总期限；超时后 bridge 进程被终止并重新拉起，本拍 fail-closed。

```bash
MUJOCO_GL=glfw ../../../支撑资料/act-baseline/.venv/bin/python run_closed_loop.py \
  --mode smoke --policy-backend trt --engine /path/to/act_algo.engine --threads 1 \
  --out /tmp/closed_loop_trt
```

`--policy-backend ort` 时 `run_simulated` 与 `run_realtime` 都把同一份观测交给 C++ Runtime：
raw RGB 480×640 HWC uint8 + raw state[14] → 归一化 → ORT → 反归一化 100×14 → 闭环选步/有效期。
`--onnx PATH`、`--act-bridge PATH` 可显式指定模型与 bridge（默认 `build-act-ort/det_rt_act_bridge`）。
桥默认在 `READY` 前做 1 次零输入预热，避免首个真实请求承担模型冷启动成本（`--warmup 0` 可关闭用于冷启动对照；详见 [`docs/ACT-BACKEND.md`](../../docs/ACT-BACKEND.md) §11）。
输出的 JSON `config` 会记录 `policy_backend` 与 `policy_artifact`，避免两组证据混淆。
`--threads` 对 python 后端是 torch 线程数，对 ort 后端是 ORT intra-op 线程数；本机 macOS 实测
ACT 前向 1 线程最快（见 `docs/ORT-IO-REUSE-EXPERIMENT.md`），板端请自行复测。

### C++ 桥协议（`runtime_worker.py` ↔ `src/act_runtime_bridge.cpp`）

启动后第一行文本：`READY <load_ms>`（失败为 `ERROR <msg>`）。之后每个请求：
88 字节头 `<4sII4xQQ14f>`（magic `DETR`, version=1, flags, frame_id, capture_ns, state[14]）+
921600 字节 RGB；响应：40 字节头 `<4sII4xQIId>`（magic `ACTR`, status, msg_len, frame_id, steps=100,
dof=14, infer_ms）+ `status==0` 时 100×14 little-endian float32（反归一化动作）。
`infer_ms` 为 bridge 内 `engine->infer()` 墙钟耗时；错误帧返回 status=1 + UTF-8 消息，不终止进程。
实时路径（ort/trt）的请求发送与响应读取都带同一个绝对期限 `response_deadline`（单调时钟，默认 30s，
`--response-timeout` 可调）：900 KiB RGB 请求超过管道缓冲时用非阻塞写 + deadline 防止卡死，
半包响应也受同一期限约束；超时/进程退出会终止并回收 bridge，下一拍重新拉起，本拍 fail-closed。
`inference_error_count` / `inference_errors` 记录实时路径的错误事件。

### 可选传输：POSIX 共享内存（`--transport shm`，2026-12-29）

`det_rt_act_bridge --transport shm --shm-name /<name> [--shm-eventfd <fd>]` 用 `/dev/shm/<name>`
上的双槽共享内存替代 stdin/stdout（默认仍是 `--transport pipe`，既有协议不变）。`RuntimeWorker`
传 `shm_name="/<name>"` 即自动走 SHM（`enable_shm_eventfd=True` 时用 eventfd 唤醒，否则 50 µs 轮询）：
请求槽内带请求头 + RGB + state，响应槽内带状态 + 100×14 动作；C++ bridge 把请求槽里的 RGB 指针
直接交给预处理，不在桥内再拷贝一次；Python 端仍需把 RGB 拷贝进 SHM 槽位一次。同一时刻只有一个
在途请求（请求/响应序号单调递增）。bridge 退出时 unlink 自己的 SHM 对象；启动时发现同名残留对象
fail-closed（不抢占），防止误连旧实例。

```bash
python3 test_bridge_shm.py        # 16 checks：pipe/SHM 动作逐位一致、轮询/eventfd、8 帧序号轮转、清理与参数
python3 bench_bridge_transport.py --frames 300   # pipe vs SHM 往返延迟（mock backend，只测 IPC）
```

2026-12-29 本机 i9-13980HX 实测（mock backend，300 帧，p50/p99）：pipe 1.444/2.140 ms、
SHM+eventfd 1.023/1.963 ms、SHM+50µs 轮询 0.949/1.923 ms；p50 约降 29%，p99 差别不大且受单次
运行波动影响。该基准包含 Python 侧编码/解码，不是模型推理吞吐，也不代表真实 ONNX 端到端延迟；
完整数据见 `docs/REALTIME-EVIDENCE.md` §6。SHM 目前只在 mock backend 路径下验证，真实 ONNX 下的
SHM 数值一致性未在本机跑过（缺 `../act-baseline` ONNX 时 `test_runtime_bridge.py` 打印 SKIP）。

## 回归测试

```bash
python3 test_action_handoff.py            # 纯标准库，无需模型/venv；46 checks（含 smoke 提前成功判定、异步预取）
python3 test_runtime_worker_timeout.py    # 需 numpy；13 checks（静默桥绝对期限、send 阻塞写、半包响应、abort/重启、慢但及时）
python3 test_runtime_bridge.py            # 需 numpy + build-act-ort/det_rt_act_bridge + ONNX；缺任一打印 SKIP
```

`test_runtime_bridge.py` 已验证的内容（2026-12-17，macOS arm64 + ORT 1.32.0）：
fixture `env_seed1000` 与 PyTorch 参考 `expected.f32` 的 `max_abs = 9.686e-07 ≤ 1e-3`，同一 bridge 连续
两次请求结果一致；`ClosedLoopRunner.run_realtime` / `run_simulated` 用真实 bridge + 假环境分别消费
C++ 动作块（110 步假回合）。

> 真实 MuJoCo smoke（2026-12-17，macOS arm64 CPU，临时 ACT venv）：`--mode smoke --seeds 1001 --threads 1`
> 用 ORT 与 Python 两个后端各跑 reference + realtime，均 `SMOKE PASS`（单 seed，非 n=5/非板端）。
> 另跑 ORT `--mode reference --seeds 1000,1001,1002`：真实 MuJoCo reference 成功标记与历史 native **3/3 一致**。
> 另完成本地 ORT `--mode 2x3 --seeds 1000,1001,1002,1005,1009 --threads 1` 共 30 个真实实时回合：过期拒收/无效拍/超期请求均为 0，额外延迟↑时队列空等↑、覆盖率↓；成功数小样本不稳定，不作策略/成功率结论。
> 本地矩阵还包括：Python 2×3 30 回合、ORT 2×3 重复第二批、Python/ORT 各 3 seed reference、ORT jitter4 30 回合（详见同一记录）；同一 ORT 配置两批成功标记仅一致 27/30，实时任务结果不宜跨运行精比。
> 第二轮本地追加：ORT t1/t4/t8 交错 reference（18 次全 3/3 对齐，运行均值 47.06/46.27/52.90ms，不排名）、Python jitter4（完整回合 A/B/C 皆 320ms/0.96，负结果）、CPU 负载 3 对 smoke（6/6 成功，infer 无负载 65.74ms vs 有负载 95.98ms；一次无负载 tick 迟到离群 846ms，调度迟到无结论）、ORT/Python 实时交错 smoke 各4次（8/8 成功，区间重叠不排名）；全部归档在 `real_mujoco_2026-12-17/`。
> 记录与原始结果见 [REAL-MUJOCO-SMOKE-2026-12-17.md](REAL-MUJOCO-SMOKE-2026-12-17.md)；
> `test_runtime_bridge.py` 仍用假环境验证接线/数值/墙钟字段，不能替代真实回合或成功率结论。

## 异步预取（`--mode prefetch_ab`，P1 第一版）

`run_realtime` 默认仍是「当前块用完/过期后才发下一次请求」。`--mode prefetch_ab` 在**同一 worker、后端、
环境与 seed** 下成对跑 baseline（`prefetch=None`）与 async（`prefetch="async"`），只在请求时序上不同：
async 在当前块到期前 `prefetch_lead_ticks=40` 拍就发出下一块请求（观测与状态取当时的最新值），
新块的 `request_tick` 是发出请求的那一拍（60、120、…），有效期仍为 `[request_tick, request_tick+100)`；
响应到达且仍在有效期内就立即替换当前块（旧块记 `chunks_superseded`，不是 `expired`），timestamped
按 `tick - request_tick` 选步；过期块拒收，无有效动作 fail-closed。每次推理后
`next_request_tick = tick + 60`（`CHUNK_STEPS - lead`，即 2s 块每 1.2s 发一次请求）。

新增输出 `closed_loop_prefetch_ab.json` / `.md`，字段 `prefetch`、`chunks_superseded`、
`prefetched_chunks`（预取请求实际被接收的块数；过期/乱序拒收的块不计入）、
`action_jump_l1_{mean,max}` 与配对差 `paired_prefetch_ab`。

本地 CPU ORT 3 seeds × 3 额外延迟 × 2 策略 = 18 回合（2026-12-18，macOS arm64，threads=1，共享主机；
仅验证机制与接线，不作成功率/显著性结论）：async 的队列空等均值 80/133/200ms，baseline 287/507/713ms；
有效覆盖率 0.985/0.975/0.964 vs 0.957/0.925/0.894；墙钟观测年龄 P95 1200/1260/1313ms vs 1893ms。
成功标记 18 回合中 async 9/9、baseline 3/9——小样本且两策略回合长度不同，不据此声称预取提高成功率。

## 动作块时间契约

- 50Hz：`TICK_MS=20ms`，块 100 步 = 2s，`hold_last_ns=0`；请求 `start` 后有效区间
  `[start, start+100)` tick（`start` 为请求 tick）。
- `timestamped`：按 `step = tick - start` 选步，跳过陈旧前缀；
- `baseline`：块就绪后从第 0 步顺序执行，到期即丢弃剩余步；
- 两者共用 `select_step()`：**第 99 拍有效；第 100 拍（恰好到期）与第 101 拍就绪的块一律拒收**，
  无有效动作时 fail-closed（保持当前观测关节状态），不会把新到的过期块当第 0 步执行。
- 跨回合迟到（旧请求的块在当前请求窗口内才返回）同样按原 `request_tick` 判过期。

## 指标定义（schema `oss-closed-loop/v2`）

| 指标 | 定义 |
|---|---|
| 队列空等 ms | 没有可用动作块（`status == fail_closed`）的 tick 数 × 20 ms |
| 最长连续空等 ms | 最长连续无有效动作 tick 段 × 20 ms |
| 有效动作覆盖率 | 已应用步数 / 总 tick 数 |
| 请求超期数（`inference_overdue_requests`） | 到期前没就绪的请求数：块在 `request_tick+100` 拍及以后才可用，或回合结束时仍在途 |
| 动作过期拒收块（`expired_chunks_rejected`） | 就绪时已过有效期、整块被拒收的块数 |
| 无效输出拍数（`invalid_action_ticks`） | 选中动作含 NaN/Inf、退回保持目标的 tick 数 |
| 控制周期超期拍数（`control_overdue_ticks`） | 实时循环实际唤醒晚于目标 tick 的拍数（`tick_lateness_ms > 0`；仿真模式为 —） |
| 被替换块（`chunks_superseded`） | 仅 async 预取：新块在旧块仍有效时到达并替换，旧块剩余步不再执行 |
| 动作跳变 `action_jump_l1_mean` | 相邻两拍执行动作的平均 L1 距离（`mean(abs(action−prev_action))`），仅实时路径记录 |
| 墙钟观测年龄 | 仅实时路径：`apply_ns − obs_done_ns`，其中 `obs_done_ns` 是 `env.reset`/`env.step` 返回观测后的单调时钟；逐拍写 `obs_age_wall_ms`，并汇总 `obs_age_wall_ms_{mean,p95,max}`。与 20 ms tick 逻辑年龄 `age_ms` 分开，包含调度、序列化、IPC 与额外延迟 |
| 墙钟推理边界 | 仅实时路径：`send_ns`（发出请求前）→ `response_ns`（收到完整响应后），汇总 `infer_wall_ms_{mean,p95,max}`；与 C++ worker 自报 `infer_ms` 的差为 `bridge_roundtrip_overhead_ms_mean`（含 Python 编码、管道与解码） |

与 2026-12-15 的 v1 归档相比：删除了与覆盖率互补的 `deadline_violation_rate`；队列空等不再混入
非有限输出。新运行写 `schema: oss-closed-loop/v2`；旧 evidence 不改写。

2026-12-17 追加：实时路径新增墙钟时间戳与聚合字段（向后兼容）；旧 `age_ms` 继续表示 tick 逻辑时钟，
`ready_tick` 在仿真时钟路径仍是人工 `latency_seq` 回放，不能当作真实推理耗时。仿真时钟路径不生成墙钟年龄字段。

## 主要历史结果（python 后端，详见本地交接包 FINDINGS.md）

| 实验 | 结果 |
|---|---|
| reference vs 原生 | 成功标记 `[False, True, True]` 3/3 一致 |
| 2×3 n=5 | 队列空等 baseline 700→820→1024 ms、timestamped 652→872→984 ms；配对差符号翻转 |
| jitter 8 请求 / 4 请求 | 完整回合 A/B/C 队列空等分别均 640 ms / 320 ms；顺序只改变空等位置，不改汇总（负结果） |

注意：这些历史结果在过期边界修复之前采集，归档保留原值；新边界可能改变个别回合的 `steps_applied`。
