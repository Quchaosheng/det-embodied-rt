# 真实 MuJoCo + C++ ORT bridge 首轮 smoke 记录（2026-12-17）

> **范围**：macOS 27.0 arm64（Apple M5）、CPU、MuJoCo 真实物理步进、`AlohaTransferCube-v0`、ACT 公开模型、单 seed 1001、单次 smoke。
> 这是“接线 + 真实回合能跑通”的第一条基线，不是性能 A/B、不是成功率估计，也不是 Orin/TRT/ROS 2/真机或 VLA 结果。

## 环境与命令

- 代码：`det-embodied-rt` 分支 `feat/act-runtime-bridge`（HEAD `1751ef1` + 本轮未提交改动；工作树版本）。
- 模型：`lerobot/act_aloha_sim_transfer_cube_human@27aff44aa5fdde6442ecfbb38cfa41d6a8edbd4f`，`export/act_aloha_fp32.onnx`，ORT C++ 1.32.0 osx-arm64。
- 环境：Python 3.12.16 临时 venv（仓库外），torch 2.15.0（CPU 固定）、lerobot 0.7.1、gym-aloha 0.1.5、mujoco 3.8.1、gymnasium 1.4.0、numpy 2.5.4；`MUJOCO_GL=glfw`（macOS 无 EGL）。
- 修复的两个 harness 问题：① `smoke_failures()` 以前要求实时回合必须恰好跑满 `episode_length=400`，任务成功提前终止（如 234 步）会被误判为 FAIL；现在接受“至少 1 步、至少请求 1 块且自然终止（成功终止或跑满）”；② Python worker 在 Apple Silicon 上被 LeRobot 自动移到 MPS，但输入张量在 CPU，现显式 `policy.to("cpu")` 与声明口径一致。两处均不改变模型/动作/控制语义。

```bash
cd experiments/closed_loop
ACT_BASELINE_DIR=../../../支撑资料/act-baseline MUJOCO_GL=glfw \
TORCH_HOME=../../../支撑资料/act-baseline/weights/torch_cache \
/tmp/act-venv/bin/python run_closed_loop.py --mode smoke --seeds 1001 \
  --policy-backend ort --threads 1 --out /tmp/det_ort_smoke_v2

ACT_BASELINE_DIR=../../../支撑资料/act-baseline MUJOCO_GL=glfw \
TORCH_HOME=../../../支撑资料/act-baseline/weights/torch_cache \
/tmp/act-venv/bin/python run_closed_loop.py --mode smoke --seeds 1001 \
  --policy-backend python --threads 1 --out /tmp/det_py_smoke
```

两次均输出 `SMOKE PASS`；原始 JSON 与 `per_step/*.jsonl` 归档在
`项目/支撑资料/experiments/closed_loop/real_mujoco_2026-12-17/{ort,python}/`。

## 结果（单 seed 1001，CPU，`--threads 1`）

| 后端/回合 | 成功 | 步数 | sum_reward | 空等 ms | 有效覆盖率 | 观测年龄 mean / wall mean (ms) | 观测年龄 P95 logical / wall (ms) | infer mean (ms) | infer wall mean (ms) | tick lateness P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ORT · reference（仿真时钟，额外延迟 0） | True | 241 | 177 | 0 | 1.000 | 889.6 / — | 1860.0 / — | 46.97 | — | — |
| ORT · realtime timestamped | True | 234 | 157 | 200 | 0.9573 | 932.9 / 951.8 | 1880.0 / 1891.3 | 57.39 | 66.94 | 1.02 |
| Python · reference（仿真时钟，额外延迟 0） | True | 236 | 167 | 0 | 1.000 | 892.4 / — | 1880.0 / — | 73.14 | — | — |
| Python · realtime timestamped | True | 237 | 157 | 340 | 0.9283 | 956.7 / 975.8 | 1880.0 / 1896.0 | 103.40 | 113.91 | 5.39 |

- 两个后端本次实时回合均无 `expired_chunks_rejected`、`invalid_action_ticks` 或 `inference_overdue_requests`；reference 成功标记均与历史 native seed 1001=True 一致。
- ORT 本次实时 `infer_ms_mean=57.39` 低于 Python 的 103.40，空等 200ms 低于 340ms；**单 seed、单次运行且主机共享，不能当作性能结论**。ORT 侧 `bridge_roundtrip_overhead_ms_mean=9.54ms`（send→response 墙钟减 `infer_ms`），墙钟观测年龄均值比 tick 逻辑值多约 18.8ms；说明此前仅看 tick 年龄会少报一部分调度/IPC 开销，但本次只是单次观测。
- `reference` 的步数 241/236 与历史 x86 native 记录 229 不完全相同（reward 也不可逐位复现）；与既有 FINDINGS 一致，不把 reward/步数当作逐位可复现指标。

## 追加：三 seed reference 与 native 成功标记对齐（ORT，2026-12-17）

```bash
ACT_BASELINE_DIR=../../../支撑资料/act-baseline MUJOCO_GL=glfw \
TORCH_HOME=../../../支撑资料/act-baseline/weights/torch_cache \
/tmp/act-venv/bin/python run_closed_loop.py --mode reference --seeds 1000,1001,1002 \
  --policy-backend ort --threads 1 --out /tmp/det_ort_reference3
```

| seed | ORT reference 成功 | 步数 | sum_reward | infer mean (ms) | 历史 native 成功标记 |
|---:|---:|---:|---:|---:|---:|
| 1000 | False | 400 | 69 | 48.16 | False |
| 1001 | True | 241 | 177 | 46.52 | True |
| 1002 | True | 264 | 188 | 45.16 | True |

- 输出 `reference vs native: match 3/3`；这是 **reference（仿真时钟、额外延迟 0）成功标记**的一致性验证，不是 ORT 实时闭环的成功率或性能对照。
- 步数 400/241/264 与历史 native 日志 400/229/281 不完全相同，reward 不可逐位复现（与既有 FINDINGS §1 的结论一致）。
- 原始结果归档：`项目/支撑资料/experiments/closed_loop/real_mujoco_2026-12-17/ort_reference3/`。

## 追加：本地真实 MuJoCo 2×3（ORT，30 个实时回合，2026-12-17）

```bash
ACT_BASELINE_DIR=../../../支撑资料/act-baseline MUJOCO_GL=glfw \
TORCH_HOME=../../../支撑资料/act-baseline/weights/torch_cache \
/tmp/act-venv/bin/python run_closed_loop.py --mode 2x3 \
  --seeds 1000,1001,1002,1005,1009 --policy-backend ort --threads 1 --out /tmp/det_ort_2x3
```

真实 MuJoCo 物理步进、实时 50Hz 循环，2 种交接策略 × 额外延迟 0/40/100ms × 5 seeds = **30 回合**（macOS arm64 CPU、单次运行；非配对重复实验）：

| 策略 | 额外 ms | 成功 | 队列空等 ms | 有效覆盖率 | 推理均值 ms | tick 迟到 P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 2/5 | 292.0 | 0.958 | 64.94 | 14.66 |
| baseline | 40 | 2/5 | 468.0 | 0.932 | 67.43 | 18.45 |
| baseline | 100 | 2/5 | 732.0 | 0.896 | 72.96 | 19.78 |
| timestamped | 0 | 1/5 | 312.0 | 0.957 | 73.13 | 4.85 |
| timestamped | 40 | 2/5 | 488.0 | 0.931 | 67.23 | 5.17 |
| timestamped | 100 | 2/5 | 672.0 | 0.900 | 70.33 | 32.41 |

- 30 个回合全部 `expired_chunks_rejected=0`、`invalid_action_ticks=0`、`inference_overdue_requests=0`：修复后的过期边界与 C++ ORT 闭环在真实回合中没有触发误用过期块/非有限动作。
- 两种策略都呈现“额外延迟 ↑ → 队列空等 ↑、有效覆盖率 ↓”（与历史 FINDINGS 的 2×3 方向一致）；本批成功数不稳定，配对成功标记仅一致 3–5/5，**不判断交接策略优劣**。
- 主机共享、实时 `tick_lateness` P95 最高 32.4ms，推理均值随运行波动；单次 30 回合不是受控性能基线，也不作为成功率结论。
- 原始结果归档：`项目/支撑资料/experiments/closed_loop/real_mujoco_2026-12-17/ort_2x3/`（包含 JSON、Markdown 与 30 份 per-step JSONL）。

## 追加：Python reference 三 seed（2026-12-17）

命令同上，把 `--mode reference --seeds 1000,1001,1002`、`--policy-backend python --threads 1`：
seed 1000/1001/1002 成功标记 `[False, True, True]`，与 ORT reference 及历史 native **3/3 一致**；步数 400/236/267，
sum_reward 68/167/196，`infer_mean` 74.16/72.52/72.20 ms。步数/ reward 与 ORT（400/241/264、69/177/188）及历史 native
（400/229/281）不同，符合既有“成功标记对齐、reward/步数不逐位复现”的边界。归档 `py_reference3/`。

## 追加：Python 后端 2×3（30 个实时回合）

`--mode 2x3 --seeds 1000,1001,1002,1005,1009 --policy-backend python --threads 1 --out /tmp/det_py_2x3`
（同一 Mac、单次运行；非交错批次）：

| 策略 | 额外 ms | 成功 | 队列空等 ms | 有效覆盖率 | 推理均值 ms | tick 迟到 P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 2/5 | 436.0 | 0.936 | 112.21 | 0.89 |
| baseline | 40 | 3/5 | 604.0 | 0.908 | 115.54 | 0.85 |
| baseline | 100 | 3/5 | 912.0 | 0.870 | 109.28 | 2.69 |
| timestamped | 0 | 1/5 | 428.0 | 0.941 | 98.38 | 5.85 |
| timestamped | 40 | 1/5 | 668.0 | 0.906 | 117.56 | 1.25 |
| timestamped | 100 | 2/5 | 824.0 | 0.878 | 115.64 | 0.80 |

- 同样全部 0 过期拒收/0 无效拍/0 超期请求；延迟 ↑ → 队列空等 ↑、覆盖率 ↓ 的方向与 ORT 一致。
- 与 ORT b1 做同名回合对照：成功标记一致 **27/30**；总成功数 Python 12/30、ORT b1 11/30（n=5/格，不作成功率结论）。
  本批次 Python 推理更慢（约 98–118ms vs ORT 65–73ms）且队列空等更高；批次顺序、共享主机负载未随机化/隔离，不能归因为后端本身优劣。
  归档 `py_2x3/`。

## 追加：ORT 2×3 重复批次（batch 2）与运行间波动

同一 ORT 命令把 `--out` 换为 `/tmp/det_ort_2x3_b2` 再跑 30 回合：

| 策略 | 额外 ms | 成功 | 队列空等 ms | 有效覆盖率 | 推理均值 ms | tick 迟到 P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 1/5 | 308.0 | 0.958 | 70.30 | 5.81 |
| baseline | 40 | 1/5 | 476.0 | 0.935 | 69.24 | 4.71 |
| baseline | 100 | 2/5 | 728.0 | 0.896 | 68.88 | 9.53 |
| timestamped | 0 | 1/5 | 312.0 | 0.957 | 69.42 | 22.86 |
| timestamped | 40 | 1/5 | 468.0 | 0.935 | 70.95 | 33.72 |
| timestamped | 100 | 2/5 | 648.0 | 0.904 | 66.80 | 18.62 |

- 全部 0 过期拒收/0 无效拍/0 超期请求；队列空等/覆盖率与 batch 1 接近（空等差约 0–24ms，覆盖率差 ≤0.01），
  但**同一配置两次运行的成功标记只一致 27/30**（如 baseline d0 seed1005 从 ✓ 变 ✗；timestamped d40 seed1005 从 ✓ 变 ✗）。
  总成功数从 11/30 变为 8/30：这是共享主机、单次小样本下的任务非确定性信号，**不能据此比较策略或估计成功率**。
- 实时调度噪声明显：同一配置的 tick 迟到 P95 组间从 4.7ms 到 33.7ms。归档 `ort_2x3_b2/`。

## 追加：ORT jitter4（仿真时钟，30 回合）

`--mode jitter4 --seeds 1000,1001,1002,1005,1009 --policy-backend ort --threads 1 --out /tmp/det_ort_jitter4`
（A=80ms 恒定；B=60/100ms 交替；C=60/60/100/100ms 突发，共 4 请求/400 步，phase 0/1 轮转；延迟按仿真时钟回放，
**不是实时性能测量**）：

- 完整 4 请求回合（每组每 phase n=4）：A/B/C 队列空等均 **320ms**、覆盖率均 **0.96**、年龄 P95 均 **1900ms**；
  最长连续空等 A=**80ms**、B=C=**100ms**；phase 0/1 重复一致。
- 30 回合均 0 过期拒收/0 无效拍/0 超期请求；总成功 6/30（所有组/phase 都只有 seed 1001 成功，与历史截断/成功即终止行为一致）。
  推理均值约 **44–47ms**（仅记录实际推理，不参与仿真时钟延迟）。结论同历史：在请求周期=块有效期=2s 下，**延迟顺序只改变空等位置/连续长度，
  不改变汇总时序指标**；小样本顺序对任务成功无可复现影响。归档 `ort_jitter4/`。

## 仍未做

- 本文件所有 MuJoCo 数字均来自同一台共享 macOS arm64 的本地临时运行；未做 random interleaving、更多独立批次/更大样本、置信区间或
  线程/绑核/warmup 的受控端到端 A/B。不能把 batch 间差异归因于后端、策略或调度参数。
- 未验证 TensorRT、Orin/aarch64、ROS 2、真实相机/dma-buf/CAN、真机或 VLA。
- `control_overdue_ticks` 仍按 `tick_lateness_ms > 0` 计，实时循环正常唤醒也常为正；解读以 `tick_lateness_p95_ms` 为准，不把该计数当严重超期率。

---

# 第二轮本地追加实验：线程交错 / Python jitter4 / CPU 竞争 / 小规模实时交错（2026-12-17 傍晚）

> **统一环境与边界（本节四条均适用）**：macOS 27.0 arm64（Apple M5，10 逻辑核 = 4P+6E）、CPU、**共享主机**；`/tmp/act-venv/bin/python`（Python 3.12.16；torch 2.15.0 CPU 固定；lerobot 0.7.1；gym-aloha 0.1.5；mujoco 3.8.1；numpy 2.5.4）、`MUJOCO_GL=glfw`、`ACT_BASELINE_DIR=../../../支撑资料/act-baseline`、`TORCH_HOME=../../../支撑资料/act-baseline/weights/torch_cache`，cwd=`项目/det-embodied-rt/experiments/closed_loop`。未改动脚本语义/模型/动作/控制代码，未提交、未推送；本节所有数字均为本地共享主机上的小样本观察，**不是** Orin/TRT/ROS 2/真机/VLA 结果，也**不作为成功率、显著性或稳定性能结论**。
>
> **本轮原始归档根（相对工作区根）**：`项目/支撑资料/experiments/closed_loop/real_mujoco_2026-12-17/`。新增 `ort_threads_ab/`、`py_jitter4/`、`ort_smoke_cpu_load/`、`ort_py_realtime_ab/` 四个目录；每个目录含 `summary.md`（逐轮表）、`summary.json`、`manifest.json`（或 `run_meta.json`）、原始 JSON/stdout 与 `orchestrator.py`（CPU 负载实验另有 `smoke_load_run.sh`）。

## 追加 A：ORT 线程 A/B(/C) 交错（真实 MuJoCo reference，3 轮 × [A,B,C,C,B,A]）

- **日期/时间**：2026-12-17 17:08:46–17:12:00（Asia/Shanghai）。
- **目的**：用前后对称的交错顺序降低整批先后漂移，比较 ORT intra-op 线程 `--threads 1`（A）/`8`（B）/附加 `4`（C）。顺序：每轮 A(t1)→B(t8)→C(t4)→C(t4)→B(t8)→A(t1)，共 3 轮、18 次独立进程运行、54 个 reference 回合；各次输出到不同 `/tmp/det_ort_threads_ab/<run>`，随后归档。为控制体积使用 `--no-per-step`（原始 JSON 仍含逐回合汇总，每步 JSONL 不保存）。
- **命令**（由 `ort_threads_ab/orchestrator.py` 逐次执行；`--threads` 取 1/8/4，`<run>` 为 `r{轮}_{序}_{臂}_t{线程}`）：
```bash
/tmp/act-venv/bin/python run_closed_loop.py --mode reference --seeds 1000,1001,1002 \
  --policy-backend ort --threads {1|8|4} --out /tmp/det_ort_threads_ab/<run> --no-per-step
```
- **原始归档相对路径**：`项目/支撑资料/experiments/closed_loop/real_mujoco_2026-12-17/ort_threads_ab/`（每轮 `raw/<run>/closed_loop_reference.json` 与 `stdout.log`；汇总 `summary.md`/`manifest.json`）。
- **逐轮 `infer_ms_mean`（ms）与成功/一致标记**（每轮 3 seeds：1000/1001/1002）：

| 轮-序 | 臂/线程 | infer 1000 | infer 1001 | infer 1002 | 轮均 | 成功标记 1000/1001/1002 | reference vs native |
|---|---|---:|---:|---:|---:|---|---|
| 1-1 | A / 1 | 46.452 | 44.996 | 44.472 | 45.307 | ✗/✓/✓ | 3/3 |
| 1-2 | B / 8 | 52.169 | 52.628 | 45.628 | 50.142 | ✗/✓/✓ | 3/3 |
| 1-3 | C / 4 | 44.529 | 46.155 | 45.117 | 45.267 | ✗/✓/✓ | 3/3 |
| 1-4 | C / 4 | 44.606 | 44.817 | 43.227 | 44.217 | ✗/✓/✓ | 3/3 |
| 1-5 | B / 8 | 47.409 | 48.217 | 48.118 | 47.915 | ✗/✓/✓ | 3/3 |
| 1-6 | A / 1 | 45.856 | 45.609 | 45.983 | 45.816 | ✗/✓/✓ | 3/3 |
| 2-7 | A / 1 | 49.617 | 49.946 | 44.854 | 48.139 | ✗/✓/✓ | 3/3 |
| 2-8 | B / 8 | 50.148 | 48.296 | 56.583 | 51.676 | ✗/✓/✓ | 3/3 |
| 2-9 | C / 4 | 51.984 | 48.199 | 44.312 | 48.165 | ✗/✓/✓ | 3/3 |
| 2-10 | C / 4 | 45.899 | 46.828 | 50.455 | 47.727 | ✗/✓/✓ | 3/3 |
| 2-11 | B / 8 | 50.996 | 50.801 | 48.605 | 50.134 | ✗/✓/✓ | 3/3 |
| 2-12 | A / 1 | 46.118 | 46.425 | 45.206 | 45.916 | ✗/✓/✓ | 3/3 |
| 3-13 | A / 1 | 46.794 | 62.462 | 44.847 | 51.368 | ✗/✓/✓ | 3/3 |
| 3-14 | B / 8 | 79.403 | 48.708 | 76.818 | 68.310 | ✗/✓/✓ | 3/3 |
| 3-15 | C / 4 | 53.124 | 44.257 | 44.911 | 47.431 | ✗/✓/✓ | 3/3 |
| 3-16 | C / 4 | 45.813 | 44.317 | 44.373 | 44.834 | ✗/✓/✓ | 3/3 |
| 3-17 | B / 8 | 50.622 | 50.797 | 46.295 | 49.238 | ✗/✓/✓ | 3/3 |
| 3-18 | A / 1 | 47.522 | 45.327 | 44.512 | 45.787 | ✗/✓/✓ | 3/3 |

| 臂/线程 | 独立运行 | episode | episode infer 均值 ms | 中位数 ms | 范围 ms | 运行均值均值 ± SD ms | 运行均值中位数 ms | 成功标记 | native 一致 |
|---|---:|---:|---:|---:|---|---:|---:|---|---|
| A / 1 | 6 | 18 | 47.06 | 45.92 | 44.47–62.46 | 47.06 ± 2.34 | 45.87 | 全为 ✗/✓/✓ | 18/18 次均 3/3 |
| B / 8 | 6 | 18 | 52.90 | 50.39 | 45.63–79.40 | 52.90 ± 7.65 | 50.14 | 全为 ✗/✓/✓ | 18/18 次均 3/3 |
| C / 4 | 6 | 18 | 46.27 | 45.01 | 43.23–53.12 | 46.27 ± 1.69 | 46.35 | 全为 ✗/✓/✓ | 18/18 次均 3/3 |

- **关键结果**：18/18 次运行成功标记均为 [False, True, True]、`reference_vs_native` 均 **3/3**；步数均 400/241/264、sum_reward 均 69/177/188（按 seed 1000/1001/1002），线程数不改变本批 reference 成功对齐与轨迹。
- **观察与波动**：本批 8 线程运行均值最高（52.90ms，SD 7.65）且有单次离群 `r3_14_B_t8`（轮均 68.31ms，其中 seed1000=79.403、seed1002=76.818ms）；剔除该次后其余 5 次均值为 49.82ms。4 线程与 1 线程接近（46.27 vs 47.06ms）。主机 loadavg（1m）2.76–3.98，单次墙钟 10.43–12.16s。
- **边界/不可推断**：每臂仅 6 次运行、无绑核/无显式预热/未随机化，主机负载在轮间漂移；只能记录“本批 8 线程均值略高、方差更大，且存在单次离群”，**不能宣称 1/4/8 线程谁胜出或给出稳定倍率**；这是 reference（仿真时钟）推理耗时观察，不是实时闭环端到端性能。

## 追加 B：Python 后端 jitter4（仿真时钟，30 回合）

- **日期/时间**：2026-12-17 17:13:18–17:15:15（Asia/Shanghai），总墙钟 116.8s，returncode=0。
- **命令**：
```bash
/tmp/act-venv/bin/python run_closed_loop.py --mode jitter4 --seeds 1000,1001,1002,1005,1009 \
  --policy-backend python --threads 1 --out /tmp/det_py_jitter4
```
  （`MUJOCO_GL=glfw`、`ACT_BASELINE_DIR=../../../支撑资料/act-baseline`、`TORCH_HOME=../../../支撑资料/act-baseline/weights/torch_cache`，cwd=`项目/det-embodied-rt/experiments/closed_loop`）。
- **原始归档相对路径**：`项目/支撑资料/experiments/closed_loop/real_mujoco_2026-12-17/py_jitter4/`（`closed_loop_jitter4.json`、`jitter_order_400.md`、`per_step/` 30 份 JSONL、`run_meta.json`、`summary.md`/`summary.json`）。
- **方法/口径**：与既有 ORT jitter4 相同的仿真时钟延迟回放（A=80ms×4；B=60/60/100/100ms，phase 1 轮转 1 位；C=同多重集，phase 1 轮转 2 位），每组每 phase × 5 seeds = 30 回合；4 请求/400 步。**完整 4 请求回合（`chunks_requested=4`）为主判读口径**，提前成功（3 请求）单列为截断回合；延迟按仿真时间回放，不是实时性能测量。配置：backend=python、threads=1、load_s=2.647、tick_ms=20.0、chunk_steps=100。
- **完整 4 请求回合汇总**（每组每 phase 的逐回合明细见 `py_jitter4/summary.md`；所有数值为该格每个回合完全相同的集合值）：

| 组 | phase | n（seed） | 成功 | 队列空等 ms | 最长连续空等 ms | 首次年龄 ms | 观测年龄均值 ms | 年龄 P95 ms | 有效覆盖率 | fail-closed 拍数 | 过期拒收 / 无效拍 / 超期请求 | 推理均值 ms（范围） |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| A | 0 | 4 (1000,1002,1005,1009) | 0/4 | 320 | 80 | 80 | 1030.0 | 1900 | 0.96 | 16 | 0 / 0 / 0 | 76.24（72.27–84.93） |
| A | 1 | 4 (1000,1002,1005,1009) | 0/4 | 320 | 80 | 80 | 1030.0 | 1900 | 0.96 | 16 | 0 / 0 / 0 | 72.26（71.93–72.75） |
| B | 0 | 3 (1000,1005,1009) | 0/3 | 320 | 100 | 60 | 1029.9 | 1900 | 0.96 | 16 | 0 / 0 / 0 | 79.00（75.91–84.13） |
| B | 1 | 4 (1000,1002,1005,1009) | 0/4 | 320 | 100 | 100 | 1029.9 | 1900 | 0.96 | 16 | 0 / 0 / 0 | 78.40（71.98–94.49） |
| C | 0 | 4 (1000,1002,1005,1009) | 0/4 | 320 | 100 | 60 | 1029.9 | 1900 | 0.96 | 16 | 0 / 0 / 0 | 72.97（72.32–73.62） |
| C | 1 | 3 (1000,1005,1009) | 0/3 | 320 | 100 | 100 | 1029.9 | 1900 | 0.96 | 16 | 0 / 0 / 0 | 100.58（88.94–120.53） |

- **截断回合与成功**：共 8 个截断回合（3 请求），均提前成功：A p0 seed1001（234 步/153/空等 240ms/最长 80ms）、B p0 seed1001（238/163/220/100）、B p0 seed1002（253/164/220/100）、C p0 seed1001（234/151/220/100）、A p1 seed1001（234/153/240/80）、B p1 seed1001（234/151/260/100）、C p1 seed1001（236/161/260/100）、C p1 seed1002（253/164/260/100）；覆盖率 0.9444–0.9565、年龄 P95 1860–1880ms。**总成功 8/30**：seed1001 在 A/B/C 两个 phase 全部成功；seed1002 在 B phase0 与 C phase1 提前成功；其余 400 步截断失败。
- **错误计数**：全部 30 回合 `expired_chunks_rejected=0`、`invalid_action_ticks=0`、`inference_overdue_requests=0`；fail-closed 空等拍合计 **448**（22 个完整回合各 16 拍 + 8 个截断回合共 96 拍）。
- **波动/异常**：
  - 完整 4 请求子集**不是同一 seed 子集**：A=8 个（两 phase 均为 1000/1002/1005/1009），B=7 个（p0 缺提前成功的 seed1002），C=7 个（p1 缺提前成功的 seed1002）；组间均值比较须带此偏差，这也是 `aggregates.jitter` 与完整 4 请求表不同的原因。
  - 运行后段出现推理变慢：前 24 回合 `infer_ms_mean` 均值 74.54ms，最后 6 回合均值 110.19ms（94.486 / 120.530 / 151.442 / 113.451 / 88.938 / 92.277ms），对应 C p1 seed1000/1001/1002 墙钟也拉长。开始/结束 loadavg 为 [5.91,4.11,3.54] → [3.68,3.80,3.48]。仿真时钟回放不依赖推理墙钟，所以完整 4 请求时序指标应相同；但这说明共享主机干扰明显、本批 `infer_ms_mean` 不是稳态基线。
  - 与既有 ORT jitter4（归档 `ort_jitter4/`）对比：ORT 批 6/30 成功（仅 seed1001）、完整 4 请求 24 个（A/B/C 各 8）；Python 批多出 seed1002 的 B p0、C p1 两次提前成功，完整 4 请求 22 个。两次运行的后端数值/轨迹本就不同（reference seed1001 步数 ORT 241 vs Python 236），叠加小样本与主机时序噪声，**不能解释为 jitter 顺序使成功变多或 Python 优于 ORT**。
- **可复现的观察**：完整 4 请求回合中 A/B/C 的队列空等均为 320ms、覆盖率均 0.96、年龄 P95 均 1900ms、观测年龄均值约 1029.9–1030ms；最长连续空等 A=80ms、B=C=100ms；首次年龄 A=80ms，B/C 随 phase 为 60→100ms；所有错误计数为 0。与 ORT jitter4 一致的是“B/C 同多重集仅顺序不同 → 汇总时序相同、只改变空等位置/连续长度”，不是成功率结论。

## 追加 C：CPU 竞争压力（8 个受控 `yes` 忙循环 vs 无额外负载，ORT smoke seed1001）

- **日期/时间**：2026-12-17 17:16:28–17:17:40（Asia/Shanghai）；顺序 N,L,L,N,N,L（N=无额外忙循环，L=8 个 `yes >/dev/null`），共 3 对 6 次 smoke；每次 smoke 含 1 个 reference + 1 个 realtime timestamped（d0、seed1001、ORT `--threads 1`）回合。
- **命令**：
```bash
# N：直接运行
/tmp/act-venv/bin/python run_closed_loop.py --mode smoke --seeds 1001 \
  --policy-backend ort --threads 1 --out /tmp/det_ort_smoke_load_seq/<run>
# L：由带 trap 的包装脚本先起 8 个 yes >/dev/null，再运行同一条 smoke 命令，退出时清理
bash /tmp/det_task6/smoke_load_run.sh /tmp/det_ort_smoke_load_seq/<run> 8 <run>/spinner_pids.txt
```
  （`MUJOCO_GL=glfw`、`ACT_BASELINE_DIR=../../../支撑资料/act-baseline`、`TORCH_HOME=../../../支撑资料/act-baseline/weights/torch_cache`；编排 `ort_smoke_cpu_load/orchestrator.py`，负载脚本归档 `ort_smoke_cpu_load/smoke_load_run.sh`，其内 `trap cleanup EXIT INT TERM`，TERM→0.3s→KILL→wait；每轮 PID 记录于 `raw/<run>/spinner_pids.txt`）。
- **受控负载记录**：实验开始前 `preexisting_yes_pids=[]`；3 次 L 各启动 8 个 `yes`（共 24 个 spinner 实例）：`r1_02_load8` PIDs 84798–84805（本地 17:16:39–17:16:50，墙钟 11.533s）、`r2_03_load8` PIDs 84831–84838（17:16:51–17:17:03，墙钟 12.462s）、`r3_06_load8` PIDs 84945–84952（17:17:28–17:17:40，墙钟 11.871s）。每轮运行后 `spinner_alive_after_run=[]`、`yes_pids_after_run=[]`；实验结束 `yes_pids_at_finish=[]`，结束后的独立检查 `pgrep -x yes` 计数为 0，无 `run_closed_loop.py` 残留。
- **原始归档相对路径**：`项目/支撑资料/experiments/closed_loop/real_mujoco_2026-12-17/ort_smoke_cpu_load/`（`raw/<run>/closed_loop_smoke.json`、`stdout.log`、L 轮 `spinner_pids.txt`；`manifest.json`、`summary.md`、`summary.json`）。
- **逐轮结果（realtime timestamped 回合，seed 1001）**：

| 轮-序/类型 | 本地起止（墙钟 s） | loadavg 1m 前→后 | infer mean ms | infer wall mean ms | tick 迟到 P95 ms | tick 迟到 mean / max ms | 队列空等 ms | 最长空等 ms | 首次年龄 ms | 有效覆盖率 | 成功 / 步数 / sum_reward |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1-01 N | 17:16:28–17:16:38（9.264） | 2.93→3.42 | 65.782 | 73.611 | 3.996 | 0.890 / 10.765 | 220 | 80 | 60 | 0.9530 | ✓ / 234 / 153 |
| 1-02 L | 17:16:39–17:16:50（11.533） | 3.42→4.28 | 106.072 | 120.288 | 1.018 | 0.651 / 14.130 | 360 | 160 | 100 | 0.9231 | ✓ / 234 / 145 |
| 2-03 L | 17:16:51–17:17:03（12.462） | 4.28→5.32 | 93.657 | 100.357 | 1.018 | 0.512 / 1.037 | 300 | 100 | 100 | 0.9359 | ✓ / 234 / 151 |
| 2-04 N | 17:17:04–17:17:17（12.490） | 5.32→4.88 | 66.859 | 73.249 | **845.992** | 416.231 / 894.673 | 200 | 80 | 80 | 0.9573 | ✓ / 234 / 157 |
| 3-05 N | 17:17:18–17:17:27（9.282） | 4.88→4.76 | 64.591 | 75.932 | 11.500 | 1.935 / 21.003 | 220 | 80 | 60 | 0.9530 | ✓ / 234 / 153 |
| 3-06 L | 17:17:28–17:17:40（11.871） | 4.76→5.48 | 88.218 | 100.229 | 1.015 | 0.467 / 1.019 | 300 | 100 | 100 | 0.9359 | ✓ / 234 / 151 |

- **对照汇总（仅这次 6 个连续交错运行内部，n=3 vs n=3）**：
  - **成功**：6/6 次 smoke 均为 `SMOKE PASS`；realtime 均成功、均 234 步、success_tick=233，sum_reward 145–157；reference 回合均成功、241 步、sum_reward=177，infer 均值 N 46.79/56.43/47.19ms、L 71.40/81.70/79.31ms。
  - **`infer_ms_mean`（realtime）**：N = 65.78 / 66.86 / 64.59（均值 65.74ms）；L = 106.07 / 93.66 / 88.22（均值 95.98ms）。本次 3 次 L 均高于 3 次 N，方向与 CPU 争用一致；但共享主机、无绑核/无随机化、n=3，只记录为本机观察，**不能外推为稳定倍率、显著性或因果结论**。
  - **`tick_lateness_p95_ms` 不可解释为负载效应**：L 为 1.015–1.018ms，反而 N 出现异常 `r2_04`：P95=845.992ms、均值 416.231ms、最大 894.673ms；该次 per-step 显示 234 拍中 201 拍迟到 >20ms，从 tick 14 起近似线性累积（tick100≈333ms、tick233≈895ms），realtime 墙钟 5.587s > sim 4.680s，观测年龄 wall mean/P95=1115.4/2285.1ms（其余 N 约 955.7–956.2/1893.5–1893.7ms）。该次运行 spinner 数=0、运行前后 `pgrep -x yes` 均为空，同时段主机 loadavg≈5.3；无法归因。该离群使本轮 N/L 的 tick 迟到对照**无结论**，也说明共享主机上单次调度异常可远超加载效应。
  - **队列空等/覆盖率**：N queue 220/200/220ms（均值 213.3ms）、coverage 0.9530/0.9573/0.9530；L queue 360/300/300ms（均值 320.0ms）、coverage 0.9231/0.9359/0.9359。方向上与“推理更慢→块可用更晚→更多 fail-closed 空等”一致，但仅有 3 对观察且 `r2_04` 提示主机噪声，**不作因果或策略结论**。
  - **错误计数**：全部 6 次 realtime 回合 `expired_chunks_rejected=0`、`invalid_action_ticks=0`、`inference_overdue_requests=0`。
- **哪些数字不可跨运行比较**：`sum_reward`（同为 234 步仍 145–157 变化）及单次墙钟、tick 迟到、观测年龄 wall 等均不要与更早的 `ort/` smoke（infer 57.39ms、lat95 1.02ms、queue 200ms）或其他时段运行直接逐项对比——CPU 频率/主机其他任务/进程启动状态都不同；本表仅作本次 6 个连续交错运行的并列记录。`infer_ms_mean` 的 N/L 差异也只在此次配对上下文内成立。

## 追加 D：小规模交错 ORT vs Python 实时对照（smoke seed1001，n=4/后端）

- **日期/时间**：2026-12-17 17:18:55–17:20:20（Asia/Shanghai），无额外忙循环。
- **命令模板**：
```bash
/tmp/act-venv/bin/python run_closed_loop.py --mode smoke --seeds 1001 \
  --policy-backend {ort|python} --threads 1 --out /tmp/det_ort_py_realtime_ab/<序>_<backend>
```
  （环境同前；编排 `ort_py_realtime_ab/orchestrator.py`）。顺序 O,P,P,O,P,O,O,P（O=ort，P=python），8 次独立运行，每次 smoke = 1 个 reference + 1 个 realtime timestamped（d0）回合；下表只取 realtime 回合。**每后端 n=4、仅 seed1001、仅 timestamped d0**。
- **原始归档相对路径**：`项目/支撑资料/experiments/closed_loop/real_mujoco_2026-12-17/ort_py_realtime_ab/`（`raw/<序>_<backend>/closed_loop_smoke.json`、`stdout.log`、`manifest.json`、`summary.md`、`summary.json`）。
- **逐次结果**：

| 序 | 后端 | 本地起止（墙钟 s） | 成功 | 步数 / sum_reward | infer mean ms | infer wall mean ms | bridge 往返均值 ms | 队列空等 ms | 最长空等 ms | 首次年龄 ms | 有效覆盖率 | tick 迟到 P95 ms | 观测年龄 wall mean / P95 ms |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | ort | 17:18:55–17:19:05（9.401） | ✓ | 234 / 153 | 65.732 | 73.818 | 8.086 | 220 | 80 | 60 | 0.9530 | 5.151 | 955.0 / 1893.8 |
| 2 | python | 17:19:05–17:19:16（11.620） | ✓ | 233 / 149 | 99.039 | 106.775 | 7.735 | 320 | 120 | 80 | 0.9313 | 10.120 | 979.8 / 1900.4 |
| 3 | python | 17:19:16–17:19:28（11.187） | ✓ | 233 / 149 | 101.595 | 106.945 | 5.350 | 320 | 120 | 80 | 0.9313 | 2.906 | 977.6 / 1901.6 |
| 4 | ort | 17:19:28–17:19:37（9.187） | ✓ | 240 / 147 | 118.406 | 127.149 | 8.743 | 380 | 220 | 60 | 0.9208 | 22.524 | 983.1 / 1901.5 |
| 5 | python | 17:19:37–17:19:50（13.111） | ✓ | 237 / 157 | 106.377 | 119.921 | 13.543 | 360 | 140 | 100 | 0.9241 | 1.172 | 976.9 / 1896.4 |
| 6 | ort | 17:19:50–17:19:59（9.253） | ✓ | 234 / 151 | 111.296 | 130.885 | 19.589 | 380 | 200 | 200 | 0.9188 | 7.879 | 985.5 / 1903.0 |
| 7 | ort | 17:19:59–17:20:08（9.045） | ✓ | 234 / 153 | 65.887 | 77.552 | 11.664 | 220 | 80 | 60 | 0.9530 | 17.836 | 958.1 / 1898.6 |
| 8 | python | 17:20:08–17:20:20（11.597） | ✓ | 234 / 151 | 90.412 | 98.558 | 8.147 | 280 | 100 | 80 | 0.9402 | 9.299 | 967.1 / 1894.0 |

- **按后端汇总**：ORT realtime infer mean = 65.73 / 118.41 / 111.30 / 65.89ms（均值 90.33、中位数 88.59、范围 65.73–118.41）；Python = 99.04 / 101.59 / 106.38 / 90.41ms（均值 99.36、中位数 100.32、范围 90.41–106.38）。8/8 均 `SMOKE PASS`，realtime 全部成功，错误计数全 0（expired/invalid/overdue）。reference 回合：ORT 均成功、241 步（infer 46.87–66.04ms），Python 均成功、236 步（infer 72.01–79.62ms）。
- **观察**：ORT 的 4 次实时推理呈两档——第 1、7 次约 65.7–65.9ms（队列空等 220ms、最长空等 80ms），第 4、6 次升至 111.3–118.4ms（队列空等 380ms、最长空等 200/220ms、一次步数变 240）；Python 较集中（90.4–106.4ms，队列空等 280–360ms，步数 233–237）。按 4 次运行均值 ORT 90.33ms、Python 99.36ms，但 ORT 方差大且区间与 Python 重叠，不能据此判定 ORT 更快或更稳。
- **边界**：这条是为回应“既有 ORT/Python 2×3 单批非交错（ORT 65–73ms、Python 98–118ms）不足以控制漂移”而补的**小规模交错实时观察**，不是完整 2×3 配对重复（未覆盖 baseline、额外延迟 40/100ms、更多 seeds）。交错顺序降低了“整批先后”混淆，但没有消除主机漂移（ORT 两次快两次慢即证据）；不能给出后端排名、成功率或显著差异。

## 本轮校验、清理与仍未做（追加说明）

- **运行完整性**：A 18/18 次 reference 运行 returncode=0 且 3/3 native 对齐；B returncode=0；C 6/6 次 `SMOKE PASS`、D 8/8 次 `SMOKE PASS`。归档原始 JSON 与 stdout/manifest 均与上述表格一致，汇总脚本直接由归档重算。
- **残留检查**：CPU 负载实验结束后 `pgrep -x yes` 为 0，`run_closed_loop.py`、包装脚本无残留；实验前也无既有 `yes` 进程。本轮只写入了本文件（追加）与归档目录 `real_mujoco_2026-12-17/{ort_threads_ab,py_jitter4,ort_smoke_cpu_load,ort_py_realtime_ab}/`，未改脚本/代码、START-HERE、计划文档、UI、Workbench/RoboTrace 或其他仓库；未提交、未推送。
- **对前文“仍未做”的更新**：本轮补做了有限的线程 A/B/C 交错、Python jitter4、CPU 竞争对照和每后端 n=4 的实时交错；**仍未做**完整 2×3 全矩阵的随机/配对交错重复、更大样本与置信区间、线程绑核/显式 warmup 的受控端到端 A/B，以及 TensorRT/Orin/ROS 2/真机/VLA。本节所有异常（Python jitter4 后段推理漂移、无负载 `r2_04` 的 846ms 迟到离群、ORT 实时两档波动）都应视为共享主机噪声证据，不要挑单次数值当结论。
