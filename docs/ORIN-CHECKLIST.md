# Orin 实测清单（历史附录）

> **已更新（2026-12-14）**：本文已被 [`oss/board/BOARD-RUNBOOK.md`](../../board/BOARD-RUNBOOK.md) 取代/扩展。
> 现在上板请直接用 `oss/board/` 的一键脚本（`run_board.sh` / `make_bundle.sh` / `05_root_trace.sh` / `06_collect_evidence.sh`），
> 本文仅保留作**历史附录**（CUDA Green Contexts、UMA 抗干扰手工实验、早期真实引擎接入步骤）。
>
> - 新流程与判读：[`BOARD-RUNBOOK.md`](../../board/BOARD-RUNBOOK.md)
> - 板端流程图：[`../../docs/diagrams/06-board-runflow.svg`](../../docs/diagrams/06-board-runflow.svg)（仓内副本：`diagrams/06-board-runflow.svg`）
> - ACT 后端与 runner CLI：[`ACT-BACKEND.md`](ACT-BACKEND.md)
> - 脚本清单与输出目录：[`../../board/README.md`](../../board/README.md)

## 与旧文的关键差异（先看这个）

| 旧文（2026-12-11） | 现在（2026-12-14） | 说明 |
|---|---|---|
| §2 手写 `cmake -DDET_RT_ENABLE_CUDA=ON` 编 CUDA 分支 | 核心路径 `./build.sh`（**37 组 / 470 CHECK + 34 CHECK_NEAR**，`ctest` 1/1）；CUDA/TensorRT 适配器仍有 CMake 开关，但 ACT 运行时走 `build_act.sh` | CUDA Green Contexts 需 CUDA 12.4+（JetPack 6.0 是 12.2，编不过属预期），仍属未验证项 |
| §3「在 x86 工作站 `trtexec --fp16` 生成 `.engine`，拷到板子」 | **已纠正：engine 必须在板端/目标机现场构建**（TensorRT 版本 + GPU arch 绑定，跨机拷贝会反序列化失败） | 由 `board/02_prepare_model.sh` 在板端构建 fp32 parity engine + fp16 perf engine；缓存在 `board/out/engines/<host>/` |
| §3「按 `examples/tensorrt_engine/README.md` 手改 `det_rt_demo` 换引擎」 | ACT 公开权重已接入：`build_act.sh`（ORT/TensorRT）+ `det_rt_act_runner`（`--parity/--benchmark/--timeline/--live`），由 `board/03_parity.sh`、`04_bench.sh` 调用 | 见 [`ACT-BACKEND.md`](ACT-BACKEND.md)；`examples/tensorrt_engine/` 仅保留作历史示例 |
| §5 手工 `bpftool ... + make` 编 eBPF | `board/01_build.sh` 已跑 `make -C bpf`（编译不需 root；板端从本机 BTF 生成 `vmlinux.h`）；root 采集统一走 `sudo board/05_root_trace.sh` | 非 root 时 05 如实 SKIP；PMU/eBPF/ftrace 结果进 `BOARD-EVIDENCE.md` §6.1/§7 |
| §6 手工空表 | `board/06_collect_evidence.sh` 自动汇总 `BOARD-EVIDENCE.md`（§1 机器/版本、§3 parity、§4 延迟/时间线、§5 det、§6 RoboTraceOpt、§7 权限阻塞/未验证/人工回填区、§8 回填指引） | 功耗/温度峰值等仍需人工从 `tegrastats.log` 摘录到 §7.3 |
| §7 回来改 README/简历 | 新流程保留同样回填目标；**规则更严**：dry-run 不得写成板端；只写 `mode=board` 且 PASS 的数字 | 见 `BOARD-RUNBOOK.md` §8 |
| RoboTraceOpt 测试数 | **28 项 PASS / 8 组**（旧文时期为 21/22 项） | 判定层已加来源标记（缺值保持未知、禁止 CSV 占位归因） |

## 新流程速查（照做即可）

```bash
# 电脑：先 dry-run（本机 ORT/CPU，不 mock），再打包
cd oss/board && ./run_board.sh --dry-run && ./make_bundle.sh

# 板端：preflight → 建 engine → parity → bench/live → 证据
cd ~/oss-board/board
./run_board.sh --backend both          # Orin 主路径；x86 GPU 同流程；先加 --dry-run 也可
sudo ./05_root_trace.sh                # root：PMU / eBPF / ftrace（自动复用 latest）
./06_collect_evidence.sh               # 重生成 BOARD-EVIDENCE.md
```

上板电源/频率（Orin，手动）：`nvpmodel -q` → 必要时 `sudo nvpmodel -m 0`；`sudo jetson_clocks`；`tegrastats --interval 1000 --logfile board/out/latest/tegrastats.log`。详见 `BOARD-RUNBOOK.md` §2。

---

# 附录：旧版实测清单（2026-12-11，历史保留）

目标：把两个仓库在 `aarch64` 真机上跑一遍，拿到能写进 README 与简历的实测数字。
**总时间约 6–8 小时**（含首次编 TensorRT 环境）。每一步都有"做完应该看到什么"。

> 以下正文保留历史原貌；明显过期处用 `> [更新]` 标注。新流程以上文 `BOARD-RUNBOOK.md` 为准。

## 0. 出发前（本机，5 分钟）

```bash
cd <oss 根目录> && ./verify_all.sh      # 必须全绿，否则别上板（或至少 ./det-embodied-rt/build.sh）
```

记下本机对照数据（当前验证机：Ubuntu 24.04 x86_64 + clang 18；M5 的旧数字只作历史）：
`./det-embodied-rt/build/det_rt_bench` 输出的 arena 压缩率、稳态单拍（持续供给）、
最大信息年龄，以及 `det_rt_timeline_demo` 的 expected/actual。上板后要跟这组数对比，
而不是跟别人 README 比。

> [更新] 本机对照也可以直接用 `cd oss/board && ./run_board.sh --dry-run` 产出（`board/out/dry-run-*/BOARD-EVIDENCE.md`）；`verify_all.sh` 仍是本地回归入口。

## 1. 板子环境自检（15 分钟）

```bash
uname -a                     # 期望 aarch64
cat /etc/nv_tegra_release    # JetPack 版本
nvcc --version               # CUDA 版本（关键，见下面第 2 步的坑）
dpkg -l | grep -i tensorrt   # TensorRT 版本
tegrastats --interval 1000   # 功耗/温度/EMC 带宽，另开一个窗口跑着
```

把结果填进第 6 节的表。**注意**：JetPack 6.0 是 CUDA 12.2，JetPack 6.1 是 CUDA 12.6；
CUDA Green Contexts 需要 **12.4+**，所以 6.0 的板子上 SM 切片编不过——这不是代码问题。

> [更新] 这一节已被 `board/00_preflight.sh` 自动化（输出 `preflight-report.txt`）；GPU/驱动、`trtexec`、TensorRT 头/库、ORT、编译器、权限/BTF/tracefs、功耗/频率/温度都会记录。`trtexec` 在 JetPack 上常位于 `/usr/src/tensorrt/bin/trtexec`（不在 PATH），脚本会自动探测。

## 2. 编 CUDA 分支（30 分钟，可能踩坑）

```bash
cd det-embodied-rt
cmake -S . -B build-orin -DCMAKE_BUILD_TYPE=Release -DDET_RT_ENABLE_CUDA=ON
cmake --build build-orin -j"$(nproc)"
```

预期：`sm_partition.hpp` 里的 `cuGreenCtxCreate` / `cuDevSmResourceSplitByCount` 通过编译。
若报 `CUDA_ERROR_NOT_SUPPORTED` 或找不到 `CUgreenCtx`：说明 CUDA < 12.4，
改用 `-DDET_RT_ENABLE_CUDA=OFF` 继续跑后面所有步骤（SM 切片留到 Thor 或 x86 + 12.4）。

```bash
ctest --test-dir build-orin -V          # 期望 37 组核心测试全过（ctest 1/1）
./build-orin/det_rt_demo                # 期望跑到 ESTOP_LATCHED
./build-orin/det_rt_timeline_demo       # 期望「时间契约自检通过」（确定性仿真）
./build-orin/det_rt_pipeline_demo       # 期望「决策链自检通过」
./build-orin/det_rt_bench               # 记录：arena 压缩率 / 稳态单拍（持续供给） / 换块平均 / 最大信息年龄
```

> [更新] 核心测试现在是 **37 组 / 470 CHECK + 34 CHECK_NEAR**；`./build.sh` 已可直接编（clang 18 `-Werror`）；CMake+ctest 仍可用（1/1）。`det_rt_bench` 等第 4 步由 `board/04_bench.sh` 自动跑并汇总进 `BOARD-EVIDENCE.md` §5。CUDA/TensorRT 适配器的编译仍按上面 CMake 开关（未验证项，不阻塞 ACT runner 路径）。

## 3. 接真引擎（2–4 小时，可跳）

`examples/tensorrt_engine/` 里有 `TensorRtEngine : IEngine` 的实现（**本机未编译过**）。
流程：

1. 在 x86 工作站把公开模型导成 ONNX（固定 batch=1、固定形状；先 ACT 基线，后续再考虑 SmolVLA），`trtexec --fp16` 生成 `.engine`；
2. ~~把 `.engine` 拷到板子~~（**历史步骤，已废弃**：TensorRT engine 与版本+GPU 架构绑定，必须在板端构建；见下方「更新·重要」与 `board/BOARD-RUNBOOK.md` §4）；
3. 按 `examples/tensorrt_engine/README.md` 把 `det_rt_demo` 的引擎换成 `TensorRtEngine`；
4. 跑 `det_rt_demo`，看 `chunks` 与 `fail_closed` 是否仍然符合预期（推理慢了会多丢块，正常）。

> [更新·重要] 上面的「x86 建 engine 拷到板子」**已废弃且不可行**（TensorRT 版本+GPU arch 绑定；本仓引擎还绑定设备架构）。正确路径：
> 1) 电脑只导出 ONNX：`act-baseline/scripts/06_export_onnx.py` → `act-baseline/export/act_aloha_fp32.onnx` + `ONNX_MANIFEST.json`；
> 2) **在板端**用 `board/02_prepare_model.sh`（或手工 `trtexec --onnx=... --saveEngine=... --fp32/--fp16`）现场建 fp32 parity engine 与 fp16 perf engine；
> 3) 用 `board/03_parity.sh`（`det_rt_act_runner --parity`）验证精度，`board/04_bench.sh` 测 `--benchmark/--timeline/--live`；
> 4) ACT 已接入运行时，不再需要手改 `examples/tensorrt_engine/`。详见 [`ACT-BACKEND.md`](ACT-BACKEND.md)。

## 4. 跑 UMA 抗干扰实验（1.5 小时，这是最值钱的一段）

```bash
# 终端 1：控制环 + 推理（demo 或真引擎）
./build-orin/det_rt_demo

# 终端 2：内存带宽风暴
stress-ng --vm 4 --vm-bytes 2G --timeout 60s

# 终端 3：温度与频率
tegrastats --interval 500 | grep -E "GR3D_FREQ|SOC0_TEMP|EMC_FREQ"
```

要记录的三个数：

| 场景 | 记录什么 | 怎么取 |
|---|---|---|
| 裸跑（无风暴） | 控制环 P99.9 抖动、`chunks` 数 | demo 输出 + `chaos_bench --seconds 30` |
| 风暴中（无隔离） | 同上 + 温度/频率 | 同上 |
| 风暴中（`cpuset` + `SCHED_FIFO` + `mlockall`） | 同上 | `taskset -c 4-5 chrt -f 80 ./build-orin/det_rt_demo` |

> [更新] 这一段仍是手工实验（新 runbook §6.4 有指引）；`board/04_bench.sh` 已自动跑 `det_rt_uma_bench`（STREAM/并发带宽 + 1kHz 尾延迟）与 `chaos_bench`（非 root 为 SCHED_OTHER 降级路径，**不是**优先级 A/B）。手工 UMA 对照结果请填 `BOARD-EVIDENCE.md` §7.3 人工回填区。

## 5. repo2 的 eBPF 部分（1 小时，任何 Linux 都行，不必在 Orin）

```bash
cd RoboTraceOpt-v3/bpf
bpftool btf dump file /sys/kernel/btf/vmlinux format c > vmlinux.h
make                       # 产出 robo_causal.bpf.o + skeleton
sudo ./loader/robo_loader  # 打印 ringbuf 事件（先跑 10 秒看有没有丢包）
```

如果 `can_send` kprobe 挂不上（内核改签名），先注释掉那一个探针再编——另外三个探针足够出 7 跳里的 5 跳。

> [更新] `make -C RoboTraceOpt-v3/bpf` 现在会自动生成 `vmlinux.h`（用**板端**内核 BTF；不要把 x86 的 `vmlinux.h` 拷到板端）、编译 CO-RE 对象 + skeleton + loader（编译不需 root；缺 libbpf 可联网 `make -C bpf setup-libbpf` 或 bundle `--with-third-party`）。root 采集统一用 `sudo board/05_root_trace.sh`（自动限时运行 loader 并起负载；同时采 PMU `perf_collector` 与 ftrace/`perf` 短链），失败保留原始错误，**不伪造**。非 root 只做编译，加载会 EPERM。

## 6. 要填的表（空着，等你填）

| 项 | 值 |
|---|---|
| 板卡型号 / JetPack / CUDA / TensorRT | |
| 功耗模式（`nvpmodel -q`） | |
| arena 压缩率（64 张量） | |
| 稳态单拍（ns） | |
| 换块平均（ns/tick） | |
| 裸跑 P99.9 抖动（µs） | |
| 风暴中 P99.9 抖动（µs，无隔离） | |
| 风暴中 P99.9 抖动（µs，隔离后） | |
| SOC 温度峰值 / EMC 频率 | |

> [更新] 这张空表保留作历史。新证据由 `board/06_collect_evidence.sh` 生成 `BOARD-EVIDENCE.md`（机器/版本、parity、延迟、时间线、det、RoboTraceOpt、权限阻塞、未验证项、人工回填区、回填指引），自动摘录 + 人工项分开，**未采集的不填造**。

## 7. 回来改哪里

1. `det-embodied-rt/README.md`：把「本机实测」那节的本机（Linux x86_64）数字换成 Orin，注明 `aarch64` + 功耗模式；M5 旧数字与本机 Linux 数字不要混用；
2. `det-embodied-rt/README.md` 的「没验证的部分」表：删掉已完成的行，保留仍未做的；
3. 简历第 2 页项目栏：把 `det-embodied-rt` 那两条里的"本机"换成真机数字，**只换有数据的，没测的不写**；
4. 重出 PDF：`cd 简历 && python3 make_docx.py ...`，用 Pages 导出，再确认 `/Count 2`。

> [更新] 第 4 点：Linux 下按 `简历/README.md` 的命令重生成 docx/pdf（如 `python3 make_resume.py`），用 `pdfinfo`/`pdftotext` 确认 2 页 + 文字层。回填前先看 `BOARD-EVIDENCE.md` §7（未验证项）与 §8（回填指引）；**板端结果回来前简历不写板端/TRT 数字**。

## 红线

- 板子上不要放任何公司代码、内部模型、内部配置名；只用公开权重（先 ACT，后续再考虑 SmolVLA）。
- 测完把 `.engine`、`vmlinux.h`、日志从仓库删掉再提交（已在 `.gitignore` 里，但确认一下）。
- 数字对不上就写"未复现"，不要挑一个好看的填进去。
