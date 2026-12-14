# Orin 实测清单（去板子上照着做）

目标：把两个仓库在 `aarch64` 真机上跑一遍，拿到能写进 README 与简历的实测数字。
**总时间约 6–8 小时**（含首次编 TensorRT 环境）。每一步都有"做完应该看到什么"。

## 0. 出发前（本机，5 分钟）

```bash
cd <oss 根目录> && ./verify_all.sh      # 必须全绿，否则别上板（或至少 ./det-embodied-rt/build.sh）
```

记下本机对照数据（当前验证机：Ubuntu 24.04 x86_64 + clang 18；M5 的旧数字只作历史）：
`./det-embodied-rt/build/det_rt_bench` 输出的 arena 压缩率、稳态单拍（持续供给）、
最大信息年龄，以及 `det_rt_timeline_demo` 的 expected/actual。上板后要跟这组数对比，
而不是跟别人 README 比。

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

## 3. 接真引擎（2–4 小时，可跳）

`examples/tensorrt_engine/` 里有 `TensorRtEngine : IEngine` 的实现（**本机未编译过**）。
流程：

1. 在 x86 工作站把公开模型导成 ONNX（固定 batch=1、固定形状；先 ACT 基线，后续再考虑 SmolVLA），`trtexec --fp16` 生成 `.engine`；
2. 把 `.engine` 拷到板子（注意：TensorRT 版本必须与生成端一致，否则反序列化直接失败）；
3. 按 `examples/tensorrt_engine/README.md` 把 `det_rt_demo` 的引擎换成 `TensorRtEngine`；
4. 跑 `det_rt_demo`，看 `chunks` 与 `fail_closed` 是否仍然符合预期（推理慢了会多丢块，正常）。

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

## 5. repo2 的 eBPF 部分（1 小时，任何 Linux 都行，不必在 Orin）

```bash
cd RoboTraceOpt-v3/bpf
bpftool btf dump file /sys/kernel/btf/vmlinux format c > vmlinux.h
make                       # 产出 robo_causal.bpf.o + skeleton
sudo ./loader/robo_loader  # 打印 ringbuf 事件（先跑 10 秒看有没有丢包）
```

如果 `can_send` kprobe 挂不上（内核改签名），先注释掉那一个探针再编——另外三个探针足够出 7 跳里的 5 跳。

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

## 7. 回来改哪里

1. `det-embodied-rt/README.md`：把「本机实测」那节的本机（Linux x86_64）数字换成 Orin，注明 `aarch64` + 功耗模式；M5 旧数字与本机 Linux 数字不要混用；
2. `det-embodied-rt/README.md` 的「没验证的部分」表：删掉已完成的行，保留仍未做的；
3. 简历第 2 页项目栏：把 `det-embodied-rt` 那两条里的"本机"换成真机数字，**只换有数据的，没测的不写**；
4. 重出 PDF：`cd 简历 && python3 make_docx.py ...`，用 Pages 导出，再确认 `/Count 2`。

## 红线

- 板子上不要放任何公司代码、内部模型、内部配置名；只用公开权重（先 ACT，后续再考虑 SmolVLA）。
- 测完把 `.engine`、`vmlinux.h`、日志从仓库删掉再提交（已在 `.gitignore` 里，但确认一下）。
- 数字对不上就写"未复现"，不要挑一个好看的填进去。
