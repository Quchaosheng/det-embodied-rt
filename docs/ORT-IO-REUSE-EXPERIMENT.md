# ORT 输入/输出复用实验（2026-12-17，负结果）

> 问题：`OrtActEngine` 每次 `forward` 都新建输入容器、包装 2 个输入张量、从 `Session::Run`
> 取回输出容器，再 `memcpy` 5.6 KiB 动作。先测量，再决定是否保留改动。
> 结论：**没有可测收益，改动已撤销**（源码与 `6215b64` 一致）；保留本记录与复现命令。

## 环境

- 机器：macOS arm64（Darwin 27），Apple clang 21，无 GPU；共享主机，仅作同机相对比较。
- 运行时：ONNX Runtime C++ **1.32.0 osx-arm64**（`build_act.sh` 自动下载到 `third_party/`，不入库）。
- 模型：`act-baseline/export/act_aloha_fp32.onnx`（137,760,342 B）。
- 夹具：`tests/fixtures/act/dataset_ep0_f0`（benchmark 用第一个 case）。
- 运行器：`det_rt_act_runner --backend ort --benchmark --iterations N --warmup W --threads T`。

两个二进制由同一编译器/同一 ORT 库构建，仅 `act_ort_engine.cpp` / `act_engine.hpp` 不同：

| 版本 | 每次 forward 的额外工作 |
| --- | --- |
| Baseline（保留） | `std::vector<Ort::Value> inputs` 分配 + 2×`CreateTensor` 包装 + `Run()` 返回 `vector<Value>` + 输出形状检查 + 5.6 KiB `memcpy` |
| Candidate（已撤销） | 构造期把 `Ort::Value` 输入/输出张量绑定到 `ActEngineBase` 的稳定缓冲区；稳态直接 `Run(..., &output_actions_, 1)` 写入预分配输出，无容器分配、无输出拷贝 |

两个版本 parity 都通过：

```
PARITY case=dataset_ep0_f0   max_abs=9.53674e-07 mean_abs=9.21885e-08 cosine=1.000000000
PARITY case=env_seed1000     max_abs=9.68575e-07 mean_abs=9.97865e-08 cosine=1.000000000
PARITY PASS
```

## A/B 结果（`--threads 1`，`--iterations 30 --warmup 5`，交替 A/B 顺序各 5 轮）

| 版本 | p50 各轮 (ms) | p50 中位数 | mean 各轮 (ms) | mean 中位数 |
| --- | --- | ---: | --- | ---: |
| Baseline | 45.341, 45.012, 44.559, 45.532, 44.347 | **45.012 ms** | 45.585, 46.276, 44.781, 45.416, 44.487 | **45.416 ms** |
| Candidate | 45.545, 44.359, 44.694, 45.112, 45.458 | **45.112 ms** | 46.453, 44.556, 44.873, 45.355, 46.623 | **45.355 ms** |

- p50 中位数差 **+0.10 ms（候选慢约 0.2%）**，mean 中位数差 **−0.06 ms（−0.13%）**；
  两个方向相反，均远小于轮间波动（同版本 p50 极差约 1.2 ms）。判定：**无可测差异**。
- 线程数扫描（baseline，15 次 ×3 轮）：`--threads 1` p50 中位 44.41 ms，`4` 为 47.85 ms，`8` 为 48.26 ms。
  本机 ACT 前向用 1 个 intra-op 线程反而更快；`RuntimeWorker` 默认仍传 `--threads`，可按机器实测调整。

## 为什么没收益

单次 `infer` 约 45 ms，其中绝大部分是 ONNX Runtime 内部的卷积/注意力执行；被移除的工作是
微秒级的容器/张量包装（2 个输入 Value + 1 个输出 Value + 5.6 KiB 拷贝）。即使在最有利的
假设下（全部省掉 10 µs），占比也 < 0.03%，低于本机轮间噪声。**单独消除这次复制不构成端到端热点。**

## 下一步（按证据）

1. 用 ORT profiling / 线程池实验拆分算子执行、线程竞争、预处理与数据搬运的占比，再决定优化对象；
2. 在目标板（Orin）上用固定频率/绑核复测 `--threads` 档位；不要把本机共享 macOS 绝对数当作板端结论；
3. 如果进入框架内部，考虑 Execution Provider、内存规划、arena/线程配置，而不是零散的小对象复用。

## 复现

```bash
# 在本机（macOS arm64 或 Linux x86_64/aarch64）：
./build_act.sh                       # 获取 ORT 1.32.0，构建 runner + bridge，自动跑 parity
MODEL=../支撑资料/act-baseline/export/act_aloha_fp32.onnx   # 或设置 ACT_BASELINE_DIR
./build-act-ort/det_rt_act_runner --backend ort --model "$MODEL" \
  --fixtures tests/fixtures/act --benchmark --iterations 30 --warmup 5 --threads 1 --json /tmp/bench.json
```

> 候选改动未入库（`git diff` 为空）；复现候选版需要重新实现上述预分配思路并 A/B 对比。
