# 五批交付对照：规划 vs 现在的仓库

对话里（另一会话）把目标拆成 5 批，说"单轮生成必然缩水"。这张表是逐批对账，
每一行都能用 `./audit.sh` 或仓库里的文件核对。**"未做"就是未做，不粉饰。**

> 2026-12-14 同步：本仓库当前在 Ubuntu 24.04 x86_64 + clang 18 上复跑，`./build.sh` 通过
> **37 组 / 470 条 `CHECK`（+34 条 `CHECK_NEAR`）**；`tools/build_guard.sh` 的 Linux `LD_PRELOAD`
> 自测通过。下表保留各批原始范围，只更新与本机验证状态明显不符的条目；`bpf/`、简历等兄弟目录不在本仓库。

| 批次 | 规划内容 | 现在的状态 | 证据 |
|---|---|---|---|
| **第 1 批**<br>简历 | 印刷级 2 页 A4，`Cmd+P` 直接出 PDF | **已完成**（旧版 Pages 导出；2026-12-14 起由 `oss/简历/make_resume.py` 同一份 Markdown 生成 docx + WeasyPrint PDF，Linux 可复现） | `oss/简历/渠超胜-2027届-机器人系统软件与VLA推理优化.pdf`：A4 2 页、有文字层；旧稿在 `oss/简历/archive/` |
| **第 2 批**<br>零分配层 | `LD_PRELOAD` 拦截 + `IGpuAllocator` + Paged-KV 块表 + `Ruckig`/`Quill` | **部分完成** | ✅ Paged-KV 块表（Free/Cached/InUse + refcount + LRU，`test_kv_pool`）<br>✅ `IGpuAllocator` 适配器（`trt_gpu_allocator.hpp`，**未编译**）<br>✅ `LD_PRELOAD` 拦截器 Linux 版（`tools/`）在 Ubuntu 24.04 自测通过（`tools/build_guard.sh` → `SELFTEST PASS`）；macOS 两条路仍不通<br>❌ `Ruckig`/`Quill` 没引入（零依赖是刻意的取舍） |
| **第 3 批**<br>异构算力 | 双流抢占 + Green Contexts SM 切片 + `dma-buf` 直映 | **部分完成** | 🟡 SM 切分配置 + `cuGreenCtxCreate` 调用（`sm_partition.hpp`，**未编译**，失败降级不抛）<br>✅ **CPU–GPU 协同**：Roofline 定界（`roofline.hpp`）+ 放置决策（`placement.hpp`）+ UMA 带宽实测（`det_rt_uma_bench`；M5 历史 88.6/115.4 GB/s，当前 Linux x86_64 可重跑，数字不同）<br>❌ 双流抢占调度器没写<br>❌ `V4L2`/`dma-buf` 一行没有 |
| **第 4 批**<br>内核真探针 | `perf_event_open` 读 LLC Miss + `libbpf-rs` + 真 Perfetto 二进制 | **部分完成** | 🟡 C 用户态 loader 在兄弟仓 `RoboTraceOpt-v3/bpf/loader/` 已编译通过（本机无 root，加载 `EPERM`，未产生真实事件）<br>✅ 7 跳 DAG + 证据门禁 + Perfetto JSON（不是 `.pftrace`）；来源标记与缺值判定在 `RoboTraceOpt-v3`（28 项断言）<br>❌ 本机仍没有真实 PMU/LLC 采集、没有 Rust、没有 protobuf |
| **第 5 批**<br>`sched_ext` | `BPF_STRUCT_OPS` 调度器 + 混沌压测 | **未做** | 只有 `chaos_bench`（1kHz 抖动 A/B），没有 `scx` 调度器 |

## 为什么停在这

不是因为"单轮输出上限"，而是因为**当前这台 Linux x86_64 机器仍验不了**：没有 NVIDIA 驱动（TRT / Green Contexts）、
没有 Orin 板（真机数字）；eBPF/PMU/Rust/sched_ext 不在本仓库范围（eBPF 部分在兄弟项目 RoboTraceOpt-v3）。
Mac 上的历史限制见 [MAC-LIMITS.md](MAC-LIMITS.md)。

已经写出来的东西分三类，README 和文件头都标了：

1. **本机跑过、有断言**：`tests/test_core.cpp` 37 组 / 470 条 `CHECK`（+34 条 `CHECK_NEAR`），
   `./build.sh` 一条命令复现；时间契约、零分配口径与两条时间线 demo 都在其中。
2. **写了但没编**：`trt_gpu_allocator.hpp`、`sm_partition.hpp` 的 CUDA 分支、`examples/tensorrt_engine/tensorrt_engine.cpp`。
   `tools/malloc_guard_preload.c` 已在 Linux 自测通过。
3. **没写**：双流抢占、`dma-buf`、PMU、Rust、`sched_ext`。

## 补齐顺序（按"能拿到证据"排序）

1. 当前已在本机 Linux x86_64 跑通纯 CPU 部分；下一步找一张 NVIDIA 卡：编 `DET_RT_ENABLE_CUDA=ON`，把第 2、3 批里"未编译"的两个文件先编过（半天）；
2. 接 `tensorrt_engine.cpp` 跑通一次真前向（1–2 天）；
3. `tools/build_guard.sh` 已在 Linux 通过；eBPF/PMU 在兄弟项目 RoboTraceOpt-v3 的 `bpf/` 里单独验证（半天）；
4. 租 Orin 按 `ORIN-CHECKLIST.md` 走一遍，把数字填回 README（1–2 天）；
5. 第 5 批 `sched_ext` 只在 Kernel 6.12+ 的 x86 上有意义，最后做（3–5 天）。
