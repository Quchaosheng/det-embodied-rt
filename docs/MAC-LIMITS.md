# Mac 上能做什么、不能做什么

> **当前状态（2026-12-14，Linux 已复跑）**：仓库现在在 Ubuntu 24.04 x86_64 + clang 18 上验证：
> `./build.sh` 通过 **37 组 / 470 条 `CHECK`（另有 34 条 `CHECK_NEAR`，共 504 个断言点）**；
> `det_rt_demo`、`det_rt_pipeline_demo`、`det_rt_timeline_demo`、`det_rt_bench` 可跑；
> `tools/build_guard.sh` 的 `LD_PRELOAD` 拦截在 Linux 自测通过（`SELFTEST PASS`）。
> 下面关于 Mac 的表格是历史记录；当前机器是 Linux，仍缺 NVIDIA 驱动、CUDA/TRT 与 Orin 板。

直接回答"我这台 Mac 是不是就做不了"：**能做的已经全做完了，不能做的不是 Mac 的锅，是缺硬件**。

## 能在 Mac 上做（已全部完成）

| 事情 | 状态 | 证据 |
|---|---|---|
| C++20 编译 + 全部测试 | ✅ | `./build.sh`：37 组 / 470 条 `CHECK`（+34 条 `CHECK_NEAR`）；Linux 已复跑 |
| 端到端 demo（30Hz 引擎 → 1kHz 控制环 → ESTOP） | ✅ | `./build/det_rt_demo` 3 秒跑完 |
| 时间契约两条时间线（确定性仿真） | ✅ | `./build/det_rt_timeline_demo`；`test_continuous_vs_outage_timeline` |
| 静态显存规划、三缓冲、Jerk 限幅、四态看门狗 | ✅ | 都是纯算法/并发，不需要硬件 |
| 7 跳因果 DAG、证据门禁、时钟回归、Perfetto JSON | ✅ | `./build/rtopt_cli --synthetic` |
| 1kHz 抖动压测（chaos_bench） | ✅ | macOS 上跑得通，只是走 QoS 而非 SCHED_FIFO |
| **内存带宽实测（UMA 争抢）** | ✅ | 历史 M5 数字：单线程 88.6 GB/s、4 线程饱和 115.4 GB/s；当前 Linux x86_64 可重跑，数字不同，不混用 |
| **Roofline 定界 / 放置决策** | ✅ | 纯算法，`test_roofline` / `test_placement` |
| 简历 PDF（2 页、文字层） | ✅ | Pages 导出 |
| 构建脚本、CI 配置、文档、验收脚本 | ✅ | `audit.sh` / `verify_all.sh` |

## 不能在 Mac 上做（缺的是硬件/内核，不是系统）

| 事情 | 为什么 Mac 不行 | 换什么机器 |
|---|---|---|
| TensorRT 编译与真跑 | 没有 `NvInferRuntime.h`、没有 NVIDIA 驱动 | 任意 Linux + N 卡（云上 4090 也行） |
| CUDA Green Contexts SM 切片 | 需要 CUDA 12.4+ 与 NVIDIA 设备 | Linux + 12.4+ |
| eBPF 探针编译与加载 | macOS 没有 BTF、没有 libbpf 内核接口 | 任意 Linux（sudo） |
| `perf_event_open` 读 LLC Miss | macOS 没有这个 syscall | 任意 Linux |
| `V4L2` / `dma-buf` | 没有 V4L2 子系统 | Linux + 摄像头 / Orin / RK3588 |
| `LD_PRELOAD` 进程级 malloc 拦截 | macOS 的 dyld 插桩在初始化阶段会崩（已实测）；Linux 版已在 `tools/` 包含，本机 Ubuntu 24.04 自测通过 | Linux（当前机器已实测） |
| Rust 控制面 | 本机没装 rustc（可以装） | 装了 rust 的任意机器 |
| Orin 真机数字 | 没板子 | Jetson AGX Orin |

## 最短补齐路径

1. **只补 TensorRT**（最值钱）：租一台云上 4090（AutoDL 约 ¥2.5/h），`cmake -DDET_RT_ENABLE_CUDA=ON -DDET_RT_ENABLE_TENSORRT=ON` 把 5 个未验证文件编过，2–3 小时。
2. **只补 eBPF**：任意一台 Linux（云主机即可，需 root），`cd bpf && make`，1 小时。
3. **补真机数字**：租 Orin 2–3 天，按 `ORIN-CHECKLIST.md` 走一遍。

**注意**：云上 Docker 容器通常没有 `CAP_BPF` 和宿主机 `PREEMPT_RT`，eBPF 与实时性实验要用独立 KVM 虚拟机或物理机。

## 一个反直觉的发现：Mac 也能测一部分「CPU–GPU 争抢」

M5 和 Orin 都是**统一内存（UMA）**：CPU 与 GPU 共享一块 LPDDR，带宽是全机共享资源。
所以「带宽打满 → 其他单元变慢」这件事在 Mac 上能真测，`det_rt_uma_bench` 就是在做这个。

但只能测到**带宽**这一层：
- ✅ 可复现：单线程 / 多线程可达到的 GB/s
- ❌ 不可信：1kHz 控制环的尾延迟。macOS 的 DVFS 升频会盖过争抢损失，调度器噪声让
  P99.9 每次跑能差一个量级。要干净对照必须 Linux + `cpupower frequency-set -g performance`。

## Mac 上唯一还能继续做的

写**不需要硬件验证的纯逻辑**——比如再补一个双流抢占的调度器（用替身延迟模拟抢占，能测调度策略本身对不对）。但这已经开始接近"为了加行数而加代码"，`docs/BATCH-STATUS.md` 里那 5 批的真实缺口，Mac 上填不了。
