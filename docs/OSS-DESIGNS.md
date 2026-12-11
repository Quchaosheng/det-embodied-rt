# 对照成熟开源项目：哪些设计抄了、哪些没抄

原则：**只抄能在本机验证的设计**。抄不动的（需要 GPU/内核/板子）明确列在最后，
不写成"已实现"。

## 已实现（有代码 + 有测试）

### 1. 计算图按后端分区 — `include/det_rt/graph_partition.hpp`

| | |
|---|---|
| **对标** | ONNX Runtime `GraphPartitioner`（按 Execution Provider 能力切子图）；llama.cpp `ggml_backend_sched::split_graph`（连续同后端节点合并成段，段间才拷贝） |
| **共同点** | 切点只落在"能力边界"上；连续同后端算子合并成一段；段间才付传输成本 |
| **本仓的差异** | 分区代价用**实测**单算子耗时 + 实测传输带宽 + 启动开销显式建模，不是静态能力表——同一算子在不同机器上该放哪边是不同的 |
| **算法** | 2 状态 DP，O(n·4)，含启动开销与段间搬运；显存预算另做贪心修剪（背包是 NP-hard，见代码里的 `ponytail:` 注释） |
| **验证** | `test_graph_partition`：4 组场景（全放得下 / 预算只够一个 / 预算为零 / 启动开销极高） |
| **演示** | `det_rt_uma_bench` 用**实测饱和带宽**当传输成本跑一次分区，输出段划分与总耗时 |

### 2. 共享前缀 + copy-on-write — `include/det_rt/paged_kv_pool.hpp`

| | |
|---|---|
| **对标** | vLLM PagedAttention 的 block manager（共享前缀块，写时复制） |
| **共同点** | 块表 + 引用计数；共享块只读；要写先复制 |
| **本仓的差异** | 纯 C++ 零分配实现，块是定长的，没有 block table 的多级映射 |
| **验证** | `test_kv_cow`：共享后 refcount=2；独占时 `ensure_writable` 原样返回；共享时复制出新块且内容一致 |

### 3. 按 liveness 静态复用显存 — `include/det_rt/liveness_arena.hpp`

| | |
|---|---|
| **对标** | llama.cpp `ggml_gallocr`；TVM `StorageRewrite` pass；ONNX Runtime `MemPatternPlanner` |
| **共同点** | 按张量生命周期区间做静态偏移表，稳态零分配 |
| **本仓的差异** | 每张张量可以带自己的对齐要求（4 KiB / 256 B 混排）；best-fit 选空隙 |
| **验证** | `test_arena` + `test_arena_alignment`（含时间重叠零冲突的两两校验） |

### 4. 证据门禁：样本不够就拒绝下结论 — `RoboTraceOpt-v3/include/robotrace/admission_gate.hpp`

| | |
|---|---|
| **对标** | 性能工程里"Coordinated Omission"（Gil Tene）与 HdrHistogram 的修正思路；次序统计量置信区间 |
| **共同点** | 尾部延迟不能用小样本外推 |
| **本仓的差异** | 阈值由 `min_samples_for(tail, confidence)` 推导，`static_assert` 钉死，不是拍常数 |
| **验证** | `test_gate_derivation` + 边界 29955/29956 |

## 没抄的（附原因）

| 成熟设计 | 出处 | 为什么没做 |
|---|---|---|
| 多级 block table / 逻辑块到物理块映射 | vLLM PagedAttention | 需要真正的 attention kernel 才有意义，纯数据结构没有验证价值 |
| CUDA Graph 捕获与重放 | TensorRT-LLM / PyTorch | 需要 GPU |
| In-flight batching / 连续批处理 | TensorRT-LLM | 单请求场景（batch=1）用不上 |
| 跨后端自动 offload（按可用显存动态决定） | ggml_backend_sched | 我的分区是**离线**算一次的；在线重分区要配合真实显存查询 |
| 内存池碎片整理 / 块迁移 | PyTorch CUDACachingAllocator | 需要真实分配器，纯模拟会失真 |
| 图级算子融合 | TVM / XLA | 属于编译器范畴，不是运行时该干的 |
| eBPF 内核态调度 | `sched_ext/scx` | 需要 Linux 6.12+ 与 root |

## 一句话结论

抄的是**结构**（分区 / 块表 / 生命周期 / 门禁），不是抄实现细节；每一条都留了能跑的测试。
没抄的那些要么需要硬件，要么属于别的层（编译器、内核），硬塞进来只会变成空壳。
