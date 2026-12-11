# det-embodied-rt

具身端侧推理运行时：把「低频大模型推理」和「高频硬实时控制」放进同一颗 SoC 里，并且让每一层都**可判定**——显存规划可复现、动作流零堆分配、跨块切换有界、超时必然刹停。

不是模型转换脚本，也不是 demo 集合：仓库只解决端侧系统层的四个物理瓶颈——显存碎片、拷贝、异步节拍失配、尾延迟不可观测。

## 定位：只做确定性，不做模型广度

- 不接多模型、不做训练、不做 Web UI、不做模型转换脚本。
- 只接 1 个 VLA 模型（SmolVLA），换模型只换 `IEngine` 的一个实现。
- 换来一组可判定的性质：静态显存可复现、稳态 0 分配、跨块跳变有上界、超时必然刹停。

## 分层（4 层，每层都能单独验证）

| 层 | 职责 | 代码 | 怎么验证 |
|---|---|---|---|
| 接入层 | 一帧观测：帧号 + 硬件时间戳（真机换成 `V4L2`/`dma-buf` 句柄） | `engine.hpp` 的 `ObsFrame` | **未实现**，需板端 |
| 引擎层 | 观测 → 动作块；只管延迟与抖动，不碰控制环 | `IEngine` / `SyntheticEngine` | `./build/det_rt_demo` |
| 衔接层 | 前缀冻结 + 8 拍余弦过渡 + 超时 fail-closed | `rtc_controller.hpp` + `triple_buffer.hpp` | demo + `test_rtc_controller` |
| 执行安全层 | 三阶 Jerk 限幅 + 四态看门狗（急停锁存） | `jerk_limiter.hpp` + `safety_fsm.hpp` | demo + 2 组测试 |
| 资源层 | 静态显存规划、Prefix-KV 复用、分位数、零分配门禁 | `liveness_arena.hpp` 等 4 个 | 4 组测试 |

## 跑一遍（3 秒）

```bash
./build.sh && ./build/det_rt_demo
```

```
det-embodied-rt 端到端演示（30Hz 引擎 → 1kHz 控制环）
  引擎发块      : 45 块（10ms 推理 + 0~2ms 抖动，1.5s 后停发）
  控制环        : 3000 拍，有效 1504 拍，fail-closed 1496 拍
  包络实测      : max|a| = 6.00 rad/s^2（限 6.0）  max|Δa|/dt = 60.0 rad/s^3（限 60）
  末态          : ESTOP_LATCHED（锁存需显式 acknowledge）
  acknowledge() : 成功复位
```

引擎线程 1.5 秒后停发，控制环靠旧块继续跑，超时后整条链路自己走到 `ESTOP_LATCHED`——
这不是断言，是真跑出来的状态机迁移。

```
        ┌──────────── 启动期一次 ────────────┐
        │ plan_static_arena() 区间图着色      │  64 张激活张量 → 一张静态偏移表
        │ StaticBumpAllocator  锁死后禁分配   │  稳态任何再分配 = 违例
        └────────────────┬───────────────────┘
                         ▼
 [推理线程 10–30Hz] ──WaitFreeTripleBuffer──► [控制线程 1kHz]
   Chunk{gen, t_start, t_ready, q[50][14]}      RtcController
                         │                        ├─ 前缀冻结：从 delay_steps 起，不回头
                         │                        ├─ 8 拍余弦过渡：跨块不跳变
                         │                        └─ 超时 → false（fail-closed）
                         ▼
                 SafetySupervisor   NOMINAL → EXTRAPOLATE → DAMPED_BRAKE → ESTOP_LATCHED
                         ▼
                 JerkLimiter  位置/速度/加速度/加加速度四重包络
```

## 已验证（本机 `./build.sh`，10/10 通过）

| 不变量 | 证据 |
|---|---|
| 时间重叠的张量永不共用地址 | `test_arena`：8 张量规划后两两检查（时间重叠 ∧ 内存重叠）恒假 |
| 静态复用真的省显存 | `test_arena`：压缩率 > 50%（bench 实测 83.3%） |
| 稳态零堆分配 | `test_zero_alloc_steady_state`：10 万拍控制环 `operator new` 违例 = 0 |
| 三缓冲不撕裂、不阻塞 | `test_triple_buffer_stress`：20 万次双线程 SPSC，读值单调、末值必达最新 |
| 前缀冻结 | `test_rtc_controller`：推理 10ms → 首拍输出取第 10 步而非第 0 步 |
| 跨块切换有界 | `test_rtc_controller`：90 的指令跳变被摊到单拍 < 20 |
| 超时必然刹停 | `test_rtc_controller`：超时窗口外 `tick()` 返回 false |
| 四态看门狗只升不降 | `test_safety_fsm`：只能显式 `acknowledge()` 退出急停锁存 |
| 三阶包络不越界 | `test_jerk_limiter`：3000 拍内 \|Δa\| ≤ jmax·dt、\|a\| ≤ amax、\|v\| ≤ vmax |
| 分位数精确 | `test_histogram`：1..1000 的 P50/P99/P99.9 = 501/991/1000 |
| 每个张量用自己的对齐 | `test_arena_alignment`：4096 / 256 / 默认三种混排，偏移都落在各自边界 |
| 前馈真的降低跟踪滞后 | `test_jerk_feedforward`：0.5 rad/s 斜坡上滞后 < 0.02（无前馈约 0.2） |
| 块表与引用计数 | `test_kv_pool`：同前缀共享块、归零进缓存、满了按 LRU 淘汰 |

## 决策链：七个模块串成一次真闭环

```bash
./build/det_rt_pipeline_demo
```

一次跑的完整输出（真算，不是打印假数据）：

```
[1 传输模型] 固定开销 5.0 us + 每字节 5.000e-05 us（等效 20 GB/s）
[2 图分区  ] 2 段（加速器 2 个算子 / CPU 5 个），估计 281.4 us vs 全 CPU 413.0 us

帧    剩余预算us   准入        量化误   门禁   控制环
12    4500.0       RunReduced  0.0000   Pass   ok      ← 带宽被挤压，降级
30    1000.0       Reject      -        -      -       ← 预算不足

汇总
  帧数      40（满配 36 / 降级 3 / 拒绝 1）
  量化误差  0.000006（等于理论上界 scale/2）
  门禁      Pass 39 / Fail 0
  批处理    FIFO 1 miss / EDF 0 miss
  端到端P99 19000 us（各段相加口径 23000 us，高估 21%）
```

一条链上每个环节都能单独解释：**搬运多贵 → 哪些算子该上加速器 → 这帧要不要降级 →
量化后还对不对 → 控制环这一拍能不能出**。

## 数值等价门禁：换了推理后端之后，"对不对"要能判定

`parity.hpp` 三个指标一起看，缺一个都会漏：

| 指标 | 抓什么 | 漏掉会怎样 |
|---|---|---|
| `max_abs` | 单点尖峰 | 偶发的大偏差被平均掉 |
| `max_rel` | 小值上的失真 | 关节接近零位时误差被绝对值掩盖 |
| `cosine` | 整体轨迹漂移 | 每点误差都不大，但动作方向已经偏了 |

三态而不是二态：输入有 NaN/Inf 或长度不一致 → `InsufficientEvidence`，
不能因为"没算出差"就当 Pass。

## 动作块量化：传输带宽最直接的优化

`action_codec.hpp` 用对称量化把 50×14 的 float 动作块压成 int16——**直接省一半带宽**。
对称的好处是 0 映射到 0（关节零位不产生偏置），代价是取值范围不对称时浪费一点精度。
误差有硬上界：`scale/2`，测试里验算过。

## 流水线重叠：首帧延迟和稳态周期是两件事

`pipeline.hpp` 把阶段按资源归类（CPU / GPU / BUS），算出两个不同的数：

- **首帧延迟** = 所有阶段串一遍（重叠不减少它）
- **稳态周期** = 每个资源每帧工作量取最大（重叠只改善这个）

实测（`test_pipeline`：采集 CPU 2ms → 推理 GPU 10ms → 控制 CPU 1ms）：

```
串行 13ms | 首帧 13ms | 稳态 10ms（GPU 是瓶颈）| CPU 侧只占 3ms
→ 10ms 周期 = 100Hz；要求 1ms 节拍时直接判定跟不上
```

这条区分很重要：很多人拿"首帧延迟"去估吞吐，或者拿"稳态周期"去承诺首次响应。

## 传输成本模型：把"搬一次要多久"变成两个可优化的数

`transfer_model.hpp` 用最小二乘把实测点拟合成 `t = 固定开销 + 斜率 × bytes`：

- **固定开销**靠减少搬运次数优化（合批、合并小张量）
- **每字节成本**靠减少字节数优化（量化、零拷贝、dtype 收窄）

两者优化手段完全不同，混在一起谈就只会说"传输很慢"。斜率还能反推出等效带宽
（`1e-3 us/byte` = `1 GB/s`，测试里验算过）。

## 引擎产物缓存：版本不匹配不是"慢一点"，是直接失败

`engine_cache.hpp` 对应 TensorRT 的真实行为：序列化 engine 与 **模型、形状、TensorRT
主版本、目标架构、精度** 强绑定，任一不符就必须重建——反序列化版本不匹配的 engine 会
直接报错。判定做成 6 个枚举值而不是 bool，是为了日志能说清"为什么重建"。

## 准入控制：在超时之前降级

`admission.hpp` 用历史分布预测"这次会不会赶不上"：P99 × 安全系数 × 队列深度，
够满配就满配，不够就降级（少步去噪 / 降分辨率），再不够就拒绝。
**故意保守**——1kHz 控制环上，多降级一次只是精度差一点，炸一次是动作块断层。

## 连续批处理：批内并行、批间串行

`batching.hpp` 按 TensorRT-LLM / vLLM 的 in-flight batching 结构实现：每轮把"当前已到达"
的请求拼一批一起跑，跑完立刻开下一轮，不等凑满。代价模型是 `开销 + 批内最慢那个`。

实测（`test_batching`，2 个请求、`max_batch=1`）：

| 策略 | 顺序 | miss |
|---|---|---|
| FIFO | 长任务(500us 截止) → 急任务(50us 截止) | **1** |
| EDF | 急任务 → 长任务 | **0** |

## Roofline 自动标定：别手填 spec

`calibrate.hpp` 从一批实测点反推峰值：取实测达到过的最大带宽与最大算力。
**输出恒为下界**（`lower_bound=true`）——你没跑出更快的，不代表机器更快。
想要真峰值得看 spec 或厂商工具；这个函数的作用是把"凭感觉填"换成"凭数据填"。

## 尾延迟预算：为什么不能把各段 P99 相加

实测（`test_latency_budget` 的场景：两段各 1% 的尖峰，且**不在同一帧**）：

```
q=0.500  真实端到端=20 ns   各段相加=20 ns   高估 0%
q=0.950  真实端到端=20 ns   各段相加=20 ns   高估 0%
q=0.990  真实端到端=210 ns  各段相加=300 ns  高估 43%
```

道理很直接：尖峰错开时，端到端只有一帧同时踩到两边。所以**尾延迟预算必须按帧求和后再取分位**，
不能各段分位相加——后者会让你白留 40% 的余量，或者反过来按错误的预算去砍某一段。

## A/B 检验：别拿两个均值下结论

`ab_test.hpp` 用百分位 bootstrap（默认 2000 次重采样、95% 置信区间、确定性随机源），
区间跨 0 就判"没有证据说明有差异"。延迟数据是长尾的，t 检验在这里前提不成立。

## 确定性回放：先证明行为等价，再谈快慢

`replay_verify.hpp` 把每帧事件链 + 帧号压成 SHA-256 指纹（`sha256.hpp` 是 FIPS 180-4
自实现，用 `"abc"` / 空串 / 448 字节串三个已知向量自测）。三态判定而不是二态：

| 判定 | 含义 |
|---|---|
| `Confirmed` | 指纹逐帧一致 |
| `Refuted` | 有帧不一致，并指出第一处不一致的帧号 |
| `InsufficientEvidence` | 帧数对不上或有空记录——重放不完整，**不能下结论** |

帧号也参与哈希，所以"帧错位但内容相同"会被判 Refuted，不会被误判成一致。

## CPU–GPU 协同：Roofline 定界 + 放置决策 + UMA 争抢实测

三个真东西，不依赖 NVIDIA 卡也能验证：

1. **`roofline.hpp`**：给定机器峰值（带宽 / 算力）与一次计算的实测量，算出算术强度、
   机器平衡点、带宽利用率，判断这段是**带宽受限**还是**算力受限**——决定该去减字节数
   （融合 / 量化 / 零拷贝）还是去优化算子。`test_roofline` 覆盖两种受限类型与非法输入。
2. **`placement.hpp`**：估算「放 CPU」和「放加速器」各自耗时（加速器侧含启动开销 +
   H2D/D2H 往返 + 计算），在能满足截止时间的方案里挑快的。**搬运成本经常吃掉加速比**，
   这就是 CPU–GPU 协同调度最核心的一句话。`test_placement` 覆盖"大搬运留 CPU"、
   "小搬运大算力上加速器"、"只有 CPU 满足截止时间"、"搬运带宽为 0 的加速器永不选中"。
3. **`det_rt_uma_bench`**：本机 M5 和 Jetson Orin 同属统一内存（UMA）架构，CPU 与 GPU
   共享一块 LPDDR，所以**带宽争抢这件事在 Mac 上就能真测**。

```bash
./build/det_rt_uma_bench            # 默认 4 线程风暴 / 3 秒
./build/det_rt_uma_bench 8 3 512    # 8 线程 / 3 秒 / 512 KiB 工作集
```

本机一次实跑：

```
[带宽] 单线程 STREAM（64 MiB 缓冲，read+write）
  1 线程  88.6 GB/s
[带宽] 并发线程（各自 64 MiB，测全机饱和带宽）
  4 线程  115.4 GB/s（合计，每线程 28.9 GB/s）
[Roofline] 以 115.4 GB/s 为上限：搬运 128.0 MiB 的理论下限 = 1.163 ms
[结论] 挤压下反而更快（33%）：这台机器在被压满时升频，DVFS 的收益盖过了带宽争抢的损失
```

**诚实结论**：带宽数字（88.6 / 115.4 GB/s）是可复现的；**控制环延迟与"缓存被挤出"的
测量在 macOS 上不可信**——DVFS 升频与调度器噪声都能盖过争抢效应（同一台机器重复跑
P99.9 能差一个量级）。要拿到干净对照，必须上 Linux 并把频率钉死：
`cpupower frequency-set -g performance`。这一点写进了 bench 的输出里，不粉饰。

## 本机实测（macOS 27 / Apple M5，**不是 Orin 数据**）

`./build/det_rt_bench` 输出（一次代表性运行；同一台机器重复跑会在区间内浮动，见下方读法）：

```
[arena ] tensors=64  naive=1152.0 MiB  arena=192.0 MiB  compression=83.3%
[rtc   ] 60000 ticks @1kHz  avg=67.0 ns/tick  最差 1000 拍批均=108.3 ns/tick
[rtc   ] 跨块切换单拍最大指令跳变=0.001827 rad（8 拍余弦窗口）
[triple] 1000000 publish+consume  2.2 ns/op
[kv    ] 1000000 acquire/release  11.9 ns/op  hit=100.0%  evict=0  cached=48  free=16
[jerk  ] max|da/dt|=56.89 (限 60)  max|a|=4.00 (限 8)  max|v|=1.50 (限 1.5)
[rtc   ] 稳态单拍（无新块）=5.8 ns/tick
[alloc ] 稳态 200,000 拍  operator new=0  违例=0
```

读法：**稳态单拍 5.5–5.8 ns** 是纯控制路径；**avg 61–67 ns/tick** 里混了每 33 拍一次的 2.8KB 动作块拷贝（换块那拍会冲掉 L1，把后续几拍一起拖慢）。机器忙的时候这两个数都会往上走（实测到过 8 / 120），所以别单独引用 avg。

## 构建

```bash
./build.sh                     # 只用 clang++，无需 cmake
# 或
cmake -S . -B build && cmake --build build && ctest --test-dir build -V
```

`build.sh` 会编译并直接跑测试；`./build/det_rt_bench` 打印上表。
推送到 GitHub 后 `.github/workflows/ci.yml` 会用同一条 `./build.sh` 在 ubuntu-24.04 + clang 上复跑。

## 没验证的部分（别当成已完成）

| 项 | 状态 |
|---|---|
| CUDA 12.4+ Green Contexts SM 切片（`sm_partition.hpp`） | 只有 `DET_RT_ENABLE_CUDA=ON` 才编译；本机无 NVIDIA 驱动，**未编译过**，Linux + Orin 上首次构建需核对 CUDA 头文件 |
| TensorRT 真实引擎 | `examples/tensorrt_engine/` 有实现但**没编过**；`trt_gpu_allocator.hpp` 同样未编译；默认构建里只有替身 `SyntheticEngine` |
| Jetson Orin（`aarch64`）实测 | 未做；README 里没有任何 Orin 数字 |
| `V4L2` / `dma-buf` 零拷贝输入 | 未实现（依赖 Linux 相机栈） |
| 进程级 malloc 拦截（`tools/`） | 只有 Linux 路径，**本机未验证**；macOS 的 dyld 插桩与可执行文件自定义 malloc 两条路都试过，均不通（启动期崩溃 / 调用不绑定），已写进 `build_guard.sh` |

## 代码地图

| 文件 | 职责 |
|---|---|
| `include/det_rt/engine.hpp` | 引擎层边界：`ObsFrame` / `ActionChunkOut` / `IEngine` + 无依赖替身 |
| `include/det_rt/roofline.hpp` | Roofline 定界：算术强度 vs 机器平衡点，判断带宽受限还是算力受限 |
| `include/det_rt/placement.hpp` | CPU/加速器放置决策：搬运成本 + 启动开销 vs 截止时间 |
| `include/det_rt/graph_partition.hpp` | 计算图按后端分区（DP + 显存预算修剪），对标 ORT EP / ggml backend sched |
| `include/det_rt/latency_budget.hpp` | 尾延迟预算：端到端 P99 ≠ 各段 P99 之和（实测高估 43%），按热点帧分解切预算 |
| `include/det_rt/ab_test.hpp` | 百分位 bootstrap A/B 检验：判"优化到底有没有效"，不假设正态 |
| `include/det_rt/sha256.hpp` | FIPS 180-4 的 SHA-256（已知向量自测），给证据链用 |
| `include/det_rt/replay_verify.hpp` | 确定性回放三态判定：Confirmed / Refuted / InsufficientEvidence |
| `include/det_rt/admission.hpp` | 准入控制：按历史 P99 预测会不会超期，提前降级而不是等超时 |
| `include/det_rt/batching.hpp` | 连续批处理调度（FIFO / EDF），批内并行、批间串行 |
| `include/det_rt/calibrate.hpp` | Roofline 自动标定：用实测点反推带宽/算力**下界**，不靠手填 spec |
| `include/det_rt/ring_buffer.hpp` | SPSC 无锁环形队列（保留每条事件，满了拒收不覆盖） |
| `include/det_rt/engine_cache.hpp` | 推理引擎产物复用判定：模型/形状/版本/架构/精度逐项比对 |
| `include/det_rt/pipeline.hpp` | 流水线重叠分析：首帧延迟 ≠ 稳态周期，按资源算瓶颈 |
| `include/det_rt/transfer_model.hpp` | 传输成本模型：最小二乘分离固定开销与每字节成本 |
| `include/det_rt/parity.hpp` | 数值等价门禁：max-abs / max-rel / 余弦三指标，三态判定 |
| `include/det_rt/action_codec.hpp` | 动作块对称量化：int16 传输省一半带宽，误差有上界 |
| `src/det_rt_uma_bench.cpp` | UMA 带宽争抢实测（本机 M5 与 Orin 同为统一内存架构） |
| `include/det_rt/liveness_arena.hpp` | 区间图着色静态显存规划 + 锁死分配器 |
| `include/det_rt/rtc_controller.hpp` | 动作块衔接：前缀冻结 / 余弦过渡 / 超时 fail-closed |
| `include/det_rt/triple_buffer.hpp` | Wait-Free SPSC 三缓冲（双方各一次 atomic exchange） |
| `include/det_rt/jerk_limiter.hpp` | 单关节三阶包络限幅 |
| `include/det_rt/safety_fsm.hpp` | 四态看门狗，急停锁存需显式复位 |
| `include/det_rt/paged_kv_pool.hpp` | 定长块前缀 KV 复用池（LRU 淘汰，零分配） |
| `include/det_rt/histogram.hpp` | 固定窗口精确分位数 |
| `include/det_rt/sm_partition.hpp` | CUDA Green Contexts SM 切片（可选） |
| `include/det_rt/trt_gpu_allocator.hpp` | `nvinfer1::IGpuAllocator` 适配器：TRT 的每次申请都从 arena 切（**未编译**） |
| `src/malloc_guard.cpp` | 稳态零分配门禁（拦 `operator new`） |
| `tests/test_core.cpp` | 31 组不变量测试 |
| `src/det_rt_bench.cpp` | 本机基准，产出上面那张表 |
| `src/det_rt_demo.cpp` | 端到端演示：30Hz 引擎线程 → 1kHz 控制环 → fail-closed |
| `src/det_rt_pipeline_demo.cpp` | 七模块决策链：传输模型 → 图分区 → 准入 → 量化 → 门禁 → 控制环 |
| `docs/ARCHITECTURE.md` | 设计取舍与已知上限 |
| `docs/ORIN-CHECKLIST.md` | 上 Orin 板照做的实测清单（含要填的表） |
| `docs/BATCH-STATUS.md` | 五批交付逐项对账：已完成 / 部分 / 未做 |
| `docs/MAC-LIMITS.md` | Mac 上能做什么、不能做什么、最短补齐路径 |
| `docs/OSS-DESIGNS.md` | 对照成熟开源项目：哪些设计抄了、哪些没抄、为什么 |
| `tools/malloc_guard_preload.c` | 进程级 malloc 拦截（**仅 Linux**，macOS 上 dyld 插桩实测会崩） |
| `examples/tensorrt_engine/` | `TensorRtEngine : IEngine` 实现（**未编译**，需 Linux + TRT 10） |

## 下一步

1. `DET_RT_ENABLE_CUDA=ON` 在 Linux 上把 `sm_partition.hpp` 编过，补 `cuInit` 失败路径的单测。
2. 接 TensorRT：`StaticBumpAllocator` 包成 `IGpuAllocator`，把 `plan_static_arena` 的偏移表喂给 `setTensorAddress`。
3. 租 Orin 跑 `det_rt_bench`，把上面那张表的 M5 数字换成 `aarch64` UMA 数字（含功耗墙）。
