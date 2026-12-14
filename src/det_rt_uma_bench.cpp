// SPDX-License-Identifier: MIT
// UMA 带宽争抢实测：本机（Linux x86_64 或 Apple M5）与 Jetson Orin 同属统一内存架构——
// CPU 与 GPU 共享同一块 LPDDR，带宽是全机共享资源。所以"推理打满带宽，控制环尾延迟
// 飙升"这件事在普通笔记本上就能看到量级，不需要 Orin（但干净对照仍需 Linux + 频率钉死）。
//
// 测两件事：
//   1) 单线程 / 多线程可达到的内存带宽（STREAM 风格 read+write）
//   2) 控制线程在 1kHz 节拍下的唤醒抖动：空载 vs 被 N 个带宽风暴线程挤压
// 输出的是本机真实数字，不是模型拟合。
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "det_rt/graph_partition.hpp"
#include "det_rt/histogram.hpp"
#include "det_rt/roofline.hpp"

namespace {

using Clock = std::chrono::steady_clock;
constexpr double kPeriodS = 1.0 / 1000.0;  // 1kHz

std::uint64_t now_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

// 带宽风暴：对一块大于 LLC 的缓冲反复"读 src 写 dst"，把内存总线占满。
// 返回该线程搬运的字节数（读 + 写各算一次）。
std::uint64_t storm_loop(const std::vector<float>& src, std::vector<float>& dst, std::atomic<bool>& run) {
    const std::size_t n = src.size();
    std::uint64_t bytes = 0;
    while (run.load(std::memory_order_relaxed)) {
        std::memcpy(dst.data(), src.data(), n * sizeof(float));
        bytes += static_cast<std::uint64_t>(n) * sizeof(float) * 2;
    }
    return bytes;
}

// 先把所有页摸一遍，避免把首次 page fault 的耗时算进带宽。
void warm_pages(const std::vector<float>& src, std::vector<float>& dst) {
    std::memcpy(dst.data(), src.data(), src.size() * sizeof(float));
}

struct JitterResult {
    std::uint64_t samples{0};
    double p50_us{0.0};
    double p99_us{0.0};
    double p999_us{0.0};
    double max_us{0.0};
    // 控制线程自己那段固定工作量（4 KiB 工作集，本该常驻 L1）的执行耗时。
    // 带宽风暴把它挤出缓存时，这段会明显变慢——这才是"缓存/带宽污染"的直接证据。
    double work_p50_us{0.0};
    double work_p99_us{0.0};
};

// 固定工作量：反复扫一个指定大小的工作集，结果写进 sink 防止被优化掉。
// 工作集大小是关键变量：太小（4 KiB）常驻 L1，带宽风暴碰不到它；
// 放大到 L2/L3 量级，才会因为总线饱和而变慢——这正是要测的东西。
volatile double g_work_sink;
static double g_work_buf[1 << 18];  // 2 MiB 上限

void init_workload(std::size_t elems) {
    for (std::size_t i = 0; i < elems; ++i) g_work_buf[i] = static_cast<double>(i % 97);
}

double fixed_workload(std::size_t elems, int rounds) {
    double acc = 0.0;
    for (int r = 0; r < rounds; ++r) {
        for (std::size_t i = 0; i < elems; ++i) acc += g_work_buf[i] * 1.0000001;
    }
    g_work_sink = acc;
    return acc;
}

// 控制线程：按 1kHz 节拍唤醒，统计"实际唤醒时刻 - 计划时刻"的绝对值。
JitterResult measure_control_loop(int seconds, std::size_t work_elems, int work_rounds) {
    auto hist = std::make_unique<det_rt::FixedHistogram<(1U << 17)>>();
    auto work = std::make_unique<det_rt::FixedHistogram<(1U << 17)>>();
    const auto stop_at = Clock::now() + std::chrono::seconds(seconds);
    auto next = Clock::now();
    fixed_workload(work_elems, work_rounds);  // 预热
    while (Clock::now() < stop_at) {
        next += std::chrono::nanoseconds(static_cast<std::int64_t>(kPeriodS * 1e9));
        std::this_thread::sleep_until(next);
        const std::int64_t late = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - next).count();
        hist->record(static_cast<std::uint64_t>(late > 0 ? late : 0));

        const std::uint64_t w0 = now_ns();
        fixed_workload(work_elems, work_rounds);
        work->record(now_ns() - w0);
    }
    JitterResult r;
    r.samples = hist->count();
    r.p50_us = static_cast<double>(hist->quantile(0.50)) / 1000.0;
    r.p99_us = static_cast<double>(hist->quantile(0.99)) / 1000.0;
    r.p999_us = static_cast<double>(hist->quantile(0.999)) / 1000.0;
    r.max_us = static_cast<double>(hist->max()) / 1000.0;
    r.work_p50_us = static_cast<double>(work->quantile(0.50)) / 1000.0;
    r.work_p99_us = static_cast<double>(work->quantile(0.99)) / 1000.0;
    return r;
}

void print_jitter(const char* label, const JitterResult& r) {
    std::printf("  %-20s 唤醒延迟 P50=%7.1f P99.9=%8.1f us | 控制线程固定工作量 P50=%6.1f P99=%6.1f us\n",
                label, r.p50_us, r.p999_us, r.work_p50_us, r.work_p99_us);
}

}  // namespace

int main(int argc, char** argv) {
    int storm_threads = argc > 1 ? std::atoi(argv[1]) : 4;
    int seconds = argc > 2 ? std::atoi(argv[2]) : 3;
    int work_kib = argc > 3 ? std::atoi(argv[3]) : 64;  // 工作集大小，默认 64 KiB（常驻 L1，不拖垮 1kHz）
    if (storm_threads < 0) storm_threads = 0;
    if (seconds <= 0) seconds = 3;

    std::printf("det-embodied-rt UMA 带宽争抢实测（本机真实数据，非 Orin）\n");
    std::printf("架构：CPU 与 GPU 共享同一块 LPDDR，带宽是全机共享资源\n\n");

    // 每线程 64 MiB，远大于 LLC，保证真的落到内存而不是缓存
    const std::size_t elems = (64U << 20) / sizeof(float);
    std::vector<float> src(elems, 1.0F);
    std::vector<float> dst(elems, 0.0F);
    warm_pages(src, dst);

    // ---- 1) 单线程带宽 ----
    std::printf("[带宽] 单线程 STREAM（64 MiB 缓冲，read+write）\n");
    {
        std::atomic<bool> run{true};
        std::uint64_t bytes = 0;
        const std::uint64_t t0 = now_ns();
        std::thread t([&] {
            const auto stop_at = Clock::now() + std::chrono::seconds(seconds);
            while (Clock::now() < stop_at) {
                std::memcpy(dst.data(), src.data(), elems * sizeof(float));
                bytes += static_cast<std::uint64_t>(elems) * sizeof(float) * 2;  // 读 + 写
            }
            run.store(false);
        });
        t.join();
        const std::uint64_t t1 = now_ns();
        const double gbs = static_cast<double>(bytes) / (static_cast<double>(t1 - t0) / 1e9) / 1e9;
        std::printf("  1 线程  %.1f GB/s\n", gbs);
    }

    // ---- 2) 多线程饱和带宽 ----
    std::printf("\n[带宽] 并发线程（各自 64 MiB，测全机饱和带宽）\n");
    double saturated_gbs = 0.0;
    if (storm_threads > 0) {
        std::atomic<bool> run{true};
        std::vector<std::uint64_t> bytes(static_cast<std::size_t>(storm_threads), 0);
        std::vector<std::thread> workers;
        std::vector<std::vector<float>> srcs(static_cast<std::size_t>(storm_threads), src);
        std::vector<std::vector<float>> dsts(static_cast<std::size_t>(storm_threads), dst);
        for (int i = 0; i < storm_threads; ++i) {
            warm_pages(srcs[static_cast<std::size_t>(i)], dsts[static_cast<std::size_t>(i)]);
        }
        const std::uint64_t t0 = now_ns();
        for (int i = 0; i < storm_threads; ++i) {
            workers.emplace_back([&, i] { bytes[static_cast<std::size_t>(i)] = storm_loop(srcs[static_cast<std::size_t>(i)], dsts[static_cast<std::size_t>(i)], run); });
        }
        std::this_thread::sleep_for(std::chrono::seconds(seconds));
        run.store(false);
        for (auto& w : workers) w.join();
        const std::uint64_t t1 = now_ns();
        std::uint64_t total = 0;
        for (auto b : bytes) total += b;
        saturated_gbs = static_cast<double>(total) / (static_cast<double>(t1 - t0) / 1e9) / 1e9;
        std::printf("  %d 线程  %.1f GB/s（合计，每线程 %.1f GB/s）\n", storm_threads, saturated_gbs,
                    saturated_gbs / storm_threads);
    }

    // ---- 3) 控制环抖动：空载 vs 带宽挤压 ----
    std::this_thread::sleep_for(std::chrono::milliseconds(500));  // 让上一段风暴彻底收尾
    const std::size_t work_elems = static_cast<std::size_t>(work_kib) * 1024 / sizeof(double);
    init_workload(work_elems);
    std::printf("\n[尾延迟] 1kHz 控制线程（工作集 %d KiB）\n", work_kib);
#if defined(__linux__)
    std::printf("  注意：这是普通 Linux 进程（非 PREEMPT_RT、未钉频）的唤醒偏差，受调度器与\n"
                "  DVFS 影响，只作参考；干净对照需要隔离负载并把频率钉在 performance。\n");
#else
    std::printf("  注意：macOS 的唤醒抖动受调度器噪声主导，同一台机器重复跑能差一个量级；\n"
                "  这一节只作参考，可复现的结论要看 Linux + PREEMPT_RT 上的数据。\n");
#endif
    const JitterResult idle = measure_control_loop(seconds, work_elems, 4);
    print_jitter("空载", idle);

    JitterResult loaded{};
    if (storm_threads > 0) {
        std::atomic<bool> run{true};
        std::vector<std::vector<float>> srcs(static_cast<std::size_t>(storm_threads), src);
        std::vector<std::vector<float>> dsts(static_cast<std::size_t>(storm_threads), dst);
        std::vector<std::thread> workers;
        for (int i = 0; i < storm_threads; ++i) {
            workers.emplace_back([&, i] { (void)storm_loop(srcs[static_cast<std::size_t>(i)], dsts[static_cast<std::size_t>(i)], run); });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));  // 让风暴先跑热
        loaded = measure_control_loop(seconds, work_elems, 4);
        run.store(false);
        for (auto& w : workers) w.join();
        print_jitter(std::string(storm_threads == 0 ? "" : std::to_string(storm_threads) + " 线程带宽风暴").c_str(), loaded);
    }

    // ---- 4) Roofline 定界：用实测带宽算"这段搬运理论上该多快" ----
    std::printf("\n[Roofline] 用实测饱和带宽做定界\n");
    det_rt::MachineProfile machine{};
    machine.peak_gbs = saturated_gbs > 0.0 ? saturated_gbs : 0.0;
    machine.peak_gflops = 0.0;  // 本机没有可信的算力峰值输入，只做带宽侧定界
    if (machine.peak_gbs > 0.0) {
        det_rt::OpProfile op{};
        op.bytes = static_cast<std::uint64_t>(elems) * sizeof(float) * 2;  // 一次 memcpy 的读+写
        op.seconds = static_cast<double>(op.bytes) / (machine.peak_gbs * 1e9);
        std::printf("  以 %.1f GB/s 为上限：搬运 %.1f MiB 的理论下限 = %.3f ms\n", machine.peak_gbs,
                    static_cast<double>(op.bytes) / (1024.0 * 1024.0), op.seconds * 1e3);
    }

    // ---- 5) 用实测带宽当传输成本，跑一次计算图分区 ----
    std::printf("\n[图分区] 把实测饱和带宽当成段间搬运成本\n");
    {
        // 7 个算子的玩具图：VLM 前缀(算力密集) → 投影 → 动作头(带宽密集)
        const std::vector<det_rt::OpNode> ops = {
            {0, true, 120.0, 12.0, 256ULL << 20},   // 视觉塔：GPU 快 10x
            {1, true, 90.0, 9.0, 256ULL << 20},
            {2, false, 15.0, 0.0, 0},               // 只有 CPU 实现
            {3, true, 60.0, 25.0, 64ULL << 20},     // 带宽受限，GPU 优势小
            {4, true, 60.0, 24.0, 64ULL << 20},
            {5, true, 60.0, 23.0, 64ULL << 20},
            {6, false, 8.0, 0.0, 0},
        };
        const std::vector<std::uint64_t> edges = {2ULL << 20, 1ULL << 20, 8ULL << 20,
                                                  1ULL << 20, 1ULL << 20, 1ULL << 20};
        det_rt::PartitionConfig cfg{};
        cfg.transfer_gbs = saturated_gbs > 0.0 ? saturated_gbs : 50.0;
        cfg.launch_overhead_us = 5.0;
        cfg.accel_mem_budget = 1ULL << 30;
        const auto plan = det_rt::partition(ops, edges, cfg);
        if (plan.valid) {
            std::printf("  传输带宽取 %.1f GB/s，段数=%zu，加速器算子=%zu，CPU 算子=%zu\n",
                        cfg.transfer_gbs, plan.segments.size(), plan.accel_ops, plan.cpu_ops);
            for (const auto& seg : plan.segments) {
                std::printf("    段 [%zu..%zu] %-5s  %zu 个算子  %.1f us\n", seg.begin, seg.end,
                            det_rt::backend_name(seg.backend), seg.ops(), seg.time_us);
            }
            std::printf("  估计总耗时 %.1f us（全 CPU 基准 %.1f us）\n", plan.total_us,
                        [&] {
                            double t = 0.0;
                            for (const auto& o : ops) t += o.cpu_us;
                            return t;
                        }());
        } else {
            std::printf("  分区无解（检查边数与算子数是否匹配）\n");
        }
    }

    // ---- 6) 结论 ----
    const double work_ratio = idle.work_p50_us > 0.0 ? loaded.work_p50_us / idle.work_p50_us : 0.0;
    if (idle.work_p50_us > kPeriodS * 1e6) {
        std::printf("\n[警告] 控制线程单拍工作量 %.1f us 已超过 1kHz 周期，节拍本身撑不住；\n"
                    "       这一轮的延迟数字无意义，把工作集调小（第 3 个参数，单位 KiB）。\n",
                    idle.work_p50_us);
    }
    std::printf("\n[结论]\n");
    std::printf("  控制线程固定工作量（%d KiB 工作集）：空载 %.1f us -> 挤压 %.1f us（%.2fx）\n",
                work_kib, idle.work_p50_us, loaded.work_p50_us, work_ratio);
#if defined(__linux__)
    std::printf("  唤醒延迟 P99.9：空载 %.1f us -> 挤压 %.1f us（普通 Linux 调度噪声，仅供参考）\n",
                idle.p999_us, loaded.p999_us);
#else
    std::printf("  唤醒延迟 P99.9：空载 %.1f us -> 挤压 %.1f us（macOS 噪声大，仅供参考）\n",
                idle.p999_us, loaded.p999_us);
#endif
    if (work_ratio > 1.05) {
        std::printf("  => 工作集被挤出缓存 + 总线饱和，控制线程自己的计算慢了 %.0f%%。\n"
                    "     这是纯 CPU 侧就能看到的争抢效应，不需要 GPU 也能复现。\n",
                    (work_ratio - 1.0) * 100.0);
    } else if (work_ratio < 0.95) {
#if defined(__linux__)
        std::printf("  => 挤压下反而更快（%.0f%%）：这台机器在被压满时升频，DVFS 的收益盖过了\n"
                    "     带宽争抢的损失。这一节在普通 Linux 进程里也隔离不出纯粹争抢效应，\n"
                    "     干净对照需要钉住频率并在隔离环境复跑。\n",
                    (1.0 - work_ratio) * 100.0);
#else
        std::printf("  => 挤压下反而更快（%.0f%%）：这台机器在被压满时升频，DVFS 的收益盖过了\n"
                    "     带宽争抢的损失。所以这一节在 macOS 上无法隔离出纯粹的争抢效应，\n"
                    "     想拿到干净的对照数据必须上 Linux 并把频率钉死（cpupower frequency-set -g performance）。\n",
                    (1.0 - work_ratio) * 100.0);
#endif
    } else {
        std::printf("  => 计算耗时基本不变（%.0f KiB 工作集没被挤出）。\n", static_cast<double>(work_kib));
    }
    return 0;
}
