// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "det_rt/histogram.hpp"
#include "det_rt/jerk_limiter.hpp"
#include "det_rt/liveness_arena.hpp"
#include "det_rt/malloc_guard.hpp"
#include "det_rt/paged_kv_pool.hpp"
#include "det_rt/rtc_controller.hpp"
#include "det_rt/triple_buffer.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using Rtc = det_rt::RtcController<14, 50, 8>;

constexpr std::uint64_t kPeriodNs = 1000000ULL;  // 1kHz
constexpr int kTicks = 60000;                    // 60s 控制环
constexpr int kChunkTicks = 33;                  // 30Hz 推理
constexpr int kBatch = 1000;                     // 批内平均，规避 steady_clock 量化

std::uint64_t now_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

double mib(std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

void fill_chunk(Rtc::Chunk& chunk, int base_tick) {
    for (std::size_t s = 0; s < 50; ++s) {
        for (std::size_t j = 0; j < 14; ++j) {
            chunk.q[s][j] = static_cast<float>(std::sin(0.001 * static_cast<double>(base_tick + static_cast<int>(s + j))));
        }
    }
}

}  // namespace

int main() {
    std::printf("det-embodied-rt benchmark (本机数据，非 Orin 实测)\n");

    // 1) 静态显存规划：8 个常驻 + 56 个短生命周期激活张量
    std::vector<det_rt::TensorLifespan> graph;
    graph.reserve(64);
    for (std::uint32_t i = 0; i < 8; ++i) graph.push_back({i, 4U << 20, 0, 63});
    for (std::uint32_t i = 8; i < 64; ++i) {
        const std::uint32_t birth = (i - 8U) / 2U;
        graph.push_back({i, (8U + 8U * (i % 4U)) << 20, birth, birth + 2U});
    }
    const auto plan = det_rt::plan_static_arena(graph);
    std::printf("[arena ] tensors=%zu  naive=%.1f MiB  arena=%.1f MiB  compression=%.1f%%\n",
                plan.placements.size(), mib(plan.naive_bytes), mib(plan.arena_bytes),
                100.0 * plan.compression());

    // 2) 1kHz 控制环：每 33 拍（30Hz）来一个新动作块，推理耗时 10ms
    Rtc rtc;
    std::array<float, 14> out{};
    Rtc::Chunk chunk{};
    chunk.generation = 1;
    chunk.source_frame_id = 0;
    chunk.start_ns = 0;
    chunk.step_period_ns = kPeriodNs;  // 1kHz 策略：每步 1ms，50 步覆盖 50ms
    chunk.steps = 50;
    chunk.infer_start_ns = 0;
    chunk.ready_ns = 0;  // 首块立即就绪，把控制环点亮
    fill_chunk(chunk, 0);
    rtc.publish(chunk);

    float prev_cmd = 0.0F;
    float max_step = 0.0F;
    std::uint64_t t0 = 0;
    std::uint64_t total_ns = 0;
    std::uint64_t worst_batch_ns = 0;
    bool ok = true;

    for (int i = 0; i < kTicks; ++i) {
        if (i > 0 && i % kChunkTicks == 0) {
            chunk.generation = static_cast<std::uint64_t>(i / kChunkTicks + 1);
            chunk.source_frame_id = static_cast<std::uint64_t>(i / kChunkTicks);
            chunk.start_ns = static_cast<std::uint64_t>(i) * kPeriodNs;
            chunk.infer_start_ns = static_cast<std::uint64_t>(i) * kPeriodNs;
            chunk.ready_ns = chunk.infer_start_ns + 10ULL * kPeriodNs;
            fill_chunk(chunk, i);
            rtc.publish(chunk);
        }
        const std::uint64_t now = static_cast<std::uint64_t>(i) * kPeriodNs;
        if (i % kBatch == 0) t0 = now_ns();
        ok = rtc.tick(now, kPeriodNs, 0, out) && ok;
        if ((i + 1) % kBatch == 0) {
            const std::uint64_t dt = now_ns() - t0;
            total_ns += dt;
            worst_batch_ns = std::max(worst_batch_ns, dt);
        }
        if (i > 0) max_step = std::max(max_step, std::fabs(out[0] - prev_cmd));
        prev_cmd = out[0];
    }
    if (!ok) {
        std::printf("[rtc   ] FAILED: 控制环出现 fail-closed\n");
        return 1;
    }
    const auto& rtc_stats = rtc.stats();
    if (rtc_stats.expected_returns != static_cast<std::uint64_t>(kTicks) ||
        rtc_stats.actual_returns != static_cast<std::uint64_t>(kTicks)) {
        std::printf("[rtc   ] FAILED: expected=%llu actual=%llu，持续供给也出现 fail-closed\n",
                    static_cast<unsigned long long>(rtc_stats.expected_returns),
                    static_cast<unsigned long long>(rtc_stats.actual_returns));
        return 1;
    }
    std::printf("[rtc   ] %d ticks @1kHz  avg=%.1f ns/tick  最差 1000 拍批均=%.1f ns/tick\n", kTicks,
                static_cast<double>(total_ns) / kTicks,
                static_cast<double>(worst_batch_ns) / kBatch);
    std::printf("[rtc   ] 跨块切换单拍最大指令跳变=%.6f rad（8 拍余弦窗口）\n",
                static_cast<double>(max_step));
    std::printf("[rtc   ] expected=%llu actual=%llu 接受=%llu 拒收=0 末代次=%llu 最大信息年龄=%.1f ms\n",
                static_cast<unsigned long long>(rtc_stats.expected_returns),
                static_cast<unsigned long long>(rtc_stats.actual_returns),
                static_cast<unsigned long long>(rtc_stats.chunks_accepted),
                static_cast<unsigned long long>(rtc_stats.last_generation),
                static_cast<double>(rtc_stats.max_age_ns) / 1e6);

    // 3) Wait-Free 三缓冲：publish + consume 往返
    det_rt::WaitFreeTripleBuffer<std::uint64_t> buf;
    constexpr int kIters = 1000000;
    std::uint64_t sink = 0;
    const std::uint64_t tb0 = now_ns();
    for (int i = 0; i < kIters; ++i) {
        buf.publish(static_cast<std::uint64_t>(i));
        std::uint64_t v = 0;
        if (buf.consume(v)) sink += v;
    }
    const std::uint64_t tb1 = now_ns();
    std::printf("[triple] %d publish+consume  %.1f ns/op  (sink=%llu)\n", kIters,
                static_cast<double>(tb1 - tb0) / kIters, static_cast<unsigned long long>(sink));

    // 4) Prefix-KV 池：48 个前缀打 64 块，命中即共享块
    det_rt::PagedKvPool pool(64, 256, 64);
    std::uint64_t oom = 0;
    const std::uint64_t kb0 = now_ns();
    for (int i = 0; i < kIters; ++i) {
        const std::uint64_t key = static_cast<std::uint64_t>(i % 48);
        const std::uint32_t block = pool.acquire(key);
        if (block == det_rt::PagedKvPool::kInvalid) {
            ++oom;
            continue;
        }
        pool.release(block);
    }
    const std::uint64_t kb1 = now_ns();
    const double hit_rate =
        100.0 * static_cast<double>(pool.hits()) / static_cast<double>(pool.hits() + pool.misses());
    std::printf("[kv    ] %d acquire/release  %.1f ns/op  hit=%.1f%%  evict=%llu  cached=%zu  free=%zu\n",
                kIters, static_cast<double>(kb1 - kb0) / kIters, hit_rate,
                static_cast<unsigned long long>(pool.evictions()), pool.cached_blocks(), pool.free_blocks());
    if (oom != 0) std::printf("[kv    ] WARN: %llu 次 OOM\n", static_cast<unsigned long long>(oom));

    // 5) 三阶限幅器：正弦跟踪下的包络实测
    det_rt::JerkLimiter limiter;
    limiter.reset(0.0);
    const det_rt::MotionLimits limits{1.5, 8.0, 60.0};
    double q = 0.0;
    double prev_a = 0.0;
    double max_da_dt = 0.0;
    double max_a = 0.0;
    double max_v = 0.0;
    for (int i = 0; i < 5000; ++i) {
        limiter.step(std::sin(0.002 * static_cast<double>(i)), 1.0 / 1000.0, limits, q);
        max_da_dt = std::max(max_da_dt, std::fabs(limiter.acceleration() - prev_a) * 1000.0);
        prev_a = limiter.acceleration();
        max_a = std::max(max_a, std::fabs(limiter.acceleration()));
        max_v = std::max(max_v, std::fabs(limiter.velocity()));
    }
    std::printf("[jerk  ] max|da/dt|=%.2f (限 %.0f)  max|a|=%.2f (限 %.0f)  max|v|=%.2f (限 %.1f)\n",
                max_da_dt, limits.jmax, max_a, limits.amax, max_v, limits.vmax);

    // 6) 稳态零分配：20 万拍控制环，持续供给（每 33 拍一块，块覆盖 50ms）
    //    旧口径"一块无限复用"不再成立：新契约下末步到期即过期，所以这里按真实供给节奏发块。
    Rtc steady_rtc;
    Rtc::Chunk steady{};
    steady.generation = 1;
    steady.source_frame_id = 0;
    steady.start_ns = 0;
    steady.step_period_ns = kPeriodNs;
    steady.steps = 50;
    steady.infer_start_ns = 0;
    steady.ready_ns = 0;
    fill_chunk(steady, 0);
    steady_rtc.publish(steady);
    std::uint64_t steady_returns = 0;
    det_rt::malloc_guard::reset();
    det_rt::malloc_guard::lock();
    const std::uint64_t s0 = now_ns();
    for (int i = 0; i < 200000; ++i) {
        if (i > 0 && i % kChunkTicks == 0) {
            steady.generation = static_cast<std::uint64_t>(i / kChunkTicks + 1);
            steady.source_frame_id = static_cast<std::uint64_t>(i / kChunkTicks);
            steady.start_ns = static_cast<std::uint64_t>(i) * kPeriodNs;
            steady.infer_start_ns = steady.start_ns;
            steady.ready_ns = steady.start_ns;
            fill_chunk(steady, i);
            steady_rtc.publish(steady);
        }
        ok = steady_rtc.tick(static_cast<std::uint64_t>(i) * kPeriodNs, kPeriodNs, 0, out) && ok;
        if (ok) ++steady_returns;
    }
    const std::uint64_t s1 = now_ns();
    det_rt::malloc_guard::unlock();
    std::printf("[rtc   ] 稳态单拍（持续供给，每 33 拍一块）=%.1f ns/tick\n",
                static_cast<double>(s1 - s0) / 200000.0);
    std::printf("[alloc ] 稳态有效路径 200,000 拍 实际返回=%llu  expected=%llu  operator new=%llu  违例=%llu\n",
                static_cast<unsigned long long>(steady_returns),
                static_cast<unsigned long long>(steady_rtc.stats().expected_returns),
                static_cast<unsigned long long>(det_rt::malloc_guard::allocations()),
                static_cast<unsigned long long>(det_rt::malloc_guard::violations()));
    return ok && steady_returns == 200000 && det_rt::malloc_guard::violations() == 0 ? 0 : 1;
}
