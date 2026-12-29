// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#include "det_rt/histogram.hpp"
#include "det_rt/jerk_limiter.hpp"
#include "det_rt/liveness_arena.hpp"
#include "det_rt/malloc_guard.hpp"
#include "det_rt/paged_kv_pool.hpp"
#include "det_rt/ab_test.hpp"
#include "det_rt/admission.hpp"
#include "det_rt/batching.hpp"
#include "det_rt/action_codec.hpp"
#include "det_rt/calibrate.hpp"
#include "det_rt/engine_cache.hpp"
#include "det_rt/parity.hpp"
#include "det_rt/pipeline.hpp"
#include "det_rt/ring_buffer.hpp"
#include "det_rt/transfer_model.hpp"
#include "det_rt/graph_partition.hpp"
#include "det_rt/latency_budget.hpp"
#include "det_rt/replay_verify.hpp"
#include "det_rt/sha256.hpp"
#include "det_rt/placement.hpp"
#include "det_rt/roofline.hpp"
#include "det_rt/rtc_controller.hpp"
#include "det_rt/safety_fsm.hpp"
#include "det_rt/sm_partition.hpp"
#include "det_rt/triple_buffer.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("[FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                    \
        }                                                                    \
    } while (false)

#define CHECK_NEAR(a, b, tol) \
    CHECK(std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= static_cast<double>(tol))

constexpr std::uint64_t kPeriodNs = 1000000ULL;  // 1kHz
constexpr std::uint64_t kStep50HzNs = 20 * kPeriodNs;  // 50Hz 策略：每个动作步 20ms
constexpr std::uint64_t kSupplyMs = 920;  // 1s 覆盖 - 80ms 推理：持续供给的最小请求间隔

using Rtc = det_rt::RtcController<14, 50, 8>;

// 50Hz 策略、50 步/块（覆盖 1s）、给定延迟的动作块。
// 第 s 步在关节 0 上的值就是 s，方便直接从输出核对"应用的是哪一步"。
Rtc::Chunk make_50hz_chunk(std::uint64_t generation, std::uint64_t start_ns, std::uint64_t latency_ns,
                           std::size_t steps = 50) {
    Rtc::Chunk c{};
    c.generation = generation;
    c.source_frame_id = generation == 0 ? 0 : generation - 1;
    c.start_ns = start_ns;
    c.step_period_ns = kStep50HzNs;
    c.infer_start_ns = start_ns;
    c.ready_ns = start_ns + latency_ns;
    c.steps = steps;
    for (std::size_t s = 0; s < 50; ++s) {
        for (std::size_t j = 0; j < 14; ++j) {
            c.q[s][j] = static_cast<float>(s) + 0.01F * static_cast<float>(j);
        }
    }
    return c;
}

struct ChunkPlan {
    std::uint64_t start_ns;
    std::uint64_t latency_ns;
    std::size_t steps;
};

struct TimelineRun {
    Rtc::Stats stats{};
    std::uint64_t transition_age[4]{0, 0, 0, 0};  // 前四次"应用步切换"时的信息年龄
    std::size_t transitions{0};
};

// 确定性时间线：伺服 1kHz，块只在 ready 时才交到控制器；t=0 起跑 ticks 个伺服拍。
TimelineRun run_timeline(const std::vector<ChunkPlan>& plans, std::uint64_t ticks) {
    TimelineRun run;
    Rtc rtc;
    std::array<float, 14> out{};
    std::size_t next = 0;
    std::size_t last_step = 0;
    std::uint64_t last_gen = 0;
    bool have_applied = false;

    for (std::uint64_t t = 0; t < ticks; ++t) {
        const std::uint64_t now = t * kPeriodNs;
        while (next < plans.size() && plans[next].start_ns + plans[next].latency_ns <= now) {
            rtc.publish(make_50hz_chunk(next + 1, plans[next].start_ns, plans[next].latency_ns,
                                        plans[next].steps));
            ++next;
        }
        const bool ok = rtc.tick(now, kPeriodNs, 0, out);
        const auto& st = rtc.stats();
        if (ok && (!have_applied || st.last_step != last_step || st.last_generation != last_gen)) {
            if (run.transitions < 4) {
                run.transition_age[run.transitions] =
                    now - plans[st.last_generation - 1].start_ns;
            }
            ++run.transitions;
            last_step = st.last_step;
            last_gen = st.last_generation;
            have_applied = true;
        }
    }
    run.stats = rtc.stats();
    return run;
}

void test_arena() {
    const std::vector<det_rt::TensorLifespan> graph = {
        {1, 16U << 20, 0, 9},   {2, 24U << 20, 1, 2}, {3, 24U << 20, 3, 4}, {4, 24U << 20, 5, 6},
        {5, 24U << 20, 7, 8},   {6, 12U << 20, 2, 3}, {7, 12U << 20, 4, 5}, {8, 12U << 20, 6, 7},
    };
    const auto plan = det_rt::plan_static_arena(graph);

    CHECK(plan.placements.size() == graph.size());
    CHECK(plan.arena_bytes < plan.naive_bytes);
    CHECK(plan.compression() > 0.50);  // 生命周期错开的激活张量必须真的被复用

    for (const auto& p : plan.placements) {
        CHECK(p.offset % 256U == 0U);
        CHECK(p.offset + p.bytes <= plan.arena_bytes);
    }
    for (std::size_t i = 0; i < plan.placements.size(); ++i) {
        for (std::size_t j = i + 1; j < plan.placements.size(); ++j) {
            const auto& a = plan.placements[i];
            const auto& b = plan.placements[j];
            const bool time_overlap = det_rt::lifetimes_overlap(
                {a.id, a.bytes, a.birth_step, a.death_step}, {b.id, b.bytes, b.birth_step, b.death_step});
            const bool mem_overlap = std::max(a.offset, b.offset) < std::min(a.offset + a.bytes, b.offset + b.bytes);
            CHECK(!(time_overlap && mem_overlap));
        }
    }
    // 非 2 的幂对齐直接拒绝，不做静默降级
    CHECK(det_rt::plan_static_arena(graph, 100).placements.empty());
}

void test_bump_allocator() {
    det_rt::StaticBumpAllocator arena(1024);
    void* p = arena.allocate(256);
    CHECK(p != nullptr);
    CHECK(reinterpret_cast<std::uintptr_t>(p) % 256U == 0U);
    CHECK(arena.high_water_mark() == 256);
    arena.lock();
    CHECK(arena.locked());
    CHECK(arena.allocate(64) == nullptr);
    CHECK(arena.violations() == 1);
}

void test_triple_buffer_semantics() {
    det_rt::WaitFreeTripleBuffer<std::uint64_t> buf;
    std::uint64_t v = 0;
    CHECK(!buf.consume(v));  // 未写过：读端拿不到脏数据
    buf.publish(41);
    CHECK(buf.consume(v) && v == 41);
    buf.publish(42);
    buf.publish(43);  // 中间值允许被覆盖
    CHECK(buf.consume(v) && v == 43);
    CHECK(!buf.consume(v));
}

void test_triple_buffer_stress() {
    det_rt::WaitFreeTripleBuffer<std::uint64_t> buf;
    constexpr std::uint64_t kCount = 200000;
    std::atomic<bool> writer_done{false};

    std::thread writer([&] {
        for (std::uint64_t i = 1; i <= kCount; ++i) buf.publish(i);
        writer_done.store(true, std::memory_order_release);
    });

    bool monotonic = true;
    std::uint64_t last = 0;
    std::uint64_t seen = 0;
    std::uint64_t v = 0;
    while (!writer_done.load(std::memory_order_acquire)) {
        if (buf.consume(v)) {
            if (v < last) monotonic = false;
            last = v;
            ++seen;
        }
    }
    writer.join();
    while (buf.consume(v)) {
        if (v < last) monotonic = false;
        last = v;
        ++seen;
    }

    CHECK(monotonic);           // 不允许撕裂读：读到的值必须单调
    CHECK(seen > 0);
    CHECK(last == kCount);      // 最后一次消费必须是最新值
}

void test_jerk_limiter() {
    det_rt::JerkLimiter limiter;
    limiter.reset(0.0);
    const det_rt::MotionLimits limits{1.0, 5.0, 50.0};
    const double dt = 1.0 / 1000.0;

    double out = 0.0;
    double prev_a = 0.0;
    double max_da = 0.0;
    double max_a = 0.0;
    double max_v = 0.0;
    bool ok = true;
    for (int i = 0; i < 3000; ++i) {
        ok = limiter.step(1.0, dt, limits, out) && ok;
        max_da = std::max(max_da, std::fabs(limiter.acceleration() - prev_a));
        prev_a = limiter.acceleration();
        max_a = std::max(max_a, std::fabs(limiter.acceleration()));
        max_v = std::max(max_v, std::fabs(limiter.velocity()));
    }
    CHECK(ok);
    CHECK(max_da <= limits.jmax * dt + 1e-9);  // 加加速度包络
    CHECK(max_a <= limits.amax + 1e-9);        // 加速度包络
    CHECK(max_v <= limits.vmax + 1e-9);        // 速度包络
    CHECK_NEAR(out, 1.0, 0.01);                // 3 秒内收敛

    const double before = limiter.position();
    double ignored = 0.0;
    CHECK(!limiter.step(std::nan(""), dt, limits, ignored));  // 非法输入 fail-closed
    CHECK_NEAR(limiter.position(), before, 1e-12);
}

void test_rtc_controller() {
    Rtc rtc;
    std::array<float, 14> out{};

    Rtc::Chunk a{};
    a.generation = 1;
    a.start_ns = 0;
    a.step_period_ns = kPeriodNs;  // 1kHz 策略、50 步覆盖 50ms
    a.infer_start_ns = 0;
    a.ready_ns = 10 * kPeriodNs;  // 推理耗时 10ms
    for (std::size_t i = 0; i < 50; ++i) a.q[i][0] = static_cast<float>(i);
    rtc.publish(a);

    CHECK(rtc.tick(a.ready_ns, kPeriodNs, 50 * kPeriodNs, out));
    CHECK_NEAR(out[0], 10.0, 1e-6);  // 按实际应用时刻选步：从第 10 步起，而不是第 0 步
    CHECK(rtc.cursor() == 10);
    CHECK(rtc.stats().chunks_accepted == 1);

    Rtc::Chunk b{};
    b.generation = 2;
    b.start_ns = a.ready_ns;
    b.step_period_ns = kPeriodNs;
    b.infer_start_ns = a.ready_ns;
    b.ready_ns = a.ready_ns + 10 * kPeriodNs;
    for (auto& row : b.q) row.fill(100.0f);
    rtc.publish(b);

    std::array<float, 14> prev = out;
    float max_delta = 0.0F;
    bool ok = true;
    for (int k = 0; k < 40; ++k) {
        const std::uint64_t now = b.ready_ns + static_cast<std::uint64_t>(k) * kPeriodNs;
        ok = rtc.tick(now, kPeriodNs, 50 * kPeriodNs, out) && ok;
        max_delta = std::max(max_delta, std::fabs(out[0] - prev[0]));
        prev = out;
    }
    CHECK(ok);
    CHECK_NEAR(out[0], 100.0, 1e-3);
    CHECK(max_delta < 20.0F);  // 90 的跳变被 8 拍余弦窗口摊开

    std::array<float, 14> stale{};
    stale.fill(-7.0F);
    CHECK(!rtc.tick(b.ready_ns + 51 * kPeriodNs, kPeriodNs, 50 * kPeriodNs,
                    stale));  // 有效期结束 / 超时 fail-closed，且不写 out
    CHECK_NEAR(stale[0], -7.0F, 0.0);
    CHECK(rtc.stats().chunks_rejected_late == 0);
    CHECK(rtc.stats().ticks_expired == 1);

    // set_blend_ticks(0)：关闭块间余弦过渡，新块首拍直接采用新块指令（跳变不被摊开）。
    Rtc direct;
    direct.set_blend_ticks(0);
    Rtc::Chunk d1{};
    d1.generation = 1;
    d1.step_period_ns = kPeriodNs;
    d1.ready_ns = 0;
    d1.steps = 50;
    for (auto& row : d1.q) row.fill(1.0F);
    direct.publish(d1);
    CHECK(direct.tick(0, kPeriodNs, 0, out));
    CHECK_NEAR(out[0], 1.0, 1e-6);
    Rtc::Chunk d2{};
    d2.generation = 2;
    d2.start_ns = 50 * kPeriodNs;
    d2.step_period_ns = kPeriodNs;
    d2.infer_start_ns = 0;
    d2.ready_ns = 50 * kPeriodNs;
    d2.steps = 50;
    for (auto& row : d2.q) row.fill(9.0F);
    direct.publish(d2);
    CHECK(direct.tick(50 * kPeriodNs, kPeriodNs, 0, out));
    CHECK_NEAR(out[0], 9.0, 1e-6);  // 无混合：直接跳到第二代指令

    // 对照：默认 BlendTicks=8 时同一块边界首拍仍在混合中（不等于 9）。
    Rtc blended;
    blended.publish(d1);
    CHECK(blended.tick(0, kPeriodNs, 0, out));
    blended.publish(d2);
    CHECK(blended.tick(50 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(out[0] < 9.0F);
}

// MD §04 的 50Hz 例子：策略 50Hz（步长 20ms）、50 步/块（覆盖 1s）、伺服 1ms、
// 观测@0ms、推理 80ms。验证：80ms 从第 4 步开始；80/100/120/140 四步平均年龄 110ms；
// 末步覆盖 980–1000ms；1000ms 过期 fail-closed；默认不保持末项；显式 hold 才可延长。
void test_time_contract_50hz() {
    Rtc rtc;
    std::array<float, 14> out{};
    out.fill(-1.0F);
    rtc.publish(make_50hz_chunk(1, 0, 80 * kPeriodNs));

    // 0–79ms：块在途，尚未就绪 → fail-closed，out 不被写
    bool early_ok = false;
    for (int t = 0; t < 80; ++t) {
        early_ok = rtc.tick(static_cast<std::uint64_t>(t) * kPeriodNs, kPeriodNs, 0, out) || early_ok;
    }
    CHECK(!early_ok);
    CHECK(rtc.stats().ticks_not_ready == 80);
    CHECK(rtc.stats().actual_returns == 0);
    CHECK_NEAR(out[0], -1.0F, 0.0);

    // 80ms：从第 4 步开始（丢掉已过期的 0–3 步），不是丢整块，也不是从第 0 步重放
    CHECK(rtc.tick(80 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(rtc.cursor() == 4);
    CHECK(rtc.stats().last_step == 4);
    CHECK_NEAR(out[0], 4.0, 1e-6);
    CHECK(rtc.stats().first_age_ns == 80 * kPeriodNs);
    CHECK(rtc.stats().chunks_accepted == 1);

    // 四步：80/100/120/140ms 依次应用第 4/5/6/7 步 → 年龄 80/100/120/140，均值 110ms
    std::uint64_t ages[4] = {80 * kPeriodNs, 0, 0, 0};
    std::size_t transitions = 1;
    bool ok = true;
    for (std::uint64_t t_ms = 81; t_ms <= 140; ++t_ms) {
        ok = rtc.tick(t_ms * kPeriodNs, kPeriodNs, 0, out) && ok;
        const std::size_t expect_step = 4 + (t_ms >= 80 ? (t_ms - 80) / 20 : 0);
        CHECK(rtc.stats().last_step == expect_step);
        if (t_ms == 100 || t_ms == 120 || t_ms == 140) {
            CHECK_NEAR(out[0], static_cast<float>(expect_step), 1e-5);
            ages[transitions++] = t_ms * kPeriodNs;
        }
    }
    CHECK(ok);
    CHECK(transitions == 4);
    CHECK(ages[0] == 80 * kPeriodNs);
    CHECK(ages[1] == 100 * kPeriodNs);
    CHECK(ages[2] == 120 * kPeriodNs);
    CHECK(ages[3] == 140 * kPeriodNs);
    CHECK((ages[0] + ages[1] + ages[2] + ages[3]) / 4 == 110 * kPeriodNs);

    // 141–999ms：一直用到第 49 步（980–1000ms），信息年龄最大到 999ms
    bool all_ok = true;
    for (std::uint64_t t_ms = 141; t_ms <= 999; ++t_ms) {
        all_ok = rtc.tick(t_ms * kPeriodNs, kPeriodNs, 0, out) && all_ok;
        if (t_ms == 979) CHECK(rtc.stats().last_step == 48);
        if (t_ms == 980) {
            CHECK(rtc.stats().last_step == 49);
            CHECK_NEAR(out[0], 49.0, 1e-5);
        }
        if (t_ms == 999) {
            CHECK(rtc.stats().last_step == 49);
            CHECK(rtc.cursor() == 49);
        }
    }
    CHECK(all_ok);
    CHECK(rtc.stats().max_age_ns == 999 * kPeriodNs);
    CHECK(rtc.stats().expected_returns == 1000);  // 0–999ms 共 1000 拍
    CHECK(rtc.stats().actual_returns == 920);     // 80–999ms 共 920 拍
    CHECK(rtc.stats().steps_applied == 46);       // 第 4..49 步
    CHECK(rtc.stats().held_ticks == 0);

    // 1000ms：有效期终点（[980,1000) 之后）→ 过期 fail-closed，绝不保持末项
    out.fill(-2.0F);
    CHECK(!rtc.tick(1000 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(rtc.stats().last_step == 49);  // 状态停在末步，但不再返回它
    CHECK_NEAR(out[0], -2.0F, 0.0);
    CHECK(rtc.stats().ticks_expired == 1);
    CHECK(rtc.stats().chunks_accepted == 1);

    // 旧块不可无限复用：过期后 100 拍里一个有效返回都没有
    bool revived = false;
    for (std::uint64_t t_ms = 1001; t_ms <= 1100; ++t_ms) {
        revived = rtc.tick(t_ms * kPeriodNs, kPeriodNs, 0, out) || revived;
    }
    CHECK(!revived);
    CHECK(rtc.stats().actual_returns == 920);
    CHECK(rtc.stats().ticks_expired == 101);

    // 末项保持由契约显式定义：默认 0；显式 hold_last_ns=20ms 时末步可再保持一个步长
    Rtc held;
    Rtc::Chunk h = make_50hz_chunk(1, 0, 80 * kPeriodNs);
    h.hold_last_ns = 20 * kPeriodNs;
    held.publish(h);
    bool held_ok = true;
    for (std::uint64_t t_ms = 80; t_ms <= 1019; ++t_ms) {
        held_ok = held.tick(t_ms * kPeriodNs, kPeriodNs, 0, out) && held_ok;
    }
    CHECK(held_ok);
    CHECK(held.stats().held_ticks == 20);  // 1000–1019ms 共 20 个伺服拍
    CHECK(held.stats().max_age_ns == 1019 * kPeriodNs);
    CHECK(held.stats().steps_applied == 46);  // 保持期不产生新步
    CHECK(!held.tick(1020 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(held.stats().chunks_rejected_late == 0);  // 是过期，不是迟到
    CHECK(held.stats().ticks_expired == 1);
}

// 反例 2（MD §05）：50 步、每步 1ms、延迟 57ms。旧实现把 delay_steps 夹到 49 并接受末项；
// 新契约：ready(57ms) 已超过有效期终点(50ms) → 按 late 拒收，末项绝不返回。
void test_late_chunk_rejected() {
    Rtc rtc;
    std::array<float, 14> out{};
    out.fill(-9.0F);

    Rtc::Chunk late{};
    late.generation = 1;
    late.start_ns = 0;
    late.step_period_ns = kPeriodNs;
    late.infer_start_ns = 0;
    late.ready_ns = 57 * kPeriodNs;
    late.steps = 50;
    for (std::size_t s = 0; s < 50; ++s) late.q[s].fill(static_cast<float>(s));
    late.q[49].fill(42.0F);  // 旧实现会把这个末项返回出去
    rtc.publish(late);

    CHECK(!rtc.tick(late.ready_ns, kPeriodNs, 0, out));
    CHECK(rtc.stats().chunks_rejected_late == 1);
    CHECK(rtc.stats().chunks_accepted == 0);
    CHECK(rtc.stats().actual_returns == 0);
    CHECK(rtc.stats().ticks_late == 1);
    CHECK_NEAR(out[0], -9.0F, 0.0);  // 既不写末项，也不写任何旧指令

    bool returned = false;
    for (int k = 1; k <= 10; ++k) {
        returned = rtc.tick(late.ready_ns + static_cast<std::uint64_t>(k) * kPeriodNs, kPeriodNs, 0,
                            out) ||
                   returned;
    }
    CHECK(!returned);
    CHECK(rtc.stats().actual_returns == 0);
    CHECK(rtc.stats().ticks_late == 11);

    // 边界：ready=49ms 还能用第 49 步（有效区间 [49,50)）；ready=50ms 恰好到期 → late
    Rtc timely;
    Rtc::Chunk c49{};
    c49.generation = 3;
    c49.step_period_ns = kPeriodNs;
    c49.ready_ns = 49 * kPeriodNs;
    for (std::size_t s = 0; s < 50; ++s) c49.q[s].fill(static_cast<float>(s));
    timely.publish(c49);
    CHECK(timely.tick(49 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(timely.cursor() == 49);
    CHECK_NEAR(out[0], 49.0, 1e-6);

    Rtc boundary;
    Rtc::Chunk c50{};
    c50.generation = 4;
    c50.step_period_ns = kPeriodNs;
    c50.ready_ns = 50 * kPeriodNs;
    boundary.publish(c50);
    CHECK(!boundary.tick(50 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(boundary.stats().chunks_rejected_late == 1);

    // 50Hz 块：ready=999ms 时第 49 步可用；ready=1000ms 恰好过期 → late
    Rtc just_in_time;
    just_in_time.publish(make_50hz_chunk(1, 0, 999 * kPeriodNs));
    CHECK(just_in_time.tick(999 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(just_in_time.cursor() == 49);
    CHECK_NEAR(out[0], 49.0, 1e-6);

    Rtc too_late;
    too_late.publish(make_50hz_chunk(1, 0, 1000 * kPeriodNs));
    CHECK(!too_late.tick(1000 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(too_late.stats().chunks_rejected_late == 1);

    // 迟到的新块不打断仍在有效期内的旧块：旧块 gen=1 覆盖 0–1000ms，
    // 晚到的 gen=2（覆盖 0–100ms）在 200ms 才 ready → 拒收，旧块继续走第 10 步
    Rtc mixed;
    mixed.publish(make_50hz_chunk(1, 0, 80 * kPeriodNs));
    bool mixed_ok = true;
    for (std::uint64_t t_ms = 80; t_ms <= 200; ++t_ms) {
        if (t_ms == 200) mixed.publish(make_50hz_chunk(2, 0, 200 * kPeriodNs, 5));
        mixed_ok = mixed.tick(t_ms * kPeriodNs, kPeriodNs, 0, out) && mixed_ok;
    }
    CHECK(mixed_ok);
    CHECK(mixed.stats().chunks_rejected_late == 1);
    CHECK(mixed.generation() == 1);
    CHECK(mixed.stats().last_step == 10);
    CHECK_NEAR(out[0], 10.0, 1e-5);
}

// 乱序 / 旧代次 / 重复代次 / NaN·Inf / 字段非法分别计数并拒收，旧块有效时继续。
void test_old_generation_and_invalid_chunks() {
    Rtc rtc;
    std::array<float, 14> out{};

    rtc.publish(make_50hz_chunk(5, 0, 80 * kPeriodNs));
    bool ok = true;
    for (std::uint64_t t_ms = 80; t_ms <= 160; ++t_ms) {
        if (t_ms == 100) {  // 乱序旧代次 gen=3（形状合法）→ 拒收，旧块继续
            rtc.publish(make_50hz_chunk(3, 0, 100 * kPeriodNs));
        }
        if (t_ms == 120) {  // 重复代次 gen=5（生产者重发同一块）→ 拒收，不重复切换
            rtc.publish(make_50hz_chunk(5, 0, 120 * kPeriodNs));
        }
        if (t_ms == 140) {  // NaN（任一关节、任一行）→ 整块无效
            Rtc::Chunk nan = make_50hz_chunk(6, 0, 140 * kPeriodNs);
            nan.q[5][2] = std::nanf("");
            rtc.publish(nan);
        }
        if (t_ms == 160) {  // Inf 且只声明 5 步：未使用行（row 40）带 Inf 仍整块无效
            Rtc::Chunk inf = make_50hz_chunk(7, 0, 160 * kPeriodNs);
            inf.steps = 5;
            inf.q[40][0] = std::numeric_limits<float>::infinity();
            rtc.publish(inf);
        }
        ok = rtc.tick(t_ms * kPeriodNs, kPeriodNs, 0, out) && ok;
        if (t_ms == 100) {
            CHECK(rtc.stats().chunks_rejected_old == 1);
            CHECK(rtc.generation() == 5);
            CHECK(rtc.stats().last_step == 5);
            CHECK_NEAR(out[0], 5.0, 1e-5);
        }
        if (t_ms == 120) {
            CHECK(rtc.stats().chunks_rejected_old == 2);
            CHECK(rtc.stats().chunks_accepted == 1);
            CHECK(rtc.generation() == 5);
        }
        if (t_ms == 140) {
            CHECK(rtc.stats().chunks_rejected_invalid == 1);
            CHECK(rtc.generation() == 5);
            CHECK(rtc.stats().last_step == 7);
        }
        if (t_ms == 160) {
            CHECK(rtc.stats().chunks_rejected_invalid == 2);
            CHECK(rtc.generation() == 5);
            CHECK(rtc.stats().last_step == 8);
        }
    }
    CHECK(ok);

    // 字段非法：step_period=0 / steps=0 / steps>Horizon / ready<infer_start
    Rtc bad_period;
    Rtc::Chunk p0 = make_50hz_chunk(1, 0, 80 * kPeriodNs);
    p0.step_period_ns = 0;
    bad_period.publish(p0);
    CHECK(!bad_period.tick(80 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(bad_period.stats().chunks_rejected_invalid == 1);

    Rtc bad_steps;
    Rtc::Chunk s0 = make_50hz_chunk(1, 0, 80 * kPeriodNs);
    s0.steps = 0;
    bad_steps.publish(s0);
    CHECK(!bad_steps.tick(80 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(bad_steps.stats().chunks_rejected_invalid == 1);

    Rtc too_many_steps;
    Rtc::Chunk s51 = make_50hz_chunk(1, 0, 80 * kPeriodNs);
    s51.steps = 51;
    too_many_steps.publish(s51);
    CHECK(!too_many_steps.tick(80 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(too_many_steps.stats().chunks_rejected_invalid == 1);

    Rtc inverted;
    Rtc::Chunk inv = make_50hz_chunk(1, 0, 80 * kPeriodNs);
    inv.infer_start_ns = inv.ready_ns + 1;  // 推理结束早于开始 → 时间戳倒挂
    inverted.publish(inv);
    CHECK(!inverted.tick(80 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(inverted.stats().chunks_rejected_invalid == 1);
}

// timeout_ns 是从 ready 起算的额外上限；时间戳倒挂；预取块（ready < start）。
void test_timeout_and_clock_backwards() {
    Rtc rtc;
    std::array<float, 14> out{};

    // 块本身覆盖 0–50ms；timeout=20ms 时 0–20ms 可用，21ms 起即使块未过期也判 stale
    Rtc::Chunk c{};
    c.generation = 1;
    c.step_period_ns = kPeriodNs;
    c.ready_ns = 0;
    c.steps = 50;
    for (std::size_t s = 0; s < 50; ++s) c.q[s].fill(static_cast<float>(s));
    rtc.publish(c);
    constexpr std::uint64_t kTimeout = 20 * kPeriodNs;
    bool ok = true;
    for (int t = 0; t <= 20; ++t) {
        ok = rtc.tick(static_cast<std::uint64_t>(t) * kPeriodNs, kPeriodNs, kTimeout, out) && ok;
    }
    CHECK(ok);  // 0–20ms 仍允许
    CHECK(rtc.stats().actual_returns == 21);
    out.fill(-3.0F);
    CHECK(!rtc.tick(21 * kPeriodNs, kPeriodNs, kTimeout, out));  // now-ready=21ms > 20ms → stale
    CHECK(rtc.stats().ticks_stale == 1);
    CHECK_NEAR(out[0], -3.0F, 0.0);
    CHECK(!rtc.has_active());
    CHECK(rtc.stats().chunks_accepted == 1);

    // 块尚未被接受就已超过 timeout：chunk 级 stale 拒收，而不是接受后再丢弃
    Rtc stale_chunk;
    Rtc::Chunk sc{};
    sc.generation = 1;
    sc.step_period_ns = kPeriodNs;
    sc.ready_ns = 0;
    sc.steps = 50;
    stale_chunk.publish(sc);
    CHECK(!stale_chunk.tick(21 * kPeriodNs, kPeriodNs, kTimeout, out));
    CHECK(stale_chunk.stats().chunks_rejected_stale == 1);
    CHECK(stale_chunk.stats().chunks_accepted == 0);
    CHECK(stale_chunk.stats().ticks_stale == 1);

    // 时间戳倒挂：now 回退 → fail-closed，状态不变；时间恢复后继续
    Rtc back;
    back.publish(make_50hz_chunk(1, 0, 80 * kPeriodNs));
    CHECK(back.tick(100 * kPeriodNs, kPeriodNs, 0, out));
    const float before = out[0];
    std::array<float, 14> sentinel{};
    sentinel.fill(-5.0F);
    CHECK(!back.tick(99 * kPeriodNs, kPeriodNs, 0, sentinel));
    CHECK(back.stats().ticks_clock_backwards == 1);
    CHECK_NEAR(sentinel[0], -5.0F, 0.0);
    CHECK(back.has_active());
    CHECK(back.tick(101 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(back.stats().last_step == 5);
    CHECK_NEAR(before, 5.0, 1e-5);
    CHECK_NEAR(out[0], 5.0, 1e-5);
    CHECK(back.stats().actual_returns == 2);

    // 预取块：ready < start，等到 start 才可用
    Rtc prefetch;
    Rtc::Chunk p = make_50hz_chunk(1, 100 * kPeriodNs, 0);
    p.infer_start_ns = 0;
    p.ready_ns = 0;  // 0ms 就绪，但动作参考时刻是 100ms
    prefetch.publish(p);
    bool early = false;
    for (int t = 0; t < 100; ++t) {
        early = prefetch.tick(static_cast<std::uint64_t>(t) * kPeriodNs, kPeriodNs, 0, out) || early;
    }
    CHECK(!early);
    CHECK(prefetch.stats().ticks_not_ready == 100);
    CHECK(prefetch.tick(100 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(prefetch.cursor() == 0);
    CHECK(prefetch.stats().first_age_ns == 0);

    // 等待中的预取块被更新代次覆盖：只按最新块接续，旧预取块不生效
    Rtc supersede;
    Rtc::Chunk p1 = make_50hz_chunk(1, 100 * kPeriodNs, 40 * kPeriodNs);
    p1.infer_start_ns = 40 * kPeriodNs;
    p1.ready_ns = 40 * kPeriodNs;  // ready=40ms < start=100ms：预取等待
    supersede.publish(p1);
    CHECK(!supersede.tick(0, kPeriodNs, 0, out));
    Rtc::Chunk p2 = make_50hz_chunk(2, 100 * kPeriodNs, 0);
    p2.infer_start_ns = 0;
    p2.ready_ns = 100 * kPeriodNs;
    supersede.publish(p2);
    bool pre_ok = false;
    for (std::uint64_t t_ms = 50; t_ms <= 99; ++t_ms) {
        pre_ok = supersede.tick(t_ms * kPeriodNs, kPeriodNs, 0, out) || pre_ok;
    }
    CHECK(!pre_ok);  // 新块 ready=100ms 之前仍然 fail-closed
    bool supersede_ok = true;
    for (std::uint64_t t_ms = 100; t_ms <= 120; ++t_ms) {
        supersede_ok = supersede.tick(t_ms * kPeriodNs, kPeriodNs, 0, out) && supersede_ok;
    }
    CHECK(supersede_ok);
    CHECK(supersede.stats().chunks_received == 2);
    CHECK(supersede.stats().chunks_accepted == 1);
    CHECK(supersede.stats().chunks_rejected_old == 0);
    CHECK(supersede.generation() == 2);
    CHECK(supersede.stats().first_age_ns == 0);
    CHECK(supersede.stats().first_applied_ns == 100 * kPeriodNs);

    // 非法伺服周期：fail-closed，不输出
    Rtc bad_servo;
    CHECK(!bad_servo.tick(0, 0, 0, out));
    CHECK(bad_servo.stats().ticks_invalid == 1);
    CHECK(bad_servo.stats().expected_returns == 1);
    CHECK(bad_servo.stats().actual_returns == 0);
}

// 持续供给 vs 中途断供两条时间线：同样的 50Hz/50 步/20ms/80ms 配置，唯一差别是断供后
// 没有新块。断言 expected/actual、过期拍数、实际应用步数、信息年龄。
void test_continuous_vs_outage_timeline() {
    const std::vector<ChunkPlan> continuous = {
        {0, 80 * kPeriodNs, 50},
        {920 * kPeriodNs, 80 * kPeriodNs, 50},
        {1840 * kPeriodNs, 80 * kPeriodNs, 50},
        {2760 * kPeriodNs, 80 * kPeriodNs, 50},
    };
    const TimelineRun a = run_timeline(continuous, 3000);
    CHECK(a.stats.expected_returns == 3000);
    CHECK(a.stats.actual_returns == 2920);  // 前 80 拍无块；80–2999ms 全部有效
    CHECK(a.stats.ticks_no_chunk == 80);
    CHECK(a.stats.ticks_expired == 0);
    CHECK(a.stats.ticks_not_ready == 0);
    CHECK(a.stats.chunks_accepted == 4);
    CHECK(a.stats.chunks_rejected_late == 0);
    CHECK(a.stats.chunks_rejected_invalid == 0);
    CHECK(a.stats.chunks_rejected_old == 0);
    CHECK(a.transitions >= 4);
    CHECK(a.transition_age[0] == 80 * kPeriodNs);
    CHECK(a.transition_age[1] == 100 * kPeriodNs);
    CHECK(a.transition_age[2] == 120 * kPeriodNs);
    CHECK(a.transition_age[3] == 140 * kPeriodNs);
    CHECK((a.transition_age[0] + a.transition_age[1] + a.transition_age[2] +
           a.transition_age[3]) /
              4 ==
          110 * kPeriodNs);
    CHECK(a.stats.first_age_ns == 80 * kPeriodNs);
    CHECK(a.stats.max_age_ns == 999 * kPeriodNs);  // 每块最后一步 980ms 采样、999ms 仍在用
    CHECK(a.stats.last_generation == 4);
    CHECK(a.stats.steps_applied == 146);  // 46×3 + 第 4 块 8 步
    CHECK(a.stats.last_applied_ns == 2999 * kPeriodNs);
    CHECK(a.stats.held_ticks == 0);

    const std::vector<ChunkPlan> outage = {
        {0, 80 * kPeriodNs, 50},
        {920 * kPeriodNs, 80 * kPeriodNs, 50},
    };
    const TimelineRun b = run_timeline(outage, 3000);
    CHECK(b.stats.expected_returns == 3000);
    CHECK(b.stats.actual_returns == 1840);  // 80–1919ms
    CHECK(b.stats.ticks_no_chunk == 80);
    CHECK(b.stats.ticks_expired == 1080);  // 1920–2999ms：旧块过期后不再复用
    CHECK(b.stats.chunks_accepted == 2);
    CHECK(b.stats.last_generation == 2);
    CHECK(b.stats.first_age_ns == 80 * kPeriodNs);
    CHECK(b.stats.max_age_ns == 999 * kPeriodNs);
    CHECK(b.stats.last_applied_ns == 1919 * kPeriodNs);
    CHECK(b.stats.steps_applied == 92);  // 两块各 46 步
    CHECK(b.stats.last_step == 49);
    CHECK(b.stats.held_ticks == 0);
    CHECK(b.stats.expected_returns ==
          b.stats.actual_returns + b.stats.ticks_no_chunk + b.stats.ticks_expired);
}

// MD §14 纸上练习：80/100/120/140ms 四步、首次年龄 80ms、均值 110ms；
// 降低推理延迟 vs 缩短每块实际执行长度分别改变哪些数。
void test_paper_exercise_ages() {
    // 基准：观测@0ms、推理 80ms、步长 20ms
    Rtc base;
    std::array<float, 14> out{};
    base.publish(make_50hz_chunk(1, 0, 80 * kPeriodNs));
    std::uint64_t ages[4] = {0, 0, 0, 0};
    std::size_t n = 0;
    std::size_t last_step = 999;
    for (std::uint64_t t_ms = 80; t_ms <= 140; ++t_ms) {
        CHECK(base.tick(t_ms * kPeriodNs, kPeriodNs, 0, out));
        if (base.stats().last_step != last_step) {
            if (n < 4) ages[n++] = t_ms * kPeriodNs;
            last_step = base.stats().last_step;
        }
    }
    CHECK(n == 4);
    CHECK(base.stats().first_age_ns == 80 * kPeriodNs);
    CHECK(ages[0] == 80 * kPeriodNs);
    CHECK(ages[1] == 100 * kPeriodNs);
    CHECK(ages[2] == 120 * kPeriodNs);
    CHECK(ages[3] == 140 * kPeriodNs);
    CHECK((ages[0] + ages[1] + ages[2] + ages[3]) / 4 == 110 * kPeriodNs);

    // 降低推理延迟 80→40ms：首用年龄 40ms；四步 40/60/80/100ms，均值 70ms
    Rtc fast;
    fast.publish(make_50hz_chunk(1, 0, 40 * kPeriodNs));
    std::uint64_t fast_ages[4] = {0, 0, 0, 0};
    std::size_t fn = 0;
    std::size_t fs = 999;
    bool ok = true;
    for (std::uint64_t t_ms = 40; t_ms <= 100; ++t_ms) {
        ok = fast.tick(t_ms * kPeriodNs, kPeriodNs, 0, out) && ok;
        if (fast.stats().last_step != fs) {
            if (fn < 4) fast_ages[fn++] = t_ms * kPeriodNs;
            fs = fast.stats().last_step;
        }
    }
    CHECK(ok);
    CHECK(fn == 4);
    CHECK(fast.stats().first_age_ns == 40 * kPeriodNs);
    CHECK(fast.stats().first_applied_ns == 40 * kPeriodNs);
    CHECK(fast_ages[0] == 40 * kPeriodNs);
    CHECK(fast_ages[1] == 60 * kPeriodNs);
    CHECK(fast_ages[2] == 80 * kPeriodNs);
    CHECK(fast_ages[3] == 100 * kPeriodNs);
    CHECK((fast_ages[0] + fast_ages[1] + fast_ages[2] + fast_ages[3]) / 4 == 70 * kPeriodNs);

    // 缩短每块实际执行长度、推理延迟仍 80ms：
    //   steps=4（覆盖 80ms）→ ready=80ms 时已到终点，整块迟到拒收；
    //   steps=8（覆盖 160ms）→ 四步仍是 80/100/120/140，均值 110ms；
    //   变化的是尾部：最大信息年龄从 999ms 降到 159ms。
    Rtc too_short;
    too_short.publish(make_50hz_chunk(1, 0, 80 * kPeriodNs, 4));
    CHECK(!too_short.tick(80 * kPeriodNs, kPeriodNs, 0, out));
    CHECK(too_short.stats().chunks_rejected_late == 1);
    CHECK(too_short.stats().actual_returns == 0);

    Rtc short_block;
    short_block.publish(make_50hz_chunk(1, 0, 80 * kPeriodNs, 8));
    std::uint64_t short_ages[4] = {0, 0, 0, 0};
    std::size_t sn = 0;
    std::size_t ss = 999;
    bool short_ok = true;
    for (std::uint64_t t_ms = 80; t_ms <= 159; ++t_ms) {
        short_ok = short_block.tick(t_ms * kPeriodNs, kPeriodNs, 0, out) && short_ok;
        if (short_block.stats().last_step != ss) {
            if (sn < 4) short_ages[sn++] = t_ms * kPeriodNs;
            ss = short_block.stats().last_step;
        }
    }
    CHECK(short_ok);
    CHECK(sn == 4);
    CHECK(short_ages[0] == 80 * kPeriodNs);
    CHECK(short_ages[1] == 100 * kPeriodNs);
    CHECK(short_ages[2] == 120 * kPeriodNs);
    CHECK(short_ages[3] == 140 * kPeriodNs);
    CHECK((short_ages[0] + short_ages[1] + short_ages[2] + short_ages[3]) / 4 == 110 * kPeriodNs);
    CHECK(short_block.stats().max_age_ns == 159 * kPeriodNs);  // 第 7 步覆盖 140–160ms
    CHECK(short_block.stats().steps_applied == 4);
    CHECK(!short_block.tick(160 * kPeriodNs, kPeriodNs, 0, out));
}

void test_kv_pool() {
    det_rt::PagedKvPool pool(8, 16, 64);  // 8 块 × 1KiB
    CHECK(pool.block_count() == 8);
    CHECK(pool.block_bytes() == 1024);
    CHECK(pool.free_blocks() == 8);
    CHECK(pool.block_data(0) != pool.block_data(1));

    const std::uint32_t a = pool.acquire(0xAA);
    CHECK(a != det_rt::PagedKvPool::kInvalid);
    CHECK(pool.refcount(a) == 1);
    CHECK(pool.misses() == 1);

    const std::uint32_t b = pool.acquire(0xAA);  // 同一前缀 → 共享同一块
    CHECK(b == a);
    CHECK(pool.refcount(a) == 2);
    CHECK(pool.hits() == 1);
    CHECK(pool.free_blocks() == 7);

    CHECK(pool.release(b));
    CHECK(pool.refcount(a) == 1);
    CHECK(pool.release(a));
    CHECK(pool.refcount(a) == 0);
    CHECK(pool.cached_blocks() == 1);  // 归零后进缓存，不直接回收
    CHECK(pool.free_blocks() == 7);

    const std::uint32_t c = pool.acquire(0xAA);  // 仍可命中缓存块
    CHECK(c == a);
    CHECK(pool.release(c));

    // 7 个空闲块全占掉，第 8 次必须淘汰一个 Cached 块
    for (std::uint64_t i = 0; i < 7; ++i) {
        CHECK(pool.acquire(0x100 + i) != det_rt::PagedKvPool::kInvalid);
    }
    CHECK(pool.free_blocks() == 0);
    CHECK(pool.acquire(0x200) != det_rt::PagedKvPool::kInvalid);
    CHECK(pool.evictions() >= 1);
}

void test_graph_partition() {
    // 4 个算子：前两个只有 CPU 实现，后两个加速器快 10 倍
    const std::vector<det_rt::OpNode> ops = {
        {0, false, 100.0, 0.0, 0},        // 不支持加速器
        {1, false, 100.0, 0.0, 0},
        {2, true, 100.0, 10.0, 64ULL << 20},
        {3, true, 100.0, 10.0, 64ULL << 20},
    };
    const std::vector<std::uint64_t> edges = {1024, 4ULL << 20, 1024};
    det_rt::PartitionConfig cfg{};
    cfg.accel_mem_budget = 1ULL << 30;  // 1 GiB，够
    cfg.transfer_gbs = 50.0;
    cfg.launch_overhead_us = 5.0;

    const auto plan = det_rt::partition(ops, edges, cfg);
    CHECK(plan.valid);
    CHECK(plan.accel_ops == 2);
    CHECK(plan.cpu_ops == 2);
    CHECK(plan.segments.size() == 2);  // CPU 段 + ACCEL 段
    CHECK(plan.segments[0].backend == det_rt::Backend::Cpu);
    CHECK(plan.segments[0].ops() == 2);
    CHECK(plan.segments[1].backend == det_rt::Backend::Accel);
    CHECK(plan.segments[1].ops() == 2);
    CHECK(plan.transfers == 1);
    CHECK(plan.budget_ok);
    // 400us CPU-only vs 200 + 20 + 1 次 4MiB 传输(约 84us) + 启动 5us
    CHECK(plan.total_us < 400.0);

    // 显存预算只够一个算子：必须踢回一个
    auto tight = cfg;
    tight.accel_mem_budget = 64ULL << 20;
    const auto trimmed = det_rt::partition(ops, edges, tight);
    CHECK(trimmed.valid);
    CHECK(trimmed.accel_ops == 1);
    CHECK(trimmed.budget_ok);

    // 预算为零字节：全 CPU
    auto zero = cfg;
    zero.accel_mem_budget = 1;
    const auto allcpu = det_rt::partition(ops, edges, zero);
    CHECK(allcpu.valid);
    CHECK(allcpu.accel_ops == 0);
    CHECK(allcpu.segments.size() == 1);

    // 启动开销极高：应该只剩一段加速器（段越少越好）
    auto costly = cfg;
    costly.launch_overhead_us = 1000.0;
    const auto lazy = det_rt::partition(ops, edges, costly);
    CHECK(lazy.valid);
    CHECK(lazy.segments.size() <= 2);

    // 边数不匹配必须判无效，而不是硬算
    CHECK(!det_rt::partition(ops, {1024}, cfg).valid);
    CHECK(det_rt::partition({}, {}, cfg).valid);
}

void test_kv_cow() {
    det_rt::PagedKvPool pool(8, 16, 64);
    const std::uint32_t base = pool.acquire(0x1234);
    CHECK(base != det_rt::PagedKvPool::kInvalid);
    for (std::size_t i = 0; i < pool.block_bytes(); ++i) pool.block_data(base)[i] = 0xAB;

    CHECK(pool.share(base));  // 两条序列共享同一个前缀块
    CHECK(pool.refcount(base) == 2);
    CHECK(pool.shares() == 1);

    // 独占时写不用复制
    const std::uint32_t solo = pool.acquire(0x9999);
    CHECK(pool.ensure_writable(solo) == solo);
    CHECK(pool.copies() == 0);

    // 共享时写必须先复制，且内容一致
    const std::uint32_t fresh = pool.ensure_writable(base);
    CHECK(fresh != det_rt::PagedKvPool::kInvalid);
    CHECK(fresh != base);
    CHECK(pool.copies() == 1);
    CHECK(pool.refcount(base) == 1);
    CHECK(pool.refcount(fresh) == 1);
    for (std::size_t i = 0; i < pool.block_bytes(); ++i) {
        CHECK(pool.block_data(fresh)[i] == 0xAB);
    }
}

void test_sha256() {
    // FIPS 180-4 已知向量
    CHECK(det_rt::sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(det_rt::sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(det_rt::sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    // 超过一个 block（64B）的输入，验证分块与长度填充
    const std::string long_input(1000, 'a');
    CHECK(det_rt::sha256_hex(long_input).size() == 64);
    CHECK(det_rt::sha256_hex(long_input) != det_rt::sha256_hex("abc"));
}

void test_replay_verify() {
    std::vector<det_rt::FrameRecord> base;
    for (std::uint64_t i = 0; i < 5; ++i) base.push_back({i, "q[0]=1.0;q[1]=2.0;"});

    // 完全一致
    auto r = det_rt::verify_replay(base, base);
    CHECK(r.verdict == det_rt::ReplayVerdict::Confirmed);
    CHECK(r.compared_frames == 5);
    CHECK(!r.has_mismatch);

    // 第 3 帧内容变了 -> Refuted，并指出帧号
    auto tweaked = base;
    tweaked[3].payload = "q[0]=1.5;q[1]=2.0;";
    r = det_rt::verify_replay(base, tweaked);
    CHECK(r.verdict == det_rt::ReplayVerdict::Refuted);
    CHECK(r.has_mismatch);
    CHECK(r.first_mismatch_frame == 3);

    // 帧数不同 -> 证据不足（不是"证伪"）
    auto short_replay = base;
    short_replay.pop_back();
    r = det_rt::verify_replay(base, short_replay);
    CHECK(r.verdict == det_rt::ReplayVerdict::InsufficientEvidence);
    CHECK(!r.has_mismatch);

    // 空记录 -> 证据不足
    auto holed = base;
    holed[1].payload.clear();
    r = det_rt::verify_replay(base, holed);
    CHECK(r.verdict == det_rt::ReplayVerdict::InsufficientEvidence);

    // 帧号错位但内容相同，也必须判不一致（帧号参与哈希）
    auto shifted = base;
    shifted[2].frame_id = 99;
    r = det_rt::verify_replay(base, shifted);
    CHECK(r.verdict == det_rt::ReplayVerdict::Refuted);
}

void test_latency_budget() {
    // 两段：各自 P99 都是 100/200，但尖峰不在同一帧 -> 端到端 P99 远小于 300
    const std::size_t n = 1000;
    std::vector<std::uint64_t> a(n, 10), b(n, 10);
    for (std::size_t i = 0; i < n; ++i) {
        if (i % 100 == 5) a[i] = 100;   // 1% 的帧，A 段尖峰
        if (i % 100 == 55) b[i] = 200;  // 1% 的帧，B 段尖峰（错开）
    }
    const std::vector<std::vector<std::uint64_t>> stages{a, b};
    const auto true_p99 = det_rt::end_to_end_quantile(stages, 0.99);
    const auto naive = det_rt::naive_sum_quantiles(stages, 0.99);
    CHECK(naive > true_p99);            // 相加必然高估
    CHECK(true_p99 <= 210);             // 端到端只有一帧同时踩到两边
    CHECK(det_rt::end_to_end_quantile(stages, 0.5) == 20);  // 中位数就是两段中位数之和

    // 预算分配：按热点帧的分解比例切
    const auto alloc = det_rt::allocate_budget(stages, 0.99, 1000);
    CHECK(alloc.per_stage_ns.size() == 2);
    CHECK(alloc.feasible);
    CHECK(alloc.sum_ns <= 1000);
    CHECK(alloc.sum_ns > 900);  // 分配要几乎用满预算

    // 目标低于下限（各段最小值之和 20）-> infeasible，退回下限
    const auto tight = det_rt::allocate_budget(stages, 0.99, 5);
    CHECK(!tight.feasible);
    CHECK(tight.sum_ns <= 20);

    // 长度不一致按最短截断，不猜
    std::vector<std::uint64_t> shorter(n / 2, 10);
    const std::vector<std::vector<std::uint64_t>> mixed{a, shorter};
    CHECK(det_rt::end_to_end_quantile(mixed, 0.99) > 0);
}

void test_ab_test() {
    // 两组完全相同 -> 不显著
    std::vector<std::uint64_t> a;
    std::vector<std::uint64_t> b;
    for (std::uint64_t i = 0; i < 200; ++i) {
        a.push_back(1000 + (i * 37) % 50);
        b.push_back(1000 + (i * 37) % 50);
    }
    auto r = det_rt::ab_test(a, b);
    CHECK(r.valid);
    CHECK(!r.significant);
    CHECK(r.ci_low <= 0.0 && r.ci_high >= 0.0);

    // B 整体慢 20% -> 显著，且方向为正
    for (auto& v : b) v = v * 12 / 10;
    r = det_rt::ab_test(a, b);
    CHECK(r.valid);
    CHECK(r.significant);
    CHECK(r.delta > 0.0);
    CHECK(r.ci_low > 0.0);
    CHECK(det_rt::relative_change_pct(r.delta, 1000.0) > 15.0);

    // 确定性：同样的输入两次得到同样的区间
    const auto r2 = det_rt::ab_test(a, b);
    CHECK(r.ci_low == r2.ci_low && r.ci_high == r2.ci_high);

    // 样本太少 -> invalid，不硬算
    CHECK(!det_rt::ab_test({1}, {2}).valid);
}

void test_admission() {
    det_rt::ModeSamples s;
    s.full_ns.assign(100, 1000);
    s.full_ns[99] = 5000;  // P99 = 5000
    s.reduced_ns.assign(100, 300);

    det_rt::AdmissionInput in{};
    in.safety = 1.0;
    in.queue_depth = 1;

    in.remaining_ns = 6000;  // 够满配
    auto d = det_rt::admit(s, in);
    CHECK(d.action == det_rt::AdmissionAction::RunFull);
    CHECK(d.predicted_full_ns == 5000);

    in.remaining_ns = 4000;  // 满配赶不上，降级能赶上
    d = det_rt::admit(s, in);
    CHECK(d.action == det_rt::AdmissionAction::RunReduced);
    CHECK(std::string(d.reason) == "fits-reduced");

    in.remaining_ns = 100;  // 都不行
    d = det_rt::admit(s, in);
    CHECK(d.action == det_rt::AdmissionAction::Reject);

    // 队列深度放大预测：深度 3 时满配要 15000
    in.remaining_ns = 6000;
    in.queue_depth = 3;
    d = det_rt::admit(s, in);
    CHECK(d.action != det_rt::AdmissionAction::RunFull);
    CHECK(d.predicted_full_ns == 15000);

    // 安全系数生效
    in.queue_depth = 1;
    in.safety = 1.5;
    in.remaining_ns = 6000;  // 5000*1.5 = 7500 > 6000
    d = det_rt::admit(s, in);
    CHECK(d.action != det_rt::AdmissionAction::RunFull);

    // 空样本必须 Reject，不猜
    det_rt::ModeSamples empty;
    CHECK(det_rt::admit(empty, in).action == det_rt::AdmissionAction::Reject);
}

void test_batching() {
    // FIFO 按到达顺序，会把长任务排在急任务前面，导致 miss
    std::vector<det_rt::BatchRequest> reqs = {
        {0, 0, 500, 100},  // 长但宽松
        {1, 0, 50, 10},    // 短但很急
    };
    const auto fifo = det_rt::schedule_batches(reqs, 1, 0, det_rt::BatchPolicy::Fifo);
    CHECK(fifo.valid);
    CHECK(fifo.batches.size() == 2);
    CHECK(fifo.missed == 1);  // 急的那个被拖过了截止时间

    const auto edf = det_rt::schedule_batches(reqs, 1, 0, det_rt::BatchPolicy::Edf);
    CHECK(edf.valid);
    CHECK(edf.batches.size() == 2);
    CHECK(edf.missed == 0);  // EDF 先跑急的
    CHECK(edf.batches[0].ids[0] == 1);  // 第一个 batch 是急任务

    // 批内并行：4 个请求塞进一个 batch，耗时 = 开销 + 最慢那个
    std::vector<det_rt::BatchRequest> four = {
        {0, 0, 1000, 10}, {1, 0, 1000, 20}, {2, 0, 1000, 30}, {3, 0, 1000, 40},
    };
    const auto batched = det_rt::schedule_batches(four, 4, 5, det_rt::BatchPolicy::Fifo);
    CHECK(batched.batches.size() == 1);
    CHECK(batched.batches[0].ids.size() == 4);
    CHECK(batched.batches[0].finish_ns == 5 + 40);
    CHECK(batched.missed == 0);

    // 空输入合法
    CHECK(det_rt::schedule_batches({}, 4, 5, det_rt::BatchPolicy::Fifo).valid);
    // max_batch=0 非法
    CHECK(!det_rt::schedule_batches(four, 0, 5, det_rt::BatchPolicy::Fifo).valid);
}

void test_calibrate() {
    const std::vector<det_rt::Measurement> points = {
        {1000000000ULL, 0, 0.01},        // 1e9 B / 10ms = 100 GB/s
        {0, 1000000000000ULL, 1.0},      // 1e12 FLOP / 1s = 1000 GFLOP/s
        {500000000ULL, 5000000000ULL, 0.02},  // 25 GB/s + 250 GFLOP/s
    };
    const auto c = det_rt::calibrate(points);
    CHECK(c.valid);
    CHECK_NEAR(c.peak_gbs, 100.0, 0.5);
    CHECK_NEAR(c.peak_gflops, 1000.0, 0.5);
    CHECK_NEAR(c.balance, 10.0, 0.1);
    CHECK(c.samples == 3);
    CHECK(c.lower_bound);  // 永远是下界，不是真峰值
    CHECK(c.bandwidth_limited >= 1);

    // 空输入 / 全零输入都不编数字
    CHECK(!det_rt::calibrate({}).valid);
    CHECK(!det_rt::calibrate({{0, 0, 1.0}}).valid);
    CHECK(!det_rt::calibrate({{100, 100, 0.0}}).valid);
}

void test_spsc_ring() {
    det_rt::SpscRing<std::uint64_t, 8> ring;  // 实际可用 7 格
    CHECK(ring.empty());
    CHECK(ring.capacity() == 7);

    std::uint64_t v = 0;
    CHECK(!ring.pop(v));  // 空队列

    for (std::uint64_t i = 1; i <= 7; ++i) CHECK(ring.push(i));
    CHECK(!ring.push(8));  // 满了就拒，不覆盖
    CHECK(ring.size() == 7);

    for (std::uint64_t i = 1; i <= 7; ++i) {
        CHECK(ring.pop(v));
        CHECK(v == i);  // 严格 FIFO
    }
    CHECK(ring.empty());

    // 绕回：反复推满再弹空，验证掩码回绕正确
    for (int round = 0; round < 5; ++round) {
        for (std::uint64_t i = 0; i < 7; ++i) CHECK(ring.push(i));
        for (std::uint64_t i = 0; i < 7; ++i) {
            CHECK(ring.pop(v));
            CHECK(v == i);
        }
    }
}

void test_spsc_ring_threads() {
    det_rt::SpscRing<std::uint64_t, 1024> ring;
    constexpr std::uint64_t kCount = 100000;
    std::atomic<bool> done{false};

    std::thread producer([&] {
        for (std::uint64_t i = 1; i <= kCount;) {
            if (ring.push(i)) ++i;  // 满则重试，不丢
        }
        done.store(true, std::memory_order_release);
    });

    std::uint64_t last = 0;
    std::uint64_t got = 0;
    bool ordered = true;
    std::uint64_t v = 0;
    while (!done.load(std::memory_order_acquire) || !ring.empty()) {
        if (ring.pop(v)) {
            if (v != last + 1) ordered = false;  // 无丢失、无乱序
            last = v;
            ++got;
        }
    }
    producer.join();
    CHECK(ordered);
    CHECK(got == kCount);
    CHECK(last == kCount);
}

void test_engine_cache() {
    det_rt::EngineCache cache(2);
    const det_rt::EngineKey a{0xAAA, 0x111, 10, 1, 1};
    CHECK(cache.lookup(a) == det_rt::CacheDecision::MissModel);  // 空缓存

    cache.insert(a);
    CHECK(cache.lookup(a) == det_rt::CacheDecision::Hit);

    // 逐字段变化，各自对应一个原因
    auto b = a;
    b.model_hash = 0xBBB;
    CHECK(cache.lookup(b) == det_rt::CacheDecision::MissModel);
    b = a;
    b.arch = 0;
    CHECK(cache.lookup(b) == det_rt::CacheDecision::MissArch);
    b = a;
    b.trt_major = 9;
    CHECK(cache.lookup(b) == det_rt::CacheDecision::MissRuntimeVersion);
    b = a;
    b.shape_hash = 0x222;
    CHECK(cache.lookup(b) == det_rt::CacheDecision::MissShape);
    b = a;
    b.precision = 2;
    CHECK(cache.lookup(b) == det_rt::CacheDecision::MissPrecision);

    // 容量 2：插第三个触发 LRU 淘汰
    cache.insert({0xCCC, 0x333, 10, 1, 1});
    cache.insert({0xDDD, 0x444, 10, 1, 1});
    CHECK(cache.size() == 2);
    CHECK(cache.evictions() == 1);

    // 容量 0：什么都不存，也不崩
    det_rt::EngineCache zero(0);
    zero.insert(a);
    CHECK(zero.size() == 0);
    CHECK(zero.lookup(a) == det_rt::CacheDecision::MissModel);
}

void test_pipeline() {
    // 采集(CPU 2ms) -> 推理(GPU 10ms) -> 控制(CPU 1ms)
    const std::vector<det_rt::Stage> stages = {
        {"capture", 2000000, det_rt::Resource::Cpu},
        {"infer", 10000000, det_rt::Resource::Gpu},
        {"control", 1000000, det_rt::Resource::Cpu},
    };
    const auto r = det_rt::analyze_pipeline(stages);
    CHECK(r.valid);
    CHECK(r.serial_ns == 13000000);
    CHECK(r.first_output_ns == 13000000);  // 首帧不能靠重叠省
    CHECK(r.per_resource_ns[0] == 3000000);  // CPU 上 2+1
    CHECK(r.per_resource_ns[1] == 10000000);  // GPU 上 10
    CHECK(r.steady_period_ns == 10000000);   // 稳态由 GPU 决定
    CHECK(r.overlap_helps);
    // 10ms 周期 -> 100Hz；要求 1ms 节拍时跟不上
    CHECK_NEAR(det_rt::max_rate_hz(r, 10000000), 100.0, 0.01);
    CHECK(det_rt::max_rate_hz(r, 1000000) == 0.0);

    // 全部同资源：重叠无效
    const std::vector<det_rt::Stage> serial = {
        {"a", 1000000, det_rt::Resource::Cpu},
        {"b", 2000000, det_rt::Resource::Cpu},
    };
    const auto s = det_rt::analyze_pipeline(serial);
    CHECK(!s.overlap_helps);
    CHECK(s.steady_period_ns == s.serial_ns);

    CHECK(!det_rt::analyze_pipeline({}).valid);
}

void test_transfer_model() {
    // 合成数据：固定 5us + 1e-3 us/byte（即 1 GB/s 等效带宽... 实际 1e-3us/B = 1GB/s）
    std::vector<det_rt::TransferSample> samples;
    for (std::uint64_t bytes : {1ULL << 20, 1ULL << 24, 1ULL << 26}) {
        samples.push_back({bytes, 5.0 + 1e-3 * static_cast<double>(bytes)});
    }
    const auto m = det_rt::fit_transfer(samples);
    CHECK(m.valid);
    CHECK_NEAR(m.fixed_us, 5.0, 1e-6);
    CHECK_NEAR(m.per_byte_us, 1e-3, 1e-9);
    CHECK(m.max_residual_us < 1e-6);
    CHECK(m.samples == 3);
    // 1e-3 us/B -> 1e6 B/s 换算... 直接验算：1e-3 * 1e9 = 1e6 us 搬 1GB
    CHECK_NEAR(det_rt::predict_transfer_us(m, 1ULL << 30), 5.0 + 1e-3 * 1073741824.0, 1.0);

    // 样本不足 / 所有字节数相同 -> invalid，不编斜率
    CHECK(!det_rt::fit_transfer({{1, 1.0}}).valid);
    CHECK(!det_rt::fit_transfer({{100, 1.0}, {100, 2.0}}).valid);
    CHECK(det_rt::predict_transfer_us({}, 1000) == 0.0);
}

void test_parity_gate() {
    const std::vector<float> ref = {0.1F, -0.2F, 0.3F, 0.0F, 1.5F};
    const std::vector<float> same = ref;

    auto r = det_rt::compare_actions(ref, same);
    CHECK(r.verdict == det_rt::ParityVerdict::Pass);
    CHECK(r.max_abs_diff == 0.0);
    CHECK_NEAR(r.cosine, 1.0, 1e-9);
    CHECK(r.compared == ref.size());

    // 微扰在阈值内 -> Pass
    std::vector<float> tiny = ref;
    tiny[0] += 1e-5F;
    r = det_rt::compare_actions(ref, tiny);
    CHECK(r.verdict == det_rt::ParityVerdict::Pass);

    // 单点尖峰超阈值 -> Fail，原因指向 max-abs
    std::vector<float> spike = ref;
    spike[2] += 0.5F;
    r = det_rt::compare_actions(ref, spike);
    CHECK(r.verdict == det_rt::ParityVerdict::Fail);
    CHECK(std::string(r.reason) == "max-abs-exceeded");

    // 整体反向 -> 余弦判负
    std::vector<float> flipped(ref.size());
    for (std::size_t i = 0; i < ref.size(); ++i) flipped[i] = -ref[i];
    r = det_rt::compare_actions(ref, flipped);
    CHECK(r.verdict == det_rt::ParityVerdict::Fail);
    CHECK_NEAR(r.cosine, -1.0, 1e-6);

    // 相对误差超阈值（小值上的失真）
    std::vector<float> rel = ref;
    rel[3] = 0.05F;  // 参考值是 0，相对误差不参与；换一个小非零值
    std::vector<float> ref2 = {0.01F, 1.0F};
    std::vector<float> cand2 = {0.05F, 1.0F};
    r = det_rt::compare_actions(ref2, cand2);
    CHECK(r.verdict == det_rt::ParityVerdict::Fail);
    CHECK(r.max_rel_diff > 0.02);

    // NaN 与长度不符 -> 证据不足，不能当 Pass
    std::vector<float> nan_vec = ref;
    nan_vec[1] = std::nanf("");
    CHECK(det_rt::compare_actions(ref, nan_vec).verdict == det_rt::ParityVerdict::InsufficientEvidence);
    std::vector<float> shorter = {0.1F, -0.2F};
    CHECK(det_rt::compare_actions(ref, shorter).verdict == det_rt::ParityVerdict::InsufficientEvidence);
    CHECK(det_rt::compare_actions({}, {}).verdict == det_rt::ParityVerdict::InsufficientEvidence);
}

void test_action_codec() {
    std::vector<float> actions;
    for (int i = 0; i < 700; ++i) actions.push_back(0.01F * static_cast<float>(i % 90) - 0.45F);

    const auto p = det_rt::choose_quant_params(actions);
    CHECK(p.scale > 0.0F);
    CHECK(p.qmax == 32767);

    std::vector<std::int16_t> q(actions.size());
    std::vector<float> back(actions.size());
    CHECK(det_rt::quantize(actions, q, p));
    det_rt::dequantize(q, back, p);

    // 往返误差必须落在 scale/2 内
    double worst = 0.0;
    for (std::size_t i = 0; i < actions.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(actions[i]) - static_cast<double>(back[i])));
    }
    CHECK(worst <= det_rt::quant_error_bound(p) + 1e-6);
    CHECK_NEAR(det_rt::measure_roundtrip_error(actions), worst, 1e-6);

    // 带宽：int16 是 float 的一半
    CHECK(sizeof(std::int16_t) * 2 == sizeof(float));

    // 全零输入：scale=0，编码全 0，不除零
    const std::vector<float> zeros(10, 0.0F);
    const auto zp = det_rt::choose_quant_params(zeros);
    CHECK(zp.scale == 0.0F);
    std::vector<std::int16_t> zq(10, 99);
    CHECK(det_rt::quantize(zeros, zq, zp));
    for (auto v : zq) CHECK(v == 0);

    // NaN 输入必须报错，不能静默写 0
    std::vector<float> bad = actions;
    bad[5] = std::nanf("");
    CHECK(!det_rt::quantize(bad, q, p));
    CHECK(det_rt::measure_roundtrip_error(bad) > 1e30);  // 返回 inf 表示不可用

    // 尺寸不匹配
    std::vector<std::int16_t> short_q(3);
    CHECK(!det_rt::quantize(actions, short_q, p));
}

void test_arena_alignment() {
    const std::vector<det_rt::TensorLifespan> mixed = {
        {1, 1U << 20, 0, 3, 4096},
        {2, 1U << 20, 0, 3, 256},
        {3, 1U << 20, 2, 5, 4096},
        {4, 1U << 20, 4, 6, 0},  // 0 = 用默认对齐
    };
    const auto plan = det_rt::plan_static_arena(mixed);
    CHECK(plan.placements.size() == mixed.size());
    for (const auto& p : plan.placements) {
        const auto it = std::find_if(mixed.begin(), mixed.end(),
                                     [&](const det_rt::TensorLifespan& t) { return t.id == p.id; });
        const std::size_t want = it->alignment == 0 ? 256 : it->alignment;
        CHECK(p.offset % want == 0);
    }
    // 时间重叠的两张张量依然不能共用地址
    for (std::size_t i = 0; i < plan.placements.size(); ++i) {
        for (std::size_t j = i + 1; j < plan.placements.size(); ++j) {
            const auto& x = plan.placements[i];
            const auto& y = plan.placements[j];
            const bool time_overlap = det_rt::lifetimes_overlap(
                {x.id, x.bytes, x.birth_step, x.death_step, 0}, {y.id, y.bytes, y.birth_step, y.death_step, 0});
            const bool mem_overlap =
                std::max(x.offset, y.offset) < std::min(x.offset + x.bytes, y.offset + y.bytes);
            CHECK(!(time_overlap && mem_overlap));
        }
    }
    // 单个张量的对齐不是 2 的幂 → 整单拒绝
    const std::vector<det_rt::TensorLifespan> bad = {{1, 1024, 0, 1, 100}};
    CHECK(det_rt::plan_static_arena(bad).placements.empty());
}

void test_jerk_feedforward() {
    const det_rt::MotionLimits limits{1.0, 5.0, 50.0};
    const double dt = 1.0 / 1000.0;
    double lag_plain = 0.0;
    double lag_ff = 0.0;

    {
        det_rt::JerkLimiter limiter;
        limiter.reset(0.0);
        double out = 0.0;
        for (int i = 0; i < 3000; ++i) {
            const double target = 0.5 * static_cast<double>(i) * dt;  // 0.5 rad/s 斜坡
            limiter.step(target, dt, limits, out);
            if (i == 2999) lag_plain = std::fabs(target - limiter.position());
        }
    }
    {
        det_rt::JerkLimiter limiter;
        limiter.reset(0.0);
        double out = 0.0;
        for (int i = 0; i < 3000; ++i) {
            const double target = 0.5 * static_cast<double>(i) * dt;
            const double next = 0.5 * static_cast<double>(i + 1) * dt;
            limiter.step(target, next, dt, limits, out);
            if (i == 2999) lag_ff = std::fabs(target - limiter.position());
        }
    }
    CHECK(lag_ff < lag_plain);        // 前馈必须真的减少滞后
    CHECK(lag_ff < 0.02);             // 斜坡上稳态滞后应接近 0
}

void test_roofline() {
    // 带宽受限：算术强度远低于机器平衡点
    const det_rt::MachineProfile m{1000.0, 20000.0};  // 1 TB/s, 20 TFLOP/s → 平衡点 20 FLOP/Byte
    CHECK_NEAR(m.balance_flops_per_byte(), 20.0, 1e-9);

    det_rt::OpProfile memcpy_like{};
    memcpy_like.bytes = 1000000000ULL;  // 1e9 B，配合 2ms 正好 500 GB/s
    memcpy_like.flops = 1ULL << 20;   // 几乎不算
    memcpy_like.seconds = 0.002;      // 500 GB/s
    const auto v = det_rt::analyze(memcpy_like, m);
    CHECK(v.valid);
    CHECK(v.bandwidth_bound);
    CHECK_NEAR(v.achieved_gbs, 500.0, 0.5);
    CHECK_NEAR(v.bandwidth_util, 0.5, 0.002);
    CHECK(det_rt::headroom(memcpy_like, m) > 0.4);  // 还有一半空间

    // 算力受限：强度远高于平衡点
    det_rt::OpProfile matmul_like{};
    matmul_like.bytes = 1ULL << 20;
    matmul_like.flops = 1ULL << 30;
    matmul_like.seconds = 0.05;
    const auto w = det_rt::analyze(matmul_like, m);
    CHECK(w.valid);
    CHECK(!w.bandwidth_bound);
    CHECK_NEAR(w.intensity, 1024.0, 1.0);

    // 非法输入必须返回 invalid，而不是编个数字
    CHECK(!det_rt::analyze({0, 0, 0.0}, m).valid);
    CHECK(det_rt::roofline_seconds(memcpy_like, {}) == 0.0);
}

void test_placement() {
    const det_rt::MachineProfile cpu{200.0, 1000.0};        // 200 GB/s, 1 TFLOP/s
    const det_rt::AccelProfile accel{{2000.0, 20000.0}, 50.0, 10.0};  // 50 GB/s 往返搬运, 10us 启动

    // 大搬运 + 小算力：搬运成本吃掉加速比，应该留在 CPU
    det_rt::OpProfile copy_op{};
    copy_op.bytes = 64ULL << 20;
    copy_op.flops = 1ULL << 24;
    copy_op.seconds = 0.001;
    auto d = det_rt::decide(copy_op, cpu, accel, 1e9);
    CHECK(d.place == det_rt::Place::Cpu);
    CHECK(d.cpu_us < d.accel_us);

    // 小搬运 + 大算力：应该上加速器
    det_rt::OpProfile compute_op{};
    compute_op.bytes = 4ULL << 20;
    compute_op.flops = 100ULL << 30;
    compute_op.seconds = 0.01;
    d = det_rt::decide(compute_op, cpu, accel, 1e9);
    CHECK(d.place == det_rt::Place::Accelerator);

    // 截止时间只有 CPU 能满足（加速器有 10us 启动开销）
    det_rt::OpProfile tiny{};
    tiny.bytes = 1024;
    tiny.flops = 1024;
    tiny.seconds = 1e-7;
    d = det_rt::decide(tiny, cpu, accel, 0.5);
    CHECK(d.place == det_rt::Place::Cpu);
    CHECK(std::string(d.reason) == "accel-misses-deadline");

    // 搬运带宽为 0 的加速器：永远不该被选中
    const det_rt::AccelProfile dead{{2000.0, 20000.0}, 0.0, 10.0};
    d = det_rt::decide(compute_op, cpu, dead, 1e9);
    CHECK(d.place == det_rt::Place::Cpu);
}

void test_sm_partition_degrade() {
    det_rt::SmPartitionManager mgr({4, 12});
    CHECK(mgr.urgent_sm_count() == 4);
    CHECK(mgr.background_sm_count() == 12);
    CHECK(!mgr.active());     // 无 CUDA 头时永远不 active
    CHECK(!mgr.degraded());   // 也没降级：就是纯配置
    bool threw = false;
    try {
        det_rt::SmPartitionManager bad({0, 12});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);  // 空切分是调用方的错，必须立刻报
}

void test_safety_fsm() {
    det_rt::SafetySupervisor sup;
    det_rt::SafetyInputs in{};
    CHECK(sup.update(in) == det_rt::SafetyState::Nominal);

    in.control_ok = false;
    in.stale_ticks = 1;
    CHECK(sup.update(in) == det_rt::SafetyState::Extrapolate);
    in.stale_ticks = in.stale_limit;
    CHECK(sup.update(in) == det_rt::SafetyState::DampedBrake);
    in.model_alive = false;
    in.stale_ticks = 2U * in.stale_limit;
    CHECK(sup.update(in) == det_rt::SafetyState::EstopLatched);
    CHECK(sup.acknowledge());  // 急停可复位
    CHECK(sup.state() == det_rt::SafetyState::Nominal);
    CHECK(!sup.acknowledge());  // 非急停态复位无效
}

void test_histogram() {
    det_rt::FixedHistogram<4096> hist;
    CHECK(hist.quantile(0.5) == 0);
    for (std::uint64_t v = 1; v <= 1000; ++v) hist.record(v);
    CHECK(hist.count() == 1000);
    CHECK(hist.max() == 1000);
    CHECK(hist.quantile(0.5) == 501);
    CHECK(hist.quantile(0.99) == 991);
    CHECK(hist.quantile(0.999) == 1000);
    CHECK(hist.quantile(0.0) == 1);
    CHECK(hist.quantile(1.0) == 1000);
    hist.reset();
    CHECK(hist.count() == 0);
}

void test_zero_alloc_steady_state() {
    auto hist = std::make_unique<det_rt::FixedHistogram<(1U << 16)>>();
    auto pool = std::make_unique<det_rt::PagedKvPool>(64, 16, 64);
    std::array<float, 14> out{};

    // 真实持续供给时间线：50Hz 策略、50 步/块（步长 20ms、覆盖 1s）、推理 80ms。
    // 每 920ms 发下一块（1s 覆盖 - 80ms 推理），下一块恰好在前一块到期的 1000ms ready。
    // 从首块 ready 的 80ms 起跑 100000 个 1kHz 伺服拍：每一拍都必须返回有效动作。
    auto make_chunk_at = [](Rtc::Chunk& c, std::uint64_t index) {
        const std::uint64_t start = index * kSupplyMs * kPeriodNs;
        c.generation = index + 1;
        c.source_frame_id = index;
        c.start_ns = start;
        c.step_period_ns = kStep50HzNs;
        c.infer_start_ns = start;
        c.ready_ns = start + 80 * kPeriodNs;
        c.hold_last_ns = 0;
        c.steps = 50;
        for (std::size_t s = 0; s < 50; ++s) {
            for (std::size_t j = 0; j < 14; ++j) {
                c.q[s][j] = static_cast<float>(s) + 0.01F * static_cast<float>(j);
            }
        }
    };

    // 预热：把 stdio / 分配器懒初始化跑掉（用独立 Rtc，避免把它的时间/代次带进稳态窗口）
    {
        Rtc warm_rtc;
        Rtc::Chunk warm{};
        make_chunk_at(warm, 0);
        for (int i = 0; i < 200; ++i) {
            Rtc::Chunk w = warm;
            w.generation = static_cast<std::uint64_t>(i + 1);
            w.start_ns = 0;
            w.infer_start_ns = 0;
            w.ready_ns = 0;
            warm_rtc.publish(w);
            warm_rtc.tick(static_cast<std::uint64_t>(i) * kPeriodNs, kPeriodNs, 0, out);
            hist->record(static_cast<std::uint64_t>(i));
            const auto warm_blk = pool->acquire(static_cast<std::uint64_t>(i % 32));
            if (warm_blk != det_rt::PagedKvPool::kInvalid) pool->release(warm_blk);
        }
    }
    auto rtc = std::make_unique<Rtc>();  // 在进窗口前构造，窗口内不再 new

    constexpr std::uint64_t kTicks = 100000;
    constexpr std::uint64_t kFirstReadyMs = 80;
    std::uint64_t returns = 0;
    std::uint64_t chunk_index = 0;
    Rtc::Chunk chunk{};

    det_rt::malloc_guard::reset();
    det_rt::malloc_guard::lock();
    for (std::uint64_t i = 0; i < kTicks; ++i) {
        const std::uint64_t now = (kFirstReadyMs + i) * kPeriodNs;
        if (i % kSupplyMs == 0) {  // 下一块在其 ready 时刻交给控制器
            make_chunk_at(chunk, chunk_index++);
            rtc->publish(chunk);
        }
        const bool ok = rtc->tick(now, kPeriodNs, 0, out);
        returns += ok ? 1U : 0U;
        hist->record(i);
        const auto blk = pool->acquire(i % 64);
        if (blk != det_rt::PagedKvPool::kInvalid) pool->release(blk);
    }
    det_rt::malloc_guard::unlock();

    // 先证明这 10 万拍确实是"有效路径"：每一拍都返回了有效动作，再宣称零分配
    CHECK(returns == kTicks);
    const auto& st = rtc->stats();
    CHECK(st.expected_returns == kTicks);
    CHECK(st.actual_returns == kTicks);
    CHECK(st.ticks_no_chunk == 0);
    CHECK(st.ticks_not_ready == 0);
    CHECK(st.ticks_expired == 0);
    CHECK(st.ticks_stale == 0);
    CHECK(st.ticks_late == 0);
    CHECK(st.ticks_invalid == 0);
    CHECK(st.ticks_clock_backwards == 0);
    CHECK(st.chunks_accepted == 109);
    CHECK(st.chunks_rejected_late == 0);
    CHECK(st.chunks_rejected_old == 0);
    CHECK(st.chunks_rejected_invalid == 0);
    CHECK(st.last_generation == 109);
    CHECK(st.first_age_ns == 80 * kPeriodNs);
    CHECK(st.max_age_ns == 999 * kPeriodNs);  // 每块末步 980ms 采样、999ms 仍在用
    CHECK(st.last_applied_ns == 100079 * kPeriodNs);
    CHECK(st.steps_applied == 5000);  // 108 块 × 46 步 + 末块第 4..35 步（32 步）
    CHECK(st.held_ticks == 0);
    CHECK(det_rt::malloc_guard::allocations() == 0);  // 有效路径 10 万拍零堆分配
    CHECK(det_rt::malloc_guard::violations() == 0);

    // 附加证据：拒收路径（旧代次 / NaN / 迟到）同样零分配；主宣称仍是上面的有效路径。
    det_rt::malloc_guard::reset();
    det_rt::malloc_guard::lock();
    std::uint64_t reject_returns = 0;
    Rtc::Chunk old_chunk{};
    make_chunk_at(old_chunk, 0);
    old_chunk.generation = 1;  // 旧代次
    rtc->publish(old_chunk);
    reject_returns += rtc->tick(100080 * kPeriodNs, kPeriodNs, 0, out) ? 1U : 0U;
    Rtc::Chunk bad{};
    make_chunk_at(bad, 0);
    bad.generation = 110;
    bad.start_ns = 99360 * kPeriodNs;
    bad.infer_start_ns = bad.start_ns;
    bad.ready_ns = bad.start_ns + 80 * kPeriodNs;
    bad.q[3][1] = std::nanf("");  // NaN
    rtc->publish(bad);
    reject_returns += rtc->tick(100081 * kPeriodNs, kPeriodNs, 0, out) ? 1U : 0U;
    Rtc::Chunk late{};
    make_chunk_at(late, 0);
    late.generation = 111;
    late.start_ns = 0;
    late.infer_start_ns = 0;
    late.ready_ns = 57 * kPeriodNs;  // 50 步 × 20ms 覆盖 1s，57ms ready 尚早；把步长改小才迟到
    late.step_period_ns = kPeriodNs;  // 50 步 × 1ms = 50ms；57ms ready → 迟到
    rtc->publish(late);
    reject_returns += rtc->tick(100082 * kPeriodNs, kPeriodNs, 0, out) ? 1U : 0U;
    det_rt::malloc_guard::unlock();

    CHECK(reject_returns == 3);  // 三拍都由仍在有效期内的旧块继续供指令
    CHECK(rtc->stats().chunks_rejected_old == 1);
    CHECK(rtc->stats().chunks_rejected_invalid == 1);
    CHECK(rtc->stats().chunks_rejected_late == 1);
    CHECK(det_rt::malloc_guard::allocations() == 0);
    CHECK(det_rt::malloc_guard::violations() == 0);
}

// thread_local malloc_guard：每个线程独立计数与锁状态。
// 控制线程锁住 guard 时，推理线程的分配不得被计为控制线程违规；本线程锁内分配必须被捕获。
void test_malloc_guard_thread_isolation() {
    std::atomic<std::uint64_t> worker_allocs{0};
    std::atomic<std::uint64_t> worker_viols{0};
    std::thread worker([&]() {
        det_rt::malloc_guard::reset();
        det_rt::malloc_guard::lock();
        int* volatile p = new int(7);  // volatile 防止编译器把 malloc/free 配对消除
        delete p;
        worker_allocs.store(det_rt::malloc_guard::allocations());
        worker_viols.store(det_rt::malloc_guard::violations());
        det_rt::malloc_guard::unlock();
    });
    det_rt::malloc_guard::reset();  // 清掉主线程创建 std::thread 自身的那次分配
    worker.join();
    CHECK(worker_allocs.load() == 1);
    CHECK(worker_viols.load() == 1);
    CHECK(det_rt::malloc_guard::allocations() == 0);  // 工作线程的计数不泄漏到主线程
    CHECK(det_rt::malloc_guard::violations() == 0);
    CHECK(!det_rt::malloc_guard::locked());

    // 主线程 lock 期间另一线程分配：不进入主线程计数，也不产生违规。
    std::atomic<int> phase{0};
    std::atomic<bool> done{false};
    std::thread other([&]() {
        while (phase.load(std::memory_order_acquire) == 0) std::this_thread::yield();
        std::vector<int> v(256, 1);
        done.store(!v.empty(), std::memory_order_release);
    });
    det_rt::malloc_guard::reset();
    det_rt::malloc_guard::lock();
    phase.store(1, std::memory_order_release);
    while (!done.load(std::memory_order_acquire)) std::this_thread::yield();
    CHECK(det_rt::malloc_guard::allocations() == 0);
    CHECK(det_rt::malloc_guard::violations() == 0);

    // 本线程在 guard 内分配必须被记为 violation。
    int* volatile p = new int(3);
    CHECK(p != nullptr);
    delete p;
    CHECK(det_rt::malloc_guard::violations() == 1);
    det_rt::malloc_guard::unlock();
    other.join();
    CHECK(!det_rt::malloc_guard::locked());

    // ScopedThreadGuard RAII 自动 lock/unlock。
    det_rt::malloc_guard::reset();
    {
        det_rt::malloc_guard::ScopedThreadGuard guard;
        CHECK(det_rt::malloc_guard::locked());
    }
    CHECK(!det_rt::malloc_guard::locked());
    CHECK(det_rt::malloc_guard::allocations() == 0);
    det_rt::malloc_guard::reset();
}

#define RUN(fn)                          \
    do {                                 \
        const int before = g_failures;   \
        fn();                            \
        if (g_failures == before) std::printf("[PASS] %s\n", #fn); \
    } while (false)

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // 崩溃时也不丢已打印的进度
    std::printf("det-embodied-rt core tests (C++20, no CUDA required)\n");
    RUN(test_arena);
    RUN(test_bump_allocator);
    RUN(test_triple_buffer_semantics);
    RUN(test_triple_buffer_stress);
    RUN(test_jerk_limiter);
    RUN(test_rtc_controller);
    RUN(test_time_contract_50hz);
    RUN(test_late_chunk_rejected);
    RUN(test_old_generation_and_invalid_chunks);
    RUN(test_timeout_and_clock_backwards);
    RUN(test_continuous_vs_outage_timeline);
    RUN(test_paper_exercise_ages);
    RUN(test_kv_pool);
    RUN(test_kv_cow);
    RUN(test_graph_partition);
    RUN(test_sha256);
    RUN(test_replay_verify);
    RUN(test_latency_budget);
    RUN(test_ab_test);
    RUN(test_admission);
    RUN(test_batching);
    RUN(test_calibrate);
    RUN(test_spsc_ring);
    RUN(test_spsc_ring_threads);
    RUN(test_engine_cache);
    RUN(test_pipeline);
    RUN(test_transfer_model);
    RUN(test_parity_gate);
    RUN(test_action_codec);
    RUN(test_arena_alignment);
    RUN(test_jerk_feedforward);
    RUN(test_roofline);
    RUN(test_placement);
    RUN(test_sm_partition_degrade);
    RUN(test_safety_fsm);
    RUN(test_histogram);
    RUN(test_zero_alloc_steady_state);
    RUN(test_malloc_guard_thread_isolation);

    if (g_failures != 0) {
        std::printf("\n%d CHECK(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("\nALL PASS\n");
    return 0;
}
