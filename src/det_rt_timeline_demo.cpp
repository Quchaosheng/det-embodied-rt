// SPDX-License-Identifier: MIT
// 确定性时间线演示：50Hz 策略（动作步长 20ms）、50 步/块（覆盖 1s）、1kHz 伺服、推理 80ms。
//
// 两条时间线用同一套参数、同一个控制器，只差"断供后还有没有新块"：
//   A 持续供给：每 920ms 请求下一块（1s 覆盖 - 80ms 推理），下一块恰好在前一块到期的 1000ms ready；
//   B 中途断供：只发前两块，之后不再发块；旧块到期即 fail-closed，不保持末项、不复用旧块。
// 另附拒收矩阵：57ms/50×1ms 迟到、50Hz ready=1000ms 迟到、旧代次、NaN、显式 hold。
//
// 全部按虚拟时间推进，不读墙钟、不用随机数；每次运行输出完全一致。
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "det_rt/rtc_controller.hpp"

namespace {

using Rtc = det_rt::RtcController<14, 50, 8>;

constexpr std::uint64_t kServoNs = 1000000ULL;  // 1kHz 伺服周期
constexpr std::uint64_t kStepNs = 20 * kServoNs;  // 50Hz 策略动作步长
constexpr std::uint64_t kLatencyNs = 80 * kServoNs;  // 推理 + 交接延迟
constexpr std::uint64_t kSupplyMs = 920;              // 持续供给的请求间隔
constexpr std::uint64_t kTicks = 3000;                // 3 秒 = 3000 个伺服拍
constexpr std::size_t kHorizon = 50;

struct ChunkPlan {
    std::uint64_t start_ms;
};

Rtc::Chunk make_chunk(std::uint64_t generation, std::uint64_t start_ns, std::uint64_t step_ns,
                      std::uint64_t latency_ns, std::size_t steps, std::uint64_t hold_ns = 0) {
    Rtc::Chunk c{};
    c.generation = generation;
    c.source_frame_id = generation == 0 ? 0 : generation - 1;
    c.start_ns = start_ns;
    c.step_period_ns = step_ns;
    c.infer_start_ns = start_ns;
    c.ready_ns = start_ns + latency_ns;
    c.hold_last_ns = hold_ns;
    c.steps = steps;
    for (std::size_t s = 0; s < kHorizon; ++s) {
        for (std::size_t j = 0; j < 14; ++j) {
            c.q[s][j] = static_cast<float>(s) + 0.01F * static_cast<float>(j);
        }
    }
    return c;
}

struct Event {
    std::uint64_t t_ms{0};
    std::uint64_t generation{0};
    std::size_t step{0};
    std::uint64_t age_ms{0};
};

struct TimelineRun {
    Rtc::Stats stats{};
    std::array<Event, 256> events{};
    std::size_t event_count{0};
    std::array<std::uint64_t, 4> four_step_ages_ms{0, 0, 0, 0};
    std::uint64_t four_step_count{0};
    std::uint64_t downstream_commands{0};
    std::uint64_t nonfinite_commands{0};
};

// 确定性仿真：t=0 起每 1ms 一个伺服拍；块只在 ready 时才交给控制器（真实引擎线程的行为）。
TimelineRun run_timeline(const std::vector<ChunkPlan>& plans, bool continuous) {
    TimelineRun run;
    Rtc rtc;
    std::array<float, 14> out{};
    std::size_t next = 0;
    std::size_t last_step = 0;
    std::uint64_t last_gen = 0;
    bool have_applied = false;
    const std::size_t total_plans = continuous ? plans.size() : (plans.size() < 2 ? plans.size() : 2);

    for (std::uint64_t t = 0; t < kTicks; ++t) {
        const std::uint64_t now = t * kServoNs;
        while (next < total_plans && (plans[next].start_ms * kServoNs + kLatencyNs) <= now) {
            rtc.publish(make_chunk(next + 1, plans[next].start_ms * kServoNs, kStepNs, kLatencyNs,
                                   kHorizon));
            ++next;
        }
        const bool ok = rtc.tick(now, kServoNs, 0, out);
        if (ok) {
            ++run.downstream_commands;
            bool finite = true;
            for (float v : out) finite = finite && std::isfinite(v);
            if (!finite) ++run.nonfinite_commands;
        }
        const auto& st = rtc.stats();
        if (ok && (!have_applied || st.last_step != last_step || st.last_generation != last_gen)) {
            const std::uint64_t start_ms = plans[st.last_generation - 1].start_ms;
            Event e{};
            e.t_ms = t;
            e.generation = st.last_generation;
            e.step = st.last_step;
            e.age_ms = t - start_ms;
            if (run.event_count < run.events.size()) run.events[run.event_count++] = e;
            if (run.four_step_count < 4) {
                run.four_step_ages_ms[run.four_step_count] = e.age_ms;
            }
            ++run.four_step_count;
            last_step = st.last_step;
            last_gen = st.last_generation;
            have_applied = true;
        }
    }
    run.stats = rtc.stats();
    return run;
}

void print_event(const Event& e) {
    std::printf("    t=%4llu ms  gen=%llu  step=%2zu  age=%4llu ms\n",
                static_cast<unsigned long long>(e.t_ms),
                static_cast<unsigned long long>(e.generation), e.step,
                static_cast<unsigned long long>(e.age_ms));
}

bool check(bool cond, const char* what) {
    if (!cond) std::printf("  [FAIL] %s\n", what);
    return cond;
}

}  // namespace

int main() {
    std::printf("=== det-embodied-rt 时间契约时间线（确定性仿真，无墙钟/随机） ===\n");
    std::printf("参数：50Hz 策略（步长 20ms）、50 步/块（覆盖 1s）、1kHz 伺服、推理 80ms、默认 hold=0\n\n");

    bool ok = true;

    // ---------- A. 持续供给 ----------
    const std::vector<ChunkPlan> continuous_plans = {
        {0}, {kSupplyMs}, {2 * kSupplyMs}, {3 * kSupplyMs}};
    const TimelineRun a = run_timeline(continuous_plans, true);
    std::printf("[A 持续供给] 每 920ms 请求一块，ready=请求+80ms；下一块恰好在前一块到期时 ready\n");
    std::printf("  前四步（观测@0ms 的块在 80ms 就绪后）：\n");
    for (std::size_t i = 0; i < 4 && i < a.event_count; ++i) print_event(a.events[i]);
    std::printf("    -> 首次使用年龄 %llu ms，四步平均 %llu ms\n",
                static_cast<unsigned long long>(a.four_step_ages_ms[0]),
                static_cast<unsigned long long>((a.four_step_ages_ms[0] + a.four_step_ages_ms[1] +
                                                 a.four_step_ages_ms[2] + a.four_step_ages_ms[3]) /
                                                4));
    // 找到第 1 块末步与第 2 块首次应用，展示 980/999/1000ms 边界
    for (std::size_t i = 0; i < a.event_count; ++i) {
        if (a.events[i].generation == 1 && a.events[i].step == 49) print_event(a.events[i]);
        if (a.events[i].generation == 2 && a.events[i].step == 4) {
            std::printf("    t=%4llu ms  <- 旧块到期边界 (1000ms)，新块同一刻接续\n",
                        static_cast<unsigned long long>(a.events[i].t_ms));
            print_event(a.events[i]);
            break;
        }
    }
    std::printf("  结果：expected=%llu actual=%llu no_chunk=%llu not_ready=%llu expired=%llu "
                "accepted=%llu rejected=%llu\n",
                static_cast<unsigned long long>(a.stats.expected_returns),
                static_cast<unsigned long long>(a.stats.actual_returns),
                static_cast<unsigned long long>(a.stats.ticks_no_chunk),
                static_cast<unsigned long long>(a.stats.ticks_not_ready),
                static_cast<unsigned long long>(a.stats.ticks_expired),
                static_cast<unsigned long long>(a.stats.chunks_accepted),
                static_cast<unsigned long long>(a.stats.chunks_rejected_late +
                                                a.stats.chunks_rejected_stale +
                                                a.stats.chunks_rejected_old +
                                                a.stats.chunks_rejected_invalid));
    std::printf("        下游确认：收到 %llu 条有限指令（=actual），应用 %llu 个策略步，"
                "末代次=%llu，末次应用=%llu ms，最大信息年龄=%llu ms，held=%llu\n\n",
                static_cast<unsigned long long>(a.downstream_commands),
                static_cast<unsigned long long>(a.stats.steps_applied),
                static_cast<unsigned long long>(a.stats.last_generation),
                static_cast<unsigned long long>(a.stats.last_applied_ns / kServoNs),
                static_cast<unsigned long long>(a.stats.max_age_ns / kServoNs),
                static_cast<unsigned long long>(a.stats.held_ticks));

    ok = check(a.stats.expected_returns == kTicks, "A expected=3000") && ok;
    ok = check(a.stats.actual_returns == 2920, "A actual=2920") && ok;
    ok = check(a.stats.ticks_no_chunk == 80, "A 启动 80 拍 no_chunk") && ok;
    ok = check(a.stats.ticks_expired == 0, "A 零过期") && ok;
    ok = check(a.stats.chunks_accepted == 4, "A 接受 4 块") && ok;
    ok = check(a.stats.steps_applied == 146, "A 应用 146 个策略步") && ok;
    ok = check(a.four_step_ages_ms[0] == 80 && a.four_step_ages_ms[1] == 100 &&
                   a.four_step_ages_ms[2] == 120 && a.four_step_ages_ms[3] == 140,
               "A 四步年龄 80/100/120/140") &&
         ok;
    ok = check(a.stats.first_age_ns == 80 * kServoNs, "A 首次年龄 80ms") && ok;
    ok = check(a.stats.max_age_ns == 999 * kServoNs, "A 最大信息年龄 999ms") && ok;
    ok = check(a.stats.last_generation == 4 && a.stats.last_applied_ns == 2999 * kServoNs,
               "A 末代次/末次应用") &&
         ok;
    ok = check(a.downstream_commands == a.stats.actual_returns && a.nonfinite_commands == 0,
               "A 下游指令数=actual 且全部有限") &&
         ok;

    // ---------- B. 中途断供 ----------
    const std::vector<ChunkPlan> outage_plans = {{0}, {kSupplyMs}};
    const TimelineRun b = run_timeline(outage_plans, false);
    std::printf("[B 中途断供] 只发前两块（0ms、920ms 请求），之后不再发块\n");
    std::printf("  块 1（gen=1, start=0ms）用到 999ms；块 2（gen=2, start=920ms）1000ms 接续，用到 1919ms\n");
    std::printf("  1920ms 起旧块到期：1920–2999ms 共 1080 拍 fail-closed；不保持末项、不复用旧块\n");
    std::printf("  结果：expected=%llu actual=%llu no_chunk=%llu expired=%llu accepted=%llu "
                "steps_applied=%llu\n",
                static_cast<unsigned long long>(b.stats.expected_returns),
                static_cast<unsigned long long>(b.stats.actual_returns),
                static_cast<unsigned long long>(b.stats.ticks_no_chunk),
                static_cast<unsigned long long>(b.stats.ticks_expired),
                static_cast<unsigned long long>(b.stats.chunks_accepted),
                static_cast<unsigned long long>(b.stats.steps_applied));
    std::printf("        下游确认：收到 %llu 条有限指令（=actual），末代次=%llu，末步=%zu，"
                "末次应用=%llu ms，最大信息年龄=%llu ms，held=%llu\n\n",
                static_cast<unsigned long long>(b.downstream_commands),
                static_cast<unsigned long long>(b.stats.last_generation), b.stats.last_step,
                static_cast<unsigned long long>(b.stats.last_applied_ns / kServoNs),
                static_cast<unsigned long long>(b.stats.max_age_ns / kServoNs),
                static_cast<unsigned long long>(b.stats.held_ticks));

    ok = check(b.stats.expected_returns == kTicks, "B expected=3000") && ok;
    ok = check(b.stats.actual_returns == 1840, "B actual=1840") && ok;
    ok = check(b.stats.ticks_no_chunk == 80, "B 启动 80 拍 no_chunk") && ok;
    ok = check(b.stats.ticks_expired == 1080, "B 过期 1080 拍") && ok;
    ok = check(b.stats.chunks_accepted == 2, "B 接受 2 块") && ok;
    ok = check(b.stats.steps_applied == 92, "B 应用 92 个策略步") && ok;
    ok = check(b.stats.last_generation == 2 && b.stats.last_step == 49 &&
                   b.stats.last_applied_ns == 1919 * kServoNs,
               "B 末代次/末步/末次应用") &&
         ok;
    ok = check(b.stats.held_ticks == 0, "B 默认不保持末项") && ok;
    ok = check(b.stats.expected_returns ==
                   b.stats.actual_returns + b.stats.ticks_no_chunk + b.stats.ticks_expired,
               "B expected = actual + no_chunk + expired") &&
         ok;
    ok = check(b.downstream_commands == b.stats.actual_returns && b.nonfinite_commands == 0,
               "B 下游指令数=actual 且全部有限") &&
         ok;

    // ---------- C. 拒收矩阵 ----------
    std::printf("[C 拒收矩阵]\n");
    std::array<float, 14> out{};
    out.fill(-1.0F);

    // C1: 50 步 × 1ms、延迟 57ms → ready 已过终点(50ms)，整块 late 拒收，不返回末项
    {
        Rtc rtc;
        rtc.publish(make_chunk(1, 0, kServoNs, 57 * kServoNs, 50));
        bool returned = false;
        for (int k = 0; k < 10; ++k) {
            returned = rtc.tick((57 + static_cast<std::uint64_t>(k)) * kServoNs, kServoNs, 0, out) ||
                       returned;
        }
        const auto& st = rtc.stats();
        std::printf("  C1 50步×1ms 延迟57ms：actual=%llu rejected_late=%llu ticks_late=%llu "
                    "（旧实现会夹到第49步并返回末项）\n",
                    static_cast<unsigned long long>(st.actual_returns),
                    static_cast<unsigned long long>(st.chunks_rejected_late),
                    static_cast<unsigned long long>(st.ticks_late));
        ok = check(!returned && st.actual_returns == 0 && st.chunks_rejected_late == 1 &&
                       st.ticks_late == 10,
                   "C1 57ms 迟到块拒收且不返回末项") &&
             ok;
    }
    // C2: 50Hz 块 ready=1000ms 恰好在有效期终点 → late
    {
        Rtc rtc;
        rtc.publish(make_chunk(1, 0, kStepNs, 1000 * kServoNs, 50));
        const bool returned = rtc.tick(1000 * kServoNs, kServoNs, 0, out);
        std::printf("  C2 50Hz 块 ready=1000ms：returned=%s rejected_late=%llu\n",
                    returned ? "true" : "false",
                    static_cast<unsigned long long>(rtc.stats().chunks_rejected_late));
        ok = check(!returned && rtc.stats().chunks_rejected_late == 1 &&
                       rtc.stats().actual_returns == 0,
                   "C2 50Hz 1000ms 迟到块拒收") &&
             ok;
    }
    // C3: 乱序旧代次：gen=2 有效时到达 gen=1 → 拒收，继续用 gen=2
    {
        Rtc rtc;
        rtc.publish(make_chunk(2, 0, kStepNs, kLatencyNs, 50));
        rtc.tick(80 * kServoNs, kServoNs, 0, out);
        rtc.publish(make_chunk(1, 0, kStepNs, 100 * kServoNs, 50));
        const bool returned = rtc.tick(100 * kServoNs, kServoNs, 0, out);
        std::printf("  C3 旧代次 gen=1 在 gen=2 之后到达：returned=%s rejected_old=%llu 当前代次=%llu\n",
                    returned ? "true" : "false",
                    static_cast<unsigned long long>(rtc.stats().chunks_rejected_old),
                    static_cast<unsigned long long>(rtc.generation()));
        ok = check(returned && rtc.stats().chunks_rejected_old == 1 && rtc.generation() == 2,
                   "C3 旧代次拒收且旧块继续") &&
             ok;
    }
    // C4: NaN 无效值：gen=3 带 NaN → invalid 拒收，继续用 gen=2
    {
        Rtc rtc;
        rtc.publish(make_chunk(2, 0, kStepNs, kLatencyNs, 50));
        rtc.tick(80 * kServoNs, kServoNs, 0, out);
        Rtc::Chunk bad = make_chunk(3, 0, kStepNs, 100 * kServoNs, 50);
        bad.q[5][2] = std::nanf("");
        rtc.publish(bad);
        const bool returned = rtc.tick(100 * kServoNs, kServoNs, 0, out);
        std::printf("  C4 NaN 块：returned=%s rejected_invalid=%llu 当前代次=%llu\n",
                    returned ? "true" : "false",
                    static_cast<unsigned long long>(rtc.stats().chunks_rejected_invalid),
                    static_cast<unsigned long long>(rtc.generation()));
        ok = check(returned && rtc.stats().chunks_rejected_invalid == 1 &&
                       rtc.generation() == 2,
                   "C4 NaN 块拒收且旧块继续") &&
             ok;
    }
    // C5: 末项保持规则：默认 hold=0 → 1000ms 过期；显式 hold_last_ns=20ms → 1000–1019ms 可保持
    {
        Rtc def;
        def.publish(make_chunk(1, 0, kStepNs, kLatencyNs, 50));
        bool def_ok = true;
        for (std::uint64_t t = 80; t <= 999; ++t) {
            def_ok = def.tick(t * kServoNs, kServoNs, 0, out) && def_ok;
        }
        const bool def_expired = !def.tick(1000 * kServoNs, kServoNs, 0, out);

        Rtc held;
        held.publish(make_chunk(1, 0, kStepNs, kLatencyNs, 50, 20 * kServoNs));
        bool held_ok = true;
        for (std::uint64_t t = 80; t <= 1019; ++t) {
            held_ok = held.tick(t * kServoNs, kServoNs, 0, out) && held_ok;
        }
        const bool held_expired = !held.tick(1020 * kServoNs, kServoNs, 0, out);
        std::printf("  C5 末项保持：默认 hold=0 在 1000ms 过期=%s；显式 hold=20ms 保持 %llu 拍、1020ms 过期=%s\n",
                    def_expired ? "true" : "false",
                    static_cast<unsigned long long>(held.stats().held_ticks),
                    held_expired ? "true" : "false");
        ok = check(def_ok && def_expired && def.stats().held_ticks == 0, "C5 默认不保持末项") && ok;
        ok = check(held_ok && held_expired && held.stats().held_ticks == 20 &&
                       held.stats().steps_applied == 46,
                   "C5 显式 hold 才保持 20 拍") &&
             ok;
    }

    std::printf("\n%s\n", ok ? "时间契约自检通过" : "时间契约自检失败");
    return ok ? 0 : 1;
}
