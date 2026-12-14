// SPDX-License-Identifier: MIT
// 端到端演示：30Hz 引擎线程 → Wait-Free 三缓冲 → 1kHz 控制环 → 三阶限幅 → 四态看门狗。
// 动作块按 50Hz 策略步长（20ms/步、50 步覆盖 1s）交给控制器；引擎在 1.5 秒后停发，
// 旧块在自己声明的有效期内继续执行，到期即 fail-closed，看门狗走到 ESTOP_LATCHED。
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>

#include "det_rt/engine.hpp"
#include "det_rt/jerk_limiter.hpp"
#include "det_rt/rtc_controller.hpp"
#include "det_rt/safety_fsm.hpp"

namespace {

using Rtc = det_rt::RtcController<det_rt::kActionDof, det_rt::kActionHorizon, 8>;
using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kPeriodNs = 1000000ULL;  // 1kHz
constexpr std::uint64_t kStepNs = 20 * kPeriodNs;  // 50Hz 策略动作步长
constexpr int kTicks = 3000;                     // 3 秒控制环
constexpr int kChunkEvery = 33;                  // 30Hz 推理
constexpr int kChunks = 45;                      // 1.5 秒后引擎停发
constexpr double kDt = 1.0 / 1000.0;

std::uint64_t now_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

}  // namespace

int main() {
    Rtc rtc;
    std::atomic<int> chunks_published{0};
    std::atomic<bool> engine_done{false};

    std::thread engine_thread([&] {
        det_rt::SyntheticEngine engine(10'000'000ULL, 2'000'000ULL);  // 10ms 推理 + 0~2ms 抖动
        const std::uint64_t start = now_ns();
        for (int c = 0; c < kChunks; ++c) {
            const std::uint64_t due =
                start + static_cast<std::uint64_t>(c) * kChunkEvery * kPeriodNs;
            while (now_ns() < due) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            det_rt::ObsFrame obs{};
            obs.frame_id = static_cast<std::uint64_t>(c);
            obs.capture_ns = due;
            det_rt::ActionChunkOut out{};
            if (engine.infer(obs, out)) {
                Rtc::Chunk chunk{};
                chunk.generation = out.generation;
                chunk.source_frame_id = obs.frame_id;
                chunk.start_ns = obs.capture_ns;  // 动作参考时刻 = 观测采集时刻
                chunk.step_period_ns = kStepNs;
                chunk.steps = det_rt::kActionHorizon;
                chunk.infer_start_ns = out.infer_start_ns;
                chunk.ready_ns = out.ready_ns;
                chunk.q = out.q;
                rtc.publish(chunk);
                chunks_published.fetch_add(1, std::memory_order_relaxed);
            }
        }
        engine_done.store(true, std::memory_order_release);
    });

    std::array<det_rt::JerkLimiter, det_rt::kActionDof> limiters{};
    for (auto& l : limiters) l.reset(0.0);
    det_rt::SafetySupervisor supervisor;
    const det_rt::MotionLimits limits{1.2, 6.0, 60.0};

    std::array<float, det_rt::kActionDof> cmd{};
    int ok_ticks = 0;
    int fail_closed = 0;
    double max_acc = 0.0;
    double max_jerk = 0.0;
    std::array<double, det_rt::kActionDof> prev_a{};
    det_rt::SafetyState last_state = det_rt::SafetyState::Nominal;

    auto next = Clock::now();
    for (int i = 0; i < kTicks; ++i) {
        next += std::chrono::nanoseconds(kPeriodNs);
        std::this_thread::sleep_until(next);

        det_rt::SafetyInputs in{};
        in.model_alive = !engine_done.load(std::memory_order_acquire);

        // timeout=0：块的使用上限只由它自己声明的有效期决定（末步覆盖 980–1000ms）
        if (!rtc.tick(now_ns(), kPeriodNs, 0, cmd)) {
            ++fail_closed;
            in.control_ok = false;
            in.stale_ticks = static_cast<std::uint32_t>(fail_closed);
            last_state = supervisor.update(in);
            continue;
        }

        ++ok_ticks;
        in.control_ok = true;
        in.stale_ticks = 0;
        last_state = supervisor.update(in);

        for (std::size_t j = 0; j < det_rt::kActionDof; ++j) {
            double limited = 0.0;
            if (!limiters[j].step(cmd[j], kDt, limits, limited)) continue;
            const double a = limiters[j].acceleration();
            max_acc = std::max(max_acc, std::fabs(a));
            max_jerk = std::max(max_jerk, std::fabs(a - prev_a[j]) / kDt);
            prev_a[j] = a;
        }
    }

    engine_thread.join();

    const auto& st = rtc.stats();
    std::printf("det-embodied-rt 端到端演示（30Hz 引擎 → 1kHz 控制环）\n");
    std::printf("  引擎发块      : %d 块（10ms 推理 + 0~2ms 抖动，1.5s 后停发）\n",
                chunks_published.load());
    std::printf("  控制环        : %d 拍，有效 %d 拍，fail-closed %d 拍（expected %llu / actual %llu）\n",
                kTicks, ok_ticks, fail_closed,
                static_cast<unsigned long long>(st.expected_returns),
                static_cast<unsigned long long>(st.actual_returns));
    std::printf("  时间契约      : 接受 %llu 块 / 拒收 %llu（late %llu, old %llu, invalid %llu），"
                "末代次 %llu，末步 %zu，最大信息年龄 %.1f ms\n",
                static_cast<unsigned long long>(st.chunks_accepted),
                static_cast<unsigned long long>(st.chunks_rejected_late + st.chunks_rejected_old +
                                                st.chunks_rejected_invalid +
                                                st.chunks_rejected_stale),
                static_cast<unsigned long long>(st.chunks_rejected_late),
                static_cast<unsigned long long>(st.chunks_rejected_old),
                static_cast<unsigned long long>(st.chunks_rejected_invalid),
                static_cast<unsigned long long>(st.last_generation), st.last_step,
                static_cast<double>(st.max_age_ns) / 1e6);
    std::printf("  包络实测      : max|a| = %.2f rad/s^2（限 %.1f）  max|Δa|/dt = %.1f rad/s^3（限 %.0f）\n",
                max_acc, limits.amax, max_jerk, limits.jmax);
    std::printf("  末态          : %s（锁存需显式 acknowledge）\n",
                det_rt::safety_state_name(last_state));
    std::printf("  acknowledge() : %s\n", supervisor.acknowledge() ? "成功复位" : "当前无需复位");

    const bool expect_latch = last_state == det_rt::SafetyState::EstopLatched;
    return (fail_closed > 0 && st.expected_returns == static_cast<std::uint64_t>(kTicks) &&
            st.actual_returns == static_cast<std::uint64_t>(ok_ticks) && st.chunks_accepted > 0 &&
            max_acc <= limits.amax + 1e-6 && max_jerk <= limits.jmax * 1.001 &&
            (expect_latch || last_state == det_rt::SafetyState::DampedBrake))
               ? 0
               : 1;
}
