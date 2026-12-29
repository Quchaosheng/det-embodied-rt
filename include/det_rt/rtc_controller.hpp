// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "det_rt/triple_buffer.hpp"

namespace det_rt {

// 低频推理（10–30Hz）→ 高频控制（500Hz–1kHz）的动作块衔接器。
//
// 时间契约（完整推导与纸上练习见 docs/ACTION-CONTRACT.md）：
//   1. 策略动作步长 step_period_ns 与伺服周期 servo_period_ns 是两件事。一个策略步
//      s 覆盖 [start + s*step_period, start + (s+1)*step_period)；1ms 伺服拍只是在这个
//      区间里采样。50Hz 策略、50 步/块时，步长 20ms、整块覆盖 1s、最后采样点在 980ms。
//   2. 按"实际应用时刻"选步：s = floor((now - start) / step_period)。晚到 80ms 是过了
//      4 个策略间隔，此时从第 4 步开始，丢掉已经过期的前 4 步；不是把整块丢掉，更不是
//      从第 0 步重放（那会把机器人往回拽）。只凭推理耗时会漏掉采集、排队和交接时间。
//   3. 块有显式有效期：[start, start + steps*step_period + hold_last_ns)。默认
//      hold_last_ns = 0：末步只覆盖自己那一个步长（50Hz 例：980–1000ms），到 end 即过期。
//      旧块不可无限复用，末项不无限保持；确有需要时由生产者显式写 hold_last_ns。
//   4. 块在 ready 时已经失效（ready >= end）→ 按 late 拒收，绝不把 cursor 夹到末项返回。
//      末项钳位不代表仍有效：50 步 × 1ms、延迟 57ms 的块必须以迟到拒收。
//   5. 乱序/重复代次、NaN/Inf、时间戳倒挂、超过 timeout_ns 分别计数并 fail-closed。
//      旧块仍在有效期内时，被拒收的新块不会打断它；旧块过期后没有任何"保持"兜底。
//   6. 所有计数可从 stats() 读取：expected/actual returns、chunk 级拒收原因、拍级失败原因、
//      generation、实际应用的步数与信息年龄，供测试与 demo 断言"下游真的执行了"。
//
// 仍然成立的性质：
//   - 推理期间控制环已经执行掉的前缀不再重放（按实际时刻选步）；
//   - 新块没就绪前，只要旧块仍在有效期内就继续执行；旧块过期后绝不假装正常；
//   - 跨块边界用余弦窗口从切换瞬间的实际指令过渡，避免加速度阶跃。
template <std::size_t Dof, std::size_t Horizon, std::size_t BlendTicks = 8>
class RtcController {
    static_assert(Dof > 0 && Horizon > 0, "Dof 与 Horizon 必须为正");

public:
    struct Chunk {
        std::uint64_t generation{0};       // 输出代次；控制器要求严格递增（首块任意）
        std::uint64_t source_frame_id{0};  // 来源观测帧号，仅用于追溯
        std::uint64_t start_ns{0};         // 第 0 步的参考时刻（观测采集 / 动作起点）
        std::uint64_t step_period_ns{0};   // 策略动作步长；必须 > 0
        std::uint64_t infer_start_ns{0};   // 推理开始时刻（诊断用）；必须 <= ready_ns
        std::uint64_t ready_ns{0};         // 交给控制器的时刻
        std::uint64_t hold_last_ns{0};     // 末步显式保持时长；默认 0 = 不保持
        std::size_t steps{Horizon};        // 有效步数，1..Horizon
        std::array<std::array<float, Dof>, Horizon> q{};
    };

    // 期望 vs 实际：每次 tick() 记一次 expected_returns；返回 true 记一次 actual_returns。
    // 块级拒收原因（late/stale/old/invalid）与拍级失败原因分开计数，排查时能区分
    // "块没来/没就绪" 和 "块来了但契约不允许用"。
    struct Stats {
        std::uint64_t expected_returns{0};
        std::uint64_t actual_returns{0};

        std::uint64_t chunks_received{0};
        std::uint64_t chunks_accepted{0};
        std::uint64_t chunks_rejected_late{0};     // ready 时已过期
        std::uint64_t chunks_rejected_stale{0};    // 超过 timeout_ns
        std::uint64_t chunks_rejected_old{0};      // 代次不递增 / 重复
        std::uint64_t chunks_rejected_invalid{0};  // 字段非法 / NaN / Inf

        std::uint64_t ticks_no_chunk{0};           // 没有可用块，也从未接受过块
        std::uint64_t ticks_not_ready{0};          // 块在途 / 有效期尚未开始
        std::uint64_t ticks_expired{0};            // 有效期结束，无新块接续
        std::uint64_t ticks_stale{0};              // 超过 timeout_ns
        std::uint64_t ticks_late{0};               // 最近一次拒收原因是迟到
        std::uint64_t ticks_invalid{0};            // 块非法或伺服周期非法
        std::uint64_t ticks_clock_backwards{0};    // 时间戳倒挂

        std::uint64_t steps_applied{0};  // 实际应用到的 (generation, step) 数
        std::uint64_t held_ticks{0};     // 落在显式 hold_last_ns 内的拍数
        std::uint64_t last_generation{0};
        std::uint64_t first_applied_ns{0};
        std::uint64_t last_applied_ns{0};
        std::uint64_t first_age_ns{0};  // 首次应用时的信息年龄 = now - start
        std::uint64_t max_age_ns{0};
        std::uint64_t sum_age_ns{0};  // 用于算平均信息年龄；饱和累加
        std::size_t last_step{0};
    };

    void publish(const Chunk& chunk) noexcept { inbox_.publish(chunk); }

    // 每个伺服节拍调用一次。
    //   now_ns          当前单调时刻
    //   servo_period_ns 伺服周期（必须 > 0）；与 chunk.step_period_ns 分离
    //   timeout_ns      从 ready_ns 起额外允许的最长时间；0 = 不设额外上限，只由块有效期决定
    //   out             返回 true 时写入指令；返回 false 时绝不写（fail-closed，调用方必须刹停）
    bool tick(std::uint64_t now_ns, std::uint64_t servo_period_ns, std::uint64_t timeout_ns,
              std::array<float, Dof>& out) noexcept {
        ++stats_.expected_returns;
        if (servo_period_ns == 0) {
            ++stats_.ticks_invalid;
            return false;
        }
        if (have_tick_ && now_ns < last_tick_ns_) {
            ++stats_.ticks_clock_backwards;
            return false;
        }
        have_tick_ = true;
        last_tick_ns_ = now_ns;
        servo_period_ns_ = servo_period_ns;

        take_inbox();

        if (have_pending_) {
            const PendingResult r = consider_pending(now_ns, timeout_ns);
            if (r != PendingResult::Waiting) have_pending_ = false;
        }

        if (!has_active_) {
            if (have_pending_) {
                ++stats_.ticks_not_ready;
            } else {
                switch (last_fail_) {
                    case Fail::Expired: ++stats_.ticks_expired; break;
                    case Fail::Stale: ++stats_.ticks_stale; break;
                    case Fail::Late: ++stats_.ticks_late; break;
                    case Fail::Invalid: ++stats_.ticks_invalid; break;
                    default: ++stats_.ticks_no_chunk; break;
                }
            }
            return false;
        }

        if (now_ns >= active_end_ns_) {
            has_active_ = false;
            last_fail_ = Fail::Expired;
            ++stats_.ticks_expired;
            return false;
        }
        if (timeout_ns != 0 && now_ns - active_.ready_ns > timeout_ns) {
            has_active_ = false;
            last_fail_ = Fail::Stale;
            ++stats_.ticks_stale;
            return false;
        }

        apply(now_ns, out);
        last_fail_ = Fail::None;
        return true;
    }

    std::size_t cursor() const noexcept { return cursor_; }
    std::uint64_t generation() const noexcept { return last_generation_; }
    // 运行时覆盖块间余弦过渡拍数：0 = 关闭过渡（直接采用新块指令），与模板默认值独立。
    // 只影响后续新接受的块；用于 timeline/live 的过渡开/关对比，默认行为不变。
    void set_blend_ticks(std::size_t n) noexcept { blend_limit_ = n; }
    std::size_t blend_ticks_default() const noexcept { return BlendTicks; }
    bool has_active() const noexcept { return has_active_; }
    const Stats& stats() const noexcept { return stats_; }
    std::uint64_t active_end_ns() const noexcept { return has_active_ ? active_end_ns_ : 0; }
    std::uint64_t servo_period_ns() const noexcept { return servo_period_ns_; }

    // 只清计数，不动状态机与代次；用于按时间窗统计（如零分配窗口）。
    void reset_stats() noexcept { stats_ = Stats{}; }

private:
    enum class Fail : std::uint8_t { None, Expired, Stale, Late, Invalid, Old };
    enum class PendingResult : std::uint8_t { Waiting, Accepted, Rejected };

    static constexpr std::uint64_t kMaxTime = std::numeric_limits<std::uint64_t>::max();

    static std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) noexcept {
        return b > kMaxTime - a ? kMaxTime : a + b;
    }

    static std::uint64_t chunk_end_ns(const Chunk& c) noexcept {
        const std::uint64_t span = c.steps > kMaxTime / c.step_period_ns
                                       ? kMaxTime
                                       : static_cast<std::uint64_t>(c.steps) * c.step_period_ns;
        return sat_add(sat_add(c.start_ns, span), c.hold_last_ns);
    }

    static bool is_valid(const Chunk& c) noexcept {
        if (c.step_period_ns == 0) return false;
        if (c.steps == 0 || c.steps > Horizon) return false;
        if (c.ready_ns < c.infer_start_ns) return false;  // 时间戳倒挂
        for (std::size_t s = 0; s < Horizon; ++s) {
            for (std::size_t j = 0; j < Dof; ++j) {
                if (!std::isfinite(c.q[s][j])) return false;
            }
        }
        return true;
    }

    // 当前时刻落在第几步：s = floor((now - start) / step_period)。
    // 显式 hold 区间内 raw >= steps，钳到末步（held 由 is_held 单独统计）。
    static std::size_t select_step(const Chunk& c, std::uint64_t now_ns) noexcept {
        const std::uint64_t raw = (now_ns - c.start_ns) / c.step_period_ns;
        return raw >= c.steps ? c.steps - 1 : static_cast<std::size_t>(raw);
    }

    static bool is_held(const Chunk& c, std::uint64_t now_ns) noexcept {
        return (now_ns - c.start_ns) / c.step_period_ns >= c.steps;
    }

    // 收最新块。等待中的块（例如预取）若被更新代次覆盖，直接用新的；更旧的到达按乱序计。
    void take_inbox() noexcept {
        if (!have_pending_) {
            if (inbox_.consume(pending_)) {
                have_pending_ = true;
                ++stats_.chunks_received;
            }
            return;
        }
        Chunk incoming{};
        if (!inbox_.consume(incoming)) return;
        ++stats_.chunks_received;
        if (incoming.generation > pending_.generation) {
            pending_ = incoming;
        } else {
            ++stats_.chunks_rejected_old;
            last_fail_ = Fail::Old;
        }
    }

    PendingResult consider_pending(std::uint64_t now_ns, std::uint64_t timeout_ns) noexcept {
        if (!is_valid(pending_)) {
            ++stats_.chunks_rejected_invalid;
            last_fail_ = Fail::Invalid;
            return PendingResult::Rejected;
        }
        if (have_generation_ && pending_.generation <= last_generation_) {
            ++stats_.chunks_rejected_old;
            last_fail_ = Fail::Old;
            return PendingResult::Rejected;
        }
        if (now_ns < pending_.ready_ns) return PendingResult::Waiting;
        if (now_ns < pending_.start_ns) return PendingResult::Waiting;  // 预取块：等到起点
        if (timeout_ns != 0 && now_ns - pending_.ready_ns > timeout_ns) {
            ++stats_.chunks_rejected_stale;
            last_fail_ = Fail::Stale;
            return PendingResult::Rejected;
        }
        const std::uint64_t end = chunk_end_ns(pending_);
        if (now_ns >= end) {
            ++stats_.chunks_rejected_late;
            last_fail_ = Fail::Late;
            return PendingResult::Rejected;
        }
        activate(pending_, now_ns, end);
        return PendingResult::Accepted;
    }

    void activate(const Chunk& chunk, std::uint64_t now_ns, std::uint64_t end_ns) noexcept {
        active_ = chunk;
        active_end_ns_ = end_ns;
        has_active_ = true;
        have_generation_ = true;
        last_generation_ = chunk.generation;
        ++stats_.chunks_accepted;
        stats_.last_generation = chunk.generation;
        cursor_ = select_step(chunk, now_ns);
        blend_ticks_ = 0;
        if (!have_command_) {
            last_cmd_ = chunk.q[cursor_];
            have_command_ = true;
        }
        blend_from_ = last_cmd_;  // 从切换瞬间的实际指令起过渡，不拿上一拍输出当基准（会自激）
    }

    void apply(std::uint64_t now_ns, std::array<float, Dof>& out) noexcept {
        const std::size_t step = select_step(active_, now_ns);
        const bool held = is_held(active_, now_ns);

        const float alpha =
            blend_ticks_ < blend_limit_
                ? 0.5F * (1.0F - std::cos(3.14159265358979F * static_cast<float>(blend_ticks_) /
                                          static_cast<float>(blend_limit_)))
                : 1.0F;
        for (std::size_t j = 0; j < Dof; ++j) {
            out[j] = alpha * active_.q[step][j] + (1.0F - alpha) * blend_from_[j];
        }
        last_cmd_ = out;
        if (blend_ticks_ < blend_limit_) ++blend_ticks_;
        cursor_ = step;

        ++stats_.actual_returns;
        stats_.last_generation = active_.generation;
        stats_.last_step = step;
        stats_.last_applied_ns = now_ns;
        const std::uint64_t age = now_ns - active_.start_ns;
        if (stats_.actual_returns == 1) {
            stats_.first_applied_ns = now_ns;
            stats_.first_age_ns = age;
        }
        if (!have_applied_ || step != last_applied_step_ || active_.generation != last_applied_gen_) {
            ++stats_.steps_applied;
            have_applied_ = true;
            last_applied_step_ = step;
            last_applied_gen_ = active_.generation;
        }
        if (held) ++stats_.held_ticks;
        stats_.max_age_ns = std::max(stats_.max_age_ns, age);
        stats_.sum_age_ns = sat_add(stats_.sum_age_ns, age);
    }

    WaitFreeTripleBuffer<Chunk> inbox_{};
    Chunk active_{};
    Chunk pending_{};
    std::array<float, Dof> last_cmd_{};
    std::array<float, Dof> blend_from_{};
    std::size_t cursor_{0};
    std::size_t blend_ticks_{0};
    std::size_t blend_limit_{BlendTicks};
    std::size_t last_applied_step_{0};
    std::uint64_t last_applied_gen_{0};
    std::uint64_t last_generation_{0};
    std::uint64_t active_end_ns_{0};
    std::uint64_t last_tick_ns_{0};
    std::uint64_t servo_period_ns_{0};
    Stats stats_{};
    Fail last_fail_{Fail::None};
    bool has_active_{false};
    bool have_pending_{false};
    bool have_generation_{false};
    bool have_command_{false};
    bool have_tick_{false};
    bool have_applied_{false};
};

}  // namespace det_rt
