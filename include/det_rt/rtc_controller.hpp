// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "det_rt/triple_buffer.hpp"

namespace det_rt {

// 低频推理（10–30Hz）→ 高频控制（500Hz–1kHz）的动作块衔接器。
// 三个必须成立的性质：
//   1. 推理期间控制环已经把动作块前缀执行掉了，新块必须从 delay_steps 起，否则会把机器人往回拽；
//   2. 新块没就绪前继续执行旧块，绝不因为"下一块在路上"就停摆；
//   3. 跨块边界用余弦窗口从切换瞬间的实际指令过渡，避免加速度阶跃。
template <std::size_t Dof, std::size_t Horizon, std::size_t BlendTicks = 8>
class RtcController {
public:
    struct Chunk {
        std::uint64_t generation{0};
        std::uint64_t infer_start_ns{0};
        std::uint64_t ready_ns{0};
        std::array<std::array<float, Dof>, Horizon> q{};
    };

    void publish(const Chunk& chunk) noexcept { inbox_.publish(chunk); }

    // 每个控制节拍调用一次。false = 从未有过可用块 / 超时 / 时间戳倒挂，调用方必须刹停。
    bool tick(std::uint64_t now_ns, std::uint64_t period_ns, std::uint64_t timeout_ns,
              std::array<float, Dof>& out) noexcept {
        if (inbox_.consume(pending_)) {  // 直接落到 pending_，少一次 2.8KB 拷贝
            have_pending_ = true;
        }
        if (have_pending_ && now_ns >= pending_.ready_ns) {
            activate(pending_, period_ns);
            have_pending_ = false;
        }

        if (!has_active_) return false;
        if (now_ns - active_.ready_ns > timeout_ns) return false;

        const float alpha =
            blend_ticks_ < BlendTicks
                ? 0.5f * (1.0f - std::cos(3.14159265358979f * static_cast<float>(blend_ticks_) /
                                          static_cast<float>(BlendTicks)))
                : 1.0f;

        for (std::size_t j = 0; j < Dof; ++j) {
            out[j] = alpha * active_.q[cursor_][j] + (1.0f - alpha) * blend_from_[j];
        }
        last_cmd_ = out;
        if (blend_ticks_ < BlendTicks) ++blend_ticks_;
        if (cursor_ + 1 < Horizon) ++cursor_;
        return true;
    }

    std::size_t cursor() const noexcept { return cursor_; }
    std::uint64_t generation() const noexcept { return active_.generation; }
    bool has_active() const noexcept { return has_active_; }

private:
    void activate(const Chunk& chunk, std::uint64_t period_ns) noexcept {
        const std::uint64_t latency =
            chunk.ready_ns > chunk.infer_start_ns ? chunk.ready_ns - chunk.infer_start_ns : 0;
        const std::size_t delay_steps = period_ns == 0 ? 0 : static_cast<std::size_t>(latency / period_ns);
        cursor_ = std::min<std::size_t>(delay_steps, Horizon - 1);  // 冻结已承诺前缀
        active_ = chunk;
        blend_ticks_ = 0;
        has_active_ = true;
        if (!have_command_) {
            last_cmd_ = active_.q[cursor_];
            have_command_ = true;
        }
        blend_from_ = last_cmd_;  // 从切换瞬间的实际指令起过渡，不能拿上一拍输出当基准（会自激）
    }

    WaitFreeTripleBuffer<Chunk> inbox_{};
    Chunk active_{};
    Chunk pending_{};
    std::array<float, Dof> last_cmd_{};
    std::array<float, Dof> blend_from_{};
    std::size_t cursor_{0};
    std::size_t blend_ticks_{0};
    bool has_active_{false};
    bool have_pending_{false};
    bool have_command_{false};
};

}  // namespace det_rt
