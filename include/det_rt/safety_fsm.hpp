// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

namespace det_rt {

enum class SafetyState : std::uint8_t { Nominal, Extrapolate, DampedBrake, EstopLatched };

inline const char* safety_state_name(SafetyState s) noexcept {
    switch (s) {
        case SafetyState::Nominal: return "NOMINAL";
        case SafetyState::Extrapolate: return "EXTRAPOLATE";
        case SafetyState::DampedBrake: return "DAMPED_BRAKE";
        case SafetyState::EstopLatched: return "ESTOP_LATCHED";
    }
    return "UNKNOWN";
}

struct SafetyInputs {
    bool control_ok{true};    // 本周期拿到了合法指令
    bool model_alive{true};   // 推理侧心跳未丢
    std::uint32_t stale_ticks{0};
    std::uint32_t stale_limit{10};
};

// 四态 Fail-Closed 看门狗：只能单向升级到 ESTOP_LATCHED，退出必须显式 acknowledge。
class SafetySupervisor {
public:
    SafetyState update(const SafetyInputs& in) noexcept {
        switch (state_) {
            case SafetyState::EstopLatched:
                return state_;
            case SafetyState::Nominal:
                if (!in.model_alive) {
                    state_ = SafetyState::DampedBrake;
                } else if (!in.control_ok) {
                    state_ = SafetyState::Extrapolate;
                }
                break;
            case SafetyState::Extrapolate:
                if (!in.model_alive) {
                    state_ = SafetyState::DampedBrake;
                } else if (in.control_ok) {
                    state_ = SafetyState::Nominal;
                } else if (in.stale_ticks >= in.stale_limit) {
                    state_ = SafetyState::DampedBrake;
                }
                break;
            case SafetyState::DampedBrake:
                if (!in.model_alive && in.stale_ticks >= 2U * in.stale_limit) {
                    state_ = SafetyState::EstopLatched;
                } else if (in.control_ok && in.model_alive) {
                    state_ = SafetyState::Nominal;
                }
                break;
        }
        return state_;
    }

    bool acknowledge() noexcept {
        if (state_ != SafetyState::EstopLatched) return false;
        state_ = SafetyState::Nominal;
        return true;
    }

    SafetyState state() const noexcept { return state_; }

private:
    SafetyState state_{SafetyState::Nominal};
};

}  // namespace det_rt
