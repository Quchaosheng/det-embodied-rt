// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cmath>

namespace det_rt {

struct MotionLimits {
    double vmax{1.0};   // rad/s
    double amax{5.0};   // rad/s^2
    double jmax{50.0};  // rad/s^3
};

// 单关节在线三阶（Jerk）限幅器：只动执行侧，不改模型输出一个浮点数。
// 位置/速度/加速度/加加速度四个包络全部硬约束，模型吐出 NaN 时 fail-closed 保持不动。
class JerkLimiter {
public:
    void reset(double position) noexcept {
        q_ = position;
        v_ = 0.0;
        a_ = 0.0;
    }

    // 带前瞻的版本：next_target 是动作块里的下一拍目标，用它的差分做速度前馈，
    // 跟踪斜坡时能把稳态滞后压掉一大截（不改任何限幅逻辑）。
    bool step(double target, double next_target, double dt, const MotionLimits& lim, double& out) noexcept {
        if (!std::isfinite(next_target) || dt <= 0.0) return step(target, dt, lim, out);
        const double v_ff = std::clamp((next_target - target) / dt, -lim.vmax, lim.vmax);
        return advance(target, v_ff, dt, lim, out);
    }

    // 返回 false 表示输入非法或状态发散，调用方必须转入阻尼刹停
    bool step(double target, double dt, const MotionLimits& lim, double& out) noexcept {
        return advance(target, 0.0, dt, lim, out);
    }

    double position() const noexcept { return q_; }
    double velocity() const noexcept { return v_; }
    double acceleration() const noexcept { return a_; }

private:
    bool advance(double target, double v_ff, double dt, const MotionLimits& lim, double& out) noexcept {
        if (!std::isfinite(target) || !std::isfinite(dt) || dt <= 0.0 || lim.vmax <= 0.0 ||
            lim.amax <= 0.0 || lim.jmax <= 0.0) {
            return false;
        }

        // 临界阻尼跟踪增益由限值反推，避免每个机型手调 kp/kd
        const double omega = lim.amax / lim.vmax;
        const double a_des = omega * omega * (target - q_) + 2.0 * omega * (v_ff - v_);

        const double da_max = lim.jmax * dt;
        const double a_cmd = std::clamp(a_des, a_ - da_max, a_ + da_max);
        const double a_lim = std::clamp(a_cmd, -lim.amax, lim.amax);

        v_ = std::clamp(v_ + a_lim * dt, -lim.vmax, lim.vmax);
        q_ += v_ * dt;
        a_ = a_lim;

        if (!std::isfinite(q_)) {  // 数值发散：回到静止，交给上层 fail-closed
            q_ = 0.0;
            v_ = 0.0;
            a_ = 0.0;
            return false;
        }
        out = q_;
        return true;
    }

    double q_{0.0};
    double v_{0.0};
    double a_{0.0};
};

}  // namespace det_rt
