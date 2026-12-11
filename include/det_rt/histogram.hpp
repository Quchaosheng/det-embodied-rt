// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace det_rt {

// 固定窗口精确分位数：样本预分配，record 只写数组；分位数用副本 nth_element 求精确值。
// 不引入 HdrHistogram 依赖；窗口打满后新样本丢弃并计数（宁可少算，不做隐式扩容）。
template <std::size_t Capacity = (1U << 17)>
class FixedHistogram {
public:
    void record(std::uint64_t value) noexcept {
        if (n_ < Capacity) {
            samples_[n_++] = value;
        } else {
            ++dropped_;
        }
    }

    std::size_t count() const noexcept { return n_; }
    std::uint64_t dropped() const noexcept { return dropped_; }

    std::uint64_t max() const noexcept {
        std::uint64_t m = 0;
        for (std::size_t i = 0; i < n_; ++i) m = std::max(m, samples_[i]);
        return m;
    }

    std::uint64_t quantile(double q) noexcept {
        if (n_ == 0) return 0;
        const double clamped = q <= 0.0 ? 0.0 : (q >= 1.0 ? 1.0 : q);
        std::copy_n(samples_.begin(), n_, scratch_.begin());
        const std::size_t k = std::min(n_ - 1, static_cast<std::size_t>(clamped * static_cast<double>(n_)));
        std::nth_element(scratch_.begin(), scratch_.begin() + static_cast<std::ptrdiff_t>(k),
                         scratch_.begin() + static_cast<std::ptrdiff_t>(n_));
        return scratch_[k];
    }

    void reset() noexcept {
        n_ = 0;
        dropped_ = 0;
    }

private:
    std::array<std::uint64_t, Capacity> samples_{};
    std::array<std::uint64_t, Capacity> scratch_{};
    std::size_t n_{0};
    std::uint64_t dropped_{0};
};

}  // namespace det_rt
