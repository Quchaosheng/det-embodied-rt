// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace det_rt {

struct TensorLifespan {
    std::uint32_t id{};
    std::size_t bytes{};
    std::uint32_t birth_step{};
    std::uint32_t death_step{};
};

struct Placement {
    std::uint32_t id{};
    std::size_t offset{};
    std::size_t bytes{};
    std::uint32_t birth_step{};
    std::uint32_t death_step{};
};

struct ArenaPlan {
    std::vector<Placement> placements;
    std::size_t arena_bytes{0};
    std::size_t naive_bytes{0};

    // 相对"每个张量独占一块"的线性累加节省了多少
    double compression() const noexcept {
        return naive_bytes == 0 ? 0.0
                                : 1.0 - static_cast<double>(arena_bytes) / static_cast<double>(naive_bytes);
    }
};

constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

// 生命周期区间按闭区间处理：同一 step 同时活着就不能共用地址
constexpr bool lifetimes_overlap(const TensorLifespan& a, const TensorLifespan& b) noexcept {
    return std::max(a.birth_step, b.birth_step) <= std::min(a.death_step, b.death_step);
}

// 启动期一次性求解：按尺寸降序做区间图着色，每次取最低可容纳地址。
// 只与"时间上重叠"的张量互斥，因此天然保证任意时刻活着的张量地址不冲突。
inline ArenaPlan plan_static_arena(std::span<const TensorLifespan> tensors, std::size_t alignment = 256) {
    ArenaPlan plan;
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) return plan;  // 只接受 2 的幂
    std::vector<TensorLifespan> order(tensors.begin(), tensors.end());
    for (const auto& t : order) plan.naive_bytes += align_up(t.bytes, alignment);
    std::sort(order.begin(), order.end(), [](const TensorLifespan& a, const TensorLifespan& b) {
        if (a.bytes != b.bytes) return a.bytes > b.bytes;
        return a.id < b.id;  // 同尺寸时固定顺序，保证规划可复现
    });

    std::vector<std::pair<std::size_t, std::size_t>> busy;
    busy.reserve(order.size());
    for (const auto& t : order) {
        const std::size_t need = align_up(t.bytes, alignment);
        busy.clear();
        for (const auto& p : plan.placements) {
            if (lifetimes_overlap(t, TensorLifespan{p.id, p.bytes, p.birth_step, p.death_step})) {
                busy.emplace_back(p.offset, p.offset + p.bytes);
            }
        }
        std::sort(busy.begin(), busy.end());

        std::size_t offset = 0;
        for (const auto& range : busy) {
            if (offset + need <= range.first) break;  // 落在空隙里
            if (range.second > offset) offset = align_up(range.second, alignment);
        }
        plan.placements.push_back({t.id, offset, need, t.birth_step, t.death_step});
        plan.arena_bytes = std::max(plan.arena_bytes, offset + need);
    }
    return plan;
}

// 运行期落地：构造时一次分配并向上对齐到 alignment，lock() 之后任何再分配都记违例并返回 nullptr。
class StaticBumpAllocator {
public:
    explicit StaticBumpAllocator(std::size_t capacity_bytes, std::size_t alignment = 256)
        : raw_(capacity_bytes + alignment), capacity_(capacity_bytes) {
        const auto addr = reinterpret_cast<std::uintptr_t>(raw_.data());
        const std::size_t pad = static_cast<std::size_t>((alignment - (addr % alignment)) % alignment);
        base_ = raw_.data() + pad;
    }

    void* allocate(std::size_t bytes, std::size_t alignment = 256) noexcept {
        if (locked_ || alignment == 0 || (alignment & (alignment - 1)) != 0) {
            ++violations_;
            return nullptr;
        }
        const std::size_t start = align_up(cursor_, alignment);
        if (start > capacity_ || bytes > capacity_ - start) {
            ++violations_;
            return nullptr;
        }
        cursor_ = start + bytes;
        high_water_ = cursor_;
        return base_ + start;
    }

    void lock() noexcept { locked_ = true; }
    bool locked() const noexcept { return locked_; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t high_water_mark() const noexcept { return high_water_; }
    std::uint64_t violations() const noexcept { return violations_; }

private:
    std::vector<std::byte> raw_;
    std::byte* base_{nullptr};
    std::size_t capacity_{0};
    std::size_t cursor_{0};
    std::size_t high_water_{0};
    bool locked_{false};
    std::uint64_t violations_{0};
};

}  // namespace det_rt
