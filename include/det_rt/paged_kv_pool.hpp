// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace det_rt {

// 定长块前缀 KV 复用池：块大小固定、存储构造期一次分配，
// 命中即复用，满则淘汰最久未用的槽位。稳态不碰堆。
class PrefixKvPool {
public:
    PrefixKvPool(std::size_t slots, std::size_t tokens_per_slot, std::size_t bytes_per_token)
        : slots_(slots),
          bytes_per_slot_(tokens_per_slot * bytes_per_token),
          storage_(slots * tokens_per_slot * bytes_per_token),
          keys_(slots, kEmpty),
          stamp_(slots, 0U),
          live_(slots, false) {}

    bool lookup(std::uint64_t key) noexcept {
        // ponytail: 线性探测；槽位超过 4096 时换成开放寻址表
        for (std::size_t i = 0; i < slots_; ++i) {
            if (live_[i] && keys_[i] == key) {
                stamp_[i] = ++clock_;
                ++hits_;
                return true;
            }
        }
        ++misses_;
        return false;
    }

    void insert(std::uint64_t key) noexcept {
        std::size_t victim = 0;
        for (std::size_t i = 0; i < slots_; ++i) {
            if (!live_[i]) {
                victim = i;
                break;
            }
            if (stamp_[i] < stamp_[victim]) victim = i;
        }
        if (live_[victim]) ++evictions_;
        keys_[victim] = key;
        stamp_[victim] = ++clock_;
        live_[victim] = true;
    }

    std::uint8_t* slot_data(std::size_t slot) noexcept { return storage_.data() + slot * bytes_per_slot_; }
    std::size_t bytes_per_slot() const noexcept { return bytes_per_slot_; }
    std::size_t capacity() const noexcept { return slots_; }
    std::uint64_t hits() const noexcept { return hits_; }
    std::uint64_t misses() const noexcept { return misses_; }
    std::uint64_t evictions() const noexcept { return evictions_; }

private:
    static constexpr std::uint64_t kEmpty = ~0ULL;

    std::size_t slots_;
    std::size_t bytes_per_slot_;
    std::vector<std::uint8_t> storage_;
    std::vector<std::uint64_t> keys_;
    std::vector<std::uint64_t> stamp_;
    std::vector<bool> live_;
    std::uint64_t clock_{0};
    std::uint64_t hits_{0};
    std::uint64_t misses_{0};
    std::uint64_t evictions_{0};
};

}  // namespace det_rt
