// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace det_rt {

// 定长块 KV 池：块是物理单位，前缀是逻辑单位。
// 三种状态：Free（没内容）、Cached（有内容、无人引用，可被淘汰复用）、InUse（refcount > 0）。
// 同一个前缀被多次请求时共享同一块（refcount++），引用归零不立刻回收——留在缓存里等下一次命中，
// 只有没有空闲块时才按 LRU 淘汰。存储构造期一次分配，稳态零分配。
class PagedKvPool {
public:
    static constexpr std::uint32_t kInvalid = 0xFFFFFFFFu;

    PagedKvPool(std::size_t blocks, std::size_t tokens_per_block, std::size_t bytes_per_token)
        : blocks_(blocks),
          bytes_per_block_(tokens_per_block * bytes_per_token),
          storage_(blocks * tokens_per_block * bytes_per_token),
          ref_(blocks, 0U),
          state_(blocks, State::Free),
          next_free_(blocks, kInvalid),
          key_(blocks, 0U),
          has_key_(blocks, false),
          stamp_(blocks, 0U) {
        for (std::size_t i = 0; i < blocks_; ++i) {
            next_free_[i] = (i + 1 < blocks_) ? static_cast<std::uint32_t>(i + 1) : kInvalid;
        }
        free_head_ = blocks_ == 0 ? kInvalid : 0U;
        free_count_ = blocks_;
    }

    // 取一个前缀块：命中共享块（refcount++），否则分配空闲块，最后才淘汰最久未用的缓存块。
    std::uint32_t acquire(std::uint64_t prefix_hash) noexcept {
        for (std::size_t i = 0; i < blocks_; ++i) {
            if (has_key_[i] && key_[i] == prefix_hash) {
                ++hits_;
                stamp_[i] = ++clock_;
                ++ref_[i];
                if (state_[i] == State::Cached) {
                    state_[i] = State::InUse;
                    --cached_count_;
                }
                return static_cast<std::uint32_t>(i);
            }
        }
        ++misses_;

        std::uint32_t block = take_free();
        if (block == kInvalid) block = evict_lru();
        if (block == kInvalid) {
            ++oom_;
            return kInvalid;
        }

        key_[block] = prefix_hash;
        has_key_[block] = true;
        ref_[block] = 1;
        state_[block] = State::InUse;
        stamp_[block] = ++clock_;
        return block;
    }

    // 归还引用；归零后进 Cached（可命中、可淘汰），不直接回 free list。
    bool release(std::uint32_t block) noexcept {
        if (block >= blocks_ || ref_[block] == 0) return false;
        if (--ref_[block] > 0) return true;
        state_[block] = State::Cached;
        ++cached_count_;
        stamp_[block] = ++clock_;
        return true;
    }

    std::uint8_t* block_data(std::uint32_t block) noexcept {
        return block < blocks_ ? storage_.data() + static_cast<std::size_t>(block) * bytes_per_block_ : nullptr;
    }

    std::uint32_t refcount(std::uint32_t block) const noexcept { return block < blocks_ ? ref_[block] : 0U; }
    std::size_t block_count() const noexcept { return blocks_; }
    std::size_t block_bytes() const noexcept { return bytes_per_block_; }
    std::size_t free_blocks() const noexcept { return free_count_; }
    std::size_t cached_blocks() const noexcept { return cached_count_; }
    std::uint64_t hits() const noexcept { return hits_; }
    std::uint64_t misses() const noexcept { return misses_; }
    std::uint64_t evictions() const noexcept { return evictions_; }
    std::uint64_t oom() const noexcept { return oom_; }

private:
    enum class State : std::uint8_t { Free, Cached, InUse };

    std::uint32_t take_free() noexcept {
        if (free_head_ == kInvalid) return kInvalid;
        const std::uint32_t block = free_head_;
        free_head_ = next_free_[block];
        next_free_[block] = kInvalid;
        --free_count_;
        return block;
    }

    std::uint32_t evict_lru() noexcept {
        std::uint32_t victim = kInvalid;
        for (std::size_t i = 0; i < blocks_; ++i) {
            if (state_[i] != State::Cached) continue;
            if (victim == kInvalid || stamp_[i] < stamp_[victim]) victim = static_cast<std::uint32_t>(i);
        }
        if (victim == kInvalid) return kInvalid;
        ++evictions_;
        --cached_count_;
        has_key_[victim] = false;
        ref_[victim] = 0;
        return victim;
    }

    std::size_t blocks_;
    std::size_t bytes_per_block_;
    std::vector<std::uint8_t> storage_;
    std::vector<std::uint32_t> ref_;
    std::vector<State> state_;
    std::vector<std::uint32_t> next_free_;
    std::uint32_t free_head_{kInvalid};
    std::size_t free_count_{0};
    std::size_t cached_count_{0};

    // 前缀索引：每块最多挂一个前缀，线性扫（块数上百以内够用）
    std::vector<std::uint64_t> key_;
    std::vector<bool> has_key_;
    std::vector<std::uint64_t> stamp_;
    std::uint64_t clock_{0};

    std::uint64_t hits_{0};
    std::uint64_t misses_{0};
    std::uint64_t evictions_{0};
    std::uint64_t oom_{0};
};

}  // namespace det_rt
