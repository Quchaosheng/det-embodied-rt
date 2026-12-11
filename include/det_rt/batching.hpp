// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace det_rt {

// 连续批处理（continuous batching）调度器。
//
// 参照 TensorRT-LLM / vLLM 的 in-flight batching：请求按到达顺序进队，
// 每一轮把"当前已到达"的请求拼成一个 batch 一起前向，跑完立刻开下一轮，
// 不等整批凑满——这就是 continuous 的含义。
//
// 代价模型（故意简单，便于对照）：一个 batch 的耗时 = 固定开销 + 该批里最慢那个请求的工作量。
// 也就是说批内是并行的，批间是串行的。真实推理里这个"最慢那个"取决于序列长度，
// 但结构一样。
//
// 排序策略：FIFO 按到达时间，EDF 按截止时间。EDF 在超载时表现更好，
// 但两个都不做准入——准入是 admission.hpp 的事，这里只管排。
enum class BatchPolicy : std::uint8_t { Fifo, Edf };

inline const char* batch_policy_name(BatchPolicy p) noexcept { return p == BatchPolicy::Fifo ? "FIFO" : "EDF"; }

struct BatchRequest {
    std::uint64_t id{0};
    std::uint64_t arrival_ns{0};
    std::uint64_t deadline_ns{0};
    std::uint64_t work_ns{0};  // 单独跑需要多久
};

struct ScheduledBatch {
    std::vector<std::uint64_t> ids;
    std::uint64_t start_ns{0};
    std::uint64_t finish_ns{0};
};

struct BatchPlan {
    std::vector<ScheduledBatch> batches;
    std::size_t missed{0};          // 完成时间晚于截止时间的请求数
    std::uint64_t makespan_ns{0};   // 全部跑完的时刻
    bool valid{false};
};

inline BatchPlan schedule_batches(std::vector<BatchRequest> requests, std::size_t max_batch,
                                  std::uint64_t batch_overhead_ns, BatchPolicy policy) {
    BatchPlan plan;
    if (requests.empty()) {  // 空输入是合法输入，不是错误
        plan.valid = true;
        return plan;
    }
    if (max_batch == 0) return plan;
    std::sort(requests.begin(), requests.end(),
              [](const BatchRequest& a, const BatchRequest& b) { return a.arrival_ns < b.arrival_ns; });

    std::size_t next = 0;
    std::uint64_t now = requests.front().arrival_ns;

    while (next < requests.size()) {
        // 当前时刻已到达的请求
        std::vector<std::size_t> ready;
        for (std::size_t i = next; i < requests.size() && requests[i].arrival_ns <= now; ++i) ready.push_back(i);
        if (ready.empty()) {  // 没有可跑的，跳到下一个到达时刻
            now = requests[next].arrival_ns;
            continue;
        }

        if (policy == BatchPolicy::Edf) {
            std::stable_sort(ready.begin(), ready.end(), [&](std::size_t a, std::size_t b) {
                return requests[a].deadline_ns < requests[b].deadline_ns;
            });
        }
        const std::size_t take = std::min(max_batch, ready.size());
        std::uint64_t slowest = 0;
        ScheduledBatch batch;
        batch.start_ns = now;
        for (std::size_t k = 0; k < take; ++k) {
            const auto& r = requests[ready[k]];
            batch.ids.push_back(r.id);
            slowest = std::max(slowest, r.work_ns);
        }
        batch.finish_ns = now + batch_overhead_ns + slowest;
        now = batch.finish_ns;
        plan.batches.push_back(batch);

        for (std::size_t k = 0; k < take; ++k) {
            if (batch.finish_ns > requests[ready[k]].deadline_ns) ++plan.missed;
        }
        // 被选中的请求不能重复入队：把它们从待处理区间里摘掉
        std::vector<std::size_t> chosen(ready.begin(), ready.begin() + static_cast<std::ptrdiff_t>(take));
        std::vector<BatchRequest> remaining;
        remaining.reserve(requests.size());
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const bool taken = std::find(chosen.begin(), chosen.end(), i) != chosen.end();
            if (!taken) remaining.push_back(requests[i]);
        }
        requests.swap(remaining);
        next = 0;
        if (requests.empty()) break;
    }

    plan.makespan_ns = now;
    plan.valid = true;
    return plan;
}

}  // namespace det_rt
