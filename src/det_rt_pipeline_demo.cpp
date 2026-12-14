// SPDX-License-Identifier: MIT
// 端到端决策链演示：把 7 个模块串成一次真实的多帧闭环。
//
//   预算(latency_budget) → 准入(admission) → 批处理(batching)
//   → 分区(graph_partition) → 传输模型(transfer_model)
//   → 量化(action_codec) → 门禁(parity) → 控制环(rtc_controller + jerk + safety)
//
// 每一步都是真算的，不是打印假数据。输出是一张"每帧发生了什么"的表 + 汇总统计。
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <numeric>
#include <vector>

#include "det_rt/action_codec.hpp"
#include "det_rt/admission.hpp"
#include "det_rt/batching.hpp"
#include "det_rt/graph_partition.hpp"
#include "det_rt/latency_budget.hpp"
#include "det_rt/parity.hpp"
#include "det_rt/rtc_controller.hpp"
#include "det_rt/transfer_model.hpp"

namespace {

using Rtc = det_rt::RtcController<14, 50, 8>;
constexpr std::uint64_t kPeriodNs = 1000000ULL;  // 1kHz

// 由帧号确定性地造一批动作块，保证每次跑出来一样
void make_chunk(Rtc::Chunk& c, std::uint64_t frame) {
    c.generation = frame + 1;
    c.source_frame_id = frame;
    c.start_ns = frame * 33 * kPeriodNs;   // 观测采集 / 动作参考时刻
    c.step_period_ns = kPeriodNs;          // 1kHz 策略：每步 1ms，50 步覆盖 50ms
    c.steps = 50;
    c.infer_start_ns = c.start_ns;
    c.ready_ns = c.infer_start_ns + 10 * kPeriodNs;
    for (std::size_t s = 0; s < 50; ++s) {
        for (std::size_t j = 0; j < 14; ++j) {
            c.q[s][j] = static_cast<float>(0.4 * std::sin(0.05 * static_cast<double>(frame) +
                                                          0.02 * static_cast<double>(s) +
                                                          0.1 * static_cast<double>(j)));
        }
    }
}

}  // namespace

int main() {
    std::printf("=== det-embodied-rt 端到端决策链 ===\n\n");

    // ---------- 1. 传输模型：从实测点拟合 ----------
    std::vector<det_rt::TransferSample> samples;
    for (std::uint64_t bytes : {1ULL << 20, 1ULL << 24, 1ULL << 26}) {
        samples.push_back({bytes, 5.0 + 5e-5 * static_cast<double>(bytes)});  // 5us + 20GB/s
    }
    const auto tm = det_rt::fit_transfer(samples);
    std::printf("[1 传输模型] 固定开销 %.1f us + 每字节 %.3e us（等效 %.0f GB/s）\n", tm.fixed_us,
                tm.per_byte_us, tm.gbs);

    // ---------- 2. 图分区：用拟合出的带宽当传输成本 ----------
    const std::vector<det_rt::OpNode> ops = {
        {0, true, 120.0, 12.0, 256ULL << 20}, {1, true, 90.0, 9.0, 256ULL << 20},
        {2, false, 15.0, 0.0, 0},             {3, true, 60.0, 25.0, 64ULL << 20},
        {4, true, 60.0, 24.0, 64ULL << 20},   {5, true, 60.0, 23.0, 64ULL << 20},
        {6, false, 8.0, 0.0, 0},
    };
    const std::vector<std::uint64_t> edges = {2ULL << 20, 1ULL << 20, 8ULL << 20,
                                              1ULL << 20, 1ULL << 20, 1ULL << 20};
    det_rt::PartitionConfig pcfg{};
    pcfg.transfer_gbs = tm.gbs;
    pcfg.launch_overhead_us = 5.0;
    pcfg.accel_mem_budget = 1ULL << 30;
    const auto plan = det_rt::partition(ops, edges, pcfg);
    double cpu_only = 0.0;
    for (const auto& o : ops) cpu_only += o.cpu_us;
    std::printf("[2 图分区  ] %zu 段（加速器 %zu 个算子 / CPU %zu 个），估计 %.1f us vs 全 CPU %.1f us\n\n",
                plan.segments.size(), plan.accel_ops, plan.cpu_ops, plan.total_us, cpu_only);

    // ---------- 3. 历史样本：满配 10ms、降级 4ms ----------
    det_rt::ModeSamples hist;
    hist.full_ns.assign(200, 10000000);
    hist.reduced_ns.assign(200, 4000000);
    for (std::size_t i = 0; i < 200; ++i) {
        if (i % 100 == 5) hist.full_ns[i] = 14000000;   // 1% 的帧满配有尖峰
        if (i % 100 == 15) hist.reduced_ns[i] = 9000000; // 1% 的帧降级有尖峰（与上错开）
    }

    // ---------- 4. 逐帧跑决策链 ----------
    std::printf("%-5s %-12s %-10s %-8s %-9s %-8s %s\n", "帧", "剩余预算us", "准入", "量化误", "门禁",
                "控制环", "说明");
    std::printf("%s\n", std::string(78, '-').c_str());

    Rtc rtc;
    std::array<float, 14> cmd{};
    std::vector<float> ref_actions;
    std::vector<float> quant_actions;
    std::vector<std::int16_t> qbuf(700);
    std::vector<float> back(700);

    std::size_t run_full = 0;
    std::size_t run_reduced = 0;
    std::size_t rejected = 0;
    std::size_t parity_pass = 0;
    std::size_t parity_fail = 0;
    std::size_t control_ok = 0;
    double worst_quant_err = 0.0;

    constexpr int kFrames = 40;
    for (int f = 0; f < kFrames; ++f) {
        // 剩余预算：模拟周期抖动，第 12/13/28 帧被挤压
        const bool squeezed = (f == 12 || f == 13 || f == 28);
        const bool starved = (f == 30);
        const std::uint64_t remaining = starved ? 1000000ULL : (squeezed ? 4500000ULL : 20000000ULL);

        det_rt::AdmissionInput ain{};
        ain.remaining_ns = remaining;
        ain.queue_depth = 1;
        ain.safety = 1.0;
        ain.quantile = 0.5;  // 用中位数预测：P99 太保守，会把所有请求都拒掉
        const auto dec = det_rt::admit(hist, ain);

        if (dec.action == det_rt::AdmissionAction::Reject) {
            ++rejected;
            std::printf("%-5d %-12.1f %-10s %-8s %-9s %-8s %s\n", f,
                        static_cast<double>(remaining) / 1000.0,
                        det_rt::admission_action_name(dec.action), "-", "-", "-", "预算不足，拒绝");
            continue;
        }
        if (dec.action == det_rt::AdmissionAction::RunFull) {
            ++run_full;
        } else {
            ++run_reduced;
        }

        // 造动作块 + 量化
        Rtc::Chunk chunk{};
        make_chunk(chunk, static_cast<std::uint64_t>(f));
        ref_actions.assign(700, 0.0F);
        for (std::size_t s = 0; s < 50; ++s) {
            for (std::size_t j = 0; j < 14; ++j) ref_actions[s * 14 + j] = chunk.q[s][j];
        }
        const auto qp = det_rt::choose_quant_params(ref_actions);
        if (!det_rt::quantize(ref_actions, qbuf, qp)) continue;
        det_rt::dequantize(qbuf, back, qp);

        const auto roundtrip = det_rt::measure_roundtrip_error(ref_actions);
        worst_quant_err = std::max(worst_quant_err, roundtrip);

        // 门禁：量化前后是否等价
        const auto rep = det_rt::compare_actions(ref_actions, back,
                                                 {static_cast<float>(det_rt::quant_error_bound(qp) * 2.0),
                                                  0.01, 0.9999});
        if (rep.verdict == det_rt::ParityVerdict::Pass) {
            ++parity_pass;
        } else {
            ++parity_fail;
        }

        // 控制环真的跑一拍
        rtc.publish(chunk);
        const bool ok = rtc.tick(chunk.ready_ns, kPeriodNs, 0, cmd);
        if (ok) ++control_ok;

        if (f < 8 || squeezed) {
            std::printf("%-5d %-12.1f %-10s %-8.4f %-9s %-8s %s\n", f,
                        static_cast<double>(remaining) / 1000.0,
                        det_rt::admission_action_name(dec.action), roundtrip, det_rt::parity_verdict_name(rep.verdict),
                        ok ? "ok" : "fail", squeezed ? "带宽被挤压，走降级" : "");
        }
    }

    // ---------- 5. 批处理：EDF vs FIFO ----------
    // 前两个请求：长而宽松 排在 短而紧急 前面 —— FIFO 会把急的拖过截止时间
    std::vector<det_rt::BatchRequest> reqs = {
        {0, 0, 5000000ULL, 400000ULL},  // 长、宽松，排在前面
        {1, 0, 350000ULL, 150000ULL},   // 中等、很急，排在后面
        {2, 0, 6000000ULL, 80000ULL},
        {3, 0, 7000000ULL, 60000ULL},
    };
    const auto fifo = det_rt::schedule_batches(reqs, 1, 0, det_rt::BatchPolicy::Fifo);
    const auto edf = det_rt::schedule_batches(reqs, 1, 0, det_rt::BatchPolicy::Edf);

    // ---------- 6. 汇总 ----------
    std::printf("\n=== 汇总 ===\n");
    std::printf("  帧数            %d（满配 %zu / 降级 %zu / 拒绝 %zu）\n", kFrames, run_full, run_reduced,
                rejected);
    std::printf("  量化最大往返误差 %.6f（上界 %.6f）\n", worst_quant_err,
                det_rt::quant_error_bound(det_rt::choose_quant_params(ref_actions)));
    std::printf("  门禁            Pass %zu / Fail %zu\n", parity_pass, parity_fail);
    const auto& rtc_stats = rtc.stats();
    std::printf("  控制环          成功 %zu 拍（expected %llu / actual %llu，末代次 %llu）\n",
                control_ok, static_cast<unsigned long long>(rtc_stats.expected_returns),
                static_cast<unsigned long long>(rtc_stats.actual_returns),
                static_cast<unsigned long long>(rtc_stats.last_generation));
    std::printf("  批处理 miss     FIFO %zu / EDF %zu（批次数 %zu / %zu）\n", fifo.missed, edf.missed,
                fifo.batches.size(), edf.batches.size());
    std::printf("  端到端 P99      %.1f us（各段相加口径 %.1f us）\n",
                static_cast<double>(det_rt::end_to_end_quantile({hist.full_ns, hist.reduced_ns}, 0.99)) / 1000.0,
                static_cast<double>(det_rt::naive_sum_quantiles({hist.full_ns, hist.reduced_ns}, 0.99)) / 1000.0);

    const bool healthy = rejected > 0 && parity_pass > 0 && control_ok > 0 && edf.missed <= fifo.missed &&
                         worst_quant_err <= det_rt::quant_error_bound(det_rt::choose_quant_params(ref_actions)) * 2.0;
    std::printf("\n%s\n", healthy ? "决策链自检通过" : "决策链自检失败");
    return healthy ? 0 : 1;
}
