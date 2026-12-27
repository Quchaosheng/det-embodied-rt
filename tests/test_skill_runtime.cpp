// SPDX-License-Identifier: MIT
// 跨环境智能体执行运行时（CUA + RUA）单测：确定性 fake backend，无线程/模型/硬件/墙钟。
// 覆盖：有界 FIFO 队列、提交/排队/运行三处 deadline 边界（now >= deadline 即过期）、
// 取消与过期必须等后端确认、取消送达重试、重复 request_id 去重、后端失败后调度器继续、
// 记录/事件有界与淘汰窗口、迟到/不匹配/非法报告被忽略、确认丢失时不自动重放，
// 以及 SkillRequest.domain（ComputerUse/RobotUse/默认 Unspecified）与终态 SkillResult 的跨环境审计。
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <vector>

#include "det_rt/skill_runtime.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;
int g_groups = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            std::printf("[FAIL] %s:%d  %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                    \
        }                                                                    \
    } while (false)

using det_rt::SkillCancelCause;
using det_rt::SkillCancelStatus;
using det_rt::SkillDomain;
using det_rt::SkillEventKind;
using det_rt::SkillReportKind;
using det_rt::SkillState;
using det_rt::SkillSubmitStatus;

struct FakeBackend final : det_rt::SkillBackend {
    struct StartCall {
        std::uint64_t request_id = 0;
        std::uint64_t skill_id = 0;
        std::uint64_t deadline_ns = 0;
        SkillDomain domain = SkillDomain::Unspecified;
    };

    std::vector<StartCall> starts;
    std::vector<std::uint64_t> cancels;
    std::vector<std::uint64_t> reject_start_ids;  // 仅这些 request_id 的 start() 返回 false
    bool accept_start = true;
    bool accept_cancel = true;

    bool start(const det_rt::SkillRequest& request) noexcept override {
        starts.push_back(StartCall{request.request_id, request.skill_id, request.deadline_ns, request.domain});
        if (!accept_start) return false;
        for (std::uint64_t id : reject_start_ids) {
            if (id == request.request_id) return false;
        }
        return true;
    }

    bool request_cancel(std::uint64_t request_id) noexcept override {
        cancels.push_back(request_id);
        return accept_cancel;
    }

    std::size_t start_count(std::uint64_t request_id) const {
        std::size_t count = 0;
        for (const StartCall& call : starts) {
            if (call.request_id == request_id) ++count;
        }
        return count;
    }
};

det_rt::SkillRequest req(std::uint64_t id, std::uint64_t deadline_ns, std::uint64_t skill_id = 1,
                         SkillDomain domain = SkillDomain::Unspecified) {
    det_rt::SkillRequest r;
    r.request_id = id;
    r.skill_id = skill_id;
    r.deadline_ns = deadline_ns;
    r.domain = domain;
    return r;
}

det_rt::SkillReport rep(std::uint64_t id, SkillReportKind kind, std::int32_t code = 0) {
    det_rt::SkillReport r;
    r.request_id = id;
    r.kind = kind;
    r.code = code;
    return r;
}

template <typename Runtime>
std::size_t event_count_of(const Runtime& rt, SkillEventKind kind, std::uint64_t request_id) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < rt.event_count(); ++i) {
        if (rt.event(i).kind == kind && rt.event(i).request_id == request_id) ++count;
    }
    return count;
}

template <typename Runtime>
bool last_event_is(const Runtime& rt, SkillEventKind kind, std::uint64_t request_id) {
    if (rt.event_count() == 0) return false;
    const det_rt::SkillEvent& e = rt.event(rt.event_count() - 1);
    return e.kind == kind && e.request_id == request_id;
}

void test_submit_tick_complete_lifecycle() {
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);

    CHECK(rt.submit(req(1, 1000, 7), 100) == SkillSubmitStatus::Accepted);
    const det_rt::SkillRecord* rec = rt.find(1);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->request.request_id == 1);
        CHECK(rec->request.skill_id == 7);
        CHECK(rec->request.deadline_ns == 1000);
        CHECK(rec->state == SkillState::Queued);
        CHECK(rec->submitted_ns == 100);
        CHECK(rec->started_ns == 0);
        CHECK(rec->finished_ns == 0);
        CHECK(rec->cancel_cause == SkillCancelCause::None);
        CHECK(!rec->cancel_delivered);
        CHECK(!det_rt::is_terminal(rec->state));
        CHECK(rec->terminal_seq == 0);
    }
    CHECK(rt.queued() == 1);
    CHECK(rt.in_flight() == nullptr);
    CHECK(backend.starts.empty());
    CHECK(backend.cancels.empty());
    CHECK(rt.event_count() == 1);
    CHECK(rt.event(0).kind == SkillEventKind::Accepted);
    CHECK(rt.event(0).request_id == 1);
    CHECK(rt.event(0).at_ns == 100);
    CHECK(rt.event(0).seq == 1);

    rt.tick(100);
    rec = rt.find(1);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::Running);
        CHECK(rec->started_ns == 100);
        CHECK(rec->finished_ns == 0);
        CHECK(rt.in_flight() == rec);
    }
    CHECK(rt.queued() == 0);
    CHECK(backend.starts.size() == 1);
    if (backend.starts.size() == 1) {
        CHECK(backend.starts[0].request_id == 1);
        CHECK(backend.starts[0].skill_id == 7);
        CHECK(backend.starts[0].deadline_ns == 1000);
    }
    CHECK(rt.event_count() == 2);
    CHECK(rt.event(1).kind == SkillEventKind::Started);
    CHECK(rt.event(1).request_id == 1);
    CHECK(rt.event(1).seq == 2);

    rt.tick(150);  // 在途期间重复 tick 不重复 start
    CHECK(backend.starts.size() == 1);
    CHECK(rt.event_count() == 2);

    CHECK(rt.report(rep(1, SkillReportKind::Completed, 42), 150));
    rec = rt.find(1);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::Completed);
        CHECK(rec->finished_ns == 150);
        CHECK(rec->result_code == 42);
        CHECK(det_rt::is_terminal(rec->state));
        CHECK(rec->terminal_seq == 1);
        CHECK(rec->cancel_cause == SkillCancelCause::None);
    }
    CHECK(rt.in_flight() == nullptr);
    CHECK(rt.queued() == 0);
    CHECK(backend.cancels.empty());
    CHECK(rt.event_count() == 3);
    CHECK(rt.event(2).kind == SkillEventKind::Completed);
    CHECK(rt.event(2).code == 42);
    CHECK(rt.event(2).at_ns == 150);

    CHECK(!rt.report(rep(1, SkillReportKind::Completed, 42), 160));  // 终态后的重复报告被忽略
    rec = rt.find(1);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::Completed);
        CHECK(rec->finished_ns == 150);
        CHECK(rec->result_code == 42);
    }
    CHECK(rt.event_count() == 4);
    CHECK(last_event_is(rt, SkillEventKind::ReportIgnored, 1));
}

void test_submit_deadline_boundary_and_rejections() {
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);

    CHECK(rt.submit(req(1, 100), 100) == SkillSubmitStatus::Expired);  // now == deadline 即过期
    CHECK(rt.find(1) == nullptr);
    CHECK(rt.queued() == 0);
    CHECK(backend.starts.empty());
    CHECK(rt.event_count() == 1);
    CHECK(rt.event(0).kind == SkillEventKind::RejectedExpired);
    CHECK(rt.event(0).request_id == 1);
    CHECK(rt.event(0).at_ns == 100);

    CHECK(rt.submit(req(2, 100), 101) == SkillSubmitStatus::Expired);  // now > deadline
    CHECK(rt.submit(req(3, 0), 0) == SkillSubmitStatus::Expired);      // deadline 0
    CHECK(rt.find(2) == nullptr);
    CHECK(rt.find(3) == nullptr);
    CHECK(rt.queued() == 0);
    CHECK(backend.starts.empty());

    CHECK(rt.submit(req(4, 100), 99) == SkillSubmitStatus::Accepted);  // deadline 前 1ns 仍可入队
    CHECK(rt.queued() == 1);
    CHECK(backend.starts.empty());  // submit 不启动

    // 被拒绝且从未入队的 id 不进入去重表：修正 deadline 后可重新提交
    CHECK(rt.submit(req(1, 500), 99) == SkillSubmitStatus::Accepted);
    const det_rt::SkillRecord* rec = rt.find(1);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::Queued);
        CHECK(rec->submitted_ns == 99);
        CHECK(rec->request.deadline_ns == 500);
    }
    CHECK(rt.queued() == 2);

    rt.tick(99);
    CHECK(backend.starts.size() == 1);
    CHECK(backend.start_count(4) == 1);
    CHECK(backend.start_count(1) == 0);
    CHECK(backend.start_count(2) == 0);
    CHECK(backend.start_count(3) == 0);

    // id 0 也是合法 request_id
    FakeBackend zero_backend;
    det_rt::SkillRuntime<> zero_rt(zero_backend);
    CHECK(zero_rt.submit(req(0, 50), 0) == SkillSubmitStatus::Accepted);
    zero_rt.tick(0);
    CHECK(zero_rt.find(0) != nullptr);
    CHECK(zero_rt.in_flight() != nullptr && zero_rt.in_flight()->request.request_id == 0);
    CHECK(zero_rt.report(rep(0, SkillReportKind::Completed, 9), 10));
    CHECK(zero_rt.find(0) != nullptr && zero_rt.find(0)->state == SkillState::Completed);
    CHECK(zero_rt.find(0) != nullptr && zero_rt.find(0)->result_code == 9);
}

void test_bounded_fifo_queue_and_rejection_precedence() {
    FakeBackend backend;
    det_rt::SkillRuntime<2, 4, 64> rt(backend);  // 排队容量 2，在途不占队列

    CHECK(rt.submit(req(1, 1000), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(2, 1100), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.queued() == 2);
    CHECK(rt.submit(req(3, 1000), 0) == SkillSubmitStatus::QueueFull);  // 队列满显式拒绝
    CHECK(rt.find(3) == nullptr);
    CHECK(rt.queued() == 2);
    CHECK(backend.starts.empty());
    CHECK(last_event_is(rt, SkillEventKind::RejectedQueueFull, 3));

    CHECK(rt.submit(req(1, 1200), 0) == SkillSubmitStatus::Duplicate);  // 重复优先于队列满
    CHECK(rt.find(1) != nullptr);
    if (rt.find(1) != nullptr) CHECK(rt.find(1)->request.deadline_ns == 1000);
    CHECK(last_event_is(rt, SkillEventKind::RejectedDuplicate, 1));
    CHECK(rt.queued() == 2);

    CHECK(rt.submit(req(4, 0), 0) == SkillSubmitStatus::Expired);  // 已过期优先于队列满
    CHECK(rt.find(4) == nullptr);
    CHECK(last_event_is(rt, SkillEventKind::RejectedExpired, 4));

    rt.tick(0);
    CHECK(backend.starts.size() == 1);
    if (backend.starts.size() == 1) CHECK(backend.starts[0].request_id == 1);
    CHECK(rt.queued() == 1);  // [2]
    const det_rt::SkillRecord* rec = rt.in_flight();
    CHECK(rec != nullptr && rec->state == SkillState::Running && rec->request.request_id == 1);

    CHECK(rt.submit(req(4, 2000), 0) == SkillSubmitStatus::Accepted);  // 在途不占排队容量：现有 1 个排队
    CHECK(rt.submit(req(5, 2000), 0) == SkillSubmitStatus::QueueFull);
    CHECK(rt.queued() == 2);  // [2, 4]
    CHECK(rt.find(4) != nullptr && rt.find(4)->state == SkillState::Queued);

    rt.tick(0);  // 在途不结束时不再派发
    CHECK(backend.starts.size() == 1);

    CHECK(rt.report(rep(1, SkillReportKind::Completed, 0), 10));
    rt.tick(10);
    CHECK(rt.queued() == 1);  // [4]
    CHECK(backend.starts.size() == 2);
    if (backend.starts.size() == 2) CHECK(backend.starts[1].request_id == 2);
    CHECK(rt.find(2) != nullptr && rt.find(2)->state == SkillState::Running);

    CHECK(rt.report(rep(2, SkillReportKind::Completed, 0), 20));
    rt.tick(20);
    CHECK(rt.queued() == 0);
    CHECK(backend.starts.size() == 3);
    if (backend.starts.size() == 3) CHECK(backend.starts[2].request_id == 4);
    CHECK(rt.find(4) != nullptr && rt.find(4)->state == SkillState::Running);

    // 重复 + 已过期同时成立时 Duplicate 优先；submit 不推进其他请求的时间状态
    FakeBackend b2;
    det_rt::SkillRuntime<2, 4, 64> rt2(b2);
    CHECK(rt2.submit(req(1, 50), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt2.submit(req(1, 50), 50) == SkillSubmitStatus::Duplicate);
    CHECK(rt2.find(1) != nullptr && rt2.find(1)->state == SkillState::Queued);
    CHECK(rt2.find(1) != nullptr && rt2.find(1)->finished_ns == 0);
    rt2.tick(50);
    CHECK(rt2.find(1) != nullptr && rt2.find(1)->state == SkillState::Expired);
    CHECK(b2.starts.empty());
}

void test_queued_expiry_never_reaches_backend() {
    // A. 空闲时队首在 now == deadline 到期：不派发，同一拍派发后面仍有效的项
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);
    CHECK(rt.submit(req(10, 100), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(11, 500), 0) == SkillSubmitStatus::Accepted);
    rt.tick(100);
    const det_rt::SkillRecord* expired = rt.find(10);
    CHECK(expired != nullptr);
    if (expired != nullptr) {
        CHECK(expired->state == SkillState::Expired);
        CHECK(expired->finished_ns == 100);
        CHECK(expired->started_ns == 0);
        CHECK(expired->result_code == 0);
        CHECK(det_rt::is_terminal(expired->state));
    }
    const det_rt::SkillRecord* next = rt.find(11);
    CHECK(next != nullptr);
    if (next != nullptr) {
        CHECK(next->state == SkillState::Running);
        CHECK(next->started_ns == 100);
    }
    CHECK(backend.starts.size() == 1);
    CHECK(backend.start_count(10) == 0);
    CHECK(backend.start_count(11) == 1);
    CHECK(rt.queued() == 0);
    CHECK(rt.event_count() == 4);
    CHECK(rt.event(2).kind == SkillEventKind::Expired);
    CHECK(rt.event(2).request_id == 10);
    CHECK(rt.event(3).kind == SkillEventKind::Started);
    CHECK(rt.event(3).request_id == 11);

    // B. 在途运行期间，排队项按自己的 deadline 过期（不是只检查队首）
    FakeBackend b2;
    det_rt::SkillRuntime<> rt2(b2);
    CHECK(rt2.submit(req(20, 400), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt2.submit(req(21, 1000), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt2.submit(req(22, 500), 0) == SkillSubmitStatus::Accepted);
    rt2.tick(0);
    CHECK(rt2.queued() == 2);
    rt2.tick(499);
    CHECK(rt2.find(22) != nullptr && rt2.find(22)->state == SkillState::Queued);
    CHECK(rt2.queued() == 2);
    rt2.tick(500);
    CHECK(rt2.find(22) != nullptr && rt2.find(22)->state == SkillState::Expired);
    CHECK(rt2.find(22) != nullptr && rt2.find(22)->finished_ns == 500);
    CHECK(rt2.find(21) != nullptr && rt2.find(21)->state == SkillState::Queued);
    CHECK(rt2.queued() == 1);
    CHECK(b2.starts.size() == 1);
    CHECK(b2.start_count(22) == 0);
    CHECK(rt2.report(rep(20, SkillReportKind::Completed, 0), 610));
    rt2.tick(610);
    CHECK(rt2.queued() == 0);
    CHECK(b2.starts.size() == 2);
    CHECK(b2.start_count(21) == 1);
    CHECK(b2.start_count(22) == 0);

    // C. 空闲且队列中多项过期：全部清掉，只派发仍有效的最早项
    FakeBackend b3;
    det_rt::SkillRuntime<> rt3(b3);
    CHECK(rt3.submit(req(30, 300), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt3.submit(req(31, 100), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt3.submit(req(32, 200), 0) == SkillSubmitStatus::Accepted);
    rt3.tick(250);
    CHECK(rt3.find(31) != nullptr && rt3.find(31)->state == SkillState::Expired);
    CHECK(rt3.find(32) != nullptr && rt3.find(32)->state == SkillState::Expired);
    CHECK(rt3.find(30) != nullptr && rt3.find(30)->state == SkillState::Running);
    CHECK(rt3.queued() == 0);
    CHECK(b3.starts.size() == 1);
    CHECK(b3.start_count(30) == 1);
    CHECK(b3.start_count(31) == 0);
    CHECK(b3.start_count(32) == 0);
}

void test_running_expiry_requires_backend_confirmation() {
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);
    CHECK(rt.submit(req(30, 1000), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(31, 10'000), 0) == SkillSubmitStatus::Accepted);
    rt.tick(0);
    rt.tick(999);  // deadline 前 1ns：不取消
    CHECK(backend.cancels.empty());
    const det_rt::SkillRecord* rec = rt.find(30);
    CHECK(rec != nullptr && rec->state == SkillState::Running);

    rt.tick(1000);  // now == deadline：请求取消，但绝不直接终态
    rec = rt.find(30);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::CancelRequested);
        CHECK(!det_rt::is_terminal(rec->state));
        CHECK(rec->cancel_cause == SkillCancelCause::Deadline);
        CHECK(rec->cancel_delivered);
        CHECK(rec->finished_ns == 0);
        CHECK(rec->terminal_seq == 0);
    }
    CHECK(backend.cancels.size() == 1);
    if (backend.cancels.size() == 1) CHECK(backend.cancels[0] == 30);
    CHECK(backend.starts.size() == 1);
    CHECK(rt.queued() == 1);
    CHECK(rt.find(31) != nullptr && rt.find(31)->state == SkillState::Queued);
    CHECK(event_count_of(rt, SkillEventKind::CancelRequested, 30) == 1);
    CHECK(event_count_of(rt, SkillEventKind::CancelDelivered, 30) == 1);

    // 取消已送达后不重复发送；未确认期间不派发下一个
    rt.tick(1100);
    rt.tick(2000);
    CHECK(backend.cancels.size() == 1);
    CHECK(backend.starts.size() == 1);
    CHECK(rt.find(31) != nullptr && rt.find(31)->state == SkillState::Queued);
    CHECK(rt.find(30) != nullptr && rt.find(30)->state == SkillState::CancelRequested);
    CHECK(rt.find(30) != nullptr && !det_rt::is_terminal(rt.find(30)->state));

    // 等待确认期间重复提交同一 id 也不得再次启动/覆盖记录
    CHECK(rt.submit(req(30, 99'999, 55), 2000) == SkillSubmitStatus::Duplicate);
    CHECK(backend.start_count(30) == 1);
    CHECK(rt.find(30) != nullptr && rt.find(30)->state == SkillState::CancelRequested);
    CHECK(rt.find(30) != nullptr && rt.find(30)->request.skill_id == 1);

    // 后端确认停止：Deadline 原因记 Expired；确认前不派发 31
    CHECK(rt.report(rep(30, SkillReportKind::Canceled, 0), 2100));
    rec = rt.find(30);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::Expired);
        CHECK(rec->finished_ns == 2100);
        CHECK(rec->cancel_cause == SkillCancelCause::Deadline);
        CHECK(det_rt::is_terminal(rec->state));
    }
    CHECK(rt.in_flight() == nullptr);
    CHECK(backend.starts.size() == 1);
    CHECK(rt.find(31) != nullptr && rt.find(31)->state == SkillState::Queued);

    rt.tick(2100);
    CHECK(rt.find(31) != nullptr && rt.find(31)->state == SkillState::Running);
    CHECK(backend.starts.size() == 2);
    if (backend.starts.size() == 2) CHECK(backend.starts[1].request_id == 31);

    // 迟到报告不得改写已终态记录，也不影响当前在途
    CHECK(!rt.report(rep(30, SkillReportKind::Completed, 1), 2200));
    CHECK(rt.find(30) != nullptr && rt.find(30)->state == SkillState::Expired);
    CHECK(rt.find(30) != nullptr && rt.find(30)->result_code == 0);
    CHECK(rt.find(31) != nullptr && rt.find(31)->state == SkillState::Running);
    CHECK(last_event_is(rt, SkillEventKind::ReportIgnored, 30));
}

void test_cancel_user_queued_and_delivery_retry() {
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);
    CHECK(rt.submit(req(40, 10'000), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(41, 10'000), 0) == SkillSubmitStatus::Accepted);
    rt.tick(0);

    CHECK(rt.cancel(999, 5) == SkillCancelStatus::NotFound);
    CHECK(rt.cancel(40, 10) == SkillCancelStatus::Requested);
    const det_rt::SkillRecord* rec = rt.find(40);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::CancelRequested);
        CHECK(rec->cancel_cause == SkillCancelCause::User);
        CHECK(rec->cancel_delivered);
        CHECK(!det_rt::is_terminal(rec->state));
        CHECK(rec->finished_ns == 0);
    }
    CHECK(backend.cancels.size() == 1);
    if (backend.cancels.size() == 1) CHECK(backend.cancels[0] == 40);

    rt.tick(20);
    CHECK(backend.cancels.size() == 1);  // 已送达不重发
    CHECK(backend.starts.size() == 1);
    CHECK(rt.find(41) != nullptr && rt.find(41)->state == SkillState::Queued);
    CHECK(rt.cancel(40, 30) == SkillCancelStatus::AlreadyRequested);
    CHECK(backend.cancels.size() == 1);

    CHECK(rt.report(rep(40, SkillReportKind::Canceled, 0), 35));
    rec = rt.find(40);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::Canceled);
        CHECK(rec->finished_ns == 35);
        CHECK(rec->cancel_cause == SkillCancelCause::User);
        CHECK(det_rt::is_terminal(rec->state));
    }
    CHECK(rt.in_flight() == nullptr);
    CHECK(rt.cancel(40, 40) == SkillCancelStatus::AlreadyTerminal);
    CHECK(backend.cancels.size() == 1);

    rt.tick(40);
    CHECK(rt.find(41) != nullptr && rt.find(41)->state == SkillState::Running);
    CHECK(backend.starts.size() == 2);

    // 取消请求未送达：tick()/cancel() 重试，送达前仍是 CancelRequested，送达后不重发
    FakeBackend b2;
    det_rt::SkillRuntime<> rt2(b2);
    b2.accept_cancel = false;
    CHECK(rt2.submit(req(42, 10'000), 0) == SkillSubmitStatus::Accepted);
    rt2.tick(0);
    CHECK(rt2.cancel(42, 10) == SkillCancelStatus::Requested);
    CHECK(rt2.find(42) != nullptr && rt2.find(42)->state == SkillState::CancelRequested);
    CHECK(rt2.find(42) != nullptr && !rt2.find(42)->cancel_delivered);
    CHECK(b2.cancels.size() == 1);
    rt2.tick(20);
    CHECK(b2.cancels.size() == 2);
    CHECK(rt2.find(42) != nullptr && !rt2.find(42)->cancel_delivered);
    CHECK(rt2.cancel(42, 25) == SkillCancelStatus::AlreadyRequested);
    CHECK(b2.cancels.size() == 3);
    b2.accept_cancel = true;
    rt2.tick(30);
    CHECK(rt2.find(42) != nullptr && rt2.find(42)->cancel_delivered);
    CHECK(b2.cancels.size() == 4);
    CHECK(event_count_of(rt2, SkillEventKind::CancelDelivered, 42) == 1);
    rt2.tick(40);
    CHECK(b2.cancels.size() == 4);  // 送达后不再重发
    CHECK(rt2.find(42) != nullptr && rt2.find(42)->state == SkillState::CancelRequested);
    CHECK(rt2.report(rep(42, SkillReportKind::Canceled, 0), 45));
    CHECK(rt2.find(42) != nullptr && rt2.find(42)->state == SkillState::Canceled);

    // 排队中取消：后端从未收到，立即终态 Canceled
    FakeBackend b3;
    det_rt::SkillRuntime<> rt3(b3);
    CHECK(rt3.submit(req(50, 10'000), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt3.cancel(50, 5) == SkillCancelStatus::QueuedCanceled);
    rec = rt3.find(50);
    CHECK(rec != nullptr && rec->state == SkillState::Canceled && rec->finished_ns == 5);
    CHECK(rt3.queued() == 0);
    CHECK(rt3.cancel(50, 6) == SkillCancelStatus::AlreadyTerminal);
    rt3.tick(10);
    CHECK(b3.starts.empty());
    CHECK(b3.cancels.empty());

    // 排队中但调用 cancel 时已到期：按时间记 Expired，不是 Canceled
    CHECK(rt3.submit(req(51, 10'000), 0) == SkillSubmitStatus::Accepted);
    rt3.tick(0);
    CHECK(rt3.submit(req(52, 100), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt3.cancel(52, 100) == SkillCancelStatus::ExpiredQueued);
    CHECK(rt3.find(52) != nullptr && rt3.find(52)->state == SkillState::Expired);
    CHECK(rt3.find(52) != nullptr && rt3.find(52)->finished_ns == 100);
    CHECK(rt3.queued() == 0);
    CHECK(b3.starts.size() == 1 && b3.starts[0].request_id == 51);

    // User 取消先发生：等待确认期间越过 deadline 不重发、不改写原因，确认后仍记 Canceled
    FakeBackend b4;
    det_rt::SkillRuntime<> rt4(b4);
    CHECK(rt4.submit(req(54, 100), 0) == SkillSubmitStatus::Accepted);
    rt4.tick(0);
    CHECK(rt4.cancel(54, 10) == SkillCancelStatus::Requested);
    CHECK(rt4.find(54) != nullptr && rt4.find(54)->cancel_cause == SkillCancelCause::User);
    rt4.tick(100);
    CHECK(rt4.find(54) != nullptr && rt4.find(54)->state == SkillState::CancelRequested);
    CHECK(rt4.find(54) != nullptr && rt4.find(54)->cancel_cause == SkillCancelCause::User);
    CHECK(b4.cancels.size() == 1);
    CHECK(rt4.report(rep(54, SkillReportKind::Canceled, 0), 105));
    CHECK(rt4.find(54) != nullptr && rt4.find(54)->state == SkillState::Canceled);
    CHECK(rt4.find(54) != nullptr && rt4.find(54)->finished_ns == 105);

    // 运行中在 deadline 之后调用 cancel：原因记 Deadline，确认后终态 Expired
    FakeBackend b5;
    det_rt::SkillRuntime<> rt5(b5);
    CHECK(rt5.submit(req(55, 100), 0) == SkillSubmitStatus::Accepted);
    rt5.tick(0);
    CHECK(rt5.cancel(55, 100) == SkillCancelStatus::Requested);
    CHECK(rt5.find(55) != nullptr && rt5.find(55)->cancel_cause == SkillCancelCause::Deadline);
    CHECK(rt5.report(rep(55, SkillReportKind::Canceled, 0), 110));
    CHECK(rt5.find(55) != nullptr && rt5.find(55)->state == SkillState::Expired);

    // 运行中到期且取消请求首次未送达：到期那一拍只尝试一次，下一拍重试；确认前仍不终态、不派发下一个
    FakeBackend b6;
    det_rt::SkillRuntime<> rt6(b6);
    b6.accept_cancel = false;
    CHECK(rt6.submit(req(56, 100), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt6.submit(req(57, 10'000), 0) == SkillSubmitStatus::Accepted);
    rt6.tick(0);
    rt6.tick(100);
    CHECK(rt6.find(56) != nullptr && rt6.find(56)->state == SkillState::CancelRequested);
    CHECK(rt6.find(56) != nullptr && !rt6.find(56)->cancel_delivered);
    CHECK(b6.cancels.size() == 1);
    CHECK(rt6.find(57) != nullptr && rt6.find(57)->state == SkillState::Queued);
    rt6.tick(110);
    CHECK(b6.cancels.size() == 2);
    CHECK(rt6.find(56) != nullptr && rt6.find(56)->state == SkillState::CancelRequested);
    b6.accept_cancel = true;
    rt6.tick(120);
    CHECK(rt6.find(56) != nullptr && rt6.find(56)->cancel_delivered);
    CHECK(b6.cancels.size() == 3);
    CHECK(rt6.find(57) != nullptr && rt6.find(57)->state == SkillState::Queued);
    rt6.tick(130);
    CHECK(b6.cancels.size() == 3);  // 送达后不重发
    CHECK(rt6.report(rep(56, SkillReportKind::Canceled, 0), 140));
    CHECK(rt6.find(56) != nullptr && rt6.find(56)->state == SkillState::Expired);
    rt6.tick(140);
    CHECK(rt6.find(57) != nullptr && rt6.find(57)->state == SkillState::Running);
    CHECK(b6.starts.size() == 2);
}

void test_backend_terminal_report_wins_after_cancel_requested() {
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);
    CHECK(rt.submit(req(60, 100), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(61, 10'000), 0) == SkillSubmitStatus::Accepted);
    rt.tick(0);
    rt.tick(100);
    CHECK(rt.find(60) != nullptr && rt.find(60)->state == SkillState::CancelRequested);
    CHECK(backend.cancels.size() == 1);

    // 已请求取消/过期后，后端报告 Completed 是已发生的事实：按 Completed 记录（不改写成 Canceled/Expired）
    CHECK(rt.report(rep(60, SkillReportKind::Completed, 7), 110));
    const det_rt::SkillRecord* rec = rt.find(60);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::Completed);
        CHECK(rec->result_code == 7);
        CHECK(rec->finished_ns == 110);
        CHECK(rec->cancel_cause == SkillCancelCause::Deadline);
        CHECK(rec->finished_ns >= rec->request.deadline_ns);  // 迟到完成可由上层识别
    }
    CHECK(!rt.report(rep(60, SkillReportKind::Canceled, 0), 120));  // 迟到的 Canceled 不能把 Completed 改写成 Expired
    CHECK(rt.find(60) != nullptr && rt.find(60)->state == SkillState::Completed);
    CHECK(rt.find(61) != nullptr && rt.find(61)->state == SkillState::Queued);
    rt.tick(120);
    CHECK(rt.find(61) != nullptr && rt.find(61)->state == SkillState::Running);
    CHECK(backend.start_count(60) == 1);

    // 取消等待确认期间后端报告 Failed：按 Failed 记录，随后调度器继续
    FakeBackend b2;
    det_rt::SkillRuntime<> rt2(b2);
    CHECK(rt2.submit(req(62, 10'000), 0) == SkillSubmitStatus::Accepted);
    rt2.tick(0);
    CHECK(rt2.cancel(62, 10) == SkillCancelStatus::Requested);
    CHECK(rt2.report(rep(62, SkillReportKind::Failed, -5), 20));
    rec = rt2.find(62);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::Failed);
        CHECK(rec->result_code == -5);
        CHECK(rec->finished_ns == 20);
        CHECK(rec->cancel_cause == SkillCancelCause::User);
        CHECK(det_rt::is_terminal(rec->state));
    }
    CHECK(rt2.in_flight() == nullptr);
    rt2.tick(20);
    CHECK(b2.starts.size() == 1);
    CHECK(rt2.submit(req(62, 10'000), 20) == SkillSubmitStatus::Duplicate);

    // 后端未经运行时请求自行报告 Canceled：只在后端确认后记 Canceled，cancel_cause 保持 None
    FakeBackend b3;
    det_rt::SkillRuntime<> rt3(b3);
    CHECK(rt3.submit(req(63, 10'000), 0) == SkillSubmitStatus::Accepted);
    rt3.tick(0);
    CHECK(b3.cancels.empty());
    CHECK(rt3.find(63) != nullptr && rt3.find(63)->state == SkillState::Running);
    CHECK(rt3.report(rep(63, SkillReportKind::Canceled, 0), 5));
    CHECK(rt3.find(63) != nullptr && rt3.find(63)->state == SkillState::Canceled);
    CHECK(rt3.find(63) != nullptr && rt3.find(63)->cancel_cause == SkillCancelCause::None);
}

void test_start_rejection_and_failure_keep_scheduler_alive() {
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);
    backend.accept_start = false;
    CHECK(rt.submit(req(70, 10'000), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(71, 10'000), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(72, 10'000), 0) == SkillSubmitStatus::Accepted);
    rt.tick(0);
    for (std::uint64_t id : {std::uint64_t{70}, std::uint64_t{71}, std::uint64_t{72}}) {
        const det_rt::SkillRecord* rec = rt.find(id);
        CHECK(rec != nullptr);
        if (rec != nullptr) {
            CHECK(rec->state == SkillState::Failed);
            CHECK(rec->result_code == det_rt::kSkillStartRejectedCode);
            CHECK(rec->finished_ns == 0);
            CHECK(rec->started_ns == 0);
        }
    }
    CHECK(rt.queued() == 0);
    CHECK(rt.in_flight() == nullptr);
    CHECK(backend.starts.size() == 3);
    CHECK(backend.start_count(70) == 1 && backend.start_count(71) == 1 && backend.start_count(72) == 1);
    CHECK(event_count_of(rt, SkillEventKind::StartRejected, 70) == 1);
    CHECK(event_count_of(rt, SkillEventKind::StartRejected, 71) == 1);
    CHECK(event_count_of(rt, SkillEventKind::StartRejected, 72) == 1);

    // 后端恢复后新请求可正常派发；不会自动重试已失败的旧请求
    backend.accept_start = true;
    CHECK(rt.submit(req(73, 10'000), 10) == SkillSubmitStatus::Accepted);
    rt.tick(10);
    CHECK(rt.find(73) != nullptr && rt.find(73)->state == SkillState::Running);
    CHECK(backend.starts.size() == 4);
    CHECK(backend.start_count(70) == 1);

    // 异步失败：可查错误码，下一次 tick 继续后面的技能
    CHECK(rt.submit(req(74, 10'000), 10) == SkillSubmitStatus::Accepted);
    CHECK(rt.report(rep(73, SkillReportKind::Failed, -3), 20));
    const det_rt::SkillRecord* failed = rt.find(73);
    CHECK(failed != nullptr);
    if (failed != nullptr) {
        CHECK(failed->state == SkillState::Failed);
        CHECK(failed->result_code == -3);
        CHECK(failed->finished_ns == 20);
        CHECK(det_rt::is_terminal(failed->state));
    }
    CHECK(rt.in_flight() == nullptr);
    rt.tick(20);
    CHECK(rt.find(74) != nullptr && rt.find(74)->state == SkillState::Running);
    CHECK(backend.starts.size() == 5);
    if (backend.starts.size() == 5) CHECK(backend.starts[4].request_id == 74);
    CHECK(rt.submit(req(73, 10'000), 20) == SkillSubmitStatus::Duplicate);  // 失败不自动重试
    rt.tick(30);
    CHECK(backend.start_count(73) == 1);
}

void test_duplicate_request_id_never_restarts() {
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);
    CHECK(rt.submit(req(80, 10'000, 1), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(80, 20'000, 99), 1) == SkillSubmitStatus::Duplicate);
    const det_rt::SkillRecord* rec = rt.find(80);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::Queued);
        CHECK(rec->submitted_ns == 0);
        CHECK(rec->request.deadline_ns == 10'000);
        CHECK(rec->request.skill_id == 1);
    }
    CHECK(rt.queued() == 1);
    CHECK(backend.starts.empty());

    rt.tick(0);
    CHECK(backend.starts.size() == 1);
    CHECK(rt.submit(req(80, 30'000), 5) == SkillSubmitStatus::Duplicate);
    CHECK(backend.starts.size() == 1);
    CHECK(rt.queued() == 0);
    CHECK(rt.find(80) != nullptr && rt.find(80)->state == SkillState::Running);

    CHECK(rt.report(rep(80, SkillReportKind::Completed, 11), 10));
    CHECK(rt.submit(req(80, 40'000), 11) == SkillSubmitStatus::Duplicate);
    rec = rt.find(80);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::Completed);  // 不被新提交覆盖回 Queued
        CHECK(rec->finished_ns == 10);
        CHECK(rec->result_code == 11);
        CHECK(rec->request.deadline_ns == 10'000);
    }
    rt.tick(20);
    CHECK(backend.starts.size() == 1);
    CHECK(backend.start_count(80) == 1);
    CHECK(backend.cancels.empty());
    CHECK(rt.event_count() == 6);  // Accepted, RejectedDuplicate x3, Started, Completed
    CHECK(event_count_of(rt, SkillEventKind::RejectedDuplicate, 80) == 3);
}

void test_bounded_history_and_dedup_window() {
    FakeBackend backend;
    det_rt::SkillRuntime<1, 2, 16> rt(backend);  // 终态历史容量 2
    const auto run_to_completed = [&rt](std::uint64_t id) {
        CHECK(rt.submit(req(id, 10'000), 0) == SkillSubmitStatus::Accepted);
        rt.tick(0);
        CHECK(rt.report(rep(id, SkillReportKind::Completed, static_cast<std::int32_t>(id)), 5));
    };
    run_to_completed(1);
    run_to_completed(2);
    CHECK(rt.find(1) != nullptr && rt.find(2) != nullptr);
    run_to_completed(3);
    CHECK(rt.find(1) == nullptr);  // 最旧终态被淘汰
    CHECK(rt.find(2) != nullptr && rt.find(2)->state == SkillState::Completed);
    CHECK(rt.find(3) != nullptr && rt.find(3)->state == SkillState::Completed);
    CHECK(event_count_of(rt, SkillEventKind::RecordEvicted, 1) == 1);
    CHECK(event_count_of(rt, SkillEventKind::RecordEvicted, 2) == 0);

    // 淘汰后 request_id 不再被记住：同一 id 会被当成新请求（有界去重窗口的直接后果）
    CHECK(rt.submit(req(1, 20'000), 100) == SkillSubmitStatus::Accepted);
    const det_rt::SkillRecord* reused = rt.find(1);
    CHECK(reused != nullptr);
    if (reused != nullptr) {
        CHECK(reused->state == SkillState::Queued);
        CHECK(reused->submitted_ns == 100);
        CHECK(reused->finished_ns == 0);
        CHECK(reused->terminal_seq == 0);
    }
    CHECK(rt.queued() == 1);
}

void test_event_log_is_bounded_and_ordered() {
    FakeBackend backend;
    det_rt::SkillRuntime<1, 2, 4> rt(backend);  // 事件容量 4
    for (std::uint64_t id : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3}}) {
        CHECK(rt.submit(req(id, 10'000), 0) == SkillSubmitStatus::Accepted);
        rt.tick(0);
        CHECK(rt.report(rep(id, SkillReportKind::Completed, static_cast<std::int32_t>(id)), 5));
    }
    // 共发出 10 条事件（每组 Accepted/Started/Completed 各 3 条 + 淘汰 1 条），只保留最后 4 条
    CHECK(rt.event_count() == 4);
    CHECK(rt.events_dropped() == 6);
    CHECK(rt.event(0).kind == SkillEventKind::Accepted && rt.event(0).request_id == 3 && rt.event(0).seq == 7);
    CHECK(rt.event(1).kind == SkillEventKind::Started && rt.event(1).request_id == 3 && rt.event(1).seq == 8);
    CHECK(rt.event(2).kind == SkillEventKind::Completed && rt.event(2).request_id == 3 &&
          rt.event(2).code == 3 && rt.event(2).seq == 9);
    CHECK(rt.event(3).kind == SkillEventKind::RecordEvicted && rt.event(3).request_id == 1 &&
          rt.event(3).seq == 10);
    CHECK(rt.event(3).code == static_cast<std::int32_t>(SkillState::Completed));
    for (std::size_t i = 1; i < rt.event_count(); ++i) {
        CHECK(rt.event(i).seq == rt.event(i - 1).seq + 1);
    }
    // 事件有界不影响保留记录查询；被淘汰的终态记录不再可查
    CHECK(rt.find(1) == nullptr);
    CHECK(rt.find(2) != nullptr && rt.find(2)->state == SkillState::Completed);
    CHECK(rt.find(3) != nullptr && rt.find(3)->state == SkillState::Completed);
    CHECK(rt.find(3) != nullptr && rt.find(3)->result_code == 3);
}

void test_ignored_reports_do_not_mutate_state() {
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);
    CHECK(!rt.report(rep(123, SkillReportKind::Completed, 0), 1));  // 无在途
    CHECK(last_event_is(rt, SkillEventKind::ReportIgnored, 123));

    CHECK(rt.submit(req(90, 10'000), 0) == SkillSubmitStatus::Accepted);
    CHECK(!rt.report(rep(90, SkillReportKind::Completed, 1), 2));  // 仍在排队，未交给后端
    CHECK(rt.find(90) != nullptr && rt.find(90)->state == SkillState::Queued);
    CHECK(rt.find(90) != nullptr && rt.find(90)->finished_ns == 0);
    CHECK(backend.starts.empty());

    rt.tick(0);
    CHECK(rt.submit(req(91, 10'000), 0) == SkillSubmitStatus::Accepted);
    CHECK(!rt.report(rep(91, SkillReportKind::Failed, 1), 5));  // 不是当前在途
    CHECK(rt.find(91) != nullptr && rt.find(91)->state == SkillState::Queued);
    CHECK(rt.find(90) != nullptr && rt.find(90)->state == SkillState::Running);
    CHECK(event_count_of(rt, SkillEventKind::ReportIgnored, 91) == 1);

    CHECK(rt.report(rep(90, SkillReportKind::Failed, 2), 6));
    CHECK(rt.find(90) != nullptr && rt.find(90)->state == SkillState::Failed);
    CHECK(rt.find(90) != nullptr && rt.find(90)->result_code == 2);
    rt.tick(6);
    CHECK(rt.find(91) != nullptr && rt.find(91)->state == SkillState::Running);
    CHECK(backend.starts.size() == 2);

    // 非法 kind（枚举强转）也忽略，不改变在途状态
    det_rt::SkillReport bad = rep(91, SkillReportKind::Completed, 0);
    bad.kind = static_cast<SkillReportKind>(99);
    CHECK(!rt.report(bad, 7));
    CHECK(rt.find(91) != nullptr && rt.find(91)->state == SkillState::Running);
    CHECK(rt.in_flight() != nullptr && rt.in_flight()->request.request_id == 91);
}

void test_lost_completion_confirmation_never_redispatches() {
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);
    CHECK(rt.submit(req(100, 1000), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(101, 10'000), 0) == SkillSubmitStatus::Accepted);
    rt.tick(0);
    CHECK(backend.starts.size() == 1);

    // 后端实际已完成，但完成报告丢失：运行时不自行判定成功，也不自动重试/派发下一个
    rt.tick(1000);
    rt.tick(1500);
    rt.tick(1600);
    rt.tick(1700);
    const det_rt::SkillRecord* rec = rt.find(100);
    CHECK(rec != nullptr);
    if (rec != nullptr) {
        CHECK(rec->state == SkillState::CancelRequested);
        CHECK(rec->cancel_cause == SkillCancelCause::Deadline);
        CHECK(rec->cancel_delivered);
        CHECK(!det_rt::is_terminal(rec->state));
        CHECK(rec->finished_ns == 0);
        CHECK(rec->result_code == 0);
    }
    CHECK(backend.starts.size() == 1);
    CHECK(backend.start_count(100) == 1);
    CHECK(backend.cancels.size() == 1);
    CHECK(rt.find(101) != nullptr && rt.find(101)->state == SkillState::Queued);
    CHECK(rt.queued() == 1);

    // 不匹配的完成报告被忽略；重复提交同一 id 被拒绝；都不会让它再次启动
    CHECK(!rt.report(rep(999, SkillReportKind::Completed, 0), 1700));
    CHECK(rt.submit(req(100, 50'000), 1700) == SkillSubmitStatus::Duplicate);
    CHECK(rt.find(100) != nullptr && rt.find(100)->state == SkillState::CancelRequested);
    CHECK(backend.start_count(100) == 1);
    CHECK(backend.starts.size() == 1);
    CHECK(rt.find(101) != nullptr && rt.find(101)->state == SkillState::Queued);

    // 只有后端确认停止后才真正收敛并释放调度器
    CHECK(rt.report(rep(100, SkillReportKind::Canceled, 0), 1800));
    CHECK(rt.find(100) != nullptr && rt.find(100)->state == SkillState::Expired);
    rt.tick(1800);
    CHECK(rt.find(101) != nullptr && rt.find(101)->state == SkillState::Running);
    CHECK(backend.starts.size() == 2);
    if (backend.starts.size() == 2) CHECK(backend.starts[1].request_id == 101);
    CHECK(backend.start_count(100) == 1);
}

void test_domain_default_and_terminal_result_query() {
    FakeBackend backend;
    det_rt::SkillRuntime<> rt(backend);

    // 三字段聚合初始化仍可用（domain 默认 Unspecified）；四字段可显式指定领域
    const det_rt::SkillRequest legacy{77, 5, 1000};
    CHECK(legacy.request_id == 77);
    CHECK(legacy.skill_id == 5);
    CHECK(legacy.deadline_ns == 1000);
    CHECK(legacy.domain == SkillDomain::Unspecified);
    const det_rt::SkillRequest with_domain{78, 6, 2000, SkillDomain::ComputerUse};
    CHECK(with_domain.domain == SkillDomain::ComputerUse);

    CHECK(rt.submit(legacy, 0) == SkillSubmitStatus::Accepted);
    const det_rt::SkillRecord* rec = rt.find(77);
    CHECK(rec != nullptr && rec->request.domain == SkillDomain::Unspecified);
    CHECK(rt.event(0).domain == SkillDomain::Unspecified);
    CHECK(!rt.result(77).has_value());  // Queued：未终态不返回结果

    rt.tick(0);
    CHECK(rt.find(77) != nullptr && rt.find(77)->state == SkillState::Running);
    CHECK(!rt.result(77).has_value());  // Running：未终态不返回结果
    CHECK(rt.submit(req(79, 5000, 8, SkillDomain::RobotUse), 0) == SkillSubmitStatus::Accepted);
    CHECK(!rt.result(79).has_value());  // Queued
    CHECK(rt.cancel(77, 10) == SkillCancelStatus::Requested);
    CHECK(!rt.result(77).has_value());  // CancelRequested：后端未确认前不返回终态结果
    CHECK(!rt.result(12345).has_value());  // 未知 id
    CHECK(rt.report(rep(77, SkillReportKind::Canceled, 0), 20));
    const std::optional<det_rt::SkillResult> cancelled = rt.result(77);
    CHECK(cancelled.has_value());
    if (cancelled.has_value()) {
        CHECK(cancelled->request_id == 77);
        CHECK(cancelled->domain == SkillDomain::Unspecified);
        CHECK(cancelled->skill_id == 5);
        CHECK(cancelled->state == SkillState::Canceled);
        CHECK(cancelled->result_code == 0);
        CHECK(cancelled->finished_ns == 20);
        CHECK(cancelled->cancel_cause == SkillCancelCause::User);
    }

    rt.tick(20);  // 派发 RUA 79
    CHECK(rt.find(79) != nullptr && rt.find(79)->state == SkillState::Running);
    CHECK(!rt.result(79).has_value());
    CHECK(rt.report(rep(79, SkillReportKind::Completed, 42), 30));
    const std::optional<det_rt::SkillResult> completed = rt.result(79);
    CHECK(completed.has_value());
    if (completed.has_value()) {
        CHECK(completed->request_id == 79);
        CHECK(completed->domain == SkillDomain::RobotUse);
        CHECK(completed->skill_id == 8);
        CHECK(completed->state == SkillState::Completed);
        CHECK(completed->result_code == 42);
        CHECK(completed->finished_ns == 30);
        CHECK(completed->cancel_cause == SkillCancelCause::None);
    }

    // 排队中到期/取消：终态结果的 cancel_cause 也明确可审计
    CHECK(rt.submit(req(80, 100, 9, SkillDomain::ComputerUse), 30) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(81, 5000, 10, SkillDomain::ComputerUse), 30) == SkillSubmitStatus::Accepted);
    rt.tick(30);  // 80 Running
    CHECK(rt.find(80) != nullptr && rt.find(80)->state == SkillState::Running);
    CHECK(rt.submit(req(82, 100, 11, SkillDomain::ComputerUse), 30) == SkillSubmitStatus::Accepted);
    CHECK(!rt.result(82).has_value());
    rt.tick(100);
    // 80 运行中到期 -> CancelRequested（未终态）；82 排队到期 -> Expired(cause=Deadline)
    CHECK(!rt.result(80).has_value());
    const std::optional<det_rt::SkillResult> expired_queued = rt.result(82);
    CHECK(expired_queued.has_value());
    if (expired_queued.has_value()) {
        CHECK(expired_queued->request_id == 82);
        CHECK(expired_queued->domain == SkillDomain::ComputerUse);
        CHECK(expired_queued->skill_id == 11);
        CHECK(expired_queued->state == SkillState::Expired);
        CHECK(expired_queued->result_code == 0);
        CHECK(expired_queued->finished_ns == 100);
        CHECK(expired_queued->cancel_cause == SkillCancelCause::Deadline);
    }
    CHECK(rt.report(rep(80, SkillReportKind::Canceled, 0), 110));
    const std::optional<det_rt::SkillResult> expired_running = rt.result(80);
    CHECK(expired_running.has_value());
    if (expired_running.has_value()) {
        CHECK(expired_running->domain == SkillDomain::ComputerUse);
        CHECK(expired_running->skill_id == 9);
        CHECK(expired_running->state == SkillState::Expired);
        CHECK(expired_running->finished_ns == 110);
        CHECK(expired_running->cancel_cause == SkillCancelCause::Deadline);
    }
    CHECK(rt.cancel(81, 120) == SkillCancelStatus::QueuedCanceled);
    const std::optional<det_rt::SkillResult> canceled_queued = rt.result(81);
    CHECK(canceled_queued.has_value());
    if (canceled_queued.has_value()) {
        CHECK(canceled_queued->state == SkillState::Canceled);
        CHECK(canceled_queued->cancel_cause == SkillCancelCause::User);
        CHECK(canceled_queued->finished_ns == 120);
        CHECK(canceled_queued->domain == SkillDomain::ComputerUse);
    }

    // Failed 结果：同步 start 拒绝
    backend.accept_start = false;
    CHECK(rt.submit(req(83, 5000, 12, SkillDomain::RobotUse), 120) == SkillSubmitStatus::Accepted);
    rt.tick(120);
    const std::optional<det_rt::SkillResult> failed = rt.result(83);
    CHECK(failed.has_value());
    if (failed.has_value()) {
        CHECK(failed->request_id == 83);
        CHECK(failed->domain == SkillDomain::RobotUse);
        CHECK(failed->skill_id == 12);
        CHECK(failed->state == SkillState::Failed);
        CHECK(failed->result_code == det_rt::kSkillStartRejectedCode);
        CHECK(failed->finished_ns == 120);
        CHECK(failed->cancel_cause == SkillCancelCause::None);
    }
    CHECK(rt.find(83) != nullptr && rt.find(83)->state == SkillState::Failed);
}

void test_cross_environment_shared_lifecycle_and_audit() {
    FakeBackend backend;
    det_rt::SkillRuntime<3, 8, 64> rt(backend);  // 共享排队容量 3

    // CUA 与 RUA 交替入队，共用 FIFO、去重表、队列容量与截止时间
    CHECK(rt.submit(req(1, 500, 101, SkillDomain::ComputerUse), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(2, 5000, 201, SkillDomain::RobotUse), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(3, 1500, 102, SkillDomain::ComputerUse), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.queued() == 3);

    // 去重键跨领域共享：同一 request_id 即使换领域/技能也返回 Duplicate，原记录不被覆盖
    CHECK(rt.submit(req(1, 9000, 999, SkillDomain::RobotUse), 1) == SkillSubmitStatus::Duplicate);
    CHECK(rt.find(1) != nullptr);
    if (rt.find(1) != nullptr) {
        CHECK(rt.find(1)->request.domain == SkillDomain::ComputerUse);
        CHECK(rt.find(1)->request.skill_id == 101);
        CHECK(rt.find(1)->request.deadline_ns == 500);
        CHECK(rt.find(1)->state == SkillState::Queued);
    }
    // 共享队列满显式拒绝；被拒事件也带领域可供审计
    CHECK(rt.submit(req(4, 6000, 202, SkillDomain::RobotUse), 2) == SkillSubmitStatus::QueueFull);
    CHECK(rt.find(4) == nullptr);
    CHECK(backend.starts.empty());
    CHECK(rt.event(rt.event_count() - 1).kind == SkillEventKind::RejectedQueueFull);
    CHECK(rt.event(rt.event_count() - 1).request_id == 4);
    CHECK(rt.event(rt.event_count() - 1).domain == SkillDomain::RobotUse);

    rt.tick(0);
    CHECK(backend.starts.size() == 1);
    if (backend.starts.size() == 1) {
        CHECK(backend.starts[0].request_id == 1);
        CHECK(backend.starts[0].skill_id == 101);
        CHECK(backend.starts[0].domain == SkillDomain::ComputerUse);
    }
    CHECK(rt.queued() == 2);  // [2, 3]

    rt.tick(499);  // CUA 1 deadline 前 1ns 仍 Running，不请求取消
    CHECK(backend.cancels.empty());
    CHECK(rt.find(1) != nullptr && rt.find(1)->state == SkillState::Running);
    CHECK(!rt.result(2).has_value());  // RUA 2 仍 Queued

    rt.tick(500);  // CUA 1 到期：请求取消，未确认前非终态，队列不推进
    CHECK(backend.cancels.size() == 1);
    if (backend.cancels.size() == 1) CHECK(backend.cancels[0] == 1);
    CHECK(rt.find(1) != nullptr && rt.find(1)->state == SkillState::CancelRequested);
    CHECK(rt.find(1) != nullptr && rt.find(1)->cancel_cause == SkillCancelCause::Deadline);
    CHECK(!rt.result(1).has_value());
    CHECK(rt.find(2) != nullptr && rt.find(2)->state == SkillState::Queued);
    CHECK(!rt.result(2).has_value());
    CHECK(backend.starts.size() == 1);

    // 队列容量已腾出：之后的 RUA 可入队，等待 CUA 确认结束；共享容量再次满时显式拒绝
    CHECK(rt.submit(req(4, 6000, 202, SkillDomain::RobotUse), 500) == SkillSubmitStatus::Accepted);
    CHECK(rt.queued() == 3);  // [2, 3, 4]
    CHECK(rt.submit(req(5, 6000, 203, SkillDomain::RobotUse), 500) == SkillSubmitStatus::QueueFull);
    CHECK(rt.find(5) == nullptr);

    // 后端确认 CUA 1 停止：按 Deadline 原因记 Expired，结果为 CUA 领域
    CHECK(rt.report(rep(1, SkillReportKind::Canceled, 0), 600));
    const std::optional<det_rt::SkillResult> r1 = rt.result(1);
    CHECK(r1.has_value());
    if (r1.has_value()) {
        CHECK(r1->request_id == 1);
        CHECK(r1->domain == SkillDomain::ComputerUse);
        CHECK(r1->skill_id == 101);
        CHECK(r1->state == SkillState::Expired);
        CHECK(r1->result_code == 0);
        CHECK(r1->finished_ns == 600);
        CHECK(r1->cancel_cause == SkillCancelCause::Deadline);
    }
    CHECK(rt.find(2) != nullptr && rt.find(2)->state == SkillState::Queued);  // report 不自动派发

    rt.tick(600);  // 现在才派发 RUA 2（共享 FIFO）
    CHECK(backend.starts.size() == 2);
    if (backend.starts.size() == 2) {
        CHECK(backend.starts[1].request_id == 2);
        CHECK(backend.starts[1].skill_id == 201);
        CHECK(backend.starts[1].domain == SkillDomain::RobotUse);
    }
    CHECK(rt.find(2) != nullptr && rt.find(2)->state == SkillState::Running);
    CHECK(!rt.result(2).has_value());

    // RUA 2 在途时，排队中的 CUA 3 到 deadline=1500 自行过期，不交给后端
    rt.tick(1500);
    CHECK(backend.starts.size() == 2);
    CHECK(backend.start_count(3) == 0);
    const std::optional<det_rt::SkillResult> r3 = rt.result(3);
    CHECK(r3.has_value());
    if (r3.has_value()) {
        CHECK(r3->request_id == 3);
        CHECK(r3->domain == SkillDomain::ComputerUse);
        CHECK(r3->skill_id == 102);
        CHECK(r3->state == SkillState::Expired);
        CHECK(r3->finished_ns == 1500);
        CHECK(r3->cancel_cause == SkillCancelCause::Deadline);
    }
    CHECK(rt.queued() == 1);  // [4]
    CHECK(rt.find(2) != nullptr && rt.find(2)->state == SkillState::Running);

    // RUA 2 完成后，下一次 tick 派发 RUA 4
    CHECK(rt.report(rep(2, SkillReportKind::Completed, 7), 1600));
    const std::optional<det_rt::SkillResult> r2 = rt.result(2);
    CHECK(r2.has_value());
    if (r2.has_value()) {
        CHECK(r2->request_id == 2);
        CHECK(r2->domain == SkillDomain::RobotUse);
        CHECK(r2->skill_id == 201);
        CHECK(r2->state == SkillState::Completed);
        CHECK(r2->result_code == 7);
        CHECK(r2->finished_ns == 1600);
        CHECK(r2->cancel_cause == SkillCancelCause::None);
    }
    CHECK(!rt.result(4).has_value());  // 仍 Queued
    rt.tick(1600);
    CHECK(backend.starts.size() == 3);
    if (backend.starts.size() == 3) {
        CHECK(backend.starts[2].request_id == 4);
        CHECK(backend.starts[2].skill_id == 202);
        CHECK(backend.starts[2].domain == SkillDomain::RobotUse);
    }
    CHECK(backend.start_count(3) == 0);  // 过期 CUA 从未启动

    // 事件领域审计：15 条事件全部保留，按 request_id/kind 核对领域
    CHECK(rt.events_dropped() == 0);
    CHECK(rt.event_count() == 15);
    for (std::size_t i = 0; i < rt.event_count(); ++i) {
        const det_rt::SkillEvent& e = rt.event(i);
        if (e.kind == SkillEventKind::RejectedDuplicate) {
            CHECK(e.request_id == 1 && e.domain == SkillDomain::RobotUse);  // 被拒提交自身的领域
            continue;
        }
        const SkillDomain expected =
            (e.request_id == 1 || e.request_id == 3) ? SkillDomain::ComputerUse : SkillDomain::RobotUse;
        CHECK(e.domain == expected);
    }
    CHECK(rt.event(0).kind == SkillEventKind::Accepted && rt.event(0).domain == SkillDomain::ComputerUse);
    CHECK(rt.event(3).kind == SkillEventKind::RejectedDuplicate && rt.event(3).domain == SkillDomain::RobotUse);
    CHECK(rt.event(4).kind == SkillEventKind::RejectedQueueFull && rt.event(4).domain == SkillDomain::RobotUse);
    CHECK(rt.event(6).kind == SkillEventKind::CancelRequested &&
          rt.event(6).code == static_cast<std::int32_t>(SkillCancelCause::Deadline));
    CHECK(rt.event(10).kind == SkillEventKind::Expired && rt.event(10).request_id == 1 &&
          rt.event(10).domain == SkillDomain::ComputerUse);
    CHECK(rt.event(12).kind == SkillEventKind::Expired && rt.event(12).request_id == 3 &&
          rt.event(12).domain == SkillDomain::ComputerUse);
    CHECK(rt.event(14).kind == SkillEventKind::Started && rt.event(14).request_id == 4 &&
          rt.event(14).domain == SkillDomain::RobotUse);
}

void test_cua_cancel_and_failures_do_not_block_rua() {
    // A. CUA 运行中被用户取消：确认前 RUA 不派发，确认后 RUA 正常开始并完成
    FakeBackend b1;
    det_rt::SkillRuntime<2, 8, 64> rt1(b1);
    CHECK(rt1.submit(req(10, 10'000, 100, SkillDomain::ComputerUse), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt1.submit(req(11, 10'000, 200, SkillDomain::RobotUse), 0) == SkillSubmitStatus::Accepted);
    rt1.tick(0);
    CHECK(b1.starts.size() == 1);
    if (b1.starts.size() == 1) CHECK(b1.starts[0].domain == SkillDomain::ComputerUse);
    CHECK(rt1.cancel(10, 10) == SkillCancelStatus::Requested);
    CHECK(b1.cancels.size() == 1 && b1.cancels[0] == 10);
    CHECK(!rt1.result(10).has_value());
    CHECK(rt1.find(11) != nullptr && rt1.find(11)->state == SkillState::Queued);
    CHECK(!rt1.result(11).has_value());
    rt1.tick(20);
    CHECK(b1.starts.size() == 1);  // 取消未确认，RUA 11 不派发
    CHECK(rt1.report(rep(10, SkillReportKind::Canceled, 0), 30));
    const std::optional<det_rt::SkillResult> cua_canceled = rt1.result(10);
    CHECK(cua_canceled.has_value());
    if (cua_canceled.has_value()) {
        CHECK(cua_canceled->request_id == 10);
        CHECK(cua_canceled->domain == SkillDomain::ComputerUse);
        CHECK(cua_canceled->skill_id == 100);
        CHECK(cua_canceled->state == SkillState::Canceled);
        CHECK(cua_canceled->result_code == 0);
        CHECK(cua_canceled->finished_ns == 30);
        CHECK(cua_canceled->cancel_cause == SkillCancelCause::User);
    }
    CHECK(rt1.find(11) != nullptr && rt1.find(11)->state == SkillState::Queued);
    rt1.tick(30);
    CHECK(b1.starts.size() == 2);
    if (b1.starts.size() == 2) {
        CHECK(b1.starts[1].request_id == 11);
        CHECK(b1.starts[1].skill_id == 200);
        CHECK(b1.starts[1].domain == SkillDomain::RobotUse);
    }
    CHECK(rt1.find(11) != nullptr && rt1.find(11)->state == SkillState::Running);
    CHECK(!rt1.result(11).has_value());
    CHECK(rt1.report(rep(11, SkillReportKind::Completed, 5), 40));
    const std::optional<det_rt::SkillResult> rua_done = rt1.result(11);
    CHECK(rua_done.has_value());
    if (rua_done.has_value()) {
        CHECK(rua_done->request_id == 11);
        CHECK(rua_done->domain == SkillDomain::RobotUse);
        CHECK(rua_done->skill_id == 200);
        CHECK(rua_done->state == SkillState::Completed);
        CHECK(rua_done->result_code == 5);
        CHECK(rua_done->finished_ns == 40);
        CHECK(rua_done->cancel_cause == SkillCancelCause::None);
    }
    CHECK(b1.cancels.size() == 1);  // 只取消过 CUA 10
    CHECK(b1.start_count(10) == 1);
    CHECK(b1.start_count(11) == 1);

    // B. CUA start 同步被拒：记 Failed 并在同一拍继续派发后面的 RUA
    FakeBackend b2;
    det_rt::SkillRuntime<2, 8, 64> rt2(b2);
    b2.reject_start_ids.push_back(20);
    CHECK(rt2.submit(req(20, 10'000, 101, SkillDomain::ComputerUse), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt2.submit(req(21, 10'000, 201, SkillDomain::RobotUse), 0) == SkillSubmitStatus::Accepted);
    rt2.tick(0);
    CHECK(b2.starts.size() == 2);
    const std::optional<det_rt::SkillResult> cua_start_rejected = rt2.result(20);
    CHECK(cua_start_rejected.has_value());
    if (cua_start_rejected.has_value()) {
        CHECK(cua_start_rejected->request_id == 20);
        CHECK(cua_start_rejected->domain == SkillDomain::ComputerUse);
        CHECK(cua_start_rejected->skill_id == 101);
        CHECK(cua_start_rejected->state == SkillState::Failed);
        CHECK(cua_start_rejected->result_code == det_rt::kSkillStartRejectedCode);
        CHECK(cua_start_rejected->finished_ns == 0);
        CHECK(cua_start_rejected->cancel_cause == SkillCancelCause::None);
    }
    CHECK(rt2.find(21) != nullptr && rt2.find(21)->state == SkillState::Running);
    CHECK(b2.starts.size() == 2);
    if (b2.starts.size() == 2) {
        CHECK(b2.starts[1].request_id == 21);
        CHECK(b2.starts[1].domain == SkillDomain::RobotUse);
    }
    CHECK(b2.cancels.empty());
    CHECK(rt2.report(rep(21, SkillReportKind::Completed, 0), 15));
    const std::optional<det_rt::SkillResult> rua_after_start_reject = rt2.result(21);
    CHECK(rua_after_start_reject.has_value());
    if (rua_after_start_reject.has_value()) {
        CHECK(rua_after_start_reject->domain == SkillDomain::RobotUse);
        CHECK(rua_after_start_reject->state == SkillState::Completed);
        CHECK(rua_after_start_reject->finished_ns == 15);
    }

    // C. CUA 异步失败：结果可查，下一次 tick 继续派发 RUA
    FakeBackend b3;
    det_rt::SkillRuntime<2, 8, 64> rt3(b3);
    CHECK(rt3.submit(req(30, 10'000, 102, SkillDomain::ComputerUse), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt3.submit(req(31, 10'000, 202, SkillDomain::RobotUse), 0) == SkillSubmitStatus::Accepted);
    rt3.tick(0);
    CHECK(rt3.report(rep(30, SkillReportKind::Failed, -9), 5));
    const std::optional<det_rt::SkillResult> cua_failed = rt3.result(30);
    CHECK(cua_failed.has_value());
    if (cua_failed.has_value()) {
        CHECK(cua_failed->domain == SkillDomain::ComputerUse);
        CHECK(cua_failed->skill_id == 102);
        CHECK(cua_failed->state == SkillState::Failed);
        CHECK(cua_failed->result_code == -9);
        CHECK(cua_failed->finished_ns == 5);
        CHECK(cua_failed->cancel_cause == SkillCancelCause::None);
    }
    CHECK(rt3.find(31) != nullptr && rt3.find(31)->state == SkillState::Queued);
    rt3.tick(5);
    CHECK(rt3.find(31) != nullptr && rt3.find(31)->state == SkillState::Running);
    CHECK(b3.starts.size() == 2);
    if (b3.starts.size() == 2) {
        CHECK(b3.starts[1].request_id == 31);
        CHECK(b3.starts[1].domain == SkillDomain::RobotUse);
    }
    CHECK(rt3.report(rep(31, SkillReportKind::Completed, 3), 10));
    const std::optional<det_rt::SkillResult> rua_after_fail = rt3.result(31);
    CHECK(rua_after_fail.has_value());
    if (rua_after_fail.has_value()) {
        CHECK(rua_after_fail->domain == SkillDomain::RobotUse);
        CHECK(rua_after_fail->state == SkillState::Completed);
        CHECK(rua_after_fail->result_code == 3);
    }
    CHECK(b3.cancels.empty());
}

void test_rua_cancel_then_cua_dispatches() {
    FakeBackend backend;
    det_rt::SkillRuntime<2, 8, 64> rt(backend);
    CHECK(rt.submit(req(40, 100, 103, SkillDomain::RobotUse), 0) == SkillSubmitStatus::Accepted);
    CHECK(rt.submit(req(41, 10'000, 104, SkillDomain::ComputerUse), 0) == SkillSubmitStatus::Accepted);
    rt.tick(0);
    CHECK(rt.find(40) != nullptr && rt.find(40)->state == SkillState::Running);
    rt.tick(100);
    CHECK(rt.find(40) != nullptr && rt.find(40)->state == SkillState::CancelRequested);
    CHECK(rt.find(40) != nullptr && rt.find(40)->cancel_cause == SkillCancelCause::Deadline);
    CHECK(!rt.result(40).has_value());
    CHECK(rt.find(41) != nullptr && rt.find(41)->state == SkillState::Queued);
    CHECK(backend.cancels.size() == 1 && backend.cancels[0] == 40);
    rt.tick(200);
    CHECK(backend.starts.size() == 1);
    CHECK(rt.report(rep(40, SkillReportKind::Canceled, 0), 210));
    const std::optional<det_rt::SkillResult> rua_expired = rt.result(40);
    CHECK(rua_expired.has_value());
    if (rua_expired.has_value()) {
        CHECK(rua_expired->request_id == 40);
        CHECK(rua_expired->domain == SkillDomain::RobotUse);
        CHECK(rua_expired->skill_id == 103);
        CHECK(rua_expired->state == SkillState::Expired);
        CHECK(rua_expired->result_code == 0);
        CHECK(rua_expired->finished_ns == 210);
        CHECK(rua_expired->cancel_cause == SkillCancelCause::Deadline);
    }
    rt.tick(210);
    CHECK(backend.starts.size() == 2);
    if (backend.starts.size() == 2) {
        CHECK(backend.starts[1].request_id == 41);
        CHECK(backend.starts[1].skill_id == 104);
        CHECK(backend.starts[1].domain == SkillDomain::ComputerUse);
    }
    CHECK(rt.find(41) != nullptr && rt.find(41)->state == SkillState::Running);
    CHECK(rt.report(rep(41, SkillReportKind::Completed, 1), 220));
    const std::optional<det_rt::SkillResult> cua_done = rt.result(41);
    CHECK(cua_done.has_value());
    if (cua_done.has_value()) {
        CHECK(cua_done->request_id == 41);
        CHECK(cua_done->domain == SkillDomain::ComputerUse);
        CHECK(cua_done->skill_id == 104);
        CHECK(cua_done->state == SkillState::Completed);
        CHECK(cua_done->result_code == 1);
        CHECK(cua_done->finished_ns == 220);
        CHECK(cua_done->cancel_cause == SkillCancelCause::None);
    }
    // 已终态请求跨领域重复提交仍是 Duplicate，不覆盖 CUA 结果
    CHECK(rt.submit(req(41, 10'000, 105, SkillDomain::RobotUse), 221) == SkillSubmitStatus::Duplicate);
    const std::optional<det_rt::SkillResult> still_cua = rt.result(41);
    CHECK(still_cua.has_value());
    if (still_cua.has_value()) {
        CHECK(still_cua->domain == SkillDomain::ComputerUse);
        CHECK(still_cua->state == SkillState::Completed);
        CHECK(still_cua->result_code == 1);
    }
    CHECK(rt.queued() == 0);
    CHECK(backend.starts.size() == 2);
    CHECK(backend.start_count(41) == 1);
}

struct TestCase {
    const char* name;
    void (*fn)();
};

}  // namespace

int main() {
    const TestCase tests[] = {
        {"submit_tick_complete_lifecycle", test_submit_tick_complete_lifecycle},
        {"submit_deadline_boundary_and_rejections", test_submit_deadline_boundary_and_rejections},
        {"bounded_fifo_queue_and_rejection_precedence", test_bounded_fifo_queue_and_rejection_precedence},
        {"queued_expiry_never_reaches_backend", test_queued_expiry_never_reaches_backend},
        {"running_expiry_requires_backend_confirmation", test_running_expiry_requires_backend_confirmation},
        {"cancel_user_queued_and_delivery_retry", test_cancel_user_queued_and_delivery_retry},
        {"backend_terminal_report_wins_after_cancel_requested", test_backend_terminal_report_wins_after_cancel_requested},
        {"start_rejection_and_failure_keep_scheduler_alive", test_start_rejection_and_failure_keep_scheduler_alive},
        {"duplicate_request_id_never_restarts", test_duplicate_request_id_never_restarts},
        {"bounded_history_and_dedup_window", test_bounded_history_and_dedup_window},
        {"event_log_is_bounded_and_ordered", test_event_log_is_bounded_and_ordered},
        {"ignored_reports_do_not_mutate_state", test_ignored_reports_do_not_mutate_state},
        {"lost_completion_confirmation_never_redispatches", test_lost_completion_confirmation_never_redispatches},
        {"domain_default_and_terminal_result_query", test_domain_default_and_terminal_result_query},
        {"cross_environment_shared_lifecycle_and_audit", test_cross_environment_shared_lifecycle_and_audit},
        {"cua_cancel_and_failures_do_not_block_rua", test_cua_cancel_and_failures_do_not_block_rua},
        {"rua_cancel_then_cua_dispatches", test_rua_cancel_then_cua_dispatches},
    };
    for (const TestCase& test : tests) {
        const int before = g_failures;
        test.fn();
        ++g_groups;
        std::printf("[%s] %s\n", g_failures == before ? "PASS" : "FAIL", test.name);
    }
    std::printf("skill runtime: %d groups / %d CHECK / %d failures\n", g_groups, g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
