// SPDX-License-Identifier: MIT
#pragma once
// 跨环境智能体执行运行时（Computer Use + Robot Use）：单线程、事件驱动、固定容量的确定性状态机
// （header-only，零第三方依赖）。
//
// 统一的是「技能执行管理协议」（SkillRequest -> SkillResult），不是底层动作控制：
//   - CUA（浏览器/桌面操作）与 RUA（机器人技能）共用同一套排队、期限、去重、取消确认、终态结果与事件；
//   - 领域由 SkillRequest::domain 显式标识（Unspecified 默认 / ComputerUse / RobotUse），随请求透传到
//     记录、事件与 SkillResult，供审计与后端分派；运行时不做领域授权、不做领域间优先级或配额；
//   - 运行时只做执行管理：技能规划与工具授权/参数校验由 Workbench/策略层负责；CUA 动作由 CUA 后端实现，
//     RUA 技能由 RUA 后端实现，均通过 SkillBackend 注入。本仓库未接真实浏览器/桌面或真实机器人。
//
// 设计边界（与上层规划解耦）：
//   - 有界：排队请求 <= QueueCapacity，保留记录 = 活跃 + 最多 HistoryCapacity 条终态，
//     事件日志最多 EventCapacity 条（超出丢最旧，events_dropped() 计数）。
//   - 单在途：同一时刻最多 1 个技能交给后端；在途技能未收到后端终态报告前不派发下一个。
//   - 时间：所有时刻由调用方传入单一单调时钟；now_ns >= deadline_ns 即过期。
//   - 诚实终态：运行中过期/取消先进入 CancelRequested 并请求后端取消；只有后端 report(Canceled)
//     才结束为 Canceled/Expired。后端报告 Completed/Failed 是最终事实，即使已请求取消也照实记录
//     （记录保留 cancel_cause 与 finished_ns 供上层判断是否迟到）。
//   - 不自动重试、不自动重放：start 同步被拒记 Failed；重复 request_id 返回 Duplicate；
//     确认丢失时一直停在 CancelRequested（fail-closed），由上层审计后决定下一步。
//   - 去重窗口 = 全部活跃记录 + 最近 HistoryCapacity 条终态记录；更早的终态记录被淘汰后，
//     其 request_id 不再被记住（有界内存的直接代价；需要更长窗口就调大 HistoryCapacity 或上层持久化去重）。
//
// 调用约定：submit() 只入队不启动；tick(now) 推进时间相关的迁移并派发；report() 由后端事件循环
// 喂入终态；cancel(request_id, now) 取消单个请求。now_ns 非递减由调用方保证，运行时不强制。
// 运行时本身不加锁，不宣称线程安全。

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace det_rt {

// 后端 start() 同步拒绝时的 result_code（Failed 终态）。
inline constexpr std::int32_t kSkillStartRejectedCode = -1;

// 技能所属领域。Unspecified 是默认值：不破坏未声明领域的既有调用，表示通用/未指定。
enum class SkillDomain : std::uint8_t {
    Unspecified = 0,  // 通用/未指定（默认，兼容既有调用）
    ComputerUse,      // CUA：浏览器/桌面操作（仅协议占位；本仓库未接真实浏览器/桌面）
    RobotUse,         // RUA：机器人技能（仅协议占位；本仓库未接真实模型/硬件）
};

struct SkillRequest {
    std::uint64_t request_id = 0;   // 去重键（CUA/RUA 共用一个命名空间）；0 也是合法 id
    std::uint64_t skill_id = 0;     // 不透明技能/参数标识，运行时只透传给后端
    std::uint64_t deadline_ns = 0;  // 绝对单调时刻；now_ns >= deadline_ns 即过期
    SkillDomain domain = SkillDomain::Unspecified;  // 领域；默认 Unspecified，放在末尾以兼容三字段聚合初始化
};

enum class SkillState : std::uint8_t {
    Queued,           // 已受理，尚未交给后端
    Running,          // 后端已受理，等待后端终态报告
    CancelRequested,  // 运行中到期或被取消：正在请求后端停止并等待确认（非终态）
    Completed,        // 后端报告成功
    Failed,           // 后端 start 同步拒绝，或后端报告失败
    Canceled,         // 排队中未到期被取消，或按 User 原因取消并获后端确认
    Expired,          // 排队中到期（从未交给后端），或按 Deadline 原因取消并获后端确认
};

[[nodiscard]] constexpr bool is_terminal(SkillState state) noexcept {
    return state == SkillState::Completed || state == SkillState::Failed ||
           state == SkillState::Canceled || state == SkillState::Expired;
}

enum class SkillCancelCause : std::uint8_t { None, User, Deadline };

enum class SkillReportKind : std::uint8_t { Completed, Failed, Canceled };

struct SkillReport {
    std::uint64_t request_id = 0;
    SkillReportKind kind = SkillReportKind::Failed;
    std::int32_t code = 0;  // 后端结果/错误码，原样写入记录与事件
};

struct SkillRecord {
    SkillRequest request{};
    SkillState state = SkillState::Queued;
    // 触发取消/过期的原因：排队中取消=User、排队中到期=Deadline、运行中取消/到期=首次请求原因；
    // 未经历取消/过期（正常完成、失败、后端自行停止）为 None；写入后不再改写。
    SkillCancelCause cancel_cause = SkillCancelCause::None;
    bool cancel_delivered = false;     // 后端是否已受理取消请求（不等于已停止）
    std::uint64_t submitted_ns = 0;
    std::uint64_t started_ns = 0;
    std::uint64_t finished_ns = 0;
    std::int32_t result_code = 0;
    std::uint64_t terminal_seq = 0;    // 进入终态的序号（>0），用于淘汰最旧终态
};

// 公开终态结果：仅由 result() 对处于终态的保留记录返回；state 必为 Completed/Failed/Canceled/Expired。
struct SkillResult {
    std::uint64_t request_id = 0;
    SkillDomain domain = SkillDomain::Unspecified;
    std::uint64_t skill_id = 0;
    SkillState state = SkillState::Failed;
    std::int32_t result_code = 0;
    std::uint64_t finished_ns = 0;
    SkillCancelCause cancel_cause = SkillCancelCause::None;
};

enum class SkillSubmitStatus : std::uint8_t {
    Accepted,
    Duplicate,  // request_id 仍在去重窗口内（排队/运行/等待确认/终态历史）
    Expired,    // 提交时 now_ns >= deadline_ns；从未入队，不进入去重表
    QueueFull,  // 排队请求已达 QueueCapacity；从未入队，不进入去重表
};

enum class SkillCancelStatus : std::uint8_t {
    NotFound,          // 不在保留记录中
    AlreadyTerminal,   // 目标已是终态，本次未做任何事
    ExpiredQueued,     // 排队中但调用时 now_ns >= deadline_ns：直接记 Expired，后端从未收到
    QueuedCanceled,    // 排队中且未到期：立即终态 Canceled，后端从未收到
    Requested,         // 运行中：进入 CancelRequested（取消请求已送达或待重试）
    AlreadyRequested,  // 已在 CancelRequested；若取消请求此前未送达则本次重试
};

enum class SkillEventKind : std::uint8_t {
    Accepted,            // 入队（Queued）
    RejectedDuplicate,   // code 无意义（0）
    RejectedExpired,
    RejectedQueueFull,
    RecordEvicted,       // code = 被淘汰记录的终态
    Started,             // Queued -> Running
    StartRejected,       // Queued -> Failed，code = kSkillStartRejectedCode
    CancelRequested,     // Running -> CancelRequested，code = SkillCancelCause
    CancelDelivered,     // 后端受理取消请求（仍未终态）
    Completed,
    Failed,
    Canceled,
    Expired,
    ReportIgnored,       // 无在途/不匹配/终态后的迟到报告，未改变任何状态
};

struct SkillEvent {
    std::uint64_t seq = 0;  // 全局单调事件序号（从 1 起；日志丢弃旧事件不会让它回退）
    std::uint64_t at_ns = 0;
    std::uint64_t request_id = 0;
    SkillDomain domain = SkillDomain::Unspecified;  // 已知时透传请求领域；未知请求为 Unspecified
    std::int32_t code = 0;
    SkillEventKind kind = SkillEventKind::Accepted;
};

// 可注入的异步后端。运行时保证传给 start() 的请求现在及以后都只由本运行时持有；
// 同一个请求的 start() 在确认终态前不会再次调用，终态确认后也不会自动重调。
// 后端回调不得抛异常（声明为 noexcept）；运行时的公开入口同样全部 noexcept。
class SkillBackend {
public:
    virtual ~SkillBackend() = default;

    // true = 已受理并开始执行（之后必须且只需汇报一次终态）；false = 同步拒绝，运行时记 Failed。
    virtual bool start(const SkillRequest& request) noexcept = 0;

    // 请求后端停止 request_id。返回 true 只表示取消请求已送达/被后端接受，不表示已经停止；
    // 停止只由 report({request_id, Canceled, ...}) 确认。返回 false 表示未送达，tick()/cancel() 会重试。
    // 返回 true 后后端仍须汇报终态：已停止报 Canceled；若已实际完成/失败则报 Completed/Failed。
    virtual bool request_cancel(std::uint64_t request_id) noexcept = 0;
};

template <std::size_t QueueCapacity = 8,
          std::size_t HistoryCapacity = 16,
          std::size_t EventCapacity = 64>
class SkillRuntime {
    static_assert(QueueCapacity >= 1, "排队容量至少为 1");
    static_assert(HistoryCapacity >= 1, "终态历史容量至少为 1");
    static_assert(EventCapacity >= 1, "事件容量至少为 1");

public:
    static constexpr std::size_t kQueueCapacity = QueueCapacity;
    static constexpr std::size_t kHistoryCapacity = HistoryCapacity;
    static constexpr std::size_t kEventCapacity = EventCapacity;
    static constexpr std::size_t kRecordCapacity = QueueCapacity + 1 + HistoryCapacity;

    explicit SkillRuntime(SkillBackend& backend) noexcept : backend_(&backend) {}
    SkillRuntime(const SkillRuntime&) = delete;
    SkillRuntime& operator=(const SkillRuntime&) = delete;

    // 只入队，不启动；调用 tick(now_ns) 才会派发。
    // 拒绝优先级：Duplicate（仍被保留的记录，含终态）> Expired（now >= deadline）> QueueFull。
    // 被拒绝的提交不建记录、不进入去重表、不触碰后端，只追加一条事件。
    SkillSubmitStatus submit(const SkillRequest& request, std::uint64_t now_ns) noexcept {
        if (find_slot(request.request_id) != kNoSlot) {
            emit(SkillEventKind::RejectedDuplicate, request.request_id, request.domain, now_ns, 0);
            return SkillSubmitStatus::Duplicate;
        }
        if (now_ns >= request.deadline_ns) {
            emit(SkillEventKind::RejectedExpired, request.request_id, request.domain, now_ns, 0);
            return SkillSubmitStatus::Expired;
        }
        if (queue_size_ == QueueCapacity) {
            emit(SkillEventKind::RejectedQueueFull, request.request_id, request.domain, now_ns, 0);
            return SkillSubmitStatus::QueueFull;
        }
        const std::size_t slot = allocate_slot();
        if (slot == kNoSlot) {  // 不变量保护：队列未满时记录表必有空槽，正常不可达
            emit(SkillEventKind::RejectedQueueFull, request.request_id, request.domain, now_ns, 0);
            return SkillSubmitStatus::QueueFull;
        }
        SkillRecord& rec = *records_[slot];
        rec.request = request;
        rec.submitted_ns = now_ns;
        queue_[queue_size_++] = slot;
        emit(SkillEventKind::Accepted, request.request_id, request.domain, now_ns, 0);
        return SkillSubmitStatus::Accepted;
    }

    // 推进时间：
    //   1) 所有排队项若 now >= deadline 则记 Expired(cancel_cause=Deadline) 并移出队列（绝不交给后端）；
    //   2) 在途项：Running 且到期 -> 进入 CancelRequested(Deadline) 并请求取消；
    //      CancelRequested 且取消请求未送达 -> 重试送达；在途项终态前直接返回，不派发下一个；
    //   3) 空闲时按 FIFO 派发队首；后端 start() 同步拒绝则记 Failed(kSkillStartRejectedCode) 并在同一拍尝试下一个。
    void tick(std::uint64_t now_ns) noexcept {
        for (std::size_t i = 0; i < queue_size_;) {
            SkillRecord& rec = *records_[queue_[i]];
            if (now_ns >= rec.request.deadline_ns) {
                remove_queued_at(i);
                rec.cancel_cause = SkillCancelCause::Deadline;
                finish(rec, SkillState::Expired, SkillEventKind::Expired, now_ns, 0);
            } else {
                ++i;
            }
        }
        if (in_flight_ != kNoSlot) {
            SkillRecord& rec = *records_[in_flight_];
            if (rec.state == SkillState::Running) {
                // 到期那一拍由 begin_cancel 尝试送达一次；未送达留到下一拍 tick() 重试
                if (now_ns >= rec.request.deadline_ns) begin_cancel(rec, SkillCancelCause::Deadline, now_ns);
            } else if (rec.state == SkillState::CancelRequested) {
                deliver_cancel(rec, now_ns);
            }
            return;
        }
        while (queue_size_ > 0) {
            const std::size_t slot = queue_[0];
            remove_queued_at(0);
            SkillRecord& rec = *records_[slot];
            assert(now_ns < rec.request.deadline_ns);  // 步骤 1 已用同一 now 清掉全部到期项
            rec.started_ns = now_ns;
            if (backend_->start(rec.request)) {
                rec.state = SkillState::Running;
                in_flight_ = slot;
                emit(SkillEventKind::Started, rec.request.request_id, rec.request.domain, now_ns, 0);
                return;
            }
            finish(rec, SkillState::Failed, SkillEventKind::StartRejected, now_ns, kSkillStartRejectedCode);
        }
    }

    // 取消单个请求：
    //   - 排队中：未到期立即终态 Canceled(cancel_cause=User)；已到期先记 Expired(cancel_cause=Deadline)；后端从未收到；
    //   - 运行中：进入 CancelRequested；now >= deadline 时原因记 Deadline（确认后终态 Expired），否则 User；
    //   - 已在 CancelRequested：不重复改状态，仅当取消请求此前未送达时重试一次。
    // cancel() 只处理目标请求，不推进其他排队项，也不派发。
    SkillCancelStatus cancel(std::uint64_t request_id, std::uint64_t now_ns) noexcept {
        const std::size_t slot = find_slot(request_id);
        if (slot == kNoSlot) return SkillCancelStatus::NotFound;
        SkillRecord& rec = *records_[slot];
        if (is_terminal(rec.state)) return SkillCancelStatus::AlreadyTerminal;
        if (rec.state == SkillState::Queued) {
            remove_queued_slot(slot);
            if (now_ns >= rec.request.deadline_ns) {
                rec.cancel_cause = SkillCancelCause::Deadline;
                finish(rec, SkillState::Expired, SkillEventKind::Expired, now_ns, 0);
                return SkillCancelStatus::ExpiredQueued;
            }
            rec.cancel_cause = SkillCancelCause::User;
            finish(rec, SkillState::Canceled, SkillEventKind::Canceled, now_ns, 0);
            return SkillCancelStatus::QueuedCanceled;
        }
        if (rec.state == SkillState::CancelRequested) {
            deliver_cancel(rec, now_ns);
            return SkillCancelStatus::AlreadyRequested;
        }
        begin_cancel(rec, now_ns >= rec.request.deadline_ns ? SkillCancelCause::Deadline : SkillCancelCause::User,
                     now_ns);
        return SkillCancelStatus::Requested;
    }

    // 后端异步终态报告。只有当前在途项的报告会被接受，返回 true；其余返回 false 并记 ReportIgnored：
    //   - Completed/Failed：按后端报告终态，即使已请求取消或已过 deadline（finished_ns/result_code 可查）；
    //   - Canceled：后端确认已停止；cancel_cause == Deadline 记 Expired，否则（User/None）记 Canceled；
    //   - 未知 request_id、排队项/非在途项、已终态后的迟到/重复报告、非法 kind 一律忽略。
    // 报告不会自动派发下一个；由调用方随后 tick(now_ns)。
    bool report(const SkillReport& report, std::uint64_t now_ns) noexcept {
        if (in_flight_ == kNoSlot) {
            emit(SkillEventKind::ReportIgnored, report.request_id, domain_of(report.request_id), now_ns, 0);
            return false;
        }
        SkillRecord& rec = *records_[in_flight_];
        if (rec.request.request_id != report.request_id) {
            emit(SkillEventKind::ReportIgnored, report.request_id, domain_of(report.request_id), now_ns, 0);
            return false;
        }
        switch (report.kind) {
            case SkillReportKind::Completed:
                finish(rec, SkillState::Completed, SkillEventKind::Completed, now_ns, report.code);
                break;
            case SkillReportKind::Failed:
                finish(rec, SkillState::Failed, SkillEventKind::Failed, now_ns, report.code);
                break;
            case SkillReportKind::Canceled:
                if (rec.state == SkillState::CancelRequested && rec.cancel_cause == SkillCancelCause::Deadline) {
                    finish(rec, SkillState::Expired, SkillEventKind::Expired, now_ns, report.code);
                } else {
                    finish(rec, SkillState::Canceled, SkillEventKind::Canceled, now_ns, report.code);
                }
                break;
            default:
                emit(SkillEventKind::ReportIgnored, report.request_id, rec.request.domain, now_ns, 0);
                return false;
        }
        in_flight_ = kNoSlot;
        return true;
    }

    // 查询：保留记录（活跃 + 最近至多 HistoryCapacity 条终态），未保留返回 nullptr。
    const SkillRecord* find(std::uint64_t request_id) const noexcept {
        const std::size_t slot = find_slot(request_id);
        return slot == kNoSlot ? nullptr : &*records_[slot];
    }
    const SkillRecord* in_flight() const noexcept {
        return in_flight_ == kNoSlot ? nullptr : &*records_[in_flight_];
    }
    // 终态结果查询：仅当 request_id 的保留记录处于终态时返回 SkillResult；
    // 未知 id、历史已淘汰、以及 Queued/Running/CancelRequested 一律返回 nullopt。
    std::optional<SkillResult> result(std::uint64_t request_id) const noexcept {
        const std::size_t slot = find_slot(request_id);
        if (slot == kNoSlot || !is_terminal(records_[slot]->state)) return std::nullopt;
        const SkillRecord& rec = *records_[slot];
        return SkillResult{rec.request.request_id, rec.request.domain, rec.request.skill_id, rec.state,
                           rec.result_code, rec.finished_ns, rec.cancel_cause};
    }
    std::size_t queued() const noexcept { return queue_size_; }
    std::size_t event_count() const noexcept { return event_count_; }
    std::uint64_t events_dropped() const noexcept { return events_dropped_; }
    // 有界遍历保留记录（槽位顺序，非时间顺序）；空槽返回 nullptr。
    // 供协议桥接层查询结果，避免调用方在运行时之外另存无界 ID 表。
    std::size_t record_slots() const noexcept { return kRecordCapacity; }
    const SkillRecord* record_at(std::size_t slot) const noexcept {
        return slot < kRecordCapacity && records_[slot] ? &*records_[slot] : nullptr;
    }
    // 事件按发生顺序保存最旧的在前、最新的在后；index < event_count()。
    const SkillEvent& event(std::size_t index) const noexcept {
        assert(index < event_count_);
        return events_[index];
    }

private:
    static constexpr std::size_t kNoSlot = kRecordCapacity;

    std::size_t find_slot(std::uint64_t request_id) const noexcept {
        for (std::size_t i = 0; i < kRecordCapacity; ++i) {
            if (records_[i] && records_[i]->request.request_id == request_id) return i;
        }
        return kNoSlot;
    }

    SkillDomain domain_of(std::uint64_t request_id) const noexcept {
        const std::size_t slot = find_slot(request_id);
        return slot == kNoSlot ? SkillDomain::Unspecified : records_[slot]->request.domain;
    }

    std::size_t allocate_slot() noexcept {
        for (std::size_t i = 0; i < kRecordCapacity; ++i) {
            if (!records_[i]) {
                records_[i].emplace();
                return i;
            }
        }
        return kNoSlot;
    }

    void remove_queued_at(std::size_t position) noexcept {
        for (std::size_t i = position + 1; i < queue_size_; ++i) queue_[i - 1] = queue_[i];
        --queue_size_;
    }

    void remove_queued_slot(std::size_t slot) noexcept {
        for (std::size_t i = 0; i < queue_size_; ++i) {
            if (queue_[i] == slot) {
                remove_queued_at(i);
                return;
            }
        }
    }

    void emit(SkillEventKind kind, std::uint64_t request_id, SkillDomain domain, std::uint64_t at_ns,
              std::int32_t code) noexcept {
        if (event_count_ == EventCapacity) {
            for (std::size_t i = 1; i < EventCapacity; ++i) events_[i - 1] = events_[i];
            event_count_ = EventCapacity - 1;
            ++events_dropped_;
        }
        events_[event_count_++] = SkillEvent{next_event_seq_++, at_ns, request_id, domain, code, kind};
    }

    void finish(SkillRecord& rec, SkillState state, SkillEventKind kind, std::uint64_t now_ns,
                std::int32_t code) noexcept {
        rec.state = state;
        rec.finished_ns = now_ns;
        rec.result_code = code;
        rec.terminal_seq = ++terminal_seq_;
        ++terminal_count_;
        emit(kind, rec.request.request_id, rec.request.domain, now_ns, code);
        evict_excess_history(now_ns);
    }

    // 终态历史超过 HistoryCapacity 时淘汰最旧的终态记录（只淘汰终态；活跃记录永不淘汰）。
    void evict_excess_history(std::uint64_t now_ns) noexcept {
        while (terminal_count_ > HistoryCapacity) {
            std::size_t victim = kNoSlot;
            for (std::size_t i = 0; i < kRecordCapacity; ++i) {
                if (!records_[i] || !is_terminal(records_[i]->state)) continue;
                if (victim == kNoSlot || records_[i]->terminal_seq < records_[victim]->terminal_seq) victim = i;
            }
            if (victim == kNoSlot) return;  // 不变量保护
            const std::uint64_t id = records_[victim]->request.request_id;
            const SkillDomain domain = records_[victim]->request.domain;
            const std::int32_t old_state = static_cast<std::int32_t>(records_[victim]->state);
            records_[victim].reset();
            --terminal_count_;
            emit(SkillEventKind::RecordEvicted, id, domain, now_ns, old_state);
        }
    }

    void begin_cancel(SkillRecord& rec, SkillCancelCause cause, std::uint64_t now_ns) noexcept {
        rec.state = SkillState::CancelRequested;
        rec.cancel_cause = cause;
        rec.cancel_delivered = false;
        emit(SkillEventKind::CancelRequested, rec.request.request_id, rec.request.domain, now_ns,
             static_cast<std::int32_t>(cause));
        deliver_cancel(rec, now_ns);
    }

    void deliver_cancel(SkillRecord& rec, std::uint64_t now_ns) noexcept {
        if (rec.cancel_delivered) return;
        if (backend_->request_cancel(rec.request.request_id)) {
            rec.cancel_delivered = true;
            emit(SkillEventKind::CancelDelivered, rec.request.request_id, rec.request.domain, now_ns, 0);
        }
    }

    SkillBackend* backend_;
    std::array<std::optional<SkillRecord>, kRecordCapacity> records_{};
    std::array<std::size_t, QueueCapacity> queue_{};
    std::array<SkillEvent, EventCapacity> events_{};
    std::size_t queue_size_ = 0;
    std::size_t in_flight_ = kNoSlot;
    std::size_t terminal_count_ = 0;
    std::size_t event_count_ = 0;
    std::uint64_t events_dropped_ = 0;
    std::uint64_t next_event_seq_ = 1;
    std::uint64_t terminal_seq_ = 0;
};

}  // namespace det_rt
