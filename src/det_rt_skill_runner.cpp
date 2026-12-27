// SPDX-License-Identifier: MIT
// 把 header-only 的 SkillRuntime 暴露成 stdin/stdout 行协议，供 Workbench 前端后端
// 用真实 C++ 运行时执行 CUA/RUA 技能请求，而不是在 JavaScript 里重写状态机。
//
// 命令（每行一条，空行忽略）：
//   SUBMIT <request_id> <skill_id> <deadline_ns> <CUA|RUA|GENERIC> <now_ns>
//   TICK   <now_ns>
//   CANCEL <request_id> <now_ns>
//   REPORT <request_id> <COMPLETED|FAILED|CANCELED> <code> <now_ns>
//
// 每条命令输出一行 JSON：ok / status / queued / inflight / new_events / results / error(可选)。
// 后端 MatrixBackend 确定性地受理 start/request_cancel；终态由调用方 REPORT 驱动。
// 数值参数严格按十进制解析并检查范围（无符号 64 位；REPORT code 为 int32）；多余参数一律报错。
// new_events 以 SkillEvent.seq 为游标，运行时的 64 条环形事件日志回卷后仍持续输出新事件。
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

#include "det_rt/skill_runtime.hpp"

namespace {

using det_rt::SkillCancelStatus;
using det_rt::SkillDomain;
using det_rt::SkillEvent;
using det_rt::SkillEventKind;
using det_rt::SkillReport;
using det_rt::SkillReportKind;
using det_rt::SkillRequest;
using det_rt::SkillResult;
using det_rt::SkillRuntime;
using det_rt::SkillState;
using det_rt::SkillSubmitStatus;

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (const char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

const char* domain_name(SkillDomain d) {
    switch (d) {
        case SkillDomain::ComputerUse: return "ComputerUse";
        case SkillDomain::RobotUse: return "RobotUse";
        case SkillDomain::Unspecified: return "Unspecified";
    }
    return "Unspecified";
}

const char* state_name(SkillState s) {
    switch (s) {
        case SkillState::Queued: return "Queued";
        case SkillState::Running: return "Running";
        case SkillState::CancelRequested: return "CancelRequested";
        case SkillState::Completed: return "Completed";
        case SkillState::Failed: return "Failed";
        case SkillState::Canceled: return "Canceled";
        case SkillState::Expired: return "Expired";
    }
    return "Unknown";
}

const char* cause_name(det_rt::SkillCancelCause c) {
    switch (c) {
        case det_rt::SkillCancelCause::None: return "None";
        case det_rt::SkillCancelCause::User: return "User";
        case det_rt::SkillCancelCause::Deadline: return "Deadline";
    }
    return "None";
}

const char* event_name(SkillEventKind k) {
    switch (k) {
        case SkillEventKind::Accepted: return "Accepted";
        case SkillEventKind::RejectedDuplicate: return "RejectedDuplicate";
        case SkillEventKind::RejectedExpired: return "RejectedExpired";
        case SkillEventKind::RejectedQueueFull: return "RejectedQueueFull";
        case SkillEventKind::RecordEvicted: return "RecordEvicted";
        case SkillEventKind::Started: return "Started";
        case SkillEventKind::StartRejected: return "StartRejected";
        case SkillEventKind::CancelRequested: return "CancelRequested";
        case SkillEventKind::CancelDelivered: return "CancelDelivered";
        case SkillEventKind::Completed: return "Completed";
        case SkillEventKind::Failed: return "Failed";
        case SkillEventKind::Canceled: return "Canceled";
        case SkillEventKind::Expired: return "Expired";
        case SkillEventKind::ReportIgnored: return "ReportIgnored";
    }
    return "Unknown";
}

const char* submit_status_name(SkillSubmitStatus s) {
    switch (s) {
        case SkillSubmitStatus::Accepted: return "Accepted";
        case SkillSubmitStatus::Duplicate: return "Duplicate";
        case SkillSubmitStatus::Expired: return "Expired";
        case SkillSubmitStatus::QueueFull: return "QueueFull";
    }
    return "Unknown";
}

const char* cancel_status_name(SkillCancelStatus s) {
    switch (s) {
        case SkillCancelStatus::NotFound: return "NotFound";
        case SkillCancelStatus::AlreadyTerminal: return "AlreadyTerminal";
        case SkillCancelStatus::ExpiredQueued: return "ExpiredQueued";
        case SkillCancelStatus::QueuedCanceled: return "QueuedCanceled";
        case SkillCancelStatus::Requested: return "Requested";
        case SkillCancelStatus::AlreadyRequested: return "AlreadyRequested";
    }
    return "Unknown";
}

class DeterministicBackend final : public det_rt::SkillBackend {
public:
    bool start(const SkillRequest&) noexcept override {
        ++starts;
        return true;
    }
    bool request_cancel(std::uint64_t) noexcept override {
        ++cancel_requests;
        return true;
    }
    std::uint64_t starts{0};
    std::uint64_t cancel_requests{0};
};

void print_result(const SkillResult& r) {
    std::printf("{\"request_id\":%llu,\"skill_id\":%llu,\"domain\":\"%s\",\"state\":\"%s\","
                "\"result_code\":%d,\"finished_ns\":%llu,\"cancel_cause\":\"%s\"}",
                static_cast<unsigned long long>(r.request_id), static_cast<unsigned long long>(r.skill_id),
                domain_name(r.domain), state_name(r.state), r.result_code,
                static_cast<unsigned long long>(r.finished_ns), cause_name(r.cancel_cause));
}

bool parse_domain(const std::string& text, SkillDomain& out) {
    if (text == "CUA" || text == "ComputerUse" || text == "ComputerUseAgent") {
        out = SkillDomain::ComputerUse;
        return true;
    }
    if (text == "RUA" || text == "RobotUse" || text == "RobotUseAgent") {
        out = SkillDomain::RobotUse;
        return true;
    }
    if (text == "GENERIC" || text == "Unspecified") {
        out = SkillDomain::Unspecified;
        return true;
    }
    return false;
}

bool parse_report_kind(const std::string& text, SkillReportKind& out) {
    if (text == "COMPLETED" || text == "Completed") {
        out = SkillReportKind::Completed;
        return true;
    }
    if (text == "FAILED" || text == "Failed") {
        out = SkillReportKind::Failed;
        return true;
    }
    if (text == "CANCELED" || text == "Canceled") {
        out = SkillReportKind::Canceled;
        return true;
    }
    return false;
}

void print_error(const std::string& message) {
    std::printf("{\"ok\":false,\"status\":\"error\",\"error\":\"%s\"}\n", json_escape(message).c_str());
    std::fflush(stdout);
}

template <typename T>
bool parse_number(const std::string& text, T& out) {
    if (text.empty()) return false;
    T value{};
    const char* const first = text.data();
    const char* const last = first + text.size();
    const auto [ptr, ec] = std::from_chars(first, last, value);
    if (ec != std::errc{} || ptr != last) return false;
    out = value;
    return true;
}

bool has_extra_token(std::istringstream& in) {
    std::string extra;
    return static_cast<bool>(in >> extra);
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::printf("det_rt_skill_runner — SkillRuntime stdin/stdout bridge\n"
                        "commands: SUBMIT id skill deadline domain now | TICK now | CANCEL id now |\n"
                        "          REPORT id COMPLETED|FAILED|CANCELED code now\n"
                        "output: one JSON object per command\n");
            return 0;
        }
        std::fprintf(stderr, "det_rt_skill_runner: unknown argument: %s\n", arg.c_str());
        return 2;
    }

    DeterministicBackend backend;
    SkillRuntime<> rt(backend);
    std::uint64_t last_emitted_seq = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        std::istringstream in(line);
        std::string command;
        in >> command;
        bool ok = true;
        std::string error;
        std::string status = "ok";
        if (command == "SUBMIT") {
            std::string id_text, skill_text, deadline_text, domain_text, now_text;
            std::uint64_t id = 0, skill = 0, deadline = 0, now = 0;
            SkillDomain domain = SkillDomain::Unspecified;
            if (!(in >> id_text >> skill_text >> deadline_text >> domain_text >> now_text) || has_extra_token(in) ||
                !parse_number(id_text, id) || !parse_number(skill_text, skill) ||
                !parse_number(deadline_text, deadline) || !parse_number(now_text, now) ||
                !parse_domain(domain_text, domain)) {
                ok = false;
                error = "usage: SUBMIT <request_id> <skill_id> <deadline_ns> <CUA|RUA|GENERIC> <now_ns>";
            } else {
                const SkillRequest request{id, skill, deadline, domain};
                status = submit_status_name(rt.submit(request, now));
            }
        } else if (command == "TICK") {
            std::string now_text;
            std::uint64_t now = 0;
            if (!(in >> now_text) || has_extra_token(in) || !parse_number(now_text, now)) {
                ok = false;
                error = "usage: TICK <now_ns>";
            } else {
                rt.tick(now);
            }
        } else if (command == "CANCEL") {
            std::string id_text, now_text;
            std::uint64_t id = 0, now = 0;
            if (!(in >> id_text >> now_text) || has_extra_token(in) || !parse_number(id_text, id) ||
                !parse_number(now_text, now)) {
                ok = false;
                error = "usage: CANCEL <request_id> <now_ns>";
            } else {
                status = cancel_status_name(rt.cancel(id, now));
            }
        } else if (command == "REPORT") {
            std::string id_text, kind_text, code_text, now_text;
            std::uint64_t id = 0, now = 0;
            std::int32_t code = 0;
            SkillReportKind kind = SkillReportKind::Failed;
            if (!(in >> id_text >> kind_text >> code_text >> now_text) || has_extra_token(in) ||
                !parse_number(id_text, id) || !parse_report_kind(kind_text, kind) ||
                !parse_number(code_text, code) || !parse_number(now_text, now)) {
                ok = false;
                error = "usage: REPORT <request_id> <COMPLETED|FAILED|CANCELED> <code> <now_ns>";
            } else {
                status = rt.report(SkillReport{id, kind, code}, now) ? "Accepted" : "Ignored";
            }
        } else {
            ok = false;
            error = "unknown command: " + command;
        }
        if (!ok) {
            print_error(error);
            continue;
        }

        std::printf("{\"ok\":true,\"cmd\":\"%s\",\"status\":\"%s\",\"queued\":%zu,\"inflight\":",
                    json_escape(command).c_str(), json_escape(status).c_str(), rt.queued());
        const det_rt::SkillRecord* inflight = rt.in_flight();
        if (inflight == nullptr) {
            std::printf("null");
        } else {
            std::printf("{\"request_id\":%llu,\"state\":\"%s\",\"domain\":\"%s\"}",
                        static_cast<unsigned long long>(inflight->request.request_id),
                        state_name(inflight->state), domain_name(inflight->request.domain));
        }
        std::printf(",\"new_events\":[");
        bool first_event = true;
        for (std::size_t i = 0; i < rt.event_count(); ++i) {
            const SkillEvent& ev = rt.event(i);
            if (ev.seq <= last_emitted_seq) continue;
            if (!first_event) std::printf(",");
            first_event = false;
            std::printf("{\"seq\":%llu,\"at_ns\":%llu,\"request_id\":%llu,\"domain\":\"%s\","
                        "\"kind\":\"%s\",\"code\":%d}",
                        static_cast<unsigned long long>(ev.seq), static_cast<unsigned long long>(ev.at_ns),
                        static_cast<unsigned long long>(ev.request_id), domain_name(ev.domain),
                        event_name(ev.kind), ev.code);
            last_emitted_seq = ev.seq;
        }
        std::printf("],\"results\":[");
        bool first_result = true;
        for (std::size_t slot = 0; slot < rt.record_slots(); ++slot) {
            const det_rt::SkillRecord* rec = rt.record_at(slot);
            if (rec == nullptr || !det_rt::is_terminal(rec->state)) continue;
            const auto result = rt.result(rec->request.request_id);
            if (!result) continue;
            if (!first_result) std::printf(",");
            first_result = false;
            print_result(*result);
        }
        std::printf("],\"starts\":%llu,\"cancel_requests\":%llu,\"events_dropped\":%llu}\n",
                    static_cast<unsigned long long>(backend.starts),
                    static_cast<unsigned long long>(backend.cancel_requests),
                    static_cast<unsigned long long>(rt.events_dropped()));
        std::fflush(stdout);
    }
    return 0;
}
