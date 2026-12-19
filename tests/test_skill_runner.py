#!/usr/bin/env python3
"""Stdlib integration check for build/det_rt_skill_runner (real SkillRuntime + line protocol)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "build" / "det_rt_skill_runner"


def run(lines: list[str]) -> list[dict]:
    completed = subprocess.run(
        [str(RUNNER)], input="\n".join(lines) + "\n", text=True, capture_output=True, timeout=10
    )
    assert completed.returncode == 0, completed.stderr
    return [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]


def main() -> int:
    if not RUNNER.is_file():
        print(f"missing runner: {RUNNER} (run ./build.sh)")
        return 1
    rows = run(
        [
            "SUBMIT 1 101 600 CUA 0",
            "SUBMIT 1 101 600 CUA 0",
            "TICK 0",
            "REPORT 1 COMPLETED 0 100",
            "SUBMIT 2 102 2000 RUA 100",
            "TICK 100",
            "SUBMIT 3 103 2000 RUA 100",
            "TICK 110",
            "CANCEL 2 150",
            "TICK 160",
            "REPORT 2 CANCELED 0 180",
            "TICK 180",
            "REPORT 3 COMPLETED 0 200",
        ]
    )
    assert len(rows) == 13 and all(row["ok"] for row in rows)
    assert rows[0]["status"] == "Accepted" and rows[0]["new_events"][0]["kind"] == "Accepted"
    assert rows[1]["status"] == "Duplicate" and rows[1]["new_events"][0]["kind"] == "RejectedDuplicate"
    assert rows[2]["inflight"] == {"request_id": 1, "state": "Running", "domain": "ComputerUse"}
    assert rows[3]["new_events"][0]["kind"] == "Completed"
    assert rows[6]["inflight"] == {"request_id": 2, "state": "Running", "domain": "RobotUse"}
    assert rows[8]["status"] == "Requested" and rows[8]["inflight"]["state"] == "CancelRequested"
    assert [event["kind"] for event in rows[8]["new_events"]] == ["CancelRequested", "CancelDelivered"]
    assert rows[9]["inflight"]["state"] == "CancelRequested" and rows[9]["queued"] == 1
    assert rows[10]["new_events"][0]["kind"] == "Canceled"
    assert rows[11]["inflight"] == {"request_id": 3, "state": "Running", "domain": "RobotUse"}
    final = [(item["request_id"], item["state"], item["cancel_cause"]) for item in rows[-1]["results"]]
    assert final == [(1, "Completed", "None"), (2, "Canceled", "User"), (3, "Completed", "None")], final

    boundary = run(
        [
            "SUBMIT 9 1 100 RUA 100",
            "SUBMIT 8 1 101 RUA 0",
            "TICK 0",
            "REPORT 8 COMPLETED 0 50",
        ]
    )
    assert boundary[0]["status"] == "Expired" and boundary[0]["new_events"][0]["kind"] == "RejectedExpired"
    assert boundary[1]["status"] == "Accepted" and boundary[2]["inflight"]["request_id"] == 8

    # 1) 事件日志容量 64 回卷后仍按 seq 持续输出（32 个请求 ×3 + 16 条 RecordEvicted = 112 条）。
    wrapped_lines: list[str] = []
    now = 0
    for request_id in range(1, 33):
        now += 1000
        wrapped_lines += [f"SUBMIT {request_id} 1 {now + 5000} RUA {now}", f"TICK {now}", f"REPORT {request_id} COMPLETED 0 {now + 1}"]
    wrapped = run(wrapped_lines)
    assert all(row["ok"] for row in wrapped)
    events = [event for row in wrapped for event in row["new_events"]]
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1)), events[-5:]
    assert len(events) == 112 and wrapped[-1]["events_dropped"] == 112 - 64
    assert events[-2]["kind"] == "Completed" and events[-2]["request_id"] == 32
    assert events[-1]["kind"] == "RecordEvicted" and events[-1]["request_id"] == 16
    assert all(row["new_events"] for row in wrapped), "every command must still emit its own new event after wrap"

    # 2) results 只来自运行时保留的有界记录（HistoryCapacity=16），不随已提交请求数增长。
    results = wrapped[-1]["results"]
    assert 0 < len(results) <= 16, len(results)
    assert {item["request_id"] for item in results} == set(range(17, 33))
    assert all(item["state"] == "Completed" for item in results)
    # 3) 单条命令之间事件被丢弃时，seq 出现缺口且 events_dropped 如实计数。
    flooded = run(["SUBMIT 1 1 100000 RUA 0"] + ["SUBMIT 1 1 100000 RUA 0"] * 100)
    assert flooded[0]["new_events"][0]["seq"] == 1
    assert flooded[1]["new_events"][0]["seq"] == 2 and flooded[1]["status"] == "Duplicate"
    tail = flooded[-1]["new_events"]
    assert tail and tail[-1]["seq"] == 101 and tail[0]["seq"] > 2, tail
    assert flooded[-1]["events_dropped"] == 101 - 64  # 环形日志只保留最近 64 条

    # 4) 数值参数严格解析：负数 deadline、溢出 code、多余参数、非数字全部拒绝且不改变状态。
    invalid = run(
        [
            "SUBMIT 1 1 -1 RUA 0",
            "SUBMIT 1 1 18446744073709551616 RUA 0",
            "SUBMIT 1 +1 100 RUA 0",
            "SUBMIT 1 1 100 RUA 0 extra",
            "TICK 0 extra",
            "TICK abc",
            "CANCEL 1 0 extra",
            "REPORT 1 COMPLETED 4294967296 10",
            "REPORT 1 COMPLETED 2147483648 10",
            "REPORT 1 COMPLETED -2147483649 10",
            "REPORT 1 COMPLETED 0 10 extra",
            "REPORT 1 COMPLETED 0x10 10",
        ]
    )
    assert len(invalid) == 12 and not any(row["ok"] for row in invalid), invalid
    assert all(row["status"] == "error" and row["error"] for row in invalid)
    valid = run(
        [
            "SUBMIT 1 1 100 RUA 0",
            "TICK 0",
            "REPORT 1 FAILED -2147483648 10",
            "TICK 20",
        ]
    )
    assert all(row["ok"] for row in valid), valid
    assert valid[-1]["results"] == [
        {
            "request_id": 1,
            "skill_id": 1,
            "domain": "RobotUse",
            "state": "Failed",
            "result_code": -2147483648,
            "finished_ns": 10,
            "cancel_cause": "None",
        }
    ], valid[-1]["results"]
    print("skill runner integration: 4 scenarios PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
