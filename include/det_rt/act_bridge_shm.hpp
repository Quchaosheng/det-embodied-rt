// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>

// det_rt_act_bridge 可选共享内存传输（--transport shm）的内存布局，与
// experiments/closed_loop/runtime_worker.py 中的控制块偏移常量一一对应。
//
// 映射布局（Linux POSIX shm_open + mmap）：
//   [0, kControlBytes)                      ShmControl（本文件）
//   [req_region_off, +slots * req_slot_stride)   请求槽位：RequestHeader(88B) + RGB 字节
//   [resp_region_off, +slots * resp_slot_stride] 响应槽位：ResponseHeader(40B) + payload
//   （槽位 stride 与各区域偏移由 bridge 写入控制块，客户端读取，不硬编码）
//
// 序号协议（std::atomic_ref acquire/release；客户端 Python 用普通内存访问 + 顺序一致性语义）：
//   - 客户端把第 n 帧（n 从 1 开始）写入槽位 (n-1)%slots，完成后 req_seq.store(n, release)。
//   - 服务端看到 req_seq >= n，按序处理槽位 (n-1)%slots，写入响应后 resp_seq.store(n, release)；
//     若环境变量 DET_RT_SHM_EVENTFD 指定了继承来的 eventfd 描述符，同时 write(fd, 1, 8) 唤醒等待者。
//   - 客户端在 resp_seq >= n 后读取响应槽位；保证未完成请求数 < slots，不会覆盖未处理槽位。
namespace det_rt::act_bridge_shm {

inline constexpr std::uint32_t kMagic = 0x4D485344U;  // 'DSHM'（小端）
inline constexpr std::uint32_t kVersion = 1U;
inline constexpr std::uint32_t kSlots = 2U;
inline constexpr std::size_t kControlBytes = 128;
inline constexpr std::size_t kMaxErrorBytes = 512;
inline constexpr std::size_t kShmAlign = 64;

// 控制块 128 字节（偏移与 Python 侧常量一致，见 runtime_worker.py）。
struct ShmControl {
    std::uint32_t magic;            // 0   kMagic
    std::uint32_t version;          // 4   kVersion
    std::uint32_t slots;            // 8   kSlots
    std::uint32_t server_pid;       // 12  bridge 进程 pid
    std::uint64_t req_region_off;   // 16  请求区域起始偏移
    std::uint64_t resp_region_off;  // 24  响应区域起始偏移
    std::uint64_t req_slot_stride;  // 32  单个请求槽位字节数
    std::uint64_t resp_slot_stride; // 40  单个响应槽位字节数
    std::uint64_t total_bytes;      // 48  整块映射大小
    std::uint64_t reserved0;        // 56
    std::uint32_t req_seq;          // 64  客户端发布的最新请求序号（原子）
    std::uint32_t resp_seq;         // 68  服务端已发布的最新响应序号（原子）
    std::uint32_t stop;             // 72  客户端请求服务端退出（原子）
    std::uint32_t reserved1;        // 76
    std::uint8_t pad[kControlBytes - 80];
};
static_assert(sizeof(ShmControl) == kControlBytes, "ShmControl 必须正好 128 字节");
static_assert(offsetof(ShmControl, req_seq) == 64 && offsetof(ShmControl, resp_seq) == 68 &&
                  offsetof(ShmControl, stop) == 72,
              "ShmControl 原子字段偏移必须与 runtime_worker.py 一致");

}  // namespace det_rt::act_bridge_shm
