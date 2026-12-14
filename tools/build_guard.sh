#!/usr/bin/env bash
# 进程级 malloc 守卫：只在 Linux 上构建并自测（LD_PRELOAD 符号覆盖）。
# macOS 上 dyld 的插桩路径实测会 SIGSEGV（初始化阶段 dlsym 重入），所以这里直接跳过而不是假装通过。
set -euo pipefail
cd "$(dirname "$0")"
CC=${CC:-/usr/bin/clang}

if [ "$(uname -s)" != "Linux" ]; then
    echo "跳过：进程级 malloc 拦截只在 Linux 上验证（本机 $(uname -s)）。" >&2
    echo "macOS 上 __DATA,__interpose 在 dyld 初始化阶段会崩，已实测；可执行文件自定义 malloc 也不会被自身调用绑定。" >&2
    exit 2
fi

mkdir -p build
"$CC" -O2 -fPIC -shared -o build/libdetrt_mallocguard.so malloc_guard_preload.c -ldl
# 自测里的 malloc(64)/free 故意不做任何使用，-O2 下 clang 会把这对分配消掉，
# 导致 LD_PRELOAD 根本看不到它、自测误报 FAIL。关掉这两个 builtin 的消除。
"$CC" -O2 -fno-builtin-malloc -fno-builtin-free -Wall -Wextra -Werror \
    -o build/malloc_guard_selftest malloc_guard_selftest.c -ldl
LD_PRELOAD="$PWD/build/libdetrt_mallocguard.so" DETRT_GUARD=1 ./build/malloc_guard_selftest
