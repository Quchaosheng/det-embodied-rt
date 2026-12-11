// SPDX-License-Identifier: MIT
// 真·进程级拦截器：LD_PRELOAD（Linux）/ DYLD_INSERT_LIBRARIES（macOS）注入后，
// 链式劫持 malloc / calloc / realloc / free，统计次数与字节数。
//
// 与 include/det_rt/malloc_guard.hpp 的分工：
//   那个只拦 C++ operator new（单测里断言稳态 0 分配）；
//   这个连 C 库、驱动层、第三方库的 malloc 一起拦，用来验"整进程"的分配行为。
//
// 平台差异（实测踩过的坑）：
//   Linux 走 LD_PRELOAD + 符号覆盖，连 libc 内部调用一起拦；
//   macOS 用 __DATA,__interpose 表在启动早期会崩（dyld 初始化阶段 dlsym 重入），
//   所以 macOS 只做"静态链接自测"：把同一份计数逻辑编进被测程序，验证计数与窗口 API，
//   不宣称能拦系统库内部调用。
//
// 用法：
//   Linux : LD_PRELOAD=./libdetrt_mallocguard.so DETRT_GUARD=1 ./prog
//   macOS : DYLD_INSERT_LIBRARIES=./libdetrt_mallocguard.dylib DETRT_GUARD=1 ./prog
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void *(*malloc_fn)(size_t);
typedef void *(*calloc_fn)(size_t, size_t);
typedef void *(*realloc_fn)(void *, size_t);
typedef void (*free_fn)(void *);

static malloc_fn g_malloc;
static calloc_fn g_calloc;
static realloc_fn g_realloc;
static free_fn g_free;

static uint64_t g_allocs;
static uint64_t g_bytes;
static uint64_t g_frees;
static uint64_t g_mark_allocs;
static uint64_t g_mark_bytes;
static int g_enabled;

// dlsym 自己会分配内存：解析完成前用静态 arena 顶上，避免自举递归。
static unsigned char g_bootstrap[1 << 16];
static size_t g_bootstrap_used;

static void *bootstrap_alloc(size_t n) {
    n = (n + 15u) & ~(size_t)15u;
    if (g_bootstrap_used + n > sizeof g_bootstrap) return NULL;
    void *p = g_bootstrap + g_bootstrap_used;
    g_bootstrap_used += n;
    return p;
}

static int in_bootstrap(const void *p) {
    const unsigned char *q = (const unsigned char *)p;
    return q >= g_bootstrap && q < g_bootstrap + sizeof g_bootstrap;
}

static int g_resolving;  // dlsym 自身会 malloc，解析期间必须短路，否则无限递归

static void resolve(void) {
    if (g_malloc != NULL || g_resolving) return;
    g_resolving = 1;
    g_malloc = (malloc_fn)dlsym(RTLD_NEXT, "malloc");
    g_calloc = (calloc_fn)dlsym(RTLD_NEXT, "calloc");
    g_realloc = (realloc_fn)dlsym(RTLD_NEXT, "realloc");
    g_free = (free_fn)dlsym(RTLD_NEXT, "free");
    g_resolving = 0;
}

__attribute__((constructor)) static void guard_init(void) {
    const char *e = getenv("DETRT_GUARD");
    g_enabled = (e != NULL && e[0] == '1');
    resolve();
}

__attribute__((destructor)) static void guard_fini(void) {
    if (!g_enabled) return;
    fprintf(stderr, "[detrt-guard] allocs=%llu bytes=%llu frees=%llu\n", (unsigned long long)g_allocs,
            (unsigned long long)g_bytes, (unsigned long long)g_frees);
}

static void *guard_malloc(size_t n) {
    resolve();
    if (g_malloc == NULL) return bootstrap_alloc(n);
    void *p = g_malloc(n);
    if (g_enabled && p != NULL) {
        ++g_allocs;
        g_bytes += n;
    }
    return p;
}

static void *guard_calloc(size_t n, size_t size) {
    resolve();
    if (g_calloc == NULL) {
        const size_t total = n * size;
        void *p = bootstrap_alloc(total);
        if (p != NULL) {
            for (size_t i = 0; i < total; ++i) ((unsigned char *)p)[i] = 0;
        }
        return p;
    }
    void *p = g_calloc(n, size);
    if (g_enabled && p != NULL) {
        ++g_allocs;
        g_bytes += n * size;
    }
    return p;
}

static void *guard_realloc(void *old, size_t n) {
    if (old != NULL && in_bootstrap(old)) return NULL;
    resolve();
    if (g_realloc == NULL) return NULL;
    void *p = g_realloc(old, n);
    if (g_enabled && p != NULL) {
        ++g_allocs;
        g_bytes += n;
    }
    return p;
}

static void guard_free(void *p) {
    if (p == NULL || in_bootstrap(p)) return;
    resolve();
    if (g_free == NULL) return;
    if (g_enabled) ++g_frees;
    g_free(p);
}

// 符号覆盖：只在 Linux 上成立（LD_PRELOAD 后 libc 的调用也会走到这里）。
// macOS 上实测两条路都不通，所以本文件不参与 macOS 构建，见 build_guard.sh 的说明。
#if defined(__linux__)
void *malloc(size_t n) { return guard_malloc(n); }
void *calloc(size_t n, size_t size) { return guard_calloc(n, size); }
void *realloc(void *old, size_t n) { return guard_realloc(old, n); }
void free(void *p) { guard_free(p); }
#endif

// ---- 给被注入进程用的窗口 API（dlsym(RTLD_DEFAULT, ...) 取）----
void detrt_guard_mark(void) {
    g_mark_allocs = g_allocs;
    g_mark_bytes = g_bytes;
}

uint64_t detrt_guard_delta_allocs(void) { return g_allocs - g_mark_allocs; }
uint64_t detrt_guard_delta_bytes(void) { return g_bytes - g_mark_bytes; }
uint64_t detrt_guard_total_allocs(void) { return g_allocs; }
