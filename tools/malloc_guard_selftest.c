// SPDX-License-Identifier: MIT
// 验证注入器真的生效：不链接守卫库，全靠 dlsym 找到它导出的窗口 API。
//   1) 纯栈运算窗口内必须 0 次 malloc
//   2) 故意 malloc(64) 必须被计到 1 次
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*mark_fn)(void);
typedef uint64_t (*get_fn)(void);

static volatile double g_sink;

int main(void) {
    mark_fn mark = (mark_fn)dlsym(RTLD_DEFAULT, "detrt_guard_mark");
    get_fn delta_allocs = (get_fn)dlsym(RTLD_DEFAULT, "detrt_guard_delta_allocs");
    get_fn total_allocs = (get_fn)dlsym(RTLD_DEFAULT, "detrt_guard_total_allocs");
    if (mark == NULL || delta_allocs == NULL || total_allocs == NULL) {
        fprintf(stderr, "守卫库没有注入：先按 README 用 LD_PRELOAD / DYLD_INSERT_LIBRARIES 启动\n");
        return 2;
    }
    printf("守卫库已注入，进程启动至今 malloc 次数 = %llu\n", (unsigned long long)total_allocs());

    mark();
    double acc = 0.0;
    for (int i = 0; i < 1000000; ++i) acc += (double)(i % 7);
    g_sink = acc;
    const uint64_t window = delta_allocs();
    printf("[1] 1e6 次栈运算期间 malloc 次数 = %llu\n", (unsigned long long)window);

    mark();
    void *p = malloc(64);
    const uint64_t one = delta_allocs();
    free(p);
    printf("[2] 故意 malloc(64) 之后计数 = %llu\n", (unsigned long long)one);

    const int ok = (window == 0 && one == 1);
    printf("%s\n", ok ? "SELFTEST PASS" : "SELFTEST FAIL");
    return ok ? 0 : 1;
}
