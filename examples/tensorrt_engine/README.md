# examples/tensorrt_engine

把 `det-embodied-rt` 的引擎层接到真 TensorRT engine 上。**本目录不参与默认构建**，
需要 Linux + CUDA 12.x + TensorRT 10。

## 1. 导出 engine（在工作站上做，不要在板子上做）

```bash
# SmolVLA 固定 batch=1、固定形状导出 ONNX
python -m lerobot.export --policy-path lerobot/smolvla_base --output smolvla.onnx   # 按你实际脚本改

trtexec --onnx=smolvla.onnx --saveEngine=smolvla_fp16.engine --fp16 \
        --minShapes=images:1x3x256x256 --optShapes=images:1x3x256x256 --maxShapes=images:1x3x256x256
```

要点：

- **形状必须固定**，否则每帧重新捕获 kernel，延迟抖动全毁；
- engine 与 TensorRT 版本强绑定，板子上的版本必须与生成端一致；
- 先在 x86 上用 `trtexec --loadEngine=... --dumpProfile` 看一遍每层耗时，再上板。

## 2. 编译这个示例

```bash
TRT=/usr/include/aarch64-linux-gnu        # JetPack 的 TensorRT 头文件位置
g++ -std=c++20 -O2 -Wall -Wextra -I../../include -I"$TRT" \
    tensorrt_engine.cpp -o trt_engine_demo \
    -L/usr/lib/aarch64-linux-gnu -lnvinfer -lcudart
```

（示例只提供 `TensorRtEngine` 类；真正跑起来需要把它塞进 `det_rt_demo` 的引擎位置。）

## 3. 接进 demo（一行改动）

`src/det_rt_demo.cpp` 里把：

```cpp
det_rt::SyntheticEngine engine(10'000'000ULL, 2'000'000ULL);
```

换成：

```cpp
det_rt::TensorRtEngine engine("/path/smolvla_fp16.engine", /*arena_bytes=*/512ULL << 20);
```

其余不动。`IEngine` 的契约就是"给一帧观测，还一块动作"，换引擎不碰控制环。

## 4. 上板后要盯的四个数

| 观察点 | 期望 | 不符合说明什么 |
|---|---|---|
| `arena_used()` | < `arena_bytes`，且与 `plan_static_arena` 的估算差 < 10% | 规划器低估了激活张量，要重新跑 `det_rt_bench` 的 arena 规划 |
| `enqueueV3` 返回 false | 不应发生 | 形状/绑定地址与 engine 不符 |
| demo 的 `chunks` 数 | 与合成引擎接近 | 推理变慢导致丢块，正常；但要看丢块是否被 fail-closed 兜住 |
| `tegrastats` 的 `GR3D_FREQ` | 不应长期贴上限 | 说明功耗墙先撞到了，延迟数字不能代表算法 |

## 5. 已知没做的

- 没有 `V4L2`/`dma-buf` 输入：现在是 `cudaMemcpyAsync` 从 pinned 缓冲拷，真实板端应该走 dma-buf 直映；
- 没有多流抢占：`SmPartitionManager` 只在 `DET_RT_ENABLE_CUDA=ON` 时编进来，示例里没用上；
- 没有 CUDA Graph 捕获：`enqueueV3` 每次走正常 launch 路径。
