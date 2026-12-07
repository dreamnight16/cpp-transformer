[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

---

# cpp-transformer

一个用 C++20 从零实现的 decoder-only Transformer。规模小到可以一次读完，数值结果与 PyTorch 逐层对拍。

这个项目的目的是把 GPT 类模型的机制摊开：带 stride 的张量、因果 mask 的注意力、LayerNorm、GELU、贪心解码、KV Cache，以及一个小型反向模式自动微分与训练循环。底层没有深度学习框架。

![架构图：命令行、测试与 PyTorch 导出器共用同一个 C++ 库，库内分为张量、算子、模型与自动微分层；固定数据与基准输出提供证据](docs/architecture.png)

*本仓库模块边界与数据流示意图；不是界面 mock-up。*

## 当前状态

| 模块 | 状态 |
|------|------|
| 张量、视图、基础算子 | 已实现，与 PyTorch 固定数据对拍 |
| Tiny GPT 前向 | 已实现，逐层对拍 |
| KV Cache 与增量解码 | 已实现，与整段前向结果等价性检查 |
| 贪心生成 | 已实现 |
| 字符级 Tokenizer | 已实现 |
| 自动微分 | 已实现，全模型梯度与 PyTorch 对拍 |
| 训练循环 | 已实现单序列训练；无调度器、数据加载器或验证集 |
| SIMD、BLAS、CUDA | AVX2/FMA 行内核可选（默认关闭）；BLAS 与 CUDA 未实现 |
| 量化 | 未实现 |

仓库中的 `data/tiny.ctf` 权重是随机初始化得到的。用它生成的结果是任意文本，只能说明推理链路工作，不代表语言质量。下面的训练示例会在 32 token 语料上过拟合，可本地复现。

## 已实现内容

- **张量**：shape、stride、存储偏移、共享所有权，以及 `reshape`、`transpose`、`slice` 产生的视图。`broadcast_to` 与二元 `add` 支持右对齐广播；广播结果是连续副本，不是零 stride 视图。
- **算子**：矩阵乘（2D 与同 batch 3D，支持非连续输入，按输出列与 K 维分块，可选对独立输出分块启用 OpenMP，可选 AVX2/FMA 行内核）、加法、精确 GELU（erf 形式）、softmax、LayerNorm、Linear、平均交叉熵。
- **模型**：2 层 decoder-only Transformer，pre-LN 结构，可学习位置编码，2 个注意力头，GELU 前馈网络，输出头不共享词嵌入权重。
- **推理**：整段前向、KV Cache 增量解码、贪心生成。
- **自动微分**：在每次前向时重建的计算图上做反向模式求导，重复 `backward` 可累积梯度，Adam 优化器带偏差修正。
- **训练**：`TrainableGPT` 把全部权重暴露为自动微分叶子节点，`lm_loss` 在 token 序列上做下一 token 预测。
- **序列化**：CTF1 权重格式与字符级词表。
- **命令行**：模型信息、生成、训练、微基准。
- **测试**：52 个测试，包含算子、模型中间激活、训练损失和全部 30 个参数梯度的 PyTorch 参考对比，以及随机 shape/布局检查、分块路径的多块与边界形状检查和极值契约检查。

默认规模是刻意压小的：词表 64，上下文 32，2 层，2 头，嵌入维度 32，每头 16 维。全模型共 30,656 个参数。

## 快速开始

依赖：CMake 3.20 及以上，支持 C++20 的编译器。Ninja 可选。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Windows 上使用 MSYS2 UCRT64 时，如果编译器不在 `PATH` 中，需要显式指定：

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER=C:/path/to/msys64/ucrt64/bin/g++.exe
cmake --build build
.\build\ct_tests.exe
```

`CT_ENABLE_OPENMP` 默认关闭。配置时加 `-DCT_ENABLE_OPENMP=ON` 可并行化互不重叠的矩阵乘输出分块；模型其余路径仍为单线程。

`CT_ENABLE_AVX2` 也默认关闭。开启后矩阵乘的行内核使用 AVX2/FMA intrinsics，生成的二进制要求 CPU 支持 AVX2；列尾仍走标量循环，同一套测试会同时跑两种构建。

### 查看模型信息

```bash
./build/ct_cli info data/tiny.ctf
```

### 生成

```bash
./build/ct_cli generate data/tiny.ctf data/vocab.txt "Hello" 8
```

随机权重下的一次实际输出：

```
tokens: 33 4 11 11 14 11 20 58 7 40 14 33 4
text: Hellolu6hOoHe
```

### 训练

训练命令每一步都会重建计算图，计算平均交叉熵，再用 Adam 更新参数。输入文件先用字符级 tokenizer 编码，再截断到模型上下文长度；这是单序列演示循环，不是通用训练管线。

```bash
./build/ct_cli train data/tiny.ctf data/vocab.txt examples/train.txt 300 0.01 build/trained.ctf
```

在 tiny 模型上的一次实际结果：

```
step 30 loss 0.02077
trained 300 steps on 32 tokens; loss 4.11306 -> 0.00051
saved build/trained.ctf
```

用 `build/trained.ctf` 生成会继续它记住的语料：`hello world. hello world. hello h`。检查点写出的仍是 CTF1 格式，`info` 与 `generate` 可以直接读取。

### 基准

```bash
./build/ct_cli bench data/tiny.ctf 20
```

基准输出 256×256×256 矩阵乘速率与 32 token 前向速率；加 `--env` 还会输出编译器、C++ 标准、OpenMP 状态与硬件线程数。在 AMD Ryzen 9 9955HX3D、GCC 16.1.0、`-O3` 下，分块前为 11.4–12.2 ms（2.8–2.9 GFLOP/s）；分块后默认构建 14 次独立运行为 1.05–1.45 ms（23.2–31.9 GFLOP/s），波动来自共享机器的运行间差异。`CT_ENABLE_OPENMP=ON` 时为 0.72–0.76 ms（44.2–46.4 GFLOP/s）。之后用每组 3 个进程、500 次迭代复测：默认构建 1.11–1.27 ms（26.4–30.3 GFLOP/s），`CT_ENABLE_AVX2=ON` 为 0.84–0.87 ms（38.7–40.1），`CT_ENABLE_OPENMP=ON` 为 0.66–0.75 ms（44.9–50.8），两者同时开启为 0.56–0.60 ms（55.6–59.5）。32 token 前向在 6.3 万–8.3 万 tokens/s 区间，变化的是矩阵乘。这仍是单一尺寸的冒烟测试，不是调优后的 kernel；原始运行、机器信息与方法见 `docs/numerics.md`。

## 数值验证

PyTorch 参考实现位于 `tools/export_reference.py`，与 C++ 实现相互独立。它生成：

- `data/tiny.ctf`：固定随机种子的权重。
- `data/golden/tiny.ctf`：embedding、第一层 QKV、注意力输出、两层 block 输出、最终 norm、整段 logits、逐 token KV Cache logits。
- `data/golden/ops.ctf`：matmul、softmax、LayerNorm、GELU、Linear、交叉熵的固定数据。
- `data/golden/train.ctf`：训练损失与全部参数梯度，由独立的 PyTorch 前向/反向生成。

这些数据已提交到仓库，因此运行 C++ 测试不需要安装 PyTorch。重新生成的方式：

```bash
python -m pip install torch
python tools/export_reference.py
```

参考实现内部还会比较整段前向与逐 token KV Cache 解码，两者最大差小于 `1e-7`。训练固定数据的损失为 `4.181695`，C++ 的损失和全部 30 个参数梯度都在 `docs/numerics.md` 所列容差内。LayerNorm 的非均匀缩放还另外用中心差分在 C++ 测试中检查。

## 目录结构

```
include/ct/        公共头文件
src/               张量、算子、自动微分、训练、文件格式、Tokenizer、模型
tests/             测试框架与数值对比
tools/             命令行与 PyTorch 参考导出
data/              词表、权重、参考张量
examples/          CLI 演示使用的微型训练语料
docs/              架构、数值验证、文件格式、阅读路径
```

## 已知限制

- 仅 CPU；矩阵乘做缓存分块，可选 AVX2/FMA 行内核（默认关闭）。AVX2 构建要求 CPU 支持 AVX2 与 FMA；没有 BLAS 或 CUDA 路径。
- 训练是命令行里的单序列循环，没有数据加载器、学习率调度、梯度裁剪、验证集或断点续训。项目不声称自己是训练框架。
- 只有字符级 Tokenizer，没有接入 BPE 或 SentencePiece。
- 只有一种结构。LayerNorm 位置、位置编码和激活函数固定，文档见 `docs/architecture.md`。
- 基准是单一尺寸的冒烟测试，不是系统性的 CPU 性能研究，也不是调优后的 kernel。
- 广播会实际展开数据；没有零 stride 的扩展视图，自动微分图也不做广播。

## 参与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。问题报告请附命令、构建配置与完整输出；数值改动需要独立参考实现和明确容差。

## 许可证

MIT，见 [LICENSE](LICENSE)。
