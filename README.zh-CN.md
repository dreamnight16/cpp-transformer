[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

---

# cpp-transformer

一个用 C++20 从零实现的 decoder-only Transformer。规模小到可以一次读完，数值结果与 PyTorch 逐层对拍。

这个项目的目的是把 GPT 类模型的机制摊开：带 stride 的张量、因果 mask 的注意力、LayerNorm、GELU、贪心解码和 KV Cache。底层没有深度学习框架。当前版本只覆盖推理，训练尚未实现。

## 当前状态

| 模块 | 状态 |
|------|------|
| 张量、视图、基础算子 | 已实现，与 PyTorch 固定数据对拍 |
| Tiny GPT 前向 | 已实现，逐层对拍 |
| KV Cache 与增量解码 | 已实现，与整段前向结果等价性检查 |
| 贪心生成 | 已实现 |
| 字符级 Tokenizer | 已实现 |
| 自动微分与训练 | 未实现 |
| SIMD、BLAS、CUDA | 未实现 |
| 量化 | 未实现 |

仓库中的权重是随机初始化得到的。因此生成结果是任意文本，只能说明推理链路工作，不代表语言质量。

## 已实现内容

- **张量**：shape、stride、存储偏移、共享所有权，以及 `reshape`、`transpose`、`slice` 产生的视图。
- **算子**：矩阵乘（2D 与同 batch 3D，支持非连续输入）、加法、精确 GELU（erf 形式）、softmax、LayerNorm、Linear、平均交叉熵。
- **模型**：2 层 decoder-only Transformer，pre-LN 结构，可学习位置编码，2 个注意力头，GELU 前馈网络，输出头不共享词嵌入权重。
- **推理**：整段前向、KV Cache 增量解码、贪心生成。
- **序列化**：CTF1 权重格式与字符级词表。
- **命令行**：模型信息、生成、微基准。
- **测试**：26 个测试，包含算子与模型中间激活的 PyTorch 参考对比。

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

### 基准

```bash
./build/ct_cli bench data/tiny.ctf 20
```

基准会输出 256×256×256 矩阵乘速率与 32 token 前向速率。在 AMD Ryzen 9 9955HX3D、GCC 15.1.0、`-O3` 下的一次测量为 3.0 GFLOP/s，tiny 模型约 8 万 tokens/s。这是朴素标量实现的数字，不是调优后的 kernel；完整环境与测量方式见 `docs/numerics.md`。

## 数值验证

PyTorch 参考实现位于 `tools/export_reference.py`，与 C++ 实现相互独立。它生成：

- `data/tiny.ctf`：固定随机种子的权重。
- `data/golden/tiny.ctf`：embedding、第一层 QKV、注意力输出、两层 block 输出、最终 norm、整段 logits、逐 token KV Cache logits。
- `data/golden/ops.ctf`：matmul、softmax、LayerNorm、GELU、Linear、交叉熵的固定数据。

这些数据已提交到仓库，因此运行 C++ 测试不需要安装 PyTorch。重新生成的方式：

```bash
python -m pip install torch
python tools/export_reference.py
```

参考实现内部还会比较整段前向与逐 token KV Cache 解码，两者最大差小于 `1e-7`。C++ 侧容差见 `docs/numerics.md`。

## 目录结构

```
include/ct/        公共头文件
src/               张量、算子、文件格式、Tokenizer、模型
tests/             测试框架与数值对比
tools/             命令行与 PyTorch 参考导出
data/              词表、权重、参考张量
docs/              架构、数值验证、文件格式、阅读路径
```

## 已知限制

- 仅 CPU，标量循环，模型路径没有多线程。
- 没有自动微分、优化器和训练循环。项目不声称自己是训练框架。
- 只有字符级 Tokenizer，没有接入 BPE 或 SentencePiece。
- 只有一种结构。LayerNorm 位置、位置编码和激活函数固定，文档见 `docs/architecture.md`。
- 基准是冒烟测试，不是系统性的 CPU 性能研究。

## 许可证

MIT，见 [LICENSE](LICENSE)。
