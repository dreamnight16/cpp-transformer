[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

---

# cpp-transformer

一个不依赖深度学习框架、用 C++20 从零实现的 decoder-only Transformer。它覆盖带 stride 的张量、因果自注意力、LayerNorm、GELU、KV Cache、贪心解码、反向模式自动微分、Adam 和单序列训练循环；数值结果与独立的 PyTorch 参考实现逐层对拍。

默认配置（词表 64、上下文 32、2 层、2 头、嵌入维度 32、共 30,656 个参数）被刻意压小，使完整实现与测试不依赖外部数据即可阅读和重建。它是参考实现与测试床，不是训练框架或性能库。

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
| SIMD、BLAS、CUDA | 运行时派发的 AVX2/FMA 行内核（标量回退）；可选 CBLAS 后端处理可安全表达的 2D/3D 矩阵乘；CUDA 未实现 |
| 量化 | 未实现 |

仓库中的 `data/tiny.ctf` 权重是随机初始化得到的。用它生成的结果是任意文本，只能说明推理链路工作，不代表语言质量。下面的训练示例会在 32 token 语料上过拟合，可本地复现。

## 已实现内容

- **张量**：shape、stride、存储偏移、共享所有权，以及 `reshape`、`transpose`、`slice` 产生的视图。`broadcast_to` 与二元 `add` 支持右对齐广播；广播结果是连续副本，不是零 stride 视图。
- **算子**：矩阵乘（2D 与同 batch 3D，支持非连续输入，按输出列与 K 维分块，可选对独立输出分块启用 OpenMP，运行时派发 AVX2/FMA 行内核并以标量路径回退；连续且可安全表达的输入可选走 CBLAS）、加法、精确 GELU（erf 形式）、softmax、LayerNorm、Linear、平均交叉熵。
- **模型**：2 层 decoder-only Transformer，pre-LN 结构，可学习位置编码，2 个注意力头，GELU 前馈网络，输出头不共享词嵌入权重。
- **推理**：整段前向、KV Cache 增量解码、贪心生成。
- **自动微分**：在每次前向时重建的计算图上做反向模式求导，重复 `backward` 可累积梯度，Adam 优化器带偏差修正。
- **训练**：`TrainableGPT` 把全部权重暴露为自动微分叶子节点，`lm_loss` 在 token 序列上做下一 token 预测。
- **序列化**：CTF1 权重格式与字符级词表。
- **命令行**：模型信息、生成、训练、单尺寸与多尺寸微基准。
- **测试**：每次调用 56 个测试，包含算子、模型中间激活、训练损失和全部 30 个参数梯度的 PyTorch 参考对比，以及随机 shape/布局检查、分块路径的多块与边界形状检查、BLAS 路径的资格/回退与数值对比和极值契约检查。CTest 会以默认派发、强制标量以及非法 `CT_DISABLE_AVX2` 值各运行一次同一套测试；BLAS 构建也必须通过这三组测试。

默认规模是刻意压小的：词表 64，上下文 32，2 层，2 头，嵌入维度 32，每头 16 维。全模型共 30,656 个参数。

## 设计决策与取舍

实现优先选择显式布局和短小、可检查的路径，而不是吞吐与通用性。下列选择都能在源码中看到，也记录在 [docs/architecture.md](docs/architecture.md)。

| 决策 | 原因 | 代价 / 限制 | 源码 |
|------|------|-------------|------|
| 张量存储是带 shape、stride 和偏移的共享缓冲区；视图共享存储，`broadcast_to` 生成连续副本。 | stride 对算子和测试可见；复制或广播始终显式发生。 | 没有零 stride 的扩展视图；`reshape` 要求输入连续；自动微分图不做广播。 | `include/ct/tensor.h`、`src/tensor.cpp` |
| 模型采用 pre-LN block、融合的 `3 * n_embd` QKV 投影、可学习位置编码和不共享权重的输出头。 | 每个 block 只做一次 QKV 投影，前向图保持较小；block 结构沿用 `docs/architecture.md` 所述的 GPT-2 风格。 | 只有一种 block 设计；没有其他归一化、激活函数或位置编码变体。 | `src/model.cpp`（`GPTModel::forward`、`GPTModel::attention`） |
| 注意力对每个 query 行用前缀循环（`j < past + t + 1`）和逐行 softmax 直接计算。 | 因果 mask 由循环上界表达，不物化因果分数矩阵。 | batch、时间、头三层标量循环；没有批处理或融合注意力 kernel。 | `src/model.cpp`（`GPTModel::attention`）、`src/autograd.cpp`（`causal_attention`） |
| 推理与训练使用两套前向路径：`GPTModel::forward` 可选 KV Cache，`TrainableGPT::forward` 每次调用重建反向图。 | 推理路径保持小且感知缓存；训练可以得到自定义反向函数，推理路径不承担计算图记录。 | 模型数学写了两遍；训练不使用 KV Cache，每步都分配图节点。 | `src/model.cpp`、`src/train.cpp`、`src/autograd.cpp` |
| KV Cache 按层以 `[batch, max_len, n_embd]` 保存 key 和 value，并维护共享序列长度。 | 追加 token 或续写前缀时直接写入缓存；`tests/test_cache.cpp` 比较带缓存与无缓存前向。 | 缓存容量固定；贪心生成只用 batch 1；没有 beam search 或批采样。 | `include/ct/model.h`（`KVCache`）、`src/model.cpp` |
| 矩阵乘对满足条件的连续输入先尝试 CBLAS，否则回退到缓存分块 kernel（运行时选择 AVX2/FMA 或标量），并可对独立输出分块启用 OpenMP。 | 稠密连续输入可用优化 BLAS；其他布局保留可移植路径，并与标量结果对拍。 | 非连续、带偏移和转置输入不能使用 BLAS；AVX2 只在支持 AVX2/FMA 的机器上启用并回退标量；没有 AVX-512 或 CUDA。 | `src/ops.cpp`、`src/matmul_blocked.h`、`src/ops_avx2.cpp` |
| 命令行训练循环对移位后的 token 最小化平均交叉熵，使用带偏差修正的 Adam，每步一条序列。 | 目标函数与优化器足以与 PyTorch 做端到端梯度对拍，并过拟合演示语料。 | 没有数据加载器、学习率调度、梯度裁剪、验证集或断点续训。 | `src/train.cpp`（`lm_loss`、`Adam`） |
| 检查点使用仓库自有的 CTF1 张量文件与字符词表。 | 固定数据与训练权重无需 pickle 或框架专用序列化即可检查。 | 不与框架检查点互通；Tokenizer 只支持字符级。 | `src/tensor_file.cpp`、`src/tokenizer.cpp`、`docs/formats.md` |

## 源码入口

| 领域 | 文件与入口 |
|------|-----------|
| 张量与视图 | `include/ct/tensor.h`、`src/tensor.cpp` — `ct::Tensor`（`from_data`、`reshape`、`transpose`、`slice`、`clone`、`broadcast_to`） |
| 算子与派发 | `include/ct/ops.h`、`src/ops.cpp` — `ct::matmul`、`ct::matmul_avx2_supported`、`ct::matmul_kernel_name`、`ct::matmul_blas_eligible`、`ct::softmax`、`ct::layer_norm`、`ct::gelu`、`ct::linear`、`ct::cross_entropy` |
| 分块矩阵乘与 SIMD | `src/matmul_blocked.h`（`ct::detail::matmul_blocked`、`kMatmulNBlock = 64`、`kMatmulKBlock = 128`）、`src/ops_avx2.cpp`（`matmul_blocked_avx2`） |
| 推理模型与 KV Cache | `include/ct/model.h`、`src/model.cpp` — `ct::GPTModel::forward`、`ct::GPTModel::attention`（私有）、`ct::KVCache`、`ct::generate_greedy` |
| 反向模式自动微分 | `include/ct/autograd.h`、`src/autograd.cpp` — `ct::Node`、`ct::backward`、`ct::causal_attention`、`ct::embedding` |
| 训练 | `include/ct/train.h`、`src/train.cpp` — `ct::TrainableGPT`（`forward`、`lm_loss`、`to_weights`、`parameters`）、`ct::Adam` |
| 检查点文件与 Tokenizer | `include/ct/tensor_file.h`、`src/tensor_file.cpp`、`include/ct/tokenizer.h`、`src/tokenizer.cpp` — `ct::read_tensor_file`、`ct::write_tensor_file`、`ct::CharTokenizer` |
| 命令行、测试与参考导出 | `tools/main.cpp`；`tests/test_tensor.cpp`、`tests/test_ops.cpp`、`tests/test_model.cpp`、`tests/test_cache.cpp`、`tests/test_train.cpp`、`tests/test_numerics.cpp`；`tools/export_reference.py` |

## 最小库示例

CMake 目标 `ct` 暴露 `include/` 下的公共头文件。构建后把程序链接到构建目录中的 `libct`（MSVC 为 `ct.lib`）：

```cpp
#include "ct/model.h"
#include "ct/tokenizer.h"

#include <iostream>

int main() {
  const ct::GPTModel model = ct::GPTModel::load("data/tiny.ctf");
  const ct::CharTokenizer tokenizer("data/vocab.txt");
  const std::vector<int64_t> output =
      ct::generate_greedy(model, tokenizer.encode("Hello"), 8);
  std::cout << tokenizer.decode(output) << "\n";
  return 0;
}
```

请从仓库根目录运行，以便相对固定数据路径可以解析。使用 GCC 时，上述示例以 `g++ -std=c++20 -Iinclude example.cpp build/libct.a -o example` 链接，对仓库内的随机权重输出 `Hellolu6hOoHe`，与命令行一致。更低层可直接包含 `ct/tensor.h` 或 `ct/ops.h`；训练使用 `ct/train.h` 中的 `TrainableGPT` 与 `Adam`。完整公共 API 位于 `include/ct/`。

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

`CT_ENABLE_AVX2` 默认开启。它构建独立的 AVX2/FMA 编译单元，并在运行时选择；二进制其余部分保持 baseline ISA，因此默认构建在没有 AVX2 的机器上仍可运行，并回退到标量内核。`CT_ENABLE_AVX2=OFF` 会完全省略 AVX2 单元。若编译器或目标平台不接受 `-mavx2 -mfma`（或 `/arch:AVX2`），CMake 会打印状态信息并构建纯标量版本。设置 `CT_DISABLE_AVX2=1` 可在 AVX2 机器上强制标量内核，用于 A/B 验证；可接受的真值为 `1/true/yes/on`，假值为 `0/false/no/off`（不区分大小写），其他非空值会被忽略并给出警告。PowerShell 使用 `$env:CT_DISABLE_AVX2=1`。升级后既有 build 目录会保留缓存的选项值，请用 `-DCT_ENABLE_AVX2=ON` 重新配置，或使用新的 build 目录。

`CT_ENABLE_BLAS` 默认关闭，因此默认构建不链接 BLAS。开启时 CMake 必须找到 `cblas.h` 与 OpenBLAS/CBLAS 库，找不到会在配置阶段明确报错。MSYS2 UCRT64 上可加 `-DCMAKE_PREFIX_PATH=C:/path/to/msys64/ucrt64`；对应软件包是 `mingw-w64-ucrt-x86_64-openblas`。零偏移、行主序连续且 stride 可安全表达的 2D/3D 输入走 `cblas_sgemm`；非连续、带偏移、转置或其他无法安全表达的输入继续走 AVX2/标量路径。启用后优先尝试 BLAS；`CT_DISABLE_AVX2` 只影响回退路径。OpenBLAS 使用 BSD-3-Clause 许可证，通过导入库链接，运行时可执行文件需要 `libopenblas.dll`。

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
./build/ct_cli bench-shapes 50
```

基准输出 256×256×256 矩阵乘速率与 32 token 前向速率；加 `--env` 还会输出编译器、C++ 标准、OpenMP 状态、硬件线程数、BLAS 支持状态和回退矩阵乘内核。在 AMD Ryzen 9 9955HX3D、GCC 16.1.0、Windows 11、`-O3`、OpenMP 关闭的条件下，两个干净构建各做 3 次进程级运行（每次 3 次预热后跑 50 次迭代）：

| 构建 | 各次运行中位数 | GFLOP/s | 中位数的中位数 |
|------|----------------|---------|----------------|
| 默认，BLAS 关闭（运行时 AVX2） | 0.893 / 0.822 / 0.793 ms | 37.55 / 40.83 / 42.31 | 0.822 ms / 40.83 |
| `CT_ENABLE_BLAS=ON`，OpenBLAS 0.3.33（单线程） | 0.190 / 0.195 / 0.157 ms | 176.88 / 172.07 / 213.45 | 0.190 ms / 176.88 |

六次运行的 checksum 都是 3258.091。BLAS 进程用 `OPENBLAS_NUM_THREADS=1` 与 `OMP_NUM_THREADS=1` 固定为单线程，与默认单线程路径可比；更早一次 OpenBLAS 默认线程数的探索运行不进入表格。32 token 前向在两个构建上都落在 6.6 万–7.8 万 tokens/s，仅作为上下文报告，不据此声称加速。上面的单尺寸运行仍是冒烟测试，不是调优后的 kernel；原始运行、机器信息与方法见 `docs/numerics.md`。

#### 多尺寸基准

`bench-shapes [iterations] [--env]` 是新增命令，`bench` 保持不变。它在不加载模型的情况下于一个进程内测量四组连续 2D 形状，输出 min/median、GFLOP/s、实际路径、checksum，以及全输出对独立 double 精度参考的校验。只有编译期后端与布局谓词同时接受输入时，该形状才标记为 `blas`，否则打印 `fallback:avx2` 或 `fallback:scalar`；参考相对误差超过 `1e-4` 时退出 1。

同一机器与构建；每个构建 3 个进程，每次 3 次预热 + 50 次迭代，BLAS 固定单线程。`min` 是每个形状/构建 150 个样本中的最小值；`median` 是三个进程各自中位数的中位数。

| 形状 | 构建 | 路径 | Min ms | Median ms | GFLOP/s | Checksum |
|------|------|------|--------|-----------|---------|----------|
| 64×64×64 | 默认 | `fallback:avx2` | 0.0102 | 0.0136 | 38.6 | 808.946289 |
| 64×64×64 | BLAS | `blas` | 0.0019 | 0.0040 | 131.1 | 808.946289 |
| 128×128×128 | 默认 | `fallback:avx2` | 0.1051 | 0.1300 | 32.3 | 1647.018188 |
| 128×128×128 | BLAS | `blas` | 0.0211 | 0.0355 | 118.1 | 1647.018188 |
| 256×256×256 | 默认 | `fallback:avx2` | 0.6704 | 0.9003 | 37.3 | 3261.286621 |
| 256×256×256 | BLAS | `blas` | 0.1193 | 0.1887 | 177.8 | 3261.286621 |
| 512×512×512 | 默认 | `fallback:avx2` | 5.4587 | 5.8304 | 46.0 | 6633.360840 |
| 512×512×512 | BLAS | `blas` | 1.0492 | 1.1325 | 237.0 | 6633.359375 |

![四组 float32 矩阵乘法基准：AVX2 回退与 OpenBLAS 对比](docs/bench-shapes.png)

*四组连续 float32 矩阵乘法的中位耗时（对数刻度）与吞吐。每根柱为上述机器上三次进程运行中位数的中位数；原始运行与方法见 `docs/numerics.md`。*

64/128/256 的 checksum 在两个构建上完全一致。512×512×512 上相差 0.001465（相对 2.2e-7），原因是 AVX2 与 OpenBLAS 的浮点归约顺序不同；两者全输出相对独立参考的最大误差均不超过 1.33e-7。上面的 256 单尺寸数据来自另一条命令，未被替换。这仍是单机四形状冒烟测试，不是通用性能结论；不覆盖 3D、非连续/偏移/转置输入、AVX-512、CUDA 或 MSVC。原始运行与方法见 `docs/numerics.md`。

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

CTest 分别以默认派发、强制标量和非法 `CT_DISABLE_AVX2` 值运行测试；可选的 BLAS 配置有独立的构建与 CTest 运行，不包含在默认调用中。本 README 与 `docs/numerics.md` 中的基准表是所述机器上的记录测量，不是 CTest 执行的检查。

## 文档

- [docs/architecture.md](docs/architecture.md) — 模块边界、张量与模型 shape、注意力与 KV Cache 机制、自动微分和训练路径。
- [docs/numerics.md](docs/numerics.md) — PyTorch 固定数据覆盖范围、容差、派发检查，以及带方法的原始基准运行。
- [docs/formats.md](docs/formats.md) — CTF1 张量/权重格式与词表格式。
- [docs/learning-path.md](docs/learning-path.md) — 阅读顺序、代码问题与剩余实现思路。

## 待探索问题与后续步骤

以下都未实现，是后续可做的检查或扩展，不是现有能力：

- 先测清带缓存解码的时间花在哪里（注意力前缀循环还是矩阵乘），再继续优化。
- 把自动微分扩展到广播，并与当前显式循环实现对比更长上下文的训练。
- 增加批采样或 beam search，并在当前贪心 batch 1 路径之外验证 KV Cache。
- 增加数据加载器与学习率调度，再检查训练循环能否超越 32 token 过拟合演示。
- 评估 AVX-512 或 CUDA 矩阵乘路径与量化，并与现有标量及 PyTorch 参考对比；这些目前都不存在。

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

- 仅 CPU；矩阵乘做缓存分块，提供运行时派发的 AVX2/FMA 内核（标量回退），并可选使用 OpenBLAS/CBLAS 处理可安全表达的连续 2D/3D 输入。`CT_DISABLE_AVX2=1` 强制标量回退；`CT_ENABLE_AVX2=OFF` 省略 AVX2 代码；`CT_ENABLE_BLAS=OFF` 为默认值并移除 BLAS 依赖。没有 AVX-512 或 CUDA 路径；非连续、带偏移和转置输入始终走回退路径。
- 训练是命令行里的单序列循环，没有数据加载器、学习率调度、梯度裁剪、验证集或断点续训。项目不声称自己是训练框架。
- 只有字符级 Tokenizer，没有接入 BPE 或 SentencePiece。
- 只有一种结构。LayerNorm 位置、位置编码和激活函数固定，文档见 `docs/architecture.md`。
- 基准是单尺寸与四组连续方形 2D 形状的冒烟测试，不是系统性的 CPU 性能研究，也不是调优后的 kernel。
- 广播会实际展开数据；没有零 stride 的扩展视图，自动微分图也不做广播。

## 参与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。问题报告请附命令、构建配置与完整输出；数值改动需要独立参考实现和明确容差。

## 许可证

MIT，见 [LICENSE](LICENSE)。可选依赖 OpenBLAS 使用其自身的 BSD-3-Clause 许可证；仅在接受该许可证时启用。
