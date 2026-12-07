[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

---

# cpp-transformer

A decoder-only Transformer implemented from scratch in C++20, small enough to read in one sitting and checked numerically against PyTorch.

The project exists to make the mechanics of a GPT-style model explicit: strided tensors, attention with a causal mask, layer normalization, GELU, greedy decoding, and a key/value cache. There is no deep learning framework underneath. The repository contains inference and a small reverse-mode autograd path used by the training loop.

![Architecture: the CLI, tests, and PyTorch exporter consume one C++ library built from tensor, operator, model, and autograd layers; checked-in fixtures and benchmark runs provide the evidence](docs/architecture.png)

*Diagram of the module boundaries and data flow in this repository; it is not a mock-up.*

## Status

| Area | State |
|------|-------|
| Tensor, strided views, basic ops | Implemented, compared against PyTorch fixtures |
| Tiny GPT forward pass | Implemented, compared layer by layer |
| KV cache and incremental decoding | Implemented, checked against full-sequence forward |
| Greedy generation | Implemented |
| Character tokenizer | Implemented |
| Autograd | Implemented; full-model gradients compared against PyTorch |
| Training loop | Implemented for one sequence; no scheduler, data loader, or validation split |
| SIMD, BLAS, CUDA | Optional AVX2/FMA row kernel (off by default); BLAS and CUDA not implemented |
| Quantization | Not implemented |

The checked-in `data/tiny.ctf` weights are randomly initialized. Generation with those weights produces arbitrary text; it demonstrates the pipeline, not language quality. The training demo below overfits a 32-token corpus and can be regenerated locally.

## What is implemented

- **Tensor** with shape, strides, storage offset, shared ownership, and views from `reshape`, `transpose`, and `slice`. Right-aligned broadcasting is available through `broadcast_to` and binary `add`; broadcast results are contiguous copies, not zero-stride views.
- **Operators**: matrix multiplication (2D and batched 3D, non-contiguous inputs allowed, cache-blocked over output columns and K, optional OpenMP over independent output tiles, optional AVX2/FMA row kernel), add, exact GELU (erf form), softmax, layer normalization, linear, and mean cross entropy.
- **Model**: 2-layer decoder-only Transformer, pre-layer-norm blocks, learned position embeddings, 2 attention heads, GELU feed-forward network, untied output head.
- **Inference**: full-sequence forward, KV-cache decoding, greedy generation.
- **Autograd**: reverse-mode differentiation over a dynamically rebuilt graph, gradient accumulation through repeated `backward` calls, and an Adam optimizer with bias correction.
- **Training**: `TrainableGPT` exposes every weight as an autograd leaf; `lm_loss` trains next-token prediction on a token sequence.
- **Serialization**: CTF1 weight files and a small character-level vocabulary.
- **CLI**: model inspection, generation, training, and a micro benchmark.
- **Tests**: 52 tests, including PyTorch reference comparisons for operators, intermediate model activations, the training loss, all 30 parameter gradients, randomized shape/layout checks, blocked-path multi-block and boundary shapes, and extreme-value contracts.

The default geometry is deliberately small: vocabulary 64, context 32, 2 layers, 2 heads, 32 embedding dimensions, 16 dimensions per head. The whole model has 30,656 parameters.

## Quick start

Requirements: CMake 3.20 or newer and a C++20 compiler. Ninja is optional.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

On Windows with MSYS2 UCRT64, point CMake at the compiler explicitly if it is not on `PATH`:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER=C:/path/to/msys64/ucrt64/bin/g++.exe
cmake --build build
.\build\ct_tests.exe
```

`CT_ENABLE_OPENMP` is off by default. To parallelize independent matrix-multiplication output tiles, configure with `-DCT_ENABLE_OPENMP=ON`; the rest of the model path stays single-threaded.

`CT_ENABLE_AVX2` is also off by default. It compiles the matrix-multiplication row kernel with AVX2/FMA intrinsics; the resulting binary requires an AVX2 CPU. The column tail stays scalar, and the same tests run against both builds.

### Inspect the model

```bash
./build/ct_cli info data/tiny.ctf
```

```
vocab_size 64
block_size 32
n_layer 2
n_head 2
n_embd 32
parameters 30656
```

### Generate

```bash
./build/ct_cli generate data/tiny.ctf data/vocab.txt "Hello" 8
```

Example run with the random weights:

```
tokens: 33 4 11 11 14 11 20 58 7 40 14 33 4
text: Hellolu6hOoHe
```

### Train

The training command rebuilds the autograd graph for every step, computes mean cross entropy, and updates the parameters with Adam. The input file is encoded with the character tokenizer and truncated to the model context window; this is a single-sequence demo loop, not a general training pipeline.

```bash
./build/ct_cli train data/tiny.ctf data/vocab.txt examples/train.txt 300 0.01 build/trained.ctf
```

One measured run on the tiny model:

```
step 30 loss 0.02077
trained 300 steps on 32 tokens; loss 4.11306 -> 0.00051
saved build/trained.ctf
```

Generation from `build/trained.ctf` continues the corpus it memorized: `hello world. hello world. hello h`. The checkpoint is written in the same CTF1 format as `data/tiny.ctf`, so `info` and `generate` accept it unchanged.

### Benchmark

```bash
./build/ct_cli bench data/tiny.ctf 20
```

The benchmark prints a 256×256×256 matrix multiplication rate and a 32-token forward pass rate; `--env` also prints the compiler, C++ standard, OpenMP state, and hardware thread count. On an AMD Ryzen 9 9955HX3D with GCC 16.1.0 and `-O3`, the pre-change build measured 11.4–12.2 ms (2.8–2.9 GFLOP/s). After cache blocking, fourteen independent runs of the default build measured 1.05–1.45 ms (23.2–31.9 GFLOP/s); the spread is run-to-run variation on a shared machine. Runs with `CT_ENABLE_OPENMP=ON` measured 0.72–0.76 ms (44.2–46.4 GFLOP/s). A later 500-iteration comparison, three processes per build, measured 1.11–1.27 ms (26.4–30.3 GFLOP/s) for the default build, 0.84–0.87 ms (38.7–40.1) with `CT_ENABLE_AVX2=ON`, 0.66–0.75 ms (44.9–50.8) with `CT_ENABLE_OPENMP=ON`, and 0.56–0.60 ms (55.6–59.5) with both. The 32-token forward stayed in a 63k–83k tokens/s range. Matrix multiplication is the part that changed. This is still a short smoke test, not a tuned kernel: see `docs/numerics.md` for raw runs, machine details, and method.

## Numerical verification

The PyTorch reference lives in `tools/export_reference.py` and is written independently of the C++ implementation. It produces:

- `data/tiny.ctf` — random weights with a fixed seed.
- `data/golden/tiny.ctf` — embedding, first-block QKV, attention output, both block outputs, final norm, full-sequence logits, and token-by-token cache logits.
- `data/golden/ops.ctf` — fixtures for matmul, softmax, layer norm, GELU, linear, and cross entropy.
- `data/golden/train.ctf` — the training loss and gradient for every parameter, produced by a separate PyTorch forward/backward pass.

The fixtures are checked in, so the C++ tests do not require PyTorch. To regenerate them:

```bash
python -m pip install torch
python tools/export_reference.py
```

The reference implementation also checks its own full-sequence result against token-by-token KV-cache decoding; the two differ by less than `1e-7`. The training fixture reports loss `4.181695`, and the C++ loss and all 30 parameter gradients match it within the tolerances in `docs/numerics.md`. LayerNorm with a non-uniform scale is additionally checked by central differences in the C++ test suite.

## Layout

```
include/ct/        public headers
src/               tensor, operators, autograd, training, file format, tokenizer, model
tests/             test harness and numerical comparisons
tools/             CLI and PyTorch reference exporter
data/              vocabulary, weights, golden tensors
examples/          tiny training corpus used by the CLI demo
docs/              architecture, numeric checks, file format, reading path
```

## Known limitations

- CPU only; loop-based kernels with cache-blocked matmul and optional AVX2/FMA (default off). The AVX2 build requires a CPU with AVX2 and FMA; there is no BLAS or CUDA path.
- Training is a single-sequence loop in the CLI. There is no data loader, learning-rate schedule, gradient clipping, validation split, or checkpoint resume; the project does not claim to be a training framework.
- Character-level tokenizer only; there is no BPE or SentencePiece integration.
- One architecture variant. Layer norm placement, position encoding, and activation are fixed and documented in `docs/architecture.md`.
- The benchmark is a smoke test at one size, not a CPU performance study or a tuned kernel.
- Broadcasting materializes its result. There is no zero-stride expanded view, and the autograd graph does not broadcast.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports should include the command, build configuration, and full output. Numerical changes need an independent reference and a stated tolerance.

## License

MIT. See [LICENSE](LICENSE).
