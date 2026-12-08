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
| SIMD, BLAS, CUDA | Runtime-dispatched AVX2/FMA row kernel (scalar fallback); optional CBLAS backend for eligible 2D/3D matmuls; CUDA not implemented |
| Quantization | Not implemented |

The checked-in `data/tiny.ctf` weights are randomly initialized. Generation with those weights produces arbitrary text; it demonstrates the pipeline, not language quality. The training demo below overfits a 32-token corpus and can be regenerated locally.

## What is implemented

- **Tensor** with shape, strides, storage offset, shared ownership, and views from `reshape`, `transpose`, and `slice`. Right-aligned broadcasting is available through `broadcast_to` and binary `add`; broadcast results are contiguous copies, not zero-stride views.
- **Operators**: matrix multiplication (2D and batched 3D, non-contiguous inputs allowed, cache-blocked over output columns and K, optional OpenMP over independent output tiles, runtime-dispatched AVX2/FMA row kernel with scalar fallback; optional CBLAS for eligible contiguous operands), add, exact GELU (erf form), softmax, layer normalization, linear, and mean cross entropy.
- **Model**: 2-layer decoder-only Transformer, pre-layer-norm blocks, learned position embeddings, 2 attention heads, GELU feed-forward network, untied output head.
- **Inference**: full-sequence forward, KV-cache decoding, greedy generation.
- **Autograd**: reverse-mode differentiation over a dynamically rebuilt graph, gradient accumulation through repeated `backward` calls, and an Adam optimizer with bias correction.
- **Training**: `TrainableGPT` exposes every weight as an autograd leaf; `lm_loss` trains next-token prediction on a token sequence.
- **Serialization**: CTF1 weight files and a small character-level vocabulary.
- **CLI**: model inspection, generation, training, and single-size plus multi-shape micro benchmarks.
- **Tests**: 56 tests per invocation, including PyTorch reference comparisons for operators, intermediate model activations, the training loss, all 30 parameter gradients, randomized shape/layout checks, blocked-path multi-block and boundary shapes, BLAS eligibility/fallback and numerical comparisons, and extreme-value contracts. CTest runs the suite with default dispatch, forced scalar, and an invalid `CT_DISABLE_AVX2` value; the BLAS build must also pass all three.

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

`CT_ENABLE_AVX2` is on by default. It builds a separate AVX2/FMA translation unit, selected at runtime; the rest of the binary keeps the baseline ISA, so the default build still runs when AVX2 is absent and falls back to the scalar kernel. `CT_ENABLE_AVX2=OFF` omits the AVX2 unit entirely. If the compiler or target cannot accept `-mavx2 -mfma` (or `/arch:AVX2`), CMake prints a status message and builds scalar-only. Set `CT_DISABLE_AVX2=1` to force the scalar kernel on an AVX2 machine for A/B validation; accepted true values are `1/true/yes/on`, false values are `0/false/no/off` (case-insensitive), and other non-empty values are ignored with a warning. In PowerShell use `$env:CT_DISABLE_AVX2=1`. Existing build directories keep the cached option value, so reconfigure with `-DCT_ENABLE_AVX2=ON` or use a fresh build directory after upgrading.

`CT_ENABLE_BLAS` is off by default, so the default build does not link a BLAS. When enabled, CMake requires `cblas.h` and an OpenBLAS/CBLAS library and fails configuration with a clear message if either is missing. On MSYS2 UCRT64, pass `-DCMAKE_PREFIX_PATH=C:/path/to/msys64/ucrt64`; OpenBLAS 0.3.33 is available as `mingw-w64-ucrt-x86_64-openblas`. Eligible zero-offset, row-major contiguous 2D/3D operands use `cblas_sgemm`; non-contiguous, offset, transposed, or otherwise non-expressible operands keep the AVX2/scalar path. BLAS is tried first when enabled; `CT_DISABLE_AVX2` only affects the fallback. OpenBLAS is BSD-3-Clause, linked through its import library, and the built executable needs `libopenblas.dll` at runtime.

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
./build/ct_cli bench-shapes 50
```

The benchmark prints a 256×256×256 matrix multiplication rate and a 32-token forward pass rate; `--env` also prints the compiler, C++ standard, OpenMP state, hardware thread count, BLAS support, and the fallback matmul kernel. On an AMD Ryzen 9 9955HX3D with GCC 16.1.0, Windows 11, `-O3`, and OpenMP off, two clean builds were measured with three process runs per build (50 iterations after 3 warmups per run):

| Build | Per-process medians | GFLOP/s | Median of medians |
|-------|---------------------|---------|-------------------|
| Default, BLAS off (runtime AVX2) | 0.893 / 0.822 / 0.793 ms | 37.55 / 40.83 / 42.31 | 0.822 ms / 40.83 |
| `CT_ENABLE_BLAS=ON`, OpenBLAS 0.3.33 (1 thread) | 0.190 / 0.195 / 0.157 ms | 176.88 / 172.07 / 213.45 | 0.190 ms / 176.88 |

All six runs produced checksum 3258.091. Each BLAS process was pinned with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` to match the single-threaded default build; an earlier OpenBLAS default-thread exploratory run is excluded. The 32-token forward stayed in a 66k–78k tokens/s range across both builds; it is reported as context, not as a speedup claim. The single-size run above is a short smoke test, not a tuned kernel: see `docs/numerics.md` for raw runs, machine details, and method.

#### Multi-shape benchmark

`bench-shapes [iterations] [--env]` is an additive command; `bench` is unchanged. It measures four contiguous 2D shapes in one process without loading a model and reports min/median, GFLOP/s, the executed path, a checksum, and a full-output check against an independent double-precision reference. A shape is labelled `blas` only when the compiled backend and the layout predicate both accept the operands; otherwise it prints `fallback:avx2` or `fallback:scalar`. A reference relative error above `1e-4` exits 1.

Same machine and builds; three processes per build, 3 warmups + 50 iterations each, BLAS pinned to one thread. `min` is the smallest of 150 samples per shape/build; `median` is the median of the three per-process medians.

| Shape | Build | Path | Min ms | Median ms | GFLOP/s | Checksum |
|-------|-------|------|--------|-----------|---------|----------|
| 64×64×64 | Default | `fallback:avx2` | 0.0102 | 0.0136 | 38.6 | 808.946289 |
| 64×64×64 | BLAS | `blas` | 0.0019 | 0.0040 | 131.1 | 808.946289 |
| 128×128×128 | Default | `fallback:avx2` | 0.1051 | 0.1300 | 32.3 | 1647.018188 |
| 128×128×128 | BLAS | `blas` | 0.0211 | 0.0355 | 118.1 | 1647.018188 |
| 256×256×256 | Default | `fallback:avx2` | 0.6704 | 0.9003 | 37.3 | 3261.286621 |
| 256×256×256 | BLAS | `blas` | 0.1193 | 0.1887 | 177.8 | 3261.286621 |
| 512×512×512 | Default | `fallback:avx2` | 5.4587 | 5.8304 | 46.0 | 6633.360840 |
| 512×512×512 | BLAS | `blas` | 1.0492 | 1.1325 | 237.0 | 6633.359375 |

![Multi-shape float32 matmul benchmark: AVX2 fallback versus OpenBLAS](docs/bench-shapes.png)

*Median wall time (log scale) and throughput for four contiguous float32 matmuls. Each bar is the median of three per-process medians on the machine above; raw runs and method are in `docs/numerics.md`.*

The 64/128/256 checksums are identical in both builds. At 512×512×512 they differ by 0.001465 (relative 2.2e-7) because AVX2 and OpenBLAS reduce floats in different orders, while both full sums stay within 1.33e-7 relative of the independent reference. The 256 data in the single-shape table above comes from a different command and is unchanged. This remains a four-shape smoke test on one machine, not a general performance claim; it does not cover 3D, non-contiguous/offset/transposed operands, AVX-512, CUDA, or MSVC. Raw runs and method: `docs/numerics.md`.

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

- CPU only; cache-blocked matmul with a runtime-dispatched AVX2/FMA kernel (scalar fallback), plus optional OpenBLAS/CBLAS for eligible contiguous 2D/3D operands. `CT_DISABLE_AVX2=1` forces scalar fallback; `CT_ENABLE_AVX2=OFF` omits the AVX2 code; `CT_ENABLE_BLAS=OFF` is the default and removes the BLAS dependency. There is no AVX-512 or CUDA path. Non-contiguous, offset, and transposed operands always use the fallback path.
- Training is a single-sequence loop in the CLI. There is no data loader, learning-rate schedule, gradient clipping, validation split, or checkpoint resume; the project does not claim to be a training framework.
- Character-level tokenizer only; there is no BPE or SentencePiece integration.
- One architecture variant. Layer norm placement, position encoding, and activation are fixed and documented in `docs/architecture.md`.
- The benchmark is a smoke test at one size and at four contiguous square 2D shapes, not a CPU performance study or a tuned kernel.
- Broadcasting materializes its result. There is no zero-stride expanded view, and the autograd graph does not broadcast.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Bug reports should include the command, build configuration, and full output. Numerical changes need an independent reference and a stated tolerance.

## License

MIT. See [LICENSE](LICENSE). The optional OpenBLAS dependency is distributed under its own BSD-3-Clause license; enable it only if that license is acceptable.
