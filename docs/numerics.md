# Numerical checks

## Reference implementation

`tools/export_reference.py` reimplements the model with explicit PyTorch
operations. It does not call the C++ code and does not share helper functions
with it. Weight initialization uses `torch.Generator` seeded with `20261206`;
LayerNorm weights are ones, biases are zeros, and other weights are normal with
standard deviation `0.02`.

The exporter writes four files:

| File | Contents |
|------|----------|
| `data/tiny.ctf` | 30 weight tensors, metadata carries the geometry |
| `data/golden/tiny.ctf` | activations and logits for tokens `3 17 4 0 12 13` |
| `data/golden/ops.ctf` | operator fixtures |
| `data/golden/train.ctf` | training loss and one gradient tensor per parameter |

The golden activation file contains the embedding, first-block QKV, first-block
attention output, both block outputs, the final normalized tensor, full-sequence
logits, and logits produced token by token with a KV cache.

The training fixture uses the same weights and the token sequence `3 17 4 0
12 13`. PyTorch computes the next-token cross entropy over `tokens[:-1]` with
targets `tokens[1:]`, calls `backward`, and stores the loss plus 30 parameter
gradients. The reference loss is `4.181695`.

## Self-check in the reference

The reference runs the same weights twice: once over the whole sequence and once
by decoding one token at a time with a KV cache. It exits with an error if the
maximum absolute difference exceeds `1e-4`. The measured difference for the
committed fixtures is `8.941e-08`.

## C++ tolerances

The test suite uses `atol + rtol * |expected|` per element and reports the
largest failing difference with its index.

| Comparison | Tolerance |
|------------|-----------|
| Embedding | `atol 2e-5`, `rtol 2e-5` |
| First-block QKV, attention, output | `atol 2e-4`, `rtol 2e-4` |
| Second-block output | `atol 3e-4`, `rtol 3e-4` |
| Final logits | `atol 5e-4`, `rtol 5e-4` |
| Cache vs full forward (internal) | `1e-6` |
| Training loss | `atol 2e-5` |
| Every parameter gradient | `atol 2e-4`, `rtol 2e-3` |
| Random matmul, 2D | `atol 3e-5`, `rtol 3e-5` |
| Random matmul, batched 3D | `atol 4e-5`, `rtol 4e-5` |
| Blocked matmul, offset/transposed 2D/3D and boundary shapes | `atol 1e-4`, `rtol 1e-4` |
| Random broadcast copy | exact, `0` |
| Random broadcast add | `atol 1e-6`, `rtol 1e-6` |
| Random softmax | `atol 2e-6`, `rtol 2e-6` |
| Random LayerNorm | `atol 5e-5`, `rtol 5e-5` |

Tolerances account for different summation orders between the scalar C++ loops
and PyTorch's vectorized kernels. They are not a substitute for checking shapes
or behavior: every comparison first requires equal shapes and contiguous data.

The randomized cases use deterministic xorshift32 seeds: matmul 2D
`0x5eed1234` (12 cases), matmul 3D `0x0badf00d` (6), broadcast and add
`0x13579bdf` (10), softmax `0x2468ace0` (12), and LayerNorm `0x0f1e2d3c`
(10). The blocked path adds 2D `0x6b10c0de` (65×130×129, offset A and
transposed offset B), 3D `0x3d0b10c0` (batch 2, 65×130×129), and boundary
shapes under `0x51ceb10c`: 1×1×1, 2×3×1, 3×1×2, 63×64×65, 64×128×64,
65×129×129, and 3×260×2. Those inputs cross the 64-column and 128-wide K
block boundaries and include a K larger than two blocks. A probe linked against
the same library measured maximum absolute differences of `1.53e-5` (2D),
`1.34e-5` (3D), and `1.53e-5` (boundary set) against the double-precision
reference, below the `1e-4` test tolerance. Their reference lives in
`tests/test_numerics.cpp` and uses logical
`Tensor::at` indices with double-precision accumulation. It does not call the
operator being tested or the broadcasting helper, so an indexing or
accumulation error in those paths cannot hide behind a matching reference.
Inputs are views sliced from a larger parent with one extra row and column per
axis. Every view has a non-zero storage offset; when all of its extents exceed
one, the inherited parent strides are not those of a contiguous tensor.

## Extreme values

The intended contract is:

- Finite inputs produce finite outputs for softmax and LayerNorm. Matmul may
  overflow to `+inf` or `-inf`; the result is returned unchanged so the caller
  can detect it with `std::isfinite`, never clamped to a finite value.
- NaN and infinity are not sanitized. A NaN propagates to the output, and an
  infinite input produces a non-finite output or loss. Callers must validate
  inputs before relying on a finite result.
- Cross entropy over finite logits remains finite even when logits are close to
  `FLT_MAX`; precision may be lost when the log-sum-exp and the target logit
  nearly cancel.
- All-tiny softmax logits (for example `1e-40`) normalize to a uniform
  distribution because `exp()` of their differences rounds to one in float.
  The test asserts finite, normalized output rather than an ordering that
  cannot be represented.

LayerNorm accumulates the row mean and variance in `double`. Before that
change, a row of finite values near `FLT_MAX` overflowed the float sum to
infinity and every output element became NaN. The regression test uses two rows
of `3e38`; the first failure was
`non-finite output at index 0 (nan)`, and the fixed result is zero for the
constant row and `-1/+1` for the alternating row.

Softmax addressed each output group as a contiguous run. That is only true
when the softmax axis is the last one; for shape `[3,3]` and axis 0 the first
failure was `max abs diff 1.000000 at index 5 (got 0.000000, expected
1.000000)`. The fixed loop addresses the group through the output strides, and
the randomized test covers axis 0, the last axis, and a middle axis of rank-3
inputs.

## Test coverage

The 56 tests cover:

- tensor construction, views, storage lifetime, offsets, and invalid shapes;
- `broadcast_to` on singleton and non-contiguous dimensions, and broadcast `add` against hand-computed values;
- matmul on contiguous, non-contiguous, and batched inputs, including the cache-blocked path with multi-block and boundary shapes; the runtime kernel selection matches the CPU and `CT_DISABLE_AVX2` state; CBLAS eligibility requires zero-offset exact row-major 2D/3D and rejects transposed, offset, and other strided inputs;
- randomized shapes and layouts for matmul (2D and 3D), broadcast and broadcast add, softmax over axis 0, a middle axis, and the last axis, and LayerNorm, all compared with the independent test-local reference described above;
- softmax stability and fixture parity;
- LayerNorm against the manual formula and a fixture;
- GELU against the definition and a fixture;
- linear and cross entropy fixtures;
- extreme-value behavior for finite large and tiny inputs, NaN and infinity propagation, matmul overflow visibility, and finite cross entropy near `FLT_MAX`;
- model geometry and every recorded activation;
- KV cache equivalence at prefill lengths 1, 2, 4, and 6 with step-by-step decoding, reset determinism, overrun rejection, and geometry checks;
- tokenizer UTF-8 round trip;
- greedy generation determinism and bounds;
- autograd gradient accumulation and an analytic linear gradient;
- full-model training loss and all 30 parameter gradients against PyTorch;
- LayerNorm gradients with a non-uniform scale against central differences;
- Adam's first update against the closed-form bias-corrected step;
- a 300-step overfit run on a four-token sequence.

The overfit check is deliberately small. It asserts that the loss falls from
about `4.1` to below `0.25` after 300 Adam steps at learning rate `0.02`. It is
a convergence smoke test for the optimizer and graph, not evidence of language
modeling quality. The CLI demo on `examples/train.txt` trains the default model
for 300 steps at learning rate `0.01` and reaches loss `0.00051` on its 32-token
window; generation from that checkpoint repeats the corpus it memorized.

## Reproducing on Windows

The PyTorch package used for the committed fixtures was installed for the
standard CPython 3.14 interpreter. If MSYS2's `python.exe` comes first on
`PATH`, it does not see that installation; call the interpreter explicitly.

```powershell
& 'C:\Users\<user>\AppData\Local\Programs\Python\Python314\python.exe' tools/export_reference.py
```

## Runtime AVX2 dispatch

The default `CT_ENABLE_AVX2=ON` build compiles the AVX2/FMA row kernel in
`src/ops_avx2.cpp` as a separate translation unit. `matmul` checks CPU
support once at runtime and selects that kernel, otherwise it keeps the scalar
row kernel. The baseline translation unit and the rest of the binary are not
compiled with AVX2 flags, so the default build still starts on a CPU without
AVX2. `CT_ENABLE_AVX2=OFF`, or a compiler or target that rejects
`-mavx2 -mfma`, omits the AVX2 unit entirely.

`CT_DISABLE_AVX2=1` forces the scalar kernel on an AVX2 machine. Accepted
false values are `0/false/no/off` and true values are `1/true/yes/on`, all
case-insensitive; any other non-empty value is ignored with the warning
`ct: ignoring invalid CT_DISABLE_AVX2=<value>`. This is an A/B validation
switch, not a tuning knob.

Commands on Windows, from the repository root:

```powershell
cmake -S . -B out/rt -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/rt --parallel
ctest --test-dir out/rt --output-on-failure
./out/rt/ct_cli.exe bench data/tiny.ctf 50 --env
$env:CT_DISABLE_AVX2 = '1'
./out/rt/ct_cli.exe bench data/tiny.ctf 50 --env
```

The three CTest entries are `ct_tests` (default dispatch),
`ct_tests_scalar` (`CT_DISABLE_AVX2=1`), and
`ct_tests_invalid_avx2_env` (`CT_DISABLE_AVX2=maybe`). Each prints
`56 tests, 0 failed`; the invalid-value run additionally prints the warning
above. The suite compares the scalar and AVX2 paths against the same
double-precision reference and exercises non-contiguous, offset, and 3D
matmul.

Benchmark: one default binary, AMD Ryzen 9 9955HX3D, GCC 16.1.0, Release,
OpenMP off, 32 hardware threads, three warm-ups and 50 iterations per process,
three independent processes per path. Each cell is that process's median:

| Kernel | Run 1 | Run 2 | Run 3 |
|--------|-------|-------|-------|
| Runtime AVX2 | 0.757 ms / 44.343 GFLOP/s | 0.754 ms / 44.490 GFLOP/s | 0.701 ms / 47.894 GFLOP/s |
| Forced scalar | 1.147 ms / 29.257 GFLOP/s | 1.130 ms / 29.699 GFLOP/s | 1.124 ms / 29.842 GFLOP/s |

The median of the three per-process medians is 0.754 ms / 44.49 GFLOP/s for
AVX2 and 1.130 ms / 29.70 GFLOP/s for scalar. The 32-token forward ranged from
75,811 to 87,816 tokens/s across both paths; it is reported as context, not as
a speedup claim. All six runs printed checksum `3258.091`. This is one
256×256×256 size on one machine and is a smoke test, not a tuned kernel or a
general performance claim. That benchmark did not link BLAS; the optional backend is documented below. There is no AVX-512 or CUDA path.

## Optional CBLAS backend (2026-12-07)

Task-51 found no CPU BLAS development package on the three MSYS2 prefixes. Task-56
installed the UCRT64 package instead of treating that as permanent:

```powershell
$env:MSYSTEM = 'UCRT64'
& 'C:\A1softwave\msys2\usr\bin\pacman.exe' -Ss '^mingw-w64-ucrt-x86_64-openblas$'
& 'C:\A1softwave\msys2\usr\bin\pacman.exe' -S --needed --noconfirm mingw-w64-ucrt-x86_64-openblas
```

Both commands exited 0. The first printed
`ucrt64/mingw-w64-ucrt-x86_64-openblas 0.3.33-3`; the second installed
`mingw-w64-ucrt-x86_64-openblas-0.3.33-3` and
`mingw-w64-ucrt-x86_64-gcc-libgfortran-16.1.0-5`. On this machine the
`ucrt64/bin/pacman.exe` path named in some notes does not exist; pacman is at
`C:/A1softwave/msys2/usr/bin/pacman.exe`, while package files live under
`C:/A1softwave/msys2/ucrt64`.

Installed files used by the build:

| Item | Path |
|------|------|
| CBLAS header | `C:/A1softwave/msys2/ucrt64/include/openblas/cblas.h` |
| Import library | `C:/A1softwave/msys2/ucrt64/lib/libopenblas.dll.a` |
| Static library | `C:/A1softwave/msys2/ucrt64/lib/libopenblas.a` |
| Runtime DLL | `C:/A1softwave/msys2/ucrt64/bin/libopenblas.dll` |
| pkg-config metadata | `C:/A1softwave/msys2/ucrt64/lib/pkgconfig/openblas.pc` |

OpenBLAS 0.3.33 is BSD-3-Clause. It is linked through the import library; CMake
does not copy the DLL, so the executable needs `libopenblas.dll` on `PATH` (or
next to the executable) at runtime.

`CT_ENABLE_BLAS` defaults to `OFF`. When enabled, CMake calls `find_path` for
`cblas.h` (with the `openblas` subdirectory in the search path) and
`find_library` for `openblas` or `cblas`. It also verifies that the selected
files exist. A missing header or library stops configuration with exit 1 and a
message naming `CT_CBLAS_INCLUDE_DIR` and `CT_CBLAS_LIBRARY`.

The two clean builds used for this task:

```powershell
cmake -S . -B out/t56-default -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/t56-default --parallel
ctest --test-dir out/t56-default --output-on-failure

cmake -S . -B out/t56-blas -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCT_ENABLE_BLAS=ON -DCMAKE_PREFIX_PATH=C:/A1softwave/msys2/ucrt64
cmake --build out/t56-blas --parallel
$env:PATH = 'C:\A1softwave\msys2\ucrt64\bin;' + $env:PATH
ctest --test-dir out/t56-blas --output-on-failure
```

Both builds exited 0; each CTest run reported 3/3 passed, and each direct
`ct_tests.exe` run reported `56 tests, 0 failed`. The independent combination
`-DCT_ENABLE_BLAS=ON -DCT_ENABLE_AVX2=OFF` also configured and built (exit 0);
its single CTest entry passed 1/1, so the BLAS branch does not require the AVX2
translation unit. The BLAS test process printed
the eligibility and numerical cases, including:

```
[INFO] BLAS 2D case=0 shape=[14,2]x[2,2] max_abs=1.19209e-07 max_rel=8.86182e-08
[INFO] BLAS 2D case=1 shape=[1,17]x[17,15] max_abs=9.53674e-07 max_rel=7.44878e-07
[INFO] BLAS 3D case=0 shape=[4,2,7] max_abs=2.38419e-07 max_rel=7.60622e-07
```

Across all printed 2D/3D cases, the largest absolute error against the
independent double-precision reference was `9.53674e-07`, and the largest
relative error was `5.03273e-06`. The comparison tolerance is
`atol 1e-4`, `rtol 1e-4`. A separate test multiplies two `FLT_MAX` diagonals by
two and asserts that the resulting non-finite values are visible rather than
silently clamped.

Eligibility is deliberately narrow: `matmul_blas_eligible(a, b)` is true only
for 2D or 3D tensors with zero storage offset and exact row-major strides
`{k,1}` or `{m*k,k,1}`, with dimensions representable as `blasint`. The 3D case
calls `cblas_sgemm` once per batch slice; it does not use a batched BLAS API.
Transposed, non-contiguous, offset, and other non-row-major inputs return false
and use the existing AVX2/scalar blocked path. When `CT_ENABLE_BLAS=ON`, BLAS is
tried first; the AVX2/scalar dispatch is only the fallback. `CT_DISABLE_AVX2`
therefore affects only that fallback, and a successful BLAS call does not enter
the AVX2 kernel.

Benchmark, same machine (AMD Ryzen 9 9955HX3D), GCC 16.1.0, Release, OpenMP off,
32 hardware threads, three warm-ups and 50 iterations per process, three
processes per build. The BLAS processes were pinned with
`OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` to match the single-threaded
default path. An earlier exploratory BLAS run with OpenBLAS default threading
(0.240 / 0.330 / 0.293 ms; 139.752 / 101.711 / 114.520 GFLOP/s) is excluded
from the table because it is not a same-thread comparison.

| Build | Per-process medians | GFLOP/s | Median of medians |
|-------|---------------------|---------|-------------------|
| Default, BLAS off (runtime AVX2) | 0.893 / 0.822 / 0.793 ms | 37.554 / 40.825 / 42.313 | 0.822 ms / 40.83 |
| `CT_ENABLE_BLAS=ON`, OpenBLAS 0.3.33 (1 thread) | 0.190 / 0.195 / 0.157 ms | 176.882 / 172.074 / 213.451 | 0.190 ms / 176.88 |

All six runs printed checksum `3258.091`. The 32-token forward stayed in a
66,211–77,878 tokens/s range across both builds; it is context, not a speedup
claim. This remains one 256×256×256 size on one machine. It is not a general
performance claim, and the BLAS numbers are not mixed with any other machine or
optimization level.

## Multi-shape matmul benchmark (bench-shapes, 2026-12-07)

`ct_cli bench-shapes [iterations] [--env]` is an additive entry point. The
existing `bench <model.ctf> [iterations] [--env]` command, its 256-only output,
and its checksum definition are unchanged. In one process the new command
measures four contiguous row-major 2D matmuls: 64×64×64, 128×128×128,
256×256×256, and 512×512×512. Each shape gets three warm-ups and the requested
number of measured iterations.

For every shape the output line reports the smallest measured sample, the
median, GFLOP/s computed from the median, the executed path, a first-element
checksum, the full output sum, and the delta to an independent double-precision
reference. The path is `blas` only when `matmul_blas_supported()` is true and
`matmul_blas_eligible(a, b)` accepts the contiguous operands; otherwise it
prints `fallback:avx2` or `fallback:scalar`. The process exits 1 if
`ref_rel > 1e-4`, so a label is never enough by itself.

```powershell
cmake -S . -B out/t58-default -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/t58-default --parallel
ctest --test-dir out/t58-default --output-on-failure
./out/t58-default/ct_cli.exe bench-shapes 50 --env

cmake -S . -B out/t58-blas -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCT_ENABLE_BLAS=ON -DCMAKE_PREFIX_PATH=C:/A1softwave/msys2/ucrt64
cmake --build out/t58-blas --parallel
$env:PATH = 'C:\A1softwave\msys2\ucrt64\bin;' + $env:PATH
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
ctest --test-dir out/t58-blas --output-on-failure
./out/t58-blas/ct_cli.exe bench-shapes 50 --env
```

Both configurations and builds exited 0. Each CTest run reported 3/3 passed,
and each direct `ct_tests.exe` run reported `56 tests, 0 failed`.

Environment:

| Item | Value |
|------|-------|
| CPU | AMD Ryzen 9 9955HX3D, 16 cores / 32 logical processors |
| OS | Windows 11 |
| Compiler | GCC 16.1.0 (MSYS2 UCRT64) |
| Build type | Release, `-O3 -DNDEBUG` |
| CMake / Ninja | 4.3.4 / 1.12.1 |
| Options | `CT_ENABLE_AVX2=ON`, `CT_ENABLE_BLAS=OFF` (default) or `ON` (BLAS), `CT_ENABLE_OPENMP=OFF` |
| Iterations | 3 warm-ups + 50 measured iterations per shape; 3 processes per build |
| BLAS threading | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` |

Measured per-process medians, run 1 / run 2 / run 3 (ms):

| Shape | Default, BLAS off | `CT_ENABLE_BLAS=ON` (1 thread) |
|-------|-------------------|--------------------------------|
| 64×64×64 | 0.0148 / 0.0114 / 0.0136 | 0.0020 / 0.0040 / 0.0040 |
| 128×128×128 | 0.1265 / 0.1300 / 0.1354 | 0.0286 / 0.0387 / 0.0355 |
| 256×256×256 | 0.9003 / 0.8469 / 0.9168 | 0.1879 / 0.1887 / 0.1987 |
| 512×512×512 | 5.8174 / 5.8304 / 6.3915 | 1.1281 / 1.1679 / 1.1325 |

The summary table below uses the smallest measured sample across all 150
samples per build/shape (3 processes × 50 iterations) as `min`, and the median
of the three per-process medians as `median`. GFLOP/s is recomputed from that
median.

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

The per-process medians above show the run-to-run spread; the 64×64×64 cases are only a few microseconds and are the most sensitive to timer overhead. The table is one complete three-process set, not a best-of selection.

These numbers are not a replacement for the single-shape `bench` table above.
That table uses a different command, includes a 32-token forward pass, and its
checksum `3258.091` also accumulates forward outputs; the 256 row here is not
the same measurement.

The full output sum is computed once after timing. Across the eight shape/build
lines the largest relative difference from the independent double reference was
`1.326e-07` (512×512×512 default), below the `1e-4` guard. The three smaller
shapes produced identical first-element checksums in both builds. At
512×512×512 the checksum differed by `0.001465` (relative `2.2e-7`), and the
full sums differed by `5.79` (relative `1.76e-7`). Exact equality is not
expected because AVX2 and OpenBLAS reduce floating-point products in different
orders; both results are within the independent reference tolerance.

Limits: one machine, one compiler, one optimization level, four contiguous
square 2D shapes, and BLAS pinned to one thread. This benchmark does not cover
3D, non-contiguous, offset, or transposed operands, AVX-512, CUDA, MSVC, or the
runtime AVX2/scalar dispatch beyond the two build configurations shown. It is a
smoke test, not a general performance claim. The BLAS executable also needs
`libopenblas.dll` on `PATH` or next to the executable.

## Earlier benchmark history (before runtime dispatch)

The benchmark is a smoke test, not a performance claim. The measurements below
were taken before runtime dispatch was added and are retained as history; they
are not the current build's behavior or instructions.

Environment:

| Item | Value |
|------|-------|
| CPU | AMD Ryzen 9 9955HX3D, 16 cores / 32 threads |
| OS | Windows 11 10.0.26300 |
| Compiler | GCC 16.1.0 (MSYS2 UCRT64) |
| CMake | 4.3.4 |
| Build | Release, `-O3`, no `-march=native`; default build has OpenMP off |
| Iterations | first pass: 20; AVX2 comparison: 500, after 3 warm-up runs |
| Dates | before: 2026-12-06; after: 2026-12-07 |

`ct_cli bench data/tiny.ctf 20 --env` prints the compiler, C++ standard,
OpenMP state, and hardware thread count before the measurements. Each cell
below is one independent process; the printed value is that process's median
over 20 iterations. Three processes were run for the baseline, fourteen for the
default build after cache blocking (across four passes on the same code), and
three for the OpenMP build.

| Build | 256×256×256 matmul | GFLOP/s | 32-token forward |
|-------|--------------------|---------|------------------|
| Before, scalar `i-j-p` (2026-12-06) | 12.176 / 11.597 / 11.446 ms | 2.756 / 2.893 / 2.932 | 0.439 / 0.389 / 0.406 ms |
| After, OpenMP off, first pass (2026-12-07) | 1.084 / 1.050 / 1.149 ms | 30.969 / 31.944 / 29.201 | 0.446 / 0.402 / 0.423 ms |
| After, OpenMP off, later passes (2026-12-07) | 1.284 / 1.295 / 1.447 / 1.285 / 1.162 / 1.224 / 1.173 / 1.231 ms | 26.135 / 25.909 / 23.186 / 26.118 / 28.879 / 27.416 / 28.598 / 27.249 | 0.450 / 0.522 / 0.524 / 0.424 / 0.491 / 0.450 / 0.470 / 0.477 ms |
| After, OpenMP off, final pass (2026-12-07) | 1.168 / 1.178 / 1.146 ms | 28.718 / 28.491 / 29.275 | 0.392 / 0.463 / 0.373 ms |
| After, `CT_ENABLE_OPENMP=ON` (2026-12-07) | 0.723 / 0.759 / 0.729 ms | 46.378 / 44.215 / 46.053 | 0.461 / 0.461 / 0.438 ms |

The default build's observed matmul range is 1.050–1.447 ms
(23.186–31.944 GFLOP/s), about 8–11× faster than the pre-change build over the
same ranges. Its 32-token forward range is 61,068.702–85,836.910 tokens/s; the
OpenMP build's matmul range is 0.723–0.759 ms (44.215–46.378 GFLOP/s). The
spread is run-to-run variation on a shared machine, not a code change. These
numbers are a smoke test, not a general performance claim. The OpenMP build
used OpenMP 5.2 and was configured with:

```
cmake -S . -B build-openmp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCT_ENABLE_OPENMP=ON
```

Only disjoint output column tiles are parallel; each task writes its own
columns. The blocked kernel is not a tuned kernel: at that time the default
build had no SIMD intrinsics, and no build had BLAS, a GPU path, or autotuning.
256×256×256 was the only measured size. The checksum line was identical across builds (`1413.892`),
but it is a smoke check only; the regression suite is the correctness evidence.
Results will differ on other hardware and should be compared only under the same
compiler, flags, and input sizes.

### AVX2 and OpenMP comparison, 500 iterations

The optional AVX2/FMA row kernel was measured in four builds with the same
compiler and machine, 500 iterations after 3 warm-ups in each process, three
processes per build. `CT_ENABLE_AVX2` and `CT_ENABLE_OPENMP` are independent
options; the first and third builds below disable both, the second enables only
AVX2, the fourth enables both.

```
cmake -S . -B build-base2     -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake -S . -B build-simd      -G Ninja -DCMAKE_BUILD_TYPE=Release -DCT_ENABLE_AVX2=ON
cmake -S . -B build-omp       -G Ninja -DCMAKE_BUILD_TYPE=Release -DCT_ENABLE_OPENMP=ON
cmake -S . -B build-simd-omp  -G Ninja -DCMAKE_BUILD_TYPE=Release -DCT_ENABLE_AVX2=ON -DCT_ENABLE_OPENMP=ON
```

| Build | 256×256×256 matmul | GFLOP/s | 32-token forward |
|-------|--------------------|---------|------------------|
| Default, no AVX2, no OpenMP | 1.108 / 1.197 / 1.273 ms | 30.270 / 28.044 / 26.359 | 0.453 / 0.409 / 0.415 ms |
| `CT_ENABLE_AVX2=ON` | 0.867 / 0.837 / 0.838 ms | 38.697 / 40.113 / 40.036 | 0.415 / 0.410 / 0.400 ms |
| `CT_ENABLE_OPENMP=ON` | 0.660 / 0.684 / 0.746 ms | 50.817 / 49.020 / 44.949 | 0.434 / 0.508 / 0.495 ms |
| AVX2 and OpenMP | 0.564 / 0.604 / 0.573 ms | 59.494 / 55.591 / 58.559 | 0.429 / 0.438 / 0.386 ms |

AVX2 alone is about 1.43× the default build's matmul rate; AVX2 plus OpenMP is
about 2.09× the default and 1.19× the OpenMP-only build. FMA changes the
rounding of the fused multiply-add relative to the scalar loop, so results are
not bit-identical by construction. At that time both SIMD builds passed the
then-current 52-test suite, including the random-layout, offset-view, and
PyTorch-comparison cases, under the existing tolerances. The checksum for the default and AVX2 builds was
`30920.941` in this run. An earlier `build-avx2` directory had been configured
with OpenMP on; its numbers are excluded here because the options were not
isolated.

## Earlier BLAS availability probe (2026-12-07, superseded)

Task-51 initially found no CPU BLAS development package on this machine; this
section records that earlier state. Task-56 installed UCRT64 OpenBLAS 0.3.33-3
and added the optional CBLAS backend described above, so the "not installed"
results below are historical, not current. The probe did not treat a Python
wheel's runtime DLL as a usable BLAS dependency.

Environment: Windows 11 10.0.26300, MSYS2 UCRT64, GCC 16.1.0, CMake
4.3.4. The repeatable check is `tools/Probe-Blas.ps1`; it exits 0 only when a
CBLAS header and a linkable library are present.

| Check | Command | Result |
|-------|---------|--------|
| Compiler | `g++.exe --version` | `g++.exe (Rev5, Built by MSYS2 project) 16.1.0` |
| CMake | `cmake --version` | `cmake version 4.3.4` |
| Headers and link libraries | `powershell -NoProfile -ExecutionPolicy Bypass -File tools/Probe-Blas.ps1` | `BLAS_DEV_FOUND=0`, exit 1 |
| pkg-config | `pkg-config --list-all` filtered for `blas`, `lapack`, `openblas`, `cblas`, `mkl`, `blis` | 0 entries, exit 0 |
| Installed MSYS2 packages | `pacman -Q` filtered for `openblas`, `blas`, `lapack`, `mkl`, `blis` | 0 packages, exit 0 |
| MSYS2 repository | `pacman -Ss openblas` | `ucrt64/mingw-w64-ucrt-x86_64-openblas 0.3.33-3` is available but not installed |
| CUDA | `nvcc.exe --version`, `cublas_v2.h`, `cublas.lib` | CUDA 13.0 present; `cl.exe` absent. cuBLAS is a GPU BLAS, not a CPU `cblas_sgemm` substitute, and the CUDA host build is blocked (D20). |
| Python NumPy | `python -c "import numpy; print(numpy.__version__); numpy.show_config()"` | NumPy 2.4.4 with OpenBLAS 0.3.31.188.0, `USE64BITINT`; only a runtime DLL is installed, with no `cblas.h`, import library, or CMake package. |

The concrete Python runtime file is
`C:\Users\DreamNight\AppData\Local\Programs\Python\Python314\Lib\site-packages\numpy.libs\libscipy_openblas64_-63c857e738469261263c764a36be9436.dll`.
It is a 64-bit-index OpenBLAS build. Linking it would require a hand-written
ABI declaration and an import-library or loader shim, which would not be a
supported BLAS development dependency and would make the result specific to
this Python installation.

At the time of this probe, the default build was unchanged and no
`CT_ENABLE_BLAS` option existed. Task-56 later installed the MSYS2 package,
added the option, and reran the default and BLAS builds, both test suites, and
the benchmark. The historical results above are retained to show why the
option was initially absent, not as a current limitation.
