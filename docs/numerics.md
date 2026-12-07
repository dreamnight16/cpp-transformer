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
(10). Their reference lives in `tests/test_numerics.cpp` and uses logical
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

The 49 tests cover:

- tensor construction, views, storage lifetime, offsets, and invalid shapes;
- `broadcast_to` on singleton and non-contiguous dimensions, and broadcast `add` against hand-computed values;
- matmul on contiguous, non-contiguous, and batched inputs;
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

## Benchmark

The benchmark is a smoke test, not a performance claim.

Environment measured on 2026-12-06:

| Item | Value |
|------|-------|
| CPU | AMD Ryzen 9 9955HX3D, 16 cores / 32 threads |
| OS | Windows |
| Compiler | GCC 16.1.0 (MSYS2 UCRT64) |
| CMake | 4.3.4 |
| Build | Release, `-O3`, no `-march=native` |
| Iterations | 20, after 3 warm-up runs |

`ct_cli bench` measured:

- 256×256×256 matmul: median 12.922 ms, 2.597 GFLOP/s.
- 32-token forward: median 0.485 ms, about 65,925 tokens/s.

The model path is single-threaded; `std::thread::hardware_concurrency()` is
printed for context only. Results will differ on other hardware and should be
compared only under the same compiler, flags, and input sizes.
