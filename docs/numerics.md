# Numerical checks

## Reference implementation

`tools/export_reference.py` reimplements the model with explicit PyTorch
operations. It does not call the C++ code and does not share helper functions
with it. Weight initialization uses `torch.Generator` seeded with `20261206`;
LayerNorm weights are ones, biases are zeros, and other weights are normal with
standard deviation `0.02`.

The exporter writes three files:

| File | Contents |
|------|----------|
| `data/tiny.ctf` | 30 weight tensors, metadata carries the geometry |
| `data/golden/tiny.ctf` | activations and logits for tokens `3 17 4 0 12 13` |
| `data/golden/ops.ctf` | operator fixtures |

The golden activation file contains the embedding, first-block QKV, first-block
attention output, both block outputs, the final normalized tensor, full-sequence
logits, and logits produced token by token with a KV cache.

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

Tolerances account for different summation orders between the scalar C++ loops
and PyTorch's vectorized kernels. They are not a substitute for checking shapes
or behavior: every comparison first requires equal shapes and contiguous data.

## Test coverage

The 26 tests cover:

- tensor construction, views, storage lifetime, offsets, and invalid shapes;
- matmul on contiguous, non-contiguous, and batched inputs;
- softmax stability and fixture parity;
- LayerNorm against the manual formula and a fixture;
- GELU against the definition and a fixture;
- linear and cross entropy fixtures;
- model geometry and every recorded activation;
- KV cache equivalence, overrun rejection, and geometry checks;
- tokenizer UTF-8 round trip;
- greedy generation determinism and bounds.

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
| Compiler | GCC 15.1.0 (MSYS2 UCRT64) |
| CMake | 4.0.2 |
| Build | Release, `-O3`, no `-march=native` |
| Iterations | 20, after 3 warm-up runs |

`ct_cli bench` measured:

- 256×256×256 matmul: median 11.124 ms, 3.016 GFLOP/s.
- 32-token forward: median 0.400 ms, about 79,960 tokens/s.

The model path is single-threaded; `std::thread::hardware_concurrency()` is
printed for context only. Results will differ on other hardware and should be
compared only under the same compiler, flags, and input sizes.
