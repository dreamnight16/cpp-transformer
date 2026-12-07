# Architecture

This document describes the model and tensor machinery that actually exist in
this repository. It is not a general introduction to Transformers.

## Tensor storage

A `Tensor` holds a `shared_ptr` to a heap-allocated `std::vector<float>`, plus
a shape, row-major strides, and a byte offset into that buffer. Copies share the
buffer; `clone()` is the only operation that allocates an independent copy.

`reshape`, `transpose`, and `slice` return views. A view keeps the storage
alive, may be non-contiguous, and is writable: a write through a view is visible
through every tensor that shares the storage. This matches the ownership model
used by array libraries and keeps the implementation small.

`reshape` requires a contiguous tensor and preserves the logical element order.
`transpose` swaps two axes and exchanges their strides. `slice` adjusts the
offset and the extent of one axis; the resulting view is not necessarily
contiguous.

## Operators

Most operators are scalar loops over logical rows. `matmul` adds cache blocking,
a runtime-dispatched AVX2/FMA row kernel with a scalar fallback, and an optional
CBLAS path for eligible contiguous operands. All operators validate shapes and
support non-contiguous inputs where the mathematical operation allows it:

- `matmul`: 2D, or two 3D tensors with the same batch size. Inner dimensions
  must agree. Inputs may have arbitrary batch, row, and column strides; the
  output is a contiguous tensor.
- `softmax`: any axis, implemented with a max subtraction for stability.
- `layer_norm`: normalizes the last axis with biased variance and `eps`.
- `gelu`: exact erf form, `0.5 * x * (1 + erf(x / sqrt(2)))`.
- `linear`: `y = x @ W^T + b`, with weight shape `[out_features, in_features]`.
- `cross_entropy`: mean negative log probability over rows.

### Blocked matrix multiplication

`matmul` splits the output into column tiles of 64 and walks the K dimension in
blocks of 128. For each K block it packs the corresponding B tile into a
contiguous buffer, so the innermost loop over 64 output columns reads and writes
contiguous memory even when B is transposed or strided. A is read through its
own strides and one scalar is reused across the tile. The accumulation order is
unchanged by blocking.

With `CT_ENABLE_OPENMP=ON`, independent output-column tiles are distributed
across threads. Two tasks never write the same output element, so no
synchronization or atomic update is needed; each task owns its packed B buffer.
The default build is single-threaded. The AVX2/FMA kernel is compiled in a
separate translation unit and selected at runtime when the CPU supports AVX2 and
FMA; `CT_DISABLE_AVX2=1` forces the scalar row kernel for A/B validation.
`CT_ENABLE_AVX2=OFF`, or a compiler/target that rejects `-mavx2 -mfma`, omits
the AVX2 unit and leaves only the scalar path. The blocking and accumulation
order are shared between both kernels. This is a small reference kernel, not a
tuned library; there is no AVX-512 kernel, GPU path, or autotuning.

### Optional CBLAS backend

With `CT_ENABLE_BLAS=ON`, CMake requires a CBLAS header and library and links
the library into `ct`. `matmul` checks the exact layout before calling
`cblas_sgemm`: 2D or 3D, zero storage offset, positive dimensions representable
as `blasint`, and row-major strides `{k,1}` or `{m*k,k,1}`. A 3D call is one
`cblas_sgemm` per batch slice; there is no batched BLAS dependency.

Any other layout (transposed, arbitrary strided, or offset) is rejected by
`blas_layout_2d`/`blas_layout_3d` and follows the blocked AVX2/scalar path.
When BLAS is enabled it is tried first, so a successful call never enters the
AVX2 kernel. `CT_DISABLE_AVX2` controls only the fallback. `CT_ENABLE_BLAS` is
`OFF` by default; the default build has no BLAS dependency and unchanged
behavior. OpenBLAS is linked through its import library and needs its runtime
DLL on `PATH`.

## Model definition

The model is a decoder-only Transformer with pre-layer normalization. For a
token sequence `x_0 ... x_{T-1}`:

```
h_t   = tok_emb[x_t] + pos_emb[t]
a     = LayerNorm(h, ln1_weight, ln1_bias)
q,k,v = split(a @ Wqkv^T + bqkv)
attn  = softmax(q k^T / sqrt(head_dim) + causal_mask) v
h     = h + attn @ Wproj^T + bproj
m     = LayerNorm(h, ln2_weight, ln2_bias)
ff    = gelu(m @ W1^T + b1) @ W2^T + b2
h     = h + ff
logits = LayerNorm(h, ln_f_weight, ln_f_bias) @ Wlm^T + blm
```

Details that must remain consistent with the reference implementation:

- Layer normalization uses the biased variance (`1/N`), not the unbiased one.
- Position embeddings are learned, indexed from 0 for the first token of the
  sequence. During cached decoding the index is `cache.length() + t`.
- The QKV projection produces one tensor of width `3 * n_embd`. The first
  `n_embd` columns are Q, the next `n_embd` are K, and the last are V. Each head
  reads a contiguous slice of `head_dim` from those vectors.
- The causal mask is additive `-inf` above the diagonal before softmax. The
  current token attends to itself.
- The output head is not tied to the token embedding.
- There is no dropout, no bias in attention scaling, and no rotary embedding.

Default geometry: vocabulary 64, context 32, 2 layers, 2 heads, embedding 32,
head dimension 16, LayerNorm epsilon `1e-5`, 30,656 parameters.

## Inference paths

`GPTModel::forward(tokens, batch, cache, trace)` computes logits of shape
`[batch, sequence, vocab]`.

Without a cache, the sequence is the full context. With a cache, the input
sequence starts at `cache->length()`; the model appends the new keys and values,
attends over the prefix, and returns logits for the new tokens only. This is how
the test suite compares cached decoding with a full forward pass.

`KVCache` stores per-layer keys and values as `[batch, max_len, n_embd]`.
Positions are filled left to right. `reset()` makes the cache reusable without
reallocating.

`generate_greedy` creates a fresh cache, processes the prompt, then appends the
argmax token until `max_new_tokens` or `block_size` is reached.

## Training path

`TrainableGPT` owns the same weights as `GPTModel`, but each weight is a leaf
`Node` in an autograd graph. A forward pass rebuilds the graph on every call:
operation nodes hold their output value, their inputs, and a closure that pushes
the output gradient into those inputs. `backward(root, scale)` visits nodes in
reverse topological order; it resets the root gradient to `scale` and lets every
closure accumulate into its inputs. Calling `backward` on several losses before
`Adam::step()` therefore implements gradient accumulation.

The graph covers embedding lookup, linear, LayerNorm, exact GELU, matmul,
causal attention, cross entropy, and sum. `causal_attention` differentiates the
softmax and the value product directly instead of materializing a second
attention implementation. `Tensor::broadcast_to` and tensor `add` implement
right-aligned broadcasting by materializing a contiguous result; the autograd
op nodes do not broadcast and check for the exact shapes the model produces.

`lm_loss(tokens, batch)` builds next-token inputs and targets, runs the model,
and returns mean cross entropy. `Adam` keeps first and second moment tensors for
every parameter, applies bias correction, and updates the leaf values in place.
The CLI `train` command is a single-sequence loop around this API; it does not
implement datasets, schedules, or checkpoint resume.

## Weight file

`GPTModel::load` reads a CTF1 file. The metadata supplies `vocab_size`,
`block_size`, `n_layer`, `n_head`, `n_embd`, and `layer_norm_eps`; the model
checks that every expected tensor is present with the expected shape and that
the tensor count is `6 + 12 * n_layer`. See `docs/formats.md`.

## Deliberate gaps

The training path is deliberately narrow: one sequence per step, no data loader,
no learning-rate schedule, no gradient clipping, and no validation split. The
repository also does not contain AVX-512 kernels, a CUDA backend,
quantization, or a production tokenizer. Matrix multiplication is cache blocked
with an optional runtime AVX2/FMA row kernel and an optional CBLAS path, but is
not a tuned kernel: there is no AVX-512, no GPU path, and no autotuning. Those are
separate engineering steps; the current code is a readable reference with
numerical tests, not a training framework.
