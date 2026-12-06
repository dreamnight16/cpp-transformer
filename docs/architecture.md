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

All operators are scalar loops. They validate shapes and support non-contiguous
inputs where the mathematical operation allows it:

- `matmul`: 2D, or two 3D tensors with the same batch size. Inner dimensions
  must agree.
- `softmax`: any axis, implemented with a max subtraction for stability.
- `layer_norm`: normalizes the last axis with biased variance and `eps`.
- `gelu`: exact erf form, `0.5 * x * (1 + erf(x / sqrt(2)))`.
- `linear`: `y = x @ W^T + b`, with weight shape `[out_features, in_features]`.
- `cross_entropy`: mean negative log probability over rows.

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

## Weight file

`GPTModel::load` reads a CTF1 file. The metadata supplies `vocab_size`,
`block_size`, `n_layer`, `n_head`, `n_embd`, and `layer_norm_eps`; the model
checks that every expected tensor is present with the expected shape and that
the tensor count is `6 + 12 * n_layer`. See `docs/formats.md`.

## Deliberate gaps

The repository does not implement autograd, an optimizer, or a training loop.
It also does not contain SIMD kernels, BLAS integration, CUDA, quantization, or
a production tokenizer. Those are separate engineering steps; the current code
is an inference reference with numerical tests, not a training framework.
