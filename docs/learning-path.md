# Reading path

The code is ordered so that each layer can be read and tested on its own.

1. `include/ct/tensor.h` and `src/tensor.cpp` — storage, strides, views,
   contiguity. Read `reshape`, `transpose`, and `slice` together with their
   tests in `tests/test_tensor.cpp`.
2. `src/ops.cpp` — matmul first, then softmax and layer norm. The
   non-contiguous matmul path is the one worth tracing with a small example.
3. `src/tensor_file.cpp` — the CTF1 reader and writer; useful for seeing
   boundary checks on binary input.
4. `src/model.cpp` — attention, the Transformer block, the forward pass, and
   the KV cache. Compare the loop order with `docs/architecture.md`.
5. `tests/test_model.cpp` and `tests/test_cache.cpp` — how the model is pinned
   to the PyTorch reference and how cached decoding is compared with a full
   forward pass.

## Questions worth answering from the code

- What makes a tensor contiguous, and why does `reshape` reject non-contiguous
  input while `clone` does not?
- During cached decoding, why is the position embedding index based on the
  cache length rather than on the local token index?
- In the attention implementation, where exactly is the causal mask applied,
  and what happens to the masked scores before softmax?
- Which parts of the forward pass are recomputed on every decode step, and
  which parts are served from the cache?
- Why does the output head have a separate weight from the token embedding, and
  what would change if they were tied?

## Next implementation steps

These are not present in the repository:

- reverse-mode autodiff over the existing tensor and operators;
- gradient checking with central differences, including LayerNorm with
  non-uniform `gamma`;
- an optimizer and a small training loop that overfits a short sequence;
- CPU blocking and SIMD for matmul, with before/after measurements;
- optional BLAS integration behind a build flag;
- batched sampling and beam search.

## External references

Read the original projects rather than summaries:

- [karpathy/llm.c](https://github.com/karpathy/llm.c) — a compact C
  implementation of GPT training.
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — inference engine
  and tensor kernels.
- [karpathy/micrograd](https://github.com/karpathy/micrograd) — a small
  reverse-mode autodiff engine.
- [Stanford CS336 lecture materials](https://github.com/stanford-cs336/spring2025-lectures)
  — Transformer implementation and systems.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al.,
  2017) — the original attention formulation.
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
  (Radford et al., 2019) — the GPT-2 architecture this model follows, including
  pre-LN and learned position embeddings.

Code in this repository was written for this project. No code was copied from
the projects above; they are reading references, and their licenses differ from
this repository's MIT license.
