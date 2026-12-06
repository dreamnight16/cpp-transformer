# File formats

## CTF1 tensor file

A CTF1 file is a flat little-endian binary container for named float32 tensors.
It is intentionally simple; it is not a general model interchange format.

```
magic         4 bytes   "CTF1"
meta_length   u32       byte length of the metadata block
metadata      bytes     UTF-8, one "key=value\n" entry per line
tensor_count  u32
tensors       repeated tensor_count times:
  name_length u16
  name        UTF-8 bytes
  rank        u8
  dims        rank * u64
  byte_length u32        must equal product(dims) * 4
  data        float32 values, little-endian, row-major
```

The reader rejects:

- a missing or wrong magic;
- a metadata block larger than the remaining file;
- duplicate tensor names;
- a rank above 8;
- dimensions whose product overflows or does not match `byte_length`;
- a declared length that runs past the end of the file;
- trailing bytes after the last tensor.

Metadata keys used by the model:

| Key | Meaning |
|-----|---------|
| `vocab_size` | vocabulary size |
| `block_size` | maximum context length |
| `n_layer` | number of Transformer blocks |
| `n_head` | number of attention heads |
| `n_embd` | embedding width |
| `layer_norm_eps` | LayerNorm epsilon, parsed as float |

The golden fixtures also store descriptive keys such as `tokens`,
`ce.targets`, and `reference_max_abs_diff`. Unknown keys are ignored.

## Vocabulary

`data/vocab.txt` contains one token per line, in token-id order. The current
file has 64 lines: lowercase letters, uppercase letters, digits, a space, and a
period. A line is a token, so a line containing a single space is a valid space
token. Tokens are matched as UTF-8 code points; the tokenizer is character-level
and does not merge bytes into longer pieces.

## Weight tensor names

```
tok_emb.weight
pos_emb.weight
lm_head.weight
lm_head.bias
ln_f.weight
ln_f.bias
layers.<n>.ln1.weight
layers.<n>.ln1.bias
layers.<n>.attn.wqkv.weight
layers.<n>.attn.wqkv.bias
layers.<n>.attn.proj.weight
layers.<n>.attn.proj.bias
layers.<n>.ln2.weight
layers.<n>.ln2.bias
layers.<n>.mlp.fc.weight
layers.<n>.mlp.fc.bias
layers.<n>.mlp.proj.weight
layers.<n>.mlp.proj.bias
```

`wqkv` has shape `[3 * n_embd, n_embd]`; output columns are Q, K, V in that
order. The MLP expands to `4 * n_embd` and projects back.
