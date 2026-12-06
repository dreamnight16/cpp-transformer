"""Generate the tiny GPT weights and PyTorch reference outputs.

The reference implementation below is written independently of the C++ code:
it uses explicit tensor algebra and the documented model definition (pre-LN,
learned positions, GELU, standard multi-head attention). Golden tensors are
consumed by the C++ test suite, so a change here requires re-running the tests.

Usage: python tools/export_reference.py
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GOLDEN = DATA / "golden"

CONFIG = {
    "vocab_size": 64,
    "block_size": 32,
    "n_layer": 2,
    "n_head": 2,
    "n_embd": 32,
    "layer_norm_eps": 1e-5,
}
D = CONFIG["n_embd"]
H = CONFIG["n_head"]
DH = D // H
V = CONFIG["vocab_size"]
MAX_T = CONFIG["block_size"]
SEED = 20261206
TOKENS = [3, 17, 4, 0, 12, 13]


def layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    return (x - mean) / torch.sqrt(var + CONFIG["layer_norm_eps"]) * weight + bias


def gelu(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def init_weights() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(SEED)
    weights: dict[str, torch.Tensor] = {}

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator) * 0.02

    weights["tok_emb.weight"] = randn(V, D)
    weights["pos_emb.weight"] = randn(MAX_T, D)
    for layer in range(CONFIG["n_layer"]):
        prefix = f"layers.{layer}."
        weights[prefix + "ln1.weight"] = torch.ones(D)
        weights[prefix + "ln1.bias"] = torch.zeros(D)
        weights[prefix + "attn.wqkv.weight"] = randn(3 * D, D)
        weights[prefix + "attn.wqkv.bias"] = torch.zeros(3 * D)
        weights[prefix + "attn.proj.weight"] = randn(D, D)
        weights[prefix + "attn.proj.bias"] = torch.zeros(D)
        weights[prefix + "ln2.weight"] = torch.ones(D)
        weights[prefix + "ln2.bias"] = torch.zeros(D)
        weights[prefix + "mlp.fc.weight"] = randn(4 * D, D)
        weights[prefix + "mlp.fc.bias"] = torch.zeros(4 * D)
        weights[prefix + "mlp.proj.weight"] = randn(D, 4 * D)
        weights[prefix + "mlp.proj.bias"] = torch.zeros(D)
    weights["ln_f.weight"] = torch.ones(D)
    weights["ln_f.bias"] = torch.zeros(D)
    weights["lm_head.weight"] = randn(V, D)
    weights["lm_head.bias"] = torch.zeros(V)
    return weights


def full_forward(tokens: list[int], weights: dict[str, torch.Tensor]):
    seq = len(tokens)
    ids = torch.tensor(tokens, dtype=torch.long)
    x = (weights["tok_emb.weight"][ids] + weights["pos_emb.weight"][:seq]).unsqueeze(0)  # [1, seq, D]
    trace: dict[str, torch.Tensor] = {"embedding": x.clone()}
    for layer in range(CONFIG["n_layer"]):
        p = f"layers.{layer}."
        h = layernorm(x, weights[p + "ln1.weight"], weights[p + "ln1.bias"])
        qkv = h @ weights[p + "attn.wqkv.weight"].t() + weights[p + "attn.wqkv.bias"]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(1, seq, H, DH).transpose(1, 2)  # [1, H, seq, DH]
        k = k.view(1, seq, H, DH).transpose(1, 2)
        v = v.view(1, seq, H, DH).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(DH)
        mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attention = (probs @ v).transpose(1, 2).reshape(1, seq, D)
        x = x + attention @ weights[p + "attn.proj.weight"].t() + weights[p + "attn.proj.bias"]
        h2 = layernorm(x, weights[p + "ln2.weight"], weights[p + "ln2.bias"])
        ff = gelu(h2 @ weights[p + "mlp.fc.weight"].t() + weights[p + "mlp.fc.bias"])
        x = x + ff @ weights[p + "mlp.proj.weight"].t() + weights[p + "mlp.proj.bias"]
        if layer == 0:
            trace["layer0.qkv"] = qkv
            trace["layer0.attention"] = attention
        trace[f"layer{layer}.output"] = x.clone()
    final = layernorm(x, weights["ln_f.weight"], weights["ln_f.bias"])
    trace["final_norm"] = final
    logits = final @ weights["lm_head.weight"].t() + weights["lm_head.bias"]
    return logits, trace


def incremental_forward(tokens: list[int], weights: dict[str, torch.Tensor]) -> torch.Tensor:
    """Decode tokens one at a time with a key/value cache."""
    cache_k = [torch.zeros(1, MAX_T, D) for _ in range(CONFIG["n_layer"])]
    cache_v = [torch.zeros(1, MAX_T, D) for _ in range(CONFIG["n_layer"])]
    outputs: list[torch.Tensor] = []
    for pos, token in enumerate(tokens):
        x = (weights["tok_emb.weight"][token] + weights["pos_emb.weight"][pos]).unsqueeze(0)  # [1, D]
        for layer in range(CONFIG["n_layer"]):
            p = f"layers.{layer}."
            h = layernorm(x, weights[p + "ln1.weight"], weights[p + "ln1.bias"])
            qkv = h @ weights[p + "attn.wqkv.weight"].t() + weights[p + "attn.wqkv.bias"]
            q, k, v = qkv.chunk(3, dim=-1)
            cache_k[layer][0, pos] = k[0]
            cache_v[layer][0, pos] = v[0]
            keys = cache_k[layer][:, : pos + 1].view(1, pos + 1, H, DH).transpose(1, 2)
            values = cache_v[layer][:, : pos + 1].view(1, pos + 1, H, DH).transpose(1, 2)
            query = q.view(1, 1, H, DH).transpose(1, 2)
            scores = query @ keys.transpose(-2, -1) / math.sqrt(DH)
            probs = torch.softmax(scores, dim=-1)
            attention = (probs @ values).transpose(1, 2).reshape(1, D)
            x = x + attention @ weights[p + "attn.proj.weight"].t() + weights[p + "attn.proj.bias"]
            h2 = layernorm(x, weights[p + "ln2.weight"], weights[p + "ln2.bias"])
            ff = gelu(h2 @ weights[p + "mlp.fc.weight"].t() + weights[p + "mlp.fc.bias"])
            x = x + ff @ weights[p + "mlp.proj.weight"].t() + weights[p + "mlp.proj.bias"]
        final = layernorm(x, weights["ln_f.weight"], weights["ln_f.bias"])
        outputs.append(final @ weights["lm_head.weight"].t() + weights["lm_head.bias"])
    return torch.cat(outputs, dim=0).unsqueeze(0)


def write_ctf(path: Path, meta: dict[str, str], tensors: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_block = "".join(f"{key}={value}\n" for key, value in meta.items()).encode("utf-8")
    with path.open("wb") as out:
        out.write(b"CTF1")
        out.write(struct.pack("<I", len(meta_block)))
        out.write(meta_block)
        out.write(struct.pack("<I", len(tensors)))
        for name, tensor in tensors.items():
            tensor = tensor.detach().to(torch.float32).contiguous()
            encoded = name.encode("utf-8")
            out.write(struct.pack("<H", len(encoded)))
            out.write(encoded)
            out.write(struct.pack("<B", tensor.dim()))
            for dim in tensor.shape:
                out.write(struct.pack("<Q", dim))
            data = tensor.numpy().tobytes()
            out.write(struct.pack("<I", len(data)))
            out.write(data)


def make_vocab() -> list[str]:
    chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .")
    assert len(chars) == V and len(set(chars)) == V
    return chars


def make_ops_fixture() -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(SEED + 1)
    tensors: dict[str, torch.Tensor] = {}

    a = torch.randn(2, 3, generator=generator)
    b = torch.randn(3, 2, generator=generator)
    tensors["matmul.a"] = a
    tensors["matmul.b"] = b
    tensors["matmul.out"] = a @ b

    softmax_x = torch.tensor([[1.0, 2.0, 0.5, -1.0, 3.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    tensors["softmax.x"] = softmax_x
    tensors["softmax.out"] = torch.softmax(softmax_x, dim=-1)

    ln_x = torch.randn(2, 4, generator=generator)
    ln_w = torch.randn(4, generator=generator) * 0.5 + 1.0
    ln_b = torch.randn(4, generator=generator) * 0.1
    tensors["ln.x"] = ln_x
    tensors["ln.weight"] = ln_w
    tensors["ln.bias"] = ln_b
    mean = ln_x.mean(dim=-1, keepdim=True)
    var = ln_x.var(dim=-1, unbiased=False, keepdim=True)
    tensors["ln.out"] = (ln_x - mean) / torch.sqrt(var + CONFIG["layer_norm_eps"]) * ln_w + ln_b

    gelu_x = torch.linspace(-3.0, 3.0, 9)
    tensors["gelu.x"] = gelu_x
    tensors["gelu.out"] = gelu(gelu_x)

    linear_x = torch.randn(2, 3, generator=generator)
    linear_w = torch.randn(4, 3, generator=generator)
    linear_b = torch.randn(4, generator=generator)
    tensors["linear.x"] = linear_x
    tensors["linear.weight"] = linear_w
    tensors["linear.bias"] = linear_b
    tensors["linear.out"] = linear_x @ linear_w.t() + linear_b

    ce_logits = torch.tensor([[1.0, 0.0, -1.0, 2.0, 0.5], [0.0, 0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0, 2.0]])
    ce_targets = [3, 0, 4]
    log_probs = torch.log_softmax(ce_logits, dim=-1)
    loss = -sum(log_probs[i, target] for i, target in enumerate(ce_targets)) / len(ce_targets)
    tensors["ce.logits"] = ce_logits
    meta = {
        "format": "ctf1",
        "purpose": "operator reference fixtures",
        "ce.targets": " ".join(str(t) for t in ce_targets),
        "ce.loss": repr(float(loss)),
    }
    return meta, tensors


def make_training_fixture() -> None:
    with torch.enable_grad():
        weights = {name: tensor.detach().clone().requires_grad_(True)
                   for name, tensor in init_weights().items()}
        logits, _ = full_forward(TOKENS[:-1], weights)
        targets = torch.tensor(TOKENS[1:], dtype=torch.long)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, V), targets)
        loss.backward()
        tensors = {"loss": loss.detach().reshape(1)}
        for name, tensor in weights.items():
            if tensor.grad is None:
                raise SystemExit(f"reference gradient missing for {name}")
            tensors["grad." + name] = tensor.grad.detach()
    meta = {
        "format": "ctf1",
        "purpose": "tiny GPT training reference",
        "tokens": " ".join(str(t) for t in TOKENS),
        "seed": str(SEED),
        "source": "tools/export_reference.py",
        "loss_definition": "mean cross entropy over next-token targets",
    }
    write_ctf(GOLDEN / "train.ctf", meta, tensors)
    print(f"wrote {GOLDEN / 'train.ctf'} ({len(tensors)} tensors, loss {loss.item():.6f})")


def main() -> None:
    torch.set_grad_enabled(False)
    DATA.mkdir(exist_ok=True)

    vocab = make_vocab()
    (DATA / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8", newline="\n")

    weights = init_weights()
    weight_meta = {
        "format": "ctf1",
        "dtype": "f32",
        "producer": "tools/export_reference.py",
        "seed": str(SEED),
        "vocab_size": str(V),
        "block_size": str(MAX_T),
        "n_layer": str(CONFIG["n_layer"]),
        "n_head": str(H),
        "n_embd": str(D),
        "layer_norm_eps": repr(CONFIG["layer_norm_eps"]),
    }
    write_ctf(DATA / "tiny.ctf", weight_meta, weights)

    logits, trace = full_forward(TOKENS, weights)
    step_logits = incremental_forward(TOKENS, weights)
    max_diff = float((logits - step_logits).abs().max())
    print(f"reference vs incremental max abs diff: {max_diff:.3e}")
    if max_diff > 1e-4:
        raise SystemExit(f"reference implementation disagrees with itself: {max_diff}")

    golden = {
        "embedding": trace["embedding"],
        "layer0.qkv": trace["layer0.qkv"],
        "layer0.attention": trace["layer0.attention"],
        "layer0.output": trace["layer0.output"],
        "layer1.output": trace["layer1.output"],
        "final_norm": trace["final_norm"],
        "logits": logits,
        "step.logits": step_logits,
    }
    golden_meta = {
        "format": "ctf1",
        "purpose": "tiny GPT reference activations",
        "tokens": " ".join(str(t) for t in TOKENS),
        "seed": str(SEED),
        "source": "tools/export_reference.py",
        "reference_max_abs_diff": f"{max_diff:.3e}",
    }
    write_ctf(GOLDEN / "tiny.ctf", golden_meta, golden)

    ops_meta, ops_tensors = make_ops_fixture()
    write_ctf(GOLDEN / "ops.ctf", ops_meta, ops_tensors)

    make_training_fixture()

    print(f"wrote {DATA / 'tiny.ctf'} ({len(weights)} tensors)")
    print(f"wrote {GOLDEN / 'tiny.ctf'} ({len(golden)} tensors)")
    print(f"wrote {GOLDEN / 'ops.ctf'} ({len(ops_tensors)} tensors)")
    print(f"vocab: {len(vocab)} tokens")


if __name__ == "__main__":
    main()
