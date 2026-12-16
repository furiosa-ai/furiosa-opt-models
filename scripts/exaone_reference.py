"""Short TP4 checkpoint reference for K-EXAONE, independent of the NPU code.

Run with EXAONE_CHECKPOINT and OPT_RUN_DIR set. Pass token IDs as arguments.
Input 13712 with FIRST_SPARSE_ONLY=1 creates the first routed layer fixture.
Restrict prompts to one sliding window so all rows share the same causal mask.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.set_num_threads(4)
torch.set_grad_enabled(False)
dst = Path(os.environ["OPT_RUN_DIR"])
checkpoint = Path(os.environ["EXAONE_CHECKPOINT"])
files = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
data = {file: safe_open(checkpoint / file, framework="pt") for file in set(files.values())}


def get(k):
    return data[files[k]].get_tensor(k)


levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype="f")
code = np.concatenate([levels, -levels])
lut = np.stack([code[np.arange(256) % 16], code[np.arange(256) // 16]], axis=-1)


def unpack(name):
    """One E4M3 scale per 16 weights. Packed bytes store the earlier code in the low nibble."""
    raw = get(name + ".weight_packed")
    scale = get(name + ".weight_scale").float()
    factor = get(name + ".weight_global_scale").reciprocal()
    w = torch.from_numpy(lut[raw.numpy()]).reshape(*scale.shape, 16)
    w.mul_(scale[..., None]).mul_(factor)
    return w.flatten(1).bfloat16()


def norm(x, name):
    return F.rms_norm(x.float(), [x.shape[-1]], get(name + ".weight").float(), 1e-5).bfloat16()


def mat(x, w):
    return F.linear(x.float(), w.float())


def partial(x, w):
    return torch.stack(
        [mat(a, b).bfloat16() for a, b in zip(x.chunk(4, -1), w.chunk(4, 1), strict=True)]
    )


def reduce(t):
    return t.float().sum(0).bfloat16()


def mlp(x, path, sparse=False):
    def w(q):
        key = path + "." + q + "_proj"
        return unpack(key) if sparse else get(key + ".weight")

    gate = F.silu(mat(x, w("gate"))).bfloat16()
    up = mat(x, w("up")).bfloat16()
    return partial(gate * up, w("down"))


def moe(x, path):
    prob = mat(x, get(path + ".gate.weight")).sigmoid()
    choices = prob + get(path + ".e_score_correction_bias")
    ids = choices.argsort(dim=-1, descending=True, stable=True)[:, :8].sort(dim=-1).values
    # Keep the upper 16 bits of each unbiased sigmoid, as in the short-row TCL.
    p = prob.gather(1, ids).contiguous().view(torch.int32).bitwise_and(-65536).view(torch.float32)
    p = (p / (p.sum(-1, keepdim=True) + 1e-20) * 2.5).bfloat16()
    routed = torch.zeros((4, len(x), 6144), dtype=torch.float32)
    for j in ids.unique().tolist():
        rows, k = (ids == j).nonzero(as_tuple=True)
        y = mlp(x[rows], path + ".experts." + str(j), True)
        routed[:, rows] += y.float() * p[rows, k].float()[None, :, None]
    if path == "model.layers.1.mlp":
        routed.bfloat16().view(torch.int16).numpy().tofile(dst / "local-routed.bf16")
    return reduce(routed.bfloat16() + mlp(x, path + ".shared_experts")), ids


tokens = list(map(int, sys.argv[1:]))
if not (0 < len(tokens) <= 128 and all(0 <= t < 153600 for t in tokens)):
    raise ValueError("Expected 1 to 128 token IDs in [0, 153600)")
start = time.perf_counter()
h = get("model.embed_tokens.weight")[tokens]
ang = torch.outer(torch.arange(len(tokens)).float(), 1e6 ** (-torch.arange(64).float() / 64))[
    :, None, :
]
c, s = ang.cos().bfloat16().float(), ang.sin().bfloat16().float()
layers = []
for i in range(48):
    path = f"model.layers.{i}."
    a = path + "self_attn."
    x = norm(h, path + "input_layernorm")

    def heads(name, x=x, a=a, i=i):
        q = mat(x, get(a + name + "_proj.weight")).bfloat16().reshape(len(tokens), -1, 128)
        if name != "v":
            q = norm(q, a + name + "_norm")
            if i % 4 != 3:
                u, v = q.float().chunk(2, -1)
                q = torch.cat([u * c - v * s, u * s + v * c], -1).bfloat16()
        return q.transpose(0, 1).float()

    q, k, v = map(heads, "qkv")
    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    attn = attn.transpose(0, 1).contiguous().reshape(len(tokens), 8192).bfloat16()
    h = h + reduce(partial(attn, get(a + "o_proj.weight")))
    x = norm(h, path + "post_attention_layernorm")
    if i == 1:
        x.view(torch.int16).numpy().tofile(dst / "mlp-in.bf16")
    y, ids = moe(x, path + "mlp") if i else (reduce(mlp(x, path + "mlp")), None)
    if i == 1:
        y.view(torch.int16).numpy().tofile(dst / "mlp-out.bf16")
        if os.environ.get("FIRST_SPARSE_ONLY"):
            print("top8", ids, flush=True)
            sys.exit(0)
    h = h + y
    assert h.isfinite().all()
    h.view(torch.int16).numpy().tofile(dst / f"layer-{i}.bf16")
    layers.append(dict(layer=i, norm=h.float().norm().item(), experts=ids.tolist() if i else []))
    print(i, round(time.perf_counter() - start, 2), layers[-1], flush=True)
h = norm(h, "model.norm")
# Limit temporary memory to one shard of the vocabulary.
scores = torch.cat([mat(h, w) for w in get("lm_head.weight").chunk(16)], dim=-1)
values, ids = scores.topk(10, dim=-1)
out = dict(tokens=tokens, layers=layers, top10=ids.tolist(), logits=values.tolist())
print(ids, values)
(dst / "oracle.json").write_text(json.dumps(out, indent=2))
