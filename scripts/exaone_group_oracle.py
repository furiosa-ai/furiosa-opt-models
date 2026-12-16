"""TP4 grouped MoE reference for 128 rotations of a real first-sparse-layer input.

Run with EXAONE_MOE_REFERENCE pointing at the one-token oracle directory. Write
the activation, selected routes and local BF16 outputs to OPT_RUN_DIR. Rotations
exercise uneven selection, zero-use experts and multiple groups per expert.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.set_num_threads(4)
torch.set_grad_enabled(False)
source = Path((Path(os.environ["R"]) / "bench/checkpoint-path.txt").read_text().strip())
out = Path(os.environ["OPT_RUN_DIR"])
base = Path(os.environ["EXAONE_MOE_REFERENCE"])
raw = torch.from_numpy(np.fromfile(base / "mlp-in.bf16", dtype="int16")).view(torch.bfloat16)
x = torch.stack([raw.roll(r) for r in range(128)])
x.view(torch.int16).numpy().tofile(out / "group-in.bf16")
prefix = "model.layers.1.mlp."
maps = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
shards = {p: safe_open(source / p, framework="pt") for p in set(maps.values())}


def read(k):
    return shards[maps[prefix + k]].get_tensor(prefix + k)


values = F.linear(x.float(), read("gate.weight").float()).sigmoid()
choice = values + read("e_score_correction_bias")
ids = choice.argsort(dim=1, descending=True, stable=True)[:, :8].sort().values
p = values.gather(1, ids).contiguous().view(torch.int32).bitwise_and(-65536).view(torch.float32)
p = (2.5 * (p / (p.sum(-1, keepdim=True) + 1e-20))).bfloat16()
ids.int().numpy().tofile(out / "group-ids.i32")
p.view(torch.int16).numpy().tofile(out / "group-probs.bf16")
print(torch.bincount(ids.flatten(), minlength=128))
lookup = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32
)


def restored(e, proj):
    name = f"experts.{e}.{proj}_proj."
    packed = read(name + "weight_packed")
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], -1, 16)
    block = read(name + "weight_scale").float()
    coeff = lookup[nibbles.long()].mul_(block[..., None]).flatten(1)
    return coeff, read(name + "weight_global_scale").reciprocal()


def dot(x, e, proj):
    w, m = restored(e, proj)
    return F.linear(x.float(), w) * m


partials = torch.zeros((4, len(x), 6144), dtype=torch.float32)
for e in ids.unique().tolist():
    rows, slots = (ids == e).nonzero(as_tuple=True)
    gate = F.silu(dot(x[rows], e, "gate")).bfloat16()
    up = dot(x[rows], e, "up").bfloat16()
    down, m = restored(e, "down")
    for chip, (act, w) in enumerate(
        zip((gate * up).chunk(4, dim=1), down.chunk(4, dim=1), strict=True)
    ):
        part = (F.linear(act.float(), w) * m).bfloat16()
        partials[chip, rows] += part.float() * p[rows, slots, None].float()
partials.bfloat16().view(torch.int16).numpy().tofile(out / "group-out.bf16")
