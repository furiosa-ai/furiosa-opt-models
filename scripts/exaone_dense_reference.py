"""Save PyTorch BF16 inputs and outputs for the first K-EXAONE layer."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def reference(checkpoint: Path, destination: Path) -> None:
    """Evaluate a 256-token sequence in one pass, including sliding-window eviction."""
    with safe_open(checkpoint / "model-00001-of-00004.safetensors", framework="pt") as archive:
        inputs = archive.get_slice("model.embed_tokens.weight")[:256]

        def weight(name: str) -> torch.Tensor:
            return archive.get_tensor(f"model.layers.0.{name}.weight")

        def normalize(x: torch.Tensor, name: str) -> torch.Tensor:
            y = F.rms_norm(x.float(), [x.size(-1)], weight(name).float(), 1e-5)
            return y.bfloat16()

        def project(x: torch.Tensor, name: str) -> torch.Tensor:
            return F.linear(x.float(), weight(name).float()).bfloat16()

        hidden = normalize(inputs, "input_layernorm")
        frequency = 1.0 / (1_000_000 ** (torch.arange(64).float() / 64))
        angle = torch.outer(torch.arange(256).float(), frequency)[:, None, :]
        cos, sin = (f(angle).bfloat16().float() for f in (torch.cos, torch.sin))

        def heads(name: str) -> torch.Tensor:
            x = project(hidden, f"self_attn.{name}_proj").view(256, -1, 128)
            if name != "v":
                left, right = normalize(x, f"self_attn.{name}_norm").float().chunk(2, -1)
                x = torch.cat([left * cos - right * sin, left * sin + right * cos], -1).bfloat16()
            return x.transpose(0, 1).float()

        q, k, v = (heads(name) for name in "qkv")
        positions = torch.arange(256)
        age = positions[:, None] - positions
        visible = (age >= 0) & (age < 128)
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=visible, enable_gqa=True)
        output = output.transpose(0, 1).contiguous().view(256, -1).bfloat16()
        residual = inputs + project(output, "self_attn.o_proj")
        hidden = normalize(residual, "post_attention_layernorm")
        gate = F.silu(F.linear(hidden.float(), weight("mlp.gate_proj").float())).bfloat16()
        updated = residual + project(gate * project(hidden, "mlp.up_proj"), "mlp.down_proj")
        for name, values in [("inputs", inputs), ("hidden", updated)]:
            values.view(torch.int16).numpy().tofile(destination / f"{name}.bf16")
            print(name, values.shape, values.float().norm().item())


if __name__ == "__main__":
    torch.set_num_threads(4)
    reference(Path(os.environ["EXAONE_CHECKPOINT"]), Path(os.environ["OPT_RUN_DIR"]))
