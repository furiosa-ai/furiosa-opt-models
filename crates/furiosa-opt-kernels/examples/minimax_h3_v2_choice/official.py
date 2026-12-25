"""Writes the published MiniMax-H3 block's output for the example's inputs, every row of every chip.

The block and the checkpoint conversion are diffusers' (`MiniMaxH3TransformerBlock`), run in FP64 on
the BF16 inputs the chips get. `--native` also reports the published BF16 arithmetic against it.

    python official.py --out DIR [--ckpt DIR] [--blocks 0,49] [--rows 9472] [--native]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers.loaders.single_file_utils import (
    convert_minimax_h3_transformer_checkpoint_to_diffusers,
)
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3RotaryPosEmbed,
    MiniMaxH3TransformerBlock,
)
from safetensors import safe_open

CHIPS, PATTERNS, WIDTH = 4, 251, 5376


def pattern_bank() -> torch.Tensor:
    """The rows of `weights.rs::make_pattern_bank`: a 64-bit xorshift a row."""
    state = np.arange(1, PATTERNS + 1, dtype=np.uint64) * np.uint64(0x9E37_79B9_7F4A_7C15)
    state |= np.uint64(1)
    bank = np.empty((PATTERNS, WIDTH), dtype=np.float32)
    for column in range(WIDTH):
        state ^= state << np.uint64(13)
        state ^= state >> np.uint64(7)
        state ^= state << np.uint64(17)
        bank[:, column] = (
            (state & np.uint64(0xFFFF)).astype(np.float32) / np.float32(32768) - np.float32(1)
        ) * np.float32(0.75)
    return torch.from_numpy(bank).bfloat16()


def load_block(ckpt: Path, index: int) -> MiniMaxH3TransformerBlock:
    config = json.loads((ckpt / "config.json").read_text())
    shards = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for name in [name for name in shards if name.startswith(f"blocks.{index}.")]:
        with safe_open(ckpt / shards[name], "pt") as shard:
            tensors[name] = shard.get_tensor(name)
    tensors = convert_minimax_h3_transformer_checkpoint_to_diffusers(
        tensors, config, qkv_layout="interleaved"
    )
    with torch.device("meta"):
        block = MiniMaxH3TransformerBlock(
            hidden_size=config["hidden_size"],
            num_attention_heads=config["num_attention_heads"],
            attention_head_dim=config["attention_head_dim"],
            ffn_dim=config["ffn_hidden_size"],
            time_embed_dim=config["time_embed_dim"],
            norm_eps=config["norm_eps"],
            qk_norm_eps=config["qk_norm_eps"],
        )
    prefix = f"transformer_blocks.{index}."
    block.load_state_dict(
        {name.removeprefix(prefix): value for name, value in tensors.items()},
        strict=True,
        assign=True,
    )
    return block.eval()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default="/root/ys/minimax-h3/hf/MiniMax-H3/FL2VA/transformer")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", default="0,49")
    parser.add_argument("--rows", type=int, default=9472)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()

    chip, row = torch.meshgrid(torch.arange(CHIPS), torch.arange(args.rows), indexing="ij")
    hidden = pattern_bank()[((chip * 61 + row) % PATTERNS).flatten()][None]
    joined = torch.arange(CHIPS * args.rows)
    positions = torch.stack((joined // 1024, joined // 32 % 32, joined % 32), dim=1)
    rotary = tuple(table.bfloat16() for table in MiniMaxH3RotaryPosEmbed()(positions))
    feature = torch.arange(2688)
    temb = (((feature * 17 + 5) % 64).float() - 32) * 0.04
    # Every row is a video row of timestep 0, whose modulation comes first.
    tags = torch.zeros_like(joined)

    for index in map(int, args.blocks.split(",")):
        block = load_block(args.ckpt, index)
        native = block(hidden, temb[None], tags, rotary)[0].double() if args.native else None
        block.double()
        # The published module rounds the activated time embedding to the checkpoint's BF16.
        block.adaln_proj.linear.register_forward_pre_hook(
            lambda _, inputs: (inputs[0].bfloat16().double(),)
        )
        exact = block(hidden.double(), temb[None], tags, tuple(t.double() for t in rotary))[0]
        exact.float().numpy().tofile(args.out / f"official_{index}_{args.rows}.f32")
        print(f"OFFICIAL block={index} rows={tuple(exact.shape)} finite={bool(exact.isfinite().all())}")
        if native is not None:
            error = ((native - exact).norm() / exact.norm()).item()
            print(f"OFFICIAL-BF16 block={index} rel_l2={error:.6f}")


if __name__ == "__main__":
    main()
