"""Writes a real request's inputs of chosen MiniMax-H3 blocks, and the published block's outputs.

- The request is the reference capture's: its text embeddings, the pipeline's seeded noise and
  packed layout, at the second denoising step, where video and audio have timesteps of their own.
- diffusers' embeddings and blocks carry it to each chosen block in FP32, rounded to BF16 between
  blocks. The chosen block then runs in FP64 on the BF16 rows the chips get.
- `--native` also reports the published BF16 arithmetic against the FP64 output.

    python official.py --out DIR [--ckpt DIR] [--reference DIR] [--blocks 0,49] [--native]
"""

import argparse
import json
from pathlib import Path

import torch
from diffusers.loaders.single_file_utils import (
    convert_minimax_h3_transformer_checkpoint_to_diffusers,
)
from diffusers.models.transformers.transformer_minimax_h3 import (
    MiniMaxH3Transformer3DModel,
    MiniMaxH3TransformerBlock,
)
from safetensors import safe_open
from safetensors.torch import load_file
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_patchify_video_latent

SEED = 424242424251
LATENT = {"latent_t": 37, "latent_h": 48, "latent_w": 84}
AUDIO_T = 207
# `1 - sigma` of the video, then of the audio.
TIMES = (1 - 0.9983022, 1 - 0.9932433)


def load(ckpt: Path, module: torch.nn.Module, keep: str, prefix: str = "") -> torch.nn.Module:
    """Assigns `module` the checkpoint tensors named `keep*`; an empty `keep` skips the blocks."""
    shards = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for name in shards:
        if name.startswith(keep) if keep else not name.startswith(("blocks.", "rope.")):
            with safe_open(ckpt / shards[name], "pt") as shard:
                tensors[name] = shard.get_tensor(name)
    config = json.loads((ckpt / "config.json").read_text())
    tensors = convert_minimax_h3_transformer_checkpoint_to_diffusers(
        tensors, config, qkv_layout="interleaved"
    )
    tensors = {name.removeprefix(prefix): value for name, value in tensors.items()}
    missing, unexpected = module.load_state_dict(tensors, strict=False, assign=True)
    assert not unexpected and all("rope" in name for name in missing), (missing, unexpected)
    return module.eval()


def load_block(ckpt: Path, index: int) -> MiniMaxH3TransformerBlock:
    config = json.loads((ckpt / "config.json").read_text())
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
    return load(ckpt, block, f"blocks.{index}.", f"transformer_blocks.{index}.")


def embed(ckpt: Path, text: torch.Tensor) -> dict[str, torch.Tensor]:
    """The first block's inputs, from the published model without its blocks."""
    packed = minimax_h3_packed_sequence(
        text_len=len(text), audio_t=AUDIO_T, include_keyframe_cond=False, **LATENT
    )
    live = int(packed["cu_seqlens"][1])
    noise = [torch.Generator().manual_seed(SEED) for _ in range(2)]
    video = torch.randn(1, 24, *LATENT.values(), generator=noise[0])
    audio = torch.randn(AUDIO_T * 2, 32, generator=noise[1])
    tags = packed["token_tags"][:live]

    model = load(ckpt, MiniMaxH3Transformer3DModel(num_layers=0), "")
    seen = {}
    model.norm_out.register_forward_pre_hook(
        lambda _, inputs: seen.update(hidden=inputs[0], temb=inputs[1])
    )
    model.rope.register_forward_hook(lambda _, inputs, output: seen.update(rotary=output))
    positions = packed["img_position_ids"][:live]
    model(
        hidden_states=minimax_h3_patchify_video_latent(video, patch_size=(1, 2, 2))[None],
        audio_hidden_states=audio[None],
        encoder_hidden_states=text[None],
        timestep=torch.tensor(TIMES),
        timestep_indices=(tags == 2).long(),
        token_tags=tags,
        position_ids=positions,
        video_indices=packed["img_pos"],
        audio_indices=packed["audio_pos"],
        text_indices=packed["text_pos"],
    )
    # A modulation row is `3 * timestep + modality`.
    return {**seen, "rows": 3 * (tags == 2) + tags, "positions": positions}


def in_dtype(block: torch.nn.Module, dtype: torch.dtype) -> torch.nn.Module:
    """`block` in `dtype`; the activated time embedding still rounds to the checkpoint's BF16."""
    block.to(dtype).adaln_proj.linear.register_forward_pre_hook(
        lambda _, inputs: (inputs[0].bfloat16().to(dtype),)
    )
    return block


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt", type=Path, default="/root/ys/minimax-h3/hf/MiniMax-H3/FL2VA/transformer"
    )
    parser.add_argument(
        "--reference", type=Path, default="/root/ys/minimax-h3/reference/MiniMax-H3"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", default="0,49")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    chosen = [int(index) for index in args.blocks.split(",")]

    text = load_file(args.reference / "inputs.safetensors")["text_embeddings"]
    first = embed(args.ckpt, text)
    hidden, temb, rows = first["hidden"].bfloat16(), first["temb"].float(), first["rows"]
    rotary = tuple(table.bfloat16() for table in first["rotary"])
    temb.numpy().tofile(args.out / "time.f32")
    first["positions"].numpy().tofile(args.out / "positions.f64")

    for index in range(max(chosen) + 1):
        block = load_block(args.ckpt, index)
        if index not in chosen:
            tables = tuple(table.float() for table in rotary)
            hidden = in_dtype(block, torch.float32)(hidden.float(), temb, rows, tables).bfloat16()
            continue
        hidden[0].contiguous().view(torch.int16).numpy().tofile(args.out / f"hidden_{index}.bf16")
        native = block(hidden, temb, rows, rotary)[0].double() if args.native else None
        tables = tuple(table.double() for table in rotary)
        exact = in_dtype(block, torch.float64)(hidden.double(), temb, rows, tables)[0]
        exact.float().numpy().tofile(args.out / f"official_{index}.f32")
        print(
            f"FP64 block={index} rows={tuple(exact.shape)} finite={exact.isfinite().all().item()}"
        )
        if native is not None:
            modalities = {
                "text": rows == 1,
                "audio": rows == 5,
                "video": rows == 0,
                "all": rows >= 0,
            }
            for name, at in modalities.items():
                error, want = native[at] - exact[at], exact[at]
                whole = error.norm() / want.norm()
                worst = (error.norm(dim=1) / want.norm(dim=1)).max()
                print(
                    f"OFFICIAL-BF16 block={index} {name} rel_l2={whole:.6f} worst_row={worst:.6f}"
                )
        hidden = exact[None].bfloat16()


if __name__ == "__main__":
    main()
