"""Build deterministic PEFT adapters shared by the vLLM NPU tests."""

from __future__ import annotations

import argparse
from pathlib import Path

MODEL = "Qwen/Qwen3-0.6B"
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
ADAPTERS = ("full", "rslora", "partial")


def save_adapters(
    directory: Path,
    *,
    names: tuple[str, ...] = ADAPTERS,
    model_path: str | Path | None = None,
) -> dict[str, Path]:
    """Save the named test adapters as PEFT checkpoints in `directory`.

    The full adapter has rank 32 on every attention and MLP projection. The rank-8 adapter uses
    rsLoRA on attention; the rank-4 adapter targets query and output projections with a larger
    scale. Each factor is `0.02 * N(0, 1)`, seeded by the adapter's position in `ADAPTERS`, so its
    update changes greedy tokens without flattening the score distribution.
    """
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    if unknown := set(names) - set(ADAPTERS):
        raise ValueError(f"Unknown adapter names: {sorted(unknown)}")
    if model_path is None:
        from integrations.conftest import INVENTORY

        base = snapshot_download(MODEL, revision=INVENTORY.revisions[MODEL])
    else:
        base = str(model_path)
    forms = {
        "full": LoraConfig(r=32, lora_alpha=45, target_modules=ATTENTION + MLP),
        "rslora": LoraConfig(r=8, lora_alpha=16, use_rslora=True, target_modules=ATTENTION),
        "partial": LoraConfig(r=4, lora_alpha=32, target_modules=["q_proj", "o_proj"]),
    }
    directory.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    for seed, (name, config) in enumerate(forms.items()):
        if name not in names:
            continue
        model = get_peft_model(AutoModelForCausalLM.from_pretrained(base), config)
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter, value in model.named_parameters():
                if ".lora_" in parameter:
                    _ = value.copy_(0.02 * torch.randn(value.shape, generator=generator))
        path = directory / name
        model.save_pretrained(str(path))
        saved[name] = path
        del model
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("directory", type=Path)
    _ = parser.add_argument("--adapter", choices=ADAPTERS, default="full")
    _ = parser.add_argument("--model-path")
    args = parser.parse_args()
    _ = save_adapters(args.directory, names=(args.adapter,), model_path=args.model_path)


if __name__ == "__main__":
    main()
