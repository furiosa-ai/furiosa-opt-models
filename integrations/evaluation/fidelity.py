"""Compare the chip's next-token distribution with the upstream model's in FP32.

Both read the same windows of a fixed corpus, teacher-forced, so one early disagreement cannot
move every later row as it would in free generation:

    python -m integrations.evaluation.fidelity --model Qwen/Qwen3-0.6B --output records.jsonl

Every causal LM records how often the chip's greedy token is the reference's. A family whose base
model the engine also runs returns hidden rows, which the checkpoint's LM head turns into the
chip's whole distribution on the host: its KL divergence from the reference, and the change of the
corpus's negative log-likelihood.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast, final

from integrations.evaluation.records import percentile, record, write
from integrations.evaluation.serving import INVENTORY

if TYPE_CHECKING:
    import torch

#: The base model of each causal LM whose hidden rows the engine returns.
BASES: Final = {"Qwen3ForCausalLM": "Qwen3Model"}


def compare(
    expected: torch.Tensor, actual: torch.Tensor, following: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's KL divergence of `actual` from `expected` logits, and by how much `actual`
    raises the negative log-likelihood of the token `following` it."""
    import torch

    p = torch.log_softmax(expected.double(), dim=-1)
    q = torch.log_softmax(actual.double(), dim=-1)
    divergence = (p.exp() * (p - q)).sum(dim=-1).clamp(min=0)
    raised = (p - q).gather(1, following[:, None])[:, 0]
    return divergence, raised


def corpus(settings: Mapping[str, Any], tokenizer: Any) -> list[list[int]]:
    """The inventory's evaluation windows: evenly spaced runs of the corpus's tokens."""
    import huggingface_hub
    import pyarrow.parquet

    path = huggingface_hub.hf_hub_download(
        settings["dataset"], settings["file"], revision=settings["revision"], repo_type="dataset"
    )
    rows = pyarrow.parquet.read_table(path, columns=["text"])["text"].to_pylist()
    tokens = tokenizer("".join(rows), add_special_tokens=False).input_ids
    count, length = settings["windows"], settings["length"]
    stride = len(tokens) // count
    if stride < length:
        raise ValueError(f"the corpus holds {len(tokens)} tokens, short of {count} windows")
    return [tokens[i * stride : i * stride + length] for i in range(count)]


def quantize_inputs(model: torch.nn.Module, quantization: Mapping[str, Any]) -> None:
    """Quantize each linear layer's input rows to FP8 E4M3 by their own peak, where a
    compressed-tensors checkpoint declares it; `Reference` applies only the stored scales."""
    import torch

    groups = quantization.get("config_groups", {}).values()
    if not any((group.get("input_activations") or {}).get("dynamic") for group in groups):
        return
    limit = torch.finfo(torch.float8_e4m3fn).max

    def quantize(_: torch.nn.Module, inputs: tuple[torch.Tensor]) -> tuple[torch.Tensor]:
        scale = inputs[0].abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / limit
        return ((inputs[0] / scale).to(torch.float8_e4m3fn).float() * scale,)

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name not in quantization.get("ignore", []):
            _ = module.register_forward_pre_hook(quantize)


@final
class Chip:
    """A decoder on the first visible chip that returns every row of one sequence."""

    def __init__(self, directory: str, architecture: str | None, length: int) -> None:
        import furiosa_opt_engine as engine

        checkpoint = engine.Checkpoint(directory)
        self.model = engine.Decoder(checkpoint, architecture=architecture)
        placement = engine.Placement.visible(list(range(self.model.chips)), range(8))
        self.device = engine.Device(placement)
        self.weights = self.model.load(checkpoint, self.device)
        spec = self.model.cache
        block = spec.pools[0].block
        self.blocks = -(-length // block)
        # The first block stays unassigned, as the frameworks leave it.
        self.cache = engine.decoder.Cache(spec, self.device, self.blocks + 1)
        self.groups = len(spec.groups)

    def rows(self, tokens: Sequence[int]) -> torch.Tensor:
        """What the decoder returns of every row of `tokens`."""
        import numpy as np
        import torch

        import furiosa_opt_engine as engine

        blocks = [list(range(1, self.blocks + 1))] * self.groups
        parts: list[torch.Tensor] = []
        for start in range(0, len(tokens), self.model.rows):
            chunk = np.asarray(tokens[start : start + self.model.rows], dtype=np.int32)
            placed = engine.HostTensor.from_dlpack(chunk).to_hbm(self.device)
            request = engine.decoder.Request(blocks, start, placed, engine.decoder.Keep.ALL)
            output = self.model.forward(self.weights, self.cache, [request])
            parts.append(torch.as_tensor(output.to_host().numpy()))
        return torch.cat(parts)


def measure(
    directory: str, row: Mapping[str, Any], settings: Mapping[str, Any]
) -> dict[str, float]:
    """The fidelity of the checkpoint at `directory`, an inventory `row`."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    windows = corpus(settings, AutoTokenizer.from_pretrained(directory))
    greedy = Chip(directory, None, settings["length"])
    chosen = [greedy.rows(window).reshape(-1).long() for window in windows]
    del greedy
    hidden: list[torch.Tensor] = []
    if (base := BASES.get(row["architecture"])) and "quantization" not in row:
        chip = Chip(directory, base, settings["length"])
        hidden = [chip.rows(window).float() for window in windows]
        del chip

    if "quantization" in row:
        from integrations.reference import Reference

        config = AutoConfig.from_pretrained(directory)
        reference: Any = Reference.load(directory, config).float()
        quantize_inputs(reference, config.quantization_config)
    else:
        reference = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32).eval()
    agreed, divergences, raises = [], [], []
    with torch.inference_mode():
        for index, window in enumerate(windows):
            tokens = torch.tensor(window)
            expected = reference(tokens[None]).logits[0].float()
            agreed.append((expected.argmax(dim=-1) == chosen[index]).double())
            if hidden:
                actual = reference.lm_head(hidden[index])
                # The last row predicts a token the window does not hold.
                kl, raised = compare(expected[:-1], actual[:-1], tokens[1:])
                divergences.append(kl)
                raises.append(raised)
    values = {"top1": torch.cat(agreed).mean().item()}
    if hidden:
        kl = cast("list[float]", torch.cat(divergences).tolist())
        values |= {
            "kl": sum(kl) / len(kl),
            "kl_p99": percentile(kl, 0.99),
            "nll_delta": torch.cat(raises).mean().item(),
        }
    return values


def beyond(values: Mapping[str, float], limits: Mapping[str, float]) -> list[str]:
    """The `values` outside `limits`: `top1` has a floor, the divergences a ceiling."""
    return [
        f"{name} {values[name]:.4g} is {'below' if name == 'top1' else 'above'} {limit}"
        for name, limit in limits.items()
        if name in values and (values[name] < limit if name == "top1" else values[name] > limit)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    import huggingface_hub

    parser = argparse.ArgumentParser(prog="python -m integrations.evaluation.fidelity")
    _ = parser.add_argument("--model", required=True)
    _ = parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    inventory = json.loads(INVENTORY.read_text())
    row = next((row for row in inventory["models"] if row["id"] == args.model), None)
    if row is None or row["task"] != "text":
        parser.error(f"{args.model} is not a text checkpoint of the inventory")
    settings = inventory["fidelity"]
    directory = huggingface_hub.snapshot_download(
        row["id"], revision=row["revision"], allow_patterns=row.get("download")
    )
    values = measure(directory, row, settings)
    tags = {"model": args.model}
    _ = write(
        (record("fidelity", name, value, tags) for name, value in values.items()), args.output
    )
    print(json.dumps(values, indent=1))
    # The records are written either way, so a failure still shows on the dashboard.
    failures = beyond(values, settings["limits"] | row.get("limits", {}))
    for failure in failures:
        print(f"::error::{args.model}: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
