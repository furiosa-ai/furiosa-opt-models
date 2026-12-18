"""vLLM's online FP8 quantization serves a BF16 checkpoint as vLLM quantizes it at load."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest
from conftest import leased_llm
from integrations.conftest import INVENTORY, Device
from integrations.reference import Reference
from transformers import PreTrainedTokenizerBase
from vllm import LLM, SamplingParams

if TYPE_CHECKING:
    from collections.abc import Generator

    import torch
    from transformers import PreTrainedModel

    import furiosa_opt_engine as engine

QUESTIONS: Final = (
    "What is the capital of France? Answer with only the city name.",
    "Name three primary colors.",
)
TOKENS: Final = 16


def _capture_channel_key_values(
    cache: engine.decoder.Cache, tokens: torch.Tensor, heads: int, width: int
) -> None:
    """Read the initialized K/V prefix; drop DMA aliases before the test drops its device."""
    import os
    import sys

    import numpy as np
    import torch

    import furiosa_opt_engine as engine

    if not os.environ.get("FURIOSA_OPT_LOGIT_DIAGNOSTICS"):
        return
    try:
        rows = tokens.shape[1]
        stride = 2 * heads * width * 2
        if any(pool.bytes != pool.block * stride for pool in cache.spec.pools):
            raise ValueError("unexpected Qwen3 BF16 cache page layout")
        layers = []
        for layer in cache.layers:
            visible = layer.slice(0, rows * stride)
            host = engine.HostBuffer(len(visible))
            visible.to_host(host).wait()
            words = np.frombuffer(host, dtype="<u2").copy()
            values = (words.astype(np.uint32) << 16).view(np.float32)
            values = torch.from_numpy(values.reshape(rows, 2, heads, width))
            layers.append((values[:, 0], values[:, 1]))
        Reference.capture_key_values(
            "channel-scaled:Qwen/Qwen3-0.6B",
            "actual",
            layers,
            tokens[0].tolist(),
            prefill=rows,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"NPU K/V diagnostics could not be saved: {error}", file=sys.stderr)


def _capture_channel_reference_layer0(reference: PreTrainedModel, tokens: torch.Tensor) -> None:
    """Save the matching HF rotated Q and pre-o_proj attention output when diagnostics are on."""
    import hashlib
    import json
    import os
    import sys
    from pathlib import Path

    if not os.environ.get("FURIOSA_OPT_LOGIT_DIAGNOSTICS"):
        return

    import numpy as np
    import torch

    layer = reference.model.layers[0].self_attn
    namespace = layer.forward.__globals__
    rotate = namespace.get("apply_rotary_pos_emb")
    if rotate is None:
        print("HF layer-0 diagnostic skipped: Qwen attention has no rotary helper", file=sys.stderr)
        return

    captured: dict[str, torch.Tensor] = {}

    def capture_rotated(query: torch.Tensor, key: torch.Tensor, *args: object, **kwargs: object):
        query, key = rotate(query, key, *args, **kwargs)
        captured["rotated_query"] = query.detach().transpose(1, 2).float().cpu().contiguous()
        return query, key

    def capture_attention(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        captured["attention_output"] = inputs[0].detach().float().cpu().contiguous()

    namespace["apply_rotary_pos_emb"] = capture_rotated
    hook = layer.o_proj.register_forward_pre_hook(capture_attention)
    try:
        with torch.inference_mode():
            reference(input_ids=tokens, use_cache=False)
    finally:
        hook.remove()
        namespace["apply_rotary_pos_emb"] = rotate

    if set(captured) != {"rotated_query", "attention_output"}:
        print(f"HF layer-0 diagnostic incomplete: {sorted(captured)}", file=sys.stderr)
        return

    directory = Path(os.environ["FURIOSA_OPT_LOGIT_DIAGNOSTICS"])
    directory.mkdir(parents=True, exist_ok=True)
    input_ids = tokens[0].tolist()
    identity = {"label": "channel-scaled:Qwen/Qwen3-0.6B:HF-layer0", "input_ids": input_ids}
    stem = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    path = directory / f"hf-layer0-{stem}.npz"
    np.savez_compressed(
        path,
        rotated_query=captured["rotated_query"].numpy(),
        attention_output=captured["attention_output"].numpy(),
        input_ids=np.asarray(input_ids, dtype=np.int64),
    )
    metadata = identity | {
        "layout": "row,query_head,head_dimension; attention is row,query_feature",
        "dtype": "float32",
        "shapes": {name: list(value.shape) for name, value in captured.items()},
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


@pytest.fixture(scope="module", params=["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"])
def checkpoint(request: pytest.FixtureRequest) -> str:
    """Each Qwen3 size this quantization serves that RNGD verifies."""
    name = request.param
    assert isinstance(name, str)
    return name


@pytest.fixture(scope="module")
def llm(checkpoint: str) -> Generator[LLM]:
    # Fixed tiling keeps each request's row values when the two prompts share a call.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_BATCH_INVARIANT", "1")
        with leased_llm(
            checkpoint,
            revision=INVENTORY.revisions[checkpoint],
            dtype="bfloat16",
            generation_config="vllm",
            max_model_len=256,
            max_logprobs=-1,
            quantization="fp8_per_tensor",
        ) as llm:
            yield llm


@pytest.fixture(scope="module")
def reference(checkpoint: str) -> PreTrainedModel:
    """Transformers' `checkpoint` with every projection vLLM quantizes restored from its codes: one
    scale for each layer vLLM fuses, as its model's `packed_modules_mapping` groups them. With
    VLLM_BATCH_INVARIANT, vLLM multiplies the FP8 codes and scale after both become BF16."""
    import torch
    from transformers import AutoModelForCausalLM
    from vllm.model_executor.layers.quantization.utils.quant_utils import weight_amax
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, revision=INVENTORY.revisions[checkpoint], dtype=torch.bfloat16
    )
    # vLLM's layers: each group of projections it fuses, and each projection it leaves alone.
    groups = [*Qwen3ForCausalLM.packed_modules_mapping.values(), ["o_proj"], ["down_proj"]]
    with torch.inference_mode():
        for layer in model.model.layers:
            modules = {name.rsplit(".", 1)[-1]: module for name, module in layer.named_modules()}
            for group in groups:
                parts = [modules[name] for name in group]
                amax = torch.stack([weight_amax(part.weight) for part in parts]).max().reshape(1)
                for part in parts:
                    part.weight.copy_(Reference.fp8_online_vllm_weight(part.weight, amax))
    Reference.qwen3_norms(model)
    return model


@pytest.mark.feature("Online quantization")
def test_generates_as_the_checkpoint_quantized_by_vllm(
    llm: LLM, reference: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    """`--quantization fp8_per_tensor` on a BF16 checkpoint generates the greedy tokens of the
    checkpoint quantized as vLLM quantizes it, each within 5% of the reference's top probability."""
    import torch

    prompts: list[str] = []
    for question in QUESTIONS:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        assert isinstance(prompt, str)
        prompts.append(prompt)
    greedy = SamplingParams(temperature=0, max_tokens=TOKENS, logprobs=-1)
    for prompt, actual in zip(prompts, llm.generate(prompts, greedy), strict=True):
        tokens = tokenizer(prompt, return_tensors="pt").input_ids
        generated = actual.outputs[0].token_ids
        assert len(generated) > 0
        assert actual.outputs[0].logprobs is not None
        logits = Reference.cached_logits(
            reference,
            [*tokens[0].tolist(), *generated],
            prefill=tokens.shape[1],
            diagnostic_label=f"online-fp8:{reference.config.name_or_path}",
        )
        expected = logits[:-1].log_softmax(-1)
        measured = torch.tensor(
            [
                [step[token].logprob for token in range(expected.shape[1])]
                for step in actual.outputs[0].logprobs
            ]
        )
        Reference.capture_logits(
            f"online-fp8:{reference.config.name_or_path}",
            measured,
            logits[:-1],
            (measured.exp() - expected.exp()).abs().sum(-1) / 2,
            tokens[0].tolist(),
            generated,
            logprobs=True,
        )
        assert (measured.exp() - expected.exp()).abs().sum(-1).max() / 2 < 0.02, (prompt, generated)
        # BF16 rounding can tie the two highest scores; compare each chosen probability.
        chosen = expected[torch.arange(len(generated)), torch.tensor(generated)]
        assert ((chosen - expected.max(-1).values).exp() >= 0.95).all(), (prompt, generated)


@pytest.mark.feature("Online quantization")
def test_channel_scaled_logits_match_transformers_reference() -> None:
    """The channel-scaled Qwen3 head returns numerical logits for 32 rows and a partial tile."""
    import os

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import furiosa_opt_engine as engine

    checkpoint = snapshot_download(
        "Qwen/Qwen3-0.6B", revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tokens = tokenizer(
        "The quick brown fox jumps over the lazy dog. " * 8, return_tensors="pt"
    ).input_ids[:, :33]
    assert tokens.shape[1] == 33
    reference = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        for layer in reference.model.layers:
            for module in layer.modules():
                if not isinstance(module, torch.nn.Linear):
                    continue
                weight = module.weight
                magnitude = weight.float().abs().amax(dim=1, keepdim=True)
                weight.copy_(Reference.fp8_weight(weight, magnitude))
    Reference.qwen3_norms(reference)
    _capture_channel_reference_layer0(reference, tokens)

    with Device.open(1) as lease:
        device = engine.Device(engine.Placement(lease.chips, range(8)))
        decoder = weights = cache = request = logits = None
        try:
            # Fixed tiling holds one compiled work item; the 33-row call uses adaptive tiling.
            source = engine.Checkpoint(checkpoint)
            decoder = engine.Decoder(source, quantization="fp8_per_channel")
            assert isinstance(decoder, engine.Decoder)
            weights = decoder.load(source, device)
            block_tokens = decoder.cache.pools[0].block
            block_count = (tokens.shape[1] + block_tokens - 1) // block_tokens
            cache = engine.decoder.Cache(decoder.cache, device, block_count)
            request = engine.decoder.Request(
                [list(range(block_count))],
                0,
                engine.HostTensor(tokens[0].tolist(), dtype="int32").to_hbm(device),
                engine.decoder.Keep.ALL,
            )
            logits = decoder.logits(weights, cache, [request])
            shape, dtype = logits.shape, logits.dtype
            host_logits = logits.to_host().numpy()
            _capture_channel_key_values(
                cache, tokens, reference.config.num_key_value_heads, reference.config.head_dim
            )
        finally:
            # Drop device aliases before releasing the fixture lease or retaining a traceback.
            del logits, request, cache, weights, decoder, device
    assert shape[0] == 33
    assert dtype == "bfloat16"
    assert str(host_logits.dtype) == "float32"
    actual = torch.from_numpy(host_logits)
    # Match the engine's single adaptive 33-token prefill at the same checkpoint revision.
    with torch.inference_mode():
        prefill = reference(input_ids=tokens, use_cache=True, logits_to_keep=0)
    expected = prefill.logits[0].float()
    if os.environ.get("FURIOSA_OPT_LOGIT_DIAGNOSTICS"):
        Reference.capture_key_values(
            "channel-scaled:Qwen/Qwen3-0.6B",
            "expected",
            [
                (layer.keys[0].transpose(0, 1), layer.values[0].transpose(0, 1))
                for layer in prefill.past_key_values.layers
            ],
            tokens[0].tolist(),
            prefill=tokens.shape[1],
        )
    # The engine transports the compiled vocabulary, whose unused token rows are masked.
    # vLLM reads only the checkpoint's vocabulary from those rows.
    assert actual.shape == (33, 152064)
    vocabulary = expected.shape[1]
    assert vocabulary == reference.config.vocab_size
    assert (actual[:, vocabulary:] == torch.finfo(torch.bfloat16).min).all()
    actual = actual[:, :vocabulary]
    assert actual.shape == expected.shape
    row_variation = (actual.softmax(-1) - expected.softmax(-1)).abs().sum(-1) / 2
    Reference.capture_logits(
        "channel-scaled:Qwen/Qwen3-0.6B", actual, expected, row_variation, tokens[0].tolist()
    )
    total_variation = row_variation.max()
    assert total_variation < 0.02
    actual_centered = actual - actual.mean(dim=-1, keepdim=True)
    expected_centered = expected - expected.mean(dim=-1, keepdim=True)
    # FP8-restored weights and BF16 hidden rows allow a quarter-logit maximum centered error.
    centered_error = (actual_centered - expected_centered).abs().max()
    assert centered_error < 0.25
