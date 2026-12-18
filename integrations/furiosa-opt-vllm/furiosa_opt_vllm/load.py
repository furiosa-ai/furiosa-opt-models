"""Load the decoder vLLM's model config names, or its media encoder alone on an encoder-only
instance, and bind it to the runner's serving path."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.platforms import current_platform

import furiosa_opt_engine as engine
from furiosa_opt_vllm import checkpoint, lora, selection
from furiosa_opt_vllm.admission import encoder_options
from furiosa_opt_vllm.decoder import PES, Decoder
from furiosa_opt_vllm.encoder import Encoder
from furiosa_opt_vllm.encoder_adapter import adapter_for
from furiosa_opt_vllm.runner import Labels, Vocabulary

if TYPE_CHECKING:
    from furiosa_opt_vllm.runner import Runner


def bind(runner: Runner, *, load_dummy_weights: bool = False) -> None:
    if load_dummy_weights:
        raise ValueError("the backend loads checkpoint parameters")
    config = runner.vllm_config
    match runner.classifier:
        case Labels():
            raise ValueError(
                f"{config.model_config.architectures} has no score head to classify with"
            )
        case Vocabulary():
            raise NotImplementedError(
                "classifier_from_token reads vocabulary scores, which the engine does not return"
            )
        case None:
            pass
    if config.is_mm_encoder_only:
        # An encoder cache producer runs no language model: rank 0's chip holds the encoder.
        adapter = adapter_for(config.model_config.architectures)
        located = checkpoint.located(config.model_config, config.load_config.download_dir)
        mapped = located.mapped()
        encoder = engine.Encoder(mapped, **encoder_options(config))
        device = engine.Device(
            engine.Placement([current_platform.device_id_to_physical_device_id(0)], PES)
        )
        weights = encoder.load(mapped, device)
        runner.model = Encoder(encoder, weights, device, adapter)
        runner.selection = selection.choose(config, runner.speculative, None, runner.requests)
        return
    decoder = Decoder.load(config)
    model = decoder.model
    match model.output:
        case engine.decoder.Output.HIDDEN if runner.pooler is None:
            raise ValueError("the checkpoint has no output head")
        case engine.decoder.Output.TOKENS if runner.pooler is not None:
            raise NotImplementedError(
                "vLLM pools hidden rows, which the calls of a causal model do not return"
            )
        case _:
            pass
    cache = model.cache
    block_sizes: dict[int, set[int]] = {}
    for group in cache.groups:
        block_sizes.setdefault(group.logical_group, set()).add(cache.pools[group.pool].block)
    if len(block_sizes) == 1:
        (group_block_sizes,) = block_sizes.values()
        if len(group_block_sizes) != 1:
            raise ValueError("the compiled cache groups disagree on block_size")
        (compiled_block_size,) = group_block_sizes
        if compiled_block_size != config.cache_config.block_size:
            raise ValueError(f"the compiled cache uses block_size={compiled_block_size}")
    if config.lora_config is not None:
        spec = model.adapters
        assert spec is not None, "a load for adapters selects a model that runs them"
        runner.adapters = lora.Adapters(
            config.lora_config, spec, decoder.device, config.model_config.max_model_len
        )
    runner.model = decoder
    runner.selection = selection.choose(config, runner.speculative, decoder, runner.requests)
