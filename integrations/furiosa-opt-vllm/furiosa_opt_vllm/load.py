"""Load the decoder vLLM's model config names, or its media encoder alone on an encoder-only
instance, and bind it to the runner's serving path."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.platforms import current_platform

import furiosa_opt_engine as engine
from furiosa_opt_vllm import checkpoint, fast_asr, lora, selection
from furiosa_opt_vllm.admission import encoder_options
from furiosa_opt_vllm.decoder import PES, Decoder
from furiosa_opt_vllm.encoder import Encoder
from furiosa_opt_vllm.encoder_adapter import adapter_for
from furiosa_opt_vllm.fast_asr import FastAsrModel
from furiosa_opt_vllm.runner import Labels, Vocabulary

if TYPE_CHECKING:
    from furiosa_opt_vllm.runner import Runner


def bind(runner: Runner, *, load_dummy_weights: bool = False) -> None:
    if load_dummy_weights:
        raise ValueError("the backend loads checkpoint parameters")
    config = runner.vllm_config
    match runner.classifier:
        case Vocabulary():
            raise NotImplementedError(
                "the Furiosa vLLM adapter does not expose classifier_from_token scores"
            )
        case Labels() | None:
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
    if fast_asr.eligible(config) and runner.pooler is None and runner.classifier is None:
        runner.model = FastAsrModel.load(config)
        runner.selection = selection.choose(config, runner.speculative, None, runner.requests)
        return
    decoder = Decoder.load(config)
    model = decoder.model
    if isinstance(runner.classifier, Labels) and model.output != engine.decoder.Output.SCORES:
        raise ValueError(f"{config.model_config.architectures} has no score head to classify with")
    match model.output:
        case engine.decoder.Output.HIDDEN if runner.pooler is None:
            raise ValueError("the checkpoint has no output head")
        case engine.decoder.Output.TOKENS if runner.pooler is not None:
            raise NotImplementedError(
                "vLLM pools hidden rows, which the calls of a causal model do not return"
            )
        case engine.decoder.Output.SCORES if not isinstance(runner.classifier, Labels):
            raise ValueError("a sequence score head requires vLLM classification conversion")
        case _:
            pass
    cache = model.cache
    if any(pool.block != config.cache_config.block_size for pool in cache.pools):
        raise ValueError(f"the compiled cache uses block_size={cache.pools[0].block}")
    if config.lora_config is not None:
        spec = model.adapters
        assert spec is not None, "a load for adapters selects a model that runs them"
        runner.adapters = lora.Adapters(
            config.lora_config, spec, decoder.device, config.model_config.max_model_len
        )
    runner.model = decoder
    runner.selection = selection.choose(config, runner.speculative, decoder, runner.requests)
