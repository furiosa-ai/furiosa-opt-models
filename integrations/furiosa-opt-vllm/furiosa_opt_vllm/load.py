"""Load the decoder vLLM's model config names, or its media encoder alone on an encoder-only
instance, and bind it to the runner's serving path."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.platforms import current_platform

import furiosa_opt_models as engine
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
        vision_storage, audio_storage = Encoder.open(mapped, **encoder_options(config))
        device = engine.Device(
            engine.Placement([current_platform.device_id_to_physical_device_id(0)], PES)
        )
        vision = vision_storage.to_device(device) if vision_storage is not None else None
        audio = audio_storage.to_device(device) if audio_storage is not None else None
        runner.model = Encoder(vision, audio, device, adapter)
        runner.selection = selection.choose(config, runner.speculative, None, runner.requests)
        return
    decoder = Decoder.load(config)
    model = decoder.model
    if isinstance(runner.classifier, Labels) and not isinstance(model, engine.Classifier):
        raise ValueError(f"{config.model_config.architectures} has no score head to classify with")
    match model:
        case engine.Decoder() if runner.pooler is None:
            raise ValueError("the checkpoint has no output head")
        case engine.CausalLM() if runner.pooler is not None:
            raise NotImplementedError(
                "vLLM pools hidden rows, which the calls of a causal model do not return"
            )
        case engine.Classifier() if not isinstance(runner.classifier, Labels):
            raise ValueError("a sequence score head requires vLLM classification conversion")
        case _:
            pass
    limits = model.spec.limits
    for cache in limits.cache:
        match cache:
            case engine.decoder.CacheSpec.Paged(block_size=size) if (
                size != config.cache_config.block_size
            ):
                raise ValueError(f"the compiled cache uses block_size={size}")
            case _:
                pass
    if config.lora_config is not None:
        assert limits.adapters is not None, "a load for adapters selects a model that runs them"
        runner.adapters = lora.Adapters(
            config.lora_config, model, decoder.device, config.model_config.max_model_len
        )
    runner.model = decoder
    runner.selection = selection.choose(config, runner.speculative, decoder, runner.requests)
