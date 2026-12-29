"""Expose native H3 component calls through SGLang's Torch module interfaces."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from typing_extensions import override

import furiosa_opt_models as engine

from .inputs import FRAMES, Conditioning, transformer_inputs


class _EngineModule(nn.Module):
    """Retain one native component and the device its calls run on, which it does not hold."""

    def __init__(self, component: object, device: engine.Device) -> None:
        super().__init__()
        self.component = component
        self.engine_device = device


class _TextEncoderModule(_EngineModule):
    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        if len(args) != 1:
            raise TypeError("text encoder requires one input_ids argument")
        if kwargs:
            raise NotImplementedError("Furiosa H3 text-to-video does not accept media inputs")
        component = cast("engine.diffusion.Text", self.component)
        ids = cast(torch.Tensor, args[0]).to(dtype=torch.int32).reshape(-1).contiguous()
        tokens = engine.Tensor.from_dlpack(ids).to_device(self.engine_device)
        output = component.forward(self.engine_device, tokens)
        return torch.from_dlpack(output.to_host(self.engine_device))

    def encode_ids(self, input_ids: object, **media: object) -> object:
        return self.forward(input_ids, **media)


class _VideoDecoderModule(_EngineModule):
    def __init__(self, component: object, device: engine.Device, *, processor: object) -> None:
        super().__init__(component, device)
        self.processor = processor

    def prepare_decoder_autocast_weights(self, dtype: torch.dtype) -> int:
        """Engine-owned decoder weights require no PyTorch autocast preparation."""
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"MiniMax H3 decoder autocast weights require fp16 or bf16, got {dtype}"
            )
        return 0

    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        if len(args) != 1:
            raise TypeError("video decoder requires one latents argument")
        if kwargs.pop("on_frames", None) is not None:
            raise NotImplementedError("Furiosa H3 video decoding does not stream frames")
        unsupported = sorted(set(kwargs) - {"frame_num", "process_image"})
        if unsupported:
            raise NotImplementedError(f"Furiosa H3 video decoder options {unsupported}")
        if kwargs.get("process_image"):
            raise NotImplementedError("image decoding is not supported")
        frame_num = cast("int | None", kwargs.get("frame_num"))
        if frame_num is not None and not 1 <= frame_num <= FRAMES:
            raise ValueError(f"video frame_num must be in 1..={FRAMES}")
        component = cast("engine.diffusion.Vae", self.component)
        latents = engine.Tensor.from_dlpack(args[0]).to_device(self.engine_device)
        frames = torch.from_dlpack(
            component.forward(self.engine_device, latents).to_host(self.engine_device)
        )
        if frame_num is not None:
            return frames[:, :, -frame_num:].contiguous()
        return frames

    def decode_base(
        self, z: object, frame_num: int | None = None, process_image: bool = False, **kwargs: object
    ) -> object:
        return self.forward(z, frame_num=frame_num, process_image=process_image, **kwargs)


class _AudioDecoderModule(_EngineModule):
    def __init__(self, component: object, device: engine.Device, *, sample_rate: int) -> None:
        super().__init__(component, device)
        self.sample_rate = sample_rate

    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        if len(args) != 1:
            raise TypeError("audio decoder requires one latents argument")
        if kwargs:
            raise NotImplementedError(f"Furiosa H3 audio decoder options {sorted(kwargs)}")
        component = cast("engine.diffusion.Vae", self.component)
        latents = engine.Tensor.from_dlpack(args[0]).to_device(self.engine_device)
        output = component.forward(self.engine_device, latents)
        return torch.from_dlpack(output.to_host(self.engine_device))

    def decode(self, z: object) -> object:
        return self.forward(z)


class _TransformerModule(_EngineModule):
    def __init__(self, component: object, device: engine.Device) -> None:
        super().__init__(component, device)
        self._resolved_attention_backend = None
        self._conditioning = Conditioning()

    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        if args:
            raise TypeError("transformer requires keyword arguments")
        return self._transformer(**kwargs)

    def prepare_adaln_plans(self, step_timesteps: list[torch.Tensor]) -> None:
        """The engine computes AdaLN; this adapter supplies no SGLang cache slots."""
        del step_timesteps
        return None

    def _transformer(self, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        for name in ("subblock_sparse_query_block_mask", "adaln_cache_slot"):
            if kwargs.get(name) is not None:
                raise NotImplementedError(f"Furiosa H3 does not accept SGLang {name}")
        # SGLang keeps this row-local attention hint instead of the full model token_tags.
        if "token_tags" not in kwargs and "block_token_tags" in kwargs:
            kwargs["token_tags"] = kwargs.pop("block_token_tags")
        else:
            kwargs.pop("block_token_tags", None)
        # Native SGLang supplies FP32 positions; widening supplies the engine's FP64 operand
        # without recovering precision lost by the upstream cast.
        positions = kwargs.get("img_position_ids")
        if isinstance(positions, torch.Tensor) and positions.dtype == torch.float32:
            kwargs["img_position_ids"] = positions.to(torch.float64)
        # These are SGLang-only attention/embedding schedules. On this single CPU control worker,
        # the engine rebuilds its own packed layout, tags, times, and positional inputs.
        kwargs.pop("block_combined_indices", None)
        kwargs.pop("local_embedding_layout", None)
        supported = {
            "x",
            "audio_x",
            "img_position_ids",
            "unique_timesteps",
            "inverse_indices",
            "update_mask",
            "token_tags",
            "prompt_embeds",
            "img_pos_info",
            "audio_pos_info",
            "text_pos_info",
            "img_pos_for_infer_output_info",
            "packed_seq_params",
            "refiner_packed_seq_params",
            "update_audio_mask",
            "skip_mask_out_condition",
            "video_token_layout",
            "rope_table",
        }
        unsupported = sorted(
            name for name, value in kwargs.items() if name not in supported and value is not None
        )
        if unsupported:
            raise NotImplementedError(
                f"Furiosa MiniMax H3 does not accept SGLang transformer options {unsupported}"
            )
        call = {name: value for name, value in kwargs.items() if name in supported}
        step = transformer_inputs(**call)
        component = cast("engine.diffusion.Denoiser", self.component)
        metadata = self._conditioning.of(step, component, self.engine_device)
        output = component.forward(self.engine_device, step.to_device(self.engine_device), metadata)
        return step.select(output, self.engine_device)

    def _resolve_attention_backend_once(self) -> None:
        """Tell native H3 metadata builders the engine owns all attention work."""
        self._resolved_attention_backend = None
