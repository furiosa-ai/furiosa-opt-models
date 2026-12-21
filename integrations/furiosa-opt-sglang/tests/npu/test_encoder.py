"""SGLang's registered media encoder embeds non-zero items as Transformers' embedders do."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Final

import pytest
import torch
from integrations.conftest import INVENTORY, Device
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem

from furiosa_opt_sglang.decoder import PES
from furiosa_opt_sglang.encoder import EncoderModel
from furiosa_opt_sglang.encoder_adapter import require_adapter

MODEL: Final = "unsloth/gemma-4-12b-it-NVFP4"


@pytest.mark.feature("Disaggregated encoder and encoder caches")
def test_encoder_matches_transformers() -> None:
    """The adapter filters padding and returns live BF16 rows matching Transformers' embedders."""
    from transformers import AutoConfig

    import furiosa_opt_engine as engine

    directory = INVENTORY.snapshot(MODEL)
    config = AutoConfig.from_pretrained(directory)

    def run() -> tuple[
        list[tuple[torch.Tensor, torch.Tensor]],
        list[tuple[torch.Tensor, torch.Tensor]],
        list[tuple[torch.Tensor, torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        checkpoint = engine.Checkpoint(directory)
        encoder = engine.Encoder(checkpoint)
        assert isinstance(encoder, engine.Encoder)
        assert encoder.vision_input_width is not None
        assert encoder.audio_input_width is not None
        device = engine.Device(engine.Placement.visible([0], PES))
        weights = encoder.load(checkpoint, device)
        assert isinstance(weights, engine.Weights)
        adapter = require_adapter(config.architectures or ())
        model = EncoderModel(encoder, weights, device, adapter)

        generator = torch.Generator().manual_seed(0)
        vision_width = encoder.vision_input_width
        audio_width = encoder.audio_input_width

        image_inputs = [
            (
                torch.randn((4, vision_width), generator=generator),
                torch.tensor([[0, 0], [2, 1], [-1, -1], [5, 3]]),
            ),
            (
                torch.randn((3, vision_width), generator=generator),
                torch.tensor([[1, 4], [-1, -1], [0, 7]]),
            ),
        ]
        video_inputs = [
            (
                torch.randn((4, vision_width), generator=generator),
                torch.tensor([[0, 1], [-1, -1], [3, 2], [4, 0]]),
            ),
        ]
        audio_inputs = [
            (
                torch.randn((4, audio_width), generator=generator),
                torch.tensor([True, True, False, True]),
            ),
            (
                torch.randn((3, audio_width), generator=generator),
                torch.tensor([True, False, True]),
            ),
        ]

        images = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=pixels,
                model_specific_data={
                    "image_grid_thw": torch.tensor([[1, 1, len(pixels)]]),
                    "image_position_ids": positions,
                },
            )
            for pixels, positions in image_inputs
        ]
        videos = [
            MultimodalDataItem(
                modality=Modality.VIDEO,
                feature=pixels,
                model_specific_data={
                    "video_grid_thw": torch.tensor([[2, 1, len(pixels) // 2]]),
                    "video_position_ids": positions,
                },
            )
            for pixels, positions in video_inputs
        ]
        clips = [
            MultimodalDataItem(
                modality=Modality.AUDIO,
                feature=frames,
                model_specific_data={
                    "audio_feature_lens_raw": torch.tensor([int(mask.sum())]),
                    "feature_attention_mask": mask,
                },
            )
            for frames, mask in audio_inputs
        ]
        outputs = (
            model.get_image_feature(images),
            model.get_video_feature(videos),
            model.get_audio_feature(clips),
        )
        return image_inputs, video_inputs, audio_inputs, outputs

    with Device.open(1) as lease, lease.bind():
        try:
            image_inputs, video_inputs, audio_inputs, outputs = run()
        finally:
            _ = gc.collect()

    assert all(output.dtype == torch.bfloat16 for output in outputs)
    expected, exact = _reference(directory, image_inputs, video_inputs, audio_inputs)
    for modality, rows, bf16, fp32 in zip(
        ("image", "video", "audio"), outputs, expected, exact, strict=True
    ):
        _check(rows, bf16, fp32, modality)


def _reference(
    directory: str,
    image_inputs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    video_inputs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    audio_inputs: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.gemma4_unified import modeling_gemma4_unified as hf

    config = AutoConfig.from_pretrained(directory)

    with ExitStack() as stack:
        sources = {
            name: source
            for path in sorted(Path(directory).glob("model*.safetensors"))
            for source in [stack.enter_context(safe_open(path, framework="pt", device="cpu"))]
            for name in source.keys()
        }

        def state(prefix: str) -> dict[str, torch.Tensor]:
            return {
                name.removeprefix(prefix): source.get_tensor(name)
                for name, source in sources.items()
                if name.startswith(prefix)
            }

        vision = hf.Gemma4UnifiedVisionEmbedder(config.vision_config, config.text_config)
        projection = state("model.embed_vision.")
        _ = vision.load_state_dict(
            state("model.vision_embedder.")
            | {f"multimodal_embedder.{name}": value for name, value in projection.items()},
            strict=True,
        )
        audio = hf.Gemma4UnifiedMultimodalEmbedder(config.audio_config, config.text_config)
        _ = audio.load_state_dict(state("model.embed_audio."), strict=True)

    def evaluate(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vision_module = vision.to(dtype).eval()
        audio_module = audio.to(dtype).eval()

        def visual(items: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
            parts: list[torch.Tensor] = []
            for pixels, positions in items:
                valid = ~(positions == -1).all(dim=-1)
                result = vision_module(pixels[None].to(torch.bfloat16).to(dtype), positions[None])
                embedded = result if isinstance(result, torch.Tensor) else result.pooler_output
                parts.append(embedded[0][valid])
            return torch.cat(parts, dim=0)

        def clips(items: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
            return torch.cat(
                [audio_module(frames.to(torch.bfloat16).to(dtype))[mask] for frames, mask in items],
                dim=0,
            )

        with torch.inference_mode():
            return visual(image_inputs), visual(video_inputs), clips(audio_inputs)

    # Evaluate FP32 before BF16 so in-place casting preserves any FP32 checkpoint parameters.
    exact = evaluate(torch.float32)
    expected = evaluate(torch.bfloat16)
    return expected, exact


def _check(rows: torch.Tensor, expected: torch.Tensor, exact: torch.Tensor, modality: str) -> None:
    """Hold `rows` to Transformers' BF16 rows `expected` within twice the BF16-vs-FP32 spread."""
    rows_f64, expected_f64, exact_f64 = rows.double(), expected.double(), exact.double()
    assert rows_f64.shape == expected_f64.shape
    allowed = 2 * float((expected_f64 - exact_f64).norm() / expected_f64.norm())
    distance = float((rows_f64 - expected_f64).norm() / expected_f64.norm())
    cosine = torch.nn.functional.cosine_similarity
    cosines = cosine(rows_f64, expected_f64, dim=1)
    thresholds = 2 * cosine(expected_f64, exact_f64, dim=1) ** 2 - 1
    worst = int(cosines.argmin())
    print(
        f"{modality}: {len(rows_f64)} rows, relative L2 {distance:.3e} of {allowed:.3e},",
        f"worst row cosine {cosines[worst]:.7f} of {thresholds[worst]:.7f}",
    )
    assert distance <= allowed, f"relative L2 {distance:.3e} above {allowed:.3e}"
    below = (cosines < thresholds).nonzero().flatten().tolist()
    assert not below, f"rows {below} below their cosine thresholds"
