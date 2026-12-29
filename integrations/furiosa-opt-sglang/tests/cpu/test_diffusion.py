"""SGLang Diffusion routes MiniMax H3 to the plugin, which refuses what the engine cannot run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from integrations.conftest import Inventory
from integrations.h3 import t2va_request
from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
from sglang.multimodal_gen.runtime.server_args import ServerArgs

import furiosa_opt_sglang.diffusion  # noqa: F401
from furiosa_opt_sglang.diffusion.config import normalize_and_validate_options, video_processor
from furiosa_opt_sglang.diffusion.pipeline import admit

MODEL = "MiniMaxAI/MiniMax-H3"


@pytest.fixture(autouse=True)
def host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs SGLang's control worker on the CPU, as serving with the plugin does."""
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")


def arguments(**options: object) -> ServerArgs:
    return ServerArgs.from_kwargs(
        **{"model_path": MODEL, "num_gpus": 1, "batching_max_size": 1} | options
    )


@pytest.mark.parametrize("nested", [False, True], ids=["partition", "repository"])
def test_registers_local_checkpoints(tmp_path: Path, nested: bool) -> None:
    """SGLang finds the plugin's pipeline for the hub IDs, a partition and a whole repository."""
    components = {
        "text_encoder": ["transformers", "MiniMaxH3Qwen3VLHFEncoder"],
        "tokenizer": ["transformers", "Qwen2TokenizerFast"],
        "video_vae": ["diffusers", "MiniMaxH3VideoVAE"],
        "audio_vae": ["diffusers", "MiniMaxH3AudioVAE"],
        "transformer": ["diffusers", "MiniMaxH3DiTModel"],
        "processor": ["transformers", "Qwen3VLProcessor"],
    }
    partition = tmp_path / "MiniMax-H3" / "FL2VA"
    for component in components:
        (partition / component).mkdir(parents=True)
    release = {
        "schema_version": 1,
        "partition": "fl2va",
        "tasks": ["t2va", "fl2va"],
        "task_aliases": {},
        "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
    }
    index = {
        "_class_name": "MiniMaxH3Pipeline",
        "_diffusers_version": "0.32.2",
        "_minimax_h3": release,
        **components,
    }
    _ = (partition / "model_index.json").write_text(json.dumps(index))
    modular = {"_class_name": "MiniMaxH3ModularPipeline", "_diffusers_version": "0.36.0.dev0"}
    _ = (partition.parent / "model_index.json").write_text(json.dumps(modular))
    script = """
import sys
from sglang.multimodal_gen.registry import get_model_info
for path in sys.argv[1:]:
    info = get_model_info(path, backend="sglang")
    print(info.pipeline_cls.__name__, info.pipeline_config_cls.__name__)
"""
    paths = [MODEL, "MiniMax/MiniMax-H3", str(partition.parent if nested else partition)]
    result = subprocess.run(
        [sys.executable, "-c", script, *paths],
        capture_output=True,
        text=True,
        env=os.environ | {"SGLANG_EXTERNAL_MODEL_PACKAGE": "furiosa_opt_sglang.diffusion"},
    )
    assert result.returncode == 0, result.stderr
    found = result.stdout.splitlines()[-len(paths) :]
    assert found == ["FuriosaMiniMaxH3Pipeline FuriosaMiniMaxH3PipelineConfig"] * len(paths)


def test_pins_the_served_revision() -> None:
    options = arguments(component_attention_backends="transformer=fa")
    normalize_and_validate_options(options)
    assert options.revision == Inventory.load().revisions[MODEL]


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"tp_size": 2}, "one SGLang control worker"),
        ({"batching_max_size": 2}, "one active request"),
        ({"regional_compile": True}, "compilation"),
        ({"model_variant": "fl2va"}, "omit redundant selectors: model_variant"),
        ({"model_subfolder": "FL2VA"}, "omit redundant selectors: model_subfolder"),
        ({"revision": "main"}, "requires revision"),
        ({"quantization": "int8"}, "weight overrides: quantization"),
        ({"transformer_weights_path": "/override"}, "weight overrides: transformer_weights_path"),
        (
            {"component_weights_paths": {"transformer": "/override"}},
            "weight overrides: component_weights_paths.transformer",
        ),
        ({"lora_path": "/adapter"}, "LoRA"),
        ({"minimax_h3_adaln_online": True}, "built-in AdaLN"),
        ({"text_encoder_cpu_offload": True}, "component offloading"),
        ({"attention_backend": "torch_sdpa"}, "'--attention-backend': 'torch_sdpa'"),
        (
            {"component_attention_backends": "transformer=torch_sdpa"},
            "'transformer': 'torch_sdpa'",
        ),
    ],
    ids=lambda value: next(iter(value)) if isinstance(value, dict) else "",
)
def test_refuses_options(options: dict[str, object], reason: str) -> None:
    """Startup refuses an option the engine's pipeline would ignore, by name."""
    with pytest.raises((NotImplementedError, ValueError), match=reason):
        normalize_and_validate_options(arguments(**options))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"num_outputs_per_prompt": 2}, "one output per prompt"),
        ({"quality": "high"}, "quality='high'"),
        ({"enable_cache_dit": True}, "Cache-DiT or Spectrum"),
        (
            {"target": {"short_edge": 768, "aspect_ratio": "1:1", "duration_seconds": 5.0}},
            r"1344x768, 124 frames at 24 FPS; got .*\(768, 768, 124, 24\)",
        ),
        (
            {"target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 6.0}},
            r"1344x768, 124 frames at 24 FPS; got .*\(1344, 768, 158, 24\)",
        ),
        (
            {
                "task": "fl2va",
                "conditions": [
                    {"type": "image", "role": "keyframe", "uri": "/first.png", "frame_index": 0}
                ],
            },
            "only task=t2va; got 'fl2va'",
        ),
    ],
    ids=["outputs", "quality", "cache-dit", "shape", "duration", "task"],
)
def test_refuses_requests(change: dict[str, Any], reason: str) -> None:
    """A request the engine compiled no call for is refused before its prompt is encoded."""
    request = MiniMaxH3SamplingParams(**(t2va_request() | change))
    with pytest.raises((NotImplementedError, ValueError), match=reason):
        admit(prepare_request(arguments(), request))


def test_admits_the_served_request() -> None:
    admit(prepare_request(arguments(), MiniMaxH3SamplingParams(**t2va_request())))


def test_postprocesses_as_the_checkpoint_declares() -> None:
    """Decoded frames are cropped and denormalized by the checkpoint's own fields."""
    processor = video_processor(
        arguments(), {"crop_mode": "center", "pixel_norm_type": "simple", "use_3d_conv": True}
    )
    assert (processor.crop_mode, processor.use_3d_conv) == ("center", True)
    frame = torch.zeros((3, 1, 1))
    assert processor.transform(frame).flatten().tolist() == [-1.0, -1.0, -1.0]
