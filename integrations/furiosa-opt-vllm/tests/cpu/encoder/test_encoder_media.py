"""What vLLM asks of a loaded media encoder besides its steps: its output width at startup, and the
reset of its cached rows."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast, final

import pytest
import torch
from tests.integrations.inventory import INVENTORY
from transformers import AutoConfig
from typing_extensions import override
from vllm.config import ECTransferConfig, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.worker.cpu.ec_connector import ECConnector

import furiosa_opt_models as engine
from furiosa_opt_vllm.encoder.runner import Encoder
from furiosa_opt_vllm.worker import Worker


def media(*, vision: int | None = None, audio: int | None = None) -> Encoder:
    """Encoders of the given output widths, which no call can run."""

    def tower(width: int | None) -> object:
        return None if width is None else SimpleNamespace(spec=SimpleNamespace(output=width))

    encoder = Encoder(cast("VllmConfig", cast("object", None)))
    encoder.vision = cast("engine.Vision[engine.device.Dram] | None", tower(vision))
    encoder.audio = cast("engine.Audio[engine.device.Dram] | None", tower(audio))
    return encoder


@pytest.mark.parametrize(
    ("fields", "width"),
    [
        (("pixel_values", "pixel_position_ids"), 16),
        (("pixel_values_videos", "pixel_position_ids_videos"), 16),
        (("input_features_padded", "input_features_mask"), 24),
    ],
    ids=["image", "video", "audio"],
)
def test_reports_output_width(fields: tuple[str, ...], width: int) -> None:
    """vLLM reads the last dimension of a dummy item's rows as its modality's output width."""
    inputs = {name: torch.zeros(1) for name in fields}
    (rows,) = media(vision=16, audio=24).get_model().embed_multimodal(**inputs)
    assert rows.shape[-1] == width


def test_refuses_width_of_missing_encoder() -> None:
    """A modality the checkpoint has no encoder for has no output width."""
    with pytest.raises(NotImplementedError, match="input_features_padded"):
        _ = media(vision=16).embed_multimodal(input_features_padded=torch.zeros(1))


@final
class Counting(ECConnector):
    def __init__(self) -> None:
        self.resets = 0

    @override
    def reset(self) -> None:
        self.resets += 1


@pytest.mark.usefixtures("platform_env")
def test_resets_rows_and_connector(served: Path) -> None:
    """`reset_encoder_cache` drops the host rows and what the connector knows of them."""
    config = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True
    ).create_engine_config()
    worker, encoder, connector = Worker(config, 0, 0, ""), Encoder(config), Counting()
    encoder.transfers["hash"], encoder.connector = torch.zeros(1), connector
    worker.runner = encoder

    worker.reset_encoder_cache()

    assert encoder.transfers == {}
    assert connector.resets == 1


@pytest.mark.usefixtures("platform_env")
def test_normalizes_pixels_on_host(tmp_path: Path) -> None:
    """The engine's encoders take pixels the processor normalized, so vLLM leaves none to the
    device."""
    AutoConfig.from_pretrained(
        "unsloth/gemma-4-12b-it-NVFP4",
        revision=INVENTORY.revisions["unsloth/gemma-4-12b-it-NVFP4"],
    ).save_pretrained(tmp_path)
    producer = ECTransferConfig(ec_connector="ECExampleConnector", ec_role="ec_producer")
    config = EngineArgs(
        model=str(tmp_path), skip_tokenizer_init=True, ec_transfer_config=producer
    ).create_engine_config()
    settings = config.model_config.multimodal_config
    assert settings is not None and settings.mm_device_do_normalize is False
