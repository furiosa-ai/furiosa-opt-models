"""The Gemma 4 EC consumer loads connector rows on the host for engine upload."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
import torch
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer import ec_transfer_state
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnector,
    ECExampleConnectorMetadata,
    MMMeta,
)

from furiosa_opt_vllm.admission import gemma4_ec_consumer
from furiosa_opt_vllm.ec_connector import (
    FuriosaECExampleConnector,
    install_gemma4_consumer_connector,
)


def connector_config(
    path: Path,
    role: Literal["ec_producer", "ec_consumer"],
    *,
    model_type: str = "gemma4_unified",
    encoder_only: bool = False,
) -> SimpleNamespace:
    """Build the connector config used by the worker-level contract tests."""
    return SimpleNamespace(
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role=role,
            ec_connector_extra_config={"shared_storage_path": str(path)},
        ),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
        is_mm_encoder_only=encoder_only,
    )


def test_consumer_connector_installs_only_for_gemma4_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the admitted full Gemma 4 decoder gets the host-loading connector."""
    config = connector_config(tmp_path, "ec_consumer")
    original = ECExampleConnector(config, ECConnectorRole.WORKER)
    monkeypatch.setattr(ec_transfer_state, "_EC_CONNECTOR_AGENT", original)

    assert gemma4_ec_consumer(config)
    install_gemma4_consumer_connector(config)
    installed = ec_transfer_state.get_ec_transfer()
    assert isinstance(installed, FuriosaECExampleConnector)
    assert installed.role is original.role

    non_gemma = connector_config(tmp_path, "ec_consumer", model_type="qwen3")
    monkeypatch.setattr(ec_transfer_state, "_EC_CONNECTOR_AGENT", original)
    assert not gemma4_ec_consumer(non_gemma)
    install_gemma4_consumer_connector(non_gemma)
    assert ec_transfer_state.get_ec_transfer() is original

    producer = connector_config(tmp_path, "ec_producer", encoder_only=True)
    assert not gemma4_ec_consumer(producer)


def test_consumer_loads_safetensors_rows_onto_cpu(tmp_path: Path) -> None:
    """Cached BF16 rows stay on host until the Gemma adapter uploads scheduled slices."""
    values = torch.arange(24, dtype=torch.bfloat16).reshape(3, 8)
    producer_config = connector_config(tmp_path, "ec_producer", encoder_only=True)
    producer = ECExampleConnector(producer_config, ECConnectorRole.WORKER)
    producer.save_caches({"media-hash": values}, "media-hash")

    consumer_config = connector_config(tmp_path, "ec_consumer")
    consumer = FuriosaECExampleConnector(consumer_config, ECConnectorRole.WORKER)
    metadata = ECExampleConnectorMetadata()
    metadata.add_mm_data(MMMeta.make_meta("media-hash", len(values)))
    consumer.bind_connector_metadata(metadata)
    encoder_cache: dict[str, torch.Tensor] = {}

    consumer.start_load_caches(encoder_cache)

    assert set(encoder_cache) == {"media-hash"}
    rows = encoder_cache["media-hash"]
    assert rows.device.type == "cpu"
    assert rows.dtype == torch.bfloat16
    assert torch.equal(rows, values)
