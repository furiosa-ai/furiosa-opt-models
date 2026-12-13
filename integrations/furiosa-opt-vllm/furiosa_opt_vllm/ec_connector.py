"""Load Gemma 4's example encoder cache as host rows for the engine decoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import safetensors.torch
from vllm.distributed.ec_transfer import ec_transfer_state, get_ec_transfer
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorMetadata
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnector,
    ECExampleConnectorMetadata,
)
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from furiosa_opt_vllm.admission import gemma4_ec_consumer

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig


class FuriosaECExampleConnector(ECExampleConnector):
    """Load consumer rows on CPU while retaining vLLM's connector storage contract."""

    def start_load_caches(self, encoder_cache: dict[str, torch.Tensor], **kwargs: Any) -> None:
        """Load rows needed by this step; the Gemma decoder uploads scheduled slices to HBM."""
        metadata: ECConnectorMetadata = self._get_connector_metadata()
        if metadata is None:
            return
        assert isinstance(metadata, ECExampleConnectorMetadata)
        assert encoder_cache is not None
        for mm_data in metadata.mm_datas:
            if mm_data.mm_hash in encoder_cache:
                continue
            filename = self._generate_filename_debug(mm_data.mm_hash)
            with gpu_sync_allowed():
                rows = safetensors.torch.load_file(filename, device="cpu")["ec_cache"]
            encoder_cache[mm_data.mm_hash] = rows


def install_gemma4_consumer_connector(config: VllmConfig) -> None:
    """Use the host loader only for admitted Gemma 4 decoder consumers."""
    if not gemma4_ec_consumer(config):
        return
    connector = get_ec_transfer()
    if not isinstance(connector, ECExampleConnector):
        raise RuntimeError("Gemma 4 EC consumer did not initialize ECExampleConnector")
    ec_transfer_state._EC_CONNECTOR_AGENT = FuriosaECExampleConnector(config, connector.role)
