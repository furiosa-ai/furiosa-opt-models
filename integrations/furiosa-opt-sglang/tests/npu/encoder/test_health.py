"""SGLang's encoder-only service answers its media health check."""

from __future__ import annotations

import pytest
from serving import Chips
from tests.integrations.inventory import INVENTORY

ENCODERS = [
    pytest.param(
        {
            "id": "unsloth/gemma-4-12b-it-NVFP4",
            "revision": INVENTORY.revisions["unsloth/gemma-4-12b-it-NVFP4"],
            "task": "encoder",
            "flags": ["--encoder-only"],
        },
        id="gemma4",
    )
]


@pytest.mark.feature(name="Disaggregated encoder and encoder caches")
@pytest.mark.parametrize("row", ENCODERS)
def test_encoder_only_server_passes_media_health_check(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips, row: dict[str, object]
) -> None:
    """SGLang loads each registered engine media producer through its encoder-only service."""
    with chips.serve(tmp_path_factory, row):
        pass
