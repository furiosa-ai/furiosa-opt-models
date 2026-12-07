"""The engine refuses rotary scaling that it does not compute before reading weights."""

from pathlib import Path

import pytest
from transformers import AutoConfig

import furiosa_opt_engine as engine


@pytest.mark.feature("Context extension past the trained length")
def test_refuses_dynamic_rope_extension(tmp_path: Path) -> None:
    config = AutoConfig.from_pretrained("Qwen/Qwen3-0.6B").to_dict()
    config["rope_parameters"] = {"rope_type": "dynamic", "factor": 2.0, "rope_theta": 1000000.0}
    with pytest.raises(ValueError, match=r'rope_type "dynamic"'):
        engine.DecoderLoadOptions().parse(engine.Checkpoint(tmp_path, config=config))
