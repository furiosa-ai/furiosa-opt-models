"""SGLang's cache hooks copy the token rows it selects to and from the engine cache."""

import json
import subprocess
import sys
from pathlib import Path


def run_isolated(mode: str, checkpoint: str, timeout: int) -> None:
    """Run `mode` on `checkpoint` in an interpreter of its own, on a chip of its own."""
    # The child runs this file as a script, without the repository on its path.
    from tests.integrations.conftest import INVENTORY, Device

    command = [sys.executable, __file__, mode, checkpoint, INVENTORY.revisions[checkpoint]]
    with Device.open(1) as device:
        _ = subprocess.run(command, env=device.env(), check=True, timeout=timeout)


def test_offload_hooks_copy_cache_rows() -> None:
    """Offload copy hooks round-trip selected token rows through the engine cache."""
    run_isolated("copy", "Qwen/Qwen3-1.7B", timeout=180)


def test_copy_hooks_follow_the_engine_layout() -> None:
    """Moved blocks serve later tokens bit for bit as where the engine wrote them."""
    run_isolated("layout", "Qwen/Qwen3-0.6B", timeout=300)


def copy_blocks(checkpoint: str, revision: str) -> None:
    from collections.abc import Callable
    from typing import cast

    import huggingface_hub
    import torch
    from transformers import AutoConfig

    import furiosa_opt_models as engine
    from furiosa_opt_sglang.checkpoint import Location
    from furiosa_opt_sglang.decoder.cache import Cache, Pages
    from furiosa_opt_sglang.decoder.runner import Decoder

    download = cast("Callable[..., str]", huggingface_hub.snapshot_download)
    directory = download(checkpoint, revision=revision)
    config = AutoConfig.from_pretrained(directory)
    device = engine.Device(engine.Placement.visible([0], range(engine.Placement.PE_COUNT)))
    location = Location(directory, json.loads((Path(directory) / "config.json").read_bytes()))
    model = engine.CausalLM(location.open())
    decoder = Decoder.load(model, location, device, config.vocab_size, options={})
    heads, head = config.num_key_value_heads, config.head_dim
    block, layers = decoder.cache.block_size, len(decoder.cache.layers)
    pages = Pages.parse(decoder, heads, head)
    cache = Cache(device, pages, 4 * block)
    source = torch.tensor([block + 1, block + 3])
    target = torch.tensor([2 * block + 2, 2 * block + 5])
    expected = [
        [[torch.full((2, heads, head), layer + kind + 1, dtype=torch.bfloat16) for kind in (0, 1)]]
        for layer in range(layers)
    ]
    cache.load_cpu_copy(expected, source)
    cache.move_kv_cache(target, source)
    for layer, chunks in enumerate(cache.get_cpu_copy(target)):
        for got, want in zip(chunks[0], expected[layer][0], strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert cache.get_cpu_copy(torch.empty(0, dtype=torch.long))[0][0][0].numel() == 0


def follow_layout(checkpoint: str, revision: str) -> None:
    from collections.abc import Callable
    from typing import cast

    import huggingface_hub
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoTokenizer

    import furiosa_opt_models as engine
    from furiosa_opt_sglang.checkpoint import Location
    from furiosa_opt_sglang.decoder.cache import Cache, Pages
    from furiosa_opt_sglang.decoder.runner import Decoder

    download = cast("Callable[..., str]", huggingface_hub.snapshot_download)
    directory = download(checkpoint, revision=revision)
    config = AutoConfig.from_pretrained(directory)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    device = engine.Device(engine.Placement.visible([0], range(engine.Placement.PE_COUNT)))
    location = Location(directory, json.loads((Path(directory) / "config.json").read_bytes()))
    model = engine.Decoder(location.open(), architecture="Qwen3Model")
    decoder = Decoder.load(
        model, location, device, config.vocab_size, options={"architecture": "Qwen3Model"}
    )
    block, loaded = decoder.cache.block_size, decoder.active
    pages = Pages.parse(decoder, config.num_key_value_heads, config.head_dim)
    cache = Cache(device, pages, 9 * block)
    storage = cache.storage
    assert storage is not None
    text = "The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is"
    prompt = tokenizer(text).input_ids
    other = tokenizer("Water boils at one hundred degrees. " * 4).input_ids
    assert block < len(prompt) < len(other) and len(prompt) % block
    source, target = [1, 2, 3, 4], [5, 6, 7, 8]

    def call(
        blocks: list[int], past: int, ids: list[int], keep: engine.decoder.Keep
    ) -> torch.Tensor:
        tokens = engine.Tensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_device(device)
        table = engine.decoder.cache.Table.Paged(blocks)
        sequence = engine.decoder.Sequence(len(ids), past, [table], keep=keep)
        metadata = loaded.metadata([sequence], [storage]).to_device(device)
        output = loaded.forward(device, engine.decoder.Input.ids(tokens), metadata, [storage])
        return torch.as_tensor(output.to_host(device).numpy())

    def prefill(blocks: list[int], ids: list[int]) -> None:
        for start in range(0, len(ids), decoder.rows):
            rows = ids[start : start + decoder.rows]
            _ = call(blocks, start, rows, engine.decoder.Keep.Nothing())

    def extend(blocks: list[int]) -> torch.Tensor:
        positions = enumerate(other[:8], start=len(prompt))
        return torch.cat([call(blocks, p, [t], engine.decoder.Keep.Last()) for p, t in positions])

    def slots(blocks: list[int]) -> torch.Tensor:
        return torch.tensor([blocks[p // block] * block + p % block for p in range(len(prompt))])

    prefill(target, other)
    prefill(source, prompt)
    cache.move_kv_cache(slots(target), slots(source))
    assert torch.equal(extend(target), extend(source))


if __name__ == "__main__":
    {"copy": copy_blocks, "layout": follow_layout}[sys.argv[1]](*sys.argv[2:])
