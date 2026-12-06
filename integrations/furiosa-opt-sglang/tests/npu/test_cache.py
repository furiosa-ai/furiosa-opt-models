"""SGLang's cache hooks copy the token rows it selects to and from the engine cache."""

import os
import subprocess
import sys


def _run_isolated(mode: str, timeout: int) -> None:
    from integrations.conftest import open_chips, visible_chips

    with open_chips(1) as held:
        env = os.environ | {"FURIOSA_VISIBLE_CHIPS": visible_chips(held)}
        _ = subprocess.run([sys.executable, __file__, mode], env=env, check=True, timeout=timeout)


def test_offload_hooks_copy_cache_rows() -> None:
    """Offload copy hooks round-trip selected token rows through the engine cache."""
    _run_isolated("copy", timeout=180)


def test_copy_hooks_follow_the_engine_layout() -> None:
    """Moved blocks serve later tokens bit for bit as where the engine wrote them."""
    _run_isolated("layout", timeout=300)


def copy_blocks() -> None:
    from collections.abc import Callable
    from typing import cast

    import huggingface_hub
    import torch
    from test_server import revision_of
    from transformers import AutoConfig

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.cache import Cache, Pages
    from furiosa_opt_sglang.decoder import PES, Decoder, Location

    download = cast("Callable[..., str]", huggingface_hub.snapshot_download)
    directory = download("Qwen/Qwen3-1.7B", revision=revision_of("Qwen/Qwen3-1.7B"))
    config = AutoConfig.from_pretrained(directory)
    device = engine.Device(engine.Placement.visible([0], PES))
    decoder = Decoder.load(
        Location(directory, None), engine.LoadOptions(), device, config.vocab_size
    )
    assert decoder.model is not None
    heads, head = config.num_key_value_heads, config.head_dim
    block, layers = decoder.pool.block, len(decoder.layers)
    cache = Cache(decoder.model.cache, Pages.parse(decoder, heads, head), 4 * block)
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


def follow_layout() -> None:
    from collections.abc import Callable
    from typing import cast

    import huggingface_hub
    import numpy as np
    import torch
    from test_server import revision_of
    from transformers import AutoConfig, AutoTokenizer

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.cache import Cache, Pages
    from furiosa_opt_sglang.decoder import PES, Decoder, Location

    download = cast("Callable[..., str]", huggingface_hub.snapshot_download)
    directory = download("Qwen/Qwen3-0.6B", revision=revision_of("Qwen/Qwen3-0.6B"))
    config = AutoConfig.from_pretrained(directory)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    device = engine.Device(engine.Placement.visible([0], PES))
    options = engine.LoadOptions().architecture("Qwen3Model")
    decoder = Decoder.load(Location(directory, None), options, device, config.vocab_size)
    block, model = decoder.pool.block, decoder.model
    assert model is not None
    pages = Pages.parse(decoder, config.num_key_value_heads, config.head_dim)
    cache = Cache(model.cache, pages, 9 * block)
    storage = cache.storage
    assert storage is not None
    text = "The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is"
    prompt = tokenizer(text).input_ids
    other = tokenizer("Water boils at one hundred degrees. " * 4).input_ids
    assert block < len(prompt) < len(other) and len(prompt) % block
    source, target = [1, 2, 3, 4], [5, 6, 7, 8]

    def call(
        blocks: list[int], cached: int, ids: list[int], keep: engine.decoder.Keep
    ) -> torch.Tensor:
        tokens = engine.HostTensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_hbm(device)
        request = engine.decoder.Request([blocks], cached, tokens, keep)
        return torch.as_tensor(model.forward([request], storage).to_host().numpy())

    def prefill(blocks: list[int], ids: list[int]) -> None:
        for start in range(0, len(ids), decoder.rows):
            _ = call(blocks, start, ids[start : start + decoder.rows], engine.decoder.Keep.NONE)

    def extend(blocks: list[int]) -> torch.Tensor:
        positions = enumerate(other[:8], start=len(prompt))
        return torch.cat([call(blocks, p, [t], engine.decoder.Keep.LAST) for p, t in positions])

    def slots(blocks: list[int]) -> torch.Tensor:
        return torch.tensor([blocks[p // block] * block + p % block for p in range(len(prompt))])

    prefill(target, other)
    prefill(source, prompt)
    cache.move_kv_cache(slots(target), slots(source))
    assert torch.equal(extend(target), extend(source))


if __name__ == "__main__":
    {"copy": copy_blocks, "layout": follow_layout}[sys.argv[1]]()
