"""SGLang's parallel draft cache replaces accepted and rejected mask placeholders."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.integrations.conftest import INVENTORY, Device

TARGET = "Qwen/Qwen3-1.7B"
DRAFT = "amd/PARD-Qwen3-0.6B"


@pytest.mark.feature("Speculative decoding (EAGLE, MTP, Medusa, MLP, parallel drafting)")
@pytest.mark.parametrize("disjoint", [False, True], ids=["colocated", "separate-draft-chip"])
def test_replaces_mask_rows_after_acceptance_and_rejection(disjoint: bool) -> None:
    """Replay accepted and rejected drafts on NPU, including on a separate draft chip."""
    chip_count = 2 if disjoint else 1
    if len(Device.installed()) < chip_count:
        pytest.skip(f"draft placement needs {chip_count} installed NPU chips")
    with Device.open(chip_count) as device:
        args = [sys.executable, __file__]
        if disjoint:
            args.append("--disjoint")
        root = str(Path(__file__).resolve().parents[4])
        paths = os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH"))))
        env = device.env() | {"PYTHONPATH": paths}
        _ = subprocess.run(args, check=True, timeout=900, env=env)


def exercise_cache_transition(*, disjoint: bool = False) -> None:
    """Every draft call runs on NPU; committed target IDs force the cache transition. The draft
    loads batch invariant, so each request drafts alone from an empty cache what it drafted after
    each transition."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import sglang  # noqa: F401
    from transformers import AutoConfig, AutoTokenizer

    import furiosa_opt_models as engine
    from furiosa_opt_sglang.checkpoint import Location, checkout
    from furiosa_opt_sglang.decoder.config import DRAFT_PLACEMENT_ENV, DraftPlacement
    from furiosa_opt_sglang.decoder.runner import Decoder
    from furiosa_opt_sglang.decoder.speculative import Decoding
    from furiosa_opt_sglang.decoder.speculative import drafter as drafting
    from furiosa_opt_sglang.decoder.speculative.drafter import Drafter

    target_directory = checkout(TARGET, INVENTORY.revisions[TARGET])
    target_config = AutoConfig.from_pretrained(target_directory)
    target_tokenizer = AutoTokenizer.from_pretrained(target_directory)
    device = engine.Device(engine.Placement.visible([0], range(engine.Placement.PE_COUNT)))
    target_location = Location(
        target_directory, json.loads((Path(target_directory) / "config.json").read_bytes())
    )
    target = Decoder.load(
        engine.CausalLM(target_location.open()),
        target_location,
        device,
        target_config.vocab_size,
        options={},
    )
    serving = SimpleNamespace(
        tokenizer_mode="auto",
        tokenizer_path=target_directory,
        tokenizer_backend="auto",
    )
    model_config = SimpleNamespace(
        trust_remote_code=False, revision=INVENTORY.revisions[TARGET], kv_cache_dtype="auto"
    )
    options = SimpleNamespace(
        speculative_draft_model_path=DRAFT,
        speculative_draft_model_revision=INVENTORY.revisions[DRAFT],
        speculative_draft_kv_cache_dtype=None,
    )
    if disjoint:
        placement = engine.Placement.visible([1], range(engine.Placement.PE_COUNT))
        requested = DraftPlacement(chips=tuple(placement.chips), pes=(0, 8))
        os.environ[DRAFT_PLACEMENT_ENV] = requested.model_dump_json()
    with (
        patch.object(drafting, "get_serving", return_value=serving),
        patch.object(drafting, "get_model", return_value=model_config),
        patch.object(
            drafting,
            "get_exec",
            return_value=SimpleNamespace(
                deterministic=SimpleNamespace(enable_deterministic_inference=True)
            ),
        ),
        patch.object(
            drafting,
            "get_tokenizer",
            side_effect=lambda name, **_kwargs: AutoTokenizer.from_pretrained(
                name, revision=INVENTORY.revisions.get(name)
            ),
        ),
    ):
        drafter = Drafter.load(options, target, context=2048)
    assert drafter.mask is not None
    drafter.allocate(256)
    rows = drafter.decoder.rows

    repeated = target_tokenizer.encode(
        "Repeat this exactly: the quick brown fox jumps over the lazy dog.\n",
        add_special_tokens=False,
    )
    prompts = (
        tuple(repeated),
        tuple((repeated * (rows // len(repeated) + 2))[: rows + 3]),
    )
    # The long request's drafts are the most whose two steps fit its blocks, accepting every draft.
    slots = 128 * drafter.decoder.cache.block_size
    requests = (
        Decoding("short", prompts[0], 4, tuple(range(128))),
        Decoding("long", prompts[1], (slots - len(prompts[1])) // 2, tuple(range(128, 256))),
    )

    checked: list[tuple[Decoding, list[int]]] = []

    def check(requests: tuple[Decoding, ...], proposals: list[list[int]]) -> None:
        for request, tokens in zip(requests, proposals, strict=True):
            assert len(tokens) == request.drafts, (request.rid, tokens)
            checked.append((request, tokens))

    proposals = drafter.propose(requests)
    check(requests, proposals)

    # The short request accepts its first draft and rejects its second; the long one accepts all.
    committed = (
        (proposals[0][0], (proposals[0][1] + 1) % drafter.decoder.vocabulary),
        (*proposals[1], 13),
    )
    requests = tuple(
        Decoding(request.rid, (*request.tokens, *added), request.drafts, request.blocks)
        for request, added in zip(requests, committed, strict=True)
    )
    check(requests, drafter.propose(requests))

    # A request ID can return with different blocks; forget must force a full cache rebuild.
    short = Decoding("short", (*requests[0].tokens, 23), requests[0].drafts, requests[1].blocks)
    drafter.forget({short.rid})
    check((short,), drafter.propose((short,)))

    # Reset before a reused ID changes both tokens and block tables.
    reset = Decoding("short", (17, 19, 23), short.drafts, requests[0].blocks)
    drafter.reset()
    check((reset,), drafter.propose((reset,)))

    # Near a request's last block, the shared session clips drafts to the slots that remain.
    block_capacity = 2 * drafter.decoder.cache.block_size
    edge_tokens = tuple((repeated * (block_capacity // len(repeated) + 1))[: block_capacity - 1])
    edge_blocks = tuple(range(2))
    edge = Decoding("edge", edge_tokens, 3, edge_blocks)
    proposals = drafter.propose((edge,))
    assert len(proposals[0]) == 2, proposals
    check((Decoding(edge.rid, edge.tokens, 2, edge.blocks),), proposals)

    drafter.reset()
    full = Decoding("full", (*edge_tokens, repeated[0]), 3, edge_blocks)
    proposals = drafter.propose((full,))
    assert len(proposals[0]) == 1, proposals
    check((Decoding(full.rid, full.tokens, 1, full.blocks),), proposals)

    # Prefix caching gives two cold requests the same block for a shared prefix.
    drafter.reset()
    block = drafter.decoder.cache.block_size
    prefix = tuple((repeated * (block // len(repeated) + 1))[:block])
    shared = (
        Decoding("first", (*prefix, *repeated[:3]), 4, (2, 3)),
        Decoding("second", (*prefix, *repeated[3:6]), 4, (2, 4)),
    )
    check(shared, drafter.propose(shared))

    for request, tokens in checked:
        drafter.reset()
        assert drafter.propose((request,)) == [tokens], (request.rid, tokens)


if __name__ == "__main__":
    if sys.argv[1:] == ["--disjoint"]:
        exercise_cache_transition(disjoint=True)
    elif not sys.argv[1:]:
        exercise_cache_transition()
    else:
        raise SystemExit(f"unknown arguments: {sys.argv[1:]}")
