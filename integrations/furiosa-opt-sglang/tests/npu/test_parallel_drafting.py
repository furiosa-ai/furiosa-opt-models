"""SGLang's parallel draft cache replaces accepted and rejected mask placeholders."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from integrations.conftest import INVENTORY, Device

from furiosa_opt_engine.speculative import DraftRequest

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

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.checkpoint import checkout
    from furiosa_opt_sglang.decoder import PES, Decoder, Location
    from furiosa_opt_sglang.platform import DraftPlacement
    from furiosa_opt_sglang.speculative import Decoding, standalone
    from furiosa_opt_sglang.speculative.standalone import Draft

    target_directory = checkout(TARGET, INVENTORY.revisions[TARGET])
    target_config = AutoConfig.from_pretrained(target_directory)
    target_tokenizer = AutoTokenizer.from_pretrained(target_directory)
    device = engine.Device(engine.Placement.visible([0], PES))
    target_location = Location(target_directory, None)
    target = Decoder.load(
        engine.Decoder(target_location.mapped()),
        target_location,
        device,
        target_config.vocab_size,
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
        draft_placement=(
            DraftPlacement(chips=tuple(engine.Placement.visible([1], PES).chips), pes=(0, 8))
            if disjoint
            else None
        ),
    )
    with (
        patch.object(standalone, "get_serving", return_value=serving),
        patch.object(standalone, "get_model", return_value=model_config),
        patch.object(
            standalone,
            "get_exec",
            return_value=SimpleNamespace(
                deterministic=SimpleNamespace(enable_deterministic_inference=True)
            ),
        ),
        patch.object(
            standalone,
            "get_tokenizer",
            side_effect=lambda name, **_kwargs: AutoTokenizer.from_pretrained(
                name, revision=INVENTORY.revisions.get(name)
            ),
        ),
    ):
        draft = Draft(options, target, context=2048)
    mask = draft._mask
    assert mask is not None
    draft.allocate(256)
    rows = draft._decoder.rows

    repeated = target_tokenizer.encode(
        "Repeat this exactly: the quick brown fox jumps over the lazy dog.\n",
        add_special_tokens=False,
    )
    prompts = (
        tuple(repeated),
        tuple((repeated * (rows // len(repeated) + 2))[: rows + 3]),
    )
    # The long request's drafts are the most whose two steps fit its blocks, accepting every draft.
    slots = 128 * draft._decoder.pool.block
    requests = (
        Decoding("short", prompts[0], 4, tuple(range(128))),
        Decoding("long", prompts[1], (slots - len(prompts[1])) // 2, tuple(range(128, 256))),
    )

    checked: list[tuple[Decoding, tuple[int, ...]]] = []

    def run_target_call() -> None:
        """Run a real target call while the disjoint draft worker has a submitted proposal."""
        assert target.weights is not None
        cache = engine.decoder.Cache(target.model.cache, device, 1)
        tokens = engine.HostTensor([13], dtype="int32").to_hbm(device)
        output = target.model.forward(
            target.weights, cache, [engine.decoder.Request([[0]], 0, tokens)]
        )
        assert output.to_host().numpy().shape == (1,)

    def check(requests: tuple[Decoding, ...], proposals: tuple[tuple[int, ...], ...]) -> None:
        for request, tokens in zip(requests, proposals, strict=True):
            assert len(tokens) == request.drafts, (request.rid, tokens)
            checked.append((request, tokens))

    proposals = draft.propose(requests)
    check(requests, proposals)

    # The short request accepts its first draft and rejects its second; the long one accepts all.
    committed = (
        (proposals[0][0], (proposals[0][1] + 1) % draft._decoder.vocabulary),
        (*proposals[1], 13),
    )
    next_requests = tuple(
        Decoding(request.rid, (*request.tokens, *added), request.drafts, request.blocks)
        for request, added in zip(requests, committed, strict=True)
    )
    if disjoint:
        draft.prefetch(
            tuple(
                DraftRequest(
                    request.rid,
                    request.tokens,
                    len(request.tokens) - 1,
                    (request.blocks,),
                    request.drafts,
                ).with_accepted(added)
                for request, added in zip(requests, committed, strict=True)
            )
        )
        run_target_call()
    requests = next_requests
    check(requests, draft.propose(requests))

    # A request ID can return with different blocks; forget must force a full cache rebuild.
    short = Decoding("short", (*requests[0].tokens, 23), requests[0].drafts, requests[1].blocks)
    draft.forget({short.rid})
    check((short,), draft.propose((short,)))

    # Reset before a reused ID changes both tokens and block tables.
    reset = Decoding("short", (17, 19, 23), short.drafts, requests[0].blocks)
    draft.reset()
    check((reset,), draft.propose((reset,)))

    # Near a request's last block, the shared session clips drafts to the slots that remain.
    block_capacity = 2 * draft._decoder.pool.block
    edge_tokens = tuple((repeated * (block_capacity // len(repeated) + 1))[: block_capacity - 1])
    edge_blocks = tuple(range(2))
    edge = Decoding("edge", edge_tokens, 3, edge_blocks)
    proposals = draft.propose((edge,))
    assert len(proposals[0]) == 2, proposals
    check((Decoding(edge.rid, edge.tokens, 2, edge.blocks),), proposals)

    draft.reset()
    full = Decoding("full", (*edge_tokens, repeated[0]), 3, edge_blocks)
    proposals = draft.propose((full,))
    assert len(proposals[0]) == 1, proposals
    check((Decoding(full.rid, full.tokens, 1, full.blocks),), proposals)

    # Prefix caching gives two cold requests the same block for a shared prefix.
    draft.reset()
    block = draft._decoder.pool.block
    prefix = tuple((repeated * (block // len(repeated) + 1))[:block])
    shared = (
        Decoding("first", (*prefix, *repeated[:3]), 4, (2, 3)),
        Decoding("second", (*prefix, *repeated[3:6]), 4, (2, 4)),
    )
    check(shared, draft.propose(shared))

    for request, tokens in checked:
        draft.reset()
        assert draft.propose((request,)) == (tokens,), (request.rid, tokens)


if __name__ == "__main__":
    if sys.argv[1:] == ["--disjoint"]:
        exercise_cache_transition(disjoint=True)
    elif not sys.argv[1:]:
        exercise_cache_transition()
    else:
        raise SystemExit(f"unknown arguments: {sys.argv[1:]}")
