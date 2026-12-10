"""SGLang's parallel draft cache replaces accepted and rejected mask placeholders."""

from __future__ import annotations

import subprocess
import sys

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
        _ = subprocess.run(args, check=True, timeout=900, env=device.env())


def exercise_cache_transition(*, disjoint: bool = False) -> None:
    """Every draft call runs on NPU; committed target IDs force the cache transition."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.checkpoint import checkout
    from furiosa_opt_sglang.decoder import PES, Decoder, Location, chips
    from furiosa_opt_sglang.platform import DraftPlacement
    from furiosa_opt_sglang.speculative import Decoding, standalone
    from furiosa_opt_sglang.speculative.standalone import Draft

    target_directory = checkout(TARGET, INVENTORY.revisions[TARGET])
    target_config = AutoConfig.from_pretrained(target_directory)
    target_tokenizer = AutoTokenizer.from_pretrained(target_directory)
    placement = engine.Placement(chips(0, 1), PES)
    device = engine.Device(placement)
    target = Decoder.load(
        Location(target_directory, None),
        engine.LoadOptions(),
        device,
        target_config.vocab_size,
    )
    assert target.model is not None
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
            DraftPlacement(chips=tuple(chips(1, 1)), pes=(0, 8)) if disjoint else None
        ),
    )
    with (
        patch.object(standalone, "get_serving", return_value=serving),
        patch.object(standalone, "get_model", return_value=model_config),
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
    reference = AutoModelForCausalLM.from_pretrained(
        DRAFT, revision=INVENTORY.revisions[DRAFT], dtype=torch.float32
    ).eval()

    repeated = target_tokenizer.encode(
        "Repeat this exactly: the quick brown fox jumps over the lazy dog.\n",
        add_special_tokens=False,
    )
    prompts = (
        tuple(repeated),
        tuple((repeated * (rows // len(repeated) + 2))[: rows + 3]),
    )
    requests = (
        Decoding("short", prompts[0], 4, tuple(range(128))),
        Decoding("long", prompts[1], rows + 2, tuple(range(128, 256))),
    )

    def run_target_call() -> None:
        """Run a real target call while the disjoint draft worker has a submitted proposal."""
        assert target.model is not None
        cache = engine.decoder.Cache(target.cache_spec, 1)
        tokens = engine.HostTensor([13], dtype="int32").to_hbm(device)
        output = target.model.forward([engine.decoder.Request([[0]], 0, tokens)], cache)
        assert output.to_host().numpy().shape == (1,)

    def check(requests: tuple[Decoding, ...], proposals: tuple[tuple[int, ...], ...]) -> None:
        for request, tokens in zip(requests, proposals, strict=True):
            assert len(tokens) == request.drafts, (request.rid, tokens)
            inputs = [*request.tokens, *([mask] * (request.drafts - 1))]
            with torch.inference_mode():
                scores = reference(torch.tensor([inputs], dtype=torch.long)).logits[0]
            scores = scores[len(request.tokens) - 1 :]
            chosen = scores.gather(1, torch.tensor(tokens, dtype=torch.long)[:, None])[:, 0]
            ratios = (chosen - scores.max(dim=-1).values).exp()
            assert torch.isfinite(ratios).all() and (ratios >= 0.95).all(), (
                request.rid,
                tokens,
                ratios,
            )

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


if __name__ == "__main__":
    if sys.argv[1:] == ["--disjoint"]:
        exercise_cache_transition(disjoint=True)
    elif not sys.argv[1:]:
        exercise_cache_transition()
    else:
        raise SystemExit(f"unknown arguments: {sys.argv[1:]}")
