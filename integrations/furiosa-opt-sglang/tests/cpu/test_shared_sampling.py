from collections import deque
from types import SimpleNamespace

import pytest
import torch

import furiosa_opt_engine as engine
from furiosa_opt_sglang import generation


def test_logits_step_retains_its_sampled_token_before_overlap_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next overlap step can feed the selected token before result processing."""
    submission, device, token_buffer = object(), object(), object()
    core = SimpleNamespace(
        model=SimpleNamespace(output=engine.decoder.Output.LOGITS), vocabulary=3, device=device
    )
    model = SimpleNamespace(core=core)
    runner = SimpleNamespace(issued=deque(), selected={}, model=SimpleNamespace(loaded=model))
    request = SimpleNamespace(rid="request")
    batch = SimpleNamespace(
        reqs=[request],
        has_grammar=False,
        req_pool_indices=torch.tensor([2]),
        decoding_reqs=None,
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        sampling_info=SimpleNamespace(
            penalizer_orchestrator=None,
            update_regex_vocab_mask=lambda: None,
            has_custom_logit_processor=False,
            has_watermark_candidates=False,
        ),
    )
    monkeypatch.setattr(
        generation.Schedule, "parse", lambda _: SimpleNamespace(inputs=object(), logprob=False)
    )
    monkeypatch.setattr(generation, "rust_sampler", lambda *_: object())
    monkeypatch.setattr(generation, "grammar_token_masks", lambda *_: [None])
    monkeypatch.setattr(
        generation.sequence, "forward", lambda *_args, **_kwargs: [([(0, 0)], submission)]
    )
    monkeypatch.setattr(engine.sampling, "sample_hbm_batch", lambda *_args, **_kwargs: ([2], None))

    class HostToken:
        def __init__(self, tokens: list[int], *, dtype: str) -> None:
            assert tokens == [2] and dtype == "int32"

        def to_hbm(self, target: object) -> object:
            assert target is device
            return token_buffer

    monkeypatch.setattr(engine, "HostTensor", HostToken)

    result = generation.issue(runner, model, batch, overlap=True)
    assert result.next_token_ids.tolist() == [2]
    assert runner.selected[2].request_id == "request"
    assert runner.selected[2].operand() == (token_buffer, 0)
    assert result.calls == ()


def test_sglang_string_logit_bias_keys_reach_native_sampler_as_token_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SGLang's request dictionary preserves token IDs across the PyO3 integer boundary."""
    seen = {}

    def sampler(*_args: object, **options: object) -> object:
        seen.update(options)
        return object()

    monkeypatch.setattr(engine.sampling, "LogitsSampler", sampler)
    params = SimpleNamespace(
        top_k=1,
        min_p=0,
        sampling_seed=7,
        temperature=1,
        stop_token_ids=[],
        min_new_tokens=0,
        top_p=1,
        repetition_penalty=1,
        presence_penalty=0,
        frequency_penalty=0,
        logit_bias={"2": 0.5},
    )
    request = SimpleNamespace(
        rid="request",
        sampling_params=params,
        eos_token_ids=[],
        tokenizer=SimpleNamespace(additional_stop_token_ids=[], eos_token_id=None),
        origin_input_ids=[1],
        output_ids=[],
    )
    generation.rust_sampler(SimpleNamespace(samplers={}), request, 2)
    assert seen["logit_bias"] == {2: 0.5}
