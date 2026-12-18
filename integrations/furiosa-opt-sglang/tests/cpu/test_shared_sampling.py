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
    monkeypatch.setattr(generation, "request_sampler", lambda *_: object())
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


@pytest.mark.feature("Logit bias, token constraints and penalties")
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
    generation.request_sampler(SimpleNamespace(samplers={}), request, 2)
    assert seen["logit_bias"] == {2: 0.5}


def test_overlap_grammar_masks_follow_previous_result_acceptance(monkeypatch):
    """Delayed sampling refreshes masks after the preceding token advances the grammar FSM."""
    submission, device, token_buffer = object(), object(), object()
    grammar = SimpleNamespace(allowed=0)
    updates = []
    sampling = SimpleNamespace(
        penalizer_orchestrator=None,
        has_custom_logit_processor=False,
        has_watermark_candidates=False,
        grammar_mask=None,
    )

    def update_mask():
        updates.append(grammar.allowed)
        sampling.grammar_mask = SimpleNamespace(
            vocab_mask=torch.tensor([[1 << grammar.allowed]], dtype=torch.int32)
        )

    sampling.update_regex_vocab_mask = update_mask
    request = SimpleNamespace(rid="request", grammar=grammar)
    core = SimpleNamespace(
        model=SimpleNamespace(output=engine.decoder.Output.LOGITS), vocabulary=3, device=device
    )
    model = SimpleNamespace(core=core)
    runner = SimpleNamespace(issued=deque(), selected={}, model=SimpleNamespace(loaded=model))
    batch = SimpleNamespace(
        reqs=[request],
        has_grammar=True,
        req_pool_indices=torch.tensor([2]),
        decoding_reqs=None,
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        sampling_info=sampling,
    )
    monkeypatch.setattr(
        generation.Schedule, "parse", lambda _: SimpleNamespace(inputs=object(), logprob=False)
    )
    monkeypatch.setattr(generation, "request_sampler", lambda *_: object())
    monkeypatch.setattr(
        generation.sequence, "forward", lambda *_args, **_kwargs: [([(0, 0)], submission)]
    )

    def sample(*_args, allowed_token_masks, **_kwargs):
        assert allowed_token_masks.tolist() == [[2]]
        return [1], None

    monkeypatch.setattr(engine.sampling, "sample_hbm_batch", sample)

    class HostToken:
        def __init__(self, tokens, *, dtype):
            assert tokens == [1] and dtype == "int32"

        def to_hbm(self, target):
            assert target is device
            return token_buffer

    monkeypatch.setattr(engine, "HostTensor", HostToken)
    result = generation.issue(runner, model, batch, overlap=True)
    assert updates == [] and 2 not in runner.selected
    # Upstream processes the preceding result before its launch_batch_sample_if_needed hook.
    grammar.allowed = 1
    assert result.delay_sample_func is not None and result.delay_sample_func() is result
    assert updates == [1] and result.next_token_ids.tolist() == [1]
    assert runner.selected[2].operand() == (token_buffer, 0)
    assert result.calls == ()


@pytest.mark.parametrize("kept", [[], [(0, 0)]], ids=["empty-prefill", "sampled"])
def test_sglang_empty_prefill_chunks_finish_without_waiting_for_sampled_output(monkeypatch, kept):
    """Drain unobserved outputs while keeping useful rows asynchronous."""
    from furiosa_opt_sglang.generation import sequence

    submission = object()
    retained, waited = [], []
    runner = SimpleNamespace(
        model=SimpleNamespace(loaded=SimpleNamespace(core=object())),
        req_to_token_pool=object(),
        retain_many=lambda submissions: retained.append(list(submissions)),
    )

    def paged(*_args, **_kwargs):
        assert retained == [[]], "completed owners must retire before allocating new outputs"
        return [(kept, submission)]

    monkeypatch.setattr(sequence, "paged", paged)
    monkeypatch.setattr(
        engine.decoder, "wait_submissions", lambda submissions: waited.append(list(submissions))
    )
    assert list(sequence.forward(runner, object(), object(), keep_all_rows=False, feed={})) == [
        (kept, submission)
    ]
    assert waited == ([] if kept else [[submission]])
    assert retained == ([[], [submission]] if kept else [[], [submission], []])
