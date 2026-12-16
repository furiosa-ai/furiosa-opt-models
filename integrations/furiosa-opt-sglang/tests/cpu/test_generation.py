"""The SGLang adapter preserves TextSeal's framework state and native selection contract."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast, final

import numpy as np
import pytest
import sglang.srt.layers.sampler as native_sampler
import torch
from numpy.typing import NDArray
from sglang.srt.constrained.base_grammar_backend import GrammarMask as NativeGrammarMask
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.sampling.penaltylib.orchestrator import BatchedPenalizerOrchestrator
from sglang.srt.sampling.penaltylib.repetition_penalty import BatchedRepetitionPenalizer
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.watermarking.core import force_watermark_tokens

import furiosa_opt_engine.generation as engine_generation
import furiosa_opt_sglang.generation as generation
from furiosa_opt_sglang.generation import _assemble_logits, _sample_logits, _TextSealState

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    from furiosa_opt_sglang.runner import Runner as PluginRunner


def test_textseal_adapter_matches_native_dual_key_selection() -> None:
    keys = torch.tensor([17, 23, 31], dtype=torch.int64)
    keys_b = torch.tensor([19, 29, 37], dtype=torch.int64)
    thresholds = torch.tensor([1, 2**32 - 1, 1], dtype=torch.int64)
    contexts = torch.tensor([[1, 20, 0], [1, 2, 0], [2, 3, 0]], dtype=torch.int64)
    lengths = torch.tensor([2, 1, 2], dtype=torch.int64)
    temperatures = torch.ones((3, 1), dtype=torch.float32)
    top_ks = torch.tensor([4, 4, 4], dtype=torch.int64)
    top_ps = torch.tensor([0.75, 0.75, 1.0], dtype=torch.float32)
    min_ps = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32)
    enabled = torch.ones(3, dtype=torch.bool)
    recorded: dict[str, torch.Tensor] = {}

    class State:
        token_ids = torch.zeros((3, 3), dtype=torch.int64)
        max_probability = 1.0

        def _watermark_batch_config(self, _sampling: object) -> tuple[torch.Tensor, ...]:
            return keys, torch.tensor([3, 3]), enabled

        def contexts_tail(
            self, _rows: torch.Tensor, _windows: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return contexts, lengths

        def _new_context_mask(
            self, _rows: torch.Tensor, _hashes: torch.Tensor, eligible: torch.Tensor
        ) -> torch.Tensor:
            return eligible

        def _dual_key_rows(self, _rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return keys_b, thresholds

        def _record_contexts(
            self, _rows: torch.Tensor, hashes: torch.Tensor, selected: torch.Tensor
        ) -> None:
            recorded["hashes"] = hashes
            recorded["selected"] = selected

    sampling = SimpleNamespace(
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
    )
    initial = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.1, 0.7, 0.5, 0.3, -0.2, 0.9, 0.0, 0.2],
            [2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0],
        ],
        dtype=torch.float32,
    )
    expected = initial.clone()
    valid_contexts = [
        row[:length].tolist() for row, length in zip(contexts, lengths.tolist(), strict=True)
    ]
    context_hashes = torch.tensor(
        engine_generation.textseal_context_hashes(valid_contexts), dtype=torch.int64
    )
    torch.testing.assert_close(
        context_hashes,
        torch.tensor([1_969_870_626, 4_226_891_818, 700_705_772], dtype=torch.int64),
        atol=0,
        rtol=0,
    )
    selected = force_watermark_tokens(
        logits=expected,
        context_hashes=context_hashes,
        eligible=enabled,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        keys=keys,
        keys_b=keys_b,
        mixing_thresholds=thresholds,
        max_probability=1.0,
    )

    actual = initial.clone()
    _TextSealState(State()).force(actual, torch.arange(3), sampling)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(recorded["hashes"], context_hashes, atol=0, rtol=0)
    torch.testing.assert_close(recorded["selected"], selected, atol=0, rtol=0)

    for row, expected_key in enumerate((keys_b[0], keys[1], keys_b[2])):
        single = initial[row : row + 1].clone()
        force_watermark_tokens(
            logits=single,
            context_hashes=context_hashes[row : row + 1],
            eligible=torch.ones(1, dtype=torch.bool),
            temperatures=temperatures[row : row + 1],
            top_ks=top_ks[row : row + 1],
            top_ps=top_ps[row : row + 1],
            min_ps=min_ps[row : row + 1],
            keys=expected_key.reshape(1),
            max_probability=1.0,
        )
        torch.testing.assert_close(actual[row : row + 1], single, atol=0, rtol=0)


def test_textseal_adapter_skips_rows_without_finite_sampling_scores() -> None:
    keys = torch.tensor([17, 23, 31], dtype=torch.int64)
    windows = torch.tensor([3, 3, 3], dtype=torch.int64)
    enabled = torch.ones(3, dtype=torch.bool)
    contexts = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int64)
    lengths = torch.tensor([2, 2, 2], dtype=torch.int64)
    recorded: dict[str, torch.Tensor] = {}

    class State:
        token_ids = torch.zeros((3, 2), dtype=torch.int64)
        max_probability = 1.0

        def _watermark_batch_config(self, _sampling: object) -> tuple[torch.Tensor, ...]:
            return keys, windows, enabled

        def contexts_tail(
            self, _rows: torch.Tensor, _windows: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return contexts, lengths

        def _new_context_mask(
            self, _rows: torch.Tensor, _hashes: torch.Tensor, eligible: torch.Tensor
        ) -> torch.Tensor:
            return eligible

        def _dual_key_rows(self, _rows: torch.Tensor) -> tuple[None, None]:
            return None, None

        def _record_contexts(
            self, _rows: torch.Tensor, _hashes: torch.Tensor, selected: torch.Tensor
        ) -> None:
            recorded["selected"] = selected

    sampling = SimpleNamespace(
        temperatures=torch.ones(3, dtype=torch.float32),
        top_ks=torch.tensor([4, 4, 4], dtype=torch.int64),
        top_ps=torch.ones(3, dtype=torch.float32),
        min_ps=torch.zeros(3, dtype=torch.float32),
    )
    logits = torch.tensor(
        [
            [float("inf"), 0.0, 0.0, 0.0],
            [float("-inf"), float("-inf"), float("-inf"), float("-inf")],
            [0.0, 1.0, 2.0, 3.0],
        ],
        dtype=torch.float32,
    )
    initial = logits.clone()

    _TextSealState(State()).force(logits, torch.arange(3), sampling)

    torch.testing.assert_close(logits[:2], initial[:2], equal_nan=True)
    assert recorded["selected"].tolist() == [False, False, True]
    assert not torch.equal(logits[2], initial[2])


def test_score_assembly_preserves_rows_and_zeroes_missing_requests() -> None:
    class Scores:
        def __init__(self, values: list[list[float]]) -> None:
            self.values = values

        def to_host(self) -> "Scores":
            return self

        def numpy(self) -> NDArray[np.float32]:
            return np.asarray(self.values, dtype=np.float32)

    cases = [
        (
            [
                ([(1, 0)], Scores([[3.0, 4.0]])),  # type: ignore[arg-type]
                ([(0, 1)], Scores([[5.0, 6.0]])),  # type: ignore[arg-type]
            ],
            3,
            [[5.0, 6.0], [3.0, 4.0], [0.0, 0.0]],
        ),
        (
            [([(0, 0), (1, 1)], Scores([[7.0, 8.0], [9.0, 10.0]]))],  # type: ignore[arg-type]
            2,
            [[7.0, 8.0], [9.0, 10.0]],
        ),
        (
            [
                ([(0, 0), (1, 1)], Scores([[1.0, 2.0], [3.0, 4.0]])),  # type: ignore[arg-type]
                ([(2, 0), (3, 1)], Scores([[5.0, 6.0], [7.0, 8.0]])),  # type: ignore[arg-type]
            ],
            4,
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
        ),
        (
            [
                ([(0, 2), (1, 0)], Scores([[5.0, 6.0], [3.0, 4.0]])),  # type: ignore[arg-type]
                ([(0, 1)], Scores([[1.0, 2.0]])),  # type: ignore[arg-type]
            ],
            3,
            [[5.0, 6.0], [3.0, 4.0], [0.0, 0.0]],
        ),
        ([], 2, [[0.0, 0.0], [0.0, 0.0]]),
    ]
    for outputs, rows, expected in cases:
        actual = _assemble_logits(outputs, rows=rows, vocabulary=2)
        torch.testing.assert_close(
            actual,
            torch.tensor(expected, dtype=torch.float32),
            atol=0,
            rtol=0,
        )
        assert actual.shape == (rows, 2)
        assert actual.dtype == torch.float32


def test_prefill_score_assembly_selects_the_last_row_without_parallel_writes() -> None:
    """All kept prefill rows map to one request; only its final row selects the next token."""
    vocabulary = 152064
    values = np.broadcast_to(np.arange(64, dtype=np.float32)[:, None], (64, vocabulary))

    class Scores:
        def to_host(self) -> "Scores":
            return self

        def numpy(self) -> NDArray[np.float32]:
            return values.copy()

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        actual = _assemble_logits(
            [([(0, row) for row in range(64)], Scores())],  # type: ignore[list-item]
            rows=1,
            vocabulary=vocabulary,
        )
    finally:
        torch.set_num_threads(threads)

    assert actual.shape == (1, vocabulary)
    assert torch.equal(actual, torch.full_like(actual, 63.0))


def test_dense_score_assembly_converts_projection_dtype_to_float32() -> None:
    class Scores:
        def to_host(self) -> "Scores":
            return self

        def numpy(self) -> NDArray[np.float16]:
            return np.asarray([[1.25, -2.5]], dtype=np.float16)

    actual = _assemble_logits([([(0, 0)], Scores())], rows=1, vocabulary=2)  # type: ignore[list-item]

    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, torch.tensor([[1.25, -2.5]], dtype=torch.float32))


def test_sampling_returns_native_sample_and_cleans_selected_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Runner:
        selected = {7: object()}
        watermark_state = None

        def sample(self, _output: object, _forward: object) -> torch.Tensor:
            return torch.tensor([3])

    class Sampling:
        has_custom_logit_processor = False
        grammar_mask = None
        grammars = None

        def update_regex_vocab_mask(self) -> None:
            pass

    monkeypatch.setattr(
        generation.ForwardBatch,
        "init_new",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )

    runner = Runner()
    logits = torch.zeros((1, 4), dtype=torch.float32)
    result = _sample_logits(runner, object(), Sampling(), logits, [7])  # type: ignore[arg-type]

    assert runner.selected == {}
    torch.testing.assert_close(result.next_token_ids, torch.tensor([3]), atol=0, rtol=0)


def test_overlap_sampling_waits_for_the_previous_grammar_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Grammar:
        state = "pending"

    grammar = Grammar()
    sampling = SimpleNamespace(grammars=[grammar])
    calls = 0

    @final
    class Runner:
        selected: dict[int, object] = {7: object()}
        watermark_state = None

        def sample(self, _output: object, forward: SimpleNamespace) -> torch.Tensor:
            nonlocal calls
            calls += 1
            assert forward.sampling_info.grammars[0].state == "advanced"
            return torch.tensor([2])

    monkeypatch.setattr(
        ForwardBatch,
        "init_new",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )

    runner = Runner()
    result = _sample_logits(
        cast("PluginRunner", cast(object, runner)),
        cast("ScheduleBatch", object()),
        sampling,
        torch.zeros((1, 4), dtype=torch.float32),
        [7],
        deferred=True,
    )

    assert calls == 0
    assert result.delay_sample_func is not None
    grammar.state = "advanced"
    assert result.delay_sample_func() is result
    assert calls == 1
    torch.testing.assert_close(result.next_token_ids, torch.tensor([2]), atol=0, rtol=0)
    assert runner.selected == {}


def test_native_repetition_penalty_includes_seed_and_generated_tokens() -> None:
    """The native seed is eligible before it repeats in the generated output."""

    class Batch:
        device = "cpu"
        reqs = [SimpleNamespace(sampling_params=SimpleNamespace(repetition_penalty=2.0))]

    batch = Batch()
    orchestrator = BatchedPenalizerOrchestrator(
        4, cast("ScheduleBatch", cast(object, batch)), {BatchedRepetitionPenalizer}
    )
    # ScheduleBatch.cumulate_penalty_output_tokens seeds the first decode with the prompt
    # tail; subsequent calls accumulate committed output tokens.
    orchestrator.cumulate_output_tokens(torch.tensor([1]))
    seeded = orchestrator.accumulate_scaling_penalties()
    assert seeded is not None
    torch.testing.assert_close(seeded, torch.tensor([[1.0, 2.0, 1.0, 1.0]]), atol=0, rtol=0)
    orchestrator.cumulate_output_tokens(torch.tensor([2]))
    scales = orchestrator.accumulate_scaling_penalties()
    assert scales is not None
    torch.testing.assert_close(scales, torch.tensor([[1.0, 2.0, 2.0, 1.0]]), atol=0, rtol=0)
    # Positive logits divide, negative logits multiply, and unseen tokens stay unchanged.
    logits = torch.tensor([[0.0, 4.0, -3.0, 3.0]])
    orchestrator.apply(logits)
    torch.testing.assert_close(logits, torch.tensor([[0.0, 2.0, -6.0, 3.0]]), atol=0, rtol=0)
    assert logits.argmax(dim=-1).tolist() == [3]


def test_native_sampling_order_and_greedy_mask_result_are_forwarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native preprocessors order score transforms and return the greedy support carrier."""
    grammar_inputs: list[torch.Tensor] = []

    class GrammarMask:
        def apply(self, logits: torch.Tensor) -> None:
            grammar_inputs.append(logits.clone())
            logits[:, 2] = -10

    sampling = SamplingBatchInfo(
        temperatures=torch.ones(2),
        top_ps=torch.ones(2),
        top_ks=torch.ones(2, dtype=torch.int64),
        min_ps=torch.zeros(2),
        is_all_greedy=True,
        is_any_greedy=True,
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        vocab_size=4,
        grammar_mask=cast(NativeGrammarMask, cast(object, GrammarMask())),
        acc_additive_penalties=torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
        has_custom_logit_processor=True,
        custom_params=[{}, {}],
        has_watermark_candidates=False,
        logit_bias=torch.tensor([[0.0, 2.0, 3.0, 0.0], [3.0, 0.0, 3.0, 0.0]]),
        return_sampling_masks=[False, True],
        sampling_mask_batch_indices=torch.tensor([1]),
    )

    def update_regex_mask(_sampling: SamplingBatchInfo) -> None:
        # This test supplies an already-built grammar mask; server grammar tests cover compilation.
        return

    monkeypatch.setattr(SamplingBatchInfo, "update_regex_vocab_mask", update_regex_mask)

    def custom(logits: torch.Tensor, _sampling: SamplingBatchInfo) -> None:
        _ = logits.mul_(2)

    monkeypatch.setattr(native_sampler, "apply_custom_logit_processor", custom)

    def init_forward_batch(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace()

    monkeypatch.setattr(ForwardBatch, "init_new", init_forward_batch)

    @final
    class Runner:
        selected: dict[int, object] = {7: object(), 8: object()}
        watermark_state: object | None = None

        def sample(self, output: LogitsProcessorOutput, forward: ForwardBatch) -> torch.Tensor:
            assert forward.sampling_info is sampling
            logits_output = output.next_token_logits
            assert logits_output is not None
            _ = ModelRunner._preprocess_logits(  # pyright: ignore[reportPrivateUsage]
                cast(ModelRunner, cast(object, self)), output, sampling
            )
            _ = native_sampler.Sampler._preprocess_logits(  # pyright: ignore[reportPrivateUsage]
                cast(native_sampler.Sampler, object()), logits_output, sampling
            )
            tokens = torch.tensor([2, 3])
            batch_indices = sampling.sampling_mask_batch_indices
            assert batch_indices is not None
            output.sampling_mask_output = native_sampler.Sampler._build_greedy_sampling_mask_output(  # pyright: ignore[reportPrivateUsage]
                cast(native_sampler.Sampler, object()),
                batch_indices,
                tokens,
                None,
            )
            return tokens

    logits = torch.zeros((2, 4), dtype=torch.float32)
    result = _sample_logits(
        cast("PluginRunner", cast(object, Runner())),
        cast("ScheduleBatch", object()),
        sampling,
        logits,
        [7, 8],
    )

    torch.testing.assert_close(
        logits,
        torch.tensor([[2.0, 4.0, -14.0, 0.0], [6.0, 0.0, -14.0, 0.0]]),
    )
    assert len(grammar_inputs) == 1
    torch.testing.assert_close(grammar_inputs[0][:, 0], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(grammar_inputs[0][:, 2], torch.tensor([0.0, 1.0]))
    assert sampling.has_custom_logit_processor
    assert sampling.grammar_mask is None
    assert result.logits_output is not None
    assert result.logits_output.sampling_mask_output is not None
    torch.testing.assert_close(
        result.logits_output.sampling_mask_output.token_ids, torch.tensor([[3]], dtype=torch.int32)
    )
    assert result.next_token_ids is not None
    torch.testing.assert_close(result.next_token_ids, torch.tensor([2, 3]))
