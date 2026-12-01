"""The SGLang adapter preserves TextSeal's framework state and native selection contract."""

from collections.abc import Sequence
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.sampling.watermarking.core import force_watermark_tokens

import furiosa_opt_engine as engine
import furiosa_opt_engine.generation as engine_generation
import furiosa_opt_sglang.generation as generation
from furiosa_opt_sglang.generation import _assemble_logits, _sample_logits, _TextSealState


def test_textseal_adapter_matches_native_dual_key_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    context_hashes = torch.tensor(engine.textseal_context_hashes(valid_contexts), dtype=torch.int64)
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
    hash_calls = 0
    context_hash_calls = 0
    cpu_shapes: list[tuple[int, ...]] = []
    original_cpu = torch.Tensor.cpu
    hash_contexts = engine.textseal_context_hashes
    hash_context = engine_generation._textseal_context_hash

    def count_cpu(tensor: torch.Tensor) -> torch.Tensor:
        cpu_shapes.append(tuple(tensor.shape))
        return original_cpu(tensor)

    def count_hashes(rows: object) -> list[int]:
        nonlocal hash_calls
        hash_calls += 1
        return hash_contexts(rows)

    def count_context_hash(context: Sequence[int]) -> int:
        nonlocal context_hash_calls
        context_hash_calls += 1
        return hash_context(context)

    monkeypatch.setattr(engine, "textseal_context_hashes", count_hashes)
    monkeypatch.setattr(engine_generation, "_textseal_context_hash", count_context_hash)
    monkeypatch.setattr(torch.Tensor, "cpu", count_cpu)
    _TextSealState(State()).force(actual, torch.arange(3), sampling)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert cpu_shapes == [(3, 3), (3,), (3, 5), (3, 3), (3, 8)]
    assert hash_calls == 1, "the adapter must pass its precomputed context hashes to TextSeal"
    assert context_hash_calls == len(valid_contexts), "the adapter must not rehash the contexts"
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


def test_score_assembly_initializes_only_missing_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Scores:
        def __init__(self, values: list[list[float]]) -> None:
            self.values = values

        def to_host(self) -> "Scores":
            return self

        def numpy(self) -> list[list[float]]:
            return self.values

    zero_shapes: list[tuple[int, ...]] = []
    torch_zeros = torch.zeros

    def record_zeros(*shape: int, **kwargs: object) -> torch.Tensor:
        zero_shapes.append(tuple(shape))
        return torch_zeros(*shape, **kwargs)

    monkeypatch.setattr(torch, "zeros", record_zeros)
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

    assert zero_shapes == [(3,), (2,)], "only sparse rows need a one-dimensional copied-row mask"


def test_sampling_cleanup_reuses_precomputed_request_slots(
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

    def unexpected_conversion(_tensor: torch.Tensor) -> list[int]:
        raise AssertionError("sampling cleanup must reuse issue()'s request slots")

    monkeypatch.setattr(generation, "integers", unexpected_conversion)
    runner = Runner()
    logits = torch.zeros((1, 4), dtype=torch.float32)
    result = _sample_logits(runner, object(), Sampling(), logits, [7])  # type: ignore[arg-type]

    assert runner.selected == {}
    torch.testing.assert_close(result.next_token_ids, torch.tensor([3]), atol=0, rtol=0)
