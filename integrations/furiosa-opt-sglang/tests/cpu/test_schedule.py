from array import array
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder import inputs
from furiosa_opt_sglang.decoder.inputs import Inputs
from furiosa_opt_sglang.decoder.speculative import Decoding, Worker


@pytest.mark.parametrize(
    ("mode", "lengths", "cached"),
    [(ForwardMode.EXTEND, [2], 1), (ForwardMode.DECODE, None, 2)],
    ids=["prompt", "decode"],
)
def test_reads_the_appended_tokens(
    mode: ForwardMode, lengths: list[int] | None, cached: int
) -> None:
    """A prompt step appends each request's scheduled tokens, a decode step one, after the cached
    ones."""
    batch = ScheduleBatch(
        reqs=[Req("request", "", array("q", [3, 4, 5]), SamplingParams())],
        forward_mode=mode,
        input_ids=torch.tensor([4, 5][-(lengths or [1])[0] :]),
        seq_lens=torch.tensor([3]),
        extend_lens=lengths,
    )

    assert Inputs.scheduled(batch) == Inputs(((4, 5)[-(lengths or [1])[0] :],), (cached,))


@pytest.mark.parametrize(
    ("lengths", "totals"),
    [([1], [1]), ([2, 0], [2, 1]), ([2], [1]), ([1, 1], [2])],
    ids=["tokens-left", "empty", "past-the-sequence", "unpaired"],
)
def test_refuses_counts_that_do_not_partition_the_tokens(
    lengths: list[int], totals: list[int]
) -> None:
    """Scheduled lengths split the flat token buffer exactly, each within its sequence."""
    with pytest.raises(ValueError, match="partition 2 tokens"):
        _ = Inputs.parse([4, 5], lengths, totals)


@pytest.mark.parametrize("every", [False, True], ids=["last", "all"])
def test_partitions_one_primitive_batch_before_building_calls(
    monkeypatch: pytest.MonkeyPatch, every: bool
) -> None:
    """One bridge receives page IDs for the full step; execution keeps its original row mapping."""
    spec, device, storage, output = object(), object(), object(), object()
    bridged, packed, uploaded = [], [], []

    def partition(given, sequences):
        assert given is spec and not packed
        bridged.append(sequences)
        return [range(2), range(2, 4)]

    def prepare(model, given, sequences, caches):
        assert model is loaded and given is device and caches == [storage]
        packed.append(sequences)
        return len(packed)

    def upload(ids, vocabulary, given):
        assert vocabulary == 16 and given is device
        uploaded.append(ids)
        return ids

    loaded = SimpleNamespace(spec=spec, forward=lambda *args: output)
    runner = SimpleNamespace(
        model=SimpleNamespace(
            decoder=SimpleNamespace(active=loaded, device=device, vocabulary=16),
            pool=SimpleNamespace(storage=storage, page_size=2),
        ),
        req_to_token_pool=SimpleNamespace(req_to_token=torch.tensor([[0, 1, 2], [0, 1, 4]])),
    )
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(kv=SimpleNamespace(req_pool_idx=i)) for i in range(2)]
    )
    monkeypatch.setattr(inputs, "partition_paged", partition)
    monkeypatch.setattr(inputs, "prepare_paged", prepare)
    monkeypatch.setattr(inputs, "upload", upload)
    monkeypatch.setattr(engine.decoder.cache, "Table", None)
    monkeypatch.setattr(engine.decoder, "Sequence", None)
    monkeypatch.setattr(engine.decoder, "Input", SimpleNamespace(ids=lambda ids: ids))
    snapshot = Inputs(((4, 5, 6), (7,)), (0, 2))
    result = list(inputs.forward(runner, batch, snapshot, every=every, feed={}))
    assert bridged == [[(3, 0, [[0, 1]]), (1, 2, [[0, 2]])]]
    assert uploaded == [[4, 5], [6, 7]]
    assert [[row[:2] for row in call] for call in packed] == [
        [(2, 0)],
        [(1, 2), (1, 2)],
    ]
    assert [[row[2] for row in call] for call in packed] == [
        [[[0]]],
        [[[0, 1]], [[0, 2]]],
    ]
    assert all(row[4] is None for call in packed for row in call)
    if every:
        assert result == [([(0, 0), (0, 1)], output), ([(0, 2), (1, 0)], output)]
        assert all(row[3] == engine.decoder.Keep.All() for call in packed for row in call)
    else:
        assert result == [([], output), ([(0, 2), (1, 0)], output)]
        assert packed[0][0][3] == engine.decoder.Keep.Nothing()
        assert all(row[3] == engine.decoder.Keep.Last() for row in packed[1])


def test_partitions_shared_committed_prefixes_from_the_scheduled_batch() -> None:
    """A batch reads committed shared pages and writes each request's distinct next page."""
    from integrations.conftest import INVENTORY
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        "Qwen/Qwen3-0.6B", revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    ).to_dict()
    spec = engine.CausalLM(engine.Checkpoint({"config.json": config}, {})).spec
    block = spec.cache[0].block_size
    batch = ScheduleBatch(
        reqs=[
            Req("first", "", array("q", [1, 2]), SamplingParams()),
            Req("second", "", array("q", [3, 4]), SamplingParams()),
        ],
        forward_mode=ForwardMode.DECODE,
        input_ids=torch.tensor([5, 6]),
        seq_lens=torch.tensor([block + 1, block + 1]),
        extend_lens=None,
    )
    snapshot = Inputs.scheduled(batch)
    assert snapshot.cached == (block, block)
    sequences = [
        (len(tokens), past, [table])
        for tokens, past, table in zip(
            snapshot.tokens, snapshot.cached, ([0, 1], [0, 2]), strict=True
        )
    ]

    assert inputs.partition_paged(spec, sequences) == [range(0, 2)]


def test_uses_pool_pages_for_decoding_requests() -> None:
    """Draft block IDs use the validated Python page size without reading a native decoder spec."""
    runner = SimpleNamespace(
        model=SimpleNamespace(pool=SimpleNamespace(page_size=2)),
        req_to_token_pool=SimpleNamespace(req_to_token=torch.tensor([[0, 1, 4, 5, 8]])),
    )
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(runner=runner, model_config=SimpleNamespace(context_len=8)),
        width=3,
    )
    request = SimpleNamespace(
        rid="a", origin_input_ids=[4, 5], output_ids=[6], kv=SimpleNamespace(req_pool_idx=0)
    )
    assert Worker.decoding(worker, request, 2) == Decoding("a", [4, 5, 6], 2, (0, 2, 4))


def test_uploads_ids_through_one_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """The adapter delegates validation and upload together without intermediate native tensors."""
    device, output = object(), object()
    calls = []

    def upload(ids, vocabulary, given):
        calls.append((ids, vocabulary, given))
        return output

    monkeypatch.setattr(inputs, "upload_token_ids", upload)
    monkeypatch.setattr(engine, "Tensor", None)
    assert inputs.upload([1, 3], 4, device) is output
    assert calls == [([1, 3], 4, device)]


def test_sampling_state_is_classified_for_device_selection() -> None:
    """Every field of SGLang's sampling state either leaves a greedy step's argmax unchanged or is
    one the device selection checks, so a new field forces a decision."""
    from dataclasses import fields

    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    checked = {
        "is_all_greedy",
        "grammars",
        "logit_bias",
        "acc_additive_penalties",
        "acc_scaling_penalties",
        "sampling_mask_batch_indices",
        "has_custom_logit_processor",
        "has_watermark_candidates",
    }
    neutral = {
        # Sampling parameters that a greedy step does not read.
        "temperatures",
        "top_ps",
        "top_ks",
        "min_ps",
        "is_any_greedy",
        "need_top_p_sampling",
        "need_top_k_sampling",
        "need_min_p_sampling",
        "sampling_seed",
        "rids_int",
        "bootstrap_room_ids_int",
        "npu_top_k_top_p_eligible",
        "max_top_k",
        # State derived from a checked field.
        "grammar_mask",
        "penalizer_orchestrator",
        "custom_params",
        "custom_logit_processor",
        "return_sampling_masks",
        "return_sampling_support_logprobs",
        "sampling_support_logprobs_capture_indices",
        "sampling_mask_top_ks",
        "watermark_keys",
        "watermark_context_windows",
        "watermark_enabled",
        "watermark_candidates_host",
        # Shape and placement.
        "vocab_size",
        "device",
    }
    assert {field.name for field in fields(SamplingBatchInfo)} == checked | neutral
