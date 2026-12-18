"""Host-side PyTorch contracts of the shared reference quantization and greedy cache helpers."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, final

import pytest
import torch
from integrations.reference import GreedyCache, Reference


def test_rms_norm_rounds_after_the_gain() -> None:
    """A non-unit gain preserves the FP32 result across the BF16 normalized-value midpoint."""
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.bfloat16)
    gain = torch.full((4,), 1.0234375, dtype=torch.bfloat16)
    norm = Reference.rms_norm(gain, 1e-6)

    actual = norm(values)

    expected = torch.tensor([[0.373046875, 0.74609375, 1.125, 1.4921875]], dtype=torch.bfloat16)
    assert torch.equal(actual, expected)
    assert actual.dtype == values.dtype
    assert torch.equal(norm(torch.zeros_like(values)), torch.zeros_like(values))


def test_fp8_weight_uses_the_scalar_reciprocal_at_a_midpoint() -> None:
    """The FP32 reciprocal places the E4M3 midpoint at code 88, and zero rows stay finite."""
    weight = torch.tensor([[1.625, 0.3046875], [0.0, 0.0]], dtype=torch.bfloat16)
    maximum = weight.float().abs().amax(1, keepdim=True)

    actual = Reference.fp8_weight(weight, maximum)

    expected = torch.tensor([[1.625, 0.318359375], [0.0, 0.0]], dtype=torch.bfloat16)
    assert torch.equal(actual, expected)
    assert torch.isfinite(actual).all()


def test_fp8_online_vllm_weight_multiplies_in_bf16() -> None:
    """vLLM batch-invariant dequant rounds its scale before multiplying the FP8 code."""
    weight = torch.tensor([[1.625, 0.3046875], [0.0, 0.0]], dtype=torch.bfloat16)
    maximum = weight.float().abs().amax(1, keepdim=True)

    actual = Reference.fp8_online_vllm_weight(weight, maximum)

    expected = torch.tensor([[1.625, 0.3203125], [0.0, 0.0]], dtype=torch.bfloat16)
    assert torch.equal(actual, expected)
    assert actual.dtype == torch.bfloat16


def test_fp8_block_linear_keeps_fp32_activation_scale_at_midpoint() -> None:
    """The FP32 scale makes an E4M3 midpoint tie to the even lower code."""
    weight = torch.zeros((128, 256), dtype=torch.float8_e4m3fn)
    weight[0, 1] = 1.0
    scales = torch.ones((1, 2), dtype=torch.float32)
    values = torch.zeros((1, 256), dtype=torch.bfloat16)
    values[0, 0] = 1.0
    values[0, 1] = 0.005859375

    actual = Reference.fp8_block_linear(weight, scales, None)(values)

    assert actual.dtype == torch.bfloat16
    scale = torch.tensor(1.0 / 448.0, dtype=torch.float32)
    assert (values[0, 1].float() / scale).to(torch.float8_e4m3fn).float().item() == 2.5
    assert (values[0, 1].float() / scale.to(torch.bfloat16).float()).to(
        torch.float8_e4m3fn
    ).float().item() == 2.75
    assert actual[0, 0].item() == 0.005584716796875
    assert torch.count_nonzero(actual).item() == 1


def test_qwen3_reference_keeps_the_gain_in_fp32() -> None:
    """The real Transformers norm's extra BF16 round is removed from the Qwen3 reference."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=4,
            intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=4,
            vocab_size=16,
        )
    ).to(torch.bfloat16)
    with torch.inference_mode():
        model.model.norm.weight.fill_(1.0234375)
        values = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.bfloat16)
        assert model.model.norm(values)[0, 2].item() == 1.1171875

        Reference.qwen3_norms(model)

        assert model.model.norm(values)[0, 2].item() == 1.125


@pytest.mark.parametrize(
    "rope_parameters",
    [
        {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32,
            "rope_theta": 1000000.0,
        },
        {"rope_type": "linear", "factor": 3.2, "rope_theta": 1000000.0},
    ],
    ids=["yarn", "linear"],
)
def test_qwen3_cached_prefill_matches_full_cpu_reference(
    rope_parameters: dict[str, float | int | str],
) -> None:
    """Chunked HF cache preserves the final prompt and first decode scores with RoPE scaling."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rope_parameters=rope_parameters,
    )
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = Qwen3ForCausalLM(config).eval()
    prompt = (torch.arange(63).unsqueeze(0) % 128).long()
    next_token = torch.tensor([[71]])
    with torch.inference_mode():
        full = model(prompt, use_cache=True, logits_to_keep=1)
        chunked_logits, chunked_cache = GreedyCache.cached_prefill(model, prompt, 16)
        torch.testing.assert_close(chunked_logits, full.logits[0, -1].float())
        full_next = model(
            next_token, past_key_values=full.past_key_values, use_cache=True, logits_to_keep=1
        )
        chunked_next = model(
            next_token, past_key_values=chunked_cache, use_cache=True, logits_to_keep=1
        )
        torch.testing.assert_close(chunked_next.logits, full_next.logits)


def test_cached_logits_scores_each_complete_prefix() -> None:
    """Each score row includes earlier tokens through the cache and ends at its own token."""

    class Step(NamedTuple):
        logits: torch.Tensor
        past_key_values: object

    class Incremental:
        def __call__(
            self,
            input_ids: torch.Tensor,
            *,
            past_key_values: object = None,
            use_cache: bool = False,
            logits_to_keep: int = 0,
        ) -> Step:
            del logits_to_keep
            prefix = list(past_key_values) if isinstance(past_key_values, tuple) else []
            prefix.extend(input_ids[0].tolist())
            return Step(
                torch.tensor([[[sum(prefix), len(prefix)]]], dtype=torch.bfloat16),
                tuple(prefix) if use_cache else None,
            )

    actual = Reference.cached_logits(Incremental(), [1, 2, 3, 7])

    assert torch.equal(actual, torch.tensor([[1, 1], [3, 2], [6, 3], [13, 4]], dtype=torch.float32))


def test_cached_logits_prefills_the_prompt_before_decoding() -> None:
    """The first decode consumes token 7 at cached position 3 after one complete prompt call."""

    class Step(NamedTuple):
        logits: torch.Tensor
        past_key_values: object

    class Incremental:
        def __init__(self) -> None:
            self.calls: list[tuple[list[int], object, bool, int]] = []

        def __call__(
            self,
            input_ids: torch.Tensor,
            *,
            past_key_values: object = None,
            use_cache: bool = False,
            logits_to_keep: int = 0,
        ) -> Step:
            tokens = input_ids[0].tolist()
            self.calls.append((tokens, past_key_values, use_cache, logits_to_keep))
            prefix = list(past_key_values) if isinstance(past_key_values, tuple) else []
            prefix.extend(tokens)
            return Step(torch.tensor([[[sum(prefix), len(prefix)]]]), tuple(prefix))

    reference = Incremental()

    actual = Reference.cached_logits(reference, [1, 2, 3, 7], prefill=3)

    assert reference.calls == [([1, 2, 3], None, True, 1), ([7], (1, 2, 3), True, 1)]
    assert torch.equal(actual, torch.tensor([[6, 3], [13, 4]], dtype=torch.float32))


@pytest.mark.parametrize("scale_name", ["weight_scale", "weight_scale_inv"])
def test_loads_block_fp8_dequantization_scales(scale_name: str) -> None:
    """Checkpoint block coefficients multiply FP8 codes under either supported tensor name."""
    from transformers import PretrainedConfig, PreTrainedModel

    class Source(NamedTuple):
        value: torch.Tensor

        def get_tensor(self, name: str) -> torch.Tensor:
            return self.value

    codes = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4).to(torch.float8_e4m3fn)
    scales = torch.tensor([[0.5, 1.0], [2.0, 4.0]])
    sources = {
        "linear.weight": Source(codes),
        f"linear.{scale_name}": Source(scales),
    }
    state: dict[str, torch.Tensor] = {}
    Reference.load_parameter(
        PreTrainedModel(PretrainedConfig()), state, sources, "linear.weight", "linear.weight"
    )
    expected = codes.float() * torch.tensor(
        [[0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 1.0, 1.0], [2.0, 2.0, 4.0, 4.0], [2.0, 2.0, 4.0, 4.0]]
    )
    assert torch.equal(state["linear.weight"], expected.to(torch.bfloat16))


def test_quantize_nvfp4_matches_vllm() -> None:
    """Shared NVFP4 quantization matches vLLM's reference quantizer bit-for-bit."""
    from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import ref_nvfp4_quant

    # Peak 6.0 with global_scale 1.0 sets block scale to 1.0 so inputs hit exact E2M1 thresholds.
    edge_rows = torch.tensor(
        [
            [
                0.0,
                0.25,
                0.5,
                0.75,
                1.0,
                1.25,
                1.5,
                1.75,
                2.0,
                2.5,
                3.0,
                3.5,
                4.0,
                5.0,
                5.5,
                6.0,
                -0.0,
                -0.25,
                -0.5,
                -0.75,
                -1.0,
                -1.25,
                -1.5,
                -1.75,
                -2.0,
                -2.5,
                -3.0,
                -3.5,
                -4.0,
                -5.0,
                -5.5,
                -6.0,
            ],
            [
                0.24,
                0.26,
                0.74,
                0.76,
                1.24,
                1.26,
                1.74,
                1.76,
                2.49,
                2.51,
                3.49,
                3.51,
                4.99,
                5.01,
                -6.0,
                6.0,
                *([0.0] * 16),
            ],
            [
                *([0.0] * 16),
                -1000.0,
                -500.0,
                -12.5,
                -0.1,
                0.0,
                0.1,
                12.5,
                500.0,
                -900.0,
                -250.0,
                -3.3,
                -0.25,
                0.25,
                3.3,
                250.0,
                900.0,
            ],
        ],
        dtype=torch.float32,
    )
    generator = torch.Generator().manual_seed(0)
    cases = [
        (edge_rows, torch.tensor(1.0, dtype=torch.float32)),
        (edge_rows.to(torch.bfloat16), torch.tensor(1.0, dtype=torch.float32)),
        (edge_rows, torch.tensor(0.0, dtype=torch.float32)),
        (
            torch.randn((8, 64), generator=generator, dtype=torch.bfloat16) * 10.0,
            torch.tensor(3.5, dtype=torch.float32),
        ),
        (
            torch.randn((4, 32), generator=generator, dtype=torch.float32) * 1000.0,
            torch.tensor(10.0, dtype=torch.float32),
        ),
    ]
    for rows, global_scale in cases:
        actual_codes, actual_scales = Reference.quantize_nvfp4(rows, global_scale, 16)
        expected_codes, expected_scales = ref_nvfp4_quant(rows, global_scale, 16)
        assert torch.equal(actual_codes.view(torch.int32), expected_codes.view(torch.int32))
        assert torch.equal(actual_scales.view(torch.int32), expected_scales.view(torch.int32))


def test_verify_greedy_threads_cache_and_checks_ratio(tmp_path: Path) -> None:
    """`Reference.verify_greedy` and `GreedyCache` thread `past_key_values` and enforce ratios."""

    class Step(NamedTuple):
        logits: torch.Tensor
        past_key_values: object

    @final
    class FakeReference:
        def __init__(self, rows: list[list[float]]) -> None:
            self._rows = rows
            self.calls: list[tuple[list[int], object, bool, int]] = []

        def __call__(
            self,
            input_ids: torch.Tensor,
            *,
            past_key_values: object = None,
            use_cache: bool = False,
            logits_to_keep: int = 0,
        ) -> Step:
            index = len(self.calls)
            self.calls.append((input_ids[0].tolist(), past_key_values, use_cache, logits_to_keep))
            return Step(
                logits=torch.tensor([[self._rows[index]]], dtype=torch.float32),
                past_key_values=f"cache-{index}",
            )

    passing_full = FakeReference([[0.0, 5.0, 1.0], [1.0, 4.96, 5.0]])
    Reference.verify_greedy(passing_full, [10, 11], [1, 1])
    assert passing_full.calls == [
        ([10, 11], None, False, 0),
        ([10, 11, 1], None, False, 0),
    ]

    passing_cached = FakeReference([[0.0, 5.0, 1.0], [1.0, 4.96, 5.0]])
    Reference.verify_greedy(passing_cached, [10, 11], [1, 1], use_cache=True)
    assert passing_cached.calls == [
        ([10, 11], None, True, 1),
        ([1], "cache-0", True, 1),
    ]

    failing = FakeReference([[0.0, 4.8, 5.0]])
    with pytest.raises(AssertionError, match="probability ratio"):
        Reference.verify_greedy(failing, [10, 11], [1])

    loads = 0

    def load_ref() -> FakeReference:
        nonlocal loads
        loads += 1
        return FakeReference([[0.0, 5.0, 1.0], [1.0, 4.96, 5.0]])

    cache = GreedyCache(tmp_path)
    cache.verify("m", [10, 11], [1, 1], revision="r", load_reference=load_ref, use_cache=True)
    assert loads == 1
    cache.verify("m", [10, 11], [1, 1], revision="r", load_reference=load_ref, use_cache=True)
    assert loads == 1


@pytest.mark.parametrize("scale_name", ["weight_scale", "weight_scale_inv"])
def test_native_block_fp8_keeps_activation_codes_and_fp32_scales(scale_name: str) -> None:
    """A group midpoint uses E4M3 code224 and scales multiply each FP64 block sum once."""
    from transformers import PretrainedConfig, PreTrainedModel

    class Source(NamedTuple):
        value: torch.Tensor

        def get_tensor(self, name: str) -> torch.Tensor:
            return self.value

    model = PreTrainedModel(PretrainedConfig())
    model.linear = torch.nn.Linear(512, 256, bias=False, dtype=torch.bfloat16)
    table = torch.tensor([1.0, -0.5, 0.25, -2.0, 3.0, -4.0, 6.0, -8.0])
    indices = (torch.arange(256)[:, None] * 3 + torch.arange(512)[None, :]) % len(table)
    codes = table[indices].to(torch.float8_e4m3fn)
    scales = torch.tensor([[0.017, 0.21, 0.125, 0.3], [0.13, 0.019, 0.2, 0.0625]])
    state: dict[str, torch.Tensor] = {}
    Reference.load_parameter(
        model,
        state,
        {"linear.weight": Source(codes), f"linear.{scale_name}": Source(scales)},
        "linear.weight",
        "linear.weight",
    )
    model.load_state_dict(state, strict=True, assign=True)
    assert model.linear.weight.dtype == torch.float8_e4m3fn
    assert torch.equal(model.linear.weight_scale, scales)
    block_codes = torch.tensor([448.0, 224.0, -112.0, 56.0, -28.0, 14.0, -7.0, 3.5]).repeat(16)
    activation_scales = torch.tensor([1.0, 0.25, 2.0, 0.0625])
    values = block_codes.expand(4, -1).clone()
    values[:, 1] = 232.0  # An E4M3 tie rounds to224; the group maximum remains448.
    values = (values * activation_scales[:, None]).flatten().bfloat16()
    inputs = torch.stack((values, -values, torch.zeros_like(values)))
    actual = model.linear(inputs)
    # The explicit224 codes above are independent of the implementation's quantizer.
    products = torch.einsum(
        "gk,ogk->go", block_codes.double().expand(4, -1), codes.double().reshape(256, 4, 128)
    )
    expected = (
        (
            (products * activation_scales.double()[:, None])
            * scales.double().repeat_interleave(128, 0).T
        )
        .sum(0)
        .bfloat16()
    )
    expected = torch.stack((expected, -expected, torch.zeros_like(expected)))
    assert torch.equal(actual, expected)
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    dequantized = (
        codes.float() * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
    ).bfloat16()
    assert not torch.equal(torch.nn.functional.linear(inputs, dequantized), expected)


def test_qwen3_rotary_rounds_products_and_sum_once_without_global_patch() -> None:
    """The model-local oracle preserves the served FP32 product sum and other HF models."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

    original = Qwen3Attention.forward.__globals__["apply_rotary_pos_emb"]
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=16,
        )
    )
    Reference.qwen3_norms(model)
    rotary = model.model.layers[0].self_attn.forward.__func__.__globals__["apply_rotary_pos_emb"]
    query = (torch.arange(1, 17).reshape(1, 1, 2, 8).float() / 7).bfloat16()
    cosine = torch.tensor([0.7, 0.4, 0.9, 0.1, 0.3, 0.8, 0.2, 0.6]).expand(1, 2, -1).bfloat16()
    sine = 1 - cosine
    actual, key = rotary(query, -query, cosine, sine)
    first, second = query.double().chunk(2, -1)
    rotated = torch.cat((-second, first), -1)
    expected = (
        query.double() * cosine[:, None].double() + rotated * sine[:, None].double()
    ).bfloat16()
    assert torch.equal(actual, expected)
    assert torch.equal(key, -expected)
    assert not torch.equal(original(query, -query, cosine, sine)[0], expected)
    assert Qwen3Attention.forward.__globals__["apply_rotary_pos_emb"] is original


def test_qwen3_coefficients_match_the_served_host_table() -> None:
    """FP64 powers bind FP32 frequencies and phases before the host's BF16 coefficient round."""
    import math
    import struct

    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    def fp32(value: float) -> float:
        return struct.unpack("f", struct.pack("f", value))[0]

    config = Qwen3Config(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=16,
        rope_theta=1000000.0,
    )
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    other = Qwen3ForCausalLM(config)
    original = Qwen3RotaryEmbedding.forward
    original_frequency = other.model.rotary_emb.inv_freq.clone()
    positions = torch.tensor([[0, 1, 6, 9, 10, 32, 41, 127, 255, 2047, 8191]])
    values = torch.empty((1, positions.numel(), 8), dtype=torch.bfloat16)

    Reference.qwen3_norms(model)

    cosine, sine = model.model.rotary_emb(values, position_ids=positions)
    frequencies = [fp32(math.pow(fp32(1000000.0), -2 * pair / 128)) for pair in range(64)]
    phases = [
        [fp32(float(position) * frequency) for frequency in frequencies]
        for position in positions[0]
    ]
    expected_cosine = torch.tensor(
        [[fp32(math.cos(phase)) for phase in row] * 2 for row in phases], dtype=torch.float32
    ).bfloat16()[None]
    expected_sine = torch.tensor(
        [[fp32(math.sin(phase)) for phase in row] * 2 for row in phases], dtype=torch.float32
    ).bfloat16()[None]
    assert torch.equal(cosine, expected_cosine)
    assert torch.equal(sine, expected_sine)
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    assert Qwen3RotaryEmbedding.forward is original
    assert torch.equal(other.model.rotary_emb.inv_freq, original_frequency)


def test_logit_diagnostics_capture_full_rows_in_a_new_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The optional evidence includes every row and token ID without changing numerical values."""
    import json

    import numpy as np

    directory = tmp_path / "new" / "diagnostics"
    monkeypatch.setenv("FURIOSA_OPT_LOGIT_DIAGNOSTICS", str(directory))
    actual = torch.tensor([[1.0, -2.0, 0.0], [2.0, 1.0, -3.0]], dtype=torch.bfloat16)
    expected = actual.float() + 0.125
    variation = torch.tensor([0.0, 0.0246])

    Reference.capture_logits("qwen3", actual, expected, variation, [11, 12, 13], [17, 19])

    files = list(directory.glob("*.npz"))
    assert len(files) == 1
    with np.load(files[0]) as data:
        assert np.array_equal(data["actual"], actual.float().numpy())
        assert np.array_equal(data["expected"], expected.numpy())
        assert np.array_equal(data["row_variation"], variation.numpy())
        assert data["input_ids"].tolist() == [11, 12, 13]
        assert data["generated_ids"].tolist() == [17, 19]
    metadata = json.loads(files[0].with_suffix(".json").read_text())
    assert metadata["actual_shape"] == [2, 3]
    assert metadata["generated_ids"] == [17, 19]
    assert metadata["actual_kind"] == "logits"


def test_key_value_diagnostics_preserve_layer_and_position_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cache evidence retains BF16 values and distinct layer, row, and K/V coordinates."""
    import json

    import numpy as np

    directory = tmp_path / "new" / "diagnostics"
    monkeypatch.setenv("FURIOSA_OPT_LOGIT_DIAGNOSTICS", str(directory))
    keys = torch.arange(12).reshape(3, 2, 2).bfloat16()
    values = -keys - 0.125
    layers = [(keys, values), (keys + 16, values - 16)]

    Reference.capture_key_values("channel-scaled", "actual", layers, [11, 12, 13], prefill=3)

    files = list(directory.glob("kv-*.npz"))
    assert len(files) == 1
    with np.load(files[0]) as data:
        assert data["input_ids"].tolist() == [11, 12, 13]
        for index, (key, value) in enumerate(layers):
            saved = data[f"layer_{index:02d}"]
            assert saved.shape == (3, 2, 2, 2)
            assert np.array_equal(saved[:, 0], key.float().numpy())
            assert np.array_equal(saved[:, 1], value.float().numpy())
    metadata = json.loads(files[0].with_suffix(".json").read_text())
    assert metadata["role"] == "actual"
    assert metadata["prefill"] == 3


def test_cached_logits_diagnostics_reuse_the_existing_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Capturing a prefill plus decode retains the final cache without another model call."""
    from types import SimpleNamespace

    import numpy as np

    class Step(NamedTuple):
        logits: torch.Tensor
        past_key_values: object

    class Incremental:
        def __init__(self) -> None:
            self.calls: list[list[int]] = []

        def __call__(
            self,
            input_ids: torch.Tensor,
            *,
            past_key_values: object = None,
            use_cache: bool = False,
            logits_to_keep: int = 0,
        ) -> Step:
            del use_cache, logits_to_keep
            self.calls.append(input_ids[0].tolist())
            keys = input_ids[:, None, :, None].bfloat16()
            if isinstance(past_key_values, SimpleNamespace):
                keys = torch.cat((past_key_values.layers[0].keys, keys), dim=2)
            state = SimpleNamespace(layers=[SimpleNamespace(keys=keys, values=-keys)])
            return Step(torch.tensor([[[keys.sum().item()]]]), state)

    monkeypatch.setenv("FURIOSA_OPT_LOGIT_DIAGNOSTICS", str(tmp_path))
    reference = Incremental()
    actual = Reference.cached_logits(
        reference, [1, 2, 3, 7], prefill=3, diagnostic_label="online-fp8"
    )

    assert reference.calls == [[1, 2, 3], [7]]
    assert torch.equal(actual, torch.tensor([[6], [13]], dtype=torch.float32))
    with np.load(next(tmp_path.glob("kv-*.npz"))) as data:
        assert data["layer_00"].shape == (4, 2, 1, 1)
        assert data["layer_00"][:, 0, 0, 0].tolist() == [1, 2, 3, 7]
        assert data["layer_00"][:, 1, 0, 0].tolist() == [-1, -2, -3, -7]
