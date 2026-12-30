"""Evaluate checkpoint quantization with Torch operations independent of the engine's."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, Protocol

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel

# The activations and weights that share one NVFP4 scale.
GROUP: Final = 16


class TensorSource(Protocol):
    def get_tensor(self, name: str) -> torch.Tensor: ...


def quantize_nvfp4(
    rows: torch.Tensor, global_scale: torch.Tensor, group: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D activations to FP4 E2M1 codes and FP8 E4M3 per-group scales."""
    import torch

    assert global_scale.dtype == torch.float32
    assert rows.ndim == 2
    height, width = rows.shape
    assert width % group == 0

    def reciprocal(tensor: torch.Tensor) -> torch.Tensor:
        return 1.0 / (tensor + (tensor == 0) * 1e8)

    blocks = rows.reshape(height, width // group, group)
    peak = blocks.abs().max(dim=-1, keepdim=True).values.to(torch.float32)
    scale = (global_scale * (peak * (1.0 / 6.0))).clamp(-448, 448)
    scale = scale.to(torch.float8_e4m3fn).to(torch.float32)
    output_scale = reciprocal(scale * reciprocal(global_scale))
    clipped = (blocks.to(torch.float32) * output_scale).clamp(-6.0, 6.0).reshape(height, width)
    sign = torch.sign(clipped)
    magnitude = clipped.abs()
    magnitude[(magnitude >= 0.0) & (magnitude <= 0.25)] = 0.0
    magnitude[(magnitude > 0.25) & (magnitude < 0.75)] = 0.5
    magnitude[(magnitude >= 0.75) & (magnitude <= 1.25)] = 1.0
    magnitude[(magnitude > 1.25) & (magnitude < 1.75)] = 1.5
    magnitude[(magnitude >= 1.75) & (magnitude <= 2.5)] = 2.0
    magnitude[(magnitude > 2.5) & (magnitude < 3.5)] = 3.0
    magnitude[(magnitude >= 3.5) & (magnitude <= 5.0)] = 4.0
    magnitude[magnitude > 5.0] = 6.0
    return magnitude * sign, scale.squeeze(-1)


def unpack_nvfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Unpack NVFP4 E2M1 nibbles and apply per-group FP8 scales in FP32."""
    import torch

    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], -1)
    return e2m1[codes.long()] * scale.float().repeat_interleave(GROUP, -1)


def fp8_linear(
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.nn.Module:
    """Linear module quantizing inputs to FP8 E4M3 and scaling the FP32 contraction."""
    import torch
    from typing_extensions import override

    class Linear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("weight", weight)
            self.register_buffer("input_scale", input_scale)
            self.register_buffer("weight_scale", weight_scale)
            self.register_buffer("bias", bias)

        @override
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            limit = torch.finfo(torch.float8_e4m3fn).max
            in_scale = self.get_buffer("input_scale")
            quantized = (value.float() / in_scale).clamp(-limit, limit)
            quantized = quantized.to(torch.float8_e4m3fn).float()
            result = torch.nn.functional.linear(quantized, self.get_buffer("weight").float())
            result = result * in_scale * self.get_buffer("weight_scale")
            stored_bias = getattr(self, "bias", None)
            if stored_bias is not None and isinstance(stored_bias, torch.Tensor):
                result = result + stored_bias.float()
            return result.to(value.dtype)

    return Linear()


def nvfp4_linear(
    weight: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.nn.Module:
    """Linear module quantizing inputs in NVFP4 and applying both tensor scales once."""
    import torch
    from typing_extensions import override

    group = GROUP

    class Nvfp4(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("weight", weight)
            self.register_buffer("input_scale", input_scale)
            self.register_buffer("weight_scale_2", weight_scale_2)
            self.register_buffer("bias", bias)

        @override
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            in_scale = self.get_buffer("input_scale")
            rows = value.reshape(-1, value.shape[-1])
            codes, scales = quantize_nvfp4(rows, 1 / in_scale, group)
            quantized = codes.view(len(rows), -1, group) * scales.view(len(rows), -1, 1)
            result = torch.nn.functional.linear(
                quantized.view(rows.shape), self.get_buffer("weight").float()
            )
            result = result * (in_scale * self.get_buffer("weight_scale_2"))
            stored_bias = getattr(self, "bias", None)
            if stored_bias is not None and isinstance(stored_bias, torch.Tensor):
                result = result + stored_bias.float()
            return result.to(value.dtype).view(*value.shape[:-1], -1)

    return Nvfp4()


def load_parameter(
    model: PreTrainedModel,
    state: dict[str, torch.Tensor],
    sources: Mapping[str, TensorSource],
    name: str,
    key: str,
) -> None:
    """Populate `state` (and swap quantized linear submodules) for one parameter tensor."""
    import torch

    def read(tensor_name: str) -> torch.Tensor:
        return sources[tensor_name].get_tensor(tensor_name)

    prefix = key.removesuffix(".weight")
    if prefix + ".weight_scale_2" in sources:
        # Codes times E4M3 scales hold at most six significant bits, exact in BF16.
        weight = unpack_nvfp4(read(f"{prefix}.weight"), read(f"{prefix}.weight_scale")).to(
            torch.bfloat16
        )
        module = name.removesuffix(".weight")
        scales = {
            part: read(f"{prefix}.{part}").float() for part in ("input_scale", "weight_scale_2")
        }
        bias = getattr(model.get_submodule(module), "bias", None)
        assert bias is None or isinstance(bias, torch.Tensor)
        model.set_submodule(
            module,
            nvfp4_linear(weight, scales["input_scale"], scales["weight_scale_2"], bias),
        )
        state[name] = weight
        state |= {f"{module}.{part}": scale for part, scale in scales.items()}
        return
    if prefix + ".weight_packed" in sources:
        value = unpack_nvfp4(
            read(f"{prefix}.weight_packed"), read(f"{prefix}.weight_scale")
        ) / read(f"{prefix}.weight_global_scale")
        state[name] = value.to(torch.bfloat16)
        return
    value = read(key)
    if value.dtype == torch.float8_e4m3fn:
        scale = read(f"{prefix}.weight_scale")
        if prefix + ".input_scale" in sources:
            input_scale = read(f"{prefix}.input_scale")
            module = name.removesuffix(".weight")
            bias = getattr(model.get_submodule(module), "bias", None)
            assert bias is None or isinstance(bias, torch.Tensor)
            model.set_submodule(module, fp8_linear(value, input_scale, scale, bias))
            state[name] = value
            state[module + ".input_scale"] = input_scale
            state[module + ".weight_scale"] = scale
            return
        if scale.dim() == value.dim():
            # Each scale covers an equal block of the weight's rows and columns.
            for axis, count in enumerate(scale.shape):
                scale = scale.repeat_interleave(value.shape[axis] // count, axis)
        value = value.float() * scale.float()
    state[name] = value.to(torch.bfloat16)
