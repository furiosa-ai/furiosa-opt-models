"""Scalar element dtypes and DPE precision classes shared across IR stages."""

from __future__ import annotations

from enum import StrEnum

from ..result import Err, Ok, Result

__all__ = ["DpePrecision", "Scalar"]


class DpePrecision(StrEnum):
    """DPE compute throughput precision class."""

    FP8 = "fp8"
    BF16 = "bf16"


class Scalar(StrEnum):
    """Device tensor scalar element types."""

    I4, I5, I8, U8, I9, I16 = "i4", "i5", "i8", "u8", "i9", "i16"
    I32, F4E2M1, F8E4M3, F8E5M2, BF16, F32 = "i32", "f4e2m1", "f8e4m3", "f8e5m2", "bf16", "f32"

    @property
    def bits(self) -> int:
        return SCALAR_BITS[self]

    @property
    def dpe_precision(self) -> DpePrecision:
        return DpePrecision.FP8 if self.bits <= 8 else DpePrecision.BF16

    def byte_size(self, elements: int) -> int:
        return (elements * self.bits + 7) // 8

    def scale_bytes(self, elements: int) -> int:
        """Microscale bytes accompanying block-scaled weights (1 B E4M3 per 16 E2M1 elements)."""
        return (elements + 15) // 16 if self is Scalar.F4E2M1 else 0

    def dequant_stages(self) -> int:
        """Linear VE stages on Main required to decode packed sub-byte operands before DPE."""
        return 2 if self is Scalar.F4E2M1 else 0

    def stream_stages(self) -> float:
        """VE-equivalent stages per `mac_rows` group when contracting packed sub-byte weights."""
        return 1.75 if self is Scalar.F4E2M1 else 0.0

    @classmethod
    def parse(cls, text: str) -> Result[Scalar, str]:
        """Parses canonical scalar names and compiler dtype aliases case-insensitively."""
        key = text.strip().lower()
        if (alias := SCALAR_ALIASES.get(key)) is not None:
            return Ok(alias)
        for member in cls:
            if member.value == key:
                return Ok(member)
        return Err(f"unknown scalar dtype: {text!r}")

    @classmethod
    def parse_or(cls, text: str | None, default: Scalar | None = None) -> Scalar:
        """Parses `text` into `Scalar`, falling back to `default` (or `I8`) when empty/unknown."""
        fb = default if default is not None else cls.I8
        if not text:
            return fb
        res = cls.parse(text)
        return res.value if isinstance(res, Ok) else fb


SCALAR_BITS: dict[Scalar, int] = {
    Scalar.I4: 4,
    Scalar.I5: 5,
    Scalar.I8: 8,
    Scalar.U8: 8,
    Scalar.I9: 9,
    Scalar.I16: 16,
    Scalar.I32: 32,
    Scalar.F4E2M1: 4,
    Scalar.F8E4M3: 8,
    Scalar.F8E5M2: 8,
    Scalar.BF16: 16,
    Scalar.F32: 32,
}

SCALAR_ALIASES: dict[str, Scalar] = {
    "int4": Scalar.I4,
    "rawint4": Scalar.I4,
    "int5": Scalar.I5,
    "rawint5": Scalar.I5,
    "int8": Scalar.I8,
    "rawint8": Scalar.I8,
    "uint8": Scalar.U8,
    "rawuint8": Scalar.U8,
    "int9": Scalar.I9,
    "rawint9": Scalar.I9,
    "int16": Scalar.I16,
    "rawint16": Scalar.I16,
    "int32": Scalar.I32,
    "rawint32": Scalar.I32,
    "float4": Scalar.F4E2M1,
    "float4e2m1": Scalar.F4E2M1,
    "f4": Scalar.F4E2M1,
    "fp4": Scalar.F4E2M1,
    "f8": Scalar.F8E4M3,
    "fp8": Scalar.F8E4M3,
    "float8e4m3": Scalar.F8E4M3,
    "float8_e4m3": Scalar.F8E4M3,
    "float8e5m2": Scalar.F8E5M2,
    "float8_e5m2": Scalar.F8E5M2,
    "float16": Scalar.BF16,
    "f16": Scalar.BF16,
    "fp16": Scalar.BF16,
    "bfloat16": Scalar.BF16,
    "float32": Scalar.F32,
    "fp32": Scalar.F32,
}
