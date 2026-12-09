"""Reproducibility sync test for specialize/contraction/generated.rs."""

from __future__ import annotations

from pathlib import Path

from furiosa_opt_scheduler.search.codegen.algebra import (
    Mapping,
    MemoryLevel,
    SequenceMapping,
    validate_mapping,
)
from furiosa_opt_scheduler.search.codegen.contraction import (
    BAND,
    BF16,
    LANES,
    PAGE,
    SLICES,
    TRF,
    emit_contraction_generated_rs,
    parse_contraction_generated_rs,
    validate_contraction_rows,
    validate_row_tile_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
GENERATED_RS = (
    REPO_ROOT
    / "crates"
    / "furiosa-opt-models"
    / "src"
    / "specialize"
    / "contraction"
    / "generated.rs"
)


def _div_ceil(num: int, den: int) -> int:
    return (num + den - 1) // den


def test_contraction_generated_rs_roundtrips_byte_identically() -> None:
    """Parse -> validate -> emit on generated.rs is byte-identical and idempotent."""
    source = GENERATED_RS.read_text(encoding="utf-8")
    parsed = parse_contraction_generated_rs(source)

    validate_contraction_rows(parsed.contractions)
    validate_row_tile_rows(parsed.row_tiles)
    assert len(parsed.contractions) == 43
    assert len(parsed.row_tiles) == 22

    emitted = emit_contraction_generated_rs(parsed.contractions, parsed.row_tiles)
    assert emitted == source

    reparsed = parse_contraction_generated_rs(emitted)
    assert reparsed == parsed
    assert emit_contraction_generated_rs(reparsed.contractions, reparsed.row_tiles) == emitted


def test_contraction_generated_rs_entries_yield_legal_mappings() -> None:
    """Every contraction and row-tile row lowers to a legal schedule algebra Mapping."""
    parsed = parse_contraction_generated_rs(GENERATED_RS.read_text(encoding="utf-8"))

    for row in parsed.contractions:
        chunk = row.input // row.parts
        block = row.output // (2 * row.passes * row.blocks)
        top = row.blocks // (row.blocks & -row.blocks)
        active_slices = (row.blocks // top) * row.parts * (1 << (top - 1).bit_length())
        cheap = 2 * LANES * chunk * 2 <= TRF and (2 * BAND + 3 * block) * chunk <= 16 * PAGE
        mapping = Mapping(
            memory=MemoryLevel.Dm,
            chip=1,
            cluster=2,
            pe=4,
            slice_factor=_div_ceil(active_slices, 4),
            sequence=SequenceMapping(tile_rows=BAND, depth=2 if cheap else 1),
            sram_pages=_div_ceil(3 * block * chunk, PAGE),
        )
        assert validate_mapping(mapping) == mapping

    for row in parsed.row_tiles:
        chunk = row.input // row.parts
        outputs = (row.parts // (row.half // 8)) * row.kept
        mapping = Mapping(
            memory=MemoryLevel.Dm,
            chip=1,
            cluster=2,
            pe=4,
            slice_factor=SLICES // 4,
            sequence=SequenceMapping(tile_rows=2 * row.half, depth=2),
            sram_pages=_div_ceil(outputs * chunk * BF16, PAGE),
        )
        assert validate_mapping(mapping) == mapping
