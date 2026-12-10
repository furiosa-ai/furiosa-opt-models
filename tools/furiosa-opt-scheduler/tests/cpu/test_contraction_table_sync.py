"""Reproducibility sync test for specialize/contraction/generated.rs."""

from __future__ import annotations

from pathlib import Path

from furiosa_opt_scheduler.search.codegen.contraction import (
    BAND,
    BF16,
    PAGE,
    SLICES,
    emit_contraction_generated_rs,
    parse_contraction_generated_rs,
    validate_contraction_rows,
    validate_row_tile_rows,
)
from furiosa_opt_scheduler.search.codegen.schedule_ir import ScheduleMapping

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


def div_ceil(num: int, den: int) -> int:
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
    """Every contraction and row-tile row lowers to a legal five-level ScheduleMapping."""
    parsed = parse_contraction_generated_rs(GENERATED_RS.read_text(encoding="utf-8"))

    for idx, row in enumerate(parsed.contractions):
        chunk = row.input // row.parts
        block = row.output // (2 * row.passes * row.blocks)
        top = row.blocks // (row.blocks & -row.blocks)
        active_slices = (row.blocks // top) * row.parts * (1 << (top - 1).bit_length())
        slices = 4 * div_ceil(active_slices, 4)
        sram_pages = div_ceil(3 * block * chunk, PAGE)
        assert sram_pages <= 16
        mapping = ScheduleMapping(
            name=f"Contraction{idx}Map",
            sequence=str(BAND),
            chip="1",
            cluster="2",
            slice=str(slices),
            in_slice=str(max(1, sram_pages) * PAGE),
        )
        assert 1 <= int(mapping.cluster) <= 2
        assert 1 <= int(mapping.slice) <= 256
        assert int(mapping.cluster) * int(mapping.slice) <= 512

    for idx, row in enumerate(parsed.row_tiles):
        chunk = row.input // row.parts
        outputs = (row.parts // (row.half // 8)) * row.kept
        sram_pages = div_ceil(outputs * chunk * BF16, PAGE)
        assert sram_pages <= 16
        mapping = ScheduleMapping(
            name=f"RowTile{idx}Map",
            sequence=str(2 * row.half),
            chip="1",
            cluster="2",
            slice=str(SLICES),
            in_slice=str(max(1, sram_pages) * PAGE),
        )
        assert 1 <= int(mapping.cluster) <= 2
        assert 1 <= int(mapping.slice) <= 256
        assert int(mapping.cluster) * int(mapping.slice) <= 512
