"""Tokens that engine calls select on the device: the output of the call and the token's row."""

from __future__ import annotations

from typing import TYPE_CHECKING

from furiosa_opt_vllm.batch import Identity

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import furiosa_opt_engine as engine


def read(
    tokens: Mapping[Identity, Sequence[tuple[engine.decoder.Submission, int]]],
) -> dict[Identity, list[int]]:
    """Each sequence's tokens on the host, in order, read from outputs in one Rust call."""
    import furiosa_opt_engine as engine

    submissions: list[engine.decoder.Submission] = []
    source_indexes: dict[int, int] = {}
    selected: list[tuple[int, int]] = []
    positions: dict[Identity, list[int]] = {}
    for sequence, rows in tokens.items():
        positions[sequence] = []
        for work, row in rows:
            key = id(work)
            if key not in source_indexes:
                source_indexes[key] = len(submissions)
                submissions.append(work)
            positions[sequence].append(len(selected))
            selected.append((source_indexes[key], row))
    values = engine.decoder.read_tokens(submissions, selected)
    return {
        sequence: [values[position] for position in selected_positions]
        for sequence, selected_positions in positions.items()
    }
