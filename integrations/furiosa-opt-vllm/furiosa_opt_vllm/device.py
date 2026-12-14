"""Tokens that engine calls select on the device: the output of the call and the token's row."""

from __future__ import annotations

from typing import TYPE_CHECKING

from furiosa_opt_vllm.batch import Identity

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    import furiosa_opt_engine as engine


def _to_host_list(output: engine.HbmTensor, wait: bool, timeout: float) -> list[int]:
    selected = getattr(output, "selected", None)
    host = selected(timeout if wait else 0.0) if selected is not None else None
    return (host if host is not None else output.to_host()).numpy().tolist()


def read(
    tokens: Mapping[Identity, Sequence[tuple[engine.HbmTensor, int]]],
    *,
    wait: Collection[int] = (),
    timeout: float = 1.0,
) -> dict[Identity, list[int]]:
    """Each sequence's `tokens` on the host, in order; each call output is copied once."""
    outputs = {id(output): output for rows in tokens.values() for output, _ in rows}
    hosts = {key: _to_host_list(output, key in wait, timeout) for key, output in outputs.items()}
    return {
        sequence: [hosts[id(output)][row] for output, row in rows]
        for sequence, rows in tokens.items()
    }


def read_single(
    tokens: Mapping[Identity, tuple[engine.HbmTensor, int]],
    *,
    wait: Collection[int] = (),
    timeout: float = 1.0,
) -> dict[Identity, list[int]]:
    """Each sequence's single selected token on the host; each call output is copied once."""
    outputs = {id(output): output for output, _ in tokens.values()}
    hosts = {key: _to_host_list(output, key in wait, timeout) for key, output in outputs.items()}
    if len(hosts) == 1:
        arr = next(iter(hosts.values()))
        return {sequence: [arr[row]] for sequence, (_, row) in tokens.items()}
    return {sequence: [hosts[id(output)][row]] for sequence, (output, row) in tokens.items()}
