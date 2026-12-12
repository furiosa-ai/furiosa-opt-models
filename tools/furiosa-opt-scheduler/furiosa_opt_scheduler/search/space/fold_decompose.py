"""Canonical 1+1+1(n)+1+1 rolled-step Fold decomposition and program preparation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final, assert_never

from ...ir.program import Branch, Fold, FrozenMapping, Node, Program, TensorSpec
from .fold_clone import alloc_vid, clone_block, remap_node
from .overlap import microbatch_program
from .sp_transform import sequence_parallel_program


class FoldMode(StrEnum):
    SINGLE = "single"
    CANONICAL = "canonical"


class FoldStage(StrEnum):
    PROLOGUE_0 = "prologue_0"
    PROLOGUE_1 = "prologue_1"
    STEADY = "steady"
    EPILOGUE_PRE = "epilogue_pre"
    EPILOGUE_TAIL = "epilogue_tail"


@dataclass(frozen=True, slots=True)
class FoldStageSpec:
    stage: FoldStage
    trips: int
    layer_start: int
    layer_end: int
    rolled: bool


SMALL_STAGES: Final[Mapping[int, Sequence[FoldStage]]] = {
    1: (FoldStage.PROLOGUE_0,),
    2: (FoldStage.PROLOGUE_0, FoldStage.EPILOGUE_TAIL),
    3: (FoldStage.PROLOGUE_0, FoldStage.PROLOGUE_1, FoldStage.EPILOGUE_TAIL),
    4: (
        FoldStage.PROLOGUE_0,
        FoldStage.PROLOGUE_1,
        FoldStage.EPILOGUE_PRE,
        FoldStage.EPILOGUE_TAIL,
    ),
}


def plan_fold_stages(count: int) -> Sequence[FoldStageSpec]:
    """Partition N layers into exact full unroll (N < 5) or canonical 1+1+1(N-4)+1+1."""
    if count < 0:
        raise ValueError(f"Fold count must be non-negative, got {count}")
    if count == 0:
        return ()
    if count < 5:
        return tuple(
            FoldStageSpec(st, 1, i, i + 1, False) for i, st in enumerate(SMALL_STAGES[count])
        )
    return (
        FoldStageSpec(FoldStage.PROLOGUE_0, 1, 0, 1, False),
        FoldStageSpec(FoldStage.PROLOGUE_1, 1, 1, 2, False),
        FoldStageSpec(FoldStage.STEADY, count - 4, 2, count - 2, True),
        FoldStageSpec(FoldStage.EPILOGUE_PRE, 1, count - 2, count - 1, False),
        FoldStageSpec(FoldStage.EPILOGUE_TAIL, 1, count - 1, count, False),
    )


def decompose_fold(
    fold: Fold,
    tensors: dict[int, TensorSpec],
    nxt: list[int],
    out_remap: dict[int, int],
) -> list[Node]:
    if fold.dynamic_bound or fold.count == 0:
        return [fold]
    stages = plan_fold_stages(fold.count)
    cur = list(fold.init)
    emitted: list[Node] = []
    for idx, st in enumerate(stages):
        is_last = idx == len(stages) - 1
        tag = st.stage.value
        if st.rolled:
            ci_v = tuple(alloc_vid(v, tensors, nxt) for v in fold.carry_in)
            vmap = dict(zip(fold.carry_in, ci_v, strict=True))
            body = tuple(clone_block(fold.body, tag, fold.name, vmap, {}, tensors, nxt))
            co_v = tuple(vmap.get(v, v) for v in fold.carry_out)
            fo_v = tuple(alloc_vid(v, tensors, nxt) for v in fold.outputs)
            emitted.append(
                Fold(
                    f"{fold.name}.{tag}",
                    fold.axis,
                    st.trips,
                    tuple(cur),
                    ci_v,
                    co_v,
                    fo_v,
                    body,
                    fold.max_back_edge_pages,
                    False,
                )
            )
            cur = list(fo_v)
            continue
        vmap = dict(zip(fold.carry_in, cur, strict=True))
        pinned: dict[int, int] = {}
        if is_last:
            cur_s, ci_s, used_ov = set(cur), set(fold.carry_in), set()
            for co, ov in zip(fold.carry_out, fold.outputs, strict=True):
                if co not in ci_s and ov not in cur_s and co not in pinned and ov not in used_ov:
                    pinned[co] = ov
                    used_ov.add(ov)
        emitted.extend(clone_block(fold.body, tag, fold.name, vmap, pinned, tensors, nxt))
        nxt_cur = [vmap.get(co, co) for co in fold.carry_out]
        if is_last:
            for rv, ov in zip(nxt_cur, fold.outputs, strict=True):
                if rv != ov:
                    out_remap[ov] = rv
        cur = nxt_cur
    return emitted


def decompose_canonical_fold(program: Program) -> Program:
    """Rewrite static-bound Folds into exact full unroll (N < 5) or 1+1+1(N-4)+1+1."""
    if not any(isinstance(n, (Fold, Branch)) for n in program.nodes):
        return program
    tensors = dict(program.tensors.items())
    nxt = [max(tensors, default=-1) + 1]
    out_remap: dict[int, int] = {}

    def walk(nodes: Sequence[Node]) -> list[Node]:
        res: list[Node] = []
        for raw_nd in nodes:
            nd = remap_node(raw_nd, out_remap)
            if isinstance(nd, Fold):
                res.extend(decompose_fold(nd, tensors, nxt, out_remap))
            elif isinstance(nd, Branch):
                arms = tuple(replace(a, body=tuple(walk(a.body))) for a in nd.arms)
                res.append(replace(nd, arms=arms))
            else:
                res.append(nd)
        return res

    new_nodes = tuple(walk(program.nodes))
    new_outs = tuple(out_remap.get(v, v) for v in program.outputs)
    return replace(program, nodes=new_nodes, outputs=new_outs, tensors=FrozenMapping(tensors))


def prepare_program(
    program: Program,
    *,
    chips: int,
    sequence_parallel: bool = False,
    microbatch_factor: int = 1,
    share_moe_weights: bool = True,
    runtime_branch_guarded: bool = False,
    fold_mode: FoldMode = FoldMode.SINGLE,
) -> Program:
    out = (
        sequence_parallel_program(program, chips) if (sequence_parallel and chips >= 2) else program
    )
    if microbatch_factor > 1:
        out = microbatch_program(
            out,
            microbatch_factor,
            share_moe_weights=share_moe_weights,
            runtime_branch_guarded=runtime_branch_guarded,
        )
    match fold_mode:
        case FoldMode.SINGLE:
            return out
        case FoldMode.CANONICAL:
            return decompose_canonical_fold(out)
        case unreachable:
            assert_never(unreachable)
