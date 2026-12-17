"""Phase-2 per-leaf CP-SAT polish over a discovered `Proof` tree."""

from __future__ import annotations

import time

from ...ir.schedule import ir as sc
from ...machine import Duration
from ...result import Err
from ..branch import compose_branch
from ..certificate import (
    LeafProof,
    ModelInvalid,
    PartitionSolved,
    Proof,
    RegionSolved,
    SplitProof,
)
from .cegis import EvalCtx
from .nest import NestQuery, solve_nests

__all__ = ["polish_proof"]


def polish_proof(
    solved: PartitionSolved, ctx: EvalCtx, deadline: float
) -> PartitionSolved | ModelInvalid:
    """Re-solves each `LeafProof` with dedicated per-leaf CP-SAT budget, keeping strictly better."""

    def count_leaves(proof: Proof) -> int:
        match proof:
            case LeafProof():
                return 1
            case SplitProof(then_proof=tp, else_proof=ep):
                return count_leaves(tp) + count_leaves(ep)

    n_leaves = count_leaves(solved.proof)
    rem = deadline - time.monotonic()
    if n_leaves < 1 or rem < 2.0 * n_leaves:
        return solved
    per_leaf = rem / n_leaves

    def walk(proof: Proof, sched: sc.ScheduleIr) -> PartitionSolved | ModelInvalid:
        match proof:
            case LeafProof(envelope=env, corner_targets=ct):
                now = time.monotonic()
                alloc = min(per_leaf, max(0.1, deadline - now))
                if alloc < 1.5:
                    return PartitionSolved(sched, proof, 0.0, float("inf"), False)
                res = solve_nests(
                    ctx.source,
                    ctx.visa,
                    NestQuery(env, ctx.target, Duration(alloc * 1e6), ct, now + alloc),
                )
                if isinstance(res, ModelInvalid):
                    return res
                if isinstance(res, RegionSolved):
                    leaf = LeafProof(env, res.derivation, res.solution, res.corner_targets)
                    return PartitionSolved(
                        res.schedule, leaf, res.dual_lower, res.primal_upper,
                        res.optimal, res.pruned,
                    )  # fmt: skip
                return PartitionSolved(sched, proof, 0.0, float("inf"), False)
            case SplitProof(axis=ax, threshold=th, then_proof=tp, else_proof=ep):
                if len(sched.body) != 1 or not isinstance(br := sched.body[0], sc.Branch):
                    return PartitionSolved(sched, proof, 0.0, float("inf"), False)
                t_sched = sched.model_copy(update={"body": br.then_body})
                e_sched = sched.model_copy(update={"body": br.else_body})
                t_res = walk(tp, t_sched)
                if isinstance(t_res, ModelInvalid):
                    return t_res
                e_res = walk(ep, e_sched)
                if isinstance(e_res, ModelInvalid):
                    return e_res
                if t_res.primal_upper == float("inf") or e_res.primal_upper == float("inf"):
                    return PartitionSolved(sched, proof, 0.0, float("inf"), False)
                comp = compose_branch(ax, th, t_res.schedule, e_res.schedule)
                if isinstance(comp, Err):
                    return ModelInvalid(f"{comp.error.rule}: {comp.error.reason}")
                return PartitionSolved(
                    comp.value, SplitProof(ax, th, t_res.proof, e_res.proof),
                    max(t_res.dual_lower, e_res.dual_lower),
                    max(t_res.primal_upper, e_res.primal_upper),
                    t_res.optimal and e_res.optimal, (*t_res.pruned, *e_res.pruned),
                )  # fmt: skip

    polished = walk(solved.proof, solved.schedule)
    if isinstance(polished, ModelInvalid):
        return polished
    if polished.primal_upper <= solved.primal_upper + 1e-6:
        return polished
    return solved
