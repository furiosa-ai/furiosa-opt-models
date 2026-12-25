import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.cli import ExitCode, run_cli
from furiosa_opt_scheduler.cost.transfer_synth import Boundary
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir.plan import (
    Decided,
    Layout,
    Method,
    Plan,
    PlanError,
    Tensor,
    Undecided,
)
from furiosa_opt_scheduler.ir.work import MemorySpace
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.optimization.csp import solve_benders
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search.certificate import Certificate, certify
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.resources import Resources


def test_decides_slots(tmp_path: Path) -> None:
    """A partial plan preserves fixed storage and its optimum survives replay."""
    source, out = tmp_path / "in.json", tmp_path / "out.json"
    source.write_text(
        json.dumps(
            {
                "chips": 1,
                "tensors": [
                    {
                        "id": name,
                        "axes": {"row": 512, "k": 128},
                        "dtype": "bf16",
                        "memory": "Hbm" if name == "x" else None,
                        "space": None,
                    }
                    for name in ["x", "y"]
                ],
                "ops": [
                    {
                        "id": "scale",
                        "kind": "Pointwise",
                        "inputs": ["x"],
                        "outputs": ["y"],
                        "dtype": "bf16",
                        "reduce_axes": [],
                        "method": None,
                        "sequence": None,
                    }
                ],
            }
        )
    )
    assert run_cli(["solve-plan", "--in", str(source), "--out", str(out)]) == ExitCode.OK
    result = json.loads(out.read_text())
    source_plan = Plan[Undecided].model_validate_json(source.read_bytes())
    with pytest.raises(ValidationError):
        Plan[Decided].model_validate_json(source.read_bytes())
    checked = Certificate.model_validate_json(out.read_bytes())
    checked.verify(source_plan)
    fake = checked.proof.model_copy(update={"lower_us": 0.0})
    with pytest.raises(PlanError):
        checked.model_copy(update={"proof": fake}).verify(source_plan)
    with pytest.raises(PlanError):
        certify(source_plan, (999,))
    assert result["plan"]["tensors"][0]["memory"] == "Hbm"
    assert all(t["memory"] and t["space"] for t in result["plan"]["tensors"])
    assert result["plan"]["ops"][0]["sequence"] and result["plan"]["ops"][0]["method"]
    assert 0 < result["proof"]["lower_us"] == result["proof"]["upper_us"]
    source.write_text(json.dumps(result["plan"]))
    assert run_cli(["solve-plan", "--in", str(source), "--out", str(out)]) == ExitCode.OK
    assert json.loads(out.read_text())["proof"]["upper_us"] == result["proof"]["upper_us"]


def test_joint_optimum() -> None:
    costs = {(0, 0): None, (0, 1): 19, (1, 0): 11, (1, 1): 17}
    assert solve_benders(((1, 4), (1, 6)), lambda k: costs[k[0], k[1]]) == (1, 0)


def test_coupled_layout() -> None:
    bindings = (({"x": 0}, {"x": 1}), ({"x": 1}, {"x": 0}))

    def price(key: tuple[int, ...]) -> int:
        assert key[0] != key[1]
        return 10 + key[0]

    assert solve_benders(((1, 2), (3, 4)), price, bindings) == (0, 1)


@pytest.mark.parametrize("field", Resources._fields)
def test_resource_tradeoff(field: str) -> None:
    baseline = Resources(3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3)
    cheaper = Resources(2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2)
    assert cheaper.dominates(baseline)
    assert not cheaper._replace(**{field: 4}).dominates(baseline)


@pytest.mark.parametrize(
    ("memory", "limit"),
    [(MemorySpace.TRF, 32768), (MemorySpace.VRF, 8192), (MemorySpace.DM, 458752)],
)
def test_storage_boundary(memory: MemorySpace, limit: int) -> None:
    limits = Limits(Machine())

    def make(size: int) -> Tensor[Undecided]:
        one = mp.Broadcast(size=1)
        return Tensor[Undecided](
            id="x",
            axes={"k": size // 2},
            dtype=mp.Scalar.BF16,
            memory=memory,
            space=Layout(
                chip=one,
                cluster=one,
                slice=one,
                lane=one,
                element=mp.Symbol(symbol="k", size=size // 2),
            ),
        )

    assert limits.places(make(limit))[0].per_slice == limit
    with pytest.raises(PlanError):
        limits.places(make(limit + 8))


def test_shift_roundtrip() -> None:
    expr = mp.Shift(axis=mp.At(index=7), offset=-2)
    assert mp.parse(mp.render(expr)) == Ok(expr)


def test_peer_routes() -> None:
    one = mp.Broadcast(size=1)

    def at(i: int) -> Layout:
        return Layout(
            chip=mp.At(index=i),
            cluster=one,
            slice=one,
            lane=one,
            element=mp.Symbol(symbol="x", size=128),
        )

    edge = Boundary("a", mp.Scalar.BF16, {"x": 128}, 256)
    assert set(edge.routes(at(0), at(1), Machine(chips=2))) == {Method.PDMA, Method.TDMA}
    assert edge.routes(at(0), at(0), Machine()) == {Method.IDENTITY: ()}


def test_alignment() -> None:
    t = Tensor[Undecided](
        id="x", axes={"k": 3}, dtype=mp.Scalar.BF16, memory=MemorySpace.DM, space=None
    )
    with pytest.raises(PlanError):
        Limits(Machine()).places(t)
