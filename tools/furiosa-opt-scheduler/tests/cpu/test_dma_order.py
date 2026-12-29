import pytest
from test_fluid_contention import make_graph
from test_visa_program import DRAM, MAIN, branch, dma, document, fresh, graph_of, stmt, tu

from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.ir.work import Engine, Hbm, HbmDirection
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Ok


@pytest.mark.parametrize("direction", [HbmDirection.READ, HbmDirection.GATHER])
def test_shared_bandwidth(direction: HbmDirection) -> None:
    size = 64 << 20
    machine = Machine()
    read = Hbm("input", size, 4096, direction, Engine.TDMA, pe_mask=15)
    write = Hbm("output", size, 4096, HbmDirection.WRITE, Engine.TDMA, pe_mask=240)
    result = simulate_fluid(make_graph((read, write)), machine)
    assert isinstance(result, Ok)
    (first, second), total = result.value
    assert second.start.upper < first.end.lower
    assert total.lower.microseconds >= 2 * size * 1e6 / machine.chip.hbm.peak


@pytest.mark.parametrize("tag", ["CoreSync", "ClusterSync", "Branch"])
def test_hard_barriers(tag: str) -> None:
    read = dma(0, fresh(1), (DRAM, MAIN))
    before = tu(2, 3, main=True, line=1)
    after = tu(4, 5, main=False, line=2)
    middle = [stmt({tag: {}}), read, stmt({tag: {}})]
    if tag == "Branch":
        arm = [stmt({"BranchEntrySync": {}}), read, stmt({"BranchExitSync": {}})]
        middle = [branch({"Var": 7}, (arm, []))]
    graph = graph_of(document([before, *middle, after]), runtime={7: True})
    result = simulate_fluid(graph, Machine(), (2, 1, 0))
    assert isinstance(result, Ok)
    (left, transfer, right), _ = result.value
    assert left.end.upper <= transfer.start.upper
    assert transfer.end.lower <= right.start.lower
