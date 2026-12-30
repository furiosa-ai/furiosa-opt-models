from __future__ import annotations

import json

from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.plan import Collective, Partition
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.scatter import sequence_parallel


def chip_layout(axes: dict[str, int], shard_axis: str, chips: int = 4) -> dict[str, object]:
    space = Limits(Machine(chips=chips)).partition(axes, Partition(chip={shard_axis: chips}))
    assert space is not None
    return space.model_dump(mode="json")


def test_sequence_parallel_narrow_all_gather() -> None:
    spec = {
        "chips": 4,
        "axes": {"M": 2560, "H": 4096, "O": 8192},
        "tensors": [
            {
                "id": "ctx",
                "axes": ["M", "O"],
                "dtype": "f8e4m3",
                "memory": "Hbm",
                "space": chip_layout({"M": 2560, "O": 8192}, "O"),
            },
            {
                "id": "wo",
                "axes": ["O", "H"],
                "dtype": "f8e4m3",
                "memory": "Hbm",
                "space": chip_layout({"O": 8192, "H": 4096}, "O"),
            },
            {"id": "proj", "axes": ["M", "H"], "dtype": "bf16"},
            {"id": "scale", "axes": ["H"], "dtype": "bf16"},
            {"id": "rms", "axes": ["M"], "dtype": "f32"},
            {"id": "norm", "axes": ["M", "H"], "dtype": "bf16"},
            {"id": "q", "axes": ["M", "H"], "dtype": "f8e4m3"},
        ],
        "ops": [
            {
                "id": "OProj",
                "kind": "Fold",
                "monoid": {"op": "+", "identity": 0},
                "product": "mul",
                "inputs": ["ctx", "wo"],
                "outputs": ["proj"],
                "reduce_axes": ["O"],
                "dtype": "bf16",
            },
            {
                "id": "Rms",
                "kind": "Fold",
                "monoid": {"op": "+", "identity": 0},
                "inputs": ["proj"],
                "outputs": ["rms"],
                "reduce_axes": ["H"],
                "dtype": "f32",
                "linear": 2,
                "sfu": 1,
            },
            {
                "id": "Norm",
                "kind": "ZipWith",
                "inputs": ["proj", "rms", "scale"],
                "outputs": ["norm"],
                "dtype": "bf16",
                "linear": 2,
            },
            {
                "id": "Quant",
                "kind": "Map",
                "inputs": ["norm"],
                "outputs": ["q"],
                "dtype": "f8e4m3",
            },
        ],
    }
    graph = Graph.model_validate_json(json.dumps(spec))
    result = solve(graph)
    assert isinstance(result, Certificate)
    result.verify(graph)
    colls = [(op.collective, op.dtype.value) for op in result.plan.ops if op.collective]
    assert (Collective.REDUCE_SCATTER, "bf16") in colls
    assert (Collective.ALL_GATHER, "f8e4m3") in colls


def test_sequence_parallel_skips_when_intermediate_escapes() -> None:
    spec = {
        "chips": 4,
        "axes": {"M": 2560, "H": 4096, "O": 8192},
        "tensors": [
            {
                "id": "ctx",
                "axes": ["M", "O"],
                "dtype": "f8e4m3",
                "memory": "Hbm",
                "space": chip_layout({"M": 2560, "O": 8192}, "O"),
            },
            {
                "id": "wo",
                "axes": ["O", "H"],
                "dtype": "f8e4m3",
                "memory": "Hbm",
                "space": chip_layout({"O": 8192, "H": 4096}, "O"),
            },
            {"id": "proj", "axes": ["M", "H"], "dtype": "bf16"},
            {"id": "q", "axes": ["M", "H"], "dtype": "f8e4m3"},
            {"id": "pooled", "axes": ["H"], "dtype": "f32"},
        ],
        "ops": [
            {
                "id": "OProj",
                "kind": "Fold",
                "monoid": {"op": "+", "identity": 0},
                "product": "mul",
                "inputs": ["ctx", "wo"],
                "outputs": ["proj"],
                "reduce_axes": ["O"],
                "dtype": "bf16",
            },
            {
                "id": "Quant",
                "kind": "Map",
                "inputs": ["proj"],
                "outputs": ["q"],
                "dtype": "f8e4m3",
            },
            {
                "id": "Pool",
                "kind": "Fold",
                "monoid": {"op": "+", "identity": 0},
                "inputs": ["proj"],
                "outputs": ["pooled"],
                "reduce_axes": ["M"],
                "dtype": "f32",
            },
        ],
    }
    graph = Graph.model_validate_json(json.dumps(spec))
    plan = graph.bind({})
    plan = plan.model_copy(
        update={
            "ops": (
                plan.ops[0].model_copy(update={"collective": Collective.ALL_REDUCE}),
                *plan.ops[1:],
            )
        }
    )
    assert sequence_parallel(plan) is None


def test_multi_head_recurrent_attention_prefill() -> None:
    spec = {
        "chips": 4,
        "axes": {"Heads": 64, "QTile": 4096, "Head": 512, "KSpan": 512},
        "tensors": [
            {"id": "query", "axes": ["Heads", "QTile", "Head"], "dtype": "f8e4m3"},
            {"id": "keys", "axes": ["Heads", "KSpan", "Head"], "dtype": "f8e4m3"},
            {"id": "values", "axes": ["Heads", "KSpan", "Head"], "dtype": "f8e4m3"},
            {"id": "scores", "axes": ["Heads", "QTile", "KSpan"], "dtype": "bf16"},
            {"id": "maximum", "axes": ["Heads", "QTile"], "dtype": "f32"},
            {"id": "normalizer", "axes": ["Heads", "QTile"], "dtype": "f32"},
            {"id": "sums", "axes": ["Heads", "QTile", "Head"], "dtype": "f32"},
        ],
        "ops": [
            {
                "id": "Score",
                "kind": "Fold",
                "product": "mul",
                "monoid": {"op": "+", "identity": 0},
                "inputs": ["query", "keys"],
                "outputs": ["scores"],
                "reduce_axes": ["Head"],
                "dtype": "bf16",
            },
            {
                "id": "Attention",
                "kind": "Fold",
                "monoid": {"op": "OnlineSoftmax", "identity": ["-inf", 0, 0]},
                "inputs": ["scores", "values"],
                "outputs": ["maximum", "normalizer", "sums"],
                "reduce_axes": ["KSpan"],
                "dtype": "f32",
                "weight_dtype": "f8e4m3",
            },
        ],
    }
    graph = Graph.model_validate_json(json.dumps(spec))
    result = solve(graph)
    assert isinstance(result, Certificate)
    result.verify(graph)
    assert result.plan.loops[0].boundary == "Pipeline"
    assert result.proof.upper_us < 600.0


def test_small_batch_windowed_online_softmax_attention() -> None:
    """Windowed online-softmax attention solves when outer extents are smaller than slices."""
    for rows, heads, groups, dim in ((1, 16, 2, 256), (8, 16, 2, 256), (8, 4, 8, 512)):
        spec = {
            "chips": 1,
            "axes": {"R": rows, "N": heads, "G": groups, "D": dim, "T": 1024},
            "tensors": [
                {"id": "q", "axes": ["R", "N", "G", "D"], "dtype": "bf16", "memory": "Hbm"},
                {"id": "k", "axes": ["R", "N", "T", "D"], "dtype": "bf16", "memory": "Hbm"},
                {"id": "v", "axes": ["R", "N", "T", "D"], "dtype": "bf16", "memory": "Hbm"},
                {"id": "s", "axes": ["R", "N", "G", "T"], "dtype": "f32"},
                {"id": "m", "axes": ["R", "N", "G"], "dtype": "f32"},
                {"id": "l", "axes": ["R", "N", "G"], "dtype": "f32"},
                {"id": "o", "axes": ["R", "N", "G", "D"], "dtype": "f32"},
                {"id": "y", "axes": ["R", "N", "G", "D"], "dtype": "bf16", "memory": "Hbm"},
            ],
            "ops": [
                {
                    "kind": "Fold", "id": "score", "inputs": ["q", "k"], "outputs": ["s"],
                    "dtype": "f32", "monoid": {"op": "+", "identity": 0},
                    "reduce_axes": ["D"], "product": "mul",
                },
                {
                    "kind": "Fold", "id": "attend", "inputs": ["s", "v"],
                    "outputs": ["m", "l", "o"], "dtype": "f32",
                    "monoid": {"op": "OnlineSoftmax", "identity": ["-inf", 0, 0]},
                    "reduce_axes": ["T"], "weight_dtype": "bf16",
                },
                {
                    "kind": "ZipWith", "id": "norm", "inputs": ["o", "l"], "outputs": ["y"],
                    "dtype": "bf16", "sfu": 1,
                },
            ],
        }  # fmt: skip
        graph = Graph.model_validate_json(json.dumps(spec))
        result = solve(graph)
        assert isinstance(result, Certificate)
        result.verify(graph)
        assert len(result.plan.loops) == 1
