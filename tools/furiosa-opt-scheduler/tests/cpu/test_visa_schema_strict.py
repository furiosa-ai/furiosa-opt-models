"""Strict TDD tests for real `--dump-visa` wire schema parsing and fail-closed lowering."""

from __future__ import annotations

from furiosa_opt_scheduler.ir import work as wk
from furiosa_opt_scheduler.ir.visa import lower as vl
from furiosa_opt_scheduler.ir.visa import schema as vs
from furiosa_opt_scheduler.result import Err, Ok


def dram_shape(size: int) -> dict[str, object]:
    """Builds a minimal DRAM `RawVisaShape` payload of `size` elements."""
    return {
        "region": "Dram",
        "mappings": {"InSlice": {"Symbol": {"symbol": "M", "size": size}}},
    }


def sram_shape(size: int, clusters: int = 8) -> dict[str, object]:
    """Builds a minimal SRAM `RawVisaShape` payload of `size` elements."""
    return {
        "region": "Sram",
        "mappings": {
            "Cluster": {"Broadcast": {"size": clusters}},
            "InSlice": {"Symbol": {"symbol": "M", "size": size}},
        },
    }


def test_scalar_statements_parse_into_typed_models_with_scopes() -> None:
    """`ScalarLoad`, `ScalarFromTensor`, and `ScalarExpr` preserve var ID and operator scopes."""
    load_payload = {
        "kind": {"ScalarLoad": {"var": 9, "src": 2, "ty": "Bool"}},
        "metadata": {
            "operator": {
                "description": "to_spm",
                "scopes": ["choice:skip_branch", "op:4"],
            }
        },
    }
    load_stmt = vs.RawStatement.model_validate(load_payload)
    assert type(load_stmt.kind) is vs.RawScalarLoad
    assert load_stmt.kind.kind == "ScalarLoad"
    assert load_stmt.kind.var == 9
    assert load_stmt.kind.src == 2
    assert load_stmt.kind.ty == "Bool"
    assert load_stmt.metadata is not None
    assert load_stmt.metadata.operator is not None
    assert load_stmt.metadata.operator.scopes == ("choice:skip_branch", "op:4")

    sft_payload = {
        "kind": {"ScalarFromTensor": {"var": 11, "tensor": 3, "limit": 64}},
        "metadata": {"operator": {"scopes": ["choice:trips"]}},
    }
    sft_stmt = vs.RawStatement.model_validate(sft_payload)
    assert type(sft_stmt.kind) is vs.RawScalarFromTensor
    assert sft_stmt.kind.var == 11
    assert sft_stmt.kind.tensor == 3
    assert sft_stmt.kind.limit == 64
    assert sft_stmt.metadata is not None
    assert sft_stmt.metadata.operator is not None
    assert sft_stmt.metadata.operator.scopes == ("choice:trips",)

    expr_payload = {
        "kind": {
            "ScalarExpr": {
                "var": 12,
                "expr": {"BinaryOp": ["Add", {"Var": 9}, {"Const": {"Int": {"U64": 1}}}]},
            }
        },
        "metadata": {"operator": {"scopes": ["choice:offset"]}},
    }
    expr_stmt = vs.RawStatement.model_validate(expr_payload)
    assert type(expr_stmt.kind) is vs.RawScalarExpr
    assert expr_stmt.kind.var == 12
    assert expr_stmt.kind.expr is not None
    assert expr_stmt.metadata is not None
    assert expr_stmt.metadata.operator is not None
    assert expr_stmt.metadata.operator.scopes == ("choice:offset",)


def test_branch_and_for_preserve_phi_functions_and_scalar_phis() -> None:
    """`RawBranch` and `RawFor` keep both tensor phis and `scalar_phis`, plus `loop_carried`."""
    branch_payload = {
        "kind": {
            "Branch": {
                "condition": {"Var": 9},
                "then_branch": [],
                "else_branch": [],
                "phi_functions": [{"lhs": 20, "rhs1": 21, "rhs2": 22}],
                "scalar_phis": [
                    {
                        "lhs": 30,
                        "rhs1": {"Const": {"Int": {"U64": 1}}},
                        "rhs2": {"Var": 9},
                    }
                ],
            }
        }
    }
    branch_stmt = vs.RawStatement.model_validate(branch_payload)
    assert isinstance(branch_stmt.kind, vs.RawBranch)
    assert len(branch_stmt.kind.phi_functions) == 1
    assert branch_stmt.kind.phi_functions[0].lhs == 20
    assert len(branch_stmt.kind.scalar_phis) == 1
    assert branch_stmt.kind.scalar_phis[0].lhs == 30
    assert branch_stmt.kind.scalar_phis[0].rhs1 is not None
    assert branch_stmt.kind.scalar_phis[0].rhs2 is not None

    for_payload = {
        "kind": {
            "For": {
                "variable": 1,
                "begin": {"Const": {"Int": {"U64": 0}}},
                "end": {"Const": {"Int": {"U64": 4}}},
                "inner": [],
                "loop_carried": [{"lhs": 40, "rhs1": 41, "rhs2": 42}],
                "scalar_phis": [{"lhs": 50, "rhs1": 0, "rhs2": {"Var": 1}}],
            }
        }
    }
    for_stmt = vs.RawStatement.model_validate(for_payload)
    assert isinstance(for_stmt.kind, vs.RawFor)
    assert len(for_stmt.kind.phi_functions) == 1
    assert for_stmt.kind.phi_functions[0].lhs == 40
    assert len(for_stmt.kind.scalar_phis) == 1
    assert for_stmt.kind.scalar_phis[0].lhs == 50


def test_lower_op_honors_dma_engine_type_and_explicit_ops() -> None:
    """`lower_op` honors `dma_engine_type` and lowers Memset/BufferSelect/BufferWrite/Shuffle."""
    dma_pcie = vs.RawTensorOp.model_validate(
        {
            "args": {
                "input_buffer_type": "Dram",
                "output_buffer_type": "Sram",
                "input_shape": dram_shape(1024),
                "output_shape": sram_shape(1024),
                "input_element_type": "BFloat16",
                "output_element_type": "BFloat16",
            },
            "dma_engine_type": "Pcie",
            "input": 0,
            "output": {"Fresh": {"result": 1}},
        }
    )
    low_pcie = vl.lower_op(vs.VisaOpKind.DMA, dma_pcie, "op:0", chips=1)
    assert len(low_pcie.items) == 1
    assert isinstance(low_pcie.items[0], wk.Hbm)
    assert low_pcie.items[0].channel is wk.Engine.PDMA

    dma_pdma = vs.RawTensorOp.model_validate(
        {
            "args": {
                "input_buffer_type": "Sram",
                "output_buffer_type": "Dram",
                "input_shape": sram_shape(1024),
                "output_shape": dram_shape(1024),
                "input_element_type": "BFloat16",
                "output_element_type": "BFloat16",
            },
            "dma_engine_type": "Pdma",
            "input": 1,
            "output": {"Fresh": {"result": 2}},
        }
    )
    low_pdma = vl.lower_op(vs.VisaOpKind.DMA, dma_pdma, "op:1", chips=1)
    assert len(low_pdma.items) == 1
    assert isinstance(low_pdma.items[0], wk.Hbm)
    assert low_pdma.items[0].channel is wk.Engine.PDMA

    dma_tensor = vs.RawTensorOp.model_validate(
        {
            "args": {
                "input_buffer_type": "Dram",
                "output_buffer_type": "Sram",
                "input_shape": dram_shape(1024),
                "output_shape": sram_shape(1024),
                "input_element_type": "BFloat16",
                "output_element_type": "BFloat16",
            },
            "dma_engine_type": "Tensor",
            "input": 0,
            "output": {"Fresh": {"result": 3}},
        }
    )
    low_tensor = vl.lower_op(vs.VisaOpKind.DMA, dma_tensor, "op:2", chips=1)
    assert len(low_tensor.items) == 1
    assert isinstance(low_tensor.items[0], wk.Hbm)
    assert low_tensor.items[0].channel is wk.Engine.TDMA

    coll_tdma = vs.RawTensorOp.model_validate(
        {
            "args": {
                "input_shape": dram_shape(2048),
                "output_shape": dram_shape(2048),
                "input_element_type": "BFloat16",
                "output_element_type": "BFloat16",
            },
            "dma_engine_type": "Tensor",
            "input": 0,
            "output": {"Fresh": {"result": 4}},
        }
    )
    low_coll = vl.lower_op(vs.VisaOpKind.COLLECTIVE, coll_tdma, "op:3", chips=4)
    assert len(low_coll.items) == 1
    assert isinstance(low_coll.items[0], wk.Link)
    assert low_coll.items[0].channel is wk.Engine.TDMA

    shuffle_pcie = vs.RawTensorOp.model_validate(
        {
            "args": {
                "input_shape": dram_shape(2048),
                "input_element_type": "BFloat16",
            },
            "source_chips": [1, 2, 3, 0],
            "dma_engine_type": "Pcie",
            "input": 0,
            "result": 5,
        }
    )
    low_shuffle = vl.lower_op(
        vs.VisaOpKind.TENSOR_DMA_DRAM_CHIP_SHUFFLE, shuffle_pcie, "op:4", chips=4
    )
    assert len(low_shuffle.items) == 1
    assert isinstance(low_shuffle.items[0], wk.Link)
    assert low_shuffle.items[0].channel is wk.Engine.PDMA

    memset_op = vs.RawTensorOp.model_validate(
        {
            "args": {
                "shape": sram_shape(512),
                "element_type": "BFloat16",
            },
            "output": {"Fresh": {"result": 6}},
        }
    )
    low_memset = vl.lower_op(vs.VisaOpKind.MEMSET, memset_op, "op:5", chips=1)
    assert len(low_memset.items) == 1
    assert isinstance(low_memset.items[0], wk.Sram)
    assert low_memset.items[0].bytes_count > 0

    buf_select = vs.RawTensorOp.model_validate(
        {
            "output": {"var": 7, "shape": dram_shape(64), "element_type": "BFloat16"},
        }
    )
    assert buf_select.output_var() == 7
    assert vl.lower_op(vs.VisaOpKind.BUFFER_SELECT, buf_select, "op:6", chips=1).items == ()

    buf_write = vs.RawTensorOp.model_validate({"table": 7, "update": 8, "result": 9})
    assert buf_write.output_var() == 9
    assert vl.lower_op(vs.VisaOpKind.BUFFER_WRITE, buf_write, "op:7", chips=1).items == ()


def test_lower_op_strict_fails_closed_on_unknown_op_and_accepts_known_ops() -> None:
    """`lower_op_strict` returns `Err` for unknown ops and `Ok` for known executable/meta ops."""
    empty_op = vs.RawTensorOp()
    unknown_res = vl.lower_op_strict("UnknownExecutableOp", empty_op, "op:99", chips=1)
    assert isinstance(unknown_res, Err)
    assert "UnknownExecutableOp" in unknown_res.error

    # Legacy `lower_op` remains backwards-compatible and returns empty items.
    assert vl.lower_op("UnknownExecutableOp", empty_op, "op:99", chips=1).items == ()

    for known_zero in (
        vs.VisaOpKind.BUFFER_SELECT,
        vs.VisaOpKind.BUFFER_WRITE,
        vs.VisaOpKind.LOW_LEVEL_RESHAPE,
        vs.VisaOpKind.LOW_LEVEL_SLICE,
    ):
        res = vl.lower_op_strict(known_zero, empty_op, "op:10", chips=1)
        assert res == Ok(())
