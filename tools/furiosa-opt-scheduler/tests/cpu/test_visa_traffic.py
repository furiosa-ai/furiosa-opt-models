from test_visa_program import MAIN, W, modulo

from furiosa_opt_scheduler.ir.visa.schema import RawTensorOp
from furiosa_opt_scheduler.ir.visa.tu import lower_tu
from furiosa_opt_scheduler.ir.work import Dpe


def test_streamed_operand() -> None:
    """A broadcast streams one DM operand per MAC row group, with no vector operation."""
    op = RawTensorOp.model_validate(
        {
            "args": {
                "fetch_args": {
                    "sram_input_shape": MAIN,
                    "sram_input_element_type": "Bfloat16",
                    "broadcast_kind": {"Dim0Broadcast": {"dim0_volume": 1, "dim1_volume": 32}},
                },
                "contraction_args": {
                    "computation_shape": {
                        "mappings": {"TrfMacRows": modulo(W, 8), "InSlice": W},
                    },
                    "input_element_type": "Bfloat16",
                },
                "ve_args": {"vau": None, "vru": None},
            },
        }
    )
    (score,) = lower_tu(op, "score")
    assert isinstance(score, Dpe)
    assert (score.read_bytes, score.fetch_packets, score.occupies_ve) == (4096, 32, False)
