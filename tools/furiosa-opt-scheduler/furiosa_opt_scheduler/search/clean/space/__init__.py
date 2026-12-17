"""Clean 3-axis monadic search spaces `(sequence, tensor, method)` over `Space[T, Proof]`."""

from .method import legal_methods
from .proof import (
    AxisRange,
    Envelope,
    Funnel,
    Nogood,
    Proof,
    dedup_space,
    filter_space,
    of_space,
    pure_space,
    reduce_space,
)
from .sequence import (
    FoldInfo,
    collect_folds,
    fold_tiles,
    hoistable_ops,
    loop_nests,
    shift_caps,
    value_tile_error,
)
from .tensor import (
    LayoutChoice,
    TransferKind,
    TransferPlan,
    dominates_plan,
    layout_key,
    tensor_choices,
    transfer_alternatives,
)

__all__ = [
    "AxisRange",
    "Envelope",
    "FoldInfo",
    "Funnel",
    "LayoutChoice",
    "Nogood",
    "Proof",
    "TransferKind",
    "TransferPlan",
    "collect_folds",
    "dedup_space",
    "dominates_plan",
    "filter_space",
    "fold_tiles",
    "hoistable_ops",
    "layout_key",
    "legal_methods",
    "loop_nests",
    "of_space",
    "pure_space",
    "reduce_space",
    "shift_caps",
    "tensor_choices",
    "transfer_alternatives",
    "value_tile_error",
]
