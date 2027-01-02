//! The language of tensor types: mappings, the carriers they lay out, scalars and the device; and
//! what a caller names of a computation, how values combine or compare.
//!
//! A pass's operands and stages are not here: the [`primitives`](crate::primitives) hold them.

pub use super::layout::Cells;
pub use furiosa_opt_std::prelude::{
    AxisName, Broadcast, ConstMapping, Count, Factor, Ident, Identity, M, Modulo, Padding,
    PaddingKind, Pair, Resize, Stride, Symbol, axes, m,
};
pub use furiosa_opt_std::prelude::{Cmp, ReduceOp};
pub use furiosa_opt_std::prelude::{Device, DeviceSend, Topology, Tu, TuContext, device, unroll};
pub use furiosa_opt_std::prelude::{
    DmTensor, DmTensorView, DmTensorViewMut, HbmTensor, HbmTensorView, HbmTensorViewMut,
    HostTensor, Slice, SpmTensor, TrfTensor, VrfTensor,
};
pub use furiosa_opt_std::prelude::{
    MaterializableScalar, Scalar, bf16, f4e2m1, f8e4m3, f8e5m2, i4,
};
