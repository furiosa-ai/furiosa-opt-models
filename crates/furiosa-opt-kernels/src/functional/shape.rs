//! Tensors under other axes, and rows packed by the span of a launch they fill.

pub use crate::kernels::shape::{Sum, reshape, reshape_on_chip, reshape_owned};

pub mod packed {
    pub use crate::kernels::shape::packed::{
        RowInputs, RowLayout, Rows, Span, Timestep, join_rows, trim,
    };
    pub(crate) use crate::kernels::shape::packed::{read_span, write_span};
}
