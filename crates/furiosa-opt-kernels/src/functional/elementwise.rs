//! Arithmetic of one element: sums, products, clamps and casts.

pub(crate) use crate::kernels::activation::elementwise::Rows;
pub use crate::kernels::activation::elementwise::{Part, Window};

pub mod add {
    pub use crate::kernels::activation::elementwise::add::{add, add_rows, add_views, addcmul};
    pub(crate) use crate::kernels::activation::elementwise::add::{add_tile, add_window};
}

pub mod cast {
    pub(crate) use crate::kernels::activation::elementwise::cast::CastTo;
    pub use crate::kernels::activation::elementwise::cast::cast;
}

pub mod clamp {
    pub use crate::kernels::activation::elementwise::clamp::clamp;
}

pub mod lerp {
    pub use crate::kernels::activation::elementwise::lerp::{Weight, lerp};
}

pub mod multiply {
    pub(crate) use crate::kernels::activation::elementwise::multiply::mul_scalar;
    pub use crate::kernels::activation::elementwise::multiply::{mul, mul_rows};
}

pub mod rescale {
    pub use crate::kernels::activation::elementwise::rescale::denormalize;
}
