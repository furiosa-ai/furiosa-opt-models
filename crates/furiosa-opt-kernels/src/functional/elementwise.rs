//! Arithmetic of one element: sums, products, clamps and casts.

pub(crate) use crate::kernels::activation::elementwise::Rows;
pub use crate::kernels::activation::elementwise::{Part, Window};

pub mod add {
    pub(crate) use crate::kernels::activation::elementwise::add::{add, add_pair};
    pub use crate::kernels::activation::elementwise::add::{
        add_elements, add_gated, add_spread, add_views,
    };
}

pub mod cast {
    pub(crate) use crate::kernels::activation::elementwise::cast::ConvertTo;
    pub use crate::kernels::activation::elementwise::cast::convert_rows;
}

pub mod clamp {
    pub use crate::kernels::activation::elementwise::clamp::clamp;
}

pub mod lerp {
    pub use crate::kernels::activation::elementwise::lerp::{Weight, lerp};
}

pub mod multiply {
    pub(crate) use crate::kernels::activation::elementwise::multiply::scale_elements;
    pub use crate::kernels::activation::elementwise::multiply::{multiply, multiply_rows};
}

pub mod rescale {
    pub use crate::kernels::activation::elementwise::rescale::denormalize;
}
