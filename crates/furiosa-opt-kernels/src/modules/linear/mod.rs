//! Linear layers: a weight in the form a projection computes with, its optional bias, and the
//! functions each runs over rows on chip or in HBM.

pub use crate::functional::linear::sharded::Sharded;
pub(crate) use affine::Coefficients;
pub use affine::{Affine, HeadWidth};
pub use biased::{Biased, PerHead, Unrounded};
pub use dense::Linear;

mod affine;
mod biased;
mod dense;
pub mod grouped;
pub mod joint;
mod quantized;
pub mod scaled;
