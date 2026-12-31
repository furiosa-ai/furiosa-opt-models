//! Linear layers: a weight in the form a projection computes with, its optional bias, and the
//! functions each runs over rows on chip or in HBM.

pub use crate::functional::linear::sharded::Sharded;
pub use affine::{Affine, HeadWidth};
pub use dense::Linear;
pub use heads::PerHead;

mod affine;
mod dense;
pub mod grouped;
mod heads;
pub mod joint;
mod scaled;
