//! Linear layers: a weight in the form a projection computes with, its optional bias, and the
//! functions each runs over rows on chip or in HBM.

pub use crate::functional::attention::full::{Joint, JointWeight};
pub use crate::functional::linear::sharded::Sharded;
pub use dense::{HeadWidth, Linear};

mod dense;
pub mod grouped;
mod scaled;
