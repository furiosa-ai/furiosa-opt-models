//! Linear layers: a weight in the form a projection computes with, its optional bias, and the
//! functions each runs over rows on chip or in HBM.

pub use crate::functional::attention::full::Joint;
pub use dense::{HeadWidth, JointWeight, Linear};

mod dense;
