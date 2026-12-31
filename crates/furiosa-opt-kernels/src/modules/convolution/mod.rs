//! Convolution over frames and images, and the resampling between resolutions.

pub use crate::functional::convolution::Coefficients;
pub use kernel::{Convolution, Upsample};

mod kernel;
