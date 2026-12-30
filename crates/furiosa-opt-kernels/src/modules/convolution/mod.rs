//! Convolution over frames and images, its transpose, and the resampling between resolutions.

pub use crate::functional::convolution::Coefficients;
pub use crate::functional::convolution::transpose::Coefficients as TransposeCoefficients;
pub use kernel::{Convolution, Flatten, Restore, Transpose, Upsample};
pub use transpose::ConvolutionTranspose;

mod kernel;
mod transpose;
