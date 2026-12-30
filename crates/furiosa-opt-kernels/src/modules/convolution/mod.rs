//! Convolution over frames and images, its transpose, and the resampling between resolutions.

pub use kernel::{Convolution, Flatten, Restore, Transpose, Upsample};
pub use transpose::ConvolutionTranspose;

mod kernel;
mod transpose;
