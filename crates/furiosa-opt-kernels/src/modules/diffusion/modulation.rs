//! The norm that the condition of a modulated block shifts and scales.

use furiosa_opt_std::prelude::*;

/// Apply affine-free layer norm, then multiply by `1 + scale` and add shift.
#[derive(DeviceSend)]
pub struct AdaptiveNorm {
    /// Stabilizer added to the normalization variance.
    pub epsilon: HbmTensor<f32, m![1], m![1]>,
}
