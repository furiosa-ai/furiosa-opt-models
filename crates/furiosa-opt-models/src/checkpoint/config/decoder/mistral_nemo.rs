//! What the config of a Mistral-NeMo checkpoint must declare.

use super::dense::{Config, Spectrum, Window};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::common::{projections::Projections, rotary::Rotary};
use crate::checkpoint::config::fixed;
use furiosa_opt_kernels::models::decoder::mistral::{CONFIG, NORM_EPSILON, nemo::THETA};
use furiosa_opt_kernels::tensor::quantization::Quantization;

pub(crate) fn check(source: &Checkpoint) -> Result<(), Error> {
    let config = Config {
        epsilon: NORM_EPSILON,
        tied: false,
        window: Window::Absent,
        rotary: Spectrum::Unscaled,
    };
    let stored = Projections::Stored(Quantization::Fp8Tensor);
    config.check::<CONFIG>(source, stored, &["lm_head"])?;
    // The host computes the rotation of each row by the compiled base.
    Rotary::read(source.config())
        .and_then(|found| fixed("rope_theta", found.theta(), f64::from(THETA)))
        .map_err(|refusal| refusal.at(Checkpoint::CONFIG))
}
