//! What the config of a Llama checkpoint must declare.

use super::dense::{Config, Spectrum, Window};
use crate::Error;
use crate::checkpoint::View;
use crate::checkpoint::config::common::projections::Projections;
use furiosa_opt_kernels::models::decoder::llama::{CONFIG, EPSILON};

/// Refuses `source` unless it is of the compiled size and stores `projections`. Only the compiled
/// quantized forms are of the releases that rescale their rotary spectrum.
pub(crate) fn check(source: View<'_>, projections: Projections) -> Result<(), Error> {
    let (rotary, excluded): (_, &[&str]) = match projections {
        Projections::Dense | Projections::AtLoad => (Spectrum::Unscaled, &[]),
        Projections::Stored(_) => (Spectrum::Configured, &["lm_head"]),
    };
    let config = Config {
        epsilon: EPSILON,
        tied: false,
        window: Window::Absent,
        rotary,
    };
    config.check::<CONFIG>(source, projections, excluded)
}
