//! What the config of a Qwen3 checkpoint must declare.

use super::dense::{Config, Spectrum, Window};
use crate::Error;
use crate::checkpoint::View;
use crate::checkpoint::config::common::projections::Projections;
use furiosa_opt_kernels::models::decoder;
use furiosa_opt_kernels::models::decoder::qwen3::{EPSILON, QWEN3_8B};

/// Refuses `source` unless it is of the size `C` and stores `projections`, the head's among them
/// when they are quantized.
pub(crate) fn check<const C: decoder::Config>(
    source: View<'_>,
    projections: Projections,
) -> Result<(), Error> {
    let config = Config {
        epsilon: EPSILON,
        // Every published size but the largest shares its embedding with its head.
        tied: C.hidden < QWEN3_8B.hidden,
        window: Window::Disabled,
        rotary: Spectrum::Configured,
    };
    config.check::<C>(source, projections, &[])
}
