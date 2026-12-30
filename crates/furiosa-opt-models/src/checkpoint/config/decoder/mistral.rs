//! What the config of a Mistral 7B checkpoint must declare.

use super::dense::{Config, Spectrum, Window};
use crate::Error;
use crate::checkpoint::View;
use crate::checkpoint::config::common::projections::Projections;
use furiosa_opt_kernels::models::decoder::mistral::paged::{CONFIG, EPSILON};

pub(crate) fn check(source: View<'_>) -> Result<(), Error> {
    let config = Config {
        epsilon: EPSILON,
        tied: false,
        window: Window::Absent,
        rotary: Spectrum::Unscaled,
    };
    config.check::<CONFIG>(source, Projections::Dense, &[])
}
