//! What the config of a Ministral 3 checkpoint must declare.

use super::dense::{Config, Spectrum, Window};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::common::{language::language, projections::Projections};
use furiosa_opt_kernels::models::decoder::mistral3::{CONFIG, EPSILON};

/// Refuses a checkpoint other than of the compiled language model, whose fields nest beside those
/// of an image encoder that the load leaves unread.
pub(crate) fn check(source: &Checkpoint) -> Result<(), Error> {
    let config = Config {
        epsilon: EPSILON,
        tied: false,
        window: Window::Absent,
        rotary: Spectrum::Configured,
    };
    language(source.config())
        .and_then(|text| config.fields::<CONFIG>(&text))
        .map_err(|refusal| refusal.at(Checkpoint::CONFIG))?;
    Projections::Dense.admits(source, &[])
}
