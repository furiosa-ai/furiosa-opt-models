//! Wan T2V components and checkpoint input/weight selection.

use crate::load::{Checkpoint, Context, LoadError};
use crate::tensor::parallel::{Parallel, Parallelism};
use furiosa_opt_std::prelude::*;
use std::io;

pub use inputs::{Experts, Inputs, Weights};
pub mod denoiser;
mod inputs;
pub mod sampling;
pub mod text;
pub mod video;

/// Shared four-chip placement for the transformer, prompt encoder and decoder.
pub type Chips = <Parallel<4> as Parallelism>::Chip;
const PATCH: [usize; 3] = [1, 2, 2];

/// Read a checkpoint matrix with axes S in order E, then give its contiguous
/// axes their model names R. Only E changes the order of the elements.
fn reordered<D: MaterializableScalar, S: M, E: M, R: M>(
    cx: &mut Context<'_>,
    source: &Checkpoint,
) -> Result<HostTensor<D, R>, LoadError> {
    cx.compare(source)?;
    let host = source.host::<D, S, E>(cx)?;
    HostTensor::try_from(host.into_buffer()).map_err(|error| LoadError::InvalidData {
        name: cx.name(),
        reason: error.to_string(),
    })
}

fn located(name: &str, error: io::Error) -> LoadError {
    let name = name.into();
    let reason = error.to_string();
    match error.kind() {
        io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
        _ => LoadError::InvalidData { name, reason },
    }
}
