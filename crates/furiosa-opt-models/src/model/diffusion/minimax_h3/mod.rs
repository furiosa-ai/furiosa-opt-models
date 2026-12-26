//! H3 execution on the pipeline's original four-chip device context.

use crate::checkpoint::LoadError;
pub(crate) use crate::checkpoint::config::kinds::minimax_h3::Inputs;

mod audio;
mod cache;
mod condition;
mod denoiser;
mod flight;
mod layout;
mod memory;
pub(crate) mod metadata;
mod pipeline;
mod request;
pub(crate) mod runtime;
pub(crate) mod text;
mod video;
pub(crate) mod weights;

pub(crate) use runtime::Pipeline;
pub(crate) use weights::Prepared;

fn load_error_to_io(error: LoadError) -> std::io::Error {
    match error {
        LoadError::InvalidData { .. } => {
            std::io::Error::new(std::io::ErrorKind::InvalidData, error)
        }
        LoadError::Unsupported { .. } => {
            std::io::Error::new(std::io::ErrorKind::Unsupported, error)
        }
        other => std::io::Error::other(other),
    }
}
