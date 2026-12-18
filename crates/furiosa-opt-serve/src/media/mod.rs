//! Bounded standalone media encoding and remote-input services.

pub(crate) mod encoding;
pub(crate) mod executor;
pub(crate) mod fetch;
pub(crate) mod processor;
mod upload;

pub(crate) use executor::MediaEncoderExecutor;
pub(crate) use fetch::MediaUrlFetcher;

pub(crate) mod h3;
pub(crate) mod video;
