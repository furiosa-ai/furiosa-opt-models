//! Video task execution and artifact packaging for `furiosa-opt-serve`.

pub(crate) mod artifact;
pub(crate) mod executor;
mod h3;
pub(crate) mod layout;

pub(crate) use executor::H3VideoExecutor;
