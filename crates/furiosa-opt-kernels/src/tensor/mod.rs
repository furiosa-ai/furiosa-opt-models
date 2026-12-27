//! The tensor vocabulary the ops share: row axes, chip parallelism, mappings between layouts,
//! broadcast scalars, device storage, the KV cache layout and the live rows of a launch.

#![deny(clippy::arbitrary_source_item_ordering)]

pub use crate::modules::attention::cache::blocks as cache;
pub use error::Error;
pub use weight::Weight;

pub mod axis;
mod error;
pub mod live;
pub mod map;
pub mod mapping;
pub mod memory;
pub mod parallel;
pub mod quant;
pub mod scalar;
pub mod weight;
