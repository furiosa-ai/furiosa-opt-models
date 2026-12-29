//! The tensors the ops share: parameters, their quantized forms and memories, the live rows of a
//! launch, the KV cache, broadcast scalars, chips and mappings between layouts.

#![deny(clippy::arbitrary_source_item_ordering)]

use furiosa_opt_std::prelude::{Broadcast, m};

pub use parameter::Parameter;

pub mod cache;
pub mod live;
pub mod mapping;
pub mod memory;
pub mod parallel;
pub mod parameter;
pub mod quantization;
pub mod scalar;

/// The chip mapping of a tensor on one chip.
pub type Chip = m![1];
