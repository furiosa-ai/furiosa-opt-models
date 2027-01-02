//! The tensors the functions share: parameters, their quantized forms and memories, the live rows of
//! a launch, the KV cache, scalars and chips, and how any tensor is allocated and viewed.

#![deny(clippy::arbitrary_source_item_ordering)]

use furiosa_opt_std::prelude::{Broadcast, m};

pub use buffer::{alloc, dm, hbm};
pub use furiosa_opt_std::runtime::HbmBuffer as Buffer;
pub use parameter::{Ones, Parameter, Weight};

mod buffer;
pub mod cache;
pub mod layout;
pub mod live;
pub mod memory;
pub mod parameter;
pub mod prelude;
pub mod quantization;
pub mod scalar;
pub mod view;

/// The chip mapping of a tensor on one chip.
pub type Chip = m![1];
