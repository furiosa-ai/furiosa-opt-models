//! The tensors the functions share: parameters, their quantized forms and memories, the live rows of
//! a launch, the KV cache, scalars and chips.

#![deny(clippy::arbitrary_source_item_ordering)]

use furiosa_opt_std::prelude::{Broadcast, m};

pub use parameter::Parameter;

pub mod cache;
pub mod live;
pub mod memory;
pub mod parallel;
pub mod parameter;
pub mod quantization;
/// One value on every chip.
pub mod scalar {
    use furiosa_opt_std::prelude::*;

    use super::Chip;

    /// A norm's epsilon, an attention scale or a learned gate.
    pub type Scalar<D, Chip = m![1]> = HbmTensor<D, Chip, m![1]>;

    /// A row index or a position.
    pub type Value<Chips = Chip> = HbmTensor<i32, Chips, m![1]>;
}

/// The chip mapping of a tensor on one chip.
pub type Chip = m![1];
