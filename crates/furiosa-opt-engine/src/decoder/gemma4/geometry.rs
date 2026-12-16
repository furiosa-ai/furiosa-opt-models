//! Type-level cache operand geometry for Gemma 4.

use super::{super::Tables as TableCount, BatchRows};
pub(super) use furiosa_opt_models::models::decoder::attention::gemma4::{
    full::{Rotated as FullCoordinates, Windows as FullWindows},
    sliding::{Head as SlidingCoordinates, Windows as SlidingWindows},
};
use furiosa_opt_std::prelude::*;

axes![CacheWindow = 512];

/// The launch block table for the model's full-attention window count.
pub(super) type Tables = TableCount<BatchRows, FullWindows>;
