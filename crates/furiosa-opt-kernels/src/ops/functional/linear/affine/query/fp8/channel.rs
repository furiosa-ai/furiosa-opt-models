//! Channel-scaled FP8 head projections' stored weights.

use super::*;
use crate::tensor::form::fp8::{Channel, Rows as StoredRows};

pub type WeightsIn<Hidden, Heads, Head, X = Hbm> = StoredRows<
    m![Hidden],
    m![Heads, Head],
    StoredIn<Hidden, Heads, Head, X>,
    HeadScalesIn<Heads, Head, bf16, X>,
    Channel,
>;
