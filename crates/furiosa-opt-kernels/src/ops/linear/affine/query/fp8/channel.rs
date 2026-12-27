//! Channel-scaled FP8 head projections' stored weights.

use super::*;
use crate::tensor::quant::fp8::{Channel, ChannelScaled};

pub type WeightsIn<Hidden, Heads, Head, X = Hbm> = ChannelScaled<
    m![Hidden],
    m![Heads, Head],
    StoredIn<Hidden, Heads, Head, X>,
    HeadScalesIn<Heads, Head, bf16, X>,
    Channel,
>;
