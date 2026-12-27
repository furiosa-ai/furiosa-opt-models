//! Qwen3-8B FP8 (`W8A8`): the shared channel-scaled decoder over Qwen3's sizes and head norms.
//!
//! - APPROX: the published checkpoint scales its codes by blocks of 128 x 128 and activations by
//!   blocks of 128. A load folds each output row's blocks into the row's largest scale, and a
//!   launch scales a token's activation once.

#![allow(
    clippy::duplicate_mod,
    reason = "device code is compiled for one size and one weight form at a time"
)]

use crate::models::decoder::{catalog::Head, form::BlockScaled};
use crate::modules::attention::NormalizedQkv;
use crate::ops::functional::normalization::RmsNorm;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub, Target, Tdma};
use crate::tensor::{
    memory::{Hbm, Layered},
    parallel::Chip,
};
use crate::{Module, modules::generic::Named};
pub use channel::*;
use furiosa_opt_std::prelude::*;

#[path = "../channel_fp8/mod.rs"]
mod channel;
// Beside the tree, not inside: a kernel is found by its path, which a private module would hide.
#[path = "../serve.rs"]
pub mod serve;

pub type Size = super::Size<"8B">;
type Form = BlockScaled;

// A cluster's half of the feed-forward's hidden features, then their 16th, 32nd and 64th parts.
axes![
    InterHalf = 6144,
    Inter16th = 768,
    Inter32nd = 384,
    Inter64th = 192
];

/// The projections, then the norms of each query and key head.
pub type Qkv<X = Hbm> =
    NormalizedQkv<Projections<X>, Named<"q_norm", Norm<Head, X>>, Named<"k_norm", Norm<Head, X>>>;

/// Down-projection inputs of the `R` rows a register holds, a row group's whole at a time.
type DownRegister<R> = m![R / 8, Intermediate % Inter64th];

/// A head norm's gain beside the rows it scales.
type HeadGain<S> = DmTensor<bf16, Chip, ClQ, S, m![Head]>;

#[inline]
fn projections<const L: usize>(qkv: &Qkv<Layered<L, Hbm>>) -> &Projections<Layered<L, Hbm>> {
    &qkv.projection
}

/// The gains of `layer`'s query and key heads.
#[inline]
fn head_gains<Q: M, K: M, const L: usize>(
    device: &mut Device,
    qkv: &Qkv<Layered<L, Hbm>>,
    layer: usize,
) -> (HeadGain<Q>, HeadGain<K>)
where
    Contramap<HeadGain<Q>, Tdma>:
        for<'a> Module<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGain<Q>>,
    Contramap<HeadGain<K>, Tdma>:
        for<'a> Module<&'a HbmTensor<bf16, Chip, m![Head]>, Output = HeadGain<K>>,
{
    let query = qkv.query_norm.0.weight.tensor.layer(layer);
    let query = Contramap::<HeadGain<Q>, Tdma>::new().forward(device, &query);
    let key = qkv.key_norm.0.weight.tensor.layer(layer);
    let key = Contramap::<HeadGain<K>, Tdma>::new().forward(device, &key);
    (query, key)
}

/// The head norm on `Sub`, beside a contraction.
#[inline]
fn normalize_aside<T, G>(device: &mut Device, rows: T, gain: &G) -> T
where
    Target<RmsNorm<Head, EPSILON, Chip, ()>, T, Direct<Sub>>:
        for<'a> Module<(&'a T, &'a G), Output = T>,
{
    Target::<_, T, Direct<Sub>>::new(RmsNorm::<Head, EPSILON, Chip, ()>::new(()))
        .forward(device, (&rows, gain))
}

#[inline]
fn normalize_head<T, G>(device: &mut Device, rows: T, gain: &G) -> T
where
    RmsNorm<Head, EPSILON, Chip, ()>: for<'a> Module<(&'a T, &'a G), Output = T>,
{
    RmsNorm::<Head, EPSILON, Chip, ()>::new(()).forward(device, (&rows, gain))
}
