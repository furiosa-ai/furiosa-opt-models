//! Llama 3.1 8B FP8 (`W8A8`): the shared channel-scaled decoder over Llama's sizes, whose heads
//! are rotated as projected.
//!
//! - The checkpoint's codes and channel scales load unchanged, and each token's activation is
//!   scaled at launch, as the checkpoint declares.

#![allow(
    clippy::duplicate_mod,
    reason = "device code is compiled for one size and one weight form at a time"
)]

#[path = "../channel_fp8/mod.rs"]
mod channel;
// Beside the tree, not inside: a kernel is found by its path, which a private module would hide.
#[path = "../serve.rs"]
pub mod serve;

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::models::decoder::form::TokenScaled;
use crate::tensor::memory::{Hbm, Layered};

pub use channel::*;

type Form = TokenScaled;

// A cluster's half of the feed-forward's hidden features, then their 16th, 32nd and 64th parts.
axes![
    InterHalf = 7168,
    Inter16th = 896,
    Inter32nd = 448,
    Inter64th = 224
];

pub type Size = super::Size31<"FP8">;

pub type Qkv<X = Hbm> = Projections<X>;

/// Down-projection inputs of the `R` rows a register holds: 224 features are seven flits, which
/// pair across two outputs, so eight row groups share each flit.
type DownRegister<R> = m![
    R / 64,
    Intermediate % Inter64th / 32,
    R / 8 % 8,
    Intermediate % 32
];

/// Llama's heads have no norm.
type HeadGain<S> = PhantomData<S>;

#[inline]
fn projections<const L: usize>(qkv: &Qkv<Layered<L, Hbm>>) -> &Projections<Layered<L, Hbm>> {
    qkv
}

#[inline]
fn head_gains<Q, K, const L: usize>(
    _: &mut Device,
    _: &Qkv<Layered<L, Hbm>>,
    _: usize,
) -> (HeadGain<Q>, HeadGain<K>) {
    (PhantomData, PhantomData)
}

#[inline]
fn normalize_aside<T, G>(_: &mut Device, rows: T, _: &G) -> T {
    rows
}

#[inline]
fn normalize_head<T, G>(_: &mut Device, rows: T, _: &G) -> T {
    rows
}
