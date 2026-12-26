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

use crate::models::decoder::attention::{Geometry, Head, KvHeads, qwen3};
use crate::models::decoder::form::TokenScaled;
use crate::specialize::attention;
use crate::tensor::memory::{Hbm, Layered, Memory};

pub use channel::*;

type Form = TokenScaled;

// A cluster's half of the feed-forward's hidden features, then their 16th, 32nd and 64th parts.
axes![
    InterHalf = 7168,
    Inter16th = 896,
    Inter32nd = 448,
    Inter64th = 224
];

/// The 8B geometry with Llama 3.1's scaled rotary spectrum and position table.
pub struct Size;
type Original = super::Size<"8B">;

impl Geometry for Size {
    const SIZE: &'static str = "8B";
    const MODEL_TYPE: &'static str = "llama";
    type Queries = <Original as Geometry>::Queries;
    type Hidden = <Original as Geometry>::Hidden;
    type Intermediate = <Original as Geometry>::Intermediate;
    type Vocabulary = <Original as Geometry>::Vocabulary;
    type KvHeads = KvHeads;
    type Groups = <Original as Geometry>::Groups;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = <Original as Geometry>::Norm<W, X>;
    const LAYERS: usize = <Original as Geometry>::LAYERS;
    const EPSILON: usize = <Original as Geometry>::EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl attention::Decode for Size {
    type Rows = <Original as attention::Decode>::Rows;
    type Windows = <Original as attention::Decode>::Windows;
    type Capacity = <Original as attention::Decode>::Capacity;
    type Reach = <Original as attention::Decode>::Reach;
    type Sequences = <Original as attention::Decode>::Sequences;
    type Slots = <Original as attention::Decode>::Slots;
}

impl qwen3::Front for Size {
    type HeadNorm<Norm> = ();

    #[inline]
    fn slice_head_norm<T, U>(_: &(), _: impl FnOnce(&T) -> U) {}
}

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
fn normalize_head<T, G>(_: &mut Device, rows: T, _: &G) -> T {
    rows
}
