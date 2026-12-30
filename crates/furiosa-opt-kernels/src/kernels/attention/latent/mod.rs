//! Compressed attention retains one latent vector and a rotary key per cached token.

use crate::primitives::hardware::layout::Single;
use crate::tensor::cache::Block;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Concatenated latent and rotary dimensions.
#[derive(Clone, Debug)]
pub struct Combined<L, R>(PhantomData<(L, R)>);

impl<L: AxisName, R: AxisName> AxisName for Combined<L, R> {
    const NAME: Ident = Ident::new("Combined");
    const SIZE: usize = L::SIZE + R::SIZE;
}

/// Packed per-head nonrotary key and value projection width.
#[derive(Clone, Debug)]
pub struct ProjectionWidth<H, N, V>(PhantomData<(H, N, V)>);

impl<H: AxisName, N: AxisName, V: AxisName> AxisName for ProjectionWidth<H, N, V> {
    const NAME: Ident = Ident::new("ProjectionWidth");
    const SIZE: usize = H::SIZE * (N::SIZE + V::SIZE);
}

pub(crate) type Rows<H, D> = HbmTensor<bf16, m![1], m![H, D]>;

/// Latent and rotary query channels, with one row per query head.
pub type Query<H, L, R> = (Rows<H, L>, Rows<H, R>);

/// Logical token slot within blocked latent storage.
pub type Slot = HbmTensor<i32, m![1], m![Single]>;

/// The first L channels are both the latent key and value; the last R contain the rotary key.
#[derive(DeviceSend)]
pub struct LatentKeyValue<L: AxisName, R: AxisName> {
    pub blocks: Slice<HbmTensor<bf16, m![1], m![Block, { Symbol<Combined<L, R>> }]>>,
}

/// Additive attention bias per logical history token.
pub type Bias = Slice<HbmTensor<f32, m![1], m![Single]>>;

/// Block IDs of a history of at most `T` tokens.
#[derive(Clone, Debug)]
pub struct Table<T>(PhantomData<fn() -> T>);

impl<T: AxisName> AxisName for Table<T> {
    const NAME: Ident = Ident::new("Table");
    const SIZE: usize = T::SIZE.div_ceil(Block::SIZE);
}

/// Block IDs, token count and optional additive mask for a latent attention history.
#[derive(DeviceSend)]
pub struct History<Blocks: AxisName, B = ()> {
    /// Physical block IDs in logical history order; those past the visible tokens are unread.
    pub blocks: HbmTensor<i32, m![1], m![Blocks]>,
    /// Number of logical tokens visible to attention.
    pub length: Slot,
    /// Per-token additive mask, or `()` for an unmasked history.
    pub bias: B,
}
