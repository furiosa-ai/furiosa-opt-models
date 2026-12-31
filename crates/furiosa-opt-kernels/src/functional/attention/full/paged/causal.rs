//! What a causal prompt chunk reads besides the cache: its counts, block offsets and positions.

use crate::tensor::{Chip, cache::Block, prelude::*, scalar::Index};
use std::marker::PhantomData;

/// The positions of `W` windows of 512 keys.
#[derive(Clone, Debug)]
pub struct Reach<W>(PhantomData<fn() -> W>);

impl<W: AxisName> AxisName for Reach<W> {
    const NAME: Ident = Ident::new("Reach");
    const SIZE: usize = W::SIZE * 512;
}

/// Byte offset of each cache block a chunk reads, in key order.
pub type BlockTable<W, Chips> = HbmTensor<i32, Chips, m![{ Symbol<Reach<W>> } / Block]>;

/// The positions `0..W * 512` in order.
pub type PositionTable<W, Chips> = HbmTensor<i32, Chips, m![{ Symbol<Reach<W>> }]>;

/// What the host stages for one causal prompt chunk over at most `W` windows of 512 keys.
#[derive(DeviceSend)]
pub struct CausalChunkPages<W: AxisName, Chips: M + 'static = Chip> {
    pub rows: Index<Chips>,
    pub history: Index<Chips>,
    pub blocks: BlockTable<W, Chips>,
    pub positions: PositionTable<W, Chips>,
}

/// The position table every launch's [`CausalChunkPages`] shares.
#[derive(DeviceSend)]
pub struct CausalChunkMasks<W: AxisName, Chips: M + 'static = Chip> {
    pub positions: PositionTable<W, Chips>,
}
