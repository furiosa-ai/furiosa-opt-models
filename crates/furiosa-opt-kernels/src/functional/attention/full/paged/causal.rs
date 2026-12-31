//! What a causal prompt chunk reads besides the cache: its counts, block offsets and positions.

use crate::primitives::contramap::upload;
use crate::tensor::Chip;
use crate::tensor::cache::Block;
use crate::tensor::scalar::Index;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use std::io;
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
pub struct CausalChunkMasks<W: AxisName, Chips: M = Chip> {
    positions: HbmBuffer,
    table: PhantomData<fn() -> PositionTable<W, Chips>>,
}

impl<W: AxisName, Chips: M> CausalChunkMasks<W, Chips> {
    pub async fn new(device: &mut Device) -> io::Result<Self> {
        let positions: PositionTable<W, Chips> = land(device, 0..Reach::<W>::SIZE as i32).await?;
        Ok(Self {
            positions: positions.into_buffer(),
            table: PhantomData,
        })
    }
}

impl<W: AxisName, Chips: M + 'static> CausalChunkPages<W, Chips> {
    /// Stages `rows` prompt rows after `history` cached ones, whose blocks start at `blocks`.
    pub async fn upload(
        device: &mut Device,
        masks: &CausalChunkMasks<W, Chips>,
        rows: usize,
        history: usize,
        blocks: &[i32],
    ) -> io::Result<Self> {
        let mut blocks = blocks.to_vec();
        blocks.resize(Reach::<W>::SIZE / Block::SIZE, 0);
        let positions = masks.positions.alias(..).map_err(io::Error::other)?;
        Ok(Self {
            rows: land(device, [rows as i32]).await?,
            history: land(device, [history as i32]).await?,
            blocks: land(device, blocks).await?,
            positions: HbmTensor::try_from(positions).map_err(io::Error::other)?,
        })
    }

    pub async fn empty(
        device: &mut Device,
        masks: &CausalChunkMasks<W, Chips>,
    ) -> io::Result<Self> {
        Self::upload(device, masks, 0, 0, &[]).await
    }
}

/// Places `words` on every chip.
async fn land<Chips: M, E: M>(
    device: &mut Device,
    words: impl IntoIterator<Item = i32>,
) -> io::Result<HbmTensor<i32, Chips, E>> {
    upload(device, &HostTensor::<i32, E>::from_vec(words))
        .await
        .map_err(io::Error::other)
}
