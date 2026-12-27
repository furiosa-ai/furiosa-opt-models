//! What a causal prompt chunk reads besides the cache: its counts, block offsets and positions.

use std::io;
use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBufferSlice};

use crate::Module;
use crate::tensor::cache::Block;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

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
    pub rows: Value<Chips>,
    pub history: Value<Chips>,
    pub blocks: BlockTable<W, Chips>,
    pub positions: PositionTable<W, Chips>,
}

/// The position table every launch's [`CausalChunkPages`] shares.
pub struct CausalChunkMasks<W> {
    positions: HbmBuffer,
    windows: PhantomData<fn() -> W>,
}

impl<W: AxisName> CausalChunkMasks<W> {
    pub async fn new(device: &mut Device) -> io::Result<Self> {
        let positions: Vec<i32> = (0..Reach::<W>::SIZE as i32).collect();
        Ok(Self {
            positions: upload(device, &positions, positions.len()).await?,
            windows: PhantomData,
        })
    }
}

/// Copies `words` to the front of a `len`-word buffer on every chip.
async fn upload(device: &mut Device, words: &[i32], len: usize) -> io::Result<HbmBuffer> {
    let mut words = words.to_vec();
    words.resize(len, 0);
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let chips = usize::from(device.topology().chips);
    HostBufferSlice::from(&bytes.repeat(chips)[..])
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

fn tensor<Chips: M, E: M>(buffer: HbmBuffer) -> io::Result<HbmTensor<i32, Chips, E>> {
    HbmTensor::try_from(buffer).map_err(io::Error::other)
}

impl<W: AxisName, Chips: M + 'static> CausalChunkPages<W, Chips> {
    /// Stages `rows` prompt rows after `history` cached ones, whose blocks start at `blocks`.
    pub async fn upload(
        device: &mut Device,
        masks: &CausalChunkMasks<W>,
        rows: usize,
        history: usize,
        blocks: &[i32],
    ) -> io::Result<Self> {
        let positions = masks.positions.alias(..).map_err(io::Error::other)?;
        Ok(Self {
            rows: tensor(upload(device, &[rows as i32], 1).await?)?,
            history: tensor(upload(device, &[history as i32], 1).await?)?,
            blocks: tensor(upload(device, blocks, Reach::<W>::SIZE / Block::SIZE).await?)?,
            positions: tensor(positions)?,
        })
    }

    pub async fn empty(device: &mut Device, masks: &CausalChunkMasks<W>) -> io::Result<Self> {
        Self::upload(device, masks, 0, 0, &[]).await
    }
}

/// Loads positions `at..at + X` into the slices `Dst` names by `X`.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct LandPositions<X, Dst>(PhantomData<fn() -> (X, Dst)>);

impl<X, Dst> LandPositions<X, Dst> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<X, Dst> Default for LandPositions<X, Dst> {
    fn default() -> Self {
        Self::new()
    }
}

impl<W: AxisName, Chips: M + 'static, X: AxisName, C: M, S: M, E: M>
    Module<(&PositionTable<W, Chips>, usize)> for LandPositions<X, DmTensor<i32, Chips, C, S, E>>
{
    type Output = DmTensor<i32, Chips, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (table, at): (&PositionTable<W, Chips>, usize),
    ) -> Self::Output {
        const { assert!(matches!(X::SIZE, 256 | 512 | 1024 | 2048)) };
        if const { X::SIZE == 256 } {
            window::<W, Chips, X, 256>(table, at).to_dm(&mut device.tdma)
        } else if const { X::SIZE == 512 } {
            window::<W, Chips, X, 512>(table, at).to_dm(&mut device.tdma)
        } else if const { X::SIZE == 1024 } {
            window::<W, Chips, X, 1024>(table, at).to_dm(&mut device.tdma)
        } else {
            window::<W, Chips, X, 2048>(table, at).to_dm(&mut device.tdma)
        }
    }
}

fn window<W: AxisName, Chips: M + 'static, X: AxisName, const N: usize>(
    table: &PositionTable<W, Chips>,
    at: usize,
) -> HbmTensorView<'_, i32, Chips, m![{ Symbol<X> } # ({ Symbol<Reach<W>> })]> {
    type P<W> = m![{ Symbol<Reach<W>> }];
    // SAFETY: names the `N == X` tiled positions by `X`.
    unsafe {
        table
            .view()
            .tile::<P<W>, N, m![{ P<W> } = { N } # ({ P<W> })]>(at)
            .reshape::<Chips, m![{ Symbol<X> } # ({ P<W> })]>()
    }
}
