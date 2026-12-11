//! K-grouped BF16 coefficients for the register-resident row projection.

use core::borrow::Borrow;
use core::marker::PhantomData;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::form::Weight;
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;

/// Default row tile height for K-grouped BF16 coefficients.
pub type DefaultTile = crate::tensor::axis::Rows<256>;

/// Output block height dividing a slice's outputs and at most 32.
#[derive(Clone, Debug)]
pub struct Block<In, Out, Tile = DefaultTile>(PhantomData<(In, Out, Tile)>);

impl<In: AxisName, Out: AxisName, Tile: AxisName> AxisName for Block<In, Out, Tile> {
    const NAME: Ident = Ident::new("RowOutBlock");
    const SIZE: usize = {
        let outputs =
            crate::specialize::contraction::RowConfig::new(In::SIZE, Out::SIZE, Tile::SIZE)
                .outputs(Tile::SIZE);
        if outputs.is_multiple_of(32) {
            32
        } else if outputs.is_multiple_of(16) {
            16
        } else {
            8
        }
    };
}

/// Coefficients grouped as [`Block`] outputs by one K group of the `Tile`-row tile.
pub type Layout<In, Out, Tile = DefaultTile> = m![
    Out / ({ Symbol<Block<In, Out, Tile>> }),
    In / ({ Symbol<Chunk<In, Out, Tile>> }),
    Out % ({ Symbol<Block<In, Out, Tile>> }),
    In % ({ Symbol<Chunk<In, Out, Tile>> })
];

/// Output rows grouped per FP8 packet block: [`Block`] by default, doubled while a block's bytes
/// stay off a 256-byte HBM burst boundary and the slice outputs divide it.
#[derive(Clone, Debug)]
pub struct PacketBlock<In, Out, Tile = DefaultTile>(PhantomData<(In, Out, Tile)>);

impl<In: AxisName, Out: AxisName, Tile: AxisName> AxisName for PacketBlock<In, Out, Tile> {
    const NAME: Ident = Ident::new("PacketBlock");
    const SIZE: usize = {
        let cfg = crate::specialize::contraction::RowConfig::new(In::SIZE, Out::SIZE, Tile::SIZE);
        let chunk = In::SIZE / cfg.parts;
        let slice_out = cfg.outputs(Tile::SIZE);
        let mut block = Block::<In, Out, Tile>::SIZE;
        while !(block * chunk).is_multiple_of(256) && slice_out.is_multiple_of(block * 2) {
            block *= 2;
        }
        block
    };
}

/// Innermost K elements per contiguous E4M3 fetch packet: 32 for full-rate W8A8 when
/// `Chunk % 32 == 0`, 8 for W8A8 when `Chunk % 8 == 0`, else 4 for W8A16 table lookup.
#[derive(Clone, Debug)]
pub struct PacketK<In, Out, Tile = DefaultTile>(PhantomData<(In, Out, Tile)>);

impl<In: AxisName, Out: AxisName, Tile: AxisName> AxisName for PacketK<In, Out, Tile> {
    const NAME: Ident = Ident::new("PacketK");
    const SIZE: usize = if Chunk::<In, Out, Tile>::SIZE.is_multiple_of(32) {
        32
    } else if Chunk::<In, Out, Tile>::SIZE.is_multiple_of(8) {
        8
    } else {
        4
    };
}

/// Output rows grouped per E4M3 fetch packet: 2 for 32-element K packets (64 B fetch), else 8.
#[derive(Clone, Debug)]
pub struct PacketOut<In, Out, Tile = DefaultTile>(PhantomData<(In, Out, Tile)>);

impl<In: AxisName, Out: AxisName, Tile: AxisName> AxisName for PacketOut<In, Out, Tile> {
    const NAME: Ident = Ident::new("PacketOut");
    const SIZE: usize = if PacketK::<In, Out, Tile>::SIZE == 32 {
        2
    } else {
        8
    };
}

/// E4M3 coefficients grouped by 256-byte-aligned output block and K group, with fetch packets
/// contiguous.
pub type Packets<In, Out, Tile = DefaultTile> = m![
    Out / ({ Symbol<PacketBlock<In, Out, Tile>> }),
    In / ({ Symbol<Chunk<In, Out, Tile>> }),
    Out % ({ Symbol<PacketBlock<In, Out, Tile>> }) / ({ Symbol<PacketOut<In, Out, Tile>> }),
    In % ({ Symbol<Chunk<In, Out, Tile>> }) / ({ Symbol<PacketK<In, Out, Tile>> }),
    Out % ({ Symbol<PacketOut<In, Out, Tile>> }),
    In % ({ Symbol<PacketK<In, Out, Tile>> })
];

/// Features of one K group in the packed `Tile`-row projection's weight.
#[derive(Clone, Debug)]
pub struct Chunk<In, Out, Tile = DefaultTile>(PhantomData<(In, Out, Tile)>);

impl<In: AxisName, Out: AxisName, Tile: AxisName> AxisName for Chunk<In, Out, Tile> {
    const NAME: Ident = Ident::new("RowChunk");
    const SIZE: usize = In::SIZE
        / crate::specialize::contraction::RowConfig::new(In::SIZE, Out::SIZE, Tile::SIZE).parts;
}

/// BF16 coefficients packed by output block and K group, held as `T`, owned or borrowed.
/// Checkpoint matrices retain their logical [Out, In] shape; packing preserves every BF16 bit.
#[derive(DeviceSend, Load, Residency)]
#[load(tree)]
#[residency(children(T))]
pub struct Grouped<
    In: AxisName,
    Out: AxisName,
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, Layout<In, Out>>,
    Tile: AxisName = DefaultTile,
> {
    #[load(rename = "")]
    #[residency(transparent)]
    weight: T,
    shape: PhantomData<fn() -> (In, Out, Chips, Tile)>,
}

impl<In: AxisName, Out: AxisName, Chips: M, T, Tile: AxisName> Grouped<In, Out, Chips, T, Tile> {
    /// Retain an already packed matrix without copying it.
    pub fn new(weight: Weight<Layout<In, Out, Tile>, Chips, T>) -> Self {
        Self {
            weight: weight.into_tensor(),
            shape: PhantomData,
        }
    }

    /// Repack a host `[Out, In]` BF16 matrix into this grouped layout without altering any bit.
    pub fn pack(
        host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
    ) -> HostTensor<bf16, m![{ Chips }, { Layout<In, Out, Tile> }]> {
        pack_tile::<In, Out, Chips, Tile>(host)
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, T, Tile: AxisName> Grouped<In, Out, Chips, T, Tile>
where
    T: Borrow<HbmTensor<bf16, Chips, Layout<In, Out, Tile>>>,
{
    /// The packed coefficients of this projection.
    pub fn tensor(&self) -> &HbmTensor<bf16, Chips, Layout<In, Out, Tile>> {
        self.weight.borrow()
    }
}

/// Strictly read an ordinary checkpoint matrix and pack it before upload.
impl<'a, In: AxisName, Out: AxisName, Chips: M + 'static, T, Tile: AxisName + 'static>
    Load<&'a Checkpoint> for Grouped<In, Out, Chips, T, Tile>
where
    T: Load<HostTensor<bf16, m![{ Chips }, { Layout<In, Out, Tile> }]>>,
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.compare(from)?;
            let host = from.host::<bf16, m![Out, In], m![{ Chips }, { m![Out, In] }]>(cx)?;
            T::load(cx, pack_tile::<In, Out, Chips, Tile>(host)).map(|weight| Self {
                weight,
                shape: PhantomData,
            })
        })
    }
}

impl<In: AxisName, Out: AxisName, Chips: M + 'static, T, Tile: AxisName + 'static>
    Load<HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>> for Grouped<In, Out, Chips, T, Tile>
where
    T: Load<HostTensor<bf16, m![{ Chips }, { Layout<In, Out, Tile> }]>>,
{
    fn load(
        context: &mut Context<'_>,
        host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
    ) -> Result<Self, LoadError> {
        T::load(context, pack_tile::<In, Out, Chips, Tile>(host)).map(|weight| Self {
            weight,
            shape: PhantomData,
        })
    }
}

/// Pack a converted matrix and write the held tensor's existing storage.
impl<'t, In: AxisName, Out: AxisName, Chips: M + 'static, T, Tile: AxisName + 'static>
    Load<(
        &'t mut Grouped<In, Out, Chips, T, Tile>,
        HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
    )> for &'t mut Grouped<In, Out, Chips, T, Tile>
where
    for<'u> &'u mut T: Load<(
        &'u mut T,
        HostTensor<bf16, m![{ Chips }, { Layout<In, Out, Tile> }]>,
    )>,
{
    fn load(
        context: &mut Context<'_>,
        (into, host): (
            &'t mut Grouped<In, Out, Chips, T, Tile>,
            HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
        ),
    ) -> Result<Self, LoadError> {
        <&mut T as Load<_>>::load(
            context,
            (&mut into.weight, pack_tile::<In, Out, Chips, Tile>(host)),
        )?;
        Ok(into)
    }
}

/// Pack a checkpoint update and write the existing allocation, preserving ties.
impl<'t, 's, In: AxisName, Out: AxisName, Chips: M + 'static, T, Tile: AxisName + 'static>
    Load<(&'t mut Grouped<In, Out, Chips, T, Tile>, &'s Checkpoint)>
    for &'t mut Grouped<In, Out, Chips, T, Tile>
where
    for<'u> &'u mut T: Load<(
        &'u mut T,
        HostTensor<bf16, m![{ Chips }, { Layout<In, Out, Tile> }]>,
    )>,
{
    fn load(
        context: &mut Context<'_>,
        (into, from): (&'t mut Grouped<In, Out, Chips, T, Tile>, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.rule(
                |cx| {
                    cx.compare(from)?;
                    let host =
                        from.host::<bf16, m![Out, In], m![{ Chips }, { m![Out, In] }]>(cx)?;
                    Ok(pack_tile::<In, Out, Chips, Tile>(host))
                },
                |cx, host| <&mut T as Load<_>>::load(cx, (&mut into.weight, host)).map(drop),
            )
        })?;
        Ok(into)
    }
}

/// Only the storage layout changes: all BF16 bit patterns survive the transpose.
#[cfg(test)]
pub(crate) fn pack<In: AxisName, Out: AxisName, Chips: M>(
    host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
) -> HostTensor<bf16, m![{ Chips }, { Layout<In, Out> }]> {
    pack_tile::<In, Out, Chips, DefaultTile>(host)
}

fn pack_tile<In: AxisName, Out: AxisName, Chips: M, Tile: AxisName>(
    host: HostTensor<bf16, m![{ Chips }, { m![Out, In] }]>,
) -> HostTensor<bf16, m![{ Chips }, { Layout<In, Out, Tile> }]> {
    let block = Block::<In, Out, Tile>::SIZE;
    let chunk = Chunk::<In, Out, Tile>::SIZE;
    let parts = In::SIZE / chunk;
    let out_blocks = Out::SIZE / block;
    if !Out::SIZE.is_multiple_of(block) || !In::SIZE.is_multiple_of(chunk) {
        let matrix = Tensor::<bf16, m![{ Chips }, { m![Out, In] }]>::from_vec(host.into_vec());
        let packed = matrix.transpose::<m![{ Chips }, { Layout<In, Out, Tile> }]>(false);
        return HostTensor::from_vec(packed.into_vec());
    }
    let src = host.into_vec();
    let total = src.len();
    let mut dst = vec![bf16::from_bits(0); total];
    let block_elems = parts * block * chunk;
    let total_blocks = Chips::SIZE * out_blocks;
    let copy_blocks = |dst_slice: &mut [bf16], start_block: usize| {
        for (local_b, blk) in dst_slice.chunks_exact_mut(block_elems).enumerate() {
            let g_blk = start_block + local_b;
            let chip = g_blk / out_blocks;
            let ob = g_blk % out_blocks;
            let src_base = (chip * Out::SIZE + ob * block) * In::SIZE;
            for part in 0..parts {
                let dst_part = &mut blk[part * block * chunk..][..block * chunk];
                let part_off = part * chunk;
                for r in 0..block {
                    let s = src_base + r * In::SIZE + part_off;
                    dst_part[r * chunk..][..chunk].copy_from_slice(&src[s..s + chunk]);
                }
            }
        }
    };
    if total >= (2 << 20) && total_blocks >= 16 {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let blocks_per = total_blocks.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, slice) in dst.chunks_mut(blocks_per * block_elems).enumerate() {
                let start = t * blocks_per;
                scope.spawn(move || copy_blocks(slice, start));
            }
        });
    } else {
        copy_blocks(&mut dst, 0);
    }
    HostTensor::from_vec(dst)
}

/// Repack `[Out, In]` E4M3 coefficients into [`Packets`] across output blocks of height
/// [`PacketBlock`].
pub fn pack_packets<In: AxisName, Out: AxisName, Chips: M, Tile: AxisName>(
    host: HostTensor<f8e4m3, m![{ Chips }, { m![Out, In] }]>,
) -> HostTensor<f8e4m3, m![{ Chips }, { Packets<In, Out, Tile> }]> {
    let block = PacketBlock::<In, Out, Tile>::SIZE;
    let chunk = Chunk::<In, Out, Tile>::SIZE;
    let pk = PacketK::<In, Out, Tile>::SIZE;
    let po = PacketOut::<In, Out, Tile>::SIZE;
    let parts = In::SIZE / chunk;
    let out_blocks = Out::SIZE / block;
    let out_groups = block / po;
    let k_packets = chunk / pk;
    let pkt_elems = po * pk;
    let src = host.into_vec();
    let total = src.len();
    let mut dst = vec![f8e4m3::from_f32(0.0); total];
    let block_elems = parts * block * chunk;
    let total_blocks = Chips::SIZE * out_blocks;
    let copy_blocks = |dst_slice: &mut [f8e4m3], start_block: usize| {
        for (local_b, blk) in dst_slice.chunks_exact_mut(block_elems).enumerate() {
            let g_blk = start_block + local_b;
            let chip = g_blk / out_blocks;
            let ob = g_blk % out_blocks;
            let src_base = (chip * Out::SIZE + ob * block) * In::SIZE;
            for part in 0..parts {
                let dst_part = &mut blk[part * block * chunk..][..block * chunk];
                let part_off = part * chunk;
                for og in 0..out_groups {
                    for q in 0..k_packets {
                        let dst_pkt =
                            &mut dst_part[(og * k_packets + q) * pkt_elems..][..pkt_elems];
                        let k_off = part_off + q * pk;
                        for r in 0..po {
                            let s = src_base + (og * po + r) * In::SIZE + k_off;
                            dst_pkt[r * pk..][..pk].copy_from_slice(&src[s..s + pk]);
                        }
                    }
                }
            }
        }
    };
    if total >= (2 << 20) && total_blocks >= 16 {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let blocks_per = total_blocks.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, slice) in dst.chunks_mut(blocks_per * block_elems).enumerate() {
                let start = t * blocks_per;
                scope.spawn(move || copy_blocks(slice, start));
            }
        });
    } else {
        copy_blocks(&mut dst, 0);
    }
    HostTensor::from_vec(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_preserves_coefficients_on_each_chip() {
        axes![In = 128, Out = 2048];
        type Chips = m![2];
        let original: Vec<bf16> = (0..2 * In::SIZE * Out::SIZE)
            .map(|i| bf16::from_bits(i.wrapping_mul(40503) as u16))
            .collect();
        let packed = pack::<In, Out, Chips>(HostTensor::from_vec(original.clone()));
        let packed =
            Tensor::<bf16, m![{ Chips }, { Layout<In, Out> }]>::from_vec(packed.into_vec());
        let restored = packed
            .transpose::<m![{ Chips }, { m![Out, In] }]>(false)
            .into_vec();
        assert!(
            original
                .iter()
                .zip(restored)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
