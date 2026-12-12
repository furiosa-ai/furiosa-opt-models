//! Tensor layout and tiling axis definitions for [`BlockLinear`](super::BlockLinear).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;

axes![
    BlkRow = 128,
    Row128 = 128,
    WideRow = 256,
    Cl2 = 2,
    HalfTwo = 2
];

pub(super) type Cl = m![BlkRow / 64];
pub(super) type WideCl = m![Cl2];

/// Per-wave, per-128-K-block FP32 dynamic scales `[Wave, Cl, Kb, BlkRow % 64]` (`256 B` contiguous).
pub type BlockScales<MaxRows, Width, Chips = Chip> =
    HbmTensor<f32, Chips, m![MaxRows / 128, BlkRow / 64, Width / 128, BlkRow % 64]>;

/// Grouped per-wave, per-128-K-block FP32 dynamic scales `[Wave, Groups, Cl, Kb, BlkRow % 64]`.
pub type GroupedBlockScales<MaxRows, Groups, Width, Chips = Chip> =
    HbmTensor<f32, Chips, m![MaxRows / 128, Groups, BlkRow / 64, Width / 128, BlkRow % 64]>;

/// Per-layer `128x128`-blocked FP8 weight `[Layers, Out / 128, In / 128, 128, 128]`.
pub type BlockFp8Weight<Layers, In, Out, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![Layers, Out / 128, In / 128, Out % 128, In % 128]>;

/// Per-layer `128x128` FP32 weight scales `[Layers, Out / 128, In / 128, 1 # 8]`.
pub type BlockFp8Scale<Layers, In, Out, Chips = Chip> =
    HbmTensor<f32, Chips, m![Layers, Out / 128, In / 128, 1 # 8]>;

/// Grouped per-layer `128x128`-blocked FP8 weight `[Layers, Groups, Out / 128, In / 128, 128, 128]`.
pub type GroupedFp8Weight<Layers, Groups, In, Out, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![Layers, Groups, Out / 128, In / 128, Out % 128, In % 128]>;

/// Grouped per-layer `128x128` FP32 weight scales `[Layers, Groups, Out / 128, In / 128, 1 # 8]`.
pub type GroupedFp8Scale<Layers, Groups, In, Out, Chips = Chip> =
    HbmTensor<f32, Chips, m![Layers, Groups, Out / 128, In / 128, 1 # 8]>;

#[derive(Clone, Copy, Debug)]
pub struct BlkPerSl<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for BlkPerSl<In, Out> {
    const NAME: Ident = Ident::new("BlkPerSl");
    const SIZE: usize = {
        let max_nb = 256 / (In::SIZE / 128);
        let out_nb = Out::SIZE / 128;
        if out_nb <= max_nb {
            1
        } else {
            assert!(out_nb.is_multiple_of(max_nb));
            let raw = out_nb / max_nb;
            if raw >= 4 && raw.is_multiple_of(4) {
                4
            } else if raw >= 2 && raw.is_multiple_of(2) {
                2
            } else {
                1
            }
        }
    };
}

#[derive(Clone, Copy, Debug)]
pub struct SlBlock<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for SlBlock<In, Out> {
    const NAME: Ident = Ident::new("SlBlock");
    const SIZE: usize = BlkPerSl::<In, Out>::SIZE * 128;
}

#[derive(Clone, Copy, Debug)]
pub struct ChunkOut<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for ChunkOut<In, Out> {
    const NAME: Ident = Ident::new("ChunkOut");
    const SIZE: usize = {
        let max_nb = 256 / (In::SIZE / 128);
        let out_nb = Out::SIZE / 128;
        let sl_out = if out_nb < max_nb { out_nb } else { max_nb };
        sl_out * SlBlock::<In, Out>::SIZE
    };
}

#[derive(Clone, Copy, Debug)]
pub struct ChunkCount<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for ChunkCount<In, Out> {
    const NAME: Ident = Ident::new("ChunkCount");
    const SIZE: usize = {
        let c = ChunkOut::<In, Out>::SIZE;
        assert!(Out::SIZE.is_multiple_of(c));
        Out::SIZE / c
    };
}

#[derive(Clone, Copy, Debug)]
pub struct LowGrpOut<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for LowGrpOut<In, Out> {
    const NAME: Ident = Ident::new("LowGrpOut");
    const SIZE: usize = if In::SIZE == 1024 {
        SlBlock::<In, Out>::SIZE * 8
    } else {
        ChunkOut::<In, Out>::SIZE
    };
}

#[derive(Clone, Copy, Debug)]
pub struct LowKStep<In>(PhantomData<In>);

impl<In: AxisName> AxisName for LowKStep<In> {
    const NAME: Ident = Ident::new("LowKStep");
    const SIZE: usize = In::SIZE / 8;
}

#[derive(Clone, Copy, Debug)]
pub struct RedRowDiv<In>(PhantomData<In>);

impl<In: AxisName> AxisName for RedRowDiv<In> {
    const NAME: Ident = Ident::new("RedRowDiv");
    const SIZE: usize = if In::SIZE == 1024 { 128 } else { 64 };
}

#[derive(Clone, Copy, Debug)]
pub struct OutRed<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for OutRed<In, Out> {
    const NAME: Ident = Ident::new("OutRed");
    const SIZE: usize = {
        assert!(In::SIZE >= 1024 && In::SIZE <= 8192 && In::SIZE.is_multiple_of(1024));
        let sb = SlBlock::<In, Out>::SIZE;
        if In::SIZE == 1024 {
            sb
        } else {
            let prom = (In::SIZE / 128) / 16;
            assert!(sb.is_multiple_of(prom));
            sb / prom
        }
    };
}

#[derive(Clone, Copy, Debug)]
pub struct BurstRows<In, Out>(PhantomData<(In, Out)>);

impl<In: AxisName, Out: AxisName> AxisName for BurstRows<In, Out> {
    const NAME: Ident = Ident::new("BurstRows");
    const SIZE: usize = {
        let ratio = SlBlock::<In, Out>::SIZE / OutRed::<In, Out>::SIZE;
        assert!(8usize.is_multiple_of(ratio));
        8 / ratio
    };
}

pub(super) type Sl<I, O> =
    m![O % ({ Symbol<ChunkOut<I, O>> }) / ({ Symbol<SlBlock<I, O>> }) # (256 / (I / 128)), I / 128];

pub(super) type RedSl1k<I, O> = m![
    O % ({ Symbol<ChunkOut<I, O>> }) / ({ Symbol<SlBlock<I, O>> }) # 32,
    Row128 % 64 / 8
];

pub(super) type RedSl<I, O> = m![
    O % ({ Symbol<ChunkOut<I, O>> }) / ({ Symbol<SlBlock<I, O>> }) # (256 / (I / 128)),
    Row128 / ({ Symbol<RedRowDiv<I>> }),
    Row128 % 64 / 8,
    O % ({ Symbol<SlBlock<I, O>> }) / ({ Symbol<OutRed<I, O>> })
];

pub(super) type BurstSl<I, O> = m![
    O % ({ Symbol<ChunkOut<I, O>> }) / ({ Symbol<SlBlock<I, O>> }) # (256 / (I / 128)),
    Row128 / ({ Symbol<RedRowDiv<I>> }),
    Row128 % 64 / 8,
    Row128 % 8 / ({ Symbol<BurstRows<I, O>> })
];

pub(super) type LowMcastSl<I, O> = m![
    O % ({ Symbol<ChunkOut<I, O>> }) / ({ Symbol<LowGrpOut<I, O>> }) # 4,
    Row128 % 64 / 8,
    I / ({ Symbol<LowKStep<I>> })
];
