//! `I / 2` cluster-sharded FP8 gate/up + SwiGLU into paired `O / 2` down projection:
//! - Each cluster owns half of `I` (`0..I/2` on Cluster 0, `I/2..I` on Cluster 1) for `gate_up`
//!   and `swiglu_quant`, keeping `gate` and `up` co-located per slice with `1x` HBM weight reads.
//! - `down_proj` uses single-pass `PairedCluster<O>` (`0..O/2` vs `O/2..O`), eliminating the
//!   second weight pass and all cross-cluster partial-sum reductions across `live = 1..=R`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::ops::linear::rows::dm::{DmHalf2, DmLane8, DmRowGrp8};
use crate::ops::linear::rows::dm_fp8::Fp8Slab;
use crate::ops::linear::rows::{Chunked, KeptOutputs, PassOutputs, QuantizedRows, SliceOutputs};
use crate::tensor::form::grouped::{DefaultTile, PacketBlock, PacketK, PacketOut};

mod act;
mod down;
mod gate_up;

axes![DmRowGrp16 = 16];

/// Generic wrapper selecting `I / 2` cluster-sharded FP8 MLP execution.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Sharded<T>(pub T);

#[derive(Clone, Debug)]
pub(super) struct HalfI<I>(PhantomData<I>);

impl<I: AxisName> AxisName for HalfI<I> {
    const NAME: Ident = Ident::new("ShardedHalfI");
    const SIZE: usize = I::SIZE / 2;
}

#[derive(Clone, Debug)]
pub(super) struct ThirdGuNs<In, I, R>(PhantomData<(In, I, R)>);

impl<In: AxisName, I: AxisName, R: AxisName> AxisName for ThirdGuNs<In, I, R> {
    const NAME: Ident = Ident::new("ShardedThirdGuNs");
    const SIZE: usize = <SliceOutputs<In, super::GateUp<I>, R> as AxisName>::SIZE / 3;
}

#[derive(Clone, Debug)]
pub(super) struct ShardedC0Rows<const N: usize>;

impl<const N: usize> AxisName for ShardedC0Rows<N> {
    const NAME: Ident = Ident::new("ShardedC0Rows");
    const SIZE: usize = N;
}

pub(super) type Hi<I> = Symbol<HalfI<I>>;
pub(super) type TguNs<In, I, R> = Symbol<ThirdGuNs<In, I, R>>;
pub(super) type ClusterI<I> = m![I / ({ Hi<I> })];
pub(super) type Pb<I, O, Tile> = Symbol<PacketBlock<I, O, Tile>>;
pub(super) type Pk<I, O, Tile> = Symbol<PacketK<I, O, Tile>>;
pub(super) type Po<I, O, Tile> = Symbol<PacketOut<I, O, Tile>>;
pub(super) type GuNp<In, I, R> = Symbol<PassOutputs<In, super::GateUp<I>, R>>;
pub(super) type GuNs<In, I, R> = Symbol<SliceOutputs<In, super::GateUp<I>, R>>;
pub(super) type GuNr<In, I, R> = Symbol<KeptOutputs<In, super::GateUp<I>, R>>;
pub(super) type GuKs<In, I, R> = Symbol<Chunked<In, super::GateUp<I>, R>>;
pub(super) type DnKs<I, O, R> = Symbol<Chunked<I, O, R>>;

pub(super) type GuSlices<In, I, R> =
    m![I % ({ Hi<I> }) / ({ GuNs<In, I, R> }), In / ({ GuKs<In, I, R> })];
pub(super) type GuKept<In, I, R, const C0: usize> = m![
    I % ({ Hi<I> }) / ({ GuNs<In, I, R> }),
    I % ({ GuNs<In, I, R> }) / ({ GuNr<In, I, R> }),
    { Symbol<ShardedC0Rows<C0>> } / 8 # DmRowGrp16
];
pub(super) type GuBlockSlices<In, I, R> = m![
    I % ({ Hi<I> }) / ({ GuNs<In, I, R> }),
    I % ({ GuNs<In, I, R> }) / ({ GuNr<In, I, R> }),
    DmRowGrp16
];

/// Prefetched pass-0 (`Gate`) weight slab and per-channel scales sharded across `ClusterI<I>`.
pub struct ShardedGateSlab<
    In: AxisName,
    I: AxisName,
    R: AxisName,
    Chips: M,
    Tile: AxisName = DefaultTile,
> {
    pub(super) codes: DmTensor<
        f8e4m3,
        Chips,
        ClusterI<I>,
        GuSlices<In, I, R>,
        m![
            I % ({ GuNs<In, I, R> }) / ({ Po<In, super::GateUp<I>, Tile> }),
            In % ({ GuKs<In, I, R> }) / ({ Pk<In, super::GateUp<I>, Tile> }),
            I % ({ Po<In, super::GateUp<I>, Tile> }),
            In % ({ Pk<In, super::GateUp<I>, Tile> })
        ],
    >,
    pub(super) scales:
        DmTensor<f32, Chips, ClusterI<I>, GuBlockSlices<In, I, R>, m![I % ({ GuNr<In, I, R> })]>,
}

impl<In: AxisName, I: AxisName, R: AxisName, Chips: M, Tile: AxisName> Default
    for ShardedGateSlab<In, I, R, Chips, Tile>
{
    fn default() -> Self {
        Self {
            codes: DmTensor::new(),
            scales: DmTensor::new(),
        }
    }
}

pub(super) type GuBlockDm<In, I, R, Chips> = DmTensor<
    bf16,
    Chips,
    ClusterI<I>,
    GuBlockSlices<In, I, R>,
    m![DmLane8, I % ({ GuNr<In, I, R> })],
>;

/// DM-resident gate/up outputs sharded across `ClusterI<I>` (`gate` and `up` co-located per slice).
pub struct DmShardedGateUp<In: AxisName, I: AxisName, R: AxisName, Chips: M = m![1]> {
    pub(super) gate: [GuBlockDm<In, I, R, Chips>; 8],
    pub(super) up: [GuBlockDm<In, I, R, Chips>; 8],
}

/// Sharded FP8 SwiGLU activations across `ClusterI<I>`: DM for `live <= 32`, burst HBM for `live > 32`.
pub struct DmShardedActQ<I: AxisName, O: AxisName, R: AxisName, Chips: M = m![1]> {
    pub(super) codes: DmTensor<
        f8e4m3,
        Chips,
        ClusterI<I>,
        m![DmRowGrp8, I % ({ Hi<I> }) / ({ DnKs<I, O, R> })],
        m![R / 128, DmHalf2, DmLane8, I % ({ DnKs<I, O, R> })],
    >,
    pub(super) hbm: QuantizedRows<R, I, 64, Chips>,
    pub(super) scales:
        DmTensor<f32, Chips, ClusterI<I>, m![1 # 256], m![R / 128, DmHalf2, DmRowGrp8, DmLane8]>,
}

/// Prefetched single-pass `PairedCluster<O>` down-projection weight slab (`live <= 128`).
pub(crate) type ShardedDownSlab<I, O, R, Chips, Tile = DefaultTile> = Fp8Slab<I, O, R, Chips, Tile>;
