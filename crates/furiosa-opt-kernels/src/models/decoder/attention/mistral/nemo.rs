//! Mistral-NeMo 12B FP8 step on two chips: decode rows by tile, prompt chunks by fills of 256 rows.

use furiosa_opt_std::prelude::*;

use super::{
    Groups, Head, Hidden, Intermediate, KvHeads, LAYERS, NORM_EPSILON, Queries, SCORE_SCALE,
    Vocabulary,
};
use crate::Module;
use crate::ops::{
    attention::full::paged::{
        CausalAttend, CausalChunkPages, Items, ItemsShape, LayerPool, PagedItems, ReadItemsShape,
        Records, Waves, WideTime128,
    },
    index::scatter::Scatter,
    linear::{contract::Contract, scale::Encode},
    method::{Direct, Main, Pdma, Sub, Target, Tdma},
    normalization::moments::{InvNorm, SquareSum},
    pointwise::{SwiGlu, add::Add},
    rotary::Rotary,
    transfer::{AllGather, ChipShard, InnerTile, LeadingAxis, Peer, SubRange, Swap2, Transfer},
};
use crate::tensor::{
    cache::Blocks,
    map::ConstMapping,
    memory::{Hbm, Memory},
    parallel::{Part, Shard},
    scaled::Fp8Tensor,
};

axes![
    MaxRows = 2048,
    Wide = 256,
    Fills = 8,
    Narrow128 = 128,
    Narrow64 = 64,
    Narrow32 = 32,
    Narrow16 = 16,
    QkvHeads = 24,
    LocalQHeads = 16,
    TurnedHeads = 20,
    HeadSlots = 32,
    AttnWindows = 16,
    Term = 2
];

pub const DEPTH: usize = LAYERS;
pub const EPSILON: usize = NORM_EPSILON;
pub const SCALE: usize = SCORE_SCALE;

pub type Chips = m![{ Symbol<Shard<2>> }];
pub type HalfHidden = m![Hidden % 2560];
pub type HalfVocab = Part<Vocabulary, 2>;
pub type LocalKvHeads = Part<KvHeads, 2>;
pub type LocalIntermediate = Part<Intermediate, 2>;

pub type QkvCluster = m![QkvHeads / 12];
pub type QkvBlocks = m![QkvHeads % 12 / 3];
pub type QkvParts = m![Hidden / 80];
pub type QkvSlices = m![{ QkvBlocks }, { QkvParts }];
pub type QkvElem = Pair<m![QkvHeads % 3, Head / 4], m![Hidden % 80 / 16, Head % 4, Hidden % 16]>;
pub type QkvSlabs = m![{ QkvCluster }, { QkvBlocks }, { QkvParts }, { QkvElem }];
pub type QkvScaleElem = m![{ QkvCluster }, { QkvBlocks }, QkvHeads % 3, Head];

pub type OCluster = m![Hidden % 2560 / 1280];
pub type OBlocks = m![Hidden % 1280 / 320];
pub type OParts = m![Queries, Head / 64];
pub type OSlices = m![{ OBlocks }, { OParts }];
pub type OElem = m![Hidden % 320 / 4, Head % 64 / 16, Hidden % 4, Head % 16];
pub type OSlabs = m![{ OCluster }, { OBlocks }, { OParts }, { OElem }];

pub type MlpCluster = m![{ Symbol<LocalIntermediate> } / 3584];
pub type MlpBlocks = m![{ Symbol<LocalIntermediate> } % 3584 / 896];
pub type MlpParts = m![Hidden / 80];
pub type MlpSlices = m![{ MlpBlocks }, { MlpParts }];
pub type MlpElem = m![
    { Symbol<LocalIntermediate> } % 896 / 4,
    Hidden % 80 / 16,
    { Symbol<LocalIntermediate> } % 4,
    Hidden % 16
];
pub type MlpSlabs = m![{ MlpCluster }, { MlpBlocks }, { MlpParts }, { MlpElem }];

pub type DownOwner = m![Hidden / 2560];
pub type DownBlocks = m![Hidden % 2560 / 640];
pub type DownParts = m![{ Symbol<LocalIntermediate> } / 112];
pub type DownSlices = m![{ DownBlocks }, { DownParts }];
pub type DownElem = m![
    Hidden % 640 / 4,
    { Symbol<LocalIntermediate> } % 112 / 16,
    Hidden % 4,
    { Symbol<LocalIntermediate> } % 16
];
pub type DownSlabs = m![{ DownOwner }, { DownBlocks }, { DownParts }, { DownElem }];

pub type ScaleScalar = m![1 # 8];
pub type HalfRows = HbmTensor<bf16, Chips, m![MaxRows, { HalfHidden }]>;
pub type RotRows = HbmTensor<bf16, Chips, m![MaxRows, Head]>;
pub type SlotTable = HbmTensor<i32, Chips, m![MaxRows]>;
pub type AttnBlocks = Blocks<LocalKvHeads, Head, f8e4m3, Chips>;
pub type CachePool<'a> = LayerPool<'a, LocalKvHeads, Head, f8e4m3, Chips>;
pub type DecodeItems = Items<LocalKvHeads, Groups, Head, Waves<64>, Chips, WideTime128, f8e4m3>;
pub type DecodeShape = ItemsShape<<f8e4m3 as Records>::Shape>;
pub type AttnPages = CausalChunkPages<AttnWindows, Chips>;

/// Stacked 40-layer TP2 static FP8 parameters for Mistral-NeMo 12B.
#[derive(DeviceSend)]
pub struct Layers<X: Memory = Hbm, const L: usize = DEPTH> {
    pub input_norm: X::Layered<L, bf16, Chips, HalfHidden>,
    pub qkv_inv: X::Layered<L, f32, Chips, ScaleScalar>,
    pub qkv_codes: X::Layered<L, f8e4m3, Chips, QkvSlabs>,
    pub qkv_scale: X::Layered<L, f32, Chips, QkvScaleElem>,
    pub o_inv: X::Layered<L, f32, Chips, ScaleScalar>,
    pub o_codes: X::Layered<L, f8e4m3, Chips, OSlabs>,
    pub o_scale: X::Layered<L, f32, Chips, ScaleScalar>,
    pub post_norm: X::Layered<L, bf16, Chips, HalfHidden>,
    pub mlp_inv: X::Layered<L, f32, Chips, ScaleScalar>,
    pub gate_codes: X::Layered<L, f8e4m3, Chips, MlpSlabs>,
    pub gate_scale: X::Layered<L, f32, Chips, ScaleScalar>,
    pub up_codes: X::Layered<L, f8e4m3, Chips, MlpSlabs>,
    pub up_scale: X::Layered<L, f32, Chips, ScaleScalar>,
    pub down_inv: X::Layered<L, f32, Chips, ScaleScalar>,
    pub down_codes: X::Layered<L, f8e4m3, Chips, DownSlabs>,
    pub down_scale: X::Layered<L, f32, Chips, ScaleScalar>,
}

/// Mistral-NeMo 12B FP8 TP2 causal language model holding 40 distinct stacked layers.
#[derive(DeviceSend)]
pub struct ForCausalLM<X: Memory = Hbm, const L: usize = DEPTH> {
    pub embed_tokens: X::Tensor<bf16, Chips, m![Vocabulary, { HalfHidden }]>,
    pub layers: Layers<X, L>,
    pub final_norm: X::Tensor<bf16, Chips, HalfHidden>,
    pub lm_head: X::Tensor<bf16, Chips, m![{ Symbol<HalfVocab> }, Hidden]>,
}

/// Packs row-major `[Chips, Out, In]` FP8 weights into `(Po=4, Pk=16)` single-panel DM slabs.
pub fn pack_slab(
    src: &[f8e4m3],
    chips: usize,
    out_size: usize,
    in_size: usize,
    blocks: usize,
    parts: usize,
) -> Vec<f8e4m3> {
    let half_out = out_size / 2;
    let block = half_out / blocks;
    let chunk = in_size / parts;
    assert_eq!(src.len(), chips * out_size * in_size);
    assert!(block.is_multiple_of(4) && chunk.is_multiple_of(16));
    let mut dst = vec![f8e4m3::from_f32(0.0); src.len()];
    let mut idx = 0usize;
    for c in 0..chips {
        let chip_off = c * out_size * in_size;
        for cl in 0..2 {
            for b in 0..blocks {
                let o_base = cl * half_out + b * block;
                for p in 0..parts {
                    let i_base = p * chunk;
                    for o4 in 0..(block / 4) {
                        for i16 in 0..(chunk / 16) {
                            for om in 0..4 {
                                let row = o_base + o4 * 4 + om;
                                let off = chip_off + row * in_size + i_base + i16 * 16;
                                dst[idx..idx + 16].copy_from_slice(&src[off..off + 16]);
                                idx += 16;
                            }
                        }
                    }
                }
            }
        }
    }
    dst
}

type HalfParts = m![Hidden % 2560 / 80];
type WideGainHbm = HbmTensor<bf16, Chips, HalfHidden>;

type QkvWeightDm = DmTensor<f8e4m3, Chips, QkvCluster, QkvSlices, QkvElem>;
type OWeightDm = DmTensor<f8e4m3, Chips, OCluster, OSlices, OElem>;
type MlpWeightDm = DmTensor<f8e4m3, Chips, MlpCluster, MlpSlices, MlpElem>;
type DownWeightDm = DmTensor<f8e4m3, Chips, DownOwner, DownSlices, DownElem>;

type TileSlice<T> = m![{ Symbol<T> } / 8 # 64];
type QkvRed<T> = m![{ QkvBlocks }, { TileSlice<T> }];
type ORed<T> = m![{ OBlocks }, { TileSlice<T> }];
type MlpRed<T> = m![{ MlpBlocks }, { TileSlice<T> }];
type DownRed<T> = m![{ DownBlocks }, { TileSlice<T> }];

type HiddenSpillTile<T> = HbmTensor<f8e4m3, Chips, m![Hidden / 80, T, Hidden % 80]>;
type HiddenSpillFull = HbmTensor<f8e4m3, Chips, m![Fills, Hidden / 80, Wide, Hidden % 80]>;
type QkvRepDm<T> = DmTensor<f8e4m3, Chips, QkvCluster, QkvSlices, m![T, Hidden % 80]>;
type QkvTrf<T> = TrfTensor<
    f8e4m3,
    Chips,
    QkvCluster,
    QkvSlices,
    m![T % 8],
    m![Hidden % 80 / 16, T / 8, Hidden % 16],
>;
type QkvScaleDm<T> = DmTensor<f32, Chips, QkvCluster, QkvRed<T>, m![QkvHeads % 3, Head]>;
type QkvScaleVrf<T> = VrfTensor<f32, Chips, QkvCluster, QkvRed<T>, m![QkvHeads % 3, Head]>;
type QkvProjDm<T> = DmTensor<bf16, Chips, QkvCluster, QkvRed<T>, m![T % 8, QkvHeads % 3, Head]>;

type QkvHbm<R> = HbmTensor<bf16, Chips, m![R, QkvHeads, Head]>;
type QHbm<R> = HbmTensor<bf16, Chips, m![R, LocalQHeads, Head]>;
type KvHbm<R> = HbmTensor<bf16, Chips, m![R, { Symbol<LocalKvHeads> }, Head]>;

type OSpillTile<T> = HbmTensor<f8e4m3, Chips, m![Queries, Head / 64, T, Head % 64]>;
type OSpillFull = HbmTensor<f8e4m3, Chips, m![Fills, Queries, Head / 64, Wide, Head % 64]>;
type ORepDm<T> = DmTensor<f8e4m3, Chips, OCluster, OSlices, m![T, Head % 64]>;
type OTrf<T> =
    TrfTensor<f8e4m3, Chips, OCluster, OSlices, m![T % 8], m![Head % 64 / 32, T / 8, Head % 32]>;
type OScaleDm<T> = DmTensor<f32, Chips, OCluster, ORed<T>, ScaleScalar>;
type OScaleVrf<T> = VrfTensor<f32, Chips, OCluster, ORed<T>, ScaleScalar>;
type OProjDm<T> = DmTensor<bf16, Chips, OCluster, ORed<T>, m![T % 8, Hidden % 320]>;
type OHbm<T> = HbmTensor<bf16, Chips, m![{ OCluster }, { OBlocks }, T / 8, T % 8, Hidden % 320]>;

type MlpRepDm<T> = DmTensor<f8e4m3, Chips, MlpCluster, MlpSlices, m![T, Hidden % 80]>;
type MlpTrf<T> = TrfTensor<
    f8e4m3,
    Chips,
    MlpCluster,
    MlpSlices,
    m![T % 8],
    m![Hidden % 80 / 16, T / 8, Hidden % 16],
>;
type MlpScaleDm<T> = DmTensor<f32, Chips, MlpCluster, MlpRed<T>, ScaleScalar>;
type MlpScaleVrf<T> = VrfTensor<f32, Chips, MlpCluster, MlpRed<T>, ScaleScalar>;
type MlpOutDm<T> =
    DmTensor<f32, Chips, MlpCluster, MlpRed<T>, m![T % 8, { Symbol<LocalIntermediate> } % 896]>;
type MlpProdDm<T> = DmTensor<
    f8e4m3,
    Chips,
    MlpCluster,
    MlpRed<T>,
    m![
        { Symbol<LocalIntermediate> } % 896 / 112,
        T % 8,
        { Symbol<LocalIntermediate> } % 112
    ],
>;
type MlpDownSpillTile<T> = HbmTensor<
    f8e4m3,
    Chips,
    m![
        { MlpCluster },
        { MlpBlocks },
        { Symbol<LocalIntermediate> } % 896 / 112,
        T / 8,
        T % 8,
        { Symbol<LocalIntermediate> } % 112
    ],
>;
type MlpDownSpillFull = HbmTensor<
    f8e4m3,
    Chips,
    m![
        Fills,
        { MlpCluster },
        { MlpBlocks },
        { Symbol<LocalIntermediate> } % 896 / 112,
        Wide / 8,
        Wide % 8,
        { Symbol<LocalIntermediate> } % 112
    ],
>;

type DownRepDm<T> =
    DmTensor<f8e4m3, Chips, DownOwner, DownSlices, m![T, { Symbol<LocalIntermediate> } % 112]>;
type DownTrf<T> = TrfTensor<
    f8e4m3,
    Chips,
    DownOwner,
    DownSlices,
    m![T % 8],
    m![{ Symbol<LocalIntermediate> } % 112 / 16, T / 8, { Symbol<LocalIntermediate> } % 16],
>;
type DownScaleDm<T> = DmTensor<f32, Chips, DownOwner, DownRed<T>, ScaleScalar>;
type DownScaleVrf<T> = VrfTensor<f32, Chips, DownOwner, DownRed<T>, ScaleScalar>;
type DownOutDm<T> = DmTensor<bf16, Chips, DownOwner, DownRed<T>, m![T % 8, Hidden % 640]>;
type DownOwnTile<T> = HbmTensor<bf16, Chips, m![{ DownBlocks }, T / 8, T % 8, Hidden % 640]>;
type DownPeerTile<T> =
    HbmTensor<bf16, Chips, m![{ DownOwner }, { DownBlocks }, T / 8, T % 8, Hidden % 640]>;

/// Hardware tile geometry for single-fill (`live <= 256`) paths; `Narrow16` keeps 2 row slices.
trait TileSpec: AxisName + 'static {
    type Cl: ConstMapping + 'static;
    type RowSlices: ConstMapping + 'static;
    type RowElem: ConstMapping + LeadingAxis + 'static;
}

impl TileSpec for Narrow16 {
    type Cl = m![Narrow16 / 8];
    type RowSlices = m![Narrow16 % 8 / 4 # 8];
    type RowElem = m![Narrow16 % 4];
}

impl TileSpec for Narrow32 {
    type Cl = m![Narrow32 / 16];
    type RowSlices = m![Narrow32 % 16 / 4 # 8];
    type RowElem = m![Narrow32 % 4];
}

impl TileSpec for Narrow64 {
    type Cl = m![Narrow64 / 32];
    type RowSlices = m![Narrow64 % 32 / 4];
    type RowElem = m![Narrow64 % 4];
}

impl TileSpec for Narrow128 {
    type Cl = m![Narrow128 / 64];
    type RowSlices = m![Narrow128 % 64 / 8];
    type RowElem = m![Narrow128 % 8];
}

impl TileSpec for Wide {
    type Cl = m![Wide / 128];
    type RowSlices = m![Wide % 128 / 16];
    type RowElem = m![Wide % 16];
}

/// Every fill of a prompt chunk at once: a slice holds 16 rows of each.
impl TileSpec for MaxRows {
    type Cl = m![MaxRows % 256 / 128];
    type RowSlices = m![MaxRows % 128 / 16];
    type RowElem = m![MaxRows / 256, MaxRows % 16];
}

type NormDmT<D, T> = DmTensor<
    D,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![{ <T as TileSpec>::RowElem }, Hidden % 80],
>;
type NormVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![{ <T as TileSpec>::RowElem }, Hidden % 80],
>;
type RedDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 1 # 32],
    m![{ <T as TileSpec>::RowElem }, 1 # 8],
>;
type BcastDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 32],
    m![{ <T as TileSpec>::RowElem }, 1 # 8],
>;
type InvRmsVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![{ <T as TileSpec>::RowElem }, 1 # 8],
>;
type RedScaleDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 1 # 32],
    ScaleScalar,
>;
type RedScaleVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 1 # 32],
    ScaleScalar,
>;
type GainDmT<T> = DmTensor<
    bf16,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![Hidden % 80],
>;
type GainVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![Hidden % 80],
>;

type AttnOutDmT<D, T> = DmTensor<
    D,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, LocalQHeads, Head / 64],
    m![{ <T as TileSpec>::RowElem }, Head % 64],
>;
type AttnInvDmT<T> = DmTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, LocalQHeads, Head / 64],
    ScaleScalar,
>;
type AttnInvVrfT<T> = VrfTensor<
    f32,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, LocalQHeads, Head / 64],
    ScaleScalar,
>;

/// Where a step runs the work it hides behind its contractions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepPlan {
    /// Prefill gathers cross the chips by `Pdma` from staged halves, not by `Tdma` from DM.
    pub gather_pdma: bool,
    /// Prefill rotates heads and activates the MLP product on `Sub`, not on `Main`.
    pub ve_sub: bool,
}

/// The plan [`run`] is built with: the fastest of the four measured on two chips.
pub const PLAN: StepPlan = StepPlan {
    gather_pdma: true,
    ve_sub: false,
};

/// Moves tensors by `Tdma` into the layout the caller names or infers.
fn dma<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Transfer<Dst, Tdma>: Module<Args, Output = Dst>,
{
    Transfer::<Dst, Tdma>::new().forward(device, args)
}

/// Writes every chip's part of a tensor to all chips.
fn gather<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Transfer<Dst, AllGather<Tdma>>: Module<Args, Output = Dst>,
{
    Transfer::<Dst, AllGather<Tdma>>::new().forward(device, args)
}

/// Writes every chip's part of tile `fill` to all chips.
fn gather_fill<Dst, Src>(device: &mut Device, plan: StepPlan, all: Dst, fill: usize, x: &Src) -> Dst
where
    Transfer<Dst, AllGather<Tdma>>: for<'a> Module<(Dst, usize, &'a Src), Output = Dst>,
    Transfer<Dst, AllGather<Pdma>>: for<'a> Module<(Dst, usize, &'a Src), Output = Dst>,
{
    if plan.gather_pdma {
        Transfer::<Dst, AllGather<Pdma>>::new().forward(device, (all, fill, x))
    } else {
        Transfer::<Dst, AllGather<Tdma>>::new().forward(device, (all, fill, x))
    }
}

/// Fills a register file from DM on `Sub`.
fn register<Dst, Args>(device: &mut Device, args: Args) -> Dst
where
    Transfer<Dst, Direct<Sub>>: Module<Args, Output = Dst>,
{
    Transfer::<Dst, Direct<Sub>>::new().forward(device, args)
}

fn local_sq_tile<T: TileSpec>(device: &mut Device, res: &NormDmT<bf16, T>) -> RedDmT<T> {
    SquareSum::<Hidden, RedDmT<T>, Direct<Main>>::new().forward(device, res)
}

fn rms_norm_encode<T: TileSpec>(
    device: &mut Device,
    res: &NormDmT<bf16, T>,
    gain_hbm: &WideGainHbm,
    inv_hbm: &HbmTensor<f32, Chips, ScaleScalar>,
) -> NormDmT<f8e4m3, T> {
    let gain_dm = dma::<GainDmT<T>, _>(device, gain_hbm);
    let inv_dm = dma::<RedScaleDmT<T>, _>(device, inv_hbm);
    let local_sq = local_sq_tile::<T>(device, res);
    let peer_sq = Peer::<Swap2, RedDmT<T>, Tdma>::new().forward(device, &local_sq);
    let inv_vrf = register::<RedScaleVrfT<T>, _>(device, &inv_dm);
    let total_sq =
        Target::<Add, RedDmT<T>, Direct<Main>>::new(Add).forward(device, (&local_sq, &peer_sq));
    let inv_bcast = InvNorm::<{ Hidden::SIZE }, EPSILON, BcastDmT<T>, Direct<Main>>::new()
        .forward(device, (&total_sq, &inv_vrf));
    let gain_vrf = register::<GainVrfT<T>, _>(device, &gain_dm);
    let inv_rms_vrf = register::<InvRmsVrfT<T>, _>(device, &inv_bcast);
    Encode::<Fp8Tensor, NormDmT<f8e4m3, T>, Direct<Main>>::new()
        .forward(device, (res, &inv_rms_vrf, &gain_vrf))
}

type QHeadDmT<T> = DmTensor<
    bf16,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, LocalQHeads # 32],
    m![{ <T as TileSpec>::RowElem }, Head],
>;
type KHeadDmT<T> = DmTensor<
    bf16,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { Symbol<LocalKvHeads> } # 32],
    m![{ <T as TileSpec>::RowElem }, Head],
>;
type CoeffDmT<T> = DmTensor<
    bf16,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, 32],
    m![{ <T as TileSpec>::RowElem }, Head],
>;

#[allow(clippy::too_many_arguments)]
fn run_tile_layer<'c, 'i, 'p, T: TileSpec, const L: usize>(
    device: &mut Device,
    rows: usize,
    causal_rows: usize,
    l: usize,
    stack: &Layers<Hbm, L>,
    res: NormDmT<bf16, T>,
    coded: NormDmT<f8e4m3, T>,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: CachePool<'c>,
    slots: &SlotTable,
    items: &'i DecodeItems,
    shape: &DecodeShape,
    pages: &'p AttnPages,
) -> (NormDmT<bf16, T>, NormDmT<f8e4m3, T>, CachePool<'c>)
where
    T::RowElem: crate::ops::rotary::RowAxis,
{
    let qkv_w_hbm = stack.qkv_codes.layer(l);
    let qkv_sc_hbm = stack.qkv_scale.layer(l);
    let qkv_spill = gather::<HiddenSpillTile<T>, _>(device, &coded);
    let qkv_sc_dm = dma::<QkvScaleDm<T>, _>(device, &qkv_sc_hbm);
    let qkv_w = dma::<QkvWeightDm, _>(device, &qkv_w_hbm);
    let qkv_rep = dma::<QkvRepDm<T>, _>(device, &qkv_spill);
    let qkv_sc = register::<QkvScaleVrf<T>, _>(device, &qkv_sc_dm);
    let qkv_trf = register::<QkvTrf<T>, _>(device, &qkv_rep);
    let qkv_dm =
        Contract::<QkvProjDm<T>, Direct<Main>>::new().forward(device, (&qkv_trf, &qkv_w, &qkv_sc));
    let qkv_hbm = dma::<QkvHbm<T>, _>(device, &qkv_dm);

    let lo_dm = dma::<CoeffDmT<T>, _>(device, (rot_low, 0usize));
    let hi_dm = dma::<CoeffDmT<T>, _>(device, (rot_high, 0usize));
    let q_dm = dma::<QHeadDmT<T>, _>(device, (&qkv_hbm, ((), SubRange::<16>(0))));
    let k_dm = dma::<KHeadDmT<T>, _>(device, (&qkv_hbm, ((), SubRange::<4>(16))));
    let v_raw = dma::<KvHbm<T>, _>(device, (&qkv_hbm, ((), SubRange::<4>(20))));
    let q_rot_dm =
        Rotary::<Head, Head, bf16, Chips>::new().forward(device, (&q_dm, &lo_dm, &hi_dm));
    let k_rot_dm =
        Rotary::<Head, Head, bf16, Chips>::new().forward(device, (&k_dm, &lo_dm, &hi_dm));
    let k_rot_hbm = dma::<KvHbm<T>, _>(device, &k_rot_dm);
    let cache = Scatter.forward(device, (cache, slots, (&k_rot_hbm, &v_raw), (l, 0..rows)));

    let (attn_dm, cache) = if causal_rows == 0 {
        let (q_dm, c) = (q_rot_dm, cache);

        let q_wide_empty = QHbm::<Wide>::new();
        let qw = dma::<QHbm<Wide>, _>(device, (q_wide_empty, 0usize, &q_dm));
        let out = PagedItems::<LocalKvHeads, Groups, Head, SCALE>::default()
            .forward(device, (&qw, &c, (items, shape), l));
        let dm = dma::<AttnOutDmT<bf16, T>, _>(device, (&out, 0usize));
        (dm, c)
    } else {
        let (q_dm, c) = (q_rot_dm, cache);

        let q_max_empty = QHbm::<MaxRows>::new();
        let q_max = dma::<QHbm<MaxRows>, _>(device, (q_max_empty, 0usize, &q_dm));
        let a_max = CausalAttend::<LocalKvHeads, Groups, Head, SCALE>::new()
            .forward(device, (&q_max, &c, pages, l));
        let dm = dma::<AttnOutDmT<bf16, T>, _>(device, (&a_max, 0usize));
        (dm, c)
    };
    let o_inv_hbm = stack.o_inv.layer(l);
    let o_inv_dm = dma::<AttnInvDmT<T>, _>(device, &o_inv_hbm);
    let o_w_hbm = stack.o_codes.layer(l);
    let o_sc_hbm = stack.o_scale.layer(l);
    let o_inv_vrf = register::<AttnInvVrfT<T>, _>(device, &o_inv_dm);
    let attn_fp8 = Encode::<Fp8Tensor, AttnOutDmT<f8e4m3, T>, Direct<Main>>::new()
        .forward(device, (&attn_dm, &o_inv_vrf));

    let o_spill = gather::<OSpillTile<T>, _>(device, &attn_fp8);
    let o_sc_dm = dma::<OScaleDm<T>, _>(device, &o_sc_hbm);
    let o_w = dma::<OWeightDm, _>(device, &o_w_hbm);
    let o_rep = dma::<ORepDm<T>, _>(device, &o_spill);
    let o_sc = register::<OScaleVrf<T>, _>(device, &o_sc_dm);
    let o_trf = register::<OTrf<T>, _>(device, &o_rep);
    let o_dm = Contract::<OProjDm<T>, Direct<Main>>::new().forward(device, (&o_trf, &o_w, &o_sc));
    let o_hbm = dma::<OHbm<T>, _>(device, &o_dm);
    let o_res_dm = dma::<NormDmT<bf16, T>, _>(device, &o_hbm);
    let res1 =
        Target::<Add, NormDmT<bf16, T>, Direct<Main>>::new(Add).forward(device, (&res, &o_res_dm));
    let post_w = stack.post_norm.layer(l);
    let mlp_inv = stack.mlp_inv.layer(l);
    let mlp_coded = rms_norm_encode::<T>(device, &res1, &post_w, &mlp_inv);

    let gate_sc_hbm = stack.gate_scale.layer(l);
    let up_sc_hbm = stack.up_scale.layer(l);
    let down_inv_hbm = stack.down_inv.layer(l);
    let down_sc_hbm = stack.down_scale.layer(l);
    let gate_hbm = stack.gate_codes.layer(l);
    let up_hbm = stack.up_codes.layer(l);
    let down_hbm = stack.down_codes.layer(l);

    let mlp_spill = gather::<HiddenSpillTile<T>, _>(device, &mlp_coded);
    let gate_sc_dm = dma::<MlpScaleDm<T>, _>(device, &gate_sc_hbm);
    let up_sc_dm = dma::<MlpScaleDm<T>, _>(device, &up_sc_hbm);
    let down_inv_dm = dma::<MlpScaleDm<T>, _>(device, &down_inv_hbm);
    let gate_w = dma::<MlpWeightDm, _>(device, &gate_hbm);
    let mlp_rep = dma::<MlpRepDm<T>, _>(device, &mlp_spill);
    let gate_sc = register::<MlpScaleVrf<T>, _>(device, &gate_sc_dm);
    let mlp_trf = register::<MlpTrf<T>, _>(device, &mlp_rep);

    let g =
        Contract::<MlpOutDm<T>, Direct<Main>>::new().forward(device, (&mlp_trf, &gate_w, &gate_sc));
    let up_w = dma::<MlpWeightDm, _>(device, &up_hbm);
    let up_sc = register::<MlpScaleVrf<T>, _>(device, &up_sc_dm);
    let down_sc_dm = dma::<DownScaleDm<T>, _>(device, &down_sc_hbm);
    let u = Contract::<MlpOutDm<T>, Direct<Main>>::new().forward(device, (&mlp_trf, &up_w, &up_sc));
    let down_w = dma::<DownWeightDm, _>(device, &down_hbm);
    let sw = Target::<SwiGlu, MlpOutDm<T>, Direct<Main>>::new(SwiGlu).forward(device, (&g, &u));
    let down_inv_vrf = register::<MlpScaleVrf<T>, _>(device, &down_inv_dm);
    let q = Encode::<Fp8Tensor, MlpProdDm<T>, Direct<Main>>::new()
        .forward(device, (&sw, &down_inv_vrf));
    let down_spill = dma::<MlpDownSpillTile<T>, _>(device, &q);

    let down_rep = dma::<DownRepDm<T>, _>(device, &down_spill);
    let down_sc = register::<DownScaleVrf<T>, _>(device, &down_sc_dm);
    let down_trf = register::<DownTrf<T>, _>(device, &down_rep);
    let d = Contract::<DownOutDm<T>, Direct<Main>>::new()
        .forward(device, (&down_trf, &down_w, &down_sc));
    let down_own = dma::<DownOwnTile<T>, _>(device, (ChipShard(()), &d));
    let down_peer = gather::<DownPeerTile<T>, _>(device, (ChipShard(()), &d));

    let s0 = dma::<NormDmT<bf16, T>, _>(device, &down_own);
    let s1 = dma::<NormDmT<bf16, T>, _>(device, (&down_peer, ((), ChipShard(()))));
    let prev_vrf = register::<NormVrfT<T>, _>(device, &res1);
    let res2 = Target::<Add, NormDmT<bf16, T>, Direct<Main>>::new(Add)
        .forward(device, (&s0, &s1, &prev_vrf));

    let (res2, next_coded) = if l + 1 < L {
        let r = res2;

        let nw = stack.input_norm.layer(l + 1);
        let ninv = stack.qkv_inv.layer(l + 1);
        let nc = rms_norm_encode::<T>(device, &r, &nw, &ninv);
        (r, nc)
    } else {
        let r = res2;
        (r, NormDmT::<f8e4m3, T>::new())
    };
    (res2, next_coded, cache)
}

#[allow(clippy::too_many_arguments)]
fn run_tile<'c, 'i, 'p, T: TileSpec, const L: usize>(
    device: &mut Device,
    rows: usize,
    causal_rows: usize,
    stack: &Layers<Hbm, L>,
    input: HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: CachePool<'c>,
    slots: &SlotTable,
    items: &'i DecodeItems,
    shape: &DecodeShape,
    pages: &'p AttnPages,
) -> (HalfRows, CachePool<'c>)
where
    T::RowElem: crate::ops::rotary::RowAxis,
{
    let res0 = dma::<NormDmT<bf16, T>, _>(device, (&input, 0usize));
    let norm0 = stack.input_norm.layer(0);
    let inv0 = stack.qkv_inv.layer(0);
    let coded0 = rms_norm_encode::<T>(device, &res0, &norm0, &inv0);

    let (res_final, _, cache) = {
        let mut res = res0;
        let mut coded = coded0;
        let mut c = cache;
        for l in 0..L {
            (res, coded, c) = run_tile_layer::<T, L>(
                device,
                rows,
                causal_rows,
                l,
                stack,
                res,
                coded,
                rot_low,
                rot_high,
                c,
                slots,
                items,
                shape,
                pages,
            );
        }
        (res, coded, c)
    };

    let out_init = HalfRows::new();
    let out = dma::<HalfRows, _>(device, (out_init, 0usize, &res_final));
    let _ = input;
    (out, cache)
}

trait Zero: MaterializableScalar {
    const ZERO: Self;
}

impl Zero for bf16 {
    const ZERO: Self = bf16::from_f32(0.0);
}

impl Zero for f32 {
    const ZERO: Self = 0.0;
}

/// A zeroed tensor for a loop's first iterations, which run before their inputs are there.
fn blank<D: Zero, C: M, S: M, E: M>(device: &mut Device) -> DmTensor<D, Chips, C, S, E> {
    let mut out = DmTensor::new();
    out.view_mut().memset(const { D::ZERO }, &mut device.sub);
    out
}

/// Every fill's rows, or their codes, by the slices that normalize them.
type RowsAllDm<D, T> = DmTensor<
    D,
    Chips,
    <T as TileSpec>::Cl,
    m![{ <T as TileSpec>::RowSlices }, { HalfParts }],
    m![Fills, { <T as TileSpec>::RowElem }, Hidden % 80],
>;
type AttendedAllHbm<T> =
    HbmTensor<bf16, Chips, m![Fills, { OCluster }, { OBlocks }, T / 8, T % 8, Hidden % 320]>;
/// Every fill's partial sums of a chip's own half of the features, as the chip itself summed them.
type OwnAllHbm<T> = HbmTensor<bf16, Chips, m![Fills, { DownBlocks }, T / 8, T % 8, Hidden % 640]>;
/// The same half as every chip summed it.
type PeerAllHbm<T> = HbmTensor<
    bf16,
    Chips,
    m![
        { DownOwner },
        Fills,
        { DownBlocks },
        T / 8,
        T % 8,
        Hidden % 640
    ],
>;

type FillElem = m![Wide % 16, Hidden % 80];

/// Fill `fill` of the running residual as a register operand.
fn residual_fill(device: &mut Device, all: &RowsAllDm<bf16, Wide>, fill: usize) -> NormVrfT<Wide> {
    device
        .sub
        .begin(
            all.view()
                .tile::<m![Fills], 1, m![Fills = 1 # Fills, { FillElem }]>(fill),
        )
        .fetch::<m![{ FillElem } / 16], m![{ FillElem } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ FillElem } / 8], m![{ FillElem } % 8]>()
        .to_vrf()
}

/// Adds `x` to fill `fill` of the running residual in place.
fn add_one(
    device: &mut Device,
    mut all: RowsAllDm<bf16, Wide>,
    fill: usize,
    x: &RowsAllDm<bf16, Wide>,
) -> RowsAllDm<bf16, Wide> {
    let residual = residual_fill(device, &all, fill);
    let to = all
        .view_mut()
        .tile::<m![Fills], 1, m![Fills = 1 #{!} Fills, { FillElem }]>(fill);
    device
        .main
        .begin(
            x.view()
                .tile::<m![Fills], 1, m![Fills = 1 # Fills, { FillElem }]>(fill),
        )
        .fetch::<m![{ FillElem } / 16], m![{ FillElem } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ FillElem } / 8], m![{ FillElem } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &residual)
        .vector_final()
        .cast::<bf16, m![{ FillElem } % 8 # 16]>()
        .commit_trim::<m![{ FillElem } % 8]>()
        .commit_view(to);
    all
}

/// Adds both partial sums of a fill to the running residual in place.
fn add_pair(
    device: &mut Device,
    mut all: RowsAllDm<bf16, Wide>,
    fill: usize,
    (own, peer): (&RowsAllDm<bf16, Wide>, &RowsAllDm<bf16, Wide>),
) -> RowsAllDm<bf16, Wide> {
    let residual = residual_fill(device, &all, fill);
    let to = all
        .view_mut()
        .tile::<m![Fills], 1, m![Fills = 1 #{!} Fills, { FillElem }]>(fill);
    device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(
            own.view()
                .tile::<m![Fills], 1, m![Fills = 1 # Fills, { FillElem }]>(fill),
            peer.view()
                .tile::<m![Fills], 1, m![Fills = 1 # Fills, { FillElem }]>(fill),
        )
        .fetch::<m![{ FillElem } / 8, Term], m![{ FillElem } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ FillElem } / 8, Term], m![{ FillElem } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ FillElem } / 8]>()
        .vector_narrow_split::<m![{ FillElem } / 4], m![{ FillElem } % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![{ FillElem } / 8], m![{ FillElem } % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &residual)
        .vector_final()
        .cast::<bf16, m![{ FillElem } % 8 # 16]>()
        .commit_trim::<m![{ FillElem } % 8]>()
        .commit_view(to);
    all
}

/// Normalizes and encodes every fill of the running residual in one pass.
fn encode_all<T: TileSpec>(
    device: &mut Device,
    all: RowsAllDm<bf16, Wide>,
    gain: &WideGainHbm,
    inv: &HbmTensor<f32, Chips, ScaleScalar>,
) -> (RowsAllDm<bf16, Wide>, RowsAllDm<f8e4m3, Wide>) {
    // SAFETY: fill `f`'s row `r` is row `256 * f + r`, at the same place in both layouts.
    let rows: NormDmT<bf16, T> = unsafe { all.reshape() };
    let coded = rms_norm_encode::<T>(device, &rows, gain, inv);
    // SAFETY: inverse of the naming above.
    unsafe { (rows.reshape(), coded.reshape()) }
}

/// The query, key and value rows of a launch, on their way from the projection to the cache.
struct HeadRows {
    projected: QkvHbm<MaxRows>,
    query: QHbm<MaxRows>,
    key: KvHbm<MaxRows>,
    value: KvHbm<MaxRows>,
}

/// A fill's queries and keys, which turn by the same coefficients.
type TurnedDm = DmTensor<
    bf16,
    Chips,
    <Wide as TileSpec>::Cl,
    m![{ <Wide as TileSpec>::RowSlices }, TurnedHeads # 32],
    m![{ <Wide as TileSpec>::RowElem }, Head],
>;

/// One fill's turning heads and rotary coefficients in DM.
struct HeadFill {
    heads: TurnedDm,
    low: CoeffDmT<Wide>,
    high: CoeffDmT<Wide>,
}

impl HeadRows {
    fn new() -> Self {
        Self {
            projected: HbmTensor::new(),
            query: HbmTensor::new(),
            key: HbmTensor::new(),
            value: HbmTensor::new(),
        }
    }

    /// Reads a projected fill's queries and keys by head, with its rotary coefficients.
    fn load(
        &self,
        device: &mut Device,
        fill: usize,
        (low, high): (&RotRows, &RotRows),
    ) -> HeadFill {
        // SAFETY: a fill is 256 consecutive rows, and heads 0..20 of a row are the ones that turn.
        let heads = unsafe {
            self.projected
                .view()
                .reshape::<Chips, m![Fills, Wide, QkvHeads, Head]>()
                .tile::<m![Fills], 1, m![Fills = 1 # Fills, Wide, QkvHeads, Head]>(fill)
                .tile::<m![QkvHeads], 20, m![Fills = 1 # Fills, Wide, QkvHeads = 20 # 24, Head]>(0)
                .reshape::<Chips, m![Fills = 1 # Fills, Wide, TurnedHeads # 24, Head]>()
        };
        HeadFill {
            heads: heads.to_dm(&mut device.tdma),
            low: dma(device, (low, fill)),
            high: dma(device, (high, fill)),
        }
    }

    /// Stores a fill's turned queries and keys, and its values as they were projected.
    fn store(mut self, device: &mut Device, fill: usize, turned: &TurnedDm) -> Self {
        type Rows = <Wide as TileSpec>::RowSlices;
        type Cl = <Wide as TileSpec>::Cl;
        type Elem = m![{ <Wide as TileSpec>::RowElem }, Head];
        let value = dma::<KHeadDmT<Wide>, _>(device, (&self.projected, (fill, SubRange::<4>(20))));
        // SAFETY: heads 0..16 are the queries, at the same slices under either name.
        let query = unsafe {
            turned
                .view()
                .reshape::<Chips, Cl, m![{ Rows }, HeadSlots], Elem>()
                .slice_tile::<m![HeadSlots / 16], 1, m![{ Rows }, HeadSlots / 16 = 1 # 2, HeadSlots % 16]>(0)
                .reshape::<Chips, Cl, m![{ Rows }, LocalQHeads # 32], Elem>()
        };
        // SAFETY: a fill is 256 consecutive rows.
        let to = unsafe {
            self.query
                .view_mut()
                .reshape::<Chips, m![Fills, Wide, LocalQHeads, Head]>()
        }
        .tile::<m![Fills], 1, m![Fills = 1 #{!} Fills, Wide, LocalQHeads, Head]>(fill);
        query.to_hbm_view(&mut device.tdma, to);
        // SAFETY: heads 16..20 are the keys, at the same slices under either name.
        let key = unsafe {
            turned
                .view()
                .reshape::<Chips, Cl, m![{ Rows }, HeadSlots], Elem>()
                .slice_tile::<m![HeadSlots / 4], 1, m![{ Rows }, HeadSlots / 4 = 1 # 8, HeadSlots % 4]>(4)
                .reshape::<Chips, Cl, m![{ Rows }, { Symbol<LocalKvHeads> } # 32], Elem>()
        };
        // SAFETY: a fill is 256 consecutive rows.
        let to = unsafe {
            self.key
                .view_mut()
                .reshape::<Chips, m![Fills, Wide, { Symbol<LocalKvHeads> }, Head]>()
        }
        .tile::<m![Fills], 1, m![Fills = 1 #{!} Fills, Wide, { Symbol<LocalKvHeads> }, Head]>(fill);
        key.to_hbm_view(&mut device.tdma, to);
        self.value = dma(device, (self.value, fill, &value));
        self
    }
}

impl HeadFill {
    fn turn(&self, device: &mut Device, plan: StepPlan) -> TurnedDm {
        let turn = Rotary::<Head, Head, bf16, Chips>::new();
        let args = (&self.heads, &self.low, &self.high);
        if plan.ve_sub {
            Target::<_, TurnedDm, Direct<Sub>>::new(turn).forward(device, args)
        } else {
            turn.forward(device, args)
        }
    }
}

/// Runs a prompt chunk of more than one fill of 256 rows.
///
/// - Every projection walks the fills with its weights resident, and the other engines finish
///   earlier fills and bring in later ones meanwhile. Commands issue in program order and one that
///   waits holds back all later ones, so an iteration issues `Sub` and `Main` work first, and DMA
///   work that waits on neither after it.
/// - `at(lag)` is the fill an iteration treats `lag` iterations after its contraction. The first
///   iterations treat fill 0 early and again when its inputs are there, and the last fill repeats.
#[allow(clippy::too_many_arguments)]
pub fn run_prefill<'c, const L: usize>(
    device: &mut Device,
    plan: StepPlan,
    rows: usize,
    stack: &Layers<Hbm, L>,
    input: HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    mut cache: CachePool<'c>,
    slots: &SlotTable,
    pages: &AttnPages,
) -> (HalfRows, CachePool<'c>) {
    let fills = rows.div_ceil(Wide::SIZE);
    let last = fills - 1;

    let mut qkv_w = dma::<QkvWeightDm, _>(device, &stack.qkv_codes.layer(0));
    let mut residual = RowsAllDm::<bf16, Wide>::new();
    for f in 0..fills {
        let x = dma::<NormDmT<bf16, Wide>, _>(device, (&input, f));
        residual = dma(device, (residual, f, &x));
    }
    let mut coded;
    (residual, coded) = encode_all::<MaxRows>(
        device,
        residual,
        &stack.input_norm.layer(0),
        &stack.qkv_inv.layer(0),
    );

    for l in 0..L {
        let after = (l + 1).min(L - 1);

        // Queries, keys and values.
        let scale = dma::<QkvScaleDm<Wide>, _>(device, &stack.qkv_scale.layer(l));
        let scale = register::<QkvScaleVrf<Wide>, _>(device, &scale);
        let project = Contract::<QkvProjDm<Wide>, Direct<Main>>::new();
        let mut heads = HeadRows::new();
        let mut spill = HiddenSpillFull::new();
        spill = gather_coded::<Wide>(device, plan, spill, &coded, 0);
        spill = gather_coded::<Wide>(device, plan, spill, &coded, 1);
        let mut y = blank(device);
        let mut fill = HeadFill {
            heads: blank(device),
            low: blank(device),
            high: blank(device),
        };
        let mut next = dma::<QkvRepDm<Wide>, _>(device, (&spill, 0usize));
        for f in 0..fills {
            let trf = register::<QkvTrf<Wide>, _>(device, &next);
            let turned = fill.turn(device, plan);
            let latest = project.forward(device, (&trf, &qkv_w, &scale));
            next = dma(device, (&spill, f + 1));
            spill = gather_coded::<Wide>(device, plan, spill, &coded, f + 2);
            heads.projected = dma(device, (heads.projected, lag(f, 1, last), &y));
            y = latest;
            fill = heads.load(device, lag(f, 2, last), (rot_low, rot_high));
            heads = heads.store(device, lag(f, 3, last), &turned);
            if f >= 4 {
                let rows = (&heads.key, &heads.value);
                cache = Scatter.forward(device, (cache, slots, rows, (l, InnerTile::<256>(f - 4))));
            }
        }
        heads.projected = dma(device, (heads.projected, last, &y));
        for extra in 0..3 {
            let f = fills + extra;
            let turned = fill.turn(device, plan);
            fill = heads.load(device, lag(f, 2, last), (rot_low, rot_high));
            heads = heads.store(device, lag(f, 3, last), &turned);
            if f >= 4 {
                let rows = (&heads.key, &heads.value);
                cache = Scatter.forward(device, (cache, slots, rows, (l, InnerTile::<256>(f - 4))));
            }
        }
        let live = last * Wide::SIZE..rows;
        cache = Scatter.forward(
            device,
            (cache, slots, (&heads.key, &heads.value), (l, live)),
        );

        // Attention.
        let o_w = dma::<OWeightDm, _>(device, &stack.o_codes.layer(l));
        let attended = CausalAttend::<LocalKvHeads, Groups, Head, SCALE>::new()
            .forward(device, (&heads.query, &cache, pages, l));

        // The attention output, its residual, and the MLP's normalized input.
        let scale = dma::<OScaleDm<Wide>, _>(device, &stack.o_scale.layer(l));
        let scale = register::<OScaleVrf<Wide>, _>(device, &scale);
        let inv = dma::<AttnInvDmT<Wide>, _>(device, &stack.o_inv.layer(l));
        let inv = register::<AttnInvVrfT<Wide>, _>(device, &inv);
        let project = Contract::<OProjDm<Wide>, Direct<Main>>::new();
        let code = Encode::<Fp8Tensor, AttnOutDmT<f8e4m3, Wide>, Direct<Sub>>::new();
        let mut o_all = AttendedAllHbm::<Wide>::new();
        let mut o_spill = OSpillFull::new();
        let mut y = blank(device);
        let a = dma::<AttnOutDmT<bf16, Wide>, _>(device, (&attended, 0usize));
        let b = dma::<AttnOutDmT<bf16, Wide>, _>(device, (&attended, 1usize));
        let mut ahead = dma::<AttnOutDmT<bf16, Wide>, _>(device, (&attended, 2usize));
        let a = code.forward(device, (&a, &inv));
        o_spill = gather_fill(device, plan, o_spill, 0, &a);
        let b = code.forward(device, (&b, &inv));
        o_spill = gather_fill(device, plan, o_spill, 1, &b);
        let mut next = dma::<ORepDm<Wide>, _>(device, (&o_spill, 0usize));
        let gate_w = dma::<MlpWeightDm, _>(device, &stack.gate_codes.layer(l));
        let up_w = dma::<MlpWeightDm, _>(device, &stack.up_codes.layer(l));
        for f in 0..fills {
            let trf = register::<OTrf<Wide>, _>(device, &next);
            let a = code.forward(device, (&ahead, &inv));
            let latest = project.forward(device, (&trf, &o_w, &scale));
            next = dma(device, (&o_spill, f + 1));
            o_spill = gather_fill(device, plan, o_spill, f + 2, &a);
            o_all = dma(device, (o_all, lag(f, 1, last), &y));
            y = latest;
            ahead = dma(device, (&attended, f + 3));
        }
        o_all = dma(device, (o_all, last, &y));
        let x = dma::<RowsAllDm<bf16, Wide>, _>(device, &o_all);
        for f in 0..fills {
            residual = add_one(device, residual, f, &x);
        }
        (residual, coded) = encode_all::<MaxRows>(
            device,
            residual,
            &stack.post_norm.layer(l),
            &stack.mlp_inv.layer(l),
        );

        // Gate and up, and their product as the down projection's activation codes.
        let gate_scale = dma::<MlpScaleDm<Wide>, _>(device, &stack.gate_scale.layer(l));
        let gate_scale = register::<MlpScaleVrf<Wide>, _>(device, &gate_scale);
        let up_scale = dma::<MlpScaleDm<Wide>, _>(device, &stack.up_scale.layer(l));
        let up_scale = register::<MlpScaleVrf<Wide>, _>(device, &up_scale);
        let inv = dma::<MlpScaleDm<Wide>, _>(device, &stack.down_inv.layer(l));
        let inv = register::<MlpScaleVrf<Wide>, _>(device, &inv);
        let project = Contract::<MlpOutDm<Wide>, Direct<Main>>::new();
        let mut mlp_spill = HiddenSpillFull::new();
        let mut products = MlpDownSpillFull::new();
        let mut gate: MlpOutDm<Wide> = blank(device);
        let mut up: MlpOutDm<Wide> = blank(device);
        mlp_spill = gather_coded::<Wide>(device, plan, mlp_spill, &coded, 0);
        let mut next = dma::<MlpRepDm<Wide>, _>(device, (&mlp_spill, 0usize));
        let down_w = dma::<DownWeightDm, _>(device, &stack.down_codes.layer(l));
        for f in 0..fills {
            let trf = register::<MlpTrf<Wide>, _>(device, &next);
            let gated = project.forward(device, (&trf, &gate_w, &gate_scale));
            mlp_spill = gather_coded::<Wide>(device, plan, mlp_spill, &coded, f + 1);
            next = dma(device, (&mlp_spill, f + 1));
            if f >= 1 {
                products = activate::<Wide>(device, plan, products, f - 1, (&gate, &up), &inv);
            }
            let upped = project.forward(device, (&trf, &up_w, &up_scale));
            (gate, up) = (gated, upped);
        }
        products = activate::<Wide>(device, plan, products, last, (&gate, &up), &inv);

        // Down, the exchange of its halves, and the next layer's normalized input.
        qkv_w = dma(device, &stack.qkv_codes.layer(after));
        let scale = dma::<DownScaleDm<Wide>, _>(device, &stack.down_scale.layer(l));
        let scale = register::<DownScaleVrf<Wide>, _>(device, &scale);
        let project = Contract::<DownOutDm<Wide>, Direct<Main>>::new();
        let mut halves = Halves::<Wide>::new();
        let mut y = blank(device);
        let mut next = dma::<DownRepDm<Wide>, _>(device, (&products, 0usize));
        for f in 0..fills {
            let trf = register::<DownTrf<Wide>, _>(device, &next);
            let latest = project.forward(device, (&trf, &down_w, &scale));
            next = dma(device, (&products, f + 1));
            halves = halves.send(device, lag(f, 1, last), &y);
            y = latest;
        }
        halves = halves.send(device, last, &y);
        let own = dma::<RowsAllDm<bf16, Wide>, _>(device, &halves.own);
        let peer = dma::<RowsAllDm<bf16, Wide>, _>(device, (&halves.peer, ((), ChipShard(()))));
        for f in 0..fills {
            residual = add_pair(device, residual, f, (&own, &peer));
        }
        (residual, coded) = encode_all::<MaxRows>(
            device,
            residual,
            &stack.input_norm.layer(after),
            &stack.qkv_inv.layer(after),
        );
    }

    let mut out = HalfRows::new();
    for f in 0..fills {
        let x = dma::<NormDmT<bf16, Wide>, _>(device, (&residual, f));
        out = dma(device, (out, f, &x));
    }
    (out, cache)
}

/// The fill that iteration `f` treats `lag` iterations after its contraction.
fn lag(f: usize, lag: usize, last: usize) -> usize {
    (f - f.min(lag)).min(last)
}

/// Sends a coded fill to both chips.
fn gather_coded<T: TileSpec>(
    device: &mut Device,
    plan: StepPlan,
    spill: HiddenSpillFull,
    coded: &RowsAllDm<f8e4m3, T>,
    fill: usize,
) -> HiddenSpillFull {
    let x = dma::<NormDmT<f8e4m3, T>, _>(device, (coded, fill));
    gather_fill(device, plan, spill, fill, &x)
}

/// Writes a fill of `silu(gate) * up` as the down projection's activation codes.
fn activate<T: TileSpec>(
    device: &mut Device,
    plan: StepPlan,
    products: MlpDownSpillFull,
    fill: usize,
    (gate, up): (&MlpOutDm<T>, &MlpOutDm<T>),
    inv: &MlpScaleVrf<T>,
) -> MlpDownSpillFull {
    let coded = if plan.ve_sub {
        let product =
            Target::<SwiGlu, MlpOutDm<T>, Direct<Sub>>::new(SwiGlu).forward(device, (gate, up));
        Encode::<Fp8Tensor, MlpProdDm<T>, Direct<Sub>>::new().forward(device, (&product, inv))
    } else {
        let product =
            Target::<SwiGlu, MlpOutDm<T>, Direct<Main>>::new(SwiGlu).forward(device, (gate, up));
        Encode::<Fp8Tensor, MlpProdDm<T>, Direct<Main>>::new().forward(device, (&product, inv))
    };
    dma::<MlpDownSpillFull, _>(device, (products, fill, &coded))
}

/// The two partial sums of a chip's own half of the features: its own and its peer's.
struct Halves<T: TileSpec> {
    own: OwnAllHbm<T>,
    peer: PeerAllHbm<T>,
}

impl<T: TileSpec> Halves<T> {
    fn new() -> Self {
        Self {
            own: HbmTensor::new(),
            peer: HbmTensor::new(),
        }
    }

    fn send(self, device: &mut Device, fill: usize, y: &DownOutDm<T>) -> Self {
        Self {
            own: dma(device, (self.own, ChipShard(fill), y)),
            peer: gather(device, (self.peer, ChipShard(fill), y)),
        }
    }
}

/// Runs `L` layers over `rows` live rows; `causal_rows > 0` attends one causal prompt chunk.
///
/// The row tile follows the smallest tile whose slices hold the live rows, because a wider tile
/// spreads the same weights over a longer register.
#[allow(clippy::too_many_arguments)]
pub fn run<const L: usize>(
    device: &mut Device,
    plan: StepPlan,
    rows: usize,
    causal_rows: usize,
    stack: &Layers<Hbm, L>,
    input: HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: CachePool<'_>,
    slots: &SlotTable,
    items: &DecodeItems,
    pages: &AttnPages,
) -> HalfRows {
    let shape = ReadItemsShape.forward(device, items);
    let (out, _) = if rows <= Narrow16::SIZE {
        run_tile::<Narrow16, L>(
            device,
            rows,
            causal_rows,
            stack,
            input,
            rot_low,
            rot_high,
            cache,
            slots,
            items,
            &shape,
            pages,
        )
    } else if rows <= Narrow64::SIZE {
        if rows <= Narrow32::SIZE {
            run_tile::<Narrow32, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        } else {
            run_tile::<Narrow64, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        }
    } else if rows <= Wide::SIZE {
        if rows <= Narrow128::SIZE {
            run_tile::<Narrow128, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        } else {
            run_tile::<Wide, L>(
                device,
                rows,
                causal_rows,
                stack,
                input,
                rot_low,
                rot_high,
                cache,
                slots,
                items,
                &shape,
                pages,
            )
        }
    } else {
        run_prefill::<L>(
            device, plan, rows, stack, input, rot_low, rot_high, cache, slots, pages,
        )
    };
    out
}
