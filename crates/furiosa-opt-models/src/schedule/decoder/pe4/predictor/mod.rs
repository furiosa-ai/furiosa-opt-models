//! Single-launch 16-step pure-BF16 Qwen3-TTS 4-PE code predictor schedule with DM-resident
//! layer hoisting (`3` full BF16 layers resident in on-chip DM alongside 5-layer `PredKv`),
//! DM-resident activations (zero HBM activation roundtrips), dynamic `B <= 8 / 16 / 24 / 32`
//! active-row wave dispatch, fused DM `HeadNormRope`, and on-device greedy / 16-bit binary-search
//! Top-K + Gumbel-Max / Top-P sampling.

use super::common::*;
use crate::models::decoder::attention::qwen3_tts::predictor::{PredHidden, ProjectedRows};
use crate::models::decoder::attention::qwen3_tts::{Codebook, GROUPS, Talked};
use crate::ops::normalization::RmsNorm;
use crate::tensor::parallel::Chip;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

axes![
    HalfBatch = 32,
    Lanes8 = 8,
    NormGroups = 8,
    GateUpSplit = 2,
    QkvHeads4 = 4,
    QkvHeads3 = 3,
    OutputHalf = 2,
    PredQueries = 2048,
    PredKvWidth = 1024,
    PredQkv = 4096,
    PredInter = 3072,
    PredGateUp = 6144,
    PredKvHeads = 8,
    PredQHeads = 16,
    PredGroups = 2,
    HalfHead = 64,
    TwoHalves = 2,
    Seq16 = 16,
    MaskStep = 16,
    PredLayers = 5
];

const _: () = assert!(ProjectedRows::SIZE == Talked::SIZE + (GROUPS - 1) * Codebook::SIZE);

pub type PredBatch32 = HalfBatch;

pub(super) const MASKED_ATTN: f32 = -1e4;

/// Strictly below any valid 17-bit-score key (valid keys lie in `[-2^27, +2^27)`, differences in
/// `(-2^28, +2^28)`, so `(dist | MASKED_KEY) + previous` stays in `[-4.5*2^28, -2.5*2^28)` — never
/// overflowing `i32` and strictly below every valid key).
pub(super) const MASKED_KEY: i32 = -(1 << 30);
pub(super) const ROPE_THETA: f64 = 1_000_000.0;

pub type PredNorm = RmsNorm<PredHidden, { EPSILON }, Chip>;

// --- Single-pass cluster-local pure-BF16 projections with DM-resident activations & dynamic waves ---

pub(super) type PredCluster = m![1];
pub(super) type NormCluster = m![1];
pub(super) type AttnCluster = m![1];

/// 1/16th of an input width (`OutBlocks=16 x InParts=16 = 256` slices/cluster).
#[derive(Clone, Debug)]
pub struct SixteenthAxis<A>(PhantomData<A>);
impl<A: AxisName> AxisName for SixteenthAxis<A> {
    const NAME: Ident = Ident::new("SixteenthAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(16));
        A::SIZE / 16
    };
}

pub(super) type SixteenthOf<A> = Symbol<SixteenthAxis<A>>;
pub(super) type PredHidRed = m![PredHidden / 64, 1 # 16];
pub(super) type PredHidElem = m![
    HalfBatch / 16,
    HalfBatch % 16 / 8,
    HalfBatch % 8,
    PredHidden % 64
];

pub(super) type PredHidDm = Dm1<bf16, PredHidRed, PredHidElem>;
pub(super) type NormSlices = m![HalfBatch, PredHidden / 128];
pub(super) type NormSlicesSplit = m![
    HalfBatch / 16,
    HalfBatch % 16 / 8,
    HalfBatch % 8,
    PredHidden / 128
];

pub(super) type NormPart = m![PredHidden % 128];
pub(super) type AttnSlices = m![HalfBatch, PredKvHeads];
pub(super) type AttnSlicesSplit = m![
    HalfBatch / 16,
    HalfBatch % 16 / 8,
    HalfBatch % 8,
    PredKvHeads
];

pub(super) type GatedRed = m![PredInter / 96, 1 # 8];
pub(super) type GatedElem = m![
    HalfBatch / 16,
    HalfBatch % 16 / 8,
    HalfBatch % 8,
    PredInter % 96
];

pub(super) type GatedDm = Dm1<bf16, GatedRed, GatedElem>;
pub(super) type PredQkvWeightDm = Dm1<
    bf16,
    m![PredQkv / 512, PredQkv % 512 / 128, PredHidden / 128],
    m![PredQkv % 8, PredQkv % 128 / 8, PredHidden % 128],
>;

pub(super) type PredQkvWeightTrf = Trf1<
    bf16,
    m![PredQkv / 512, PredQkv % 512 / 128, PredHidden / 128],
    m![PredQkv % 8],
    m![PredQkv % 128 / 8, PredHidden % 128 / 16, PredHidden % 16],
>;

pub(super) type PredLmHeadWeightDm = Dm1<
    bf16,
    m![Codebook / 512, Codebook % 512 / 64, PredHidden / 128],
    m![Codebook % 8, Codebook % 64 / 8, PredHidden % 128],
>;

pub(super) type PredLmHeadOutDm = Dm1<
    bf16,
    m![Codebook / 64, 1 # 8],
    m![
        HalfBatch / 16,
        HalfBatch % 16 / 8,
        HalfBatch % 8,
        Codebook % 64
    ],
>;

pub(super) type SampleCluster = m![1];
pub(super) type SampleSlices = m![HalfBatch # 256];
pub(super) type SampleSlices256 = m![HalfBatch, Codebook / 256];
pub(super) type SampleSlices256Split = m![
    HalfBatch / 16,
    HalfBatch % 16 / 8,
    HalfBatch % 8,
    Codebook / 256
];
pub(super) type SamplePart256 = m![Codebook % 256];
pub(super) type SampleRedAll = m![HalfBatch, NormGroups];
pub(super) type SampleRedOne = m![HalfBatch, 1 # 8];

pub(super) type S256Dm<D, E> = Dm1<D, SampleSlices256, E>;
pub(super) type S256Vrf<D, E> = Vrf1<D, SampleSlices256, E>;
pub(super) type S32Dm<D, E> = Dm1<D, SampleSlices, E>;
pub(super) type S32Vrf<D, E> = Vrf1<D, SampleSlices, E>;

/// Helper to tile a `HalfBatch` view along either `slice` or `elem` axes for 1, 2, or 3 waves.
macro_rules! pred_wave_view {
    (@m slice) => { slice_tile };
    (@m elem) => { tile };
    (@t $m:ident, $v:expr, 1, ro, [$($r:tt)+]) => {
        $v.$m::<m![HalfBatch / 16], 1, m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, $($r)+]>(0)
            .$m::<m![HalfBatch % 16 / 8], 1, m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8 = 1 # 2, $($r)+]>(0)
    };
    (@t $m:ident, $v:expr, 1, mut, [$($r:tt)+]) => {
        $v.$m::<m![HalfBatch / 16], 1, m![HalfBatch / 16 = 1 #{!} 2, HalfBatch % 16 / 8, $($r)+]>(0)
            .$m::<m![HalfBatch % 16 / 8], 1, m![HalfBatch / 16 = 1 #{!} 2, HalfBatch % 16 / 8 = 1 #{!} 2, $($r)+]>(0)
    };
    (@t $m:ident, $v:expr, 2, ro, [$($r:tt)+]) => {
        $v.$m::<m![HalfBatch / 16], 1, m![HalfBatch / 16 = 1 # 2, HalfBatch % 16 / 8, $($r)+]>(0)
    };
    (@t $m:ident, $v:expr, 2, mut, [$($r:tt)+]) => {
        $v.$m::<m![HalfBatch / 16], 1, m![HalfBatch / 16 = 1 #{!} 2, HalfBatch % 16 / 8, $($r)+]>(0)
    };
    (slice, $rw:tt, $v:expr, $w:tt, [$($r:tt)+]) => { pred_wave_view!(@t slice_tile, $v, $w, $rw, [$($r)+]) };
    (elem, $rw:tt, $v:expr, $w:tt, [$($r:tt)+]) => { pred_wave_view!(@t tile, $v, $w, $rw, [$($r)+]) };
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    (slice, ro, $v:expr, 3, ($cl:ty, $o:ty; [$($r:tt)+])) => {{ let w: DmTensorView<'_, bf16, Chip, $cl, m![HalfBatch / 8, $($r)+], $o> = unsafe { $v.reshape() }; w.slice_tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, $($r)+]>(0) }};
    (slice, mut, $v:expr, 3, ($cl:ty, $o:ty; [$($r:tt)+])) => {{ let w: DmTensorViewMut<'_, bf16, Chip, $cl, m![HalfBatch / 8, $($r)+], $o> = unsafe { $v.reshape() }; w.slice_tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, $($r)+]>(0) }};
    // SAFETY: element-count-preserving axis reshape across equivalent 4-PE tile dimensions.
    (elem, ro, $v:expr, 3, ($cl:ty, $o:ty; [$($r:tt)+])) => {{ let w: DmTensorView<'_, bf16, Chip, $cl, $o, m![HalfBatch / 8, $($r)+]> = unsafe { $v.reshape() }; w.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 # 4, $($r)+]>(0) }};
    (elem, mut, $v:expr, 3, ($cl:ty, $o:ty; [$($r:tt)+])) => {{ let w: DmTensorViewMut<'_, bf16, Chip, $cl, $o, m![HalfBatch / 8, $($r)+]> = unsafe { $v.reshape() }; w.tile::<m![HalfBatch / 8], 3, m![HalfBatch / 8 = 3 #{!} 4, $($r)+]>(0) }};
}

/// 4-way wave-gated DM-to-DM copy (`waves <= 1`, `<= 2`, `== 3`, else `4`) along `HalfBatch`.
macro_rules! pred_copy_waves {
    (
        $device:expr, $waves:expr,
        $sk:ident $src:expr => ($scl:ty, $sother:ty; [$($sr:tt)+]),
        $dk:ident $dst:expr => ($dcl:ty, $dother:ty; [$($dr:tt)+])
    ) => {
        waves_1234!(
            $waves,
            pred_wave_view!($sk, ro, $src, 1, [$($sr)+]).to_dm_view(&mut $device.tdma, pred_wave_view!($dk, mut, $dst, 1, [$($dr)+])),
            pred_wave_view!($sk, ro, $src, 2, [$($sr)+]).to_dm_view(&mut $device.tdma, pred_wave_view!($dk, mut, $dst, 2, [$($dr)+])),
            pred_wave_view!($sk, ro, $src, 3, ($scl, $sother; [$($sr)+])).to_dm_view(&mut $device.tdma, pred_wave_view!($dk, mut, $dst, 3, ($dcl, $dother; [$($dr)+]))),
            $src.to_dm_view(&mut $device.tdma, $dst)
        )
    };
}

macro_rules! pred_arr5 {
    ($i:ident => $e:expr) => {
        [
            { const $i: usize = 0; $e },
            { const $i: usize = 1; $e },
            { const $i: usize = 2; $e },
            { const $i: usize = 3; $e },
            { const $i: usize = 4; $e },
        ]
    };
}

mod fused;
mod layers;
mod ops;
mod proj;
mod sample;
mod weights;

pub use fused::{PredDenseResidual, PredDenseSwiGlu};
pub use layers::FastPredictorPe4Launch;
pub use proj::{PredDenseLmHead, PredDenseQkv, PredLmHeadWeight};
pub use weights::{FastPredLayer, FastPredictorPe4, ProjectTablePe4Launch};
