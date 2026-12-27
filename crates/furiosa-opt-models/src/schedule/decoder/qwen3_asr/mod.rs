//! Single-launch 8-PE (`#[device(chip = 1, pe = 8)]`, 2 clusters = 512 slices) Qwen3-ASR 1.7B
//! text decoder schedule:
//! - Wave-sliced (`B <= 8 / 16 / 32 / 64`, `1 / 2 / 4 / 8` waves of 8 rows) dual-cluster BF16
//!   GEMMs with VRF-fused single-pass residual add and wave-sliced KV cache reads.
//! - Fused `final_norm + DualDenseLmHeadArgmax` (`2048 -> 151,936 -> i32 argmax`) streaming
//!   slice-contiguous weight passes (`15 x 41.9 MB`) directly through DM against TRF-resident
//!   activations with double-buffered DMA prefetch and zero logit HBM writes.
//! - Multi-clip tightly packed prefill (`R = 64..768`) and fused mixed prefill + active decode
//!   (`FastAsrMixedLaunch`) with on-device token + audio embedding assembly (`assemble_prefill`),
//!   grouped switch-broadcast causal attention over `AsrKv`, and fused step-0 argmax.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::models::decoder::attention::Head;
use crate::ops::normalization::Lanes;
use crate::tensor::parallel::Chip;

pub use decode::FastAsrDecodeLaunch;
pub use lm_head::DualDenseLmHeadArgmax;
pub use mixed::FastAsrMixedLaunch;
pub use prefill::FastAsrPrefillLaunch;
pub use weights::{AsrDenseOut4In64, AsrLayer, AsrSwiGluOut4In64, FastAsrDecoder};

mod attn_ops;
mod attn_split_g;
mod decode;
mod decode_proj;
mod embed;
mod kv_decode;
mod kv_prefill;
mod lm_head;
mod mixed;
mod norm;
mod prefill;
mod prefill_attn;
mod prefill_proj;
mod rope;
#[cfg(test)]
mod tests;
mod weights;

/// Hoist up to `N` scalar `.extent()` values from a device `Slice<HbmTensor<i32, Chip, m![1]>>`
/// at compile time without `core::array::from_fn` or runtime loops.
macro_rules! hoist_extents {
    ($slice:expr, $max:ty, $def:expr, $bound:expr; $($idx:literal),+ $(,)?) => {
        [
            $(
                if const { $idx < $bound } {
                    $slice[$idx].extent::<$max>()
                } else {
                    $def
                }
            ),+
        ]
    };
}
pub(crate) use hoist_extents;

pub(crate) const ROPE_THETA: f64 = 1_000_000.0;
pub(crate) const ATTN_SCALE: f32 = 0.088_388_346; // 1.0 / sqrt(128.0)
pub(crate) const MASKED_ATTN: f32 = -1e4;
pub(crate) const ASR_EPSILON: usize = 1e-6_f32.to_bits() as usize;
pub(crate) const ARGMAX_SCALE: f32 = 1.0e38;
pub(crate) const LM_PAD_BIAS: f32 = -1.0e30;

axes![
    TalkBatch = 64,
    PrefillQBatch = 64,
    PrefillRows = 128,
    PrefillRows256 = 256,
    Tile64 = 64,
    NormGroups32 = 32,
    TalkHidden = 2048,
    TalkMlpThird = 2048,
    TalkQueries = 2048,
    TalkKvWidth = 1024,
    TalkQkv = 4096,
    QkvHalves = 2,
    QkvQuarters = 4,
    GateUpSplit = 2,
    TalkInter = 6144,
    MlpThirds = 3,
    TalkKvHeads = 8,
    TalkGroups = 2,
    HalfHead = 64,
    TwoHalves = 2,
    TalkLayers = 28,
    KvChunk = 64,
    AsrVocab = 151_936,
    LmVocabPad = 153_600,
    LmPasses = 15,
    LmClusters = 2,
    LmOutBlocks = 32,
    LmInParts = 8,
    LmPassVocab = 160,
    LmInPart = 256,
    LmPartBlocks4 = 4,
    AsrWaves8 = 8,
    AsrWave8 = 8,
    AsrKvCap = 1024,
    MaxAsrKvChunks = 16,
    KvChunk128 = 128,
    KvChunk256 = 256,
    TwoChunks = 2,
    MaxAsrKvChunks128 = 8,
    MaxAsrKvChunks256 = 4,
    MaxAsrKvChunks512 = 2,
    AsrKvSlots = 524_288,
    AsrKvChunksTotal = 8_192,
    PrefillRows384 = 384,
    PrefillRows512 = 512,
    PrefillRows640 = 640,
    PrefillRows768 = 768,
    FiveBlocks = 5,
    PrefillKeep = 16,
    AsrAudioBufCap = 1024,
    NormGroups32Asr = 32,
    NormGroups64Asr = 64,
    TwoHalvesW = 2,
    AsrW1 = 1,
    AsrW2 = 2,
    AsrW4 = 4,
    AsrTwoWaves = 2,
    AsrFourWaves = 4,
    AttnG1 = 1,
    AttnG2 = 2,
    AttnG2Heads = 4,
    AttnG4 = 4,
    AttnG4Heads = 8
];

pub type AsrBatch = TalkBatch;
pub type AsrHidden = TalkHidden;
pub type AsrKvHeads = TalkKvHeads;
pub type AsrLayers = TalkLayers;
pub type AsrKvChunk = KvChunk;
pub type AsrPrefill64 = PrefillQBatch;
pub type AsrPrefill128 = PrefillRows;
pub type AsrPrefill256 = PrefillRows256;
pub type AsrPrefill384 = PrefillRows384;
pub type AsrPrefill512 = PrefillRows512;
pub type AsrPrefill640 = PrefillRows640;
pub type AsrPrefill768 = PrefillRows768;

pub(crate) type HalfOf<A> = Symbol<HalfAxis<A>>;
pub(crate) type Tiles64<R> = Symbol<RowTiles64<R>>;
pub(crate) type EighthOf<A> = Symbol<Eighth<A>>;
pub(crate) type SixtyFourthOf<A> = Symbol<SixtyFourth<A>>;

pub(crate) type Blk<R, A> = m![{ Tiles64<R> }, A / 64, Tile64, A % 64];
/// Contiguous wave-sized activation block for decode (`W in {AsrW1, AsrW2, AsrW4, AsrWaves8}`):
/// eliminates 8x/4x/2x HBM stride gaps across all 28 layers of decode activation DMAs.
pub(crate) type BlkW32<W, F> = m![F / 32, W, AsrWave8, F % 32];
pub(crate) type Blk32<R, F> = m![{ Tiles64<R> }, F / 32, Tile64, F % 32];

pub(crate) type BlkNormCluster = m![Tile64 / 32];
pub(crate) type BlkNormSlices = m![[Tile64 % 32 / 4, TalkHidden / 64] # 256];
pub(crate) type BlkNormReduced = m![[Tile64 % 32 / 4, NormGroups32] # 256];
pub(crate) type BlkNormLanes = Lanes<
    m![Tile64 % 4, TalkHidden % 64 / 8],
    m![TalkHidden % 8],
    m![Tile64 % 4, TalkHidden % 64 / 4],
    m![TalkHidden % 4],
    m![Tile64 % 4, TalkHidden % 64 / 16],
    m![TalkHidden % 16],
>;

pub(crate) type Norm32Cl1 = m![AsrWave8 / 4];
pub(crate) type Norm32Sl1 = m![[AsrWave8 % 4, TalkHidden / 32] # 256];
pub(crate) type Norm32Red1 = m![[AsrWave8 % 4, NormGroups64Asr] # 256];
pub(crate) type Norm32Cl2 = m![AsrWaves8 = 2];
pub(crate) type Norm32Sl2 = m![[AsrWave8 / 2, TalkHidden / 32] # 256];
pub(crate) type Norm32Red2 = m![[AsrWave8 / 2, NormGroups64Asr] # 256];
pub(crate) type Norm32Cl4 = m![AsrWaves8 = 4 / 2];
pub(crate) type Norm32Sl4 = m![[AsrWaves8 = 4 % 2, AsrWave8 / 4, TalkHidden / 32] # 256];
pub(crate) type Norm32Red4 = m![[AsrWaves8 = 4 % 2, AsrWave8 / 4, NormGroups64Asr] # 256];
pub(crate) type BlkNorm32Slices = m![Tile64 % 32 / 8, TalkHidden / 32];
pub(crate) type AsrBlkNorm32Red = m![Tile64 % 32 / 8, NormGroups64Asr];

pub(crate) type Sl464Cl<Out> = m![Out / ({ HalfOf<Out> })];
pub(crate) type Sl464Sl<Out> = m![
    Out % ({ HalfOf<Out> }) / ({ EighthOf<Out> }),
    TalkHidden / ({ SixtyFourthOf<TalkHidden> })
];
pub(crate) type Sl464Red<Out> = m![
    Out % ({ HalfOf<Out> }) / ({ EighthOf<Out> }),
    NormGroups64Asr
];

pub(crate) type AttnCluster = m![TalkKvHeads / 4];
pub(crate) type AttnSlices = m![[TalkKvHeads % 4, TalkBatch] # 256];
pub(crate) type AttnSlicesW = m![TalkKvHeads % 4, AsrWaves8, AsrWave8];
pub(crate) type PrefillAttnSlices = m![[TalkKvHeads % 4, PrefillQBatch] # 256];
pub(crate) type KvSplitSlices = m![TalkKvHeads % 4, KvChunk];
pub(crate) type AttnStoreSlices32 = m![TalkKvHeads % 4, TalkGroups, Head / 64, PrefillQBatch / 4];

pub(crate) type KvHbm =
    HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>;
pub(crate) type PrefillAttnAllHbm<R> = HbmTensor<
    bf16,
    Chip,
    m![
        { Tiles64<R> },
        TalkKvHeads,
        TalkGroups,
        Head / 64,
        Head % 64 / 32,
        PrefillQBatch,
        Head % 32
    ],
>;
pub(crate) type QkvQView<'a, R> = HbmTensorView<
    'a,
    bf16,
    Chip,
    m![
        { Tiles64<R> },
        TalkKvHeads / 4,
        QkvHalves,
        TalkKvHeads % 4,
        TalkGroups,
        TwoHalves,
        PrefillQBatch,
        HalfHead
    ],
>;
pub(crate) type QkvKvView<'a, R> = HbmTensorView<
    'a,
    bf16,
    Chip,
    m![
        { Tiles64<R> },
        TalkKvHeads / 4,
        QkvQuarters,
        TalkKvHeads % 4,
        TwoHalves,
        PrefillQBatch,
        HalfHead
    ],
>;
pub(crate) type KvSplitAllView<'a, R> =
    DmTensorView<'a, bf16, Chip, AttnCluster, KvSplitSlices, m![{ Tiles64<R> }, Head]>;
pub(crate) type HeadNormDmView<'a, S> =
    DmTensorView<'a, bf16, Chip, AttnCluster, S, m![TalkLayers = 1 # 28, Head]>;
pub(crate) type Sl464NormDmView<'a, Out> = DmTensorView<
    'a,
    bf16,
    Chip,
    Sl464Cl<Out>,
    Sl464Sl<Out>,
    m![TalkLayers = 1 # 28, TalkHidden % 32],
>;
pub(crate) type PrefillRopeDm<R> =
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, HalfHead]>;
pub(crate) type PrefillPosDm<R> =
    DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, 1 # 8]>;
pub(crate) type PrefillMaskDm<R> =
    DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, 1 # 8]>;
pub(crate) type QTrf<S, GHeads> =
    TrfTensor<bf16, Chip, AttnCluster, S, m![GHeads # 8], m![Head / 16, Head % 16 # 16]>;
pub(crate) type ScalarDm<S, GHeads> = DmTensor<f32, Chip, AttnCluster, S, m![GHeads, 1 # 8]>;
pub(crate) type ScalarVrf<S, GHeads> = VrfTensor<f32, Chip, AttnCluster, S, m![GHeads, 1 # 8]>;
pub(crate) type AccDm<S, GHeads> =
    DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, GHeads # 8, Head % 32]>;
pub(crate) type DecodeMask1024Dm =
    DmTensor<f32, Chip, AttnCluster, AttnSlicesW, m![MaxAsrKvChunks256, KvChunk256]>;
pub(crate) type DecodeKv256Dm =
    DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoChunks, KvChunk128, Head]>;

pub(crate) type AsrDenseOut4In64WeightDm<In, Out> = DmTensor<
    bf16,
    Chip,
    m![Out / ({ HalfOf<Out> })],
    m![
        Out % ({ HalfOf<Out> }) / ({ EighthOf<Out> }),
        In / ({ SixtyFourthOf<In> })
    ],
    m![Out % ({ EighthOf<Out> }), In % ({ SixtyFourthOf<In> })],
>;
pub(crate) type AsrQkvWeightDm = AsrDenseOut4In64WeightDm<TalkHidden, TalkQkv>;
pub(crate) type AsrSwiGluWeightDm = DmTensor<
    bf16,
    Chip,
    m![TalkMlpThird / ({ HalfOf<TalkMlpThird> })],
    m![
        TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / ({ EighthOf<TalkMlpThird> }),
        TalkHidden / ({ SixtyFourthOf<TalkHidden> })
    ],
    m![
        GateUpSplit,
        TalkMlpThird % ({ EighthOf<TalkMlpThird> }),
        TalkHidden % ({ SixtyFourthOf<TalkHidden> })
    ],
>;
pub(crate) type DecodeResDm<W> = DmTensor<
    bf16,
    Chip,
    m![TalkHidden / ({ HalfOf<TalkHidden> })],
    <W as DecodeWaveLayout>::ResKept,
    m![AsrWave8, TalkHidden % 32],
>;

const _: () = assert!(AsrKvCap::SIZE == MaxAsrKvChunks::SIZE * KvChunk::SIZE);
const _: () = assert!(AsrKvCap::SIZE == MaxAsrKvChunks128::SIZE * KvChunk128::SIZE);
const _: () = assert!(TwoChunks::SIZE * KvChunk::SIZE == KvChunk128::SIZE);
const _: () = assert!(MaxAsrKvChunks128::SIZE * TwoChunks::SIZE == MaxAsrKvChunks::SIZE);
const _: () = assert!(AsrKvCap::SIZE == MaxAsrKvChunks256::SIZE * KvChunk256::SIZE);
const _: () = assert!(MaxAsrKvChunks512::SIZE * 8 == MaxAsrKvChunks::SIZE);
const _: () = assert!(AsrKvSlots::SIZE == TalkKvHeads::SIZE * AsrBatch::SIZE * AsrKvCap::SIZE);
const _: () =
    assert!(AsrKvChunksTotal::SIZE == TalkKvHeads::SIZE * AsrBatch::SIZE * MaxAsrKvChunks::SIZE);
const _: () = assert!(
    LmVocabPad::SIZE == LmPasses::SIZE * LmClusters::SIZE * LmOutBlocks::SIZE * LmPassVocab::SIZE
);
const _: () = assert!(LmVocabPad::SIZE >= AsrVocab::SIZE);
const _: () = assert!(LmInParts::SIZE * LmInPart::SIZE == TalkHidden::SIZE);
const _: () = assert!(LmPartBlocks4::SIZE * 64 == LmInPart::SIZE);
const _: () = assert!(Tile64::SIZE == AsrWaves8::SIZE * AsrWave8::SIZE);
const _: () = assert!(AsrBatch::SIZE == AsrWaves8::SIZE * AsrWave8::SIZE);
const _: () = assert!(PrefillKeep::SIZE == 2 * AsrWave8::SIZE);

#[derive(Clone, Debug)]
pub struct HalfAxis<A>(PhantomData<A>);

impl<A: AxisName> AxisName for HalfAxis<A> {
    const NAME: Ident = Ident::new("HalfAxis");
    const SIZE: usize = {
        assert!(A::SIZE.is_multiple_of(2));
        A::SIZE / 2
    };
}

#[derive(Clone, Debug)]
pub struct RowTiles64<R>(PhantomData<R>);

impl<R: AxisName> AxisName for RowTiles64<R> {
    const NAME: Ident = Ident::new("RowTiles64");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(Tile64::SIZE));
        R::SIZE / Tile64::SIZE
    };
}

#[derive(Clone, Debug)]
pub struct Eighth<A>(PhantomData<A>);

impl<A: AxisName> AxisName for Eighth<A> {
    const NAME: Ident = Ident::new("Eighth");
    const SIZE: usize = A::SIZE / 8;
}

#[derive(Clone, Debug)]
pub struct SixtyFourth<A>(PhantomData<A>);

impl<A: AxisName> AxisName for SixtyFourth<A> {
    const NAME: Ident = Ident::new("SixtyFourth");
    const SIZE: usize = A::SIZE / 64;
}

/// Compile-time 64-row tile iterator separating prefix tiles from the final tile.
pub trait RowTiles: AxisName {
    const LAST_TILE: usize;
    fn for_each_prefix_tile(f: impl FnMut(usize));
}

macro_rules! impl_row_tiles {
    ($ty:ty, 0) => {
        impl RowTiles for $ty {
            const LAST_TILE: usize = 0;
            fn for_each_prefix_tile(_f: impl FnMut(usize)) {}
        }
    };
    ($ty:ty, 1) => {
        impl RowTiles for $ty {
            const LAST_TILE: usize = 1;
            fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
                f(0);
            }
        }
    };
    ($ty:ty, $last:literal) => {
        impl RowTiles for $ty {
            const LAST_TILE: usize = $last;
            fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
                #[unroll]
                for tile in 0..$last {
                    f(tile);
                }
            }
        }
    };
}

impl_row_tiles!(PrefillQBatch, 0);
impl_row_tiles!(PrefillRows, 1);
impl_row_tiles!(PrefillRows256, 3);
impl_row_tiles!(PrefillRows384, 5);
impl_row_tiles!(PrefillRows512, 7);
impl_row_tiles!(PrefillRows640, 9);
impl_row_tiles!(PrefillRows768, 11);

/// Compile-time number of 64-row blocks in a prefill launch (`1, 2, 4, 6, 8, 10, 12`).
pub trait PrefillShape: RowTiles {
    const BLOCKS: usize;

    /// Store `R::BLOCKS` aligned KV chunks into `k_layer`/`v_layer` at `(base_slot, base_chunk..)`.
    /// Power-of-two shapes (`R in {128, 256, 512}`) remap in-DM (`to_dm_view`) and write all `R`
    /// tokens in one contiguous `to_hbm_view` for K and one for V when `base_chunk == 0`,
    /// eliminating `2 * R::BLOCKS` per-block `Cluster:sync` barriers.
    fn store_kv_all_aligned(
        device: &mut Device,
        k_split_all: KvSplitAllView<'_, Self>,
        v_split_all: KvSplitAllView<'_, Self>,
        kv: &mut AsrKv,
        l: usize,
        base_slot: usize,
        base_chunk: usize,
    ) {
        kv_prefill::store_kv_all_aligned_per_block::<Self>(
            device,
            k_split_all,
            v_split_all,
            kv,
            l,
            base_slot,
            base_chunk,
        );
    }
}

macro_rules! impl_prefill_shape_contig {
    ($ty:ty, $blocks:literal, $max_chunks:ty, $chunk_div:literal, $chunks_n:literal) => {
        impl PrefillShape for $ty {
            const BLOCKS: usize = $blocks;

            #[inline(always)]
            fn store_kv_all_aligned(
                device: &mut Device,
                k_split_all: KvSplitAllView<'_, Self>,
                v_split_all: KvSplitAllView<'_, Self>,
                kv: &mut AsrKv,
                l: usize,
                base_slot: usize,
                base_chunk: usize,
            ) {
                if base_chunk == 0 {
                    type SlC = m![TalkKvHeads % 4, { Tiles64<$ty> }, KvChunk / $chunk_div];
                    macro_rules! write_kv {
                        ($split:expr, $dst:expr) => {{
                            let mut contig: DmTensor<
                                bf16,
                                Chip,
                                AttnCluster,
                                SlC,
                                m![KvChunk % $chunk_div, Head],
                            > = DmTensor::new();
                            $split.to_dm_view(&mut device.tdma, contig.view_mut());
                            // SAFETY: `MaxAsrKvChunks == $max_chunks * Tiles64<$ty>`.
                            let grp: HbmTensorViewMut<
                                '_,
                                bf16,
                                Chip,
                                m![TalkKvHeads, AsrBatch, $max_chunks, { Tiles64<$ty> }, KvChunk, Head],
                            > = unsafe { $dst.view_mut().reshape() };
                            contig.view().to_hbm_view(
                                &mut device.tdma,
                                grp.tile::<m![AsrBatch], 1, m![
                                    TalkKvHeads,
                                    AsrBatch = 1 #{!} 64,
                                    $max_chunks,
                                    { Tiles64<$ty> },
                                    KvChunk,
                                    Head
                                ]>(base_slot)
                                .tile::<m![$max_chunks], 1, m![
                                    TalkKvHeads,
                                    AsrBatch = 1 #{!} 64,
                                    $max_chunks = 1 #{!} $chunks_n,
                                    { Tiles64<$ty> },
                                    KvChunk,
                                    Head
                                ]>(0),
                            );
                        }};
                    }
                    write_kv!(k_split_all, kv.k[l]);
                    write_kv!(v_split_all, kv.v[l]);
                } else {
                    kv_prefill::store_kv_all_aligned_per_block::<Self>(
                        device,
                        k_split_all,
                        v_split_all,
                        kv,
                        l,
                        base_slot,
                        base_chunk,
                    );
                }
            }
        }
    };
}

macro_rules! impl_prefill_shape_by_pairs {
    ($ty:ty, $blocks:literal) => {
        impl PrefillShape for $ty {
            const BLOCKS: usize = $blocks;

            #[inline(always)]
            fn store_kv_all_aligned(
                device: &mut Device,
                k_split_all: KvSplitAllView<'_, Self>,
                v_split_all: KvSplitAllView<'_, Self>,
                kv: &mut AsrKv,
                l: usize,
                base_slot: usize,
                base_chunk: usize,
            ) {
                kv_prefill::store_kv_all_aligned_by_pairs::<Self>(
                    device,
                    k_split_all,
                    v_split_all,
                    kv,
                    l,
                    base_slot,
                    base_chunk,
                );
            }
        }
    };
}

impl PrefillShape for PrefillQBatch {
    const BLOCKS: usize = 1;
}

impl_prefill_shape_contig!(PrefillRows, 2, MaxAsrKvChunks128, 2, 8);
impl_prefill_shape_contig!(PrefillRows256, 4, MaxAsrKvChunks256, 4, 4);
impl_prefill_shape_by_pairs!(PrefillRows384, 6);
impl_prefill_shape_contig!(PrefillRows512, 8, MaxAsrKvChunks512, 8, 2);
impl_prefill_shape_by_pairs!(PrefillRows640, 10);
impl_prefill_shape_by_pairs!(PrefillRows768, 12);

pub(crate) trait DecodeWaveLayout: AxisName {
    type ResKept: M;
}

impl DecodeWaveLayout for AsrW1 {
    type ResKept = m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 8];
}

impl DecodeWaveLayout for AsrW2 {
    type ResKept = m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 4, AsrWaves8 = 2];
}

impl DecodeWaveLayout for AsrW4 {
    type ResKept = m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 2, AsrWaves8 = 4];
}

impl DecodeWaveLayout for AsrWaves8 {
    type ResKept = m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, AsrWaves8 / 4, AsrWaves8 % 4];
}

/// Persistent dense chunked KV cache for all 28 Qwen3-ASR 1.7B layers (`7.0 GiB` HBM):
/// `[TalkKvHeads=8, AsrBatch=64, MaxAsrKvChunks=16, KvChunk=64, Head=128]` (`cap = 1024`).
#[derive(DeviceSend)]
pub struct AsrKv {
    pub k: Slice<KvHbm>,
    pub v: Slice<KvHbm>,
}

/// Fast device-side zero-initializer for one `AsrKv` layer tensor.
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct ZeroAsrKvLayer;

impl<E> Module<&HbmTensor<bf16, Chip, m![KvChunk, Head]>, E, &mut KvHbm> for ZeroAsrKvLayer {
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut KvHbm,
        zero_chunk: &HbmTensor<bf16, Chip, m![KvChunk, Head]>,
    ) {
        let z_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![KvChunk, Head]> =
            zero_chunk.to_dm(&mut device.tdma);
        for c in 0..MaxAsrKvChunks::SIZE {
            z_dm.view().to_hbm_view(
                &mut device.tdma,
                kv.view_mut().tile::<m![MaxAsrKvChunks], 1, m![
                    TalkKvHeads,
                    AsrBatch,
                    MaxAsrKvChunks = 1 #{!} 16,
                    KvChunk,
                    Head
                ]>(c),
            );
        }
    }
}
