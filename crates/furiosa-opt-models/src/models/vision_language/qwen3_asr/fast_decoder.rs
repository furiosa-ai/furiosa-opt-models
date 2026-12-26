//! Single-launch 8-PE (`#[device(chip = 1, pe = 8)]`, 2 clusters = 512 slices) Qwen3-ASR 1.7B
//! text decoder with:
//! - Wave-sliced (`B <= 8 / 16 / 32 / 64`, `1 / 2 / 4 / 8` waves of 8 rows) dual-cluster BF16
//!   GEMMs reusing `FastTalkerLayer` weights, with VRF-fused single-pass residual add for `B <= 16`
//!   and wave-sliced KV cache reads.
//! - Fused `final_norm + DualDenseLmHeadArgmax` (`2048 -> 151,936 -> i32 argmax`) streaming
//!   slice-contiguous weight passes (`15 x 41.9 MB`) directly through DM against TRF-resident
//!   activations with double-buffered DMA prefetch and ZERO logit HBM writes.
//! - Multi-clip tightly packed prefill (`R = 64, 128, 256, 512`) with on-device token + audio
//!   embedding assembly (`assemble_prefill`), hybrid homogeneous-broadcast / mixed-gather per-clip
//!   causal attention over `AsrKv`, multi-chunk prompt continuation (`<= 1023` tokens), and fused
//!   step-0 LM head + argmax for up to `16` clips per launch.

use furiosa_opt_std::prelude::*;

use crate::load::{Checkpoint, Context, Load, LoadError};

use crate::models::decoder::attention::Head;

use core::marker::PhantomData;

use crate::ops::index::gather::Gather;

use crate::ops::normalization::{Lanes, Root, Scale, Squares};

use crate::ops::vector::Silu as _;

use crate::tensor::parallel::Chip;

use crate::{Module, Op};

const ROPE_THETA: f64 = 1_000_000.0;

const ATTN_SCALE: f32 = 0.08838834764831845; // 1.0 / sqrt(128.0)

const MASKED_ATTN: f32 = -1e4;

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
    KvChunk = 64
];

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

type HalfOf<A> = Symbol<HalfAxis<A>>;

type Tiles64<R> = Symbol<RowTiles64<R>>;

type Blk<R, A> = m![{ Tiles64<R> }, A / 64, Tile64, A % 64];

type BlkNormCluster = m![Tile64 / 32];

type BlkNormSlices = m![[Tile64 % 32 / 4, TalkHidden / 64] # 256];

type BlkNormReduced = m![[Tile64 % 32 / 4, NormGroups32] # 256];

type BlkNormLanes = Lanes<
    m![Tile64 % 4, TalkHidden % 64 / 8],
    m![TalkHidden % 8],
    m![Tile64 % 4, TalkHidden % 64 / 4],
    m![TalkHidden % 4],
    m![Tile64 % 4, TalkHidden % 64 / 16],
    m![TalkHidden % 16],
>;

type AttnCluster = m![TalkKvHeads / 4];

type AttnSlices = m![[TalkKvHeads % 4, TalkBatch] # 256];

type PrefillAttnSlices = m![[TalkKvHeads % 4, PrefillQBatch] # 256];

/// Compile-time 64-row tile iterator separating prefix tiles from the final tile.
pub trait RowTiles: AxisName {
    const LAST_TILE: usize;
    fn for_each_prefix_tile(f: impl FnMut(usize));
}

impl RowTiles for PrefillQBatch {
    const LAST_TILE: usize = 0;
    fn for_each_prefix_tile(_f: impl FnMut(usize)) {}
}

impl RowTiles for PrefillRows {
    const LAST_TILE: usize = 1;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        f(0);
    }
}

impl RowTiles for PrefillRows256 {
    const LAST_TILE: usize = 3;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 0..3 {
            f(tile);
        }
    }
}

const ASR_EPSILON: usize = 1e-6_f32.to_bits() as usize;

const ARGMAX_SCALE: f32 = 1.0e38;

const LM_PAD_BIAS: f32 = -1.0e30;

axes![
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

/// Contiguous wave-sized activation block for decode (`W in {AsrW1, AsrW2, AsrW4, AsrWaves8}`):
/// eliminates 8x/4x/2x HBM stride gaps across all 28 layers of decode activation DMAs.
type BlkW32<W, F> = m![F / 32, W, AsrWave8, F % 32];

type Blk32<R, F> = m![{ Tiles64<R> }, F / 32, Tile64, F % 32];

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

impl RowTiles for PrefillRows384 {
    const LAST_TILE: usize = 5;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 0..5 {
            f(tile);
        }
    }
}

impl RowTiles for PrefillRows512 {
    const LAST_TILE: usize = 7;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 0..7 {
            f(tile);
        }
    }
}

impl RowTiles for PrefillRows640 {
    const LAST_TILE: usize = 9;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 0..9 {
            f(tile);
        }
    }
}

impl RowTiles for PrefillRows768 {
    const LAST_TILE: usize = 11;
    fn for_each_prefix_tile(mut f: impl FnMut(usize)) {
        #[unroll]
        for tile in 0..11 {
            f(tile);
        }
    }
}

/// Compile-time number of 64-row blocks in a prefill launch (`1, 2, 4, 6, 8, 10, 12`).
pub trait PrefillShape: RowTiles {
    const BLOCKS: usize;

    /// Store `R::BLOCKS` aligned KV chunks into `k_layer`/`v_layer` at `(base_slot, base_chunk..)`.
    /// Power-of-two shapes (`R in {128, 256, 512}`) remap in-DM (`to_dm_view`) and write ALL `R`
    /// tokens in ONE single contiguous `to_hbm_view` for K and ONE for V when `base_chunk % BLOCKS == 0`,
    /// eliminating `2 * R::BLOCKS` per-block `Cluster:sync` barriers (`-0.8 ms` on `R=512`).
    fn store_kv_all_aligned(
        device: &mut Device,
        k_split_all: DmTensorView<
            '_,
            bf16,
            Chip,
            m![TalkKvHeads / 4],
            m![TalkKvHeads % 4, KvChunk],
            m![{ Tiles64<Self> }, Head],
        >,
        v_split_all: DmTensorView<
            '_,
            bf16,
            Chip,
            m![TalkKvHeads / 4],
            m![TalkKvHeads % 4, KvChunk],
            m![{ Tiles64<Self> }, Head],
        >,
        kv: &mut AsrKv,
        l: usize,
        base_slot: usize,
        base_chunk: usize,
    ) {
        store_kv_all_aligned_per_block::<Self>(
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
                k_split_all: DmTensorView<'_, bf16, Chip, m![TalkKvHeads / 4], m![TalkKvHeads % 4, KvChunk], m![{ Tiles64<Self> }, Head]>,
                v_split_all: DmTensorView<'_, bf16, Chip, m![TalkKvHeads / 4], m![TalkKvHeads % 4, KvChunk], m![{ Tiles64<Self> }, Head]>,
                kv: &mut AsrKv,
                l: usize,
                base_slot: usize,
                base_chunk: usize,
            ) {
                if base_chunk == 0 {
                    type SlC = m![TalkKvHeads % 4, { Tiles64<$ty> }, KvChunk / $chunk_div];
                    macro_rules! write_kv {
                        ($split:expr, $dst:expr) => {{
                            let mut contig: DmTensor<bf16, Chip, m![TalkKvHeads / 4], SlC, m![KvChunk % $chunk_div, Head]> = DmTensor::new();
                            $split.to_dm_view(&mut device.tdma, contig.view_mut());
                            let grp: HbmTensorViewMut<'_, bf16, Chip, m![TalkKvHeads, AsrBatch, $max_chunks, { Tiles64<$ty> }, KvChunk, Head]> =
                                unsafe { $dst.view_mut().reshape() };
                            contig.view().to_hbm_view(
                                &mut device.tdma,
                                grp
                                    .tile::<m![AsrBatch], 1, m![TalkKvHeads, AsrBatch = 1 #{!} 64, $max_chunks, { Tiles64<$ty> }, KvChunk, Head]>(base_slot)
                                    .tile::<m![$max_chunks], 1, m![TalkKvHeads, AsrBatch = 1 #{!} 64, $max_chunks = 1 #{!} $chunks_n, { Tiles64<$ty> }, KvChunk, Head]>(0),
                            );
                        }};
                    }
                    write_kv!(k_split_all, kv.k[l]);
                    write_kv!(v_split_all, kv.v[l]);
                } else {
                    store_kv_all_aligned_per_block::<Self>(device, k_split_all, v_split_all, kv, l, base_slot, base_chunk);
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
                k_split_all: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    m![TalkKvHeads / 4],
                    m![TalkKvHeads % 4, KvChunk],
                    m![{ Tiles64<Self> }, Head],
                >,
                v_split_all: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    m![TalkKvHeads / 4],
                    m![TalkKvHeads % 4, KvChunk],
                    m![{ Tiles64<Self> }, Head],
                >,
                kv: &mut AsrKv,
                l: usize,
                base_slot: usize,
                base_chunk: usize,
            ) {
                store_kv_all_aligned_by_pairs::<Self>(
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

// ============================================================================
// Persistent Dense Chunked KV Cache (`AsrKv`, `7.0 GiB` for 28 layers x 64 x 1024)
// ============================================================================

/// Persistent dense chunked KV cache for all 28 Qwen3-ASR 1.7B layers (`7.0 GiB` HBM):
/// `[TalkKvHeads=8, AsrBatch=64, MaxAsrKvChunks=16, KvChunk=64, Head=128]` (`cap = 1024`).
#[derive(DeviceSend)]
pub struct AsrKv {
    pub k: Slice<HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>>,
    pub v: Slice<HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>>,
}

/// Fast device-side zero-initializer for one `AsrKv` layer tensor.
#[derive(Default, Clone, Copy, DeviceSend)]
pub struct ZeroAsrKvLayer;

impl<E>
    Module<
        &HbmTensor<bf16, Chip, m![KvChunk, Head]>,
        E,
        &mut HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    > for ZeroAsrKvLayer
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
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

// ============================================================================
// Fused `DualDenseLmHeadArgmax` (`2048 -> 151,936 -> i32 argmax`, ZERO logit HBM writes)
// ============================================================================

type LmCl = m![LmClusters];

type LmSl = m![LmOutBlocks, LmInParts];

type LmRed = m![LmOutBlocks, 1 # 8];

type LmWeightDm = DmTensor<bf16, Chip, LmCl, LmSl, m![LmPassVocab, LmInPart]>;

/// Slice-contiguous dual-cluster streaming LM head + exact first-index greedy argmax over
/// `151,936` vocabulary tokens padded to `153,600 = 15 passes x 2 clusters x 32 blocks x 160 rows`.
///
/// Activations (`[B, 2048]`) are loaded into TRF once; each pass streams a single contiguous
/// `41.94 MB` slice-contiguous weight slab (`80 KB/slice`) from HBM to DM with double-buffered
/// prefetch while contracting and reducing the previous pass directly in DM/VRF.
#[derive(DeviceSend)]
pub struct DualDenseLmHeadArgmax {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            LmPasses,
            LmClusters,
            LmOutBlocks,
            LmInParts,
            LmPassVocab,
            LmInPart
        ],
    >,
    /// Pre-scaled exact Q0.31 reverse token ranks `((LmVocabPad - 1 - token_id) as f32) * 2^-31`,
    /// where `token_id = (((pass * 2 + cl) * 32 + blk) * 160) + row`.
    pub ranks_q31: HbmTensor<f32, Chip, m![LmPasses, LmClusters, LmOutBlocks, LmPassVocab]>,
    /// Bias applied ONLY on the final pass (`pass == 14`): `0.0` for valid tokens `< 151,936` and
    /// `-1e30` for padding rows `>= 151,936`.
    pub last_pad_bias: HbmTensor<f32, Chip, m![LmClusters, LmOutBlocks, LmPassVocab]>,
}

impl DualDenseLmHeadArgmax {
    pub fn pack(cx: &mut Context<'_>, embed_w: &[bf16]) -> Result<Self, LoadError> {
        assert_eq!(
            embed_w.len(),
            AsrVocab::SIZE * TalkHidden::SIZE,
            "embed_tokens shape must be [151936, 2048]"
        );
        let mut packed = vec![bf16::from_f32(0.0); LmVocabPad::SIZE * TalkHidden::SIZE];
        let mut ranks_f32 = Vec::with_capacity(LmVocabPad::SIZE);
        let mut last_pad_bias =
            Vec::with_capacity(LmClusters::SIZE * LmOutBlocks::SIZE * LmPassVocab::SIZE);

        let mut dst = 0usize;
        for pass in 0..LmPasses::SIZE {
            for cl in 0..LmClusters::SIZE {
                for blk in 0..LmOutBlocks::SIZE {
                    let base_tok = ((pass * LmClusters::SIZE + cl) * LmOutBlocks::SIZE + blk)
                        * LmPassVocab::SIZE;
                    for row in 0..LmPassVocab::SIZE {
                        let tok = base_tok + row;
                        let rank = (LmVocabPad::SIZE - 1 - tok) as f32;
                        ranks_f32.push(rank);
                        if pass + 1 == LmPasses::SIZE {
                            last_pad_bias.push(if tok < AsrVocab::SIZE {
                                0.0
                            } else {
                                LM_PAD_BIAS
                            });
                        }
                    }
                    for part in 0..LmInParts::SIZE {
                        let col_base = part * LmInPart::SIZE;
                        for row in 0..LmPassVocab::SIZE {
                            let tok = base_tok + row;
                            if tok < AsrVocab::SIZE {
                                let src_row = &embed_w[tok * TalkHidden::SIZE + col_base
                                    ..tok * TalkHidden::SIZE + col_base + LmInPart::SIZE];
                                packed[dst..dst + LmInPart::SIZE].copy_from_slice(src_row);
                            }
                            dst += LmInPart::SIZE;
                        }
                    }
                }
            }
        }

        let weight = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![
                    LmPasses,
                    LmClusters,
                    LmOutBlocks,
                    LmInParts,
                    LmPassVocab,
                    LmInPart
                ],
            >::from_vec(packed),
        )?;
        let ranks_q31 = HbmTensor::load(
            cx,
            HostTensor::<f32, m![LmPasses, LmClusters, LmOutBlocks, LmPassVocab]>::from_vec(
                ranks_f32,
            ),
        )?;
        let last_pad_bias = HbmTensor::load(
            cx,
            HostTensor::<f32, m![LmClusters, LmOutBlocks, LmPassVocab]>::from_vec(last_pad_bias),
        )?;
        Ok(Self {
            weight,
            ranks_q31,
            last_pad_bias,
        })
    }

    fn stage_pass(&self, device: &mut Device, pass: usize) -> LmWeightDm {
        self.weight
            .view()
            .tile::<m![LmPasses], 1, m![
                LmPasses = 1 # 15,
                LmClusters,
                LmOutBlocks,
                LmInParts,
                LmPassVocab,
                LmInPart
            ]>(pass)
            .to_dm(&mut device.tdma)
    }

    fn stage_pass_into(&self, device: &mut Device, pass: usize, dst: &mut LmWeightDm) {
        self.weight
            .view()
            .tile::<m![LmPasses], 1, m![
                LmPasses = 1 # 15,
                LmClusters,
                LmOutBlocks,
                LmInParts,
                LmPassVocab,
                LmInPart
            ]>(pass)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    }

    /// Run streaming LM head + exact greedy argmax over the first `WAVES` (`1, 2, 4, 8`)
    /// waves of `h_norm_blk` (`Blk<AsrBatch, TalkHidden>`), returning `[AsrBatch]` `i32` tokens
    /// (with valid outputs in `0..WAVES * 8`). `pass0_w` may be prefetched earlier.
    pub(crate) fn run_waves_staged<const WAVES: usize>(
        &self,
        device: &mut Device,
        pass0_w: LmWeightDm,
        h_norm_blk: &HbmTensor<bf16, Chip, Blk<AsrBatch, TalkHidden>>,
    ) -> HbmTensor<i32, Chip, m![AsrBatch]> {
        // SAFETY: `Tiles64<AsrBatch> == 1`, `TalkHidden / 64 == LmInParts * LmPartBlocks4`,
        // `Tile64 == AsrWaves8 * AsrWave8`.
        let h_view: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                LmInParts,
                LmPartBlocks4,
                AsrWaves8,
                AsrWave8,
                TalkHidden % 64
            ],
        > = unsafe { h_norm_blk.view().reshape() };

        let ranks_dm: DmTensor<f32, Chip, LmCl, LmRed, m![LmPasses, LmPassVocab]> =
            self.ranks_q31.to_dm(&mut device.tdma);
        let pad_bias_dm: DmTensor<f32, Chip, LmCl, LmRed, m![LmPassVocab]> =
            self.last_pad_bias.to_dm(&mut device.tdma);

        let mut out_2d: HbmTensor<i32, Chip, m![AsrWaves8, AsrWave8]> = HbmTensor::new();

        macro_rules! select_cl_rank {
            (true, $w:literal, $device:expr, $gathered_rank:expr, $shifted_blks:expr) => {{
                // Split 8 waves into 2 halves of 4 waves so `granks_vrf` stays 4 KB (<= VRF).
                let grank_split: DmTensorView<
                    '_,
                    i32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![LmOutBlocks, TwoHalvesW, AsrFourWaves, AsrWave8],
                > = unsafe { $gathered_rank.view().reshape() };
                let sblk_split: DmTensorView<
                    '_,
                    f32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![LmOutBlocks, TwoHalvesW, AsrFourWaves, AsrWave8],
                > = unsafe { $shifted_blks.view().reshape() };
                let mut out_rank_split: DmTensor<
                    i32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![TwoHalvesW, AsrFourWaves, AsrWave8],
                > = DmTensor::new();
                #[unroll]
                for half in 0..TwoHalvesW::SIZE {
                    let granks_vrf: VrfTensor<
                        i32,
                        Chip,
                        LmCl,
                        m![1 # 256],
                        m![AsrFourWaves, LmOutBlocks, AsrWave8],
                    > = $device
                        .sub
                        .begin(grank_split.clone().tile::<
                            m![TwoHalvesW],
                            1,
                            m![LmOutBlocks, TwoHalvesW = 1 # 2, AsrFourWaves, AsrWave8],
                        >(half))
                        .fetch::<m![AsrFourWaves, LmOutBlocks], m![AsrWave8]>()
                        .collect::<m![AsrFourWaves, LmOutBlocks], m![AsrWave8]>()
                        .to_vrf();
                    $device
                        .main
                        .begin(sblk_split.clone().tile::<
                            m![TwoHalvesW],
                            1,
                            m![LmOutBlocks, TwoHalvesW = 1 # 2, AsrFourWaves, AsrWave8],
                        >(half))
                        .fetch::<m![AsrFourWaves, LmOutBlocks], m![AsrWave8]>()
                        .collect::<m![AsrFourWaves, LmOutBlocks], m![AsrWave8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_reinterpret::<i32>()
                        .vector_fxp(FxpBinaryOp::AddFxpSat, &granks_vrf)
                        .vector_narrow_split::<
                            m![AsrFourWaves, LmOutBlocks, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >()
                        .vector_intra_slice_reduce::<
                            LmOutBlocks,
                            m![AsrFourWaves, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >(IntraSliceReduceOpI32::Max)
                        .vector_widen_concat::<m![AsrFourWaves], m![AsrWave8]>()
                        .vector_final()
                        .commit_trim::<m![AsrWave8]>()
                        .commit_view(out_rank_split.view_mut().tile::<
                            m![TwoHalvesW],
                            1,
                            m![TwoHalvesW = 1 #{!} 2, AsrFourWaves, AsrWave8],
                        >(half));
                }
                unsafe { out_rank_split.reshape() }
            }};
            (false, $w:literal, $device:expr, $gathered_rank:expr, $shifted_blks:expr) => {{
                let granks_vrf: VrfTensor<
                    i32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![AsrWaves8 = $w, LmOutBlocks, AsrWave8],
                > = $device
                    .sub
                    .begin($gathered_rank.view())
                    .fetch::<m![AsrWaves8 = $w, LmOutBlocks], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w, LmOutBlocks], m![AsrWave8]>()
                    .to_vrf();
                $device
                    .main
                    .begin($shifted_blks.view())
                    .fetch::<m![AsrWaves8 = $w, LmOutBlocks], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w, LmOutBlocks], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_reinterpret::<i32>()
                    .vector_fxp(FxpBinaryOp::AddFxpSat, &granks_vrf)
                    .vector_narrow_split::<
                        m![AsrWaves8 = $w, LmOutBlocks, AsrWave8 / 4],
                        m![AsrWave8 % 4],
                    >()
                    .vector_intra_slice_reduce::<
                        LmOutBlocks,
                        m![AsrWaves8 = $w, AsrWave8 / 4],
                        m![AsrWave8 % 4],
                    >(IntraSliceReduceOpI32::Max)
                    .vector_widen_concat::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
                    .commit()
            }};
        }

        macro_rules! run_lm_waves {
            ($w:literal, $w_pad:literal, $split_blocks:tt) => {{
                let h_dm: DmTensor<
                    bf16,
                    Chip,
                    LmCl,
                    LmSl,
                    m![LmPartBlocks4, AsrWaves8 = $w, AsrWave8, TalkHidden % 64],
                > = h_view
                    .tile::<m![AsrWaves8], $w, m![
                        LmInParts,
                        LmPartBlocks4,
                        AsrWaves8 = $w # 8,
                        AsrWave8,
                        TalkHidden % 64
                    ]>(0)
                    .to_dm(&mut device.tdma);

                let h_trf: TrfTensor<
                    bf16,
                    Chip,
                    LmCl,
                    LmSl,
                    m![AsrWave8],
                    m![AsrWaves8 = $w, LmPartBlocks4, TalkHidden % 64 / 16, TalkHidden % 16 # 16],
                > = device
                    .sub
                    .begin(h_dm.view())
                    .fetch::<
                        m![AsrWave8, AsrWaves8 = $w, LmPartBlocks4, TalkHidden % 64 / 16],
                        m![TalkHidden % 16],
                    >()
                    .collect::<
                        m![AsrWave8, AsrWaves8 = $w, LmPartBlocks4, TalkHidden % 64 / 16],
                        m![TalkHidden % 16 # 16],
                    >()
                    .to_trf();
                drop(h_dm);

                let mut pass_maxes: DmTensor<
                    f32,
                    Chip,
                    LmCl,
                    LmRed,
                    m![LmPasses, AsrWaves8 = $w, AsrWave8],
                > = DmTensor::new();
                let mut pass_ranks: DmTensor<
                    i32,
                    Chip,
                    LmCl,
                    LmRed,
                    m![LmPasses, AsrWaves8 = $w, AsrWave8],
                > = DmTensor::new();

                let mut cur_w = pass0_w;
                #[unroll]
                for pass in 0..LmPasses::SIZE {
                    let mut next_w: LmWeightDm = DmTensor::new();
                    if pass + 1 < LmPasses::SIZE {
                        self.stage_pass_into(device, pass + 1, &mut next_w);
                    }
                    // SAFETY: `LmInPart == LmPartBlocks4 * (TalkHidden % 64)` (`256 == 4 * 64`).
                    let cur_w_3d: DmTensorView<
                        '_,
                        bf16,
                        Chip,
                        LmCl,
                        LmSl,
                        m![LmPassVocab, LmPartBlocks4, TalkHidden % 64],
                    > = unsafe { cur_w.view().reshape() };

                    let logits: DmTensor<
                        f32,
                        Chip,
                        LmCl,
                        LmRed,
                        m![LmPassVocab, AsrWaves8 = $w # $w_pad, AsrWave8],
                    > = if pass + 1 == LmPasses::SIZE {
                        let pad_vrf: VrfTensor<f32, Chip, LmCl, LmRed, m![LmPassVocab]> = device
                            .sub
                            .begin(pad_bias_dm.view())
                            .fetch::<m![LmPassVocab / 8], m![LmPassVocab % 8]>()
                            .collect::<m![LmPassVocab / 8], m![LmPassVocab % 8]>()
                            .to_vrf();
                        device
                            .main
                            .begin(cur_w_3d)
                            .fetch::<
                                m![LmPassVocab, LmPartBlocks4, TalkHidden % 64 / 16],
                                m![TalkHidden % 16],
                            >()
                            .collect::<
                                m![LmPassVocab, LmPartBlocks4, TalkHidden % 64 / 16],
                                m![TalkHidden % 16 # 16],
                            >()
                            .contract_outer::<
                                m![LmPassVocab, LmPartBlocks4, TalkHidden % 64 / 16, AsrWaves8 = $w],
                                m![TalkHidden % 16 # 16],
                                _,
                                _,
                                _,
                            >(&h_trf)
                            .contract_packet::<m![1]>()
                            .contract_time::<m![LmPassVocab, AsrWaves8 = $w]>()
                            .contract_lane::<m![LmPassVocab, AsrWaves8 = $w], m![AsrWave8]>(
                                LaneMode::Interleaved,
                            )
                            .vector_init()
                            .vector_inter_slice_reduce::<LmRed, m![LmPassVocab, AsrWaves8 = $w]>(
                                InterSliceReduceOpF32::Add,
                            )
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_split::<
                                m![LmPassVocab, AsrWaves8 = $w, AsrWave8 / 4],
                                m![AsrWave8 % 4],
                            >()
                            .vector_fp_binary(FpBinaryOp::AddF, &pad_vrf)
                            .vector_widen_concat::<m![LmPassVocab, AsrWaves8 = $w], m![AsrWave8]>()
                            .vector_final()
                            .commit_trim::<m![AsrWave8]>()
                            .commit()
                    } else {
                        device
                            .main
                            .begin(cur_w_3d)
                            .fetch::<
                                m![LmPassVocab, LmPartBlocks4, TalkHidden % 64 / 16],
                                m![TalkHidden % 16],
                            >()
                            .collect::<
                                m![LmPassVocab, LmPartBlocks4, TalkHidden % 64 / 16],
                                m![TalkHidden % 16 # 16],
                            >()
                            .contract_outer::<
                                m![LmPassVocab, LmPartBlocks4, TalkHidden % 64 / 16, AsrWaves8 = $w],
                                m![TalkHidden % 16 # 16],
                                _,
                                _,
                                _,
                            >(&h_trf)
                            .contract_packet::<m![1]>()
                            .contract_time::<m![LmPassVocab, AsrWaves8 = $w]>()
                            .contract_lane::<m![LmPassVocab, AsrWaves8 = $w], m![AsrWave8]>(
                                LaneMode::Interleaved,
                            )
                            .vector_init()
                            .vector_inter_slice_reduce::<LmRed, m![LmPassVocab, AsrWaves8 = $w]>(
                                InterSliceReduceOpF32::Add,
                            )
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_final()
                            .commit_trim::<m![AsrWave8]>()
                            .commit()
                    };

                    // Reduce pass max over `LmPassVocab = 160` per row.
                    device
                        .main
                        .begin(logits.view())
                        .fetch::<m![AsrWaves8 = $w, LmPassVocab], m![AsrWave8]>()
                        .collect::<m![AsrWaves8 = $w, LmPassVocab], m![AsrWave8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![AsrWaves8 = $w, LmPassVocab, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >()
                        .vector_intra_slice_reduce::<
                            LmPassVocab,
                            m![AsrWaves8 = $w, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >(IntraSliceReduceOpF32::Max)
                        .vector_widen_concat::<m![AsrWaves8 = $w], m![AsrWave8]>()
                        .vector_final()
                        .commit_trim::<m![AsrWave8]>()
                        .commit_view(pass_maxes.view_mut().tile::<
                            m![LmPasses],
                            1,
                            m![LmPasses = 1 #{!} 15, AsrWaves8 = $w, AsrWave8],
                        >(pass));

                    let pmax_vrf: VrfTensor<
                        f32,
                        Chip,
                        LmCl,
                        LmRed,
                        m![AsrWaves8 = $w, AsrWave8],
                    > = device
                        .sub
                        .begin(pass_maxes.view().tile::<
                            m![LmPasses],
                            1,
                            m![LmPasses = 1 # 15, AsrWaves8 = $w, AsrWave8],
                        >(pass))
                        .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                        .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                        .to_vrf();

                    let ranks_vrf: VrfTensor<f32, Chip, LmCl, LmRed, m![LmPassVocab]> = device
                        .sub
                        .begin(ranks_dm.view().tile::<
                            m![LmPasses],
                            1,
                            m![LmPasses = 1 # 15, LmPassVocab],
                        >(pass))
                        .fetch::<m![LmPassVocab / 8], m![LmPassVocab % 8]>()
                        .collect::<m![LmPassVocab / 8], m![LmPassVocab % 8]>()
                        .to_vrf();

                    // Select largest reverse rank (lowest token ID) among exact maxima in this pass.
                    device
                        .main
                        .begin(logits.view())
                        .fetch::<m![AsrWaves8 = $w, LmPassVocab], m![AsrWave8]>()
                        .collect::<m![AsrWaves8 = $w, LmPassVocab], m![AsrWave8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![AsrWaves8 = $w, LmPassVocab, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >()
                        .vector_fp_binary(FpBinaryOp::SubF, &pmax_vrf)
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ARGMAX_SCALE)
                        .vector_fp_unary(FpUnaryOp::Exp)
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &ranks_vrf)
                        .vector_intra_slice_reduce::<
                            LmPassVocab,
                            m![AsrWaves8 = $w, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >(IntraSliceReduceOpF32::Max)
                        .vector_widen_concat::<m![AsrWaves8 = $w], m![AsrWave8]>()
                        .vector_fp_to_fxp(31)
                        .vector_final()
                        .commit_trim::<m![AsrWave8]>()
                        .commit_view(pass_ranks.view_mut().tile::<
                            m![LmPasses],
                            1,
                            m![LmPasses = 1 #{!} 15, AsrWaves8 = $w, AsrWave8],
                        >(pass));

                    cur_w = next_w;
                }
                drop(cur_w);
                drop(h_trf);

                // Step A: reduce across `LmPasses = 15` within each of the 32 blocks per cluster.
                let blk_max: DmTensor<f32, Chip, LmCl, LmRed, m![AsrWaves8 = $w, AsrWave8]> = device
                    .main
                    .begin(pass_maxes.view())
                    .fetch::<m![AsrWaves8 = $w, LmPasses], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w, LmPasses], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![AsrWaves8 = $w, LmPasses, AsrWave8 / 4],
                        m![AsrWave8 % 4],
                    >()
                    .vector_intra_slice_reduce::<
                        LmPasses,
                        m![AsrWaves8 = $w, AsrWave8 / 4],
                        m![AsrWave8 % 4],
                    >(IntraSliceReduceOpF32::Max)
                    .vector_widen_concat::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
                    .commit();

                let blk_max_vrf: VrfTensor<f32, Chip, LmCl, LmRed, m![AsrWaves8 = $w, AsrWave8]> =
                    device
                        .sub
                        .begin(blk_max.view())
                        .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                        .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                        .to_vrf();
                let shifted_passes: DmTensor<
                    f32,
                    Chip,
                    LmCl,
                    LmRed,
                    m![LmPasses, AsrWaves8 = $w, AsrWave8],
                > = device
                    .main
                    .begin(pass_maxes.view())
                    .fetch::<m![LmPasses, AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![LmPasses, AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![LmPasses, AsrWaves8 = $w, AsrWave8 / 4],
                        m![AsrWave8 % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::SubF, &blk_max_vrf)
                    .vector_widen_concat::<m![LmPasses, AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_clip(ClipBinaryOpF32::Add, 0.0f32)
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
                    .commit();
                let pranks_vrf: VrfTensor<
                    i32,
                    Chip,
                    LmCl,
                    LmRed,
                    m![AsrWaves8 = $w, LmPasses, AsrWave8],
                > = device
                    .sub
                    .begin(pass_ranks.view())
                    .fetch::<m![AsrWaves8 = $w, LmPasses], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w, LmPasses], m![AsrWave8]>()
                    .to_vrf();
                let blk_rank: DmTensor<i32, Chip, LmCl, LmRed, m![AsrWaves8 = $w, AsrWave8]> =
                    device
                        .main
                        .begin(shifted_passes.view())
                        .fetch::<m![AsrWaves8 = $w, LmPasses], m![AsrWave8]>()
                        .collect::<m![AsrWaves8 = $w, LmPasses], m![AsrWave8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_reinterpret::<i32>()
                        .vector_fxp(FxpBinaryOp::AddFxpSat, &pranks_vrf)
                        .vector_narrow_split::<
                            m![AsrWaves8 = $w, LmPasses, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >()
                        .vector_intra_slice_reduce::<
                            LmPasses,
                            m![AsrWaves8 = $w, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >(IntraSliceReduceOpI32::Max)
                        .vector_widen_concat::<m![AsrWaves8 = $w], m![AsrWave8]>()
                        .vector_final()
                        .commit_trim::<m![AsrWave8]>()
                        .commit();

                // Step B: gather all 32 blocks into slice 0 of each cluster.
                let mut gathered_max: DmTensor<
                    f32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![LmOutBlocks, AsrWaves8 = $w, AsrWave8],
                > = DmTensor::new();
                blk_max
                    .view()
                    .to_dm_view(&mut device.tdma, gathered_max.view_mut());
                let mut gathered_rank: DmTensor<
                    i32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![LmOutBlocks, AsrWaves8 = $w, AsrWave8],
                > = DmTensor::new();
                blk_rank
                    .view()
                    .to_dm_view(&mut device.tdma, gathered_rank.view_mut());

                // Per-cluster max across 32 blocks, then cross-cluster max via `cluster_swap`.
                let cl_max: DmTensor<f32, Chip, LmCl, m![1 # 256], m![AsrWaves8 = $w, AsrWave8]> =
                    device
                        .main
                        .begin(gathered_max.view())
                        .fetch::<m![AsrWaves8 = $w, LmOutBlocks], m![AsrWave8]>()
                        .collect::<m![AsrWaves8 = $w, LmOutBlocks], m![AsrWave8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![AsrWaves8 = $w, LmOutBlocks, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >()
                        .vector_intra_slice_reduce::<
                            LmOutBlocks,
                            m![AsrWaves8 = $w, AsrWave8 / 4],
                            m![AsrWave8 % 4],
                        >(IntraSliceReduceOpF32::Max)
                        .vector_widen_concat::<m![AsrWaves8 = $w], m![AsrWave8]>()
                        .vector_final()
                        .commit_trim::<m![AsrWave8]>()
                        .commit();

                let other_max: DmTensor<
                    f32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![AsrWaves8 = $w, AsrWave8],
                > = cl_max.view().cluster_swap().to_dm(&mut device.tdma);
                let other_max_vrf: VrfTensor<
                    f32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![AsrWaves8 = $w, AsrWave8],
                > = device
                    .sub
                    .begin(other_max.view())
                    .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .to_vrf();
                let global_max: DmTensor<
                    f32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![AsrWaves8 = $w, AsrWave8],
                > = device
                    .main
                    .begin(cl_max.view())
                    .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Max, &other_max_vrf)
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
                    .commit();

                // Step C: select winning rank among blocks achieving `global_max` in each cluster.
                let gmax_vrf: VrfTensor<
                    f32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![AsrWaves8 = $w, AsrWave8],
                > = device
                    .sub
                    .begin(global_max.view())
                    .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .to_vrf();
                let shifted_blks: DmTensor<
                    f32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![LmOutBlocks, AsrWaves8 = $w, AsrWave8],
                > = device
                    .main
                    .begin(gathered_max.view())
                    .fetch::<m![LmOutBlocks, AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![LmOutBlocks, AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![LmOutBlocks, AsrWaves8 = $w, AsrWave8 / 4],
                        m![AsrWave8 % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::SubF, &gmax_vrf)
                    .vector_widen_concat::<m![LmOutBlocks, AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_clip(ClipBinaryOpF32::Add, 0.0f32)
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
                    .commit();

                let cl_rank: DmTensor<i32, Chip, LmCl, m![1 # 256], m![AsrWaves8 = $w, AsrWave8]> =
                    select_cl_rank!($split_blocks, $w, device, gathered_rank, shifted_blks);

                // Step D: cross-cluster rank max and recover `token_id = (LmVocabPad - 1) - rank`.
                let other_rank: DmTensor<
                    i32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![AsrWaves8 = $w, AsrWave8],
                > = cl_rank.view().cluster_swap().to_dm(&mut device.tdma);
                let other_rank_vrf: VrfTensor<
                    i32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![AsrWaves8 = $w, AsrWave8],
                > = device
                    .sub
                    .begin(other_rank.view())
                    .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .to_vrf();
                let best_rank: DmTensor<
                    i32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![AsrWaves8 = $w, AsrWave8],
                > = device
                    .main
                    .begin(cl_rank.view())
                    .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpI32::Max, &other_rank_vrf)
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
                    .commit();
                let tokens_dm: DmTensor<
                    i32,
                    Chip,
                    LmCl,
                    m![1 # 256],
                    m![AsrWaves8 = $w, AsrWave8],
                > = device
                    .main
                    .begin(best_rank.view())
                    .fetch::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .collect::<m![AsrWaves8 = $w], m![AsrWave8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp_with_mode(
                        FxpBinaryOp::SubFxp,
                        BinaryArgMode::Mode10,
                        (LmVocabPad::SIZE - 1) as i32,
                    )
                    .vector_final()
                    .commit_trim::<m![AsrWave8]>()
                    .commit();
                // SAFETY: both clusters hold identical tokens after symmetric `cluster_swap`.
                let tokens_c0: DmTensor<
                    i32,
                    Chip,
                    m![1 # 2],
                    m![1 # 256],
                    m![AsrWaves8 = $w, AsrWave8],
                > = unsafe { tokens_dm.reshape() };
                tokens_c0.view().to_hbm_view(
                    &mut device.tdma,
                    out_2d.view_mut().tile::<
                        m![AsrWaves8],
                        $w,
                        m![AsrWaves8 = $w #{!} 8, AsrWave8],
                    >(0),
                );
            }};
        }

        if const { WAVES <= 1 } {
            run_lm_waves!(1, 1, false);
        } else if const { WAVES <= 2 } {
            run_lm_waves!(2, 3, false);
        } else if const { WAVES <= 4 } {
            run_lm_waves!(4, 5, false);
        } else {
            run_lm_waves!(8, 9, true);
        }

        // SAFETY: `AsrWaves8 * AsrWave8 == AsrBatch`.
        unsafe { out_2d.reshape() }
    }
}

// ============================================================================
// Zero-Switch `Sl = [4, 64]` Dual-Cluster Weights (`AsrLayer`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct Eighth<A>(core::marker::PhantomData<A>);

impl<A: AxisName> AxisName for Eighth<A> {
    const NAME: Ident = Ident::new("Eighth");
    const SIZE: usize = A::SIZE / 8;
}

type EighthOf<A> = Symbol<Eighth<A>>;

#[derive(Clone, Debug)]
pub struct SixtyFourth<A>(core::marker::PhantomData<A>);

impl<A: AxisName> AxisName for SixtyFourth<A> {
    const NAME: Ident = Ident::new("SixtyFourth");
    const SIZE: usize = A::SIZE / 64;
}

type SixtyFourthOf<A> = Symbol<SixtyFourth<A>>;

type AsrDenseOut4In64WeightDm<In, Out> = DmTensor<
    bf16,
    Chip,
    m![Out / ({ HalfOf<Out> })],
    m![
        Out % ({ HalfOf<Out> }) / ({ EighthOf<Out> }),
        In / ({ SixtyFourthOf<In> })
    ],
    m![Out % ({ EighthOf<Out> }), In % ({ SixtyFourthOf<In> })],
>;

type AsrQkvWeightDm = AsrDenseOut4In64WeightDm<TalkHidden, TalkQkv>;

type AsrSwiGluWeightDm = DmTensor<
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

/// Slice-contiguous dual-cluster BF16 linear layer with `Cl = [2]`, `Sl = [4, 64]` (`4` output
/// groups x `64` K-parts): cuts activation HBM reads by 2x and `fill_trf` by 5-8x across all 6
/// per-layer projections (`qkv`, `o_proj`, `gate_up`, `down_proj`) with 1x HBM weight footprint.
#[derive(DeviceSend)]
pub struct AsrDenseOut4In64<In: AxisName, Out: AxisName> {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            Out / ({ HalfOf<Out> }),
            Out % ({ HalfOf<Out> }) / ({ EighthOf<Out> }),
            In / ({ SixtyFourthOf<In> }),
            Out % ({ EighthOf<Out> }),
            In % ({ SixtyFourthOf<In> })
        ],
    >,
}

impl<In: AxisName, Out: AxisName> AsrDenseOut4In64<In, Out> {
    pub fn pack(
        cx: &mut Context<'_>,
        weight_fn: impl Fn(usize, usize) -> bf16,
    ) -> Result<Self, LoadError> {
        let out_half = Out::SIZE / 2;
        let out_blk = Out::SIZE / 8;
        let in_part = In::SIZE / 64;
        let mut packed = Vec::with_capacity(Out::SIZE * In::SIZE);
        for cl in 0..2 {
            for ob in 0..4 {
                let out_base = cl * out_half + ob * out_blk;
                for ip in 0..64 {
                    let in_base = ip * in_part;
                    for o in 0..out_blk {
                        let out = out_base + o;
                        for i in 0..in_part {
                            packed.push(weight_fn(out, in_base + i));
                        }
                    }
                }
            }
        }
        let weight = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![
                    Out / ({ HalfOf<Out> }),
                    Out % ({ HalfOf<Out> }) / ({ EighthOf<Out> }),
                    In / ({ SixtyFourthOf<In> }),
                    Out % ({ EighthOf<Out> }),
                    In % ({ SixtyFourthOf<In> })
                ],
            >::from_vec(packed),
        )?;
        Ok(Self { weight })
    }

    #[inline(always)]
    pub(crate) fn stage_weight(&self, device: &mut Device) -> AsrDenseOut4In64WeightDm<In, Out> {
        self.weight.to_dm(&mut device.tdma)
    }
}

/// Slice-contiguous dual-cluster BF16 fused Gate+Up MLP third (`2048 -> 2 x 2048`) with
/// `Cl = [2]`, `Sl = [4, 64]`, `Elem = [GateUpSplit=2, 256, 32]` (`32 KB/slice`, 2x less activation
/// HBM traffic and 6x faster `fill_trf` than `Sl = [8, 32]`).
#[derive(DeviceSend)]
pub struct AsrSwiGluOut4In64 {
    pub weight: HbmTensor<
        bf16,
        Chip,
        m![
            TalkMlpThird / ({ HalfOf<TalkMlpThird> }),
            TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / ({ EighthOf<TalkMlpThird> }),
            TalkHidden / ({ SixtyFourthOf<TalkHidden> }),
            GateUpSplit,
            TalkMlpThird % ({ EighthOf<TalkMlpThird> }),
            TalkHidden % ({ SixtyFourthOf<TalkHidden> })
        ],
    >,
}

impl AsrSwiGluOut4In64 {
    pub fn pack(
        cx: &mut Context<'_>,
        gate_fn: impl Fn(usize, usize) -> bf16,
        up_fn: impl Fn(usize, usize) -> bf16,
    ) -> Result<Self, LoadError> {
        let out_half = TalkMlpThird::SIZE / 2;
        let out_blk = TalkMlpThird::SIZE / 8;
        let in_part = TalkHidden::SIZE / 64;
        let mut packed = Vec::with_capacity(2 * TalkMlpThird::SIZE * TalkHidden::SIZE);
        for cl in 0..2 {
            for ob in 0..4 {
                let out_base = cl * out_half + ob * out_blk;
                for ip in 0..64 {
                    let in_base = ip * in_part;
                    for gu in 0..2 {
                        for o in 0..out_blk {
                            let out = out_base + o;
                            for i in 0..in_part {
                                let v = if gu == 0 {
                                    gate_fn(out, in_base + i)
                                } else {
                                    up_fn(out, in_base + i)
                                };
                                packed.push(v);
                            }
                        }
                    }
                }
            }
        }
        let weight = HbmTensor::load(
            cx,
            HostTensor::<
                bf16,
                m![
                    TalkMlpThird / ({ HalfOf<TalkMlpThird> }),
                    TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / ({ EighthOf<TalkMlpThird> }),
                    TalkHidden / ({ SixtyFourthOf<TalkHidden> }),
                    GateUpSplit,
                    TalkMlpThird % ({ EighthOf<TalkMlpThird> }),
                    TalkHidden % ({ SixtyFourthOf<TalkHidden> })
                ],
            >::from_vec(packed),
        )?;
        Ok(Self { weight })
    }

    #[inline(always)]
    pub(crate) fn stage_weight(&self, device: &mut Device) -> AsrSwiGluWeightDm {
        self.weight.to_dm(&mut device.tdma)
    }
}

/// One Qwen3-ASR 1.7B transformer layer packed uniformly in zero-switch `Sl = [4, 64]` dual-cluster
/// format (`qkv`/`o_proj`/`gate_up`/`down_proj`) for 2x lower activation HBM traffic, 256-slice
/// residual streams (`Blk32`/`BlkW32`), and 1x HBM weights.
#[derive(DeviceSend)]
pub struct AsrLayer {
    pub qkv_proj: AsrDenseOut4In64<TalkHidden, TalkQkv>,
    pub o_proj: AsrDenseOut4In64<TalkQueries, TalkHidden>,
    pub gate_up: [AsrSwiGluOut4In64; MlpThirds::SIZE],
    pub down_proj: AsrDenseOut4In64<TalkInter, TalkHidden>,
}

// ============================================================================
// Complete Single-Launch `FastAsrDecoder` Model
// ============================================================================

/// Complete 8-PE Qwen3-ASR 1.7B text decoder weights, tied embeddings + streaming LM head, and
/// precomputed RoPE/attention constants.
#[derive(DeviceSend)]
pub struct FastAsrDecoder {
    pub embed_tokens: HbmTensor<bf16, Chip, m![AsrVocab, TalkHidden]>,
    pub layers: [AsrLayer; TalkLayers::SIZE],
    pub in_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, TalkHidden]>,
    pub post_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, TalkHidden]>,
    pub q_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, Head]>,
    pub k_norm_all: HbmTensor<bf16, Chip, m![TalkLayers, Head]>,
    pub norm: HbmTensor<bf16, Chip, m![TalkHidden]>,
    pub lm_head: DualDenseLmHeadArgmax,
    pub rope_cos: HbmTensor<bf16, Chip, m![AsrKvCap, HalfHead]>,
    pub rope_sin: HbmTensor<bf16, Chip, m![AsrKvCap, HalfHead]>,
    pub chunk_offsets: HbmTensor<i32, Chip, m![KvChunk]>,
    pub chunk_offsets_128: HbmTensor<i32, Chip, m![KvChunk128]>,
    pub chunk_offsets_256: HbmTensor<i32, Chip, m![KvChunk256]>,
    pub init_max: HbmTensor<f32, Chip, m![TalkGroups, 1 # 8]>,
    pub init_sum: HbmTensor<f32, Chip, m![TalkGroups, 1 # 8]>,
    pub init_acc: HbmTensor<f32, Chip, m![Head / 32, TalkGroups # 8, Head % 32]>,
}

struct LoadedAsrLayerNorms {
    in_norm: Vec<bf16>,
    post_norm: Vec<bf16>,
    q_norm: Vec<bf16>,
    k_norm: Vec<bf16>,
}

impl<'a> Load<&'a Checkpoint> for FastAsrDecoder {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let embed_vec = context
            .field(
                "embed_tokens",
                "model.language_model.embed_tokens.weight",
                |cx| from.host::<bf16, m![AsrVocab, TalkHidden], m![AsrVocab, TalkHidden]>(cx),
            )?
            .into_vec();
        let lm_head = DualDenseLmHeadArgmax::pack(context, &embed_vec)?;
        let embed_tokens = HbmTensor::load(
            context,
            HostTensor::<bf16, m![AsrVocab, TalkHidden]>::from_vec(embed_vec),
        )?;

        let mut layers = Vec::with_capacity(TalkLayers::SIZE);
        let mut in_norm_all = Vec::with_capacity(TalkLayers::SIZE * TalkHidden::SIZE);
        let mut post_norm_all = Vec::with_capacity(TalkLayers::SIZE * TalkHidden::SIZE);
        let mut q_norm_all = Vec::with_capacity(TalkLayers::SIZE * Head::SIZE);
        let mut k_norm_all = Vec::with_capacity(TalkLayers::SIZE * Head::SIZE);
        for idx in 0..TalkLayers::SIZE {
            let (layer, norms) = load_asr_layer(context, from, idx)?;
            layers.push(layer);
            in_norm_all.extend_from_slice(&norms.in_norm);
            post_norm_all.extend_from_slice(&norms.post_norm);
            q_norm_all.extend_from_slice(&norms.q_norm);
            k_norm_all.extend_from_slice(&norms.k_norm);
        }
        let in_norm_all = HbmTensor::load(
            context,
            HostTensor::<bf16, m![TalkLayers, TalkHidden]>::from_vec(in_norm_all),
        )?;
        let post_norm_all = HbmTensor::load(
            context,
            HostTensor::<bf16, m![TalkLayers, TalkHidden]>::from_vec(post_norm_all),
        )?;
        let q_norm_all = HbmTensor::load(
            context,
            HostTensor::<bf16, m![TalkLayers, Head]>::from_vec(q_norm_all),
        )?;
        let k_norm_all = HbmTensor::load(
            context,
            HostTensor::<bf16, m![TalkLayers, Head]>::from_vec(k_norm_all),
        )?;
        let norm = context.field("norm", "model.language_model.norm.weight", |cx| {
            HbmTensor::load(cx, from)
        })?;

        let mut cos_vec = Vec::with_capacity(AsrKvCap::SIZE * HalfHead::SIZE);
        let mut sin_vec = Vec::with_capacity(AsrKvCap::SIZE * HalfHead::SIZE);
        for pos in 0..AsrKvCap::SIZE {
            for k in 0..HalfHead::SIZE {
                let freq = 1.0 / ROPE_THETA.powf((2 * k) as f64 / Head::SIZE as f64);
                let angle = (pos as f64) * freq;
                cos_vec.push(bf16::from_f32(angle.cos() as f32));
                sin_vec.push(bf16::from_f32(angle.sin() as f32));
            }
        }
        let rope_cos = HbmTensor::load(
            context,
            HostTensor::<bf16, m![AsrKvCap, HalfHead]>::from_vec(cos_vec),
        )?;
        let rope_sin = HbmTensor::load(
            context,
            HostTensor::<bf16, m![AsrKvCap, HalfHead]>::from_vec(sin_vec),
        )?;
        let offsets: Vec<i32> = (0..KvChunk::SIZE as i32).collect();
        let chunk_offsets =
            HbmTensor::load(context, HostTensor::<i32, m![KvChunk]>::from_vec(offsets))?;
        let offsets_128: Vec<i32> = (0..KvChunk128::SIZE as i32).collect();
        let chunk_offsets_128 = HbmTensor::load(
            context,
            HostTensor::<i32, m![KvChunk128]>::from_vec(offsets_128),
        )?;
        let offsets_256: Vec<i32> = (0..KvChunk256::SIZE as i32).collect();
        let chunk_offsets_256 = HbmTensor::load(
            context,
            HostTensor::<i32, m![KvChunk256]>::from_vec(offsets_256),
        )?;
        let init_max = HbmTensor::load(
            context,
            HostTensor::<f32, m![TalkGroups, 1 # 8]>::from_vec(vec![
                -1e20f32;
                TalkGroups::SIZE * 8
            ]),
        )?;
        let init_sum = HbmTensor::load(
            context,
            HostTensor::<f32, m![TalkGroups, 1 # 8]>::from_vec(vec![0.0f32; TalkGroups::SIZE * 8]),
        )?;
        let init_acc = HbmTensor::load(
            context,
            HostTensor::<f32, m![Head / 32, TalkGroups # 8, Head % 32]>::from_vec(vec![
                0.0f32;
                4 * 8 * 32
            ]),
        )?;

        Ok(Self {
            embed_tokens,
            layers: layers
                .try_into()
                .unwrap_or_else(|_| unreachable!("exactly 28 Qwen3-ASR layers")),
            in_norm_all,
            post_norm_all,
            q_norm_all,
            k_norm_all,
            norm,
            lm_head,
            rope_cos,
            rope_sin,
            chunk_offsets,
            chunk_offsets_128,
            chunk_offsets_256,
            init_max,
            init_sum,
            init_acc,
        })
    }
}

trait DecodeWaveLayout: AxisName {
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

type DecodeResDm<W> = DmTensor<
    bf16,
    Chip,
    m![TalkHidden / ({ HalfOf<TalkHidden> })],
    <W as DecodeWaveLayout>::ResKept,
    m![AsrWave8, TalkHidden % 32],
>;

type Norm32Cl1 = m![AsrWave8 / 4];

type Norm32Sl1 = m![[AsrWave8 % 4, TalkHidden / 32] # 256];

type Norm32Red1 = m![[AsrWave8 % 4, NormGroups64Asr] # 256];

type Norm32Cl2 = m![AsrWaves8 = 2];

type Norm32Sl2 = m![[AsrWave8 / 2, TalkHidden / 32] # 256];

type Norm32Red2 = m![[AsrWave8 / 2, NormGroups64Asr] # 256];

type Norm32Cl4 = m![AsrWaves8 = 4 / 2];

type Norm32Sl4 = m![[AsrWaves8 = 4 % 2, AsrWave8 / 4, TalkHidden / 32] # 256];

type Norm32Red4 = m![[AsrWaves8 = 4 % 2, AsrWave8 / 4, NormGroups64Asr] # 256];

type BlkNorm32Slices = m![Tile64 % 32 / 8, TalkHidden / 32];

type AsrBlkNorm32Red = m![Tile64 % 32 / 8, NormGroups64Asr];

type Sl464Cl<Out> = m![Out / ({ HalfOf<Out> })];

type Sl464Sl<Out> = m![
    Out % ({ HalfOf<Out> }) / ({ EighthOf<Out> }),
    TalkHidden / ({ SixtyFourthOf<TalkHidden> })
];

type Sl464Red<Out> = m![
    Out % ({ HalfOf<Out> }) / ({ EighthOf<Out> }),
    NormGroups64Asr
];

/// Hoisted per-layer `in_norm` and `post_norm` weights in `Sl = [4, 64]` DM (`64 B/layer/slice`)
/// for zero-HBM-roundtrip fused in-DM RMSNorm directly inside `qkv` and `swiglu`!
struct HoistedSl464Norms {
    in_norm_dm:
        DmTensor<bf16, Chip, Sl464Cl<TalkQkv>, Sl464Sl<TalkQkv>, m![TalkLayers, TalkHidden % 32]>,
    post_norm_dm: DmTensor<
        bf16,
        Chip,
        Sl464Cl<TalkMlpThird>,
        Sl464Sl<TalkMlpThird>,
        m![TalkLayers, TalkHidden % 32],
    >,
}

impl HoistedSl464Norms {
    fn load(model: &FastAsrDecoder, device: &mut Device) -> Self {
        Self {
            in_norm_dm: model.in_norm_all.to_dm(&mut device.tdma),
            post_norm_dm: model.post_norm_all.to_dm(&mut device.tdma),
        }
    }

    #[inline(always)]
    fn in_view(
        &self,
        l: usize,
    ) -> DmTensorView<
        '_,
        bf16,
        Chip,
        Sl464Cl<TalkQkv>,
        Sl464Sl<TalkQkv>,
        m![TalkLayers = 1 # 28, TalkHidden % 32],
    > {
        self.in_norm_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, TalkHidden % 32]>(l)
    }

    #[inline(always)]
    fn post_view(
        &self,
        l: usize,
    ) -> DmTensorView<
        '_,
        bf16,
        Chip,
        Sl464Cl<TalkMlpThird>,
        Sl464Sl<TalkMlpThird>,
        m![TalkLayers = 1 # 28, TalkHidden % 32],
    > {
        self.post_norm_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, TalkHidden % 32]>(l)
    }
}

/// Hoisted per-layer Q/K norm weights in DM (`AttnCluster, S`) + shared RoPE VRF helpers.
struct HoistedHeadNorms<S: M> {
    q_norm_all_dm: DmTensor<bf16, Chip, AttnCluster, S, m![TalkLayers, Head]>,
    k_norm_all_dm: DmTensor<bf16, Chip, AttnCluster, S, m![TalkLayers, Head]>,
}

impl<S: M> HoistedHeadNorms<S> {
    fn load(model: &FastAsrDecoder, device: &mut Device) -> Self {
        Self {
            q_norm_all_dm: model.q_norm_all.to_dm(&mut device.tdma),
            k_norm_all_dm: model.k_norm_all.to_dm(&mut device.tdma),
        }
    }

    fn q_view(
        &self,
        l: usize,
    ) -> DmTensorView<'_, bf16, Chip, AttnCluster, S, m![TalkLayers = 1 # 28, Head]> {
        self.q_norm_all_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, Head]>(l)
    }

    fn k_view(
        &self,
        l: usize,
    ) -> DmTensorView<'_, bf16, Chip, AttnCluster, S, m![TalkLayers = 1 # 28, Head]> {
        self.k_norm_all_dm
            .view()
            .tile::<m![TalkLayers], 1, m![TalkLayers = 1 # 28, Head]>(l)
    }
}

type AttnSlicesW = m![TalkKvHeads % 4, AsrWaves8, AsrWave8];

/// Hoisted per-launch prefill attention constants in DM (`offsets_dm`, `offsets_128`).
struct HoistedAsrAttnConsts<S: M> {
    offsets_dm: DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
    offsets_128: DmTensor<i32, Chip, AttnCluster, S, m![KvChunk128]>,
}

impl<S: M> HoistedAsrAttnConsts<S> {
    fn load(model: &FastAsrDecoder, device: &mut Device) -> Self {
        Self {
            offsets_dm: model.chunk_offsets.to_dm(&mut device.tdma),
            offsets_128: model.chunk_offsets_128.to_dm(&mut device.tdma),
        }
    }
}

struct PreparedDecodeKvOffsets<'a> {
    full: &'a HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
    w1_1: Option<HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8 = 1]>>,
    w1_4: Option<HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8 = 4]>>,
    w1: Option<HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8]>>,
    w2: Option<HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 2, AsrWave8]>>,
    w4: Option<HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 4, AsrWave8]>>,
}

impl<'a> PreparedDecodeKvOffsets<'a> {
    fn prepare<const WAVES: usize>(
        device: &mut Device,
        kv_write_offsets: &'a HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
        kv_lanes: usize,
    ) -> Self {
        let off_w: HbmTensorView<'_, i32, Chip, m![TalkKvHeads, AsrWaves8, AsrWave8]> =
            unsafe { kv_write_offsets.view().reshape() };
        let mut out = Self {
            full: kv_write_offsets,
            w1_1: None,
            w1_4: None,
            w1: None,
            w2: None,
            w4: None,
        };
        if const { WAVES <= 1 } {
            let mut off_1: HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8 = 1]> =
                HbmTensor::new();
            let mut off_4: HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8 = 4]> =
                HbmTensor::new();
            let mut off_8: HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 1, AsrWave8]> =
                HbmTensor::new();
            if kv_lanes <= 1 {
                off_w
                    .tile::<m![AsrWaves8], 1, m![TalkKvHeads, AsrWaves8 = 1 # 8, AsrWave8]>(0)
                    .tile::<m![AsrWave8], 1, m![TalkKvHeads, AsrWaves8 = 1 # 8, AsrWave8 = 1 # 8]>(
                        0,
                    )
                    .to_hbm_view(&mut device.tdma, off_1.view_mut());
            } else if kv_lanes <= 4 {
                off_w
                    .tile::<m![AsrWaves8], 1, m![TalkKvHeads, AsrWaves8 = 1 # 8, AsrWave8]>(0)
                    .tile::<m![AsrWave8], 4, m![TalkKvHeads, AsrWaves8 = 1 # 8, AsrWave8 = 4 # 8]>(
                        0,
                    )
                    .to_hbm_view(&mut device.tdma, off_4.view_mut());
            } else {
                off_w
                    .tile::<m![AsrWaves8], 1, m![TalkKvHeads, AsrWaves8 = 1 # 8, AsrWave8]>(0)
                    .to_hbm_view(&mut device.tdma, off_8.view_mut());
            }
            out.w1_1 = Some(off_1);
            out.w1_4 = Some(off_4);
            out.w1 = Some(off_8);
        } else if const { WAVES <= 2 } {
            let mut off_t: HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 2, AsrWave8]> =
                HbmTensor::new();
            off_w
                .tile::<m![AsrWaves8], 2, m![TalkKvHeads, AsrWaves8 = 2 # 8, AsrWave8]>(0)
                .to_hbm_view(&mut device.tdma, off_t.view_mut());
            out.w2 = Some(off_t);
        } else if const { WAVES <= 4 } {
            let mut off_t: HbmTensor<i32, Chip, m![TalkKvHeads, AsrWaves8 = 4, AsrWave8]> =
                HbmTensor::new();
            off_w
                .tile::<m![AsrWaves8], 4, m![TalkKvHeads, AsrWaves8 = 4 # 8, AsrWave8]>(0)
                .to_hbm_view(&mut device.tdma, off_t.view_mut());
            out.w4 = Some(off_t);
        }
        out
    }
}

/// Single-launch 28-layer Qwen3-ASR decode + fused 151,936 LM head & greedy argmax specialized at
/// compile time for `WAVES in {1, 2, 4, 8}` (`B <= 8, 16, 32, 64` streams, ZERO runtime wave
/// barriers inside the 28-layer loop).
#[derive(DeviceSend)]
pub struct FastAsrDecodeLaunch<'a, const WAVES: usize> {
    pub model: &'a FastAsrDecoder,
}

impl<const WAVES: usize, X> !Op<X> for FastAsrDecodeLaunch<'_, WAVES> {}

impl<'x, const WAVES: usize, E>
    Module<
        (
            &'x HbmTensor<i32, Chip, m![AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
        ),
        E,
        &mut AsrKv,
    > for FastAsrDecodeLaunch<'_, WAVES>
{
    type Output = HbmTensor<i32, Chip, m![AsrBatch]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut AsrKv,
        (
            token_ids,
            positions,
            rope_offsets,
            kv_write_offsets,
            active_chunks_t,
            kv_lanes_t,
            wave_chunks_ts,
        ): (
            &'x HbmTensor<i32, Chip, m![AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
        ),
    ) -> Self::Output {
        if const { WAVES <= 1 } {
            run_asr_decode_all_layers::<AsrW1, 1>(
                self.model,
                device,
                kv,
                token_ids,
                positions,
                rope_offsets,
                kv_write_offsets,
                active_chunks_t,
                kv_lanes_t,
                wave_chunks_ts,
            )
        } else if const { WAVES <= 2 } {
            run_asr_decode_all_layers::<AsrW2, 2>(
                self.model,
                device,
                kv,
                token_ids,
                positions,
                rope_offsets,
                kv_write_offsets,
                active_chunks_t,
                kv_lanes_t,
                wave_chunks_ts,
            )
        } else if const { WAVES <= 4 } {
            run_asr_decode_all_layers::<AsrW4, 4>(
                self.model,
                device,
                kv,
                token_ids,
                positions,
                rope_offsets,
                kv_write_offsets,
                active_chunks_t,
                kv_lanes_t,
                wave_chunks_ts,
            )
        } else {
            run_asr_decode_all_layers::<AsrWaves8, 8>(
                self.model,
                device,
                kv,
                token_ids,
                positions,
                rope_offsets,
                kv_write_offsets,
                active_chunks_t,
                kv_lanes_t,
                wave_chunks_ts,
            )
        }
    }
}

/// Single-launch 28-layer multi-clip packed Qwen3-ASR prefill (`R in {64, 128, 256, 512}`):
/// `assemble_prefill` -> 28 layers writing KV to `AsrKv` with per-clip causal masking -> optional
/// final-row gather (`K <= 16`) + fused `final_norm + DualDenseLmHeadArgmax` -> `[16]` `i32`
/// step-0 tokens.
type AttnStoreSlices32 = m![TalkKvHeads % 4, TalkGroups, Head / 64, PrefillQBatch / 4];

type PrefillAttnAllHbm<R> = HbmTensor<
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

macro_rules! def_store_attn_all {
    ($name:ident, $g:ty, $n:literal, [$($prefix:tt)*]) => {
        #[inline(always)]
        fn $name<R: PrefillShape>(
            device: &mut Device,
            out_g: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![$g, TalkGroups, Head]>,
            attn_all: &mut PrefillAttnAllHbm<R>,
            b0: usize,
        ) {
            let out_r: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![$($prefix)* TalkGroups, Head / 64, Head % 64 / 32, Head % 32]> =
                unsafe { out_g.reshape() };
            let mut out_store: DmTensor<bf16, Chip, AttnCluster, AttnStoreSlices32, m![$($prefix)* Head % 64 / 32, PrefillQBatch % 4, Head % 32]> =
                DmTensor::new();
            out_r.view().to_dm_view(&mut device.tdma, out_store.view_mut());
            out_store.view().to_hbm_view(
                &mut device.tdma,
                attn_all.view_mut().tile::<m![{ Tiles64<R> }], $n, m![
                    { Tiles64<R> } = $n #{!} ({ Tiles64<R> }),
                    TalkKvHeads,
                    TalkGroups,
                    Head / 64,
                    Head % 64 / 32,
                    PrefillQBatch,
                    Head % 32
                ]>(b0),
            );
        }
    };
}

#[derive(DeviceSend)]
pub struct FastAsrPrefillLaunch<'a, R: PrefillShape> {
    pub model: &'a FastAsrDecoder,
    pub _rows: core::marker::PhantomData<R>,
}

impl<R: PrefillShape, X> !Op<X> for FastAsrPrefillLaunch<'_, R> {}

impl<'x, R: PrefillShape, E>
    Module<
        (
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<bf16, Chip, m![AsrAudioBufCap, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<f32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![PrefillKeep]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut AsrKv,
    > for FastAsrPrefillLaunch<'_, R>
{
    type Output = HbmTensor<i32, Chip, m![PrefillKeep]>;

    #[allow(clippy::type_complexity)]
    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut AsrKv,
        (
            token_ids,
            audio_embeds,
            audio_offsets,
            positions,
            rope_offsets,
            kv_writes,
            slot_ts,
            chunk_ts,
            kv_read_offsets,
            aligned_chunk_ts,
            pair_slot_ts,
            _quad_slot_ts,
            mixed_slot_a_ts,
            mixed_slot_b_ts,
            mixed_chunk_a_ts,
            mixed_chunk_b_ts,
            mixed_is_b,
            keep_row_offsets,
            keep_waves_t,
        ): (
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<bf16, Chip, m![AsrAudioBufCap, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<f32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![PrefillKeep]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) -> Self::Output {
        let (cos_all, sin_all) = gather_prefill_rope(device, self.model, rope_offsets);
        let cos_b: HbmTensorView<'_, bf16, Chip, m![{ Tiles64<R> }, PrefillQBatch, HalfHead]> =
            unsafe { cos_all.view().reshape() };
        let sin_b: HbmTensorView<'_, bf16, Chip, m![{ Tiles64<R> }, PrefillQBatch, HalfHead]> =
            unsafe { sin_all.view().reshape() };
        let pos_b: HbmTensorView<'_, i32, Chip, m![{ Tiles64<R> }, PrefillQBatch]> =
            unsafe { positions.view().reshape() };
        let mixed_is_b_b: HbmTensorView<'_, f32, Chip, m![{ Tiles64<R> }, PrefillQBatch]> =
            unsafe { mixed_is_b.view().reshape() };

        // Hoist all per-token constant metadata (`cos`, `sin`, `pos`, `mixed_is_b`, `mixed_is_a`)
        // ONCE into DM (`2.75 KB/slice` total across all `R::BLOCKS <= 8`), eliminating hundreds of
        // slow 4-byte-per-slice HBM loads inside the 28-layer attention loop!
        let cos_all_dm: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        > = cos_b.to_dm(&mut device.tdma);
        let sin_all_dm: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        > = sin_b.to_dm(&mut device.tdma);
        let mut pos_all_dm: DmTensor<
            i32,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, 1 # 8],
        > = DmTensor::new();
        let mut mixed_is_b_all_dm: DmTensor<
            f32,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, 1 # 8],
        > = DmTensor::new();
        #[unroll]
        for b in 0..R::BLOCKS {
            let pos_dm_b: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = pos_b
                .tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    PrefillQBatch
                ]>(b)
                .to_dm(&mut device.tdma);
            device
                .main
                .begin(pos_dm_b.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit_view(pos_all_dm.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                    1 # 8
                ]>(b));
            let is_b_dm_b: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> =
                mixed_is_b_b
                    .tile::<m![{ Tiles64<R> }], 1, m![
                        { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                        PrefillQBatch
                    ]>(b)
                    .to_dm(&mut device.tdma);
            device
                .main
                .begin(is_b_dm_b.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit_view(
                    mixed_is_b_all_dm
                        .view_mut()
                        .tile::<m![{ Tiles64<R> }], 1, m![
                            { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                            1 # 8
                        ]>(b),
                );
        }
        let mixed_is_a_all_dm: DmTensor<
            f32,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, 1 # 8],
        > = device
            .main
            .begin(mixed_is_b_all_dm.view())
            .fetch::<m![{ Tiles64<R> }], m![1 # 8]>()
            .collect::<m![{ Tiles64<R> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
            .vector_fp_binary(FpBinaryOp::AddF, 1.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        // Hoist per-block hot-path scalar `.extent()` values ONCE before the 28-layer loop,
        // eliminating ~280 per-layer HBM scalar reads + `Core(sync)` barriers while keeping SPM
        // live-set tiny (mixed-block fallback extents stay cold inside `run_single_q_only`).
        struct HoistedPrefillMeta {
            slots: [usize; 12],
            chunks: [usize; 12],
            aligned_chunks: [usize; 12],
            aligned_base: usize,
            flags: usize,
            pair_slots: [usize; 4],
        }
        macro_rules! load_block_ext {
            ($slice:expr, $max:ty, $def:expr) => {
                [
                    if const { 0 < R::BLOCKS } {
                        $slice[0].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 1 < R::BLOCKS } {
                        $slice[1].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 2 < R::BLOCKS } {
                        $slice[2].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 3 < R::BLOCKS } {
                        $slice[3].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 4 < R::BLOCKS } {
                        $slice[4].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 5 < R::BLOCKS } {
                        $slice[5].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 6 < R::BLOCKS } {
                        $slice[6].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 7 < R::BLOCKS } {
                        $slice[7].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 8 < R::BLOCKS } {
                        $slice[8].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 9 < R::BLOCKS } {
                        $slice[9].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 10 < R::BLOCKS } {
                        $slice[10].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 11 < R::BLOCKS } {
                        $slice[11].extent::<$max>()
                    } else {
                        $def
                    },
                ]
            };
        }
        let slots = load_block_ext!(slot_ts, m![65], AsrBatch::SIZE);
        let chunks = load_block_ext!(chunk_ts, m![17], 1usize);
        let aligned_chunks = load_block_ext!(aligned_chunk_ts, m![17], MaxAsrKvChunks::SIZE);
        // Host-precomputed alignment/grouping flags appended at `aligned_chunk_ts[R::BLOCKS..]`
        // (ZERO pre-loop runtime `if` branches, only 2 scalar SPM slots, and `aligned_chunk_ts`
        // dies BEFORE `for l` so zero extra HBM descriptors stay live in SPM!).
        let aligned_base = aligned_chunk_ts[R::BLOCKS].extent::<m![17]>();
        let flags = aligned_chunk_ts[R::BLOCKS + 1].extent::<m![64]>();
        let pair_slots = [
            if const { R::BLOCKS <= 8 && 0 < R::BLOCKS / 2 } {
                pair_slot_ts[0].extent::<m![65]>()
            } else {
                AsrBatch::SIZE
            },
            if const { R::BLOCKS <= 8 && 1 < R::BLOCKS / 2 } {
                pair_slot_ts[1].extent::<m![65]>()
            } else {
                AsrBatch::SIZE
            },
            if const { R::BLOCKS <= 8 && 2 < R::BLOCKS / 2 } {
                pair_slot_ts[2].extent::<m![65]>()
            } else {
                AsrBatch::SIZE
            },
            if const { R::BLOCKS <= 8 && 3 < R::BLOCKS / 2 } {
                pair_slot_ts[3].extent::<m![65]>()
            } else {
                AsrBatch::SIZE
            },
        ];
        let meta = HoistedPrefillMeta {
            slots,
            chunks,
            aligned_chunks,
            aligned_base,
            flags,
            pair_slots,
        };

        let consts = HoistedAsrAttnConsts::<PrefillAttnSlices>::load(self.model, device);
        let sl464_norms = HoistedSl464Norms::load(self.model, device);
        let head_norms = HoistedHeadNorms::<PrefillAttnSlices>::load(self.model, device);

        let mut h = assemble_prefill(
            device,
            &self.model.embed_tokens,
            token_ids,
            audio_embeds,
            audio_offsets,
        );
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        #[inline(always)]
        fn copy_dm_to_group<G: AxisName, Outer: M>(
            device: &mut Device,
            src: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![{ Outer }, Head]>,
            dst: &mut DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![G, { Outer }, Head]>,
            g: usize,
        ) {
            device
                .main
                .begin(src.view())
                .fetch::<m![{ Outer }, Head / 8], m![Head % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Outer }, Head / 8], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .cast::<bf16, m![Head % 8 # 16]>()
                .commit_trim::<m![Head % 8]>()
                .commit_view(
                    dst.view_mut()
                        .tile::<m![G], 1, m![G = 1 #{!} ({ Symbol<G> }), { Outer }, Head]>(g),
                );
        }

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        fn run_single_q_only<R: PrefillShape, P>(
            device: &mut Device,
            k_layer: &HbmTensor<
                bf16,
                Chip,
                m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head],
            >,
            v_layer: &HbmTensor<
                bf16,
                Chip,
                m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head],
            >,
            qkv_q: &HbmTensorView<
                '_,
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
            >,
            cos_all_dm: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >,
            sin_all_dm: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >,
            pos_all_dm: &DmTensor<
                i32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            mixed_is_a_all_dm: &DmTensor<
                f32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            mixed_is_b_all_dm: &DmTensor<
                f32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            q_w_dm: &DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TalkLayers = 1 # 28, Head],
            >,
            consts: &HoistedAsrAttnConsts<PrefillAttnSlices>,
            meta: &HoistedPrefillMeta,
            mixed_slot_a_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_slot_b_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_chunk_a_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_chunk_b_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            kv_read_offsets: &Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            b: usize,
            prefetch: impl FnOnce(&mut Device) -> P,
        ) -> (
            DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]>,
            P,
        ) {
            let q_split: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TalkGroups, TwoHalves, HalfHead],
            > = qkv_q
                .tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    TalkKvHeads / 4,
                    QkvHalves,
                    TalkKvHeads % 4,
                    TalkGroups,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(b)
                .tile::<m![QkvHalves], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    TalkKvHeads / 4,
                    QkvHalves = 1 # 2,
                    TalkKvHeads % 4,
                    TalkGroups,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(0)
                .to_dm(&mut device.tdma);

            let cos_vrf = load_rope_vrf_8pe_view(
                device,
                cos_all_dm.view().tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    HalfHead
                ]>(b),
            );
            let sin_vrf = load_rope_vrf_8pe_view(
                device,
                sin_all_dm.view().tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    HalfHead
                ]>(b),
            );
            let q_in: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]> =
                unsafe { q_split.reshape() };
            let q_dm = head_norm_rope_dm_hoisted::<m![TalkGroups], PrefillAttnSlices>(
                device, q_in, q_w_dm, &cos_vrf, &sin_vrf,
            );
            drop(cos_vrf);
            drop(sin_vrf);
            let mixed_slot_a = mixed_slot_a_ts[b].extent::<m![65]>();
            let mixed_slot_b = mixed_slot_b_ts[b].extent::<m![65]>();
            let mixed_chunks_a = mixed_chunk_a_ts[b].extent::<m![MaxAsrKvChunks]>();
            let mixed_chunks_b = mixed_chunk_b_ts[b].extent::<m![MaxAsrKvChunks]>();
            let (out_dm, next) = attend_asr_prefill_block::<R, _>(
                device,
                k_layer,
                v_layer,
                &q_dm,
                pos_all_dm,
                mixed_is_a_all_dm,
                mixed_is_b_all_dm,
                b,
                consts,
                meta.slots[b],
                meta.chunks[b],
                mixed_slot_a,
                mixed_slot_b,
                mixed_chunks_a,
                mixed_chunks_b,
                kv_read_offsets,
                b * MaxAsrKvChunks::SIZE,
                prefetch,
            );
            (out_dm, next)
        }

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        fn run_pair_q<R: PrefillShape, P>(
            device: &mut Device,
            k_layer: &HbmTensor<
                bf16,
                Chip,
                m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head],
            >,
            v_layer: &HbmTensor<
                bf16,
                Chip,
                m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head],
            >,
            qkv_q: &HbmTensorView<
                '_,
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
            >,
            cos_all_dm: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >,
            sin_all_dm: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >,
            pos_all_dm: &DmTensor<
                i32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            mixed_is_a_all_dm: &DmTensor<
                f32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            mixed_is_b_all_dm: &DmTensor<
                f32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            q_w_dm: &DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TalkLayers = 1 # 28, Head],
            >,
            consts: &HoistedAsrAttnConsts<PrefillAttnSlices>,
            meta: &HoistedPrefillMeta,
            mixed_slot_a_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_slot_b_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_chunk_a_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_chunk_b_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            kv_read_offsets: &Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            p_slot: usize,
            b0: usize,
            prefetch: impl FnOnce(&mut Device) -> P,
        ) -> (
            DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![AttnG2, TalkGroups, Head]>,
            P,
        ) {
            if p_slot < AsrBatch::SIZE {
                let active_chunks = meta.chunks[b0 + 1];
                run_group_q_only::<R, AttnG2, AttnG2Heads, AttnGroup2, _>(
                    device,
                    k_layer,
                    v_layer,
                    qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    q_w_dm,
                    consts,
                    b0,
                    p_slot,
                    active_chunks,
                    prefetch,
                )
            } else {
                let (o0, ()) = run_single_q_only::<R, _>(
                    device,
                    k_layer,
                    v_layer,
                    qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    b0,
                    |_| (),
                );
                let (o1, next) = run_single_q_only::<R, _>(
                    device,
                    k_layer,
                    v_layer,
                    qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    b0 + 1,
                    prefetch,
                );
                let mut out: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![AttnG2, TalkGroups, Head],
                > = DmTensor::new();
                copy_dm_to_group::<AttnG2, m![TalkGroups]>(device, &o0, &mut out, 0);
                copy_dm_to_group::<AttnG2, m![TalkGroups]>(device, &o1, &mut out, 1);
                (out, next)
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        fn run_quad_q<R: PrefillShape, P>(
            device: &mut Device,
            k_layer: &HbmTensor<
                bf16,
                Chip,
                m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head],
            >,
            v_layer: &HbmTensor<
                bf16,
                Chip,
                m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head],
            >,
            qkv_q: &HbmTensorView<
                '_,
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
            >,
            cos_all_dm: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >,
            sin_all_dm: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >,
            pos_all_dm: &DmTensor<
                i32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            mixed_is_a_all_dm: &DmTensor<
                f32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            mixed_is_b_all_dm: &DmTensor<
                f32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            q_w_dm: &DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![TalkLayers = 1 # 28, Head],
            >,
            consts: &HoistedAsrAttnConsts<PrefillAttnSlices>,
            meta: &HoistedPrefillMeta,
            mixed_slot_a_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_slot_b_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_chunk_a_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_chunk_b_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            kv_read_offsets: &Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            q_ok: bool,
            pair0_slot: usize,
            pair1_slot: usize,
            b0: usize,
            prefetch: impl FnOnce(&mut Device) -> P,
        ) -> (
            DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![AttnG4, TalkGroups, Head]>,
            P,
        ) {
            if q_ok {
                let active_chunks = meta.chunks[b0 + 3];
                run_group_q_only::<R, AttnG4, AttnG4Heads, AttnGroup4, _>(
                    device,
                    k_layer,
                    v_layer,
                    qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    q_w_dm,
                    consts,
                    b0,
                    meta.slots[b0],
                    active_chunks,
                    prefetch,
                )
            } else {
                let (p0, ()) = run_pair_q::<R, _>(
                    device,
                    k_layer,
                    v_layer,
                    qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    pair0_slot,
                    b0,
                    |_| (),
                );
                let (p1, next) = run_pair_q::<R, _>(
                    device,
                    k_layer,
                    v_layer,
                    qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    pair1_slot,
                    b0 + 2,
                    prefetch,
                );
                let p0_f: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![AttnG2Heads, Head],
                > = unsafe { p0.reshape() };
                let p1_f: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![AttnG2Heads, Head],
                > = unsafe { p1.reshape() };
                let mut out_2x2: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![AttnG2, AttnG2Heads, Head],
                > = DmTensor::new();
                copy_dm_to_group::<AttnG2, m![AttnG2Heads]>(device, &p0_f, &mut out_2x2, 0);
                copy_dm_to_group::<AttnG2, m![AttnG2Heads]>(device, &p1_f, &mut out_2x2, 1);
                (unsafe { out_2x2.reshape() }, next)
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn run_prefill_layer<R: PrefillShape, N>(
            model: &FastAsrDecoder,
            device: &mut Device,
            kv: &mut AsrKv,
            l: usize,
            h: HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
            qkv_w: AsrQkvWeightDm,
            cos_all_dm: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >,
            sin_all_dm: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >,
            pos_all_dm: &DmTensor<
                i32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            mixed_is_a_all_dm: &DmTensor<
                f32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            mixed_is_b_all_dm: &DmTensor<
                f32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            consts: &HoistedAsrAttnConsts<PrefillAttnSlices>,
            sl464_norms: &HoistedSl464Norms,
            head_norms: &HoistedHeadNorms<PrefillAttnSlices>,
            meta: &HoistedPrefillMeta,
            kv_writes: &Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            mixed_slot_a_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_slot_b_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_chunk_a_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            mixed_chunk_b_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
            kv_read_offsets: &Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
            prefetch_next: impl FnOnce(&mut Device) -> N,
        ) -> (HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>, N) {
            let layer = &model.layers[l];
            let in_norm_w = sl464_norms.in_view(l);
            let (qkv, o_w) = prefill_qkv_staged(device, qkv_w, &h, &in_norm_w, |d| {
                layer.o_proj.stage_weight(d)
            });

            let qkv_q: HbmTensorView<
                '_,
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
            > = unsafe { qkv.view().reshape() };
            let qkv_kv: HbmTensorView<
                '_,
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
            > = unsafe { qkv.view().reshape() };

            let q_w_dm = head_norms.q_view(l);
            let k_w_dm = head_norms.k_view(l);

            let mut attn_all: HbmTensor<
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
            > = HbmTensor::new();

            // Loop 1 (batched K RoPE over all `R::BLOCKS` in 1 pass + single-branch aligned KV
            // fast path eliminating 16 per-block `Cluster:sync` barriers):
            let k_all_split: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, TwoHalves, HalfHead],
            > = qkv_kv
                .tile::<m![QkvQuarters], 1, m![
                    { Tiles64<R> },
                    TalkKvHeads / 4,
                    QkvQuarters = 1 # 4,
                    TalkKvHeads % 4,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(2)
                .to_dm(&mut device.tdma);
            let v_all_split: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, TwoHalves, HalfHead],
            > = qkv_kv
                .tile::<m![QkvQuarters], 1, m![
                    { Tiles64<R> },
                    TalkKvHeads / 4,
                    QkvQuarters = 1 # 4,
                    TalkKvHeads % 4,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(3)
                .to_dm(&mut device.tdma);
            let k_all_in: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1, Head],
            > = unsafe { k_all_split.reshape() };
            let k_all_dm = head_norm_rope_dm_batched::<
                m![{ Tiles64<R> }],
                m![1],
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >(
                device,
                k_all_in,
                &k_w_dm,
                cos_all_dm.view(),
                sin_all_dm.view(),
            );
            let k_all_2d: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, Head],
            > = unsafe { k_all_dm.reshape() };
            let v_all_2d: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, Head],
            > = unsafe { v_all_split.reshape() };

            if meta.aligned_base < MaxAsrKvChunks::SIZE {
                let base_slot = meta.slots[0];
                let base_chunk = meta.aligned_base;
                let k_split_all: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    AttnCluster,
                    KvSplitSlices,
                    m![{ Tiles64<R> }, Head],
                > = unsafe { k_all_2d.view().reshape() };
                let v_split_all: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    AttnCluster,
                    KvSplitSlices,
                    m![{ Tiles64<R> }, Head],
                > = unsafe { v_all_2d.view().reshape() };
                R::store_kv_all_aligned(
                    device,
                    k_split_all,
                    v_split_all,
                    kv,
                    l,
                    base_slot,
                    base_chunk,
                );
            } else {
                let k_split_all: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    AttnCluster,
                    KvSplitSlices,
                    m![{ Tiles64<R> }, Head],
                > = unsafe { k_all_2d.view().reshape() };
                let v_split_all: DmTensorView<
                    '_,
                    bf16,
                    Chip,
                    AttnCluster,
                    KvSplitSlices,
                    m![{ Tiles64<R> }, Head],
                > = unsafe { v_all_2d.view().reshape() };

                let store_single_blk =
                    |dev: &mut Device, kv_m: &mut AsrKv, b: usize, s: usize, ac: usize| {
                        if const { R::BLOCKS >= 10 } {
                            // `R in {640, 768}` are strictly 64-row block-aligned (zero mixed/scatter blocks).
                            let kb = k_split_all.clone().tile::<m![{ Tiles64<R> }], 1, m![
                                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                                Head
                            ]>(b);
                            let vb = v_split_all.clone().tile::<m![{ Tiles64<R> }], 1, m![
                                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                                Head
                            ]>(b);
                            kb.to_hbm_view(
                                &mut dev.tdma,
                                kv_m.k[l]
                                    .view_mut()
                                    .tile::<m![AsrBatch], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks,
                                        KvChunk,
                                        Head
                                    ]>(s)
                                    .tile::<m![MaxAsrKvChunks], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks = 1 #{!} 16,
                                        KvChunk,
                                        Head
                                    ]>(ac),
                            );
                            vb.to_hbm_view(
                                &mut dev.tdma,
                                kv_m.v[l]
                                    .view_mut()
                                    .tile::<m![AsrBatch], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks,
                                        KvChunk,
                                        Head
                                    ]>(s)
                                    .tile::<m![MaxAsrKvChunks], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks = 1 #{!} 16,
                                        KvChunk,
                                        Head
                                    ]>(ac),
                            );
                        } else if s < AsrBatch::SIZE && ac < MaxAsrKvChunks::SIZE {
                            let kb = k_split_all.clone().tile::<m![{ Tiles64<R> }], 1, m![
                                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                                Head
                            ]>(b);
                            let vb = v_split_all.clone().tile::<m![{ Tiles64<R> }], 1, m![
                                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                                Head
                            ]>(b);
                            kb.to_hbm_view(
                                &mut dev.tdma,
                                kv_m.k[l]
                                    .view_mut()
                                    .tile::<m![AsrBatch], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks,
                                        KvChunk,
                                        Head
                                    ]>(s)
                                    .tile::<m![MaxAsrKvChunks], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks = 1 #{!} 16,
                                        KvChunk,
                                        Head
                                    ]>(ac),
                            );
                            vb.to_hbm_view(
                                &mut dev.tdma,
                                kv_m.v[l]
                                    .view_mut()
                                    .tile::<m![AsrBatch], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks,
                                        KvChunk,
                                        Head
                                    ]>(s)
                                    .tile::<m![MaxAsrKvChunks], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks = 1 #{!} 16,
                                        KvChunk,
                                        Head
                                    ]>(ac),
                            );
                        } else {
                            let kb: DmTensorView<
                                '_,
                                bf16,
                                Chip,
                                AttnCluster,
                                PrefillAttnSlices,
                                m![Head],
                            > = unsafe {
                                k_all_2d
                                    .view()
                                    .tile::<m![{ Tiles64<R> }], 1, m![
                                        { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                                        Head
                                    ]>(b)
                                    .reshape()
                            };
                            let vb: DmTensorView<
                                '_,
                                bf16,
                                Chip,
                                AttnCluster,
                                PrefillAttnSlices,
                                m![Head],
                            > = unsafe {
                                v_all_2d
                                    .view()
                                    .tile::<m![{ Tiles64<R> }], 1, m![
                                        { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                                        Head
                                    ]>(b)
                                    .reshape()
                            };
                            {
                                let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                                    unsafe { kv_m.k[l].view_mut().reshape() };
                                k_flat
                                    .scatter::<m![AsrKvSlots], m![Head]>()
                                    .by_byte_offsets(kv_writes[b].view())
                                    .from_dm_view(&mut dev.tdma, kb);
                            }
                            {
                                let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                                    unsafe { kv_m.v[l].view_mut().reshape() };
                                v_flat
                                    .scatter::<m![AsrKvSlots], m![Head]>()
                                    .by_byte_offsets(kv_writes[b].view())
                                    .from_dm_view(&mut dev.tdma, vb);
                            }
                        }
                    };

                if const { R::BLOCKS >= 10 } {
                    // `R in {640, 768}`: single flat hoisted branch (ZERO sequential per-pair
                    // diamonds -> O(1) CFG paths and fast compilation!).
                    if (meta.flags / 2) * 2 == meta.flags {
                        #[unroll]
                        for p in 0..R::BLOCKS / 2 {
                            let b0 = 2 * p;
                            let s0 = meta.slots[b0];
                            let ac0 = meta.aligned_chunks[b0];
                            type SlPair<R> = m![TalkKvHeads % 4, { Tiles64<R> } = 2, KvChunk / 2];
                            let k_pair = k_split_all.clone().tile::<m![{ Tiles64<R> }], 2, m![
                                { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                                Head
                            ]>(b0);
                            let mut k_contig: DmTensor<
                                bf16,
                                Chip,
                                m![TalkKvHeads / 4],
                                SlPair<R>,
                                m![KvChunk % 2, Head],
                            > = DmTensor::new();
                            k_pair.to_dm_view(&mut device.tdma, k_contig.view_mut());
                            let k_grp: HbmTensorViewMut<
                                '_,
                                bf16,
                                Chip,
                                m![
                                    TalkKvHeads,
                                    AsrBatch,
                                    MaxAsrKvChunks128,
                                    { Tiles64<R> } = 2,
                                    KvChunk,
                                    Head
                                ],
                            > = unsafe { kv.k[l].view_mut().reshape() };
                            k_contig.view().to_hbm_view(
                                &mut device.tdma,
                                k_grp
                                    .tile::<m![AsrBatch], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks128,
                                        { Tiles64<R> } = 2,
                                        KvChunk,
                                        Head
                                    ]>(s0)
                                    .tile::<m![MaxAsrKvChunks128], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks128 = 1 #{!} 8,
                                        { Tiles64<R> } = 2,
                                        KvChunk,
                                        Head
                                    ]>(ac0 / 2),
                            );
                            drop(k_contig);

                            let v_pair = v_split_all.clone().tile::<m![{ Tiles64<R> }], 2, m![
                                { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                                Head
                            ]>(b0);
                            let mut v_contig: DmTensor<
                                bf16,
                                Chip,
                                m![TalkKvHeads / 4],
                                SlPair<R>,
                                m![KvChunk % 2, Head],
                            > = DmTensor::new();
                            v_pair.to_dm_view(&mut device.tdma, v_contig.view_mut());
                            let v_grp: HbmTensorViewMut<
                                '_,
                                bf16,
                                Chip,
                                m![
                                    TalkKvHeads,
                                    AsrBatch,
                                    MaxAsrKvChunks128,
                                    { Tiles64<R> } = 2,
                                    KvChunk,
                                    Head
                                ],
                            > = unsafe { kv.v[l].view_mut().reshape() };
                            v_contig.view().to_hbm_view(
                                &mut device.tdma,
                                v_grp
                                    .tile::<m![AsrBatch], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks128,
                                        { Tiles64<R> } = 2,
                                        KvChunk,
                                        Head
                                    ]>(s0)
                                    .tile::<m![MaxAsrKvChunks128], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks128 = 1 #{!} 8,
                                        { Tiles64<R> } = 2,
                                        KvChunk,
                                        Head
                                    ]>(ac0 / 2),
                            );
                        }
                    } else {
                        #[unroll]
                        for b in 0..R::BLOCKS {
                            store_single_blk(device, kv, b, meta.slots[b], meta.aligned_chunks[b]);
                        }
                    }
                } else if const { R::BLOCKS >= 2 } {
                    #[unroll]
                    for p in 0..R::BLOCKS / 2 {
                        let b0 = 2 * p;
                        let s0 = meta.slots[b0];
                        let s1 = meta.slots[b0 + 1];
                        let ac0 = meta.aligned_chunks[b0];
                        let ac1 = meta.aligned_chunks[b0 + 1];
                        let pair_bit_q = meta.flags / (1usize << p);
                        if (pair_bit_q / 2) * 2 != pair_bit_q {
                            // Aligned 128-token pair: 1-DMA contiguous K + 1-DMA contiguous V!
                            type SlPair<R> = m![TalkKvHeads % 4, { Tiles64<R> } = 2, KvChunk / 2];
                            let k_pair = k_split_all.clone().tile::<m![{ Tiles64<R> }], 2, m![
                                { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                                Head
                            ]>(b0);
                            let mut k_contig: DmTensor<
                                bf16,
                                Chip,
                                m![TalkKvHeads / 4],
                                SlPair<R>,
                                m![KvChunk % 2, Head],
                            > = DmTensor::new();
                            k_pair.to_dm_view(&mut device.tdma, k_contig.view_mut());
                            let k_grp: HbmTensorViewMut<
                                '_,
                                bf16,
                                Chip,
                                m![
                                    TalkKvHeads,
                                    AsrBatch,
                                    MaxAsrKvChunks128,
                                    { Tiles64<R> } = 2,
                                    KvChunk,
                                    Head
                                ],
                            > = unsafe { kv.k[l].view_mut().reshape() };
                            k_contig.view().to_hbm_view(
                                &mut device.tdma,
                                k_grp
                                    .tile::<m![AsrBatch], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks128,
                                        { Tiles64<R> } = 2,
                                        KvChunk,
                                        Head
                                    ]>(s0)
                                    .tile::<m![MaxAsrKvChunks128], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks128 = 1 #{!} 8,
                                        { Tiles64<R> } = 2,
                                        KvChunk,
                                        Head
                                    ]>(ac0 / 2),
                            );
                            drop(k_contig);

                            let v_pair = v_split_all.clone().tile::<m![{ Tiles64<R> }], 2, m![
                                { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                                Head
                            ]>(b0);
                            let mut v_contig: DmTensor<
                                bf16,
                                Chip,
                                m![TalkKvHeads / 4],
                                SlPair<R>,
                                m![KvChunk % 2, Head],
                            > = DmTensor::new();
                            v_pair.to_dm_view(&mut device.tdma, v_contig.view_mut());
                            let v_grp: HbmTensorViewMut<
                                '_,
                                bf16,
                                Chip,
                                m![
                                    TalkKvHeads,
                                    AsrBatch,
                                    MaxAsrKvChunks128,
                                    { Tiles64<R> } = 2,
                                    KvChunk,
                                    Head
                                ],
                            > = unsafe { kv.v[l].view_mut().reshape() };
                            v_contig.view().to_hbm_view(
                                &mut device.tdma,
                                v_grp
                                    .tile::<m![AsrBatch], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks128,
                                        { Tiles64<R> } = 2,
                                        KvChunk,
                                        Head
                                    ]>(s0)
                                    .tile::<m![MaxAsrKvChunks128], 1, m![
                                        TalkKvHeads,
                                        AsrBatch = 1 #{!} 64,
                                        MaxAsrKvChunks128 = 1 #{!} 8,
                                        { Tiles64<R> } = 2,
                                        KvChunk,
                                        Head
                                    ]>(ac0 / 2),
                            );
                        } else {
                            store_single_blk(device, kv, b0, s0, ac0);
                            store_single_blk(device, kv, b0 + 1, s1, ac1);
                        }
                    }
                } else {
                    store_single_blk(device, kv, 0, meta.slots[0], meta.aligned_chunks[0]);
                }
            }
            drop(k_all_2d);
            drop(v_all_2d);

            // Loop 2: pure read-only `&kv` grouped attention overlapping `g0_w` prefetch with the
            // final attention group's compute (`14-18 us` hidden 100%!).
            let g0_w = if const { R::BLOCKS == 1 } {
                let (o0, g0_w) = run_single_q_only::<R, _>(
                    device,
                    &kv.k[l],
                    &kv.v[l],
                    &qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    &q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    0,
                    |d| layer.gate_up[0].stage_weight(d),
                );
                let o0_split: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    PrefillAttnSlices,
                    m![TalkGroups, Head / 64, Head % 64 / 32, Head % 32],
                > = unsafe { o0.reshape() };
                let mut o0_store: DmTensor<
                    bf16,
                    Chip,
                    AttnCluster,
                    AttnStoreSlices32,
                    m![Head % 64 / 32, PrefillQBatch % 4, Head % 32],
                > = DmTensor::new();
                o0_split
                    .view()
                    .to_dm_view(&mut device.tdma, o0_store.view_mut());
                o0_store.view().to_hbm_view(
                    &mut device.tdma,
                    attn_all.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                        { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                        TalkKvHeads,
                        TalkGroups,
                        Head / 64,
                        Head % 64 / 32,
                        PrefillQBatch,
                        Head % 32
                    ]>(0),
                );
                g0_w
            } else if const { R::BLOCKS == 2 } {
                let (o01, g0_w) = run_pair_q::<R, _>(
                    device,
                    &kv.k[l],
                    &kv.v[l],
                    &qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    &q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    meta.pair_slots[0],
                    0,
                    |d| layer.gate_up[0].stage_weight(d),
                );
                store_pair_to_attn_all::<R>(device, o01, &mut attn_all, 0);
                g0_w
            } else if const { R::BLOCKS == 4 } {
                let q0_q = meta.flags / 16;
                let (o03, g0_w) = run_quad_q::<R, _>(
                    device,
                    &kv.k[l],
                    &kv.v[l],
                    &qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    &q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    (q0_q / 2) * 2 != q0_q,
                    meta.pair_slots[0],
                    meta.pair_slots[1],
                    0,
                    |d| layer.gate_up[0].stage_weight(d),
                );
                store_quad_to_attn_all::<R>(device, o03, &mut attn_all, 0);
                g0_w
            } else if const { R::BLOCKS == 6 } {
                let (o01, ()) = run_pair_q::<R, _>(
                    device,
                    &kv.k[l],
                    &kv.v[l],
                    &qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    &q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    meta.pair_slots[0],
                    0,
                    |_| (),
                );
                store_pair_to_attn_all::<R>(device, o01, &mut attn_all, 0);
                let q0_q = meta.flags / 16;
                let (o25, g0_w) = run_quad_q::<R, _>(
                    device,
                    &kv.k[l],
                    &kv.v[l],
                    &qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    &q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    (q0_q / 2) * 2 != q0_q,
                    meta.pair_slots[1],
                    meta.pair_slots[2],
                    2,
                    |d| layer.gate_up[0].stage_weight(d),
                );
                store_quad_to_attn_all::<R>(device, o25, &mut attn_all, 2);
                g0_w
            } else if const { R::BLOCKS == 8 } {
                let q0_q = meta.flags / 16;
                let (o03, ()) = run_quad_q::<R, _>(
                    device,
                    &kv.k[l],
                    &kv.v[l],
                    &qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    &q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    (q0_q / 2) * 2 != q0_q,
                    meta.pair_slots[0],
                    meta.pair_slots[1],
                    0,
                    |_| (),
                );
                store_quad_to_attn_all::<R>(device, o03, &mut attn_all, 0);
                let (o47, g0_w) = run_quad_q::<R, _>(
                    device,
                    &kv.k[l],
                    &kv.v[l],
                    &qkv_q,
                    cos_all_dm,
                    sin_all_dm,
                    pos_all_dm,
                    mixed_is_a_all_dm,
                    mixed_is_b_all_dm,
                    &q_w_dm,
                    consts,
                    meta,
                    mixed_slot_a_ts,
                    mixed_slot_b_ts,
                    mixed_chunk_a_ts,
                    mixed_chunk_b_ts,
                    kv_read_offsets,
                    meta.flags >= 32,
                    meta.pair_slots[2],
                    meta.pair_slots[3],
                    4,
                    |d| layer.gate_up[0].stage_weight(d),
                );
                store_quad_to_attn_all::<R>(device, o47, &mut attn_all, 4);
                g0_w
            } else {
                // Two-stage homogeneous attention for `R in {640, 768}`: ONLY 2 sequential
                // diamonds (`first3` x `tail` = 4 CFG paths total, avoiding exponential LIR path
                // blowup!) while preserving full `G=2` grouped attention on all pair-aligned clips
                // (sorted even-block-first) and overlapping `g0_w` prefetch with the final block.
                macro_rules! run_g2_pair {
                    ($p:literal) => {{
                        let (op, ()) = run_group_q_only::<R, AttnG2, AttnG2Heads, AttnGroup2, _>(
                            device,
                            &kv.k[l],
                            &kv.v[l],
                            &qkv_q,
                            cos_all_dm,
                            sin_all_dm,
                            pos_all_dm,
                            &q_w_dm,
                            consts,
                            2 * $p,
                            meta.slots[2 * $p],
                            meta.chunks[2 * $p + 1],
                            |_| (),
                        );
                        store_pair_to_attn_all::<R>(device, op, &mut attn_all, 2 * $p);
                    }};
                }
                macro_rules! run_g1_blk {
                    ($b:literal) => {{
                        let (ob, ()) = run_group_q_only::<R, AttnG1, TalkGroups, AttnGroup1, _>(
                            device,
                            &kv.k[l],
                            &kv.v[l],
                            &qkv_q,
                            cos_all_dm,
                            sin_all_dm,
                            pos_all_dm,
                            &q_w_dm,
                            consts,
                            $b,
                            meta.slots[$b],
                            meta.chunks[$b],
                            |_| (),
                        );
                        store_single_to_attn_all::<R>(device, ob, &mut attn_all, $b);
                    }};
                }
                let f1 = meta.flags / 2;
                if (f1 / 2) * 2 == f1 {
                    run_g2_pair!(0);
                    run_g2_pair!(1);
                    run_g2_pair!(2);
                } else {
                    run_g1_blk!(0);
                    run_g1_blk!(1);
                    run_g1_blk!(2);
                    run_g1_blk!(3);
                    run_g1_blk!(4);
                    run_g1_blk!(5);
                }
                if meta.flags < 4 {
                    run_g2_pair!(3);
                    if const { R::BLOCKS == 10 } {
                        let (op_last, g0_w) =
                            run_group_q_only::<R, AttnG2, AttnG2Heads, AttnGroup2, _>(
                                device,
                                &kv.k[l],
                                &kv.v[l],
                                &qkv_q,
                                cos_all_dm,
                                sin_all_dm,
                                pos_all_dm,
                                &q_w_dm,
                                consts,
                                8,
                                meta.slots[8],
                                meta.chunks[9],
                                |d| layer.gate_up[0].stage_weight(d),
                            );
                        store_pair_to_attn_all::<R>(device, op_last, &mut attn_all, 8);
                        g0_w
                    } else {
                        run_g2_pair!(4);
                        let (op_last, g0_w) =
                            run_group_q_only::<R, AttnG2, AttnG2Heads, AttnGroup2, _>(
                                device,
                                &kv.k[l],
                                &kv.v[l],
                                &qkv_q,
                                cos_all_dm,
                                sin_all_dm,
                                pos_all_dm,
                                &q_w_dm,
                                consts,
                                10,
                                meta.slots[10],
                                meta.chunks[11],
                                |d| layer.gate_up[0].stage_weight(d),
                            );
                        store_pair_to_attn_all::<R>(device, op_last, &mut attn_all, 10);
                        g0_w
                    }
                } else {
                    run_g1_blk!(6);
                    run_g1_blk!(7);
                    run_g1_blk!(8);
                    if const { R::BLOCKS == 10 } {
                        let (ob_last, g0_w) =
                            run_group_q_only::<R, AttnG1, TalkGroups, AttnGroup1, _>(
                                device,
                                &kv.k[l],
                                &kv.v[l],
                                &qkv_q,
                                cos_all_dm,
                                sin_all_dm,
                                pos_all_dm,
                                &q_w_dm,
                                consts,
                                9,
                                meta.slots[9],
                                meta.chunks[9],
                                |d| layer.gate_up[0].stage_weight(d),
                            );
                        store_single_to_attn_all::<R>(device, ob_last, &mut attn_all, 9);
                        g0_w
                    } else {
                        run_g1_blk!(9);
                        run_g1_blk!(10);
                        let (ob_last, g0_w) =
                            run_group_q_only::<R, AttnG1, TalkGroups, AttnGroup1, _>(
                                device,
                                &kv.k[l],
                                &kv.v[l],
                                &qkv_q,
                                cos_all_dm,
                                sin_all_dm,
                                pos_all_dm,
                                &q_w_dm,
                                consts,
                                11,
                                meta.slots[11],
                                meta.chunks[11],
                                |d| layer.gate_up[0].stage_weight(d),
                            );
                        store_single_to_attn_all::<R>(device, ob_last, &mut attn_all, 11);
                        g0_w
                    }
                }
            };
            let attn_blk32: HbmTensor<bf16, Chip, Blk32<R, TalkQueries>> =
                unsafe { attn_all.reshape() };

            let (h_mid, g1_w) = prefill_residual_out4in64_staged::<TalkQueries, R, _>(
                device,
                o_w,
                &attn_blk32,
                &h,
                |d| layer.gate_up[1].stage_weight(d),
            );
            let post_norm_w = sl464_norms.post_view(l);
            let (act, down_w) = prefill_swiglu_all_thirds_staged(
                device,
                &layer.gate_up,
                g0_w,
                g1_w,
                &h_mid,
                &post_norm_w,
                |d| layer.down_proj.stage_weight(d),
            );
            prefill_residual_out4in64_staged::<TalkInter, R, _>(
                device,
                down_w,
                &act,
                &h_mid,
                prefetch_next,
            )
        }

        for l in 0..TalkLayers::SIZE {
            let (h_next, next_qkv_w) = run_prefill_layer(
                self.model,
                device,
                kv,
                l,
                h,
                qkv_w,
                &cos_all_dm,
                &sin_all_dm,
                &pos_all_dm,
                &mixed_is_a_all_dm,
                &mixed_is_b_all_dm,
                &consts,
                &sl464_norms,
                &head_norms,
                &meta,
                kv_writes,
                mixed_slot_a_ts,
                mixed_slot_b_ts,
                mixed_chunk_a_ts,
                mixed_chunk_b_ts,
                kv_read_offsets,
                |d| {
                    if l + 1 < TalkLayers::SIZE {
                        self.model.layers[l + 1].qkv_proj.stage_weight(d)
                    } else {
                        self.model.layers[0].qkv_proj.stage_weight(d)
                    }
                },
            );
            h = h_next;
            qkv_w = next_qkv_w;
        }
        drop(qkv_w);

        let keep_waves = keep_waves_t.extent::<m![3]>();
        let h_last = h;

        let mut out_keep: HbmTensor<i32, Chip, m![PrefillKeep]> = HbmTensor::new();
        if keep_waves > 0 {
            let h_rm = blk_to_rowmajor(device, &h_last);
            let kept_rm: HbmTensor<bf16, Chip, m![PrefillKeep, TalkHidden]> =
                Op::forward(&Gather, &mut *device, (&h_rm, keep_row_offsets));
            let kept_w: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![AsrWaves8 = 2, AsrWave8, TalkHidden / 64, TalkHidden % 64],
            > = unsafe { kept_rm.view().reshape() };
            let mut blk_w: HbmTensor<
                bf16,
                Chip,
                m![TalkHidden / 64, AsrWaves8, AsrWave8, TalkHidden % 64],
            > = HbmTensor::new();
            let kept_dm: DmTensor<
                bf16,
                Chip,
                m![AsrWaves8 = 2],
                m![[AsrWave8, TalkHidden / 64] # 256],
                m![TalkHidden % 64],
            > = kept_w.to_dm(&mut device.tdma);
            kept_dm.view().to_hbm_view(
                &mut device.tdma,
                blk_w.view_mut().tile::<m![AsrWaves8], 2, m![
                    TalkHidden / 64,
                    AsrWaves8 = 2 #{!} 8,
                    AsrWave8,
                    TalkHidden % 64
                ]>(0),
            );
            let kept_blk: HbmTensor<bf16, Chip, Blk<AsrBatch, TalkHidden>> =
                unsafe { blk_w.reshape() };
            let pass0_w = self.model.lm_head.stage_pass(device, 0);
            let tok_64 = if keep_waves <= 1 {
                let h_norm_blk = rms_norm_blk_waves::<1>(device, &kept_blk, &self.model.norm);
                self.model
                    .lm_head
                    .run_waves_staged::<1>(device, pass0_w, &h_norm_blk)
            } else {
                let h_norm_blk = rms_norm_blk_waves::<2>(device, &kept_blk, &self.model.norm);
                self.model
                    .lm_head
                    .run_waves_staged::<2>(device, pass0_w, &h_norm_blk)
            };
            let tok_w: HbmTensorView<'_, i32, Chip, m![AsrWaves8, AsrWave8]> =
                unsafe { tok_64.view().reshape() };
            let out_2d: HbmTensorViewMut<'_, i32, Chip, m![AsrWaves8 = 2, AsrWave8]> =
                unsafe { out_keep.view_mut().reshape() };
            tok_w
                .tile::<m![AsrWaves8], 2, m![AsrWaves8 = 2 # 8, AsrWave8]>(0)
                .to_hbm_view(&mut device.tdma, out_2d);
        }
        out_keep
    }
}

type KvSplitSlices = m![TalkKvHeads % 4, KvChunk];

trait AttnGroup<G: AxisName, GHeads: AxisName>: Sized {
    const COUNT: usize;

    fn load_and_rope_q_group<R: PrefillShape>(
        device: &mut Device,
        qkv_q: &HbmTensorView<
            '_,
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
        >,
        q_w_dm: &DmTensorView<
            '_,
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![TalkLayers = 1 # 28, Head],
        >,
        cos_all_dm: &DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        >,
        sin_all_dm: &DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        >,
        b0: usize,
    ) -> DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![G, TalkGroups, Head]>;
}

struct AttnGroup1;

impl AttnGroup<AttnG1, TalkGroups> for AttnGroup1 {
    const COUNT: usize = 1;

    fn load_and_rope_q_group<R: PrefillShape>(
        device: &mut Device,
        qkv_q: &HbmTensorView<
            '_,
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
        >,
        q_w_dm: &DmTensorView<
            '_,
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![TalkLayers = 1 # 28, Head],
        >,
        cos_all_dm: &DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        >,
        sin_all_dm: &DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        >,
        b0: usize,
    ) -> DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![AttnG1, TalkGroups, Head]> {
        let raw: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![TalkGroups, TwoHalves, HalfHead],
        > = qkv_q
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                TalkKvHeads / 4,
                QkvHalves,
                TalkKvHeads % 4,
                TalkGroups,
                TwoHalves,
                PrefillQBatch,
                HalfHead
            ]>(b0)
            .tile::<m![QkvHalves], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                TalkKvHeads / 4,
                QkvHalves = 1 # 2,
                TalkKvHeads % 4,
                TalkGroups,
                TwoHalves,
                PrefillQBatch,
                HalfHead
            ]>(0)
            .to_dm(&mut device.tdma);
        let q_in: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![1, TalkGroups, Head]> =
            unsafe { raw.reshape() };
        let cos_g = cos_all_dm
            .view()
            .tile::<m![{ Tiles64<R> }], 1, m![{ Tiles64<R> } = 1 # ({ Tiles64<R> }), HalfHead]>(b0);
        let sin_g = sin_all_dm
            .view()
            .tile::<m![{ Tiles64<R> }], 1, m![{ Tiles64<R> } = 1 # ({ Tiles64<R> }), HalfHead]>(b0);
        let out = head_norm_rope_dm_batched::<
            m![1],
            m![TalkGroups],
            PrefillAttnSlices,
            m![{ Tiles64<R> } = 1 # ({ Tiles64<R> }), HalfHead],
        >(device, q_in, q_w_dm, cos_g, sin_g);
        unsafe { out.reshape() }
    }
}

struct AttnGroup2;

impl AttnGroup<AttnG2, AttnG2Heads> for AttnGroup2 {
    const COUNT: usize = 2;

    fn load_and_rope_q_group<R: PrefillShape>(
        device: &mut Device,
        qkv_q: &HbmTensorView<
            '_,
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
        >,
        q_w_dm: &DmTensorView<
            '_,
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![TalkLayers = 1 # 28, Head],
        >,
        cos_all_dm: &DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        >,
        sin_all_dm: &DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        >,
        b0: usize,
    ) -> DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![AttnG2, TalkGroups, Head]> {
        let raw: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> } = 2, TalkGroups, TwoHalves, HalfHead],
        > = qkv_q
            .tile::<m![{ Tiles64<R> }], 2, m![
                { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                TalkKvHeads / 4,
                QkvHalves,
                TalkKvHeads % 4,
                TalkGroups,
                TwoHalves,
                PrefillQBatch,
                HalfHead
            ]>(b0)
            .tile::<m![QkvHalves], 1, m![
                { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                TalkKvHeads / 4,
                QkvHalves = 1 # 2,
                TalkKvHeads % 4,
                TalkGroups,
                TwoHalves,
                PrefillQBatch,
                HalfHead
            ]>(0)
            .to_dm(&mut device.tdma);
        let q_in: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> } = 2, TalkGroups, Head],
        > = unsafe { raw.reshape() };
        let cos_g = cos_all_dm
            .view()
            .tile::<m![{ Tiles64<R> }], 2, m![{ Tiles64<R> } = 2 # ({ Tiles64<R> }), HalfHead]>(b0);
        let sin_g = sin_all_dm
            .view()
            .tile::<m![{ Tiles64<R> }], 2, m![{ Tiles64<R> } = 2 # ({ Tiles64<R> }), HalfHead]>(b0);
        let out = head_norm_rope_dm_batched::<
            m![{ Tiles64<R> } = 2],
            m![TalkGroups],
            PrefillAttnSlices,
            m![{ Tiles64<R> } = 2 # ({ Tiles64<R> }), HalfHead],
        >(device, q_in, q_w_dm, cos_g, sin_g);
        unsafe { out.reshape() }
    }
}

struct AttnGroup4;

impl AttnGroup<AttnG4, AttnG4Heads> for AttnGroup4 {
    const COUNT: usize = 4;

    fn load_and_rope_q_group<R: PrefillShape>(
        device: &mut Device,
        qkv_q: &HbmTensorView<
            '_,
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
        >,
        q_w_dm: &DmTensorView<
            '_,
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![TalkLayers = 1 # 28, Head],
        >,
        cos_all_dm: &DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        >,
        sin_all_dm: &DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        >,
        b0: usize,
    ) -> DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![AttnG4, TalkGroups, Head]> {
        let raw: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> } = 4, TalkGroups, TwoHalves, HalfHead],
        > = qkv_q
            .tile::<m![{ Tiles64<R> }], 4, m![
                { Tiles64<R> } = 4 # ({ Tiles64<R> }),
                TalkKvHeads / 4,
                QkvHalves,
                TalkKvHeads % 4,
                TalkGroups,
                TwoHalves,
                PrefillQBatch,
                HalfHead
            ]>(b0)
            .tile::<m![QkvHalves], 1, m![
                { Tiles64<R> } = 4 # ({ Tiles64<R> }),
                TalkKvHeads / 4,
                QkvHalves = 1 # 2,
                TalkKvHeads % 4,
                TalkGroups,
                TwoHalves,
                PrefillQBatch,
                HalfHead
            ]>(0)
            .to_dm(&mut device.tdma);
        let q_in: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> } = 4, TalkGroups, Head],
        > = unsafe { raw.reshape() };
        let cos_g = cos_all_dm
            .view()
            .tile::<m![{ Tiles64<R> }], 4, m![{ Tiles64<R> } = 4 # ({ Tiles64<R> }), HalfHead]>(b0);
        let sin_g = sin_all_dm
            .view()
            .tile::<m![{ Tiles64<R> }], 4, m![{ Tiles64<R> } = 4 # ({ Tiles64<R> }), HalfHead]>(b0);
        let out = head_norm_rope_dm_batched::<
            m![{ Tiles64<R> } = 4],
            m![TalkGroups],
            PrefillAttnSlices,
            m![{ Tiles64<R> } = 4 # ({ Tiles64<R> }), HalfHead],
        >(device, q_in, q_w_dm, cos_g, sin_g);
        unsafe { out.reshape() }
    }
}

/// Fused single-launch 28-layer Qwen3-ASR mixed prefill (`0..R::BLOCKS-1` 64-row aligned blocks)
/// + active decode (`R::BLOCKS-1`, `WAVES in {1, 2, 8}` waves) + fused 151,936 LM head &
/// greedy argmax returning up to 64 tokens (decode next tokens + emitting prefill step-0 tokens).
#[derive(DeviceSend)]
pub struct FastAsrMixedLaunch<'a, R: PrefillShape, const WAVES: usize> {
    pub model: &'a FastAsrDecoder,
    pub _rows: core::marker::PhantomData<R>,
}

impl<R: PrefillShape, const WAVES: usize, X> !Op<X> for FastAsrMixedLaunch<'_, R, WAVES> {}

impl<'x, R: PrefillShape, const WAVES: usize, E>
    Module<
        (
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<bf16, Chip, m![AsrAudioBufCap, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![AsrBatch]>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
        E,
        &mut AsrKv,
    > for FastAsrMixedLaunch<'_, R, WAVES>
{
    type Output = HbmTensor<i32, Chip, m![AsrBatch]>;

    #[allow(clippy::type_complexity)]
    fn forward(
        &self,
        device: &mut Device,
        _: E,
        kv: &mut AsrKv,
        (
            token_ids,
            audio_embeds,
            audio_offsets,
            positions,
            rope_offsets,
            dec_positions,
            pf_slot_ts,
            pf_aligned_chunk_ts,
            dec_kv_write_offsets,
            dec_active_chunks_t,
            dec_wave_chunks_ts,
            lm_row_offsets,
            lm_waves_t,
        ): (
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<bf16, Chip, m![AsrAudioBufCap, TalkHidden]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![R]>,
            &'x HbmTensor<i32, Chip, m![AsrBatch]>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
            &'x Slice<HbmTensor<i32, Chip, m![1]>>,
            &'x HbmTensor<i32, Chip, m![AsrBatch]>,
            &'x HbmTensor<i32, Chip, m![1]>,
        ),
    ) -> Self::Output {
        // 1. Direct 1-DMA RoPE gather across all R rows (prefill blocks + decode block).
        let (cos_all, sin_all) = gather_prefill_rope(device, self.model, rope_offsets);
        let cos_b: HbmTensorView<'_, bf16, Chip, m![{ Tiles64<R> }, PrefillQBatch, HalfHead]> =
            unsafe { cos_all.view().reshape() };
        let sin_b: HbmTensorView<'_, bf16, Chip, m![{ Tiles64<R> }, PrefillQBatch, HalfHead]> =
            unsafe { sin_all.view().reshape() };
        let pos_b: HbmTensorView<'_, i32, Chip, m![{ Tiles64<R> }, PrefillQBatch]> =
            unsafe { positions.view().reshape() };

        let cos_all_dm: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        > = cos_b.to_dm(&mut device.tdma);
        let sin_all_dm: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, HalfHead],
        > = sin_b.to_dm(&mut device.tdma);
        let mut pos_all_dm: DmTensor<
            i32,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![{ Tiles64<R> }, 1 # 8],
        > = DmTensor::new();
        #[unroll]
        for b in 0..R::BLOCKS {
            let pos_dm_b: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = pos_b
                .tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                    PrefillQBatch
                ]>(b)
                .to_dm(&mut device.tdma);
            device
                .main
                .begin(pos_dm_b.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit_view(pos_all_dm.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                    { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                    1 # 8
                ]>(b));
        }

        // 2. Hoist decode metadata and precompute 1024-key causal decode mask once.
        let dec_active_chunks = dec_active_chunks_t.extent::<m![17]>();
        let dec_wave_chunks: [usize; 8] = [
            if const { 0 < WAVES } {
                dec_wave_chunks_ts[0].extent::<m![17]>()
            } else {
                0
            },
            if const { 1 < WAVES } {
                dec_wave_chunks_ts[1].extent::<m![17]>()
            } else {
                0
            },
            if const { 2 < WAVES } {
                dec_wave_chunks_ts[2].extent::<m![17]>()
            } else {
                0
            },
            if const { 3 < WAVES } {
                dec_wave_chunks_ts[3].extent::<m![17]>()
            } else {
                0
            },
            if const { 4 < WAVES } {
                dec_wave_chunks_ts[4].extent::<m![17]>()
            } else {
                0
            },
            if const { 5 < WAVES } {
                dec_wave_chunks_ts[5].extent::<m![17]>()
            } else {
                0
            },
            if const { 6 < WAVES } {
                dec_wave_chunks_ts[6].extent::<m![17]>()
            } else {
                0
            },
            if const { 7 < WAVES } {
                dec_wave_chunks_ts[7].extent::<m![17]>()
            } else {
                0
            },
        ];
        let mut dec_wasted_128_256 = 0usize;
        #[unroll]
        for w in 0..WAVES {
            if dec_wave_chunks[w] <= 2 {
                dec_wasted_128_256 += 1;
            }
        }
        let dec_pos_s: DmTensor<i32, Chip, AttnCluster, AttnSlices, m![1 # 8]> =
            dec_positions.to_dm(&mut device.tdma);
        let dec_pos_dm: DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![1 # 8]> =
            unsafe { dec_pos_s.reshape() };
        let offsets_256: DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![KvChunk256]> =
            self.model.chunk_offsets_256.to_dm(&mut device.tdma);
        let dec_mask_1024 =
            build_decode_mask_1024(device, &dec_pos_dm, &offsets_256, dec_active_chunks);
        drop(dec_pos_dm);
        drop(offsets_256);

        // 3. Hoist minimal prefill block metadata (pf_slot_ts & pf_aligned_chunk_ts die BEFORE loop!).
        struct HoistedMixedMeta {
            slots: [usize; 11],
            aligned_chunks: [usize; 11],
            pair_kv_flags: usize,
            pair_attn_flags: usize,
            quad_flags: usize,
        }
        macro_rules! load_m_ext {
            ($slice:expr, $max:ty, $def:expr) => {
                [
                    if const { 0 + 1 < R::BLOCKS } {
                        $slice[0].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 1 + 1 < R::BLOCKS } {
                        $slice[1].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 2 + 1 < R::BLOCKS } {
                        $slice[2].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 3 + 1 < R::BLOCKS } {
                        $slice[3].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 4 + 1 < R::BLOCKS } {
                        $slice[4].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 5 + 1 < R::BLOCKS } {
                        $slice[5].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 6 + 1 < R::BLOCKS } {
                        $slice[6].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 7 + 1 < R::BLOCKS } {
                        $slice[7].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 8 + 1 < R::BLOCKS } {
                        $slice[8].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 9 + 1 < R::BLOCKS } {
                        $slice[9].extent::<$max>()
                    } else {
                        $def
                    },
                    if const { 10 + 1 < R::BLOCKS } {
                        $slice[10].extent::<$max>()
                    } else {
                        $def
                    },
                ]
            };
        }
        let pf_slots = load_m_ext!(pf_slot_ts, m![65], AsrBatch::SIZE);
        let pf_aligned_chunks = load_m_ext!(pf_aligned_chunk_ts, m![17], MaxAsrKvChunks::SIZE);
        let pair_kv_flags = pf_aligned_chunk_ts[R::BLOCKS].extent::<m![32]>();
        let pair_attn_flags = pf_aligned_chunk_ts[R::BLOCKS + 1].extent::<m![32]>();
        let quad_flags = pf_aligned_chunk_ts[R::BLOCKS + 2].extent::<m![4]>();
        let meta = HoistedMixedMeta {
            slots: pf_slots,
            aligned_chunks: pf_aligned_chunks,
            pair_kv_flags,
            pair_attn_flags,
            quad_flags,
        };

        let consts = HoistedAsrAttnConsts::<PrefillAttnSlices>::load(self.model, device);
        let sl464_norms = HoistedSl464Norms::load(self.model, device);
        let head_norms = HoistedHeadNorms::<PrefillAttnSlices>::load(self.model, device);

        let mut h = assemble_prefill(
            device,
            &self.model.embed_tokens,
            token_ids,
            audio_embeds,
            audio_offsets,
        );
        let mut qkv_w = self.model.layers[0].qkv_proj.stage_weight(device);

        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        fn run_mixed_layer<R: PrefillShape, const WAVES: usize, N>(
            model: &FastAsrDecoder,
            device: &mut Device,
            kv: &mut AsrKv,
            l: usize,
            h: HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
            qkv_w: AsrQkvWeightDm,
            cos_all_dm: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >,
            sin_all_dm: &DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >,
            pos_all_dm: &DmTensor<
                i32,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1 # 8],
            >,
            dec_mask_1024: &DmTensor<
                f32,
                Chip,
                AttnCluster,
                AttnSlicesW,
                m![MaxAsrKvChunks256, KvChunk256],
            >,
            consts: &HoistedAsrAttnConsts<PrefillAttnSlices>,
            sl464_norms: &HoistedSl464Norms,
            head_norms: &HoistedHeadNorms<PrefillAttnSlices>,
            meta: &HoistedMixedMeta,
            dec_kv_write_offsets: &HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
            dec_active_chunks: usize,
            dec_wave_chunks: &[usize; 8],
            dec_wasted_128_256: usize,
            prefetch_next: impl FnOnce(&mut Device) -> N,
        ) -> (HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>, N) {
            let layer = &model.layers[l];
            let in_norm_w = sl464_norms.in_view(l);
            let (qkv, o_w) = prefill_qkv_staged::<R, _>(device, qkv_w, &h, &in_norm_w, |d| {
                layer.o_proj.stage_weight(d)
            });

            let qkv_q: HbmTensorView<
                '_,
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
            > = unsafe { qkv.view().reshape() };
            let qkv_kv: HbmTensorView<
                '_,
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
            > = unsafe { qkv.view().reshape() };
            let q_w_dm = head_norms.q_view(l);
            let k_w_dm = head_norms.k_view(l);

            let mut attn_all: HbmTensor<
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
            > = HbmTensor::new();

            let k_all_split: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, TwoHalves, HalfHead],
            > = qkv_kv
                .tile::<m![QkvQuarters], 1, m![
                    { Tiles64<R> },
                    TalkKvHeads / 4,
                    QkvQuarters = 1 # 4,
                    TalkKvHeads % 4,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(2)
                .to_dm(&mut device.tdma);
            let v_all_split: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, TwoHalves, HalfHead],
            > = qkv_kv
                .tile::<m![QkvQuarters], 1, m![
                    { Tiles64<R> },
                    TalkKvHeads / 4,
                    QkvQuarters = 1 # 4,
                    TalkKvHeads % 4,
                    TwoHalves,
                    PrefillQBatch,
                    HalfHead
                ]>(3)
                .to_dm(&mut device.tdma);
            let k_all_in: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, 1, Head],
            > = unsafe { k_all_split.reshape() };
            let k_all_dm = head_norm_rope_dm_batched::<
                m![{ Tiles64<R> }],
                m![1],
                PrefillAttnSlices,
                m![{ Tiles64<R> }, HalfHead],
            >(
                device,
                k_all_in,
                &k_w_dm,
                cos_all_dm.view(),
                sin_all_dm.view(),
            );
            let k_all_2d: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, Head],
            > = unsafe { k_all_dm.reshape() };
            let v_all_2d: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![{ Tiles64<R> }, Head],
            > = unsafe { v_all_split.reshape() };

            // --- KV STORE: prefill blocks 0..PF_BLOCKS (aligned pairs/singles) + decode DEC_BLK ---
            let k_split_all: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                KvSplitSlices,
                m![{ Tiles64<R> }, Head],
            > = unsafe { k_all_2d.view().reshape() };
            let v_split_all: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                KvSplitSlices,
                m![{ Tiles64<R> }, Head],
            > = unsafe { v_all_2d.view().reshape() };

            let store_single_blk = |dev: &mut Device, kv_m: &mut AsrKv, b: usize| {
                let s = meta.slots[b];
                if s < AsrBatch::SIZE {
                    let ac = meta.aligned_chunks[b];
                    let kb = k_split_all.clone().tile::<m![{ Tiles64<R> }], 1, m![
                        { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                        Head
                    ]>(b);
                    let vb = v_split_all.clone().tile::<m![{ Tiles64<R> }], 1, m![
                        { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                        Head
                    ]>(b);
                    kb.to_hbm_view(
                        &mut dev.tdma,
                        kv_m.k[l]
                            .view_mut()
                            .tile::<m![AsrBatch], 1, m![
                                TalkKvHeads,
                                AsrBatch = 1 #{!} 64,
                                MaxAsrKvChunks,
                                KvChunk,
                                Head
                            ]>(s)
                            .tile::<m![MaxAsrKvChunks], 1, m![
                                TalkKvHeads,
                                AsrBatch = 1 #{!} 64,
                                MaxAsrKvChunks = 1 #{!} 16,
                                KvChunk,
                                Head
                            ]>(ac),
                    );
                    vb.to_hbm_view(
                        &mut dev.tdma,
                        kv_m.v[l]
                            .view_mut()
                            .tile::<m![AsrBatch], 1, m![
                                TalkKvHeads,
                                AsrBatch = 1 #{!} 64,
                                MaxAsrKvChunks,
                                KvChunk,
                                Head
                            ]>(s)
                            .tile::<m![MaxAsrKvChunks], 1, m![
                                TalkKvHeads,
                                AsrBatch = 1 #{!} 64,
                                MaxAsrKvChunks = 1 #{!} 16,
                                KvChunk,
                                Head
                            ]>(ac),
                    );
                }
            };

            if const { R::BLOCKS >= 4 && R::BLOCKS <= 8 } {
                #[unroll]
                for p in 0..(R::BLOCKS - 1) / 2 {
                    let b0 = 2 * p;
                    let q_bit = meta.pair_kv_flags / (1usize << p);
                    if (q_bit / 2) * 2 != q_bit {
                        let s0 = meta.slots[b0];
                        let ac0 = meta.aligned_chunks[b0];
                        type SlPair<R> = m![TalkKvHeads % 4, { Tiles64<R> } = 2, KvChunk / 2];
                        let k_pair = k_split_all.clone().tile::<m![{ Tiles64<R> }], 2, m![
                            { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                            Head
                        ]>(b0);
                        let mut k_contig: DmTensor<
                            bf16,
                            Chip,
                            m![TalkKvHeads / 4],
                            SlPair<R>,
                            m![KvChunk % 2, Head],
                        > = DmTensor::new();
                        k_pair.to_dm_view(&mut device.tdma, k_contig.view_mut());
                        let k_grp: HbmTensorViewMut<
                            '_,
                            bf16,
                            Chip,
                            m![
                                TalkKvHeads,
                                AsrBatch,
                                MaxAsrKvChunks128,
                                { Tiles64<R> } = 2,
                                KvChunk,
                                Head
                            ],
                        > = unsafe { kv.k[l].view_mut().reshape() };
                        k_contig.view().to_hbm_view(
                            &mut device.tdma,
                            k_grp
                                .tile::<m![AsrBatch], 1, m![
                                    TalkKvHeads,
                                    AsrBatch = 1 #{!} 64,
                                    MaxAsrKvChunks128,
                                    { Tiles64<R> } = 2,
                                    KvChunk,
                                    Head
                                ]>(s0)
                                .tile::<m![MaxAsrKvChunks128], 1, m![
                                    TalkKvHeads,
                                    AsrBatch = 1 #{!} 64,
                                    MaxAsrKvChunks128 = 1 #{!} 8,
                                    { Tiles64<R> } = 2,
                                    KvChunk,
                                    Head
                                ]>(ac0 / 2),
                        );
                        drop(k_contig);

                        let v_pair = v_split_all.clone().tile::<m![{ Tiles64<R> }], 2, m![
                            { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                            Head
                        ]>(b0);
                        let mut v_contig: DmTensor<
                            bf16,
                            Chip,
                            m![TalkKvHeads / 4],
                            SlPair<R>,
                            m![KvChunk % 2, Head],
                        > = DmTensor::new();
                        v_pair.to_dm_view(&mut device.tdma, v_contig.view_mut());
                        let v_grp: HbmTensorViewMut<
                            '_,
                            bf16,
                            Chip,
                            m![
                                TalkKvHeads,
                                AsrBatch,
                                MaxAsrKvChunks128,
                                { Tiles64<R> } = 2,
                                KvChunk,
                                Head
                            ],
                        > = unsafe { kv.v[l].view_mut().reshape() };
                        v_contig.view().to_hbm_view(
                            &mut device.tdma,
                            v_grp
                                .tile::<m![AsrBatch], 1, m![
                                    TalkKvHeads,
                                    AsrBatch = 1 #{!} 64,
                                    MaxAsrKvChunks128,
                                    { Tiles64<R> } = 2,
                                    KvChunk,
                                    Head
                                ]>(s0)
                                .tile::<m![MaxAsrKvChunks128], 1, m![
                                    TalkKvHeads,
                                    AsrBatch = 1 #{!} 64,
                                    MaxAsrKvChunks128 = 1 #{!} 8,
                                    { Tiles64<R> } = 2,
                                    KvChunk,
                                    Head
                                ]>(ac0 / 2),
                        );
                    } else {
                        store_single_blk(device, kv, b0);
                        store_single_blk(device, kv, b0 + 1);
                    }
                }
                store_single_blk(device, kv, R::BLOCKS - 2);
            } else {
                // R=128 (1 block) or R=640/768 (9/11 blocks): branchless per-block 1-DMA aligned
                // writes (16 KB/head contiguous) — eliminates 5 nested pair-remap CFG diamonds!
                #[unroll]
                for b in 0..R::BLOCKS - 1 {
                    store_single_blk(device, kv, b);
                }
            }

            // Decode block (`DEC_BLK = R::BLOCKS - 1`) scatter KV write.
            let k_dec: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]> = unsafe {
                k_all_2d
                    .view()
                    .tile::<m![{ Tiles64<R> }], 1, m![
                        { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                        Head
                    ]>(R::BLOCKS - 1)
                    .reshape()
            };
            let v_dec: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]> = unsafe {
                v_all_2d
                    .view()
                    .tile::<m![{ Tiles64<R> }], 1, m![
                        { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                        Head
                    ]>(R::BLOCKS - 1)
                    .reshape()
            };
            scatter_kv_decode_mixed::<WAVES>(
                device,
                &mut kv.k[l],
                &mut kv.v[l],
                k_dec,
                v_dec,
                dec_kv_write_offsets,
            );
            drop(k_all_2d);
            drop(v_all_2d);

            // --- ATTENTION: Step A = Prefill blocks 0..PF_BLOCKS ---
            macro_rules! run_pf_single {
                ($b:expr) => {{
                    let s = meta.slots[$b];
                    if s < AsrBatch::SIZE {
                        let o = run_group_q_only::<R, AttnG1, TalkGroups, AttnGroup1, _>(
                            device,
                            &kv.k[l],
                            &kv.v[l],
                            &qkv_q,
                            cos_all_dm,
                            sin_all_dm,
                            pos_all_dm,
                            &q_w_dm,
                            consts,
                            $b,
                            s,
                            meta.aligned_chunks[$b] + 1,
                            |_| (),
                        )
                        .0;
                        store_single_to_attn_all::<R>(device, o, &mut attn_all, $b);
                    }
                }};
            }
            macro_rules! run_pf_pair {
                ($p:expr) => {{
                    let b0 = 2 * $p;
                    let q_bit = meta.pair_attn_flags / (1usize << $p);
                    if (q_bit / 2) * 2 != q_bit {
                        let o = run_group_q_only::<R, AttnG2, AttnG2Heads, AttnGroup2, _>(
                            device,
                            &kv.k[l],
                            &kv.v[l],
                            &qkv_q,
                            cos_all_dm,
                            sin_all_dm,
                            pos_all_dm,
                            &q_w_dm,
                            consts,
                            b0,
                            meta.slots[b0],
                            meta.aligned_chunks[b0 + 1] + 1,
                            |_| (),
                        )
                        .0;
                        store_pair_to_attn_all::<R>(device, o, &mut attn_all, b0);
                    } else {
                        run_pf_single!(b0);
                        run_pf_single!(b0 + 1);
                    }
                }};
            }

            if const { R::BLOCKS == 2 } {
                run_pf_single!(0);
            } else if const { R::BLOCKS == 4 } {
                run_pf_pair!(0);
                run_pf_single!(2);
            } else if const { R::BLOCKS == 6 } {
                if (meta.quad_flags / 2) * 2 != meta.quad_flags {
                    let oq = run_group_q_only::<R, AttnG4, AttnG4Heads, AttnGroup4, _>(
                        device,
                        &kv.k[l],
                        &kv.v[l],
                        &qkv_q,
                        cos_all_dm,
                        sin_all_dm,
                        pos_all_dm,
                        &q_w_dm,
                        consts,
                        0,
                        meta.slots[0],
                        meta.aligned_chunks[3] + 1,
                        |_| (),
                    )
                    .0;
                    store_quad_to_attn_all::<R>(device, oq, &mut attn_all, 0);
                } else {
                    run_pf_pair!(0);
                    run_pf_pair!(1);
                }
                run_pf_single!(4);
            } else if const { R::BLOCKS == 8 } {
                if (meta.quad_flags / 2) * 2 != meta.quad_flags {
                    let oq = run_group_q_only::<R, AttnG4, AttnG4Heads, AttnGroup4, _>(
                        device,
                        &kv.k[l],
                        &kv.v[l],
                        &qkv_q,
                        cos_all_dm,
                        sin_all_dm,
                        pos_all_dm,
                        &q_w_dm,
                        consts,
                        0,
                        meta.slots[0],
                        meta.aligned_chunks[3] + 1,
                        |_| (),
                    )
                    .0;
                    store_quad_to_attn_all::<R>(device, oq, &mut attn_all, 0);
                } else {
                    run_pf_pair!(0);
                    run_pf_pair!(1);
                }
                run_pf_pair!(2);
                run_pf_single!(6);
            } else if const { R::BLOCKS == 10 } {
                if (meta.quad_flags / 2) * 2 != meta.quad_flags {
                    let oq = run_group_q_only::<R, AttnG4, AttnG4Heads, AttnGroup4, _>(
                        device,
                        &kv.k[l],
                        &kv.v[l],
                        &qkv_q,
                        cos_all_dm,
                        sin_all_dm,
                        pos_all_dm,
                        &q_w_dm,
                        consts,
                        0,
                        meta.slots[0],
                        meta.aligned_chunks[3] + 1,
                        |_| (),
                    )
                    .0;
                    store_quad_to_attn_all::<R>(device, oq, &mut attn_all, 0);
                } else {
                    run_pf_pair!(0);
                    run_pf_pair!(1);
                }
                run_pf_pair!(2);
                run_pf_pair!(3);
                run_pf_single!(8);
            } else {
                if (meta.quad_flags / 2) * 2 != meta.quad_flags {
                    let oq = run_group_q_only::<R, AttnG4, AttnG4Heads, AttnGroup4, _>(
                        device,
                        &kv.k[l],
                        &kv.v[l],
                        &qkv_q,
                        cos_all_dm,
                        sin_all_dm,
                        pos_all_dm,
                        &q_w_dm,
                        consts,
                        0,
                        meta.slots[0],
                        meta.aligned_chunks[3] + 1,
                        |_| (),
                    )
                    .0;
                    store_quad_to_attn_all::<R>(device, oq, &mut attn_all, 0);
                } else {
                    run_pf_pair!(0);
                    run_pf_pair!(1);
                }
                run_pf_pair!(2);
                run_pf_pair!(3);
                run_pf_pair!(4);
                run_pf_single!(10);
            }

            // --- ATTENTION: Step B = Decode block (DEC_BLK = R::BLOCKS - 1) overlapping g0_w ---
            let q_dec_g1 = AttnGroup1::load_and_rope_q_group::<R>(
                device,
                &qkv_q,
                &q_w_dm,
                cos_all_dm,
                sin_all_dm,
                R::BLOCKS - 1,
            );
            let q_dec_w: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TalkGroups, Head]> =
                unsafe { q_dec_g1.reshape() };
            let (dec_out_w, g0_w) = attend_asr_decode_dm_compact::<WAVES, _>(
                device,
                &kv.k[l],
                &kv.v[l],
                &q_dec_w,
                dec_mask_1024,
                dec_active_chunks,
                dec_wave_chunks,
                dec_wasted_128_256,
                |d| layer.gate_up[0].stage_weight(d),
            );
            drop(q_dec_w);
            let dec_out_g1: DmTensor<
                bf16,
                Chip,
                AttnCluster,
                PrefillAttnSlices,
                m![AttnG1, TalkGroups, Head],
            > = unsafe { dec_out_w.reshape() };
            store_single_to_attn_all::<R>(device, dec_out_g1, &mut attn_all, R::BLOCKS - 1);

            let attn_blk32: HbmTensor<bf16, Chip, Blk32<R, TalkQueries>> =
                unsafe { attn_all.reshape() };

            let (h_mid, g1_w) = prefill_residual_out4in64_staged::<TalkQueries, R, _>(
                device,
                o_w,
                &attn_blk32,
                &h,
                |d| layer.gate_up[1].stage_weight(d),
            );
            let post_norm_w = sl464_norms.post_view(l);
            let (act, down_w) = prefill_swiglu_all_thirds_staged(
                device,
                &layer.gate_up,
                g0_w,
                g1_w,
                &h_mid,
                &post_norm_w,
                |d| layer.down_proj.stage_weight(d),
            );
            prefill_residual_out4in64_staged::<TalkInter, R, _>(
                device,
                down_w,
                &act,
                &h_mid,
                prefetch_next,
            )
        }

        for l in 0..TalkLayers::SIZE {
            let (h_next, next_qkv_w) = run_mixed_layer::<R, WAVES, _>(
                self.model,
                device,
                kv,
                l,
                h,
                qkv_w,
                &cos_all_dm,
                &sin_all_dm,
                &pos_all_dm,
                &dec_mask_1024,
                &consts,
                &sl464_norms,
                &head_norms,
                &meta,
                dec_kv_write_offsets,
                dec_active_chunks,
                &dec_wave_chunks,
                dec_wasted_128_256,
                |d| {
                    if l + 1 < TalkLayers::SIZE {
                        self.model.layers[l + 1].qkv_proj.stage_weight(d)
                    } else {
                        self.model.layers[0].qkv_proj.stage_weight(d)
                    }
                },
            );
            h = h_next;
            qkv_w = next_qkv_w;
        }
        drop(qkv_w);

        // 4. Unified Final RMSNorm + Fused 151,936 LM Head & Argmax for BOTH decode + prefill emits!
        let h_rm = blk_to_rowmajor(device, &h);
        let kept_rm: HbmTensor<bf16, Chip, m![AsrBatch, TalkHidden]> =
            Op::forward(&Gather, &mut *device, (&h_rm, lm_row_offsets));
        let kept_blk = rowmajor_to_blk(device, &kept_rm);
        let pass0_w = self.model.lm_head.stage_pass(device, 0);
        let lm_waves = lm_waves_t.extent::<m![9]>();
        if lm_waves <= 1 {
            let h_norm = rms_norm_blk_waves::<1>(device, &kept_blk, &self.model.norm);
            self.model
                .lm_head
                .run_waves_staged::<1>(device, pass0_w, &h_norm)
        } else if lm_waves <= 2 {
            let h_norm = rms_norm_blk_waves::<2>(device, &kept_blk, &self.model.norm);
            self.model
                .lm_head
                .run_waves_staged::<2>(device, pass0_w, &h_norm)
        } else if lm_waves <= 4 {
            let h_norm = rms_norm_blk_waves::<4>(device, &kept_blk, &self.model.norm);
            self.model
                .lm_head
                .run_waves_staged::<4>(device, pass0_w, &h_norm)
        } else {
            let h_norm = rms_norm_blk_waves::<8>(device, &kept_blk, &self.model.norm);
            self.model
                .lm_head
                .run_waves_staged::<8>(device, pass0_w, &h_norm)
        }
    }
}

fn rowmajor_to_blk<R: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, m![R, TalkHidden]>,
) -> HbmTensor<bf16, Chip, Blk<R, TalkHidden>> {
    // SAFETY: `R == Tiles64<R> * Tile64`.
    let x_tiled: HbmTensorView<'_, bf16, Chip, m![{ Tiles64<R> }, Tile64, TalkHidden]> =
        unsafe { input.view().reshape() };
    let mut out: HbmTensor<bf16, Chip, Blk<R, TalkHidden>> = HbmTensor::new();
    #[unroll]
    for tile in 0..RowTiles64::<R>::SIZE {
        let dm: DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNormSlices,
            m![Tile64 % 4, TalkHidden % 64],
        > = x_tiled
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                Tile64,
                TalkHidden
            ]>(tile)
            .to_dm(&mut device.tdma);
        dm.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                TalkHidden / 64,
                Tile64,
                TalkHidden % 64
            ]>(tile),
        );
    }
    out
}

fn rms_norm_blk<R: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk<R, TalkHidden>>,
    weight: &HbmTensor<bf16, Chip, m![TalkHidden]>,
) -> HbmTensor<bf16, Chip, Blk<R, TalkHidden>> {
    let w_dm: DmTensor<bf16, Chip, BlkNormCluster, BlkNormSlices, m![TalkHidden % 64]> =
        weight.to_dm(&mut device.tdma);
    let w_vrf: VrfTensor<f32, Chip, BlkNormCluster, BlkNormSlices, m![TalkHidden % 64]> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![TalkHidden % 64 / 16], m![TalkHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkHidden % 64 / 8], m![TalkHidden % 8]>()
        .to_vrf();
    let mut out: HbmTensor<bf16, Chip, Blk<R, TalkHidden>> = HbmTensor::new();
    #[unroll]
    for tile in 0..RowTiles64::<R>::SIZE {
        let x_dm: DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNormSlices,
            m![Tile64 % 4, TalkHidden % 64],
        > = input
            .view()
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                TalkHidden / 64,
                Tile64,
                TalkHidden % 64
            ]>(tile)
            .to_dm(&mut device.tdma);
        let mean: DmTensor<f32, Chip, BlkNormCluster, BlkNormReduced, m![Tile64 % 4, 1 # 8]> =
            Squares::<BlkNormLanes, TalkHidden, m![Tile64 % 4], m![TalkHidden / 64], ASR_EPSILON>::of(
                &mut device.main,
                x_dm.view(),
            )
            .vector_inter_slice_reduce::<BlkNormReduced, m![Tile64 % 4]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: Every slice of a row holds the same all-reduced row mean square.
        let mean: DmTensor<f32, Chip, BlkNormCluster, BlkNormSlices, m![Tile64 % 4, 1 # 8]> =
            unsafe { mean.reshape() };
        let inv_rms_vrf: VrfTensor<
            f32,
            Chip,
            BlkNormCluster,
            BlkNormSlices,
            m![Tile64 % 4, 1 # 8],
        > = Root::<m![Tile64 % 4], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
        let y_dm: DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNormSlices,
            m![Tile64 % 4, TalkHidden % 64],
        > = Scale::<BlkNormLanes>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf).commit();
        y_dm.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                TalkHidden / 64,
                Tile64,
                TalkHidden % 64
            ]>(tile),
        );
    }
    out
}

#[inline(always)]
fn store_kv_all_aligned_per_block<R: PrefillShape>(
    device: &mut Device,
    k_split_all: DmTensorView<
        '_,
        bf16,
        Chip,
        m![TalkKvHeads / 4],
        m![TalkKvHeads % 4, KvChunk],
        m![{ Tiles64<R> }, Head],
    >,
    v_split_all: DmTensorView<
        '_,
        bf16,
        Chip,
        m![TalkKvHeads / 4],
        m![TalkKvHeads % 4, KvChunk],
        m![{ Tiles64<R> }, Head],
    >,
    kv: &mut AsrKv,
    l: usize,
    base_slot: usize,
    base_chunk: usize,
) {
    let mut write_blk = |b: usize| {
        let kb = k_split_all
            .clone()
            .tile::<m![{ Tiles64<R> }], 1, m![{ Tiles64<R> } = 1 # ({ Tiles64<R> }), Head]>(b);
        let vb = v_split_all
            .clone()
            .tile::<m![{ Tiles64<R> }], 1, m![{ Tiles64<R> } = 1 # ({ Tiles64<R> }), Head]>(b);
        kb.to_hbm_view(
            &mut device.tdma,
            kv.k[l]
                .view_mut()
                .tile::<m![AsrBatch], 1, m![
                    TalkKvHeads,
                    AsrBatch = 1 #{!} 64,
                    MaxAsrKvChunks,
                    KvChunk,
                    Head
                ]>(base_slot)
                .tile::<m![MaxAsrKvChunks], 1, m![
                    TalkKvHeads,
                    AsrBatch = 1 #{!} 64,
                    MaxAsrKvChunks = 1 #{!} 16,
                    KvChunk,
                    Head
                ]>(base_chunk + b),
        );
        vb.to_hbm_view(
            &mut device.tdma,
            kv.v[l]
                .view_mut()
                .tile::<m![AsrBatch], 1, m![
                    TalkKvHeads,
                    AsrBatch = 1 #{!} 64,
                    MaxAsrKvChunks,
                    KvChunk,
                    Head
                ]>(base_slot)
                .tile::<m![MaxAsrKvChunks], 1, m![
                    TalkKvHeads,
                    AsrBatch = 1 #{!} 64,
                    MaxAsrKvChunks = 1 #{!} 16,
                    KvChunk,
                    Head
                ]>(base_chunk + b),
        );
    };
    R::for_each_prefix_tile(&mut write_blk);
    write_blk(R::LAST_TILE);
}

#[inline(always)]
fn store_kv_all_aligned_by_pairs<R: PrefillShape>(
    device: &mut Device,
    k_split_all: DmTensorView<
        '_,
        bf16,
        Chip,
        m![TalkKvHeads / 4],
        m![TalkKvHeads % 4, KvChunk],
        m![{ Tiles64<R> }, Head],
    >,
    v_split_all: DmTensorView<
        '_,
        bf16,
        Chip,
        m![TalkKvHeads / 4],
        m![TalkKvHeads % 4, KvChunk],
        m![{ Tiles64<R> }, Head],
    >,
    kv: &mut AsrKv,
    l: usize,
    base_slot: usize,
    base_chunk: usize,
) {
    if (base_chunk / 2) * 2 == base_chunk {
        type SlPair<R> = m![TalkKvHeads % 4, { Tiles64<R> } = 2, KvChunk / 2];
        for p in 0..R::BLOCKS / 2 {
            let b0 = 2 * p;
            let c128 = base_chunk / 2 + p;
            let k_pair = k_split_all.clone().tile::<m![{ Tiles64<R> }], 2, m![
                { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                Head
            ]>(b0);
            let mut k_contig: DmTensor<
                bf16,
                Chip,
                m![TalkKvHeads / 4],
                SlPair<R>,
                m![KvChunk % 2, Head],
            > = DmTensor::new();
            k_pair.to_dm_view(&mut device.tdma, k_contig.view_mut());
            let k_grp: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![
                    TalkKvHeads,
                    AsrBatch,
                    MaxAsrKvChunks128,
                    { Tiles64<R> } = 2,
                    KvChunk,
                    Head
                ],
            > = unsafe { kv.k[l].view_mut().reshape() };
            k_contig.view().to_hbm_view(
                &mut device.tdma,
                k_grp
                    .tile::<m![AsrBatch], 1, m![
                        TalkKvHeads,
                        AsrBatch = 1 #{!} 64,
                        MaxAsrKvChunks128,
                        { Tiles64<R> } = 2,
                        KvChunk,
                        Head
                    ]>(base_slot)
                    .tile::<m![MaxAsrKvChunks128], 1, m![
                        TalkKvHeads,
                        AsrBatch = 1 #{!} 64,
                        MaxAsrKvChunks128 = 1 #{!} 8,
                        { Tiles64<R> } = 2,
                        KvChunk,
                        Head
                    ]>(c128),
            );
            drop(k_contig);

            let v_pair = v_split_all.clone().tile::<m![{ Tiles64<R> }], 2, m![
                { Tiles64<R> } = 2 # ({ Tiles64<R> }),
                Head
            ]>(b0);
            let mut v_contig: DmTensor<
                bf16,
                Chip,
                m![TalkKvHeads / 4],
                SlPair<R>,
                m![KvChunk % 2, Head],
            > = DmTensor::new();
            v_pair.to_dm_view(&mut device.tdma, v_contig.view_mut());
            let v_grp: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![
                    TalkKvHeads,
                    AsrBatch,
                    MaxAsrKvChunks128,
                    { Tiles64<R> } = 2,
                    KvChunk,
                    Head
                ],
            > = unsafe { kv.v[l].view_mut().reshape() };
            v_contig.view().to_hbm_view(
                &mut device.tdma,
                v_grp
                    .tile::<m![AsrBatch], 1, m![
                        TalkKvHeads,
                        AsrBatch = 1 #{!} 64,
                        MaxAsrKvChunks128,
                        { Tiles64<R> } = 2,
                        KvChunk,
                        Head
                    ]>(base_slot)
                    .tile::<m![MaxAsrKvChunks128], 1, m![
                        TalkKvHeads,
                        AsrBatch = 1 #{!} 64,
                        MaxAsrKvChunks128 = 1 #{!} 8,
                        { Tiles64<R> } = 2,
                        KvChunk,
                        Head
                    ]>(c128),
            );
        }
    } else {
        store_kv_all_aligned_per_block::<R>(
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

fn load_asr_layer(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    idx: usize,
) -> Result<(AsrLayer, LoadedAsrLayerNorms), LoadError> {
    let p = format!("model.language_model.layers.{idx}");
    let in_norm = cx
        .field(
            "input_layernorm",
            &format!("{p}.input_layernorm.weight"),
            |cx| from.host::<bf16, m![TalkHidden], m![TalkHidden]>(cx),
        )?
        .into_vec();
    let q_vec = cx
        .field("q_proj", &format!("{p}.self_attn.q_proj.weight"), |cx| {
            from.host::<bf16, m![TalkQueries, TalkHidden], m![TalkQueries, TalkHidden]>(cx)
        })?
        .into_vec();
    let k_vec = cx
        .field("k_proj", &format!("{p}.self_attn.k_proj.weight"), |cx| {
            from.host::<bf16, m![TalkKvWidth, TalkHidden], m![TalkKvWidth, TalkHidden]>(cx)
        })?
        .into_vec();
    let v_vec = cx
        .field("v_proj", &format!("{p}.self_attn.v_proj.weight"), |cx| {
            from.host::<bf16, m![TalkKvWidth, TalkHidden], m![TalkKvWidth, TalkHidden]>(cx)
        })?
        .into_vec();
    let qkv_proj = AsrDenseOut4In64::<TalkHidden, TalkQkv>::pack(cx, |out, inp| {
        // Cluster-interleaved `[TalkKvHeads / 4, (Q: 1024 | K: 512 | V: 512)]`:
        // Cluster 0 computes Q[0..8], K[0..4], V[0..4] (`KvHeads 0..4`);
        // Cluster 1 computes Q[8..16], K[4..8], V[4..8] (`KvHeads 4..8`),
        // allowing decode to keep Q, K, V 100% in local DM (ZERO HBM write + ZERO 3x HBM reads!).
        let cl = out / 2048;
        let rem = out % 2048;
        if rem < 1024 {
            q_vec[(cl * 1024 + rem) * TalkHidden::SIZE + inp]
        } else if rem < 1536 {
            k_vec[(cl * 512 + (rem - 1024)) * TalkHidden::SIZE + inp]
        } else {
            v_vec[(cl * 512 + (rem - 1536)) * TalkHidden::SIZE + inp]
        }
    })?;

    let q_norm = cx
        .field("q_norm_w", &format!("{p}.self_attn.q_norm.weight"), |cx| {
            from.host::<bf16, m![Head], m![Head]>(cx)
        })?
        .into_vec();
    let k_norm = cx
        .field("k_norm_w", &format!("{p}.self_attn.k_norm.weight"), |cx| {
            from.host::<bf16, m![Head], m![Head]>(cx)
        })?
        .into_vec();

    let o_vec = cx
        .field("o_proj", &format!("{p}.self_attn.o_proj.weight"), |cx| {
            from.host::<bf16, m![TalkHidden, TalkQueries], m![TalkHidden, TalkQueries]>(cx)
        })?
        .into_vec();
    let o_proj = AsrDenseOut4In64::<TalkQueries, TalkHidden>::pack(cx, |out, inp| {
        o_vec[out * TalkQueries::SIZE + inp]
    })?;

    let post_norm = cx
        .field(
            "post_attention_layernorm",
            &format!("{p}.post_attention_layernorm.weight"),
            |cx| from.host::<bf16, m![TalkHidden], m![TalkHidden]>(cx),
        )?
        .into_vec();

    let g_vec = cx
        .field("gate_proj", &format!("{p}.mlp.gate_proj.weight"), |cx| {
            from.host::<bf16, m![TalkInter, TalkHidden], m![TalkInter, TalkHidden]>(cx)
        })?
        .into_vec();
    let u_vec = cx
        .field("up_proj", &format!("{p}.mlp.up_proj.weight"), |cx| {
            from.host::<bf16, m![TalkInter, TalkHidden], m![TalkInter, TalkHidden]>(cx)
        })?
        .into_vec();
    let d_vec = cx
        .field("down_proj", &format!("{p}.mlp.down_proj.weight"), |cx| {
            from.host::<bf16, m![TalkHidden, TalkInter], m![TalkHidden, TalkInter]>(cx)
        })?
        .into_vec();

    let mut gate_up_v = Vec::with_capacity(MlpThirds::SIZE);
    for third in 0..MlpThirds::SIZE {
        let base = third * TalkMlpThird::SIZE;
        gate_up_v.push(AsrSwiGluOut4In64::pack(
            cx,
            |out, inp| g_vec[(base + out) * TalkHidden::SIZE + inp],
            |out, inp| u_vec[(base + out) * TalkHidden::SIZE + inp],
        )?);
    }
    let down_proj = AsrDenseOut4In64::<TalkInter, TalkHidden>::pack(cx, |out, inp| {
        d_vec[out * TalkInter::SIZE + inp]
    })?;

    Ok((
        AsrLayer {
            qkv_proj,
            o_proj,
            gate_up: gate_up_v
                .try_into()
                .unwrap_or_else(|_| unreachable!("exactly 3 MLP thirds")),
            down_proj,
        },
        LoadedAsrLayerNorms {
            in_norm,
            post_norm,
            q_norm,
            k_norm,
        },
    ))
}

// ============================================================================
// Wave-Sliced 8-PE Decode Primitives (`w in {1, 2, 4, 8}` waves of 8 rows)
// ============================================================================

/// 256-slice wave-sliced RmsNorm over `Blk<AsrBatch, TalkHidden>` (`w in {1, 2, 4, 8}` waves):
/// - `w = 1` (`8` rows): `2` clusters x `4` row-groups x `32` feature slices (`1` row/slice)
/// - `w = 2` (`16` rows): `2` clusters x `8` row-groups x `32` feature slices (`1` row/slice)
/// - `w = 4` (`32` rows): `2` clusters x `8` row-groups x `32` feature slices (`2` rows/slice)
/// - `w = 8` (`64` rows): `2` clusters x `8` row-groups x `32` feature slices (`4` rows/slice)
fn rms_norm_blk_waves<const WAVES: usize>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk<AsrBatch, TalkHidden>>,
    weight: &HbmTensor<bf16, Chip, m![TalkHidden]>,
) -> HbmTensor<bf16, Chip, Blk<AsrBatch, TalkHidden>> {
    if const { WAVES > 4 } {
        return rms_norm_blk(device, input, weight);
    }
    let x_w: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![TalkHidden / 64, AsrWaves8, AsrWave8, TalkHidden % 64],
    > = unsafe { input.view().reshape() };
    let mut out_w: HbmTensor<
        bf16,
        Chip,
        m![TalkHidden / 64, AsrWaves8, AsrWave8, TalkHidden % 64],
    > = HbmTensor::new();

    macro_rules! run_blk_norm {
        ($w:literal, $cl:ty, $sl:ty, $red:ty, $rows:ty, [$($r:tt)*]) => {{
            type L = Lanes<
                m![$($r)* TalkHidden % 64 / 8],
                m![TalkHidden % 8],
                m![$($r)* TalkHidden % 64 / 4],
                m![TalkHidden % 4],
                m![$($r)* TalkHidden % 64 / 16],
                m![TalkHidden % 16],
            >;
            let w_dm: DmTensor<bf16, Chip, $cl, $sl, m![TalkHidden % 64]> =
                weight.to_dm(&mut device.tdma);
            let w_vrf: VrfTensor<f32, Chip, $cl, $sl, m![TalkHidden % 64]> = device
                .sub
                .begin(w_dm.view())
                .fetch::<m![TalkHidden % 64 / 16], m![TalkHidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![TalkHidden % 64 / 8], m![TalkHidden % 8]>()
                .to_vrf();
            let x_dm: DmTensor<bf16, Chip, $cl, $sl, m![$($r)* TalkHidden % 64]> = x_w
                .tile::<m![AsrWaves8], $w, m![
                    TalkHidden / 64,
                    AsrWaves8 = $w # 8,
                    AsrWave8,
                    TalkHidden % 64
                ]>(0)
                .to_dm(&mut device.tdma);
            let mean: DmTensor<f32, Chip, $cl, $red, m![$($r)* 1 # 8]> =
                Squares::<L, TalkHidden, $rows, m![TalkHidden / 64], ASR_EPSILON>::of(
                    &mut device.main,
                    x_dm.view(),
                )
                .vector_inter_slice_reduce::<$red, $rows>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let mean: DmTensor<f32, Chip, $cl, $sl, m![$($r)* 1 # 8]> = unsafe { mean.reshape() };
            let inv_rms_vrf: VrfTensor<f32, Chip, $cl, $sl, m![$($r)* 1 # 8]> =
                Root::<$rows, m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
            let y_dm: DmTensor<bf16, Chip, $cl, $sl, m![$($r)* TalkHidden % 64]> =
                Scale::<L>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf).commit();
            y_dm.view().to_hbm_view(
                &mut device.tdma,
                out_w.view_mut().tile::<m![AsrWaves8], $w, m![
                    TalkHidden / 64,
                    AsrWaves8 = $w #{!} 8,
                    AsrWave8,
                    TalkHidden % 64
                ]>(0),
            );
        }};
    }

    if const { WAVES <= 1 } {
        run_blk_norm!(
            1,
            m![AsrWave8 / 4],
            m![[AsrWave8 % 4, TalkHidden / 64] # 256],
            m![[AsrWave8 % 4, NormGroups32Asr] # 256],
            m![1],
            []
        );
    } else if const { WAVES <= 2 } {
        run_blk_norm!(
            2,
            m![AsrWaves8 = 2],
            m![[AsrWave8, TalkHidden / 64] # 256],
            m![[AsrWave8, NormGroups32Asr] # 256],
            m![1],
            []
        );
    } else {
        run_blk_norm!(
            4,
            m![AsrWaves8 = 4 / 2],
            m![[AsrWaves8 = 4 % 2, AsrWave8 / 2, TalkHidden / 64] # 256],
            m![[AsrWaves8 = 4 % 2, AsrWave8 / 2, NormGroups32Asr] # 256],
            m![AsrWave8 % 2],
            [AsrWave8 % 2,]
        );
    }
    unsafe { out_w.reshape() }
}

/// Zero-switch `Sl = [8, 32]` wave-sliced QKV projection (`W`-in-DM / `X`-in-TRF) over `BlkW<W, F>`.
///
/// Uses `contract_packet::<m![1]>()` for `WAVES in {1, 2}` and 8x-systolic
/// `contract_packet::<m![TalkQkv % 8]>()` for `WAVES in {4, 8}`, spreading `AsrWaves8` onto the
/// slice axis so every active slice writes a single contiguous `1024 B` HBM burst.
fn qkv_run_staged_waves<W: AxisName, const WAVES: usize, N>(
    _qkv: &AsrDenseOut4In64<TalkHidden, TalkQkv>,
    device: &mut Device,
    w_dm: AsrQkvWeightDm,
    input: &HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    norm_w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        Sl464Cl<TalkQkv>,
        Sl464Sl<TalkQkv>,
        m![TalkLayers = 1 # 28, TalkHidden % 32],
    >,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (
    DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![TalkGroups, Head]>,
    DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    N,
) {
    type Cl = Sl464Cl<TalkQkv>;
    type Sl = Sl464Sl<TalkQkv>;

    let mut q_w: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlicesW,
        m![TalkGroups, TwoHalves, HalfHead],
    > = DmTensor::new();
    let mut k_w: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoHalves, HalfHead]> =
        DmTensor::new();
    let mut v_w: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoHalves, HalfHead]> =
        DmTensor::new();

    macro_rules! extract_qkv_dm_sub {
        ($w:literal, $out_dm:expr) => {{
            let out_q: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                m![QkvHalves, TalkKvHeads % 4, TalkGroups, TwoHalves, 1 # (8 / $w), AsrWaves8 = $w],
                m![AsrWave8, HalfHead],
            > = unsafe { $out_dm.view().reshape() };
            out_q
                .slice_tile::<
                    m![QkvHalves],
                    1,
                    m![QkvHalves = 1 # 2, TalkKvHeads % 4, TalkGroups, TwoHalves, 1 # (8 / $w), AsrWaves8 = $w],
                >(0)
                .to_dm_view(
                    &mut device.tdma,
                    q_w.view_mut().slice_tile::<
                        m![AsrWaves8],
                        $w,
                        m![TalkKvHeads % 4, AsrWaves8 = $w #{!} 8, AsrWave8],
                    >(0),
                );
            let out_kv: DmTensorView<
                '_,
                bf16,
                Chip,
                AttnCluster,
                m![QkvQuarters, TalkKvHeads % 4, TwoHalves, 1 # (8 / $w), AsrWaves8 = $w],
                m![AsrWave8, HalfHead],
            > = unsafe { $out_dm.view().reshape() };
            out_kv
                .clone()
                .slice_tile::<
                    m![QkvQuarters],
                    1,
                    m![QkvQuarters = 1 # 4, TalkKvHeads % 4, TwoHalves, 1 # (8 / $w), AsrWaves8 = $w],
                >(2)
                .to_dm_view(
                    &mut device.tdma,
                    k_w.view_mut().slice_tile::<
                        m![AsrWaves8],
                        $w,
                        m![TalkKvHeads % 4, AsrWaves8 = $w #{!} 8, AsrWave8],
                    >(0),
                );
            out_kv
                .slice_tile::<
                    m![QkvQuarters],
                    1,
                    m![QkvQuarters = 1 # 4, TalkKvHeads % 4, TwoHalves, 1 # (8 / $w), AsrWaves8 = $w],
                >(3)
                .to_dm_view(
                    &mut device.tdma,
                    v_w.view_mut().slice_tile::<
                        m![AsrWaves8],
                        $w,
                        m![TalkKvHeads % 4, AsrWaves8 = $w #{!} 8, AsrWave8],
                    >(0),
                );
            drop($out_dm);
        }};
    }

    macro_rules! run_qkv_p1 {
        ($w:literal, $kept:ty, [$($wv:tt)*], [$($wvc:tt)*]) => {{
            type Kept = $kept;
            let x_v: HbmTensorView<'_, bf16, Chip, m![TalkHidden / 32, $($wv)* AsrWave8, TalkHidden % 32]> =
                unsafe { input.view().reshape() };
            let x_dm: DmTensor<bf16, Chip, Cl, Sl, m![$($wv)* AsrWave8, TalkHidden % 32]> =
                x_v.to_dm(&mut device.tdma);
            let next = prefetch(device);
            let y_dm = rms_norm_sl464_dm::<TalkQkv, m![$($wv)* AsrWave8], _>(device, x_dm.view(), norm_w_dm);
            drop(x_dm);
            let x_trf: TrfTensor<bf16, Chip, Cl, Sl, m![AsrWave8], m![TalkHidden % 32 / 16, $($wv)* TalkHidden % 16 # 16]> =
                device
                    .sub
                    .begin(y_dm.view())
                    .fetch::<m![AsrWave8, TalkHidden % 32 / 16 $($wvc)*], m![TalkHidden % 16]>()
                    .collect::<m![AsrWave8, TalkHidden % 32 / 16 $($wvc)*], m![TalkHidden % 16 # 16]>()
                    .to_trf();
            drop(y_dm);
            let out_dm: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkQkv % 64]> = device
                .main
                .begin(w_dm.view())
                .fetch::<m![TalkQkv % 512 / 64, TalkQkv % 64, TalkHidden % 32 / 16], m![TalkHidden % 16]>()
                .collect::<m![TalkQkv % 512 / 64, TalkQkv % 64, TalkHidden % 32 / 16], m![TalkHidden % 16 # 16]>()
                .contract_outer::<m![TalkQkv % 512 / 64, TalkQkv % 64, TalkHidden % 32 / 16 $($wvc)*], m![TalkHidden % 16 # 16], _, _, _>(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![TalkQkv % 512 / 64, TalkQkv % 64 $($wvc)*]>()
                .contract_lane::<m![TalkQkv % 512 / 64, TalkQkv % 64 $($wvc)*], m![AsrWave8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Kept, m![TalkQkv % 64]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .cast::<bf16, m![AsrWave8 # 16]>()
                .transpose::<m![TalkQkv % 64 / 4, AsrWave8], m![TalkQkv % 4 # 16]>()
                .commit_trim::<m![TalkQkv % 4]>()
                .commit();
            drop(w_dm);
            extract_qkv_dm_sub!($w, out_dm);
            next
        }};
    }

    macro_rules! run_qkv_p8 {
        ($kept:ty, [$($w_ax:tt)*], [$($w_outer:tt)*], [$($w_fetch:tt)*], [$($w_inner:tt)*], $w_mode:tt) => {{
            type Kept = $kept;
            let x_v: HbmTensorView<'_, bf16, Chip, m![TalkHidden / 32, $($w_ax)*, AsrWave8, TalkHidden % 32]> =
                unsafe { input.view().reshape() };
            let x_dm: DmTensor<bf16, Chip, Cl, Sl, m![$($w_ax)*, AsrWave8, TalkHidden % 32]> =
                x_v.to_dm(&mut device.tdma);
            let next = prefetch(device);
            let y_dm = rms_norm_sl464_dm::<TalkQkv, m![$($w_ax)*, AsrWave8], _>(device, x_dm.view(), norm_w_dm);
            drop(x_dm);
            let x_trf: TrfTensor<bf16, Chip, Cl, Sl, m![AsrWave8], m![TalkHidden % 32 / 4, $($w_outer)*, TalkHidden % 4]> =
                device
                    .sub
                    .begin(y_dm.view())
                    .fetch::<m![AsrWave8, TalkHidden % 32 / 4 $($w_fetch)*], m![$($w_inner)*, TalkHidden % 4]>()
                    .collect::<m![AsrWave8, TalkHidden % 32 / 4 $($w_fetch)*], m![$($w_inner)*, TalkHidden % 4]>()
                    .to_trf();
            drop(y_dm);
            let out_dm: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkQkv % 64]> = device
                .main
                .begin(w_dm.view())
                .fetch::<m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, TalkHidden % 32 / 4], m![TalkQkv % 8, TalkHidden % 4]>()
                .collect::<m![(TalkQkv % 512 / 64, TalkQkv % 64 / 8, TalkHidden % 32 / 4), TalkQkv % 8 / 4], m![TalkQkv % 4, TalkHidden % 4]>()
                .contract_outer::<m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, TalkHidden % 32 / 4, $($w_outer)*], m![TalkQkv % 8, TalkHidden % 4], _, _, _>(&x_trf)
                .contract_packet::<m![TalkQkv % 8]>()
                .contract_time::<m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, $($w_outer)*]>()
                .contract_lane::<m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, $($w_outer)*, TalkQkv % 8], m![AsrWave8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Kept, m![TalkQkv % 64 / 8, TalkQkv % 8]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .cast::<bf16, m![AsrWave8 # 16]>()
                .transpose::<m![TalkQkv % 64 / 4, AsrWave8], m![TalkQkv % 4 # 16]>()
                .commit_trim::<m![TalkQkv % 4]>()
                .commit();
            drop(w_dm);
            run_qkv_p8!(@extract $w_mode, out_dm);
            next
        }};
        (@extract 4, $out_dm:expr) => { extract_qkv_dm_sub!(4, $out_dm); };
        (@extract 8, $out_dm:expr) => {{
            let out_q: DmTensorView<'_, bf16, Chip, AttnCluster, m![QkvHalves, TalkKvHeads % 4, TalkGroups, TwoHalves, AsrWaves8], m![AsrWave8, HalfHead]> =
                unsafe { $out_dm.view().reshape() };
            out_q
                .slice_tile::<m![QkvHalves], 1, m![QkvHalves = 1 # 2, TalkKvHeads % 4, TalkGroups, TwoHalves, AsrWaves8]>(0)
                .to_dm_view(&mut device.tdma, q_w.view_mut());
            let out_kv: DmTensorView<'_, bf16, Chip, AttnCluster, m![QkvQuarters, TalkKvHeads % 4, TwoHalves, AsrWaves8], m![AsrWave8, HalfHead]> =
                unsafe { $out_dm.view().reshape() };
            out_kv
                .clone()
                .slice_tile::<m![QkvQuarters], 1, m![QkvQuarters = 1 # 4, TalkKvHeads % 4, TwoHalves, AsrWaves8]>(2)
                .to_dm_view(&mut device.tdma, k_w.view_mut());
            out_kv
                .slice_tile::<m![QkvQuarters], 1, m![QkvQuarters = 1 # 4, TalkKvHeads % 4, TwoHalves, AsrWaves8]>(3)
                .to_dm_view(&mut device.tdma, v_w.view_mut());
            drop($out_dm);
        }};
    }

    let next = if const { WAVES <= 1 } {
        run_qkv_p1!(1, m![TalkQkv % ({ HalfOf<TalkQkv> }) / 64, 1 # 8], [], [])
    } else if const { WAVES <= 2 } {
        run_qkv_p1!(2, m![TalkQkv % ({ HalfOf<TalkQkv> }) / 64, 1 # 4, AsrWaves8 = 2], [AsrWaves8 = 2,], [, AsrWaves8 = 2])
    } else if const { WAVES <= 4 } {
        run_qkv_p8!(
            m![TalkQkv % ({ HalfOf<TalkQkv> }) / 64, 1 # 2, AsrWaves8 = 4],
            [AsrWaves8 = 4],
            [AsrWaves8 = 4],
            [],
            [AsrWaves8 = 4],
            4
        )
    } else {
        run_qkv_p8!(m![TalkQkv % ({ HalfOf<TalkQkv> }) / 64, AsrWaves8 / 4, AsrWaves8 % 4], [AsrWaves8], [AsrWaves8 / 4, AsrWaves8 % 4], [, AsrWaves8 / 4], [AsrWaves8 % 4], 8)
    };

    (
        unsafe { q_w.reshape() },
        unsafe { k_w.reshape() },
        unsafe { v_w.reshape() },
        next,
    )
}

fn load_decode_res_dm_waves<W: DecodeWaveLayout, const WAVES: usize>(
    device: &mut Device,
    h: &HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
) -> DecodeResDm<W> {
    type Cl = m![TalkHidden / ({ HalfOf<TalkHidden> })];
    if const { WAVES <= 1 } {
        type Kept = m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 8];
        let v: HbmTensorView<'_, bf16, Chip, m![TalkHidden / 32, AsrWave8, TalkHidden % 32]> =
            unsafe { h.view().reshape() };
        let dm: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> =
            v.to_dm(&mut device.tdma);
        unsafe { dm.reshape() }
    } else if const { WAVES <= 2 } {
        type Kept = m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 4, AsrWaves8 = 2];
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![TalkHidden / 32, AsrWaves8 = 2, AsrWave8, TalkHidden % 32],
        > = unsafe { h.view().reshape() };
        let dm: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> =
            v.to_dm(&mut device.tdma);
        unsafe { dm.reshape() }
    } else if const { WAVES <= 4 } {
        type Kept = m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 2, AsrWaves8 = 4];
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![TalkHidden / 32, AsrWaves8 = 4, AsrWave8, TalkHidden % 32],
        > = unsafe { h.view().reshape() };
        let dm: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> =
            v.to_dm(&mut device.tdma);
        unsafe { dm.reshape() }
    } else {
        type Kept = m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, AsrWaves8 / 4, AsrWaves8 % 4];
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![TalkHidden / 32, AsrWaves8, AsrWave8, TalkHidden % 32],
        > = unsafe { h.view().reshape() };
        let dm: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> =
            v.to_dm(&mut device.tdma);
        unsafe { dm.reshape() }
    }
}

#[inline(always)]
fn add_residual_wave8_dm<S: M>(
    device: &mut Device,
    sum_dm: &DmTensor<
        f32,
        Chip,
        m![TalkHidden / ({ HalfOf<TalkHidden> })],
        S,
        m![AsrWave8, TalkHidden % 32],
    >,
    res_dm: &DmTensor<
        bf16,
        Chip,
        m![TalkHidden / ({ HalfOf<TalkHidden> })],
        S,
        m![AsrWave8, TalkHidden % 32],
    >,
) -> DmTensor<bf16, Chip, m![TalkHidden / ({ HalfOf<TalkHidden> })], S, m![AsrWave8, TalkHidden % 32]>
{
    let res_vrf: VrfTensor<
        f32,
        Chip,
        m![TalkHidden / ({ HalfOf<TalkHidden> })],
        S,
        m![AsrWave8, TalkHidden % 32],
    > = device
        .sub
        .begin(res_dm.view())
        .fetch::<m![AsrWave8, TalkHidden % 32 / 16], m![TalkHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![AsrWave8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
        .to_vrf();
    device
        .main
        .begin(sum_dm.view())
        .fetch::<m![AsrWave8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
        .collect::<m![AsrWave8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![AsrWave8, TalkHidden % 32 / 4], m![TalkHidden % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &res_vrf)
        .vector_widen_concat::<m![AsrWave8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
        .vector_final()
        .cast::<bf16, m![TalkHidden % 8 # 16]>()
        .commit_trim::<m![TalkHidden % 8]>()
        .commit()
}

/// Zero-switch `Sl = [4, 64]` wave-sliced residual projection (`o_proj` / `down_proj`) with
/// DM-resident `BlkW32` residual add (eliminating all 56 per-step `res_v.to_dm` HBM reads!).
fn residual_out4in64_waves<In: AxisName, W: DecodeWaveLayout, const WAVES: usize, N>(
    _proj: &AsrDenseOut4In64<In, TalkHidden>,
    device: &mut Device,
    w_dm: AsrDenseOut4In64WeightDm<In, TalkHidden>,
    input: &HbmTensor<bf16, Chip, BlkW32<W, In>>,
    res_dm: DecodeResDm<W>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (
    HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    DecodeResDm<W>,
    N,
) {
    type Cl = m![TalkHidden / ({ HalfOf<TalkHidden> })];
    type Sl<In> = m![
        TalkHidden % ({ HalfOf<TalkHidden> }) / ({ EighthOf<TalkHidden> }),
        In / ({ SixtyFourthOf<In> })
    ];

    let mut out_w: HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>> = HbmTensor::new();

    macro_rules! run_res_p1 {
        ($kept:ty, [$($wv:tt)*], [$($wvc:tt)*]) => {{
            type Kept = $kept;
            let x_v: HbmTensorView<'_, bf16, Chip, m![In / 32, $($wv)* AsrWave8, In % 32]> =
                unsafe { input.view().reshape() };
            let x_dm: DmTensor<bf16, Chip, Cl, Sl<In>, m![In % ({ SixtyFourthOf<In> }) / 32, $($wv)* AsrWave8, In % 32]> =
                x_v.to_dm(&mut device.tdma);
            let next = prefetch(device);
            let res_dm_c: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> =
                unsafe { res_dm.reshape() };
            let x_trf: TrfTensor<bf16, Chip, Cl, Sl<In>, m![AsrWave8], m![In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16, $($wv)* In % 16 # 16]> =
                device
                    .sub
                    .begin(x_dm.view())
                    .fetch::<m![AsrWave8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16 $($wvc)*], m![In % 16]>()
                    .collect::<m![AsrWave8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16 $($wvc)*], m![In % 16 # 16]>()
                    .to_trf();
            drop(x_dm);
            let sum_dm: DmTensor<f32, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> = device
                .main
                .begin(w_dm.view())
                .fetch::<m![TalkHidden % 256 / 32, TalkHidden % 32, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16], m![In % 16]>()
                .collect::<m![TalkHidden % 256 / 32, TalkHidden % 32, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16], m![In % 16 # 16]>()
                .contract_outer::<m![TalkHidden % 256 / 32, TalkHidden % 32, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 16 $($wvc)*], m![In % 16 # 16], _, _, _>(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![TalkHidden % 256 / 32, TalkHidden % 32 $($wvc)*]>()
                .contract_lane::<m![TalkHidden % 256 / 32, TalkHidden % 32 $($wvc)*], m![AsrWave8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Kept, m![TalkHidden % 32]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .transpose::<m![TalkHidden % 32 / 2, AsrWave8], m![TalkHidden % 2 # 8]>()
                .commit_trim::<m![TalkHidden % 2]>()
                .commit();
            drop(w_dm);
            drop(x_trf);
            let out_dm = add_residual_wave8_dm(device, &sum_dm, &res_dm_c);
            drop(sum_dm);
            drop(res_dm_c);
            let out_v: HbmTensorViewMut<'_, bf16, Chip, m![TalkHidden / 32, $($wv)* AsrWave8, TalkHidden % 32]> =
                unsafe { out_w.view_mut().reshape() };
            out_dm.view().to_hbm_view(&mut device.tdma, out_v);
            (unsafe { out_dm.reshape() }, next)
        }};
    }

    macro_rules! run_res_p8 {
        ($kept:ty, [$($w_ax:tt)*], [$($w_outer:tt)*], [$($w_fetch:tt)*], [$($w_inner:tt)*]) => {{
            type Kept = $kept;
            let x_v: HbmTensorView<'_, bf16, Chip, m![In / 32, $($w_ax)*, AsrWave8, In % 32]> =
                unsafe { input.view().reshape() };
            let x_dm: DmTensor<bf16, Chip, Cl, Sl<In>, m![In % ({ SixtyFourthOf<In> }) / 32, $($w_ax)*, AsrWave8, In % 32]> =
                x_v.to_dm(&mut device.tdma);
            let next = prefetch(device);
            let res_dm_c: DmTensor<bf16, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> =
                unsafe { res_dm.reshape() };
            let x_trf: TrfTensor<bf16, Chip, Cl, Sl<In>, m![AsrWave8], m![In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4, $($w_outer)*, In % 4]> =
                device
                    .sub
                    .begin(x_dm.view())
                    .fetch::<m![AsrWave8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4 $($w_fetch)*], m![$($w_inner)*, In % 4]>()
                    .collect::<m![AsrWave8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4 $($w_fetch)*], m![$($w_inner)*, In % 4]>()
                    .to_trf();
            drop(x_dm);
            let sum_dm: DmTensor<f32, Chip, Cl, Kept, m![AsrWave8, TalkHidden % 32]> = device
                .main
                .begin(w_dm.view())
                .fetch::<m![TalkHidden % 256 / 32, TalkHidden % 32 / 8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4], m![TalkHidden % 8, In % 4]>()
                .collect::<m![(TalkHidden % 256 / 32, TalkHidden % 32 / 8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4), TalkHidden % 8 / 4], m![TalkHidden % 4, In % 4]>()
                .contract_outer::<m![TalkHidden % 256 / 32, TalkHidden % 32 / 8, In % ({ SixtyFourthOf<In> }) / 32, In % 32 / 4, $($w_outer)*], m![TalkHidden % 8, In % 4], _, _, _>(&x_trf)
                .contract_packet::<m![TalkHidden % 8]>()
                .contract_time::<m![TalkHidden % 256 / 32, TalkHidden % 32 / 8, $($w_outer)*]>()
                .contract_lane::<m![TalkHidden % 256 / 32, TalkHidden % 32 / 8, $($w_outer)*, TalkHidden % 8], m![AsrWave8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<Kept, m![TalkHidden % 32 / 8, TalkHidden % 8]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .transpose::<m![TalkHidden % 32 / 2, AsrWave8], m![TalkHidden % 2 # 8]>()
                .commit_trim::<m![TalkHidden % 2]>()
                .commit();
            drop(w_dm);
            drop(x_trf);
            let out_dm = add_residual_wave8_dm(device, &sum_dm, &res_dm_c);
            drop(sum_dm);
            drop(res_dm_c);
            let out_v: HbmTensorViewMut<'_, bf16, Chip, m![TalkHidden / 32, $($w_ax)*, AsrWave8, TalkHidden % 32]> =
                unsafe { out_w.view_mut().reshape() };
            out_dm.view().to_hbm_view(&mut device.tdma, out_v);
            (unsafe { out_dm.reshape() }, next)
        }};
    }

    let (next_res_dm, next) = if const { WAVES <= 1 } {
        run_res_p1!(
            m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 8],
            [],
            []
        )
    } else if const { WAVES <= 2 } {
        run_res_p1!(m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 4, AsrWaves8 = 2], [AsrWaves8 = 2,], [, AsrWaves8 = 2])
    } else if const { WAVES <= 4 } {
        run_res_p8!(
            m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, 1 # 2, AsrWaves8 = 4],
            [AsrWaves8 = 4],
            [AsrWaves8 = 4],
            [],
            [AsrWaves8 = 4]
        )
    } else {
        run_res_p8!(m![TalkHidden % ({ HalfOf<TalkHidden> }) / 32, AsrWaves8 / 4, AsrWaves8 % 4], [AsrWaves8], [AsrWaves8 / 4, AsrWaves8 % 4], [, AsrWaves8 / 4], [AsrWaves8 % 4])
    };
    (out_w, next_res_dm, next)
}

/// 512-slice RMSNorm over ALL `R` rows (`Blk32<R, TalkHidden>` -> `Blk32<R, TalkHidden>`):
/// 2x smaller per-slice feature vector (`32` bf16), `512 B` contiguous HBM bursts, `<= 32` VRF
/// vectors per pass (`1` pass for `R <= 256`, `2` half-passes for `R in {384, 512}`).
#[inline(always)]
fn rms_norm_prefill_blk32_hoisted<R: PrefillShape, Out: AxisName>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        Sl464Cl<Out>,
        Sl464Sl<Out>,
        m![TalkLayers = 1 # 28, TalkHidden % 32],
    >,
) -> HbmTensor<bf16, Chip, Blk32<R, TalkHidden>> {
    let w_blk: DmTensorView<
        '_,
        bf16,
        Chip,
        BlkNormCluster,
        BlkNorm32Slices,
        m![TalkLayers = 1 # 28, TalkHidden % 32],
    > = unsafe { w_dm.clone().reshape() };
    let w_vrf: VrfTensor<f32, Chip, BlkNormCluster, BlkNorm32Slices, m![TalkHidden % 32]> = device
        .sub
        .begin(w_blk)
        .fetch::<m![TalkHidden % 32 / 16], m![TalkHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkHidden % 32 / 8], m![TalkHidden % 8]>()
        .to_vrf();

    macro_rules! norm_blk32_dm {
        ([$($sub:tt)*], $x_dm:expr) => {{
            let mean: DmTensor<f32, Chip, BlkNormCluster, AsrBlkNorm32Red, m![$($sub)*, Tile64 % 8, 1 # 8]> =
                Squares::<
                    Lanes<
                        m![$($sub)*, Tile64 % 8, TalkHidden % 32 / 8],
                        m![TalkHidden % 8],
                        m![$($sub)*, Tile64 % 8, TalkHidden % 32 / 4],
                        m![TalkHidden % 4],
                        m![$($sub)*, Tile64 % 8, TalkHidden % 32 / 16],
                        m![TalkHidden % 16],
                    >,
                    TalkHidden,
                    m![$($sub)*, Tile64 % 8],
                    m![TalkHidden / 32],
                    ASR_EPSILON,
                >::of(&mut device.main, $x_dm.view())
                .vector_inter_slice_reduce::<AsrBlkNorm32Red, m![$($sub)*, Tile64 % 8]>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let mean: DmTensor<f32, Chip, BlkNormCluster, BlkNorm32Slices, m![$($sub)*, Tile64 % 8, 1 # 8]> =
                unsafe { mean.reshape() };
            let inv_rms: VrfTensor<f32, Chip, BlkNormCluster, BlkNorm32Slices, m![$($sub)*, Tile64 % 8, 1 # 8]> =
                Root::<m![$($sub)*, Tile64 % 8], m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
            let y_dm: DmTensor<bf16, Chip, BlkNormCluster, BlkNorm32Slices, m![$($sub)*, Tile64 % 8, TalkHidden % 32]> =
                Scale::<
                    Lanes<
                        m![$($sub)*, Tile64 % 8, TalkHidden % 32 / 8],
                        m![TalkHidden % 8],
                        m![$($sub)*, Tile64 % 8, TalkHidden % 32 / 4],
                        m![TalkHidden % 4],
                        m![$($sub)*, Tile64 % 8, TalkHidden % 32 / 16],
                        m![TalkHidden % 16],
                    >,
                >::of(&mut device.main, $x_dm.view(), &inv_rms, &w_vrf)
                .commit();
            y_dm
        }};
    }

    macro_rules! norm_two_halves {
        ($sub:ty) => {{
            let in_2h: HbmTensorView<'_, bf16, Chip, m![TwoHalves, $sub, TalkHidden / 32, Tile64, TalkHidden % 32]> =
                unsafe { input.view().reshape() };
            let mut out_2h: HbmTensor<bf16, Chip, m![TwoHalves, $sub, TalkHidden / 32, Tile64, TalkHidden % 32]> =
                HbmTensor::new();
            let load_h = |dev: &mut Device, idx: usize| -> DmTensor<bf16, Chip, BlkNormCluster, BlkNorm32Slices, m![$sub, Tile64 % 8, TalkHidden % 32]> {
                in_2h
                    .tile::<m![TwoHalves], 1, m![TwoHalves = 1 # 2, $sub, TalkHidden / 32, Tile64, TalkHidden % 32]>(idx)
                    .to_dm(&mut dev.tdma)
            };
            let x_dm0 = load_h(device, 0);
            let x_dm1 = load_h(device, 1);
            let y_dm0 = norm_blk32_dm!([$sub], x_dm0);
            drop(x_dm0);
            y_dm0.view().to_hbm_view(
                &mut device.tdma,
                out_2h.view_mut().tile::<m![TwoHalves], 1, m![TwoHalves = 1 #{!} 2, $sub, TalkHidden / 32, Tile64, TalkHidden % 32]>(0),
            );
            let y_dm1 = norm_blk32_dm!([$sub], x_dm1);
            drop(x_dm1);
            drop(y_dm0);
            y_dm1.view().to_hbm_view(
                &mut device.tdma,
                out_2h.view_mut().tile::<m![TwoHalves], 1, m![TwoHalves = 1 #{!} 2, $sub, TalkHidden / 32, Tile64, TalkHidden % 32]>(1),
            );
            unsafe { out_2h.reshape() }
        }};
    }

    if const { R::BLOCKS <= 4 } {
        let x_dm: DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNorm32Slices,
            m![{ Tiles64<R> }, Tile64 % 8, TalkHidden % 32],
        > = input.to_dm(&mut device.tdma);
        norm_blk32_dm!([{ Tiles64<R> }], x_dm).to_hbm(&mut device.tdma)
    } else if const { R::BLOCKS == 6 } {
        norm_two_halves!(MlpThirds)
    } else if const { R::BLOCKS == 8 } {
        norm_two_halves!(AttnG4)
    } else if const { R::BLOCKS == 10 } {
        norm_two_halves!(FiveBlocks)
    } else {
        let in_3t: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![MlpThirds, AttnG4, TalkHidden / 32, Tile64, TalkHidden % 32],
        > = unsafe { input.view().reshape() };
        let mut out_3t: HbmTensor<
            bf16,
            Chip,
            m![MlpThirds, AttnG4, TalkHidden / 32, Tile64, TalkHidden % 32],
        > = HbmTensor::new();
        let load_t = |dev: &mut Device,
                      t: usize|
         -> DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNorm32Slices,
            m![AttnG4, Tile64 % 8, TalkHidden % 32],
        > {
            in_3t
                .tile::<m![MlpThirds], 1, m![MlpThirds = 1 # 3, AttnG4, TalkHidden / 32, Tile64, TalkHidden % 32]>(t)
                .to_dm(&mut dev.tdma)
        };
        let store_t = |dev: &mut Device,
                       y: &DmTensor<
            bf16,
            Chip,
            BlkNormCluster,
            BlkNorm32Slices,
            m![AttnG4, Tile64 % 8, TalkHidden % 32],
        >,
                       out: &mut HbmTensor<
            bf16,
            Chip,
            m![MlpThirds, AttnG4, TalkHidden / 32, Tile64, TalkHidden % 32],
        >,
                       t: usize| {
            y.view().to_hbm_view(
                &mut dev.tdma,
                out.view_mut().tile::<m![MlpThirds], 1, m![MlpThirds = 1 #{!} 3, AttnG4, TalkHidden / 32, Tile64, TalkHidden % 32]>(t),
            );
        };
        let x0 = load_t(device, 0);
        let x1 = load_t(device, 1);
        let y0 = norm_blk32_dm!([AttnG4], x0);
        drop(x0);
        store_t(device, &y0, &mut out_3t, 0);
        let x2 = load_t(device, 2);
        let y1 = norm_blk32_dm!([AttnG4], x1);
        drop(x1);
        drop(y0);
        store_t(device, &y1, &mut out_3t, 1);
        let y2 = norm_blk32_dm!([AttnG4], x2);
        drop(x2);
        drop(y1);
        store_t(device, &y2, &mut out_3t, 2);
        unsafe { out_3t.reshape() }
    }
}

/// Fused in-DM RMSNorm directly on `Sl = [4, 64]` (`[Out % Half / Eighth, TalkHidden / 32]`),
/// halving per-slice feature elements (`32` bf16) and eliminating all HBM roundtrips across
/// decode (`WAVES = 1..8`) and `R = 64` prefill.
#[inline(always)]
fn rms_norm_sl464_dm<Out: AxisName, Rows: M, E: M>(
    device: &mut Device,
    x_dm: DmTensorView<'_, bf16, Chip, Sl464Cl<Out>, Sl464Sl<Out>, E>,
    w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        Sl464Cl<Out>,
        Sl464Sl<Out>,
        m![TalkLayers = 1 # 28, TalkHidden % 32],
    >,
) -> DmTensor<bf16, Chip, Sl464Cl<Out>, Sl464Sl<Out>, E> {
    type L<Rows> = Lanes<
        m![{ Rows }, TalkHidden % 32 / 8],
        m![TalkHidden % 8],
        m![{ Rows }, TalkHidden % 32 / 4],
        m![TalkHidden % 4],
        m![{ Rows }, TalkHidden % 32 / 16],
        m![TalkHidden % 16],
    >;
    let w_vrf: VrfTensor<f32, Chip, Sl464Cl<Out>, Sl464Sl<Out>, m![TalkHidden % 32]> = device
        .sub
        .begin(w_dm.clone())
        .fetch::<m![TalkHidden % 32 / 16], m![TalkHidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkHidden % 32 / 8], m![TalkHidden % 8]>()
        .to_vrf();
    let mean: DmTensor<f32, Chip, Sl464Cl<Out>, Sl464Red<Out>, m![{ Rows }, 1 # 8]> =
        Squares::<L<Rows>, TalkHidden, Rows, m![TalkHidden / 32], ASR_EPSILON>::of(
            &mut device.main,
            x_dm.clone(),
        )
        .vector_inter_slice_reduce::<Sl464Red<Out>, Rows>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mean: DmTensor<f32, Chip, Sl464Cl<Out>, Sl464Sl<Out>, m![{ Rows }, 1 # 8]> =
        unsafe { mean.reshape() };
    let inv_rms_vrf: VrfTensor<f32, Chip, Sl464Cl<Out>, Sl464Sl<Out>, m![{ Rows }, 1 # 8]> =
        Root::<Rows, m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
    Scale::<L<Rows>>::of(&mut device.main, x_dm, &inv_rms_vrf, &w_vrf).commit()
}

/// Final RmsNorm reading contiguous `BlkW32<W, TalkHidden>` and writing `Blk<AsrBatch, TalkHidden>`
/// for `DualDenseLmHeadArgmax::run_waves_staged` (runs once after layer 27).
fn rms_norm_blkw32_to_blk<W: AxisName, const WAVES: usize>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    weight: &HbmTensor<bf16, Chip, m![TalkHidden]>,
) -> HbmTensor<bf16, Chip, Blk<AsrBatch, TalkHidden>> {
    let mut out_w: HbmTensor<
        bf16,
        Chip,
        m![
            TalkHidden / 64,
            AsrWaves8,
            AsrWave8,
            TalkHidden % 64 / 32,
            TalkHidden % 32
        ],
    > = HbmTensor::new();

    macro_rules! run_blkw32_norm {
        ($cl:ty, $sl:ty, $red:ty, $x_hbm:ty, $rows:ty, [$($r:tt)*], $w_tile:tt) => {{
            type L = Lanes<
                m![$($r)* TalkHidden % 32 / 8],
                m![TalkHidden % 8],
                m![$($r)* TalkHidden % 32 / 4],
                m![TalkHidden % 4],
                m![$($r)* TalkHidden % 32 / 16],
                m![TalkHidden % 16],
            >;
            let w_dm: DmTensor<bf16, Chip, $cl, $sl, m![TalkHidden % 32]> =
                weight.to_dm(&mut device.tdma);
            let w_vrf: VrfTensor<f32, Chip, $cl, $sl, m![TalkHidden % 32]> = device
                .sub
                .begin(w_dm.view())
                .fetch::<m![TalkHidden % 32 / 16], m![TalkHidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![TalkHidden % 32 / 8], m![TalkHidden % 8]>()
                .to_vrf();
            let x_v: HbmTensorView<'_, bf16, Chip, $x_hbm> = unsafe { input.view().reshape() };
            let x_dm: DmTensor<bf16, Chip, $cl, $sl, m![$($r)* TalkHidden % 32]> =
                x_v.to_dm(&mut device.tdma);
            let mean: DmTensor<f32, Chip, $cl, $red, m![$($r)* 1 # 8]> =
                Squares::<L, TalkHidden, $rows, m![TalkHidden / 32], ASR_EPSILON>::of(
                    &mut device.main,
                    x_dm.view(),
                )
                .vector_inter_slice_reduce::<$red, $rows>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let mean: DmTensor<f32, Chip, $cl, $sl, m![$($r)* 1 # 8]> = unsafe { mean.reshape() };
            let inv_rms_vrf: VrfTensor<f32, Chip, $cl, $sl, m![$($r)* 1 # 8]> =
                Root::<$rows, m![1 # 8]>::of(&mut device.sub, mean.view(), |s| s).to_vrf();
            let y_dm: DmTensor<bf16, Chip, $cl, $sl, m![$($r)* TalkHidden % 32]> =
                Scale::<L>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf).commit();
            run_blkw32_norm!(@store $w_tile, y_dm);
        }};
        (@store all, $y_dm:expr) => {{
            let out_t: HbmTensorViewMut<'_, bf16, Chip, m![TalkHidden / 64, Tile64, TalkHidden % 64 / 32, TalkHidden % 32]> =
                unsafe { out_w.view_mut().reshape() };
            $y_dm.view().to_hbm_view(&mut device.tdma, out_t);
        }};
        (@store $w:literal, $y_dm:expr) => {{
            $y_dm.view().to_hbm_view(
                &mut device.tdma,
                out_w.view_mut().tile::<m![AsrWaves8], $w, m![
                    TalkHidden / 64,
                    AsrWaves8 = $w #{!} 8,
                    AsrWave8,
                    TalkHidden % 64 / 32,
                    TalkHidden % 32
                ]>(0),
            );
        }};
    }

    if const { WAVES <= 1 } {
        run_blkw32_norm!(
            Norm32Cl1,
            Norm32Sl1,
            Norm32Red1,
            m![TalkHidden / 32, AsrWave8, TalkHidden % 32],
            m![1],
            [],
            1
        );
    } else if const { WAVES <= 2 } {
        run_blkw32_norm!(
            Norm32Cl2,
            Norm32Sl2,
            Norm32Red2,
            m![TalkHidden / 32, AsrWaves8 = 2, AsrWave8, TalkHidden % 32],
            m![AsrWave8 % 2],
            [AsrWave8 % 2,],
            2
        );
    } else if const { WAVES <= 4 } {
        run_blkw32_norm!(
            Norm32Cl4,
            Norm32Sl4,
            Norm32Red4,
            m![TalkHidden / 32, AsrWaves8 = 4, AsrWave8, TalkHidden % 32],
            m![AsrWave8 % 4],
            [AsrWave8 % 4,],
            4
        );
    } else {
        run_blkw32_norm!(
            BlkNormCluster,
            BlkNorm32Slices,
            AsrBlkNorm32Red,
            m![TalkHidden / 32, Tile64, TalkHidden % 32],
            m![Tile64 % 8],
            [Tile64 % 8,],
            all
        );
    }
    unsafe { out_w.reshape() }
}

#[inline(always)]
fn apply_swiglu_wave8_dm_into<S: M>(
    device: &mut Device,
    sum_dm: &DmTensor<
        f32,
        Chip,
        Sl464Cl<TalkMlpThird>,
        S,
        m![GateUpSplit, AsrWave8, TalkMlpThird % 32],
    >,
    dst: &mut DmTensor<
        bf16,
        Chip,
        Sl464Cl<TalkMlpThird>,
        S,
        m![MlpThirds, AsrWave8, TalkMlpThird % 32],
    >,
    third: usize,
) {
    let up_vrf: VrfTensor<
        f32,
        Chip,
        Sl464Cl<TalkMlpThird>,
        S,
        m![AsrWave8, TalkMlpThird % 32],
    > = device
        .sub
        .begin(sum_dm.view().tile::<
            m![GateUpSplit],
            1,
            m![GateUpSplit = 1 # 2, AsrWave8, TalkMlpThird % 32],
        >(1))
        .fetch::<m![AsrWave8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
        .collect::<m![AsrWave8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
        .to_vrf();
    device
        .main
        .begin(
            sum_dm
                .view()
                .tile::<m![GateUpSplit], 1, m![GateUpSplit = 1 # 2, AsrWave8, TalkMlpThird % 32]>(
                    0,
                ),
        )
        .fetch::<m![AsrWave8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
        .collect::<m![AsrWave8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![AsrWave8, TalkMlpThird % 32 / 4], m![TalkMlpThird % 4]>()
        .vector_silu()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
        .vector_widen_concat::<m![AsrWave8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
        .vector_final()
        .cast::<bf16, m![TalkMlpThird % 8 # 16]>()
        .commit_trim::<m![TalkMlpThird % 8]>()
        .commit_view(
            dst.view_mut()
                .tile::<m![MlpThirds], 1, m![MlpThirds = 1 #{!} 3, AsrWave8, TalkMlpThird % 32]>(
                    third,
                ),
        );
}

/// Zero-switch `Sl = [8, 32]` fused in-DM `RMSNorm` + 3-third Gate+Up+SwiGLU for decode
/// (`WAVES in {1, 2, 4, 8}`): prefetches `down_w` immediately after `x_dm` loads, reuses `x_trf`
/// across all three thirds, runs `SiLU * up` across 2x more active slices (`TalkMlpThird % 32`),
/// and coalesces all three outputs into ONE single 512B-aligned `BlkW32` HBM store!
#[allow(clippy::too_many_arguments)]
fn swiglu_run_three_thirds_waves<W: AxisName, const WAVES: usize, N>(
    device: &mut Device,
    w0_dm: AsrSwiGluWeightDm,
    w1_dm: AsrSwiGluWeightDm,
    w2_dm: AsrSwiGluWeightDm,
    input: &HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    norm_w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        Sl464Cl<TalkMlpThird>,
        Sl464Sl<TalkMlpThird>,
        m![TalkLayers = 1 # 28, TalkHidden % 32],
    >,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, BlkW32<W, TalkInter>>, N) {
    type Cl = Sl464Cl<TalkMlpThird>;
    type Sl = Sl464Sl<TalkMlpThird>;

    let mut act_3d: HbmTensor<
        bf16,
        Chip,
        m![MlpThirds, TalkMlpThird / 32, W, AsrWave8, TalkMlpThird % 32],
    > = HbmTensor::new();

    macro_rules! run_swiglu_p1 {
        ($kept:ty, [$($wv:tt)*], [$($wvc:tt)*]) => {{
            type Kept = $kept;
            type Out3Dm = DmTensor<bf16, Chip, Cl, Kept, m![MlpThirds, AsrWave8, TalkMlpThird % 32]>;
            let x_v: HbmTensorView<'_, bf16, Chip, m![TalkHidden / 32, $($wv)* AsrWave8, TalkHidden % 32]> =
                unsafe { input.view().reshape() };
            let x_dm: DmTensor<bf16, Chip, Cl, Sl, m![$($wv)* AsrWave8, TalkHidden % 32]> =
                x_v.to_dm(&mut device.tdma);
            let next = prefetch_next(device);
            let y_dm = rms_norm_sl464_dm::<TalkMlpThird, m![$($wv)* AsrWave8], _>(device, x_dm.view(), norm_w_dm);
            drop(x_dm);
            let x_trf: TrfTensor<bf16, Chip, Cl, Sl, m![AsrWave8], m![TalkHidden % 32 / 16, $($wv)* TalkHidden % 16 # 16]> =
                device
                    .sub
                    .begin(y_dm.view())
                    .fetch::<m![AsrWave8, TalkHidden % 32 / 16 $($wvc)*], m![TalkHidden % 16]>()
                    .collect::<m![AsrWave8, TalkHidden % 32 / 16 $($wvc)*], m![TalkHidden % 16 # 16]>()
                    .to_trf();
            drop(y_dm);
            let mut out3_dm: Out3Dm = DmTensor::new();
            let run_one = |dev: &mut Device, dst: &mut Out3Dm, w_dm: AsrSwiGluWeightDm, third: usize| {
                let sum_dm: DmTensor<f32, Chip, Cl, Kept, m![GateUpSplit, AsrWave8, TalkMlpThird % 32]> = dev
                    .main
                    .begin(w_dm.view())
                    .fetch::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32, TalkHidden % 32 / 16], m![TalkHidden % 16]>()
                    .collect::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32, TalkHidden % 32 / 16], m![TalkHidden % 16 # 16]>()
                    .contract_outer::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32, TalkHidden % 32 / 16 $($wvc)*], m![TalkHidden % 16 # 16], _, _, _>(&x_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 $($wvc)*]>()
                    .contract_lane::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 $($wvc)*], m![AsrWave8]>(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<Kept, m![GateUpSplit, TalkMlpThird % 32]>(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .transpose::<m![GateUpSplit, TalkMlpThird % 32 / 2, AsrWave8], m![TalkMlpThird % 2 # 8]>()
                    .commit_trim::<m![TalkMlpThird % 2]>()
                    .commit();
                drop(w_dm);
                apply_swiglu_wave8_dm_into(dev, &sum_dm, dst, third);
            };
            run_one(device, &mut out3_dm, w0_dm, 0);
            run_one(device, &mut out3_dm, w1_dm, 1);
            run_one(device, &mut out3_dm, w2_dm, 2);
            let out_w: HbmTensorViewMut<'_, bf16, Chip, m![MlpThirds, TalkMlpThird / 32, $($wv)* AsrWave8, TalkMlpThird % 32]> =
                unsafe { act_3d.view_mut().reshape() };
            out3_dm.view().to_hbm_view(&mut device.tdma, out_w);
            next
        }};
    }

    macro_rules! run_swiglu_p8 {
        ($kept:ty, [$($w_ax:tt)*], [$($w_outer:tt)*], [$($w_fetch:tt)*], [$($w_inner:tt)*]) => {{
            type Kept = $kept;
            type Out3Dm = DmTensor<bf16, Chip, Cl, Kept, m![MlpThirds, AsrWave8, TalkMlpThird % 32]>;
            let x_v: HbmTensorView<'_, bf16, Chip, m![TalkHidden / 32, $($w_ax)*, AsrWave8, TalkHidden % 32]> =
                unsafe { input.view().reshape() };
            let x_dm: DmTensor<bf16, Chip, Cl, Sl, m![$($w_ax)*, AsrWave8, TalkHidden % 32]> =
                x_v.to_dm(&mut device.tdma);
            let next = prefetch_next(device);
            let y_dm = rms_norm_sl464_dm::<TalkMlpThird, m![$($w_ax)*, AsrWave8], _>(device, x_dm.view(), norm_w_dm);
            drop(x_dm);
            let x_trf: TrfTensor<bf16, Chip, Cl, Sl, m![AsrWave8], m![TalkHidden % 32 / 4, $($w_outer)*, TalkHidden % 4]> =
                device
                    .sub
                    .begin(y_dm.view())
                    .fetch::<m![AsrWave8, TalkHidden % 32 / 4 $($w_fetch)*], m![$($w_inner)*, TalkHidden % 4]>()
                    .collect::<m![AsrWave8, TalkHidden % 32 / 4 $($w_fetch)*], m![$($w_inner)*, TalkHidden % 4]>()
                    .to_trf();
            drop(y_dm);
            let mut out3_dm: Out3Dm = DmTensor::new();
            let run_one = |dev: &mut Device, dst: &mut Out3Dm, w_dm: AsrSwiGluWeightDm, third: usize| {
                let sum_dm: DmTensor<f32, Chip, Cl, Kept, m![GateUpSplit, AsrWave8, TalkMlpThird % 32]> = dev
                    .main
                    .begin(w_dm.view())
                    .fetch::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 / 8, TalkHidden % 32 / 4], m![TalkMlpThird % 8, TalkHidden % 4]>()
                    .collect::<m![(GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 / 8, TalkHidden % 32 / 4), TalkMlpThird % 8 / 4], m![TalkMlpThird % 4, TalkHidden % 4]>()
                    .contract_outer::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 / 8, TalkHidden % 32 / 4, $($w_outer)*], m![TalkMlpThird % 8, TalkHidden % 4], _, _, _>(&x_trf)
                    .contract_packet::<m![TalkMlpThird % 8]>()
                    .contract_time::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 / 8, $($w_outer)*]>()
                    .contract_lane::<m![GateUpSplit, TalkMlpThird % 256 / 32, TalkMlpThird % 32 / 8, $($w_outer)*, TalkMlpThird % 8], m![AsrWave8]>(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<Kept, m![GateUpSplit, TalkMlpThird % 32 / 8, TalkMlpThird % 8]>(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .transpose::<m![GateUpSplit, TalkMlpThird % 32 / 2, AsrWave8], m![TalkMlpThird % 2 # 8]>()
                    .commit_trim::<m![TalkMlpThird % 2]>()
                    .commit();
                drop(w_dm);
                apply_swiglu_wave8_dm_into(dev, &sum_dm, dst, third);
            };
            run_one(device, &mut out3_dm, w0_dm, 0);
            run_one(device, &mut out3_dm, w1_dm, 1);
            run_one(device, &mut out3_dm, w2_dm, 2);
            let out_w: HbmTensorViewMut<'_, bf16, Chip, m![MlpThirds, TalkMlpThird / 32, $($w_ax)*, AsrWave8, TalkMlpThird % 32]> =
                unsafe { act_3d.view_mut().reshape() };
            out3_dm.view().to_hbm_view(&mut device.tdma, out_w);
            next
        }};
    }

    let next = if const { WAVES <= 1 } {
        run_swiglu_p1!(
            m![TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / 32, 1 # 8],
            [],
            []
        )
    } else if const { WAVES <= 2 } {
        run_swiglu_p1!(m![TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / 32, 1 # 4, AsrWaves8 = 2], [AsrWaves8 = 2,], [, AsrWaves8 = 2])
    } else if const { WAVES <= 4 } {
        run_swiglu_p8!(
            m![TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / 32, 1 # 2, AsrWaves8 = 4],
            [AsrWaves8 = 4],
            [AsrWaves8 = 4],
            [],
            [AsrWaves8 = 4]
        )
    } else {
        run_swiglu_p8!(m![TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / 32, AsrWaves8 / 4, AsrWaves8 % 4], [AsrWaves8], [AsrWaves8 / 4, AsrWaves8 % 4], [, AsrWaves8 / 4], [AsrWaves8 % 4])
    };
    let act: HbmTensor<bf16, Chip, BlkW32<W, TalkInter>> = unsafe { act_3d.reshape() };
    (act, next)
}

fn load_rope_vrf_8pe<S: M>(
    device: &mut Device,
    rope_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![HalfHead]>,
) -> VrfTensor<f32, Chip, AttnCluster, S, m![HalfHead]> {
    load_rope_vrf_8pe_view(device, rope_dm.view())
}

fn load_rope_vrf_8pe_view<S: M, E: M>(
    device: &mut Device,
    rope_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, E>,
) -> VrfTensor<f32, Chip, AttnCluster, S, m![HalfHead]> {
    device
        .sub
        .begin(rope_dm)
        .fetch::<m![HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf()
}

/// Batched Q/K head RMSNorm + RoPE over `Blocks` 64-row blocks at once (peak VRF `<= 4 KB`),
/// cutting Loop-1 K RoPE (`8 -> 1` pass) and Loop-2 Q RoPE (`4 -> 1` pass) overhead by ~4-6x!
fn head_norm_rope_dm_batched<Blocks: M, Outer: M, S: M, CosE: M>(
    device: &mut Device,
    x_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, Head]>,
    w_dm: &DmTensorView<'_, bf16, Chip, AttnCluster, S, m![TalkLayers = 1 # 28, Head]>,
    cos_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, CosE>,
    sin_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, CosE>,
) -> DmTensor<bf16, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, Head]> {
    type BNormLanes<B, O> = Lanes<
        m![{ B }, { O }, Head / 8],
        m![Head % 8],
        m![{ B }, { O }, Head / 4],
        m![Head % 4],
        m![{ B }, { O }, Head / 16],
        m![Head % 16],
    >;
    let mean: DmTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, 1 # 8]> = Squares::<
        BNormLanes<Blocks, Outer>,
        Head,
        m![{ Blocks }, { Outer }],
        m![1],
        ASR_EPSILON,
    >::of(
        &mut device.main,
        x_dm.view(),
    )
    .vector_final()
    .commit_trim::<m![1 # 8]>()
    .commit();
    let inv_rms_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, 1 # 8]> =
        Root::<m![{ Blocks }, { Outer }], m![1 # 8]>::of(&mut device.sub, mean.view(), |sq| sq)
            .to_vrf();
    let w_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![Head]> = device
        .sub
        .begin(w_dm.clone())
        .fetch::<m![Head / 16], m![Head % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Head / 8], m![Head % 8]>()
        .to_vrf();
    let xn_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, Head]> =
        Scale::<BNormLanes<Blocks, Outer>>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf)
            .commit();
    drop(inv_rms_vrf);
    drop(w_vrf);
    drop(x_dm);

    // SAFETY: `Head == TwoHalves * HalfHead`.
    let xn_halves: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![{ Blocks }, { Outer }, TwoHalves, HalfHead],
    > = unsafe { xn_dm.reshape() };

    let sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, HalfHead]> = device
        .sub
        .begin(sin_dm)
        .fetch::<m![{ Blocks }, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Blocks }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let hi_sin_dm: DmTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, HalfHead]> = device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Blocks }, { Outer }, TwoHalves = 1 # 2, HalfHead]>(
                    1,
                ),
        )
        .fetch::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Blocks }, { Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sin_vrf)
        .vector_widen_concat::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .commit_trim::<m![HalfHead % 8]>()
        .commit();

    let lo_sin_dm: DmTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, HalfHead]> = device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Blocks }, { Outer }, TwoHalves = 1 # 2, HalfHead]>(
                    0,
                ),
        )
        .fetch::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Blocks }, { Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sin_vrf)
        .vector_widen_concat::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .commit_trim::<m![HalfHead % 8]>()
        .commit();
    drop(sin_vrf);

    let cos_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, HalfHead]> = device
        .sub
        .begin(cos_dm)
        .fetch::<m![{ Blocks }, HalfHead / 16], m![HalfHead % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Blocks }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let mut out_dm: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![{ Blocks }, { Outer }, TwoHalves, HalfHead],
    > = DmTensor::new();

    {
        let hi_sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, HalfHead]> =
            device
                .sub
                .begin(hi_sin_dm.view())
                .fetch::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
                .collect::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
                .to_vrf();
        device
            .main
            .begin(
                xn_halves
                    .view()
                    .tile::<m![TwoHalves], 1, m![{ Blocks }, { Outer }, TwoHalves = 1 # 2, HalfHead]>(
                        0,
                    ),
            )
            .fetch::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Blocks }, { Outer }, HalfHead / 4], m![HalfHead % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &cos_vrf)
            .vector_fp_binary(FpBinaryOp::SubF, &hi_sin_vrf)
            .vector_widen_concat::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
            .vector_final()
            .cast::<bf16, m![HalfHead % 8 # 16]>()
            .commit_trim::<m![HalfHead % 8]>()
            .commit_view(
                out_dm
                    .view_mut()
                    .tile::<
                        m![TwoHalves],
                        1,
                        m![{ Blocks }, { Outer }, TwoHalves = 1 #{!} 2, HalfHead],
                    >(0),
            );
    }

    {
        let lo_sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Blocks }, { Outer }, HalfHead]> =
            device
                .sub
                .begin(lo_sin_dm.view())
                .fetch::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
                .collect::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
                .to_vrf();
        device
            .main
            .begin(
                xn_halves
                    .view()
                    .tile::<m![TwoHalves], 1, m![{ Blocks }, { Outer }, TwoHalves = 1 # 2, HalfHead]>(
                        1,
                    ),
            )
            .fetch::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Blocks }, { Outer }, HalfHead / 4], m![HalfHead % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &cos_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &lo_sin_vrf)
            .vector_widen_concat::<m![{ Blocks }, { Outer }, HalfHead / 8], m![HalfHead % 8]>()
            .vector_final()
            .cast::<bf16, m![HalfHead % 8 # 16]>()
            .commit_trim::<m![HalfHead % 8]>()
            .commit_view(
                out_dm
                    .view_mut()
                    .tile::<
                        m![TwoHalves],
                        1,
                        m![{ Blocks }, { Outer }, TwoHalves = 1 #{!} 2, HalfHead],
                    >(1),
            );
    }

    // SAFETY: `TwoHalves * HalfHead == Head`.
    unsafe { out_dm.reshape() }
}

fn head_norm_rope_dm_hoisted<Outer: M, S: M>(
    device: &mut Device,
    x_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, Head]>,
    w_dm: &DmTensorView<'_, bf16, Chip, AttnCluster, S, m![TalkLayers = 1 # 28, Head]>,
    cos_vrf: &VrfTensor<f32, Chip, AttnCluster, S, m![HalfHead]>,
    sin_vrf: &VrfTensor<f32, Chip, AttnCluster, S, m![HalfHead]>,
) -> DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, Head]> {
    type HeadNormLanes<O> = Lanes<
        m![{ O }, Head / 8],
        m![Head % 8],
        m![{ O }, Head / 4],
        m![Head % 4],
        m![{ O }, Head / 16],
        m![Head % 16],
    >;
    let mean: DmTensor<f32, Chip, AttnCluster, S, m![{ Outer }, 1 # 8]> =
        Squares::<HeadNormLanes<Outer>, Head, Outer, m![1], ASR_EPSILON>::of(
            &mut device.main,
            x_dm.view(),
        )
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inv_rms_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Outer }, 1 # 8]> =
        Root::<Outer, m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square).to_vrf();

    let w_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![Head]> = device
        .sub
        .begin(w_dm.clone())
        .fetch::<m![Head / 16], m![Head % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Head / 8], m![Head % 8]>()
        .to_vrf();

    let xn_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, Head]> =
        Scale::<HeadNormLanes<Outer>>::of(&mut device.main, x_dm.view(), &inv_rms_vrf, &w_vrf)
            .commit();

    // SAFETY: `Head == TwoHalves * HalfHead`.
    let xn_halves: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, TwoHalves, HalfHead]> =
        unsafe { xn_dm.reshape() };

    let hi_sin_dm: DmTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> = device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(1),
        )
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sin_vrf)
        .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .commit_trim::<m![HalfHead % 8]>()
        .commit();
    let hi_sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> = device
        .sub
        .begin(hi_sin_dm.view())
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let lo_sin_dm: DmTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> = device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(0),
        )
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sin_vrf)
        .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .commit_trim::<m![HalfHead % 8]>()
        .commit();
    let lo_sin_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![{ Outer }, HalfHead]> = device
        .sub
        .begin(lo_sin_dm.view())
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .to_vrf();

    let mut out_dm: DmTensor<bf16, Chip, AttnCluster, S, m![{ Outer }, TwoHalves, HalfHead]> =
        DmTensor::new();

    device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(0),
        )
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), cos_vrf)
        .vector_fp_binary(FpBinaryOp::SubF, &hi_sin_vrf)
        .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .cast::<bf16, m![HalfHead % 8 # 16]>()
        .commit_trim::<m![HalfHead % 8]>()
        .commit_view(
            out_dm
                .view_mut()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 #{!} 2, HalfHead]>(0),
        );

    device
        .main
        .begin(
            xn_halves
                .view()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 # 2, HalfHead]>(1),
        )
        .fetch::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, HalfHead / 4], m![HalfHead % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), cos_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &lo_sin_vrf)
        .vector_widen_concat::<m![{ Outer }, HalfHead / 8], m![HalfHead % 8]>()
        .vector_final()
        .cast::<bf16, m![HalfHead % 8 # 16]>()
        .commit_trim::<m![HalfHead % 8]>()
        .commit_view(
            out_dm
                .view_mut()
                .tile::<m![TwoHalves], 1, m![{ Outer }, TwoHalves = 1 #{!} 2, HalfHead]>(1),
        );

    // SAFETY: `TwoHalves * HalfHead == Head`.
    unsafe { out_dm.reshape() }
}

/// Precompute the `[MaxAsrKvChunks256=4, KvChunk256=256]` causal attention mask (`0.0` for
/// `k <= pos`, `MASKED_ATTN` for `k > pos`) ONCE before the 28-layer decode loop (`4 KB/slice`,
/// reshaped to `64 / 128 / 256`-key chunks at zero cost). Eliminates all per-layer `pos_vrf`,
/// `diff_dm`, and `mask_dm` recomputation across all 28 layers and all chunks.
fn build_decode_mask_1024(
    device: &mut Device,
    pos_dm: &DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![1 # 8]>,
    offsets_256: &DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![KvChunk256]>,
    max_chunks: usize,
) -> DmTensor<f32, Chip, AttnCluster, AttnSlicesW, m![MaxAsrKvChunks256, KvChunk256]> {
    use BitReq::{Ignore, One};

    let n256 = (max_chunks + 3) / 4;
    let pos_vrf: VrfTensor<i32, Chip, AttnCluster, AttnSlicesW, m![1 # 8]> = device
        .sub
        .begin(pos_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let mut diff_dm: DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![KvChunk256]> = device
        .main
        .begin(offsets_256.view())
        .fetch::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
        .collect::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &pos_vrf)
        .vector_final()
        .commit_trim::<m![KvChunk256 % 8]>()
        .commit();

    let gt = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let mut mask_all: DmTensor<
        f32,
        Chip,
        AttnCluster,
        AttnSlicesW,
        m![MaxAsrKvChunks256, KvChunk256],
    > = DmTensor::new();

    device
        .main
        .begin(diff_dm.view())
        .fetch::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
        .collect::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_reinterpret::<f32>()
        .vector_narrow_split::<m![KvChunk256 / 4], m![KvChunk256 % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(gt, MASKED_ATTN))
        .vector_widen_concat::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk256 % 8]>()
        .commit_view(
            mask_all
                .view_mut()
                .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 #{!} 4, KvChunk256]>(0),
        );

    #[unroll]
    for c256 in 1..MaxAsrKvChunks256::SIZE {
        if c256 < n256 {
            diff_dm = device
                .main
                .begin(diff_dm.view())
                .fetch::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
                .collect::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, KvChunk256::SIZE as i32)
                .vector_final()
                .commit_trim::<m![KvChunk256 % 8]>()
                .commit();
            device
                .main
                .begin(diff_dm.view())
                .fetch::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
                .collect::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Greater(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_reinterpret::<f32>()
                .vector_narrow_split::<m![KvChunk256 / 4], m![KvChunk256 % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(gt, MASKED_ATTN))
                .vector_widen_concat::<m![KvChunk256 / 8], m![KvChunk256 % 8]>()
                .vector_final()
                .commit_trim::<m![KvChunk256 % 8]>()
                .commit_view(mask_all.view_mut().tile::<
                    m![MaxAsrKvChunks256],
                    1,
                    m![MaxAsrKvChunks256 = 1 #{!} 4, KvChunk256],
                >(c256));
        }
    }
    mask_all
}

/// Phase 1 of decode FlashAttention over `KLen in {64, 128, 256}` keys: computes scaled, masked
/// `Q @ K^T` (`scores_pad`) using a per-step TRF query `q_trf` (dropped immediately after `Q @ K^T`
/// so peak TRF stays `<= 2 MB` even for `KvChunk256`!). As soon as this returns, `k_dm` is free to
/// be overwritten with `K_next` by TDMA while Phase 2 (`softmax + probs @ V`) executes!
fn attend_decode_qk<KLen: AxisName, S: M, MaskE: M>(
    device: &mut Device,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, Head]>,
    k_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, m![KLen, Head]>,
    mask_view: DmTensorView<'_, f32, Chip, AttnCluster, S, MaskE>,
) -> DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, KLen]> {
    let q_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![TalkGroups # 8],
        m![Head / 16, Head % 16 # 16],
    > = device
        .sub
        .begin(q_dm.view())
        .fetch::<m![TalkGroups # 8, Head / 16], m![Head % 16]>()
        .collect::<m![TalkGroups # 8, Head / 16], m![Head % 16 # 16]>()
        .to_trf();
    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![KLen]> = device
        .sub
        .begin(mask_view)
        .fetch::<m![KLen / 8], m![KLen % 8]>()
        .collect::<m![KLen / 8], m![KLen % 8]>()
        .to_vrf();

    let scores_pad: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, KLen]> = device
        .main
        .begin(k_dm)
        .fetch::<m![KLen, Head / 16], m![Head % 16]>()
        .collect::<m![KLen, Head / 16], m![Head % 16 # 16]>()
        .contract_outer::<m![KLen, Head / 16], m![Head % 16 # 16], _, _, _>(&q_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![KLen]>()
        .contract_lane::<m![KLen], m![TalkGroups # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![KLen, TalkGroups # 8 / 4], m![TalkGroups # 8 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![KLen], m![TalkGroups # 8]>()
        .vector_final()
        .transpose::<m![KLen / 2, TalkGroups # 8], m![KLen % 2 # 8]>()
        .commit_trim::<m![KLen % 2]>()
        .commit();
    drop(q_trf);
    drop(mask_vrf);
    scores_pad
}

/// Phase 2 (first chunk) of decode FlashAttention: softmax + `probs @ V` (`K_next` TDMA overlaps
/// 100% with this compute!).
fn attend_decode_pv_first<KLen: AxisName, S: M>(
    device: &mut Device,
    scores_pad: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, KLen]>,
    v_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, m![KLen, Head]>,
) -> (
    DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
) {
    let c_max_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(scores_pad.view())
        .fetch::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .collect::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let c_max_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(c_max_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();

    let probs: DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, KLen]> = device
        .main
        .begin(scores_pad.view())
        .fetch::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .collect::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KLen / 4], m![KLen % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &c_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .vector_final()
        .cast::<bf16, m![KLen % 8 # 16]>()
        .commit_trim::<m![KLen % 8]>()
        .commit();
    drop(scores_pad);
    let c_sum_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![TalkGroups # 8],
        m![KLen / 16, KLen % 16],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<m![TalkGroups # 8, KLen / 16], m![KLen % 16]>()
        .collect::<m![TalkGroups # 8, KLen / 16], m![KLen % 16]>()
        .to_trf();

    let acc: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]> = device
        .main
        .begin(v_dm)
        .fetch::<m![Head / 32, KLen], m![Head % 32]>()
        .collect::<m![Head / 32, KLen, Head % 32 / 16], m![Head % 16]>()
        .contract_outer::<m![Head / 32, KLen], m![Head % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Head % 32]>()
        .contract_time::<m![Head / 32]>()
        .contract_lane::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    (c_max_dm, c_sum_dm, acc)
}

/// Phase 2 (subsequent chunk) of decode FlashAttention: online softmax rescale + `probs @ V`
/// (`K_next` or `g1_w` TDMA overlaps 100% with this compute!).
#[allow(clippy::too_many_arguments)]
fn attend_decode_pv_next<KLen: AxisName, S: M>(
    device: &mut Device,
    scores_pad: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, KLen]>,
    v_dm: DmTensorView<'_, bf16, Chip, AttnCluster, S, m![KLen, Head]>,
    running_max: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    running_sum: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    acc: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
) -> (
    DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
) {
    let prev_max_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(running_max.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();
    let new_max_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(scores_pad.view())
        .fetch::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .collect::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, &prev_max_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let new_max_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(new_max_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();

    let alpha_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(running_max.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![TalkGroups], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let alpha_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();

    let probs: DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, KLen]> = device
        .main
        .begin(scores_pad.view())
        .fetch::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .collect::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KLen / 4], m![KLen % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .vector_final()
        .cast::<bf16, m![KLen % 8 # 16]>()
        .commit_trim::<m![KLen % 8]>()
        .commit();
    drop(scores_pad);
    let c_sum_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkGroups, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let c_sum_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(c_sum_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();
    let new_sum_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(running_sum.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &c_sum_vrf)
        .vector_widen_concat::<m![TalkGroups], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(running_sum);
    drop(running_max);

    let alpha_pad_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, 1 # 8]> = device
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![TalkGroups # 8], m![1 # 8]>()
        .collect::<m![TalkGroups # 8], m![1 # 8]>()
        .to_vrf();
    let scaled_acc: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]> =
        device
            .main
            .begin(acc.view())
            .fetch::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .collect::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Head / 32, TalkGroups # 8, Head % 32 / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_pad_vrf)
            .vector_widen_concat::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit();
    drop(acc);
    let scaled_acc_vrf: VrfTensor<
        f32,
        Chip,
        AttnCluster,
        S,
        m![Head / 32, TalkGroups # 8, Head % 32],
    > = device
        .sub
        .begin(scaled_acc.view())
        .fetch::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
        .to_vrf();

    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![TalkGroups # 8],
        m![KLen / 16, KLen % 16],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<m![TalkGroups # 8, KLen / 16], m![KLen % 16]>()
        .collect::<m![TalkGroups # 8, KLen / 16], m![KLen % 16]>()
        .to_trf();

    let new_acc: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]> =
        device
            .main
            .begin(v_dm)
            .fetch::<m![Head / 32, KLen], m![Head % 32]>()
            .collect::<m![Head / 32, KLen, Head % 32 / 16], m![Head % 16]>()
            .contract_outer::<m![Head / 32, KLen], m![Head % 32], _, _, _>(&probs_trf)
            .contract_packet::<m![Head % 32]>()
            .contract_time::<m![Head / 32]>()
            .contract_lane::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>(
                LaneMode::Sequential,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Head / 32, TalkGroups # 8, Head % 32 / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &scaled_acc_vrf)
            .vector_widen_concat::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit();
    (new_max_dm, new_sum_dm, new_acc)
}

/// Fast first-chunk (`c == 0`) causal FlashAttention step: skips `init_max/init_sum/init_acc`
/// TDMA copies, `chunk_base_dm`, `alpha` rescaling, and `Add` passes (11 TU/VRF ops vs 25!).
fn attend_chunk_first<S: M, PosE: M>(
    device: &mut Device,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, Head]>,
    k_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    v_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    pos_dm: DmTensorView<'_, i32, Chip, AttnCluster, S, PosE>,
    offsets_dm: &DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
) -> (
    DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
    DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
) {
    use BitReq::{Ignore, One};

    let pos_vrf: VrfTensor<i32, Chip, AttnCluster, S, m![1 # 8]> = device
        .sub
        .begin(pos_dm)
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let diff_dm: DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]> = device
        .main
        .begin(offsets_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &pos_vrf)
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let gt = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let mask_dm: DmTensor<f32, Chip, AttnCluster, S, m![KvChunk]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_reinterpret::<f32>()
        .vector_narrow_split::<m![KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(gt, MASKED_ATTN))
        .vector_widen_concat::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![KvChunk]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .to_vrf();

    let scores: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, KvChunk]> = {
        let k_trf: TrfTensor<
            bf16,
            Chip,
            AttnCluster,
            S,
            m![KvChunk % 8],
            m![KvChunk / 8, Head / 16, Head % 16 # 16],
        > = device
            .sub
            .begin(k_dm.view())
            .fetch::<m![KvChunk % 8, KvChunk / 8, Head / 16], m![Head % 16]>()
            .collect::<m![KvChunk % 8, KvChunk / 8, Head / 16], m![Head % 16 # 16]>()
            .to_trf();
        drop(k_dm);
        device
            .main
            .begin(q_dm.view())
            .fetch::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16]>()
            .collect::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16 # 16]>()
            .contract_outer::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16 # 16], _, _, _>(
                &k_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![TalkGroups, KvChunk / 8]>()
            .contract_lane::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![TalkGroups, KvChunk / 8, KvChunk % 8 / 4], m![KvChunk % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
            .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
            .vector_widen_concat::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
            .vector_final()
            .commit_trim::<m![KvChunk % 8]>()
            .commit()
    };

    let c_max_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_intra_slice_reduce::<KvChunk, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let c_max_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(c_max_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();

    let probs: DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, KvChunk]> = device
        .main
        .begin(scores.view())
        .fetch::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &c_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .cast::<bf16, m![KvChunk % 8 # 16]>()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let c_sum_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_intra_slice_reduce::<KvChunk, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![TalkGroups # 8],
        m![KvChunk / 16, KvChunk % 16],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<m![TalkGroups # 8, KvChunk / 16], m![KvChunk % 16]>()
        .collect::<m![TalkGroups # 8, KvChunk / 16], m![KvChunk % 16]>()
        .to_trf();

    let acc: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]> = device
        .main
        .begin(v_dm.view())
        .fetch::<m![Head / 32, KvChunk], m![Head % 32]>()
        .collect::<m![Head / 32, KvChunk, Head % 32 / 16], m![Head % 16]>()
        .contract_outer::<m![Head / 32, KvChunk], m![Head % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Head % 32]>()
        .contract_time::<m![Head / 32]>()
        .contract_lane::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    (c_max_dm, c_sum_dm, acc, diff_dm)
}

/// Fused subsequent-chunk (`c >= 1`) causal FlashAttention step: increments `diff_dm += 64`
/// directly (eliminates `step_chunk_base` + `base_vrf` + `rel_pos`), fuses `running_sum * alpha +
/// c_sum` in 1 TU pass, and fuses `(v_dm @ probs_trf) + scaled_acc_vrf` directly in the contraction
/// vector stage (ZERO `chunk_out` DM buffer, ZERO `Op::forward(&Add)`).
#[allow(clippy::too_many_arguments)]
fn attend_chunk_next<S: M>(
    device: &mut Device,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, Head]>,
    k_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    v_dm: DmTensor<bf16, Chip, AttnCluster, S, m![KvChunk, Head]>,
    diff_dm: &mut DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]>,
    running_max: &mut DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    running_sum: &mut DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]>,
    acc: &mut DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]>,
) {
    use BitReq::{Ignore, One};

    let next_diff: DmTensor<i32, Chip, AttnCluster, S, m![KvChunk]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, KvChunk::SIZE as i32)
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    *diff_dm = next_diff;

    let gt = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let mask_dm: DmTensor<f32, Chip, AttnCluster, S, m![KvChunk]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_reinterpret::<f32>()
        .vector_narrow_split::<m![KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(gt, MASKED_ATTN))
        .vector_widen_concat::<m![KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![KvChunk]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
        .to_vrf();

    let scores: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, KvChunk]> = {
        let k_trf: TrfTensor<
            bf16,
            Chip,
            AttnCluster,
            S,
            m![KvChunk % 8],
            m![KvChunk / 8, Head / 16, Head % 16 # 16],
        > = device
            .sub
            .begin(k_dm.view())
            .fetch::<m![KvChunk % 8, KvChunk / 8, Head / 16], m![Head % 16]>()
            .collect::<m![KvChunk % 8, KvChunk / 8, Head / 16], m![Head % 16 # 16]>()
            .to_trf();
        drop(k_dm);
        device
            .main
            .begin(q_dm.view())
            .fetch::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16]>()
            .collect::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16 # 16]>()
            .contract_outer::<m![TalkGroups, KvChunk / 8, Head / 16], m![Head % 16 # 16], _, _, _>(
                &k_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![TalkGroups, KvChunk / 8]>()
            .contract_lane::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![TalkGroups, KvChunk / 8, KvChunk % 8 / 4], m![KvChunk % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
            .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
            .vector_widen_concat::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
            .vector_final()
            .commit_trim::<m![KvChunk % 8]>()
            .commit()
    };

    let prev_max_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(running_max.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();
    let new_max_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_intra_slice_reduce::<KvChunk, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, &prev_max_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let new_max_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(new_max_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();

    let alpha_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(running_max.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![TalkGroups], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let alpha_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();

    let probs: DmTensor<bf16, Chip, AttnCluster, S, m![TalkGroups, KvChunk]> = device
        .main
        .begin(scores.view())
        .fetch::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .cast::<bf16, m![KvChunk % 8 # 16]>()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let c_sum_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
        .vector_intra_slice_reduce::<KvChunk, m![TalkGroups], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let c_sum_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .sub
        .begin(c_sum_dm.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .to_vrf();
    let new_sum_dm: DmTensor<f32, Chip, AttnCluster, S, m![TalkGroups, 1 # 8]> = device
        .main
        .begin(running_sum.view())
        .fetch::<m![TalkGroups], m![1 # 8]>()
        .collect::<m![TalkGroups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![TalkGroups, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &c_sum_vrf)
        .vector_widen_concat::<m![TalkGroups], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    *running_sum = new_sum_dm;
    *running_max = new_max_dm;

    let alpha_pad_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![TalkGroups # 8, 1 # 8]> = device
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![TalkGroups # 8], m![1 # 8]>()
        .collect::<m![TalkGroups # 8], m![1 # 8]>()
        .to_vrf();
    let scaled_acc: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]> =
        device
            .main
            .begin(acc.view())
            .fetch::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .collect::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Head / 32, TalkGroups # 8, Head % 32 / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_pad_vrf)
            .vector_widen_concat::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit();
    let scaled_acc_vrf: VrfTensor<
        f32,
        Chip,
        AttnCluster,
        S,
        m![Head / 32, TalkGroups # 8, Head % 32],
    > = device
        .sub
        .begin(scaled_acc.view())
        .fetch::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
        .to_vrf();

    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        S,
        m![TalkGroups # 8],
        m![KvChunk / 16, KvChunk % 16],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<m![TalkGroups # 8, KvChunk / 16], m![KvChunk % 16]>()
        .collect::<m![TalkGroups # 8, KvChunk / 16], m![KvChunk % 16]>()
        .to_trf();

    let new_acc: DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, TalkGroups # 8, Head % 32]> =
        device
            .main
            .begin(v_dm.view())
            .fetch::<m![Head / 32, KvChunk], m![Head % 32]>()
            .collect::<m![Head / 32, KvChunk, Head % 32 / 16], m![Head % 16]>()
            .contract_outer::<m![Head / 32, KvChunk], m![Head % 32], _, _, _>(&probs_trf)
            .contract_packet::<m![Head % 32]>()
            .contract_time::<m![Head / 32]>()
            .contract_lane::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>(
                LaneMode::Sequential,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Head / 32, TalkGroups # 8, Head % 32 / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &scaled_acc_vrf)
            .vector_widen_concat::<m![Head / 32, TalkGroups # 8, Head % 32 / 8], m![Head % 8]>()
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit();
    *acc = new_acc;
}

fn load_decode_kv_chunk_k_waves<KLen: AxisName, MaxChunks: AxisName, const WAVES: usize>(
    device: &mut Device,
    kv_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    chunk: usize,
    kv_lanes: usize,
) -> DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![KLen, Head]> {
    let kv_w: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![TalkKvHeads, AsrWaves8, AsrWave8, MaxChunks, KLen, Head],
    > = unsafe { kv_layer.view().reshape() };
    let mut dst_w: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![KLen, Head]> = DmTensor::new();
    macro_rules! load_chunk_w {
        ($w:literal) => {
            kv_w.tile::<m![AsrWaves8], $w, m![
                TalkKvHeads,
                AsrWaves8 = $w # 8,
                AsrWave8,
                MaxChunks,
                KLen,
                Head
            ]>(0)
            .tile::<m![MaxChunks], 1, m![
                TalkKvHeads,
                AsrWaves8 = $w # 8,
                AsrWave8,
                MaxChunks = 1 # ({ Symbol<MaxChunks> }),
                KLen,
                Head
            ]>(chunk)
            .to_dm_view(
                &mut device.tdma,
                dst_w.view_mut().slice_tile::<
                    m![AsrWaves8],
                    $w,
                    m![TalkKvHeads % 4, AsrWaves8 = $w #{!} 8, AsrWave8],
                >(0),
            );
        };
    }
    if const { WAVES <= 1 } {
        if kv_lanes <= 1 {
            kv_w.tile::<m![AsrWaves8], 1, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8,
                MaxChunks,
                KLen,
                Head
            ]>(0)
            .tile::<m![AsrWave8], 1, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8 = 1 # 8,
                MaxChunks,
                KLen,
                Head
            ]>(0)
            .tile::<m![MaxChunks], 1, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8 = 1 # 8,
                MaxChunks = 1 # ({ Symbol<MaxChunks> }),
                KLen,
                Head
            ]>(chunk)
            .to_dm_view(
                &mut device.tdma,
                dst_w
                    .view_mut()
                    .slice_tile::<
                        m![AsrWaves8],
                        1,
                        m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8],
                    >(0)
                    .slice_tile::<
                        m![AsrWave8],
                        1,
                        m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8 = 1 #{!} 8],
                    >(0),
            );
        } else if kv_lanes <= 4 {
            kv_w.tile::<m![AsrWaves8], 1, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8,
                MaxChunks,
                KLen,
                Head
            ]>(0)
            .tile::<m![AsrWave8], 4, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8 = 4 # 8,
                MaxChunks,
                KLen,
                Head
            ]>(0)
            .tile::<m![MaxChunks], 1, m![
                TalkKvHeads,
                AsrWaves8 = 1 # 8,
                AsrWave8 = 4 # 8,
                MaxChunks = 1 # ({ Symbol<MaxChunks> }),
                KLen,
                Head
            ]>(chunk)
            .to_dm_view(
                &mut device.tdma,
                dst_w
                    .view_mut()
                    .slice_tile::<
                        m![AsrWaves8],
                        1,
                        m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8],
                    >(0)
                    .slice_tile::<
                        m![AsrWave8],
                        4,
                        m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8 = 4 #{!} 8],
                    >(0),
            );
        } else {
            load_chunk_w!(1);
        }
    } else if const { WAVES <= 2 } {
        load_chunk_w!(2);
    } else if const { WAVES <= 4 } {
        load_chunk_w!(4);
    } else {
        kv_w.tile::<m![MaxChunks], 1, m![
            TalkKvHeads,
            AsrWaves8,
            AsrWave8,
            MaxChunks = 1 # ({ Symbol<MaxChunks> }),
            KLen,
            Head
        ]>(chunk)
            .to_dm_view(&mut device.tdma, dst_w.view_mut());
    }
    // SAFETY: `AsrWaves8 * AsrWave8 == AsrBatch`.
    unsafe { dst_w.reshape() }
}

fn store_attn_decode_waves<W: AxisName, const WAVES: usize>(
    device: &mut Device,
    out_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![TalkGroups, Head]>,
) -> HbmTensor<bf16, Chip, BlkW32<W, TalkQueries>> {
    // 1-to-1 intra-cluster DM remap (`[4, 8, 8] -> [4, 2, 2, 8, 2]`) so EVERY slice writes
    // `AsrWave8 % 4 * Head % 32 = 4 * 32 bf16 = 256 B` (full HBM cache line!) into `BlkW32`
    // for 2x smaller `Sl = [4, 64]` `o_proj` `load_x`!
    type DecodeAttnStoreSlices = m![
        TalkKvHeads % 4,
        TalkGroups,
        Head / 64,
        AsrWaves8,
        AsrWave8 / 4
    ];
    let out_w: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        AttnSlicesW,
        m![TalkGroups, Head / 64, Head % 64 / 32, Head % 32],
    > = unsafe { out_dm.reshape() };
    let mut out_store: DmTensor<
        bf16,
        Chip,
        AttnCluster,
        DecodeAttnStoreSlices,
        m![Head % 64 / 32, AsrWave8 % 4, Head % 32],
    > = DmTensor::new();
    out_w
        .view()
        .to_dm_view(&mut device.tdma, out_store.view_mut());
    let mut attn_hbm: HbmTensor<
        bf16,
        Chip,
        m![
            TalkKvHeads,
            TalkGroups,
            Head / 64,
            Head % 64 / 32,
            W,
            AsrWave8,
            Head % 32
        ],
    > = HbmTensor::new();
    macro_rules! store_w {
        ($w:literal) => {{
            let dst_v: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![
                    TalkKvHeads,
                    TalkGroups,
                    Head / 64,
                    Head % 64 / 32,
                    AsrWaves8 = $w,
                    AsrWave8,
                    Head % 32
                ],
            > = unsafe { attn_hbm.view_mut().reshape() };
            out_store
                .view()
                .slice_tile::<
                    m![AsrWaves8],
                    $w,
                    m![
                        TalkKvHeads % 4,
                        TalkGroups,
                        Head / 64,
                        AsrWaves8 = $w # 8,
                        AsrWave8 / 4
                    ],
                >(0)
                .to_hbm_view(&mut device.tdma, dst_v);
        }};
    }
    if const { WAVES <= 1 } {
        store_w!(1);
    } else if const { WAVES <= 2 } {
        store_w!(2);
    } else if const { WAVES <= 4 } {
        store_w!(4);
    } else {
        let dst_v: HbmTensorViewMut<
            '_,
            bf16,
            Chip,
            m![
                TalkKvHeads,
                TalkGroups,
                Head / 64,
                Head % 64 / 32,
                AsrWaves8,
                AsrWave8,
                Head % 32
            ],
        > = unsafe { attn_hbm.view_mut().reshape() };
        out_store.view().to_hbm_view(&mut device.tdma, dst_v);
    }
    unsafe { attn_hbm.reshape() }
}

fn scatter_kv_decode_waves<const WAVES: usize>(
    device: &mut Device,
    k_layer: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    v_layer: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    k_dm_1d: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    v_dm_1d: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    kv_offsets: &PreparedDecodeKvOffsets<'_>,
    kv_lanes: usize,
) {
    macro_rules! scatter_w {
        ($w:literal, $field:ident) => {{
            let k_w: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlicesW, m![Head]> =
                unsafe { k_dm_1d.reshape() };
            let v_w: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlicesW, m![Head]> =
                unsafe { v_dm_1d.reshape() };
            let off_t = kv_offsets.$field.as_ref().unwrap();
            {
                let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                    unsafe { k_layer.view_mut().reshape() };
                k_flat
                    .scatter::<m![AsrKvSlots], m![Head]>()
                    .by_byte_offsets(off_t.view())
                    .from_dm_view(
                        &mut device.tdma,
                        k_w.slice_tile::<
                            m![AsrWaves8],
                            $w,
                            m![TalkKvHeads % 4, AsrWaves8 = $w # 8, AsrWave8],
                        >(0),
                    );
            }
            {
                let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                    unsafe { v_layer.view_mut().reshape() };
                v_flat
                    .scatter::<m![AsrKvSlots], m![Head]>()
                    .by_byte_offsets(off_t.view())
                    .from_dm_view(
                        &mut device.tdma,
                        v_w.slice_tile::<
                            m![AsrWaves8],
                            $w,
                            m![TalkKvHeads % 4, AsrWaves8 = $w # 8, AsrWave8],
                        >(0),
                    );
            }
        }};
    }
    if const { WAVES <= 1 } {
        if kv_lanes <= 1 {
            let k_w: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlicesW, m![Head]> =
                unsafe { k_dm_1d.reshape() };
            let v_w: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlicesW, m![Head]> =
                unsafe { v_dm_1d.reshape() };
            let off_t = kv_offsets.w1_1.as_ref().unwrap();
            {
                let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                    unsafe { k_layer.view_mut().reshape() };
                k_flat
                    .scatter::<m![AsrKvSlots], m![Head]>()
                    .by_byte_offsets(off_t.view())
                    .from_dm_view(
                        &mut device.tdma,
                        k_w.slice_tile::<
                            m![AsrWaves8],
                            1,
                            m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8],
                        >(0)
                        .slice_tile::<
                            m![AsrWave8],
                            1,
                            m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8 = 1 # 8],
                        >(0),
                    );
            }
            {
                let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                    unsafe { v_layer.view_mut().reshape() };
                v_flat
                    .scatter::<m![AsrKvSlots], m![Head]>()
                    .by_byte_offsets(off_t.view())
                    .from_dm_view(
                        &mut device.tdma,
                        v_w.slice_tile::<
                            m![AsrWaves8],
                            1,
                            m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8],
                        >(0)
                        .slice_tile::<
                            m![AsrWave8],
                            1,
                            m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8 = 1 # 8],
                        >(0),
                    );
            }
        } else if kv_lanes <= 4 {
            let k_w: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlicesW, m![Head]> =
                unsafe { k_dm_1d.reshape() };
            let v_w: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlicesW, m![Head]> =
                unsafe { v_dm_1d.reshape() };
            let off_t = kv_offsets.w1_4.as_ref().unwrap();
            {
                let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                    unsafe { k_layer.view_mut().reshape() };
                k_flat
                    .scatter::<m![AsrKvSlots], m![Head]>()
                    .by_byte_offsets(off_t.view())
                    .from_dm_view(
                        &mut device.tdma,
                        k_w.slice_tile::<
                            m![AsrWaves8],
                            1,
                            m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8],
                        >(0)
                        .slice_tile::<
                            m![AsrWave8],
                            4,
                            m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8 = 4 # 8],
                        >(0),
                    );
            }
            {
                let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                    unsafe { v_layer.view_mut().reshape() };
                v_flat
                    .scatter::<m![AsrKvSlots], m![Head]>()
                    .by_byte_offsets(off_t.view())
                    .from_dm_view(
                        &mut device.tdma,
                        v_w.slice_tile::<
                            m![AsrWaves8],
                            1,
                            m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8],
                        >(0)
                        .slice_tile::<
                            m![AsrWave8],
                            4,
                            m![TalkKvHeads % 4, AsrWaves8 = 1 # 8, AsrWave8 = 4 # 8],
                        >(0),
                    );
            }
        } else {
            scatter_w!(1, w1);
        }
    } else if const { WAVES <= 2 } {
        scatter_w!(2, w2);
    } else if const { WAVES <= 4 } {
        scatter_w!(4, w4);
    } else {
        {
            let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                unsafe { k_layer.view_mut().reshape() };
            k_flat
                .scatter::<m![AsrKvSlots], m![Head]>()
                .by_byte_offsets(kv_offsets.full.view())
                .from_dm_view(&mut device.tdma, k_dm_1d);
        }
        {
            let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
                unsafe { v_layer.view_mut().reshape() };
            v_flat
                .scatter::<m![AsrKvSlots], m![Head]>()
                .by_byte_offsets(kv_offsets.full.view())
                .from_dm_view(&mut device.tdma, v_dm_1d);
        }
    }
}

// ============================================================================
// On-Device Embedding Gather (Decode) & Token/Audio Assembly (Prefill)
// ============================================================================

/// Convert `[Tile64]` `i32` token IDs to `[Tile64]` byte offsets (`id * 4096`) on device.
fn token_ids_to_byte_offsets_64(
    device: &mut Device,
    ids: HbmTensorView<'_, i32, Chip, m![Tile64]>,
) -> HbmTensor<i32, Chip, m![Tile64]> {
    let ids_dm: DmTensor<i32, Chip, m![1 # 2], m![1 # 256], m![Tile64]> =
        ids.to_dm(&mut device.tdma);
    let off_dm: DmTensor<i32, Chip, m![1 # 2], m![1 # 256], m![Tile64]> = device
        .main
        .begin(ids_dm.view())
        .fetch::<m![Tile64 / 8], m![Tile64 % 8]>()
        .collect::<m![Tile64 / 8], m![Tile64 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(
            FxpBinaryOp::MulInt,
            (TalkHidden::SIZE * size_of::<bf16>()) as i32,
        )
        .vector_final()
        .commit_trim::<m![Tile64 % 8]>()
        .commit();
    off_dm.to_hbm(&mut device.tdma)
}

/// Wave-sliced on-device embedding gather for decode: `[AsrBatch]` `i32` token IDs ->
/// contiguous `BlkW32<W, TalkHidden>` (only reads & converts the first `WAVES * 8` rows!).
fn gather_embed_decode_waves<W: AxisName, const WAVES: usize>(
    device: &mut Device,
    embed_tokens: &HbmTensor<bf16, Chip, m![AsrVocab, TalkHidden]>,
    token_ids: &HbmTensor<i32, Chip, m![AsrBatch]>,
) -> HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>> {
    // SAFETY: `AsrBatch == Tile64`.
    let ids_64: HbmTensorView<'_, i32, Chip, m![Tile64]> = unsafe { token_ids.view().reshape() };
    let tok_off_64 = token_ids_to_byte_offsets_64(device, ids_64);
    let off_w: HbmTensorView<'_, i32, Chip, m![AsrWaves8, AsrWave8]> =
        unsafe { tok_off_64.view().reshape() };
    let mut out_w: HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>> = HbmTensor::new();

    macro_rules! gather_w {
        ($w:literal) => {{
            let mut off_t: HbmTensor<i32, Chip, m![AsrWaves8 = $w, AsrWave8]> = HbmTensor::new();
            off_w
                .tile::<m![AsrWaves8], $w, m![AsrWaves8 = $w # 8, AsrWave8]>(0)
                .to_hbm_view(&mut device.tdma, off_t.view_mut());
            let gathered_dm: DmTensor<
                bf16,
                Chip,
                m![1 # 2],
                m![[AsrWaves8 = $w, AsrWave8] # 256],
                m![TalkHidden / 32, TalkHidden % 32],
            > = embed_tokens
                .gather::<m![AsrVocab], m![TalkHidden]>()
                .by_byte_offsets(&off_t)
                .to_dm(&mut device.tdma);
            let dst_v: HbmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![TalkHidden / 32, AsrWaves8 = $w, AsrWave8, TalkHidden % 32],
            > = unsafe { out_w.view_mut().reshape() };
            gathered_dm.view().to_hbm_view(&mut device.tdma, dst_v);
        }};
    }

    if const { WAVES <= 1 } {
        gather_w!(1);
    } else if const { WAVES <= 2 } {
        gather_w!(2);
    } else if const { WAVES <= 4 } {
        gather_w!(4);
    } else {
        let off_full: HbmTensor<i32, Chip, m![AsrWaves8, AsrWave8]> =
            unsafe { tok_off_64.reshape() };
        let gathered_dm: DmTensor<
            bf16,
            Chip,
            m![1 # 2],
            m![[AsrWaves8, AsrWave8] # 256],
            m![TalkHidden / 32, TalkHidden % 32],
        > = embed_tokens
            .gather::<m![AsrVocab], m![TalkHidden]>()
            .by_byte_offsets(&off_full)
            .to_dm(&mut device.tdma);
        let dst_v: HbmTensorViewMut<
            '_,
            bf16,
            Chip,
            m![TalkHidden / 32, AsrWaves8, AsrWave8, TalkHidden % 32],
        > = unsafe { out_w.view_mut().reshape() };
        gathered_dm.view().to_hbm_view(&mut device.tdma, dst_v);
    }

    out_w
}

/// On-device prefill embedding assembly:
/// - `token_ids: [R]` `i32`
/// - `audio_embeds: [AsrAudioBufCap, 2048]` BF16 (on-device HBM, ZERO host roundtrip)
/// - `audio_offsets: [R]` `i32` (`< 0` -> gather `embed_tokens[token_ids[r]]`, `>= 0` -> copy `audio_embeds[audio_offsets[r]]`)
/// Writes block-contiguous `Blk32<R, TalkHidden>` directly in HBM.
pub(crate) fn assemble_prefill<R: PrefillShape>(
    device: &mut Device,
    embed_tokens: &HbmTensor<bf16, Chip, m![AsrVocab, TalkHidden]>,
    token_ids: &HbmTensor<i32, Chip, m![R]>,
    audio_embeds: &HbmTensor<bf16, Chip, m![AsrAudioBufCap, TalkHidden]>,
    audio_offsets: &HbmTensor<i32, Chip, m![R]>,
) -> HbmTensor<bf16, Chip, Blk32<R, TalkHidden>> {
    use BitReq::{Ignore, One};

    let ids_tiled: HbmTensorView<'_, i32, Chip, m![{ Tiles64<R> }, Tile64]> =
        unsafe { token_ids.view().reshape() };
    let aoff_tiled: HbmTensorView<'_, i32, Chip, m![{ Tiles64<R> }, Tile64]> =
        unsafe { audio_offsets.view().reshape() };

    // Compute ALL `R` token & audio byte offsets in ONE parallel pass (`Tiles64<R>` slices, ZERO
    // per-tile loop or `Core:sync` serialization!).
    type OffCl = m![1 # 2];
    type OffSl<R> = m![{ Tiles64<R> } # 256];
    let ids_dm: DmTensor<i32, Chip, OffCl, OffSl<R>, m![Tile64]> =
        ids_tiled.to_dm(&mut device.tdma);
    let tok_off_dm: DmTensor<i32, Chip, OffCl, OffSl<R>, m![Tile64]> = device
        .main
        .begin(ids_dm.view())
        .fetch::<m![Tile64 / 8], m![Tile64 % 8]>()
        .collect::<m![Tile64 / 8], m![Tile64 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(
            FxpBinaryOp::MulInt,
            (TalkHidden::SIZE * size_of::<bf16>()) as i32,
        )
        .vector_final()
        .commit_trim::<m![Tile64 % 8]>()
        .commit();
    let tok_byte_off: HbmTensor<i32, Chip, m![{ Tiles64<R> }, Tile64]> =
        tok_off_dm.to_hbm(&mut device.tdma);

    let aoff_1_dm: DmTensor<i32, Chip, OffCl, OffSl<R>, m![Tile64]> =
        aoff_tiled.clone().to_dm(&mut device.tdma);
    let aud_idx_dm: DmTensor<i32, Chip, OffCl, OffSl<R>, m![Tile64]> = device
        .main
        .begin(aoff_1_dm.view())
        .fetch::<m![Tile64 / 8], m![Tile64 % 8]>()
        .collect::<m![Tile64 / 8], m![Tile64 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpI32::Max, 0i32)
        .vector_final()
        .commit_trim::<m![Tile64 % 8]>()
        .commit();
    let aud_off_dm: DmTensor<i32, Chip, OffCl, OffSl<R>, m![Tile64]> = device
        .main
        .begin(aud_idx_dm.view())
        .fetch::<m![Tile64 / 8], m![Tile64 % 8]>()
        .collect::<m![Tile64 / 8], m![Tile64 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(
            FxpBinaryOp::MulInt,
            (TalkHidden::SIZE * size_of::<bf16>()) as i32,
        )
        .vector_final()
        .commit_trim::<m![Tile64 % 8]>()
        .commit();
    let aud_byte_off: HbmTensor<i32, Chip, m![{ Tiles64<R> }, Tile64]> =
        aud_off_dm.to_hbm(&mut device.tdma);

    // Gather ALL `R` rows in 1 pass (`R <= 512`) or 2 passes (`R in {640, 768}`) across up to 512
    // slices (`2 clusters x <=8 x 32`), blend `audio_offsets >= 0 ? aud : tok`, intra-cluster
    // remap to `Tile64 % 32 * 32 = 2048 B` bursts, and write `Blk32<R, TalkHidden>` directly!
    type RowCl = m![Tile64 / 32];
    let is_aud_guard = TagGuard::matches([One, Ignore, Ignore, Ignore]);

    macro_rules! assemble_range {
        ($c:literal, $start:expr, $out_blk:expr) => {{
            type RowSlC<R> = m![{ Tiles64<R> } = $c # 8, Tile64 % 32];
            type StoreSlC<R> = m![{ Tiles64<R> } = $c # 8, TalkHidden / 64];

            let mut tok_off_c: HbmTensor<i32, Chip, m![{ Tiles64<R> } = $c, Tile64]> =
                HbmTensor::new();
            tok_byte_off
                .view()
                .tile::<m![{ Tiles64<R> }], $c, m![
                    { Tiles64<R> } = $c # ({ Tiles64<R> }),
                    Tile64
                ]>($start)
                .to_hbm_view(&mut device.tdma, tok_off_c.view_mut());
            let mut aud_off_c: HbmTensor<i32, Chip, m![{ Tiles64<R> } = $c, Tile64]> =
                HbmTensor::new();
            aud_byte_off
                .view()
                .tile::<m![{ Tiles64<R> }], $c, m![
                    { Tiles64<R> } = $c # ({ Tiles64<R> }),
                    Tile64
                ]>($start)
                .to_hbm_view(&mut device.tdma, aud_off_c.view_mut());
            let aoff_c = aoff_tiled.clone().tile::<m![{ Tiles64<R> }], $c, m![
                { Tiles64<R> } = $c # ({ Tiles64<R> }),
                Tile64
            ]>($start);

            let tok_dm: DmTensor<
                bf16,
                Chip,
                RowCl,
                RowSlC<R>,
                m![TalkHidden / 512, TalkHidden % 512],
            > = embed_tokens
                .gather::<m![AsrVocab], m![TalkHidden]>()
                .by_byte_offsets(&tok_off_c)
                .to_dm(&mut device.tdma);
            let aud_dm: DmTensor<
                bf16,
                Chip,
                RowCl,
                RowSlC<R>,
                m![TalkHidden / 512, TalkHidden % 512],
            > = audio_embeds
                .gather::<m![AsrAudioBufCap], m![TalkHidden]>()
                .by_byte_offsets(&aud_off_c)
                .to_dm(&mut device.tdma);
            let aoff_dm: DmTensor<i32, Chip, RowCl, RowSlC<R>, m![1 # 8]> =
                aoff_c.to_dm(&mut device.tdma);

            let aud_mask_dm: DmTensor<f32, Chip, RowCl, RowSlC<R>, m![1 # 8]> = device
                .main
                .begin(aoff_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Greater(-1),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_reinterpret::<f32>()
                .vector_narrow_split::<m![1 # 4], m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(is_aud_guard, 1.0f32))
                .vector_widen_concat::<m![1], m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();

            let tok_mask_dm: DmTensor<f32, Chip, RowCl, RowSlC<R>, m![1 # 8]> = device
                .main
                .begin(aud_mask_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![1 # 4], m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
                .vector_fp_binary(FpBinaryOp::AddF, 1.0f32)
                .vector_widen_concat::<m![1], m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();

            let aud_mask_vrf: VrfTensor<f32, Chip, RowCl, RowSlC<R>, m![1 # 8]> = device
                .sub
                .begin(aud_mask_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let tok_mask_vrf: VrfTensor<f32, Chip, RowCl, RowSlC<R>, m![1 # 8]> = device
                .sub
                .begin(tok_mask_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();

            let mut blended_dm: DmTensor<
                bf16,
                Chip,
                RowCl,
                RowSlC<R>,
                m![TalkHidden / 512, TalkHidden % 512],
            > = DmTensor::new();
            #[unroll]
            for q in 0..4 {
                let aud_part_dm: DmTensor<f32, Chip, RowCl, RowSlC<R>, m![TalkHidden % 512]> =
                    device
                        .main
                        .begin(aud_dm.view().tile::<
                            m![TalkHidden / 512],
                            1,
                            m![TalkHidden / 512 = 1 # 4, TalkHidden % 512],
                        >(q))
                        .fetch::<m![TalkHidden % 512 / 16], m![TalkHidden % 16]>()
                        .fetch_cast::<f32>()
                        .collect::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![TalkHidden % 512 / 4], m![TalkHidden % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &aud_mask_vrf)
                        .vector_widen_concat::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                        .vector_final()
                        .commit_trim::<m![TalkHidden % 8]>()
                        .commit();
                let aud_part_vrf: VrfTensor<f32, Chip, RowCl, RowSlC<R>, m![TalkHidden % 512]> =
                    device
                        .sub
                        .begin(aud_part_dm.view())
                        .fetch::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                        .collect::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                        .to_vrf();
                device
                    .main
                    .begin(tok_dm.view().tile::<
                        m![TalkHidden / 512],
                        1,
                        m![TalkHidden / 512 = 1 # 4, TalkHidden % 512],
                    >(q))
                    .fetch::<m![TalkHidden % 512 / 16], m![TalkHidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![TalkHidden % 512 / 4], m![TalkHidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &tok_mask_vrf)
                    .vector_fp_binary(FpBinaryOp::AddF, &aud_part_vrf)
                    .vector_widen_concat::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                    .vector_final()
                    .cast::<bf16, m![TalkHidden % 8 # 16]>()
                    .commit_trim::<m![TalkHidden % 8]>()
                    .commit_view(blended_dm.view_mut().tile::<
                        m![TalkHidden / 512],
                        1,
                        m![TalkHidden / 512 = 1 #{!} 4, TalkHidden % 512],
                    >(q));
            }
            drop(tok_dm);
            drop(aud_dm);

            let blended_blk: DmTensor<
                bf16,
                Chip,
                RowCl,
                RowSlC<R>,
                m![TalkHidden / 64, TalkHidden % 64 / 32, TalkHidden % 32],
            > = unsafe { blended_dm.reshape() };
            let mut out_store: DmTensor<
                bf16,
                Chip,
                RowCl,
                StoreSlC<R>,
                m![TalkHidden % 64 / 32, Tile64 % 32, TalkHidden % 32],
            > = DmTensor::new();
            blended_blk.view().to_dm_view(&mut device.tdma, out_store.view_mut());
            drop(blended_blk);
            out_store.view().to_hbm_view(
                &mut device.tdma,
                $out_blk.view_mut().tile::<m![{ Tiles64<R> }], $c, m![
                    { Tiles64<R> } = $c #{!} ({ Tiles64<R> }),
                    TalkHidden / 32,
                    Tile64,
                    TalkHidden % 32
                ]>($start),
            );
        }};
    }

    let mut out_blk: HbmTensor<bf16, Chip, Blk32<R, TalkHidden>> = HbmTensor::new();
    if const { R::BLOCKS <= 8 } {
        type RowSl<R> = m![{ Tiles64<R> } # 8, Tile64 % 32];
        type StoreSl<R> = m![{ Tiles64<R> } # 8, TalkHidden / 64];

        let tok_dm: DmTensor<bf16, Chip, RowCl, RowSl<R>, m![TalkHidden / 512, TalkHidden % 512]> =
            embed_tokens
                .gather::<m![AsrVocab], m![TalkHidden]>()
                .by_byte_offsets(&tok_byte_off)
                .to_dm(&mut device.tdma);
        let aud_dm: DmTensor<bf16, Chip, RowCl, RowSl<R>, m![TalkHidden / 512, TalkHidden % 512]> =
            audio_embeds
                .gather::<m![AsrAudioBufCap], m![TalkHidden]>()
                .by_byte_offsets(&aud_byte_off)
                .to_dm(&mut device.tdma);
        let aoff_dm: DmTensor<i32, Chip, RowCl, RowSl<R>, m![1 # 8]> =
            aoff_tiled.to_dm(&mut device.tdma);

        let aud_mask_dm: DmTensor<f32, Chip, RowCl, RowSl<R>, m![1 # 8]> = device
            .main
            .begin(aoff_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Greater(-1),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_reinterpret::<f32>()
            .vector_narrow_split::<m![1 # 4], m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(is_aud_guard, 1.0f32))
            .vector_widen_concat::<m![1], m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let tok_mask_dm: DmTensor<f32, Chip, RowCl, RowSl<R>, m![1 # 8]> = device
            .main
            .begin(aud_mask_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![1 # 4], m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
            .vector_fp_binary(FpBinaryOp::AddF, 1.0f32)
            .vector_widen_concat::<m![1], m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let aud_mask_vrf: VrfTensor<f32, Chip, RowCl, RowSl<R>, m![1 # 8]> = device
            .sub
            .begin(aud_mask_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let tok_mask_vrf: VrfTensor<f32, Chip, RowCl, RowSl<R>, m![1 # 8]> = device
            .sub
            .begin(tok_mask_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();

        let mut blended_dm: DmTensor<
            bf16,
            Chip,
            RowCl,
            RowSl<R>,
            m![TalkHidden / 512, TalkHidden % 512],
        > = DmTensor::new();
        #[unroll]
        for q in 0..4 {
            let aud_part_dm: DmTensor<f32, Chip, RowCl, RowSl<R>, m![TalkHidden % 512]> = device
                .main
                .begin(aud_dm.view().tile::<
                    m![TalkHidden / 512],
                    1,
                    m![TalkHidden / 512 = 1 # 4, TalkHidden % 512],
                >(q))
                .fetch::<m![TalkHidden % 512 / 16], m![TalkHidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![TalkHidden % 512 / 4], m![TalkHidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &aud_mask_vrf)
                .vector_widen_concat::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                .vector_final()
                .commit_trim::<m![TalkHidden % 8]>()
                .commit();
            let aud_part_vrf: VrfTensor<f32, Chip, RowCl, RowSl<R>, m![TalkHidden % 512]> = device
                .sub
                .begin(aud_part_dm.view())
                .fetch::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                .collect::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                .to_vrf();
            device
                .main
                .begin(tok_dm.view().tile::<
                    m![TalkHidden / 512],
                    1,
                    m![TalkHidden / 512 = 1 # 4, TalkHidden % 512],
                >(q))
                .fetch::<m![TalkHidden % 512 / 16], m![TalkHidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![TalkHidden % 512 / 4], m![TalkHidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &tok_mask_vrf)
                .vector_fp_binary(FpBinaryOp::AddF, &aud_part_vrf)
                .vector_widen_concat::<m![TalkHidden % 512 / 8], m![TalkHidden % 8]>()
                .vector_final()
                .cast::<bf16, m![TalkHidden % 8 # 16]>()
                .commit_trim::<m![TalkHidden % 8]>()
                .commit_view(blended_dm.view_mut().tile::<
                    m![TalkHidden / 512],
                    1,
                    m![TalkHidden / 512 = 1 #{!} 4, TalkHidden % 512],
                >(q));
        }
        drop(tok_dm);
        drop(aud_dm);

        // SAFETY: `TalkHidden == 32 * 2 * 32`.
        let blended_blk: DmTensor<
            bf16,
            Chip,
            RowCl,
            RowSl<R>,
            m![TalkHidden / 64, TalkHidden % 64 / 32, TalkHidden % 32],
        > = unsafe { blended_dm.reshape() };
        let mut out_store: DmTensor<
            bf16,
            Chip,
            RowCl,
            StoreSl<R>,
            m![TalkHidden % 64 / 32, Tile64 % 32, TalkHidden % 32],
        > = DmTensor::new();
        blended_blk
            .view()
            .to_dm_view(&mut device.tdma, out_store.view_mut());
        drop(blended_blk);
        out_store
            .view()
            .to_hbm_view(&mut device.tdma, out_blk.view_mut());
    } else if const { R::BLOCKS == 10 } {
        assemble_range!(8, 0, out_blk);
        assemble_range!(2, 8, out_blk);
    } else {
        assemble_range!(8, 0, out_blk);
        assemble_range!(4, 8, out_blk);
    }
    out_blk
}

// ============================================================================
// Single-Launch Wave-Sliced 28-Layer Decode + Fused LM Head & Argmax
// ============================================================================

/// Selectively overwrite ONLY the waves with `wave_chunks[w] > c_start_64` in an already-initialized
/// finite 256-key DM buffer (`[TwoChunks, KvChunk128, Head]`) directly from HBM `kv_layer`.
/// When `HALF == 0` or `HALF == 1`, overwrites only that 128-key half (`chunk` is a 128-key chunk);
/// when `HALF == 2`, overwrites all 256 keys (`chunk` is a 256-key chunk).
/// Skipped short waves do ZERO HBM reads and retain their finite Pass-0 BF16 data (masked to
/// `-1e9` -> exact `0.0` probability).
#[allow(clippy::too_many_arguments)]
fn load_decode_kv_256_selective_into<const HALF: usize, const WAVES: usize>(
    device: &mut Device,
    kv_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    dst_w: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoChunks, KvChunk128, Head]>,
    chunk: usize,
    c_start_64: usize,
    wave_chunks: &[usize; 8],
    kv_lanes: usize,
) {
    let kv_256: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            TalkKvHeads,
            AsrWaves8,
            AsrWave8,
            MaxAsrKvChunks256,
            TwoChunks,
            KvChunk128,
            Head
        ],
    > = unsafe { kv_layer.view().reshape() };
    let kv_128: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            TalkKvHeads,
            AsrWaves8,
            AsrWave8,
            MaxAsrKvChunks128,
            KvChunk128,
            Head
        ],
    > = unsafe { kv_layer.view().reshape() };

    macro_rules! load_range {
        ($start:expr, $len:literal) => {
            if const { HALF < 2 } {
                kv_128
                    .tile::<m![AsrWaves8], $len, m![
                        TalkKvHeads,
                        AsrWaves8 = $len # 8,
                        AsrWave8,
                        MaxAsrKvChunks128,
                        KvChunk128,
                        Head
                    ]>($start)
                    .tile::<m![MaxAsrKvChunks128], 1, m![
                        TalkKvHeads,
                        AsrWaves8 = $len # 8,
                        AsrWave8,
                        MaxAsrKvChunks128 = 1 # 8,
                        KvChunk128,
                        Head
                    ]>(chunk)
                    .to_dm_view(
                        &mut device.tdma,
                        dst_w
                            .view_mut()
                            .tile::<m![TwoChunks], 1, m![TwoChunks = 1 #{!} 2, KvChunk128, Head]>(
                                HALF,
                            )
                            .slice_tile::<
                                m![AsrWaves8],
                                $len,
                                m![TalkKvHeads % 4, AsrWaves8 = $len #{!} 8, AsrWave8],
                            >($start),
                    );
            } else {
                kv_256
                    .tile::<m![AsrWaves8], $len, m![
                        TalkKvHeads,
                        AsrWaves8 = $len # 8,
                        AsrWave8,
                        MaxAsrKvChunks256,
                        TwoChunks,
                        KvChunk128,
                        Head
                    ]>($start)
                    .tile::<m![MaxAsrKvChunks256], 1, m![
                        TalkKvHeads,
                        AsrWaves8 = $len # 8,
                        AsrWave8,
                        MaxAsrKvChunks256 = 1 # 4,
                        TwoChunks,
                        KvChunk128,
                        Head
                    ]>(chunk)
                    .to_dm_view(
                        &mut device.tdma,
                        dst_w.view_mut().slice_tile::<
                            m![AsrWaves8],
                            $len,
                            m![TalkKvHeads % 4, AsrWaves8 = $len #{!} 8, AsrWave8],
                        >($start),
                    );
            }
        };
    }

    macro_rules! load_w0_lanes {
        ($lanes:literal) => {
            if const { HALF < 2 } {
                kv_128
                    .tile::<m![AsrWaves8], 1, m![
                        TalkKvHeads,
                        AsrWaves8 = 1 # 8,
                        AsrWave8,
                        MaxAsrKvChunks128,
                        KvChunk128,
                        Head
                    ]>(0)
                    .tile::<m![AsrWave8], $lanes, m![
                        TalkKvHeads,
                        AsrWaves8 = 1 # 8,
                        AsrWave8 = $lanes # 8,
                        MaxAsrKvChunks128,
                        KvChunk128,
                        Head
                    ]>(0)
                    .tile::<m![MaxAsrKvChunks128], 1, m![
                        TalkKvHeads,
                        AsrWaves8 = 1 # 8,
                        AsrWave8 = $lanes # 8,
                        MaxAsrKvChunks128 = 1 # 8,
                        KvChunk128,
                        Head
                    ]>(chunk)
                    .to_dm_view(
                        &mut device.tdma,
                        dst_w
                            .view_mut()
                            .tile::<m![TwoChunks], 1, m![TwoChunks = 1 #{!} 2, KvChunk128, Head]>(
                                HALF,
                            )
                            .slice_tile::<
                                m![AsrWaves8],
                                1,
                                m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8],
                            >(0)
                            .slice_tile::<
                                m![AsrWave8],
                                $lanes,
                                m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8 = $lanes #{!} 8],
                            >(0),
                    );
            } else {
                kv_256
                    .tile::<m![AsrWaves8], 1, m![
                        TalkKvHeads,
                        AsrWaves8 = 1 # 8,
                        AsrWave8,
                        MaxAsrKvChunks256,
                        TwoChunks,
                        KvChunk128,
                        Head
                    ]>(0)
                    .tile::<m![AsrWave8], $lanes, m![
                        TalkKvHeads,
                        AsrWaves8 = 1 # 8,
                        AsrWave8 = $lanes # 8,
                        MaxAsrKvChunks256,
                        TwoChunks,
                        KvChunk128,
                        Head
                    ]>(0)
                    .tile::<m![MaxAsrKvChunks256], 1, m![
                        TalkKvHeads,
                        AsrWaves8 = 1 # 8,
                        AsrWave8 = $lanes # 8,
                        MaxAsrKvChunks256 = 1 # 4,
                        TwoChunks,
                        KvChunk128,
                        Head
                    ]>(chunk)
                    .to_dm_view(
                        &mut device.tdma,
                        dst_w
                            .view_mut()
                            .slice_tile::<
                                m![AsrWaves8],
                                1,
                                m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8],
                            >(0)
                            .slice_tile::<
                                m![AsrWave8],
                                $lanes,
                                m![TalkKvHeads % 4, AsrWaves8 = 1 #{!} 8, AsrWave8 = $lanes #{!} 8],
                            >(0),
                    );
            }
        };
    }

    macro_rules! load_waves_1by1 {
        ($($w:literal),+) => {
            $(
                if wave_chunks[$w] > c_start_64 {
                    load_range!($w, 1);
                }
            )+
        };
    }

    if const { WAVES <= 1 } {
        if kv_lanes <= 1 {
            load_w0_lanes!(1);
        } else if kv_lanes <= 4 {
            load_w0_lanes!(4);
        } else {
            load_range!(0, 1);
        }
    } else if const { WAVES <= 2 } {
        load_waves_1by1!(0, 1);
    } else if const { WAVES <= 4 } {
        load_waves_1by1!(0, 1, 2, 3);
    } else {
        let mut need_count = 0usize;
        #[unroll]
        for w in 0..8 {
            if wave_chunks[w] > c_start_64 {
                need_count += 1;
            }
        }
        if need_count >= 8 {
            if const { HALF < 2 } {
                kv_128
                    .tile::<m![MaxAsrKvChunks128], 1, m![
                        TalkKvHeads,
                        AsrWaves8,
                        AsrWave8,
                        MaxAsrKvChunks128 = 1 # 8,
                        KvChunk128,
                        Head
                    ]>(chunk)
                    .to_dm_view(
                        &mut device.tdma,
                        dst_w
                            .view_mut()
                            .tile::<m![TwoChunks], 1, m![TwoChunks = 1 #{!} 2, KvChunk128, Head]>(
                                HALF,
                            ),
                    );
            } else {
                kv_256
                    .tile::<m![MaxAsrKvChunks256], 1, m![
                        TalkKvHeads,
                        AsrWaves8,
                        AsrWave8,
                        MaxAsrKvChunks256 = 1 # 4,
                        TwoChunks,
                        KvChunk128,
                        Head
                    ]>(chunk)
                    .to_dm_view(&mut device.tdma, dst_w.view_mut());
            }
        } else {
            load_waves_1by1!(0, 1, 2, 3, 4, 5, 6, 7);
        }
    }
}

/// Load Pass-0 (`keys 0..256`) for BOTH K and V into `[TwoChunks, KvChunk128, Head]` DM buffers.
/// - When all active waves need `128..256` (`WAVES == 1` or `wasted_128_256 == 0`), loads all 256
///   keys of K and V in two contiguous TDMAs.
/// - When >=2 waves have `pos <= 127` in a >=4-wave batch (`WAVES >= 4 && wasted_128_256 >= 2`):
///   1. Loads `K[0..128]` and `V[0..128]` for all active waves (`Half 0`).
///   2. Cross-copies `k_buf[0] -> v_buf[1]` via `device.main` (`~1 us`, 100% hidden under `V[0..128]`
///      TDMA!) and `v_buf[0] -> k_buf[1]` (`~1 us`, 100% hidden under `V[128..256]` TDMA!), giving
///      all skipped waves finite non-NaN BF16 data in `Half 1` (masked by `-1e9` -> exact `0.0`
///      prob) at ZERO HBM bandwidth cost!
///   3. Selectively overwrites `v_buf[1]` and `k_buf[1]` with `V[128..256]` and `K[128..256]` ONLY
///      for waves with `wave_chunks[w] > 2`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn load_decode_kv_256_pass0_pair<const WAVES: usize>(
    device: &mut Device,
    k_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    v_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    wasted_128_256: usize,
    wave_chunks: &[usize; 8],
    kv_lanes: usize,
) -> (
    DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoChunks, KvChunk128, Head]>,
    DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoChunks, KvChunk128, Head]>,
) {
    let min_wasted = if const { WAVES <= 2 } { 1usize } else { 2usize };
    if const { WAVES >= 2 } && wasted_128_256 >= min_wasted {
        let mut k_buf: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            AttnSlicesW,
            m![TwoChunks, KvChunk128, Head],
        > = DmTensor::new();
        let mut v_buf: DmTensor<
            bf16,
            Chip,
            AttnCluster,
            AttnSlicesW,
            m![TwoChunks, KvChunk128, Head],
        > = DmTensor::new();
        let k_128: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                TalkKvHeads,
                AsrWaves8,
                AsrWave8,
                MaxAsrKvChunks128,
                KvChunk128,
                Head
            ],
        > = unsafe { k_layer.view().reshape() };
        let v_128: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                TalkKvHeads,
                AsrWaves8,
                AsrWave8,
                MaxAsrKvChunks128,
                KvChunk128,
                Head
            ],
        > = unsafe { v_layer.view().reshape() };
        macro_rules! load_half0 {
            ($src:expr, $dst:expr) => {
                macro_rules! load_w {
                    ($w:literal) => {
                        $src.tile::<m![AsrWaves8], $w, m![
                            TalkKvHeads,
                            AsrWaves8 = $w # 8,
                            AsrWave8,
                            MaxAsrKvChunks128,
                            KvChunk128,
                            Head
                        ]>(0)
                        .tile::<m![MaxAsrKvChunks128], 1, m![
                            TalkKvHeads,
                            AsrWaves8 = $w # 8,
                            AsrWave8,
                            MaxAsrKvChunks128 = 1 # 8,
                            KvChunk128,
                            Head
                        ]>(0)
                        .to_dm_view(
                            &mut device.tdma,
                            $dst.view_mut()
                                .tile::<m![TwoChunks], 1, m![TwoChunks = 1 #{!} 2, KvChunk128, Head]>(
                                    0,
                                )
                                .slice_tile::<
                                    m![AsrWaves8],
                                    $w,
                                    m![TalkKvHeads % 4, AsrWaves8 = $w #{!} 8, AsrWave8],
                                >(0),
                        );
                    };
                }
                if const { WAVES <= 2 } {
                    load_w!(2);
                } else if const { WAVES <= 4 } {
                    load_w!(4);
                } else {
                    $src.tile::<m![MaxAsrKvChunks128], 1, m![
                        TalkKvHeads,
                        AsrWaves8,
                        AsrWave8,
                        MaxAsrKvChunks128 = 1 # 8,
                        KvChunk128,
                        Head
                    ]>(0)
                    .to_dm_view(
                        &mut device.tdma,
                        $dst.view_mut()
                            .tile::<m![TwoChunks], 1, m![TwoChunks = 1 #{!} 2, KvChunk128, Head]>(
                                0,
                            ),
                    );
                }
            };
        }
        // 1. Issue K[0..128] and V[0..128] back-to-back on TDMA.
        load_half0!(k_128, k_buf);
        load_half0!(v_128, v_buf);
        // 2. While V[0..128] streams from HBM, cross-copy finite k_buf[0] -> v_buf[1] on device.main!
        device
            .main
            .begin(
                k_buf
                    .view()
                    .tile::<m![TwoChunks], 1, m![TwoChunks = 1 # 2, KvChunk128, Head]>(0),
            )
            .fetch::<m![KvChunk128, Head / 16], m![Head % 16]>()
            .collect::<m![KvChunk128, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit_view(
                v_buf
                    .view_mut()
                    .tile::<m![TwoChunks], 1, m![TwoChunks = 1 #{!} 2, KvChunk128, Head]>(1),
            );
        // 3. Queue V[128..256] selective TDMA right behind V[0..128] (ZERO TDMA bubble!).
        load_decode_kv_256_selective_into::<1, WAVES>(
            device,
            v_layer,
            &mut v_buf,
            1,
            2,
            wave_chunks,
            kv_lanes,
        );
        // 4. While V[128..256] streams, cross-copy finite v_buf[0] -> k_buf[1] on device.main!
        device
            .main
            .begin(
                v_buf
                    .view()
                    .tile::<m![TwoChunks], 1, m![TwoChunks = 1 # 2, KvChunk128, Head]>(0),
            )
            .fetch::<m![KvChunk128, Head / 16], m![Head % 16]>()
            .collect::<m![KvChunk128, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit_view(
                k_buf
                    .view_mut()
                    .tile::<m![TwoChunks], 1, m![TwoChunks = 1 #{!} 2, KvChunk128, Head]>(1),
            );
        // 5. Queue K[128..256] selective TDMA right behind V[128..256].
        load_decode_kv_256_selective_into::<1, WAVES>(
            device,
            k_layer,
            &mut k_buf,
            1,
            2,
            wave_chunks,
            kv_lanes,
        );
        (k_buf, v_buf)
    } else {
        let k_buf: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoChunks, KvChunk128, Head]> = unsafe {
            load_decode_kv_chunk_k_waves::<KvChunk256, MaxAsrKvChunks256, WAVES>(
                device, k_layer, 0, kv_lanes,
            )
            .reshape()
        };
        let v_buf: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoChunks, KvChunk128, Head]> = unsafe {
            load_decode_kv_chunk_k_waves::<KvChunk256, MaxAsrKvChunks256, WAVES>(
                device, v_layer, 0, kv_lanes,
            )
            .reshape()
        };
        (k_buf, v_buf)
    }
}

/// Selectively prefetch pass `c256 >= 1` (`256*c256 .. 256*(c256+1)`) into `dst_w`.
/// When `active_chunks <= 4*c256 + 2`, reads ONLY the lower 128 keys (`HALF = 0`); upper 128 keys
/// retain finite Pass-0 data (masked to `-1e9` -> exact `0.0` prob).
#[allow(clippy::too_many_arguments)]
fn load_decode_kv_256_next_selective_into<const WAVES: usize>(
    device: &mut Device,
    kv_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    dst_w: &mut DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TwoChunks, KvChunk128, Head]>,
    c256: usize,
    active_chunks: usize,
    wave_chunks: &[usize; 8],
    kv_lanes: usize,
) {
    let c_start_64 = 4 * c256;
    if active_chunks <= c_start_64 + 2 {
        load_decode_kv_256_selective_into::<0, WAVES>(
            device,
            kv_layer,
            dst_w,
            2 * c256,
            c_start_64,
            wave_chunks,
            kv_lanes,
        );
    } else {
        load_decode_kv_256_selective_into::<2, WAVES>(
            device,
            kv_layer,
            dst_w,
            c256,
            c_start_64,
            wave_chunks,
            kv_lanes,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_asr_decode_layer<W: DecodeWaveLayout, const WAVES: usize, N>(
    model: &FastAsrDecoder,
    device: &mut Device,
    kv: &mut AsrKv,
    l: usize,
    h: HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    h_res_dm: DecodeResDm<W>,
    qkv_w: AsrQkvWeightDm,
    cos_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
    sin_dm: &DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]>,
    mask_1024: &DmTensor<f32, Chip, AttnCluster, AttnSlicesW, m![MaxAsrKvChunks256, KvChunk256]>,
    sl464_norms: &HoistedSl464Norms,
    head_norms: &HoistedHeadNorms<AttnSlices>,
    kv_offsets: &PreparedDecodeKvOffsets<'_>,
    active_chunks: usize,
    wave_chunks: &[usize; 8],
    wasted_128_256: usize,
    kv_lanes: usize,
    prefetch_next: impl FnOnce(&mut Device) -> N,
) -> (
    HbmTensor<bf16, Chip, BlkW32<W, TalkHidden>>,
    DecodeResDm<W>,
    N,
) {
    let layer = &model.layers[l];
    // Zero-idle-gap 6-stage 1-to-1 weight prefetch pipeline with fused in-DM RMSNorm + 100%
    // in-DM Q/K/V (2 intra-cluster DM remaps, ZERO HBM QKV write/reads!):
    //   1. norm_qkv   -> o_w           (overlaps rms_norm1 + qkv)
    //   2. in-DM Q/KV -> g0_w          (overlaps head_norm_rope Q + K)
    //   3. attend     -> g1_w          (overlaps attend_chunk_first + per-wave tail + finalize)
    //   4. o_proj     -> g2_w          (overlaps o_proj + residual)
    //   5. norm_swiglu-> down_w        (overlaps rms_norm2 + all 3 SwiGLU thirds!)
    //   6. down_proj  -> prefetch_next (overlaps down_proj + residual -> next_qkv_w / lm_pass0_w!)
    let in_norm_w = sl464_norms.in_view(l);
    let (q_dm_in, k_dm_1d_in, v_dm_1d, o_w) =
        qkv_run_staged_waves::<W, WAVES, _>(&layer.qkv_proj, device, qkv_w, &h, &in_norm_w, |d| {
            layer.o_proj.stage_weight(d)
        });
    let g0_w = layer.gate_up[0].stage_weight(device);

    let cos_vrf = load_rope_vrf_8pe(device, cos_dm);
    let sin_vrf = load_rope_vrf_8pe(device, sin_dm);
    let q_w_dm = head_norms.q_view(l);
    let k_w_dm = head_norms.k_view(l);
    let q_dm = head_norm_rope_dm_hoisted::<m![TalkGroups], AttnSlices>(
        device, q_dm_in, &q_w_dm, &cos_vrf, &sin_vrf,
    );
    let k_dm_in: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![1, Head]> =
        unsafe { k_dm_1d_in.reshape() };
    let k_dm = head_norm_rope_dm_hoisted::<m![1], AttnSlices>(
        device, k_dm_in, &k_w_dm, &cos_vrf, &sin_vrf,
    );
    drop(cos_vrf);
    drop(sin_vrf);
    let k_dm_1d: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]> =
        unsafe { k_dm.view().reshape() };
    scatter_kv_decode_waves::<WAVES>(
        device,
        &mut kv.k[l],
        &mut kv.v[l],
        k_dm_1d,
        v_dm_1d.view(),
        kv_offsets,
        kv_lanes,
    );

    let q_dm_w: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TalkGroups, Head]> =
        unsafe { q_dm.reshape() };

    let mask_64_all: DmTensorView<
        '_,
        f32,
        Chip,
        AttnCluster,
        AttnSlicesW,
        m![MaxAsrKvChunks, KvChunk],
    > = unsafe { mask_1024.view().reshape() };
    let mask_128_all: DmTensorView<
        '_,
        f32,
        Chip,
        AttnCluster,
        AttnSlicesW,
        m![MaxAsrKvChunks128, KvChunk128],
    > = unsafe { mask_1024.view().reshape() };

    let (attn_out_dm_w, g1_w) = if active_chunks <= 1 {
        let k0: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![KvChunk, Head]> = unsafe {
            load_decode_kv_chunk_k_waves::<KvChunk, MaxAsrKvChunks, WAVES>(
                device, &kv.k[l], 0, kv_lanes,
            )
            .reshape()
        };
        let v0: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![KvChunk, Head]> = unsafe {
            load_decode_kv_chunk_k_waves::<KvChunk, MaxAsrKvChunks, WAVES>(
                device, &kv.v[l], 0, kv_lanes,
            )
            .reshape()
        };
        let g1_w = layer.gate_up[1].stage_weight(device);
        let m0 = mask_64_all.tile::<m![MaxAsrKvChunks], 1, m![MaxAsrKvChunks = 1 # 16, KvChunk]>(0);
        let s0 = attend_decode_qk::<KvChunk, AttnSlicesW, _>(device, &q_dm_w, k0.view(), m0);
        drop(k0);
        let (_r_max, r_sum, acc) =
            attend_decode_pv_first::<KvChunk, AttnSlicesW>(device, s0, v0.view());
        drop(v0);
        (
            finalize_attend_dm_g::<TalkGroups, AttnSlicesW>(device, &r_sum, &acc),
            g1_w,
        )
    } else if active_chunks <= 2 {
        let k0: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![KvChunk128, Head]> = unsafe {
            load_decode_kv_chunk_k_waves::<KvChunk128, MaxAsrKvChunks128, WAVES>(
                device, &kv.k[l], 0, kv_lanes,
            )
            .reshape()
        };
        let v0: DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![KvChunk128, Head]> = unsafe {
            load_decode_kv_chunk_k_waves::<KvChunk128, MaxAsrKvChunks128, WAVES>(
                device, &kv.v[l], 0, kv_lanes,
            )
            .reshape()
        };
        let g1_w = layer.gate_up[1].stage_weight(device);
        let m0 = mask_128_all
            .tile::<m![MaxAsrKvChunks128], 1, m![MaxAsrKvChunks128 = 1 # 8, KvChunk128]>(0);
        let s0 = attend_decode_qk::<KvChunk128, AttnSlicesW, _>(device, &q_dm_w, k0.view(), m0);
        drop(k0);
        let (_r_max, r_sum, acc) =
            attend_decode_pv_first::<KvChunk128, AttnSlicesW>(device, s0, v0.view());
        drop(v0);
        (
            finalize_attend_dm_g::<TalkGroups, AttnSlicesW>(device, &r_sum, &acc),
            g1_w,
        )
    } else if active_chunks <= 4 {
        let (k0, v0) = load_decode_kv_256_pass0_pair::<WAVES>(
            device,
            &kv.k[l],
            &kv.v[l],
            wasted_128_256,
            wave_chunks,
            kv_lanes,
        );
        let g1_w = layer.gate_up[1].stage_weight(device);
        let m0 = mask_1024
            .view()
            .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>(0);
        let s0 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
            device,
            &q_dm_w,
            unsafe { k0.view().reshape() },
            m0,
        );
        drop(k0);
        let (_r_max, r_sum, acc) =
            attend_decode_pv_first::<KvChunk256, AttnSlicesW>(device, s0, unsafe {
                v0.view().reshape()
            });
        drop(v0);
        (
            finalize_attend_dm_g::<TalkGroups, AttnSlicesW>(device, &r_sum, &acc),
            g1_w,
        )
    } else {
        // Unified Selective-Pass-0 + Selective-Half `KvChunk256` K/V ping-pong pipeline for ALL
        // `pos >= 256` (uniform AND mixed batches!):
        // - Pass 0 (`0..256`) loads `128..256` ONLY for waves with `wave_chunks[w] > 2`.
        // - Pass `c >= 1` selectively overwrites `k_buf` while `pv(c-1)` runs and `v_buf` while
        //   `qk(c)` runs (and skips upper 128 keys when `active_chunks <= 4*c + 2`).
        // - `g1_w` is staged right before `qk(last)` so it overlaps with `qk + pv + finalize`!
        let (mut k_buf, mut v_buf) = load_decode_kv_256_pass0_pair::<WAVES>(
            device,
            &kv.k[l],
            &kv.v[l],
            wasted_128_256,
            wave_chunks,
            kv_lanes,
        );
        let m0 = mask_1024
            .view()
            .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>(0);
        let s0 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
            device,
            &q_dm_w,
            unsafe { k_buf.view().reshape() },
            m0,
        );
        load_decode_kv_256_next_selective_into::<WAVES>(
            device,
            &kv.k[l],
            &mut k_buf,
            1,
            active_chunks,
            wave_chunks,
            kv_lanes,
        );
        let (r_max, r_sum, acc) =
            attend_decode_pv_first::<KvChunk256, AttnSlicesW>(device, s0, unsafe {
                v_buf.view().reshape()
            });
        load_decode_kv_256_next_selective_into::<WAVES>(
            device,
            &kv.v[l],
            &mut v_buf,
            1,
            active_chunks,
            wave_chunks,
            kv_lanes,
        );

        let m1 = mask_1024
            .view()
            .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>(1);
        let (r_sum, acc, g1_w) = if active_chunks <= 8 {
            let g1_w = layer.gate_up[1].stage_weight(device);
            let s1 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                device,
                &q_dm_w,
                unsafe { k_buf.view().reshape() },
                m1,
            );
            drop(k_buf);
            let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                device,
                s1,
                unsafe { v_buf.view().reshape() },
                r_max,
                r_sum,
                acc,
            );
            drop(r_max);
            drop(v_buf);
            (r_sum, acc, g1_w)
        } else {
            let s1 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                device,
                &q_dm_w,
                unsafe { k_buf.view().reshape() },
                m1,
            );
            load_decode_kv_256_next_selective_into::<WAVES>(
                device,
                &kv.k[l],
                &mut k_buf,
                2,
                active_chunks,
                wave_chunks,
                kv_lanes,
            );
            let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                device,
                s1,
                unsafe { v_buf.view().reshape() },
                r_max,
                r_sum,
                acc,
            );
            load_decode_kv_256_next_selective_into::<WAVES>(
                device,
                &kv.v[l],
                &mut v_buf,
                2,
                active_chunks,
                wave_chunks,
                kv_lanes,
            );
            let m2 = mask_1024
                .view()
                .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>(2);
            if active_chunks <= 12 {
                let g1_w = layer.gate_up[1].stage_weight(device);
                let s2 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                    device,
                    &q_dm_w,
                    unsafe { k_buf.view().reshape() },
                    m2,
                );
                drop(k_buf);
                let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                    device,
                    s2,
                    unsafe { v_buf.view().reshape() },
                    r_max,
                    r_sum,
                    acc,
                );
                drop(r_max);
                drop(v_buf);
                (r_sum, acc, g1_w)
            } else {
                let s2 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                    device,
                    &q_dm_w,
                    unsafe { k_buf.view().reshape() },
                    m2,
                );
                load_decode_kv_256_next_selective_into::<WAVES>(
                    device,
                    &kv.k[l],
                    &mut k_buf,
                    3,
                    active_chunks,
                    wave_chunks,
                    kv_lanes,
                );
                let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                    device,
                    s2,
                    unsafe { v_buf.view().reshape() },
                    r_max,
                    r_sum,
                    acc,
                );
                load_decode_kv_256_next_selective_into::<WAVES>(
                    device,
                    &kv.v[l],
                    &mut v_buf,
                    3,
                    active_chunks,
                    wave_chunks,
                    kv_lanes,
                );
                let m3 = mask_1024
                    .view()
                    .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>(3);
                let g1_w = layer.gate_up[1].stage_weight(device);
                let s3 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                    device,
                    &q_dm_w,
                    unsafe { k_buf.view().reshape() },
                    m3,
                );
                drop(k_buf);
                let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                    device,
                    s3,
                    unsafe { v_buf.view().reshape() },
                    r_max,
                    r_sum,
                    acc,
                );
                drop(r_max);
                drop(v_buf);
                (r_sum, acc, g1_w)
            }
        };
        (
            finalize_attend_dm_g::<TalkGroups, AttnSlicesW>(device, &r_sum, &acc),
            g1_w,
        )
    };
    drop(q_dm_w);
    let attn_out_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![TalkGroups, Head]> =
        unsafe { attn_out_dm_w.reshape() };
    let attn_out = store_attn_decode_waves::<W, WAVES>(device, attn_out_dm);

    let (h_mid, h_mid_res_dm, g2_w) = residual_out4in64_waves::<TalkQueries, W, WAVES, _>(
        &layer.o_proj,
        device,
        o_w,
        &attn_out,
        h_res_dm,
        |d| layer.gate_up[2].stage_weight(d),
    );
    drop(h);
    let post_norm_w = sl464_norms.post_view(l);
    let (act, down_w) = swiglu_run_three_thirds_waves::<W, WAVES, _>(
        device,
        g0_w,
        g1_w,
        g2_w,
        &h_mid,
        &post_norm_w,
        |d| layer.down_proj.stage_weight(d),
    );
    drop(h_mid);
    residual_out4in64_waves::<TalkInter, W, WAVES, _>(
        &layer.down_proj,
        device,
        down_w,
        &act,
        h_mid_res_dm,
        prefetch_next,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_asr_decode_all_layers<W: DecodeWaveLayout, const WAVES: usize>(
    model: &FastAsrDecoder,
    device: &mut Device,
    kv: &mut AsrKv,
    token_ids: &HbmTensor<i32, Chip, m![AsrBatch]>,
    positions: &HbmTensor<i32, Chip, m![AsrBatch]>,
    rope_offsets: &HbmTensor<i32, Chip, m![AsrBatch]>,
    kv_write_offsets: &HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
    active_chunks_t: &HbmTensor<i32, Chip, m![1]>,
    kv_lanes_t: &HbmTensor<i32, Chip, m![1]>,
    wave_chunks_ts: &Slice<HbmTensor<i32, Chip, m![1]>>,
) -> HbmTensor<i32, Chip, m![AsrBatch]> {
    let active_chunks = active_chunks_t.extent::<m![17]>();
    let kv_lanes = kv_lanes_t.extent::<m![9]>();
    let wave_chunks: [usize; 8] = [
        if const { 0 < WAVES } {
            wave_chunks_ts[0].extent::<m![17]>()
        } else {
            0
        },
        if const { 1 < WAVES } {
            wave_chunks_ts[1].extent::<m![17]>()
        } else {
            0
        },
        if const { 2 < WAVES } {
            wave_chunks_ts[2].extent::<m![17]>()
        } else {
            0
        },
        if const { 3 < WAVES } {
            wave_chunks_ts[3].extent::<m![17]>()
        } else {
            0
        },
        if const { 4 < WAVES } {
            wave_chunks_ts[4].extent::<m![17]>()
        } else {
            0
        },
        if const { 5 < WAVES } {
            wave_chunks_ts[5].extent::<m![17]>()
        } else {
            0
        },
        if const { 6 < WAVES } {
            wave_chunks_ts[6].extent::<m![17]>()
        } else {
            0
        },
        if const { 7 < WAVES } {
            wave_chunks_ts[7].extent::<m![17]>()
        } else {
            0
        },
    ];
    let mut wasted_128_256 = 0usize;
    #[unroll]
    for w in 0..WAVES {
        if wave_chunks[w] <= 2 {
            wasted_128_256 += 1;
        }
    }

    let cos_tmp: DmTensor<bf16, Chip, m![1 # 2], m![AsrBatch # 256], m![HalfHead]> = model
        .rope_cos
        .view()
        .gather::<m![AsrKvCap], m![HalfHead]>()
        .by_byte_offsets(rope_offsets)
        .to_dm(&mut device.tdma);
    let sin_tmp: DmTensor<bf16, Chip, m![1 # 2], m![AsrBatch # 256], m![HalfHead]> = model
        .rope_sin
        .view()
        .gather::<m![AsrKvCap], m![HalfHead]>()
        .by_byte_offsets(rope_offsets)
        .to_dm(&mut device.tdma);
    let cos_rows: HbmTensor<bf16, Chip, m![AsrBatch, HalfHead]> = cos_tmp.to_hbm(&mut device.tdma);
    let sin_rows: HbmTensor<bf16, Chip, m![AsrBatch, HalfHead]> = sin_tmp.to_hbm(&mut device.tdma);
    let cos_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]> =
        cos_rows.to_dm(&mut device.tdma);
    let sin_dm: DmTensor<bf16, Chip, AttnCluster, AttnSlices, m![HalfHead]> =
        sin_rows.to_dm(&mut device.tdma);
    let pos_dm_s: DmTensor<i32, Chip, AttnCluster, AttnSlices, m![1 # 8]> =
        positions.to_dm(&mut device.tdma);
    let pos_dm: DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![1 # 8]> =
        unsafe { pos_dm_s.reshape() };
    let offsets_256: DmTensor<i32, Chip, AttnCluster, AttnSlicesW, m![KvChunk256]> =
        model.chunk_offsets_256.to_dm(&mut device.tdma);
    let mask_1024 = build_decode_mask_1024(device, &pos_dm, &offsets_256, active_chunks);
    drop(pos_dm);
    drop(offsets_256);

    let sl464_norms = HoistedSl464Norms::load(model, device);
    let head_norms = HoistedHeadNorms::<AttnSlices>::load(model, device);
    let kv_offsets = PreparedDecodeKvOffsets::prepare::<WAVES>(device, kv_write_offsets, kv_lanes);

    let mut h = gather_embed_decode_waves::<W, WAVES>(device, &model.embed_tokens, token_ids);
    let mut h_res_dm = load_decode_res_dm_waves::<W, WAVES>(device, &h);
    let mut qkv_w = model.layers[0].qkv_proj.stage_weight(device);

    for l in 0..TalkLayers::SIZE - 1 {
        let (h_next, h_next_res_dm, next_qkv_w) = run_asr_decode_layer::<W, WAVES, _>(
            model,
            device,
            kv,
            l,
            h,
            h_res_dm,
            qkv_w,
            &cos_dm,
            &sin_dm,
            &mask_1024,
            &sl464_norms,
            &head_norms,
            &kv_offsets,
            active_chunks,
            &wave_chunks,
            wasted_128_256,
            kv_lanes,
            |d| model.layers[l + 1].qkv_proj.stage_weight(d),
        );
        h = h_next;
        h_res_dm = h_next_res_dm;
        qkv_w = next_qkv_w;
    }
    let (h_last, _h_last_res_dm, lm_pass0_w) = run_asr_decode_layer::<W, WAVES, _>(
        model,
        device,
        kv,
        TalkLayers::SIZE - 1,
        h,
        h_res_dm,
        qkv_w,
        &cos_dm,
        &sin_dm,
        &mask_1024,
        &sl464_norms,
        &head_norms,
        &kv_offsets,
        active_chunks,
        &wave_chunks,
        wasted_128_256,
        kv_lanes,
        |d| model.lm_head.stage_pass(d, 0),
    );
    drop(_h_last_res_dm);

    let h_norm_blk = rms_norm_blkw32_to_blk::<W, WAVES>(device, &h_last, &model.norm);
    model
        .lm_head
        .run_waves_staged::<WAVES>(device, lm_pass0_w, &h_norm_blk)
}

// ============================================================================
// Multi-Clip Tightly Packed Prefill (`R = 64, 128, 256, 512`) + Fused Step-0 Argmax
// ============================================================================

/// Attend one 64-row prefill block against `AsrKv`:
/// - `slot < AsrBatch::SIZE`: 1-slot homogeneous `KvSplitSlices` broadcast (`256 KB/chunk`).
/// - `slot >= AsrBatch::SIZE && slot_b < AsrBatch::SIZE`: 2-clip mixed-block `KvSplitSlices`
///   broadcast fast path (`16x` less HBM than `gather_k/v`!) blended bit-exactly in DM by `is_b`.
/// - Otherwise (3+ clips in one 64-row block): double-buffered per-row `gather` fallback.
#[allow(clippy::too_many_arguments)]
fn attend_asr_prefill_block<R: PrefillShape, N>(
    device: &mut Device,
    k_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    v_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    q_dm: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]>,
    pos_all_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, 1 # 8]>,
    mixed_is_a_all_dm: &DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![{ Tiles64<R> }, 1 # 8],
    >,
    mixed_is_b_all_dm: &DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![{ Tiles64<R> }, 1 # 8],
    >,
    block_idx: usize,
    consts: &HoistedAsrAttnConsts<PrefillAttnSlices>,
    slot: usize,
    active_chunks: usize,
    mixed_slot_a: usize,
    mixed_slot_b: usize,
    mixed_chunks_a: usize,
    mixed_chunks_b: usize,
    kv_read_offsets: &Slice<HbmTensor<i32, Chip, m![TalkKvHeads, PrefillQBatch]>>,
    read_base: usize,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]>,
    N,
) {
    if slot < AsrBatch::SIZE {
        attend_asr_prefill_group::<R, AttnG1, TalkGroups, AttnGroup1, _>(
            device,
            k_layer,
            v_layer,
            q_dm.view(),
            pos_all_dm,
            block_idx,
            consts,
            slot,
            active_chunks,
            prefetch,
        )
    } else if mixed_slot_b < AsrBatch::SIZE {
        let q_trf: TrfTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![TalkGroups # 8],
            m![Head / 16, Head % 16 # 16],
        > = device
            .sub
            .begin(q_dm.view())
            .fetch::<m![TalkGroups # 8, Head / 16], m![Head % 16]>()
            .collect::<m![TalkGroups # 8, Head / 16], m![Head % 16 # 16]>()
            .to_trf();
        let (out_a, ()) = attend_asr_prefill_group_trf::<R, AttnG1, TalkGroups, AttnGroup1, _>(
            device,
            k_layer,
            v_layer,
            &q_trf,
            pos_all_dm,
            block_idx,
            consts,
            mixed_slot_a,
            mixed_chunks_a,
            |_| (),
        );
        let (out_b, next) = attend_asr_prefill_group_trf::<R, AttnG1, TalkGroups, AttnGroup1, _>(
            device,
            k_layer,
            v_layer,
            &q_trf,
            pos_all_dm,
            block_idx,
            consts,
            mixed_slot_b,
            mixed_chunks_b,
            prefetch,
        );
        drop(q_trf);
        let is_a_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = device
            .sub
            .begin(mixed_is_a_all_dm.view().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                1 # 8
            ]>(block_idx))
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let is_b_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = device
            .sub
            .begin(mixed_is_b_all_dm.view().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                1 # 8
            ]>(block_idx))
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let a_scaled_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![TalkGroups, Head]> =
            device
                .main
                .begin(out_a.view())
                .fetch::<m![TalkGroups, Head / 16], m![Head % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![TalkGroups, Head / 8], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![TalkGroups, Head / 4], m![Head % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &is_a_vrf)
                .vector_widen_concat::<m![TalkGroups, Head / 8], m![Head % 8]>()
                .vector_final()
                .commit_trim::<m![Head % 8]>()
                .commit();
        drop(is_a_vrf);
        let a_scaled_vrf: VrfTensor<
            f32,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![TalkGroups, Head],
        > = device
            .sub
            .begin(a_scaled_dm.view())
            .fetch::<m![TalkGroups, Head / 8], m![Head % 8]>()
            .collect::<m![TalkGroups, Head / 8], m![Head % 8]>()
            .to_vrf();
        let blended = device
            .main
            .begin(out_b.view())
            .fetch::<m![TalkGroups, Head / 16], m![Head % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![TalkGroups, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![TalkGroups, Head / 4], m![Head % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &is_b_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &a_scaled_vrf)
            .vector_widen_concat::<m![TalkGroups, Head / 8], m![Head % 8]>()
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit();
        (blended, next)
    } else {
        let pos_tile = pos_all_dm.view().tile::<m![{ Tiles64<R> }], 1, m![
            { Tiles64<R> } = 1 # ({ Tiles64<R> }),
            1 # 8
        ]>(block_idx);
        let k_chunks: HbmTensorView<'_, bf16, Chip, m![AsrKvChunksTotal, KvChunk, Head]> =
            unsafe { k_layer.view().reshape() };
        let v_chunks: HbmTensorView<'_, bf16, Chip, m![AsrKvChunksTotal, KvChunk, Head]> =
            unsafe { v_layer.view().reshape() };
        let gather_k = |dev: &mut Device,
                        c: usize|
         -> DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![KvChunk, Head],
        > {
            let read_off = &kv_read_offsets[read_base + c];
            k_chunks
                .clone()
                .gather::<m![AsrKvChunksTotal], m![KvChunk, Head]>()
                .by_byte_offsets(read_off)
                .to_dm(&mut dev.tdma)
        };
        let gather_v = |dev: &mut Device,
                        c: usize|
         -> DmTensor<
            bf16,
            Chip,
            AttnCluster,
            PrefillAttnSlices,
            m![KvChunk, Head],
        > {
            let read_off = &kv_read_offsets[read_base + c];
            v_chunks
                .clone()
                .gather::<m![AsrKvChunksTotal], m![KvChunk, Head]>()
                .by_byte_offsets(read_off)
                .to_dm(&mut dev.tdma)
        };
        let k0 = gather_k(device, 0);
        let v0 = gather_v(device, 0);
        if active_chunks <= 1 {
            let next = prefetch(device);
            let (_r_max, r_sum, acc, _diff_dm) =
                attend_chunk_first(device, q_dm, k0, v0, pos_tile, &consts.offsets_dm);
            (
                finalize_attend_dm_g::<TalkGroups, _>(device, &r_sum, &acc),
                next,
            )
        } else {
            let mut k_cur = gather_k(device, 1);
            let mut v_cur = gather_v(device, 1);
            let (mut r_max, mut r_sum, mut acc, mut diff_dm) =
                attend_chunk_first(device, q_dm, k0, v0, pos_tile, &consts.offsets_dm);
            let last_c = active_chunks - 1;
            for c in 1..last_c {
                let k_next = gather_k(device, c + 1);
                let v_next = gather_v(device, c + 1);
                attend_chunk_next(
                    device,
                    q_dm,
                    k_cur,
                    v_cur,
                    &mut diff_dm,
                    &mut r_max,
                    &mut r_sum,
                    &mut acc,
                );
                k_cur = k_next;
                v_cur = v_next;
            }
            let next = prefetch(device);
            attend_chunk_next(
                device,
                q_dm,
                k_cur,
                v_cur,
                &mut diff_dm,
                &mut r_max,
                &mut r_sum,
                &mut acc,
            );
            (
                finalize_attend_dm_g::<TalkGroups, _>(device, &r_sum, &acc),
                next,
            )
        }
    }
}

/// Convert block-contiguous `Blk32<R, TalkHidden>` to row-major `[R, TalkHidden]` once at prefill
/// exit in ONE full-burst intra-cluster DM transpose (`2KB` reads -> `4KB` row-major writes) so
/// `Gather` can extract the `<= 16` final-prompt rows for fused LM head + argmax.
fn blk_to_rowmajor<R: PrefillShape>(
    device: &mut Device,
    input: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
) -> HbmTensor<bf16, Chip, m![R, TalkHidden]> {
    type Cl = m![Tile64 / 32];
    let mut out_tiled: HbmTensor<bf16, Chip, m![{ Tiles64<R> }, Tile64, TalkHidden]> =
        HbmTensor::new();
    if const { R::BLOCKS <= 8 } {
        type InSl<R> = m![{ Tiles64<R> } # 8, TalkHidden / 64];
        type OutSl<R> = m![{ Tiles64<R> } # 8, Tile64 % 32];
        let in_dm: DmTensor<
            bf16,
            Chip,
            Cl,
            InSl<R>,
            m![TalkHidden % 64 / 32, Tile64 % 32, TalkHidden % 32],
        > = input.to_dm(&mut device.tdma);
        let mut rm_dm: DmTensor<
            bf16,
            Chip,
            Cl,
            OutSl<R>,
            m![TalkHidden / 64, TalkHidden % 64 / 32, TalkHidden % 32],
        > = DmTensor::new();
        in_dm.view().to_dm_view(&mut device.tdma, rm_dm.view_mut());
        drop(in_dm);
        let rm_flat: DmTensor<bf16, Chip, Cl, OutSl<R>, m![TalkHidden]> =
            unsafe { rm_dm.reshape() };
        rm_flat
            .view()
            .to_hbm_view(&mut device.tdma, out_tiled.view_mut());
    } else {
        macro_rules! convert_range {
            ($c:literal, $start:expr) => {{
                type InSlC<R> = m![{ Tiles64<R> } = $c # 8, TalkHidden / 64];
                type OutSlC<R> = m![{ Tiles64<R> } = $c # 8, Tile64 % 32];
                let in_dm: DmTensor<
                    bf16,
                    Chip,
                    Cl,
                    InSlC<R>,
                    m![TalkHidden % 64 / 32, Tile64 % 32, TalkHidden % 32],
                > = input
                    .view()
                    .tile::<m![{ Tiles64<R> }], $c, m![
                        { Tiles64<R> } = $c # ({ Tiles64<R> }),
                        TalkHidden / 32,
                        Tile64,
                        TalkHidden % 32
                    ]>($start)
                    .to_dm(&mut device.tdma);
                let mut rm_dm: DmTensor<
                    bf16,
                    Chip,
                    Cl,
                    OutSlC<R>,
                    m![TalkHidden / 64, TalkHidden % 64 / 32, TalkHidden % 32],
                > = DmTensor::new();
                in_dm.view().to_dm_view(&mut device.tdma, rm_dm.view_mut());
                drop(in_dm);
                let rm_flat: DmTensor<bf16, Chip, Cl, OutSlC<R>, m![TalkHidden]> =
                    unsafe { rm_dm.reshape() };
                rm_flat.view().to_hbm_view(
                    &mut device.tdma,
                    out_tiled.view_mut().tile::<m![{ Tiles64<R> }], $c, m![
                        { Tiles64<R> } = $c #{!} ({ Tiles64<R> }),
                        Tile64,
                        TalkHidden
                    ]>($start),
                );
            }};
        }
        convert_range!(8, 0);
        if const { R::BLOCKS == 10 } {
            convert_range!(2, 8);
        } else {
            convert_range!(4, 8);
        }
    }
    unsafe { out_tiled.reshape() }
}

/// Zero-switch `Sl = [4, 64]` fused in-DM `RMSNorm` + 8x-systolic prefill QKV projection
/// (`W`-in-DM / `X`-in-TRF) over `Blk32<R, TalkHidden>` -> `Blk<R, TalkQkv>` with late prefetch.
fn prefill_qkv_staged<R: PrefillShape, N>(
    device: &mut Device,
    w_dm: AsrQkvWeightDm,
    input: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    norm_w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        Sl464Cl<TalkQkv>,
        Sl464Sl<TalkQkv>,
        m![TalkLayers = 1 # 28, TalkHidden % 32],
    >,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk<R, TalkQkv>>, N) {
    type Cl = Sl464Cl<TalkQkv>;
    type Sl = Sl464Sl<TalkQkv>;
    type Kept = m![TalkQkv % ({ HalfOf<TalkQkv> }) / 64, Tile64 / 32, Tile64 % 32 / 8];
    type XDm = DmTensor<bf16, Chip, Cl, Sl, m![Tile64, TalkHidden % 32]>;
    type XTrf = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![Tile64 % 8],
        m![
            TalkHidden % 32 / 4,
            Tile64 / 32,
            Tile64 % 32 / 8,
            TalkHidden % 4
        ],
    >;

    let normed_hbm: Option<HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>> = if const { R::BLOCKS >= 2 }
    {
        Some(rms_norm_prefill_blk32_hoisted::<R, TalkQkv>(
            device, input, norm_w_dm,
        ))
    } else {
        None
    };
    let x_tiled = match normed_hbm.as_ref() {
        Some(t) => t.view(),
        None => input.view(),
    };
    let mut out_tiled: HbmTensor<bf16, Chip, Blk<R, TalkQkv>> = HbmTensor::new();

    let load_x = |dev: &mut Device, tile: usize| -> XDm {
        x_tiled
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                TalkHidden / 32,
                Tile64,
                TalkHidden % 32
            ]>(tile)
            .to_dm(&mut dev.tdma)
    };
    let fill_trf = |dev: &mut Device, x_dm: &XDm| -> XTrf {
        if const { R::BLOCKS == 1 } {
            let y_dm = rms_norm_sl464_dm::<TalkQkv, m![Tile64], _>(dev, x_dm.view(), norm_w_dm);
            dev.sub
                .begin(y_dm.view())
                .fetch::<
                    m![Tile64 % 8, TalkHidden % 32 / 4, Tile64 / 32],
                    m![Tile64 % 32 / 8, TalkHidden % 4],
                >()
                .collect::<
                    m![Tile64 % 8, TalkHidden % 32 / 4, Tile64 / 32],
                    m![Tile64 % 32 / 8, TalkHidden % 4],
                >()
                .to_trf()
        } else {
            dev.sub
                .begin(x_dm.view())
                .fetch::<
                    m![Tile64 % 8, TalkHidden % 32 / 4, Tile64 / 32],
                    m![Tile64 % 32 / 8, TalkHidden % 4],
                >()
                .collect::<
                    m![Tile64 % 8, TalkHidden % 32 / 4, Tile64 / 32],
                    m![Tile64 % 32 / 8, TalkHidden % 4],
                >()
                .to_trf()
        }
    };
    let contract_into =
        |dev: &mut Device,
         w_dm: &AsrQkvWeightDm,
         x_trf: &XTrf,
         dst: &mut DmTensor<bf16, Chip, Cl, Kept, m![Tile64 % 8, TalkQkv % 64]>| {
            dev.main
            .begin(w_dm.view())
            .fetch::<
                m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, TalkHidden % 32 / 4],
                m![TalkQkv % 8, TalkHidden % 4],
            >()
            .collect::<
                m![(TalkQkv % 512 / 64, TalkQkv % 64 / 8, TalkHidden % 32 / 4), TalkQkv % 8 / 4],
                m![TalkQkv % 4, TalkHidden % 4],
            >()
            .contract_outer::<
                m![
                    TalkQkv % 512 / 64,
                    TalkQkv % 64 / 8,
                    TalkHidden % 32 / 4,
                    Tile64 / 32,
                    Tile64 % 32 / 8
                ],
                m![TalkQkv % 8, TalkHidden % 4],
                _,
                _,
                _,
            >(x_trf)
            .contract_packet::<m![TalkQkv % 8]>()
            .contract_time::<m![TalkQkv % 512 / 64, TalkQkv % 64 / 8, Tile64 / 32, Tile64 % 32 / 8]>()
            .contract_lane::<
                m![
                    TalkQkv % 512 / 64,
                    TalkQkv % 64 / 8,
                    Tile64 / 32,
                    Tile64 % 32 / 8,
                    TalkQkv % 8
                ],
                m![Tile64 % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<Kept, m![TalkQkv % 64 / 8, TalkQkv % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .cast::<bf16, m![Tile64 % 8 # 16]>()
            .transpose::<m![TalkQkv % 64 / 4, Tile64 % 8], m![TalkQkv % 4 # 16]>()
            .commit_trim::<m![TalkQkv % 4]>()
            .commit_view(dst.view_mut());
        };
    let store_out = |dev: &mut Device,
                     src: &DmTensor<bf16, Chip, Cl, Kept, m![Tile64 % 8, TalkQkv % 64]>,
                     out_tiled: &mut HbmTensor<bf16, Chip, Blk<R, TalkQkv>>,
                     tile: usize| {
        src.view().to_hbm_view(
            &mut dev.tdma,
            out_tiled.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                TalkQkv / 64,
                Tile64,
                TalkQkv % 64
            ]>(tile),
        );
    };

    let mut kept: DmTensor<bf16, Chip, Cl, Kept, m![Tile64 % 8, TalkQkv % 64]> = DmTensor::new();
    let mut held: DmTensor<bf16, Chip, Cl, Kept, m![Tile64 % 8, TalkQkv % 64]> = DmTensor::new();
    let mut x_a = load_x(device, 0);
    let next = if const { R::BLOCKS == 1 } {
        let next = prefetch(device);
        let x_trf = fill_trf(device, &x_a);
        drop(x_a);
        contract_into(device, &w_dm, &x_trf, &mut kept);
        store_out(device, &kept, &mut out_tiled, 0);
        next
    } else if const { R::BLOCKS == 2 } {
        let x_b = load_x(device, 1);
        let trf0 = fill_trf(device, &x_a);
        drop(x_a);
        let next = prefetch(device);
        contract_into(device, &w_dm, &trf0, &mut kept);
        let trf1 = fill_trf(device, &x_b);
        drop(x_b);
        drop(trf0);
        store_out(device, &kept, &mut out_tiled, 0);
        contract_into(device, &w_dm, &trf1, &mut held);
        drop(trf1);
        store_out(device, &held, &mut out_tiled, 1);
        next
    } else {
        let mut x_b = load_x(device, 1);
        let mut trf0 = fill_trf(device, &x_a);
        x_a = load_x(device, 2);
        #[unroll]
        for pair in 0..R::BLOCKS / 2 - 1 {
            let block = 2 * pair;
            contract_into(device, &w_dm, &trf0, &mut kept);
            let trf1 = fill_trf(device, &x_b);
            drop(trf0);
            x_b = load_x(device, block + 3);
            store_out(device, &kept, &mut out_tiled, block);

            contract_into(device, &w_dm, &trf1, &mut held);
            trf0 = fill_trf(device, &x_a);
            drop(trf1);
            if block + 4 < R::BLOCKS {
                x_a = load_x(device, block + 4);
            }
            store_out(device, &held, &mut out_tiled, block + 1);
        }
        let last_block = R::BLOCKS - 2;
        let next = prefetch(device);
        contract_into(device, &w_dm, &trf0, &mut kept);
        let trf1 = fill_trf(device, &x_b);
        drop(x_a);
        drop(x_b);
        drop(trf0);
        store_out(device, &kept, &mut out_tiled, last_block);
        contract_into(device, &w_dm, &trf1, &mut held);
        drop(trf1);
        store_out(device, &held, &mut out_tiled, last_block + 1);
        next
    };
    (out_tiled, next)
}

/// Zero-switch `Sl = [4, 64]` 8x-systolic prefill residual projection (`o_proj` & `down_proj`)
/// with 256-slice `Blk32<R, TalkHidden>` residual add (zero `1 # 2` idle slices!), decoupled
/// `fill_trf`/`add_res_store` pipelining, and zero-stall weight prefetch.
fn prefill_residual_out4in64_staged<In: AxisName, R: PrefillShape, N>(
    device: &mut Device,
    w_dm: AsrDenseOut4In64WeightDm<In, TalkHidden>,
    input: &HbmTensor<bf16, Chip, Blk32<R, In>>,
    residual: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>, N) {
    type Cl = m![TalkHidden / ({ HalfOf<TalkHidden> })];
    type Sl<In> = m![
        TalkHidden % ({ HalfOf<TalkHidden> }) / ({ EighthOf<TalkHidden> }),
        In / ({ SixtyFourthOf<In> })
    ];
    type Kept = m![
        TalkHidden % ({ HalfOf<TalkHidden> }) / 32,
        Tile64 / 32,
        Tile64 % 32 / 8
    ];
    type XDm<In> =
        DmTensor<bf16, Chip, Cl, Sl<In>, m![In % ({ SixtyFourthOf<In> }) / 32, Tile64, In % 32]>;
    type ResDm = DmTensor<bf16, Chip, Cl, Kept, m![Tile64 % 8, TalkHidden % 32]>;
    type XTrf<In> = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl<In>,
        m![Tile64 % 8],
        m![
            In % ({ SixtyFourthOf<In> }) / 32,
            In % 32 / 4,
            Tile64 / 32,
            Tile64 % 32 / 8,
            In % 4
        ],
    >;

    let act_v = input.view();
    let res_tiled = residual.view();
    let mut out_tiled: HbmTensor<bf16, Chip, Blk32<R, TalkHidden>> = HbmTensor::new();
    let load_x = |dev: &mut Device, tile: usize| -> XDm<In> {
        act_v
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                In / 32,
                Tile64,
                In % 32
            ]>(tile)
            .to_dm(&mut dev.tdma)
    };
    let load_res = |dev: &mut Device, tile: usize| -> ResDm {
        res_tiled
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                TalkHidden / 32,
                Tile64,
                TalkHidden % 32
            ]>(tile)
            .to_dm(&mut dev.tdma)
    };
    let fill_trf = |dev: &mut Device, x_dm: &XDm<In>| -> XTrf<In> {
        dev.sub
            .begin(x_dm.view())
            .fetch::<m![
                Tile64 % 8,
                In % ({ SixtyFourthOf<In> }) / 32,
                In % 32 / 4,
                Tile64 / 32
            ], m![Tile64 % 32 / 8, In % 4]>()
            .collect::<m![
                Tile64 % 8,
                In % ({ SixtyFourthOf<In> }) / 32,
                In % 32 / 4,
                Tile64 / 32
            ], m![Tile64 % 32 / 8, In % 4]>()
            .to_trf()
    };
    let load_res_vrf = |dev: &mut Device,
                        res_dm: &ResDm|
     -> VrfTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, TalkHidden % 32]> {
        dev.sub
            .begin(res_dm.view())
            .fetch::<m![Tile64 % 8, TalkHidden % 32 / 16], m![TalkHidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Tile64 % 8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
            .to_vrf()
    };
    let contract_matmul = |dev: &mut Device,
                           w_dm: &AsrDenseOut4In64WeightDm<In, TalkHidden>,
                           x_trf: &XTrf<In>|
     -> DmTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, TalkHidden % 32]> {
        dev.main
            .begin(w_dm.view())
            .fetch::<m![
                TalkHidden % 256 / 32,
                TalkHidden % 32 / 8,
                In % ({ SixtyFourthOf<In> }) / 32,
                In % 32 / 4
            ], m![TalkHidden % 8, In % 4]>()
            .collect::<m![
                (
                    TalkHidden % 256 / 32,
                    TalkHidden % 32 / 8,
                    In % ({ SixtyFourthOf<In> }) / 32,
                    In % 32 / 4
                ),
                TalkHidden % 8 / 4
            ], m![TalkHidden % 4, In % 4]>()
            .contract_outer::<m![
                TalkHidden % 256 / 32,
                TalkHidden % 32 / 8,
                In % ({ SixtyFourthOf<In> }) / 32,
                In % 32 / 4,
                Tile64 / 32,
                Tile64 % 32 / 8
            ], m![TalkHidden % 8, In % 4], _, _, _>(x_trf)
            .contract_packet::<m![TalkHidden % 8]>()
            .contract_time::<m![
                TalkHidden % 256 / 32,
                TalkHidden % 32 / 8,
                Tile64 / 32,
                Tile64 % 32 / 8
            ]>()
            .contract_lane::<m![
                TalkHidden % 256 / 32,
                TalkHidden % 32 / 8,
                Tile64 / 32,
                Tile64 % 32 / 8,
                TalkHidden % 8
            ], m![Tile64 % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<Kept, m![TalkHidden % 32 / 8, TalkHidden % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .transpose::<m![TalkHidden % 32 / 2, Tile64 % 8], m![TalkHidden % 2 # 8]>()
            .commit_trim::<m![TalkHidden % 2]>()
            .commit()
    };
    let add_res_store =
        |dev: &mut Device,
         sum_dm: DmTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, TalkHidden % 32]>,
         res_vrf: &VrfTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, TalkHidden % 32]>,
         dst: &mut ResDm| {
            dev.main
                .begin(sum_dm.view())
                .fetch::<m![Tile64 % 8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
                .collect::<m![Tile64 % 8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Tile64 % 8, TalkHidden % 32 / 4], m![TalkHidden % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, res_vrf)
                .vector_widen_concat::<m![Tile64 % 8, TalkHidden % 32 / 8], m![TalkHidden % 8]>()
                .vector_final()
                .cast::<bf16, m![TalkHidden % 8 # 16]>()
                .commit_trim::<m![TalkHidden % 8]>()
                .commit_view(dst.view_mut());
        };
    let store_out = |dev: &mut Device,
                     src: &ResDm,
                     out_tiled: &mut HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
                     tile: usize| {
        src.view().to_hbm_view(
            &mut dev.tdma,
            out_tiled.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                TalkHidden / 32,
                Tile64,
                TalkHidden % 32
            ]>(tile),
        );
    };

    let mut kept: ResDm = DmTensor::new();
    let mut held: ResDm = DmTensor::new();

    let mut x_a = load_x(device, 0);
    let mut r_a = load_res(device, 0);
    let next = if const { R::BLOCKS == 1 } {
        let trf0 = fill_trf(device, &x_a);
        drop(x_a);
        let rv0 = load_res_vrf(device, &r_a);
        drop(r_a);
        let next = prefetch(device);
        let sum0 = contract_matmul(device, &w_dm, &trf0);
        drop(trf0);
        add_res_store(device, sum0, &rv0, &mut kept);
        drop(rv0);
        store_out(device, &kept, &mut out_tiled, 0);
        next
    } else if const { R::BLOCKS == 2 } {
        let x_b = load_x(device, 1);
        let r_b = load_res(device, 1);
        let trf0 = fill_trf(device, &x_a);
        drop(x_a);
        let rv0 = load_res_vrf(device, &r_a);
        drop(r_a);
        // Fire `prefetch` BEFORE `blk 0` (`R=128`) so it overlaps BOTH `blk 0` + `blk 1`!
        let next = prefetch(device);
        let sum0 = contract_matmul(device, &w_dm, &trf0);
        let trf1 = fill_trf(device, &x_b);
        drop(x_b);
        drop(trf0);
        add_res_store(device, sum0, &rv0, &mut kept);
        drop(rv0);
        let rv1 = load_res_vrf(device, &r_b);
        drop(r_b);
        store_out(device, &kept, &mut out_tiled, 0);
        let sum1 = contract_matmul(device, &w_dm, &trf1);
        drop(trf1);
        add_res_store(device, sum1, &rv1, &mut held);
        drop(rv1);
        store_out(device, &held, &mut out_tiled, 1);
        next
    } else {
        let mut x_b = load_x(device, 1);
        let mut r_b = load_res(device, 1);
        let mut trf0 = fill_trf(device, &x_a);
        let mut rv0 = load_res_vrf(device, &r_a);
        x_a = load_x(device, 2);
        r_a = load_res(device, 2);
        #[unroll]
        for pair in 0..R::BLOCKS / 2 - 1 {
            let block = 2 * pair;
            let sum0 = contract_matmul(device, &w_dm, &trf0);
            let trf1 = fill_trf(device, &x_b);
            drop(trf0);
            x_b = load_x(device, block + 3);
            add_res_store(device, sum0, &rv0, &mut kept);
            drop(rv0);
            let rv1 = load_res_vrf(device, &r_b);
            r_b = load_res(device, block + 3);
            store_out(device, &kept, &mut out_tiled, block);

            let sum1 = contract_matmul(device, &w_dm, &trf1);
            trf0 = fill_trf(device, &x_a);
            drop(trf1);
            if block + 4 < R::BLOCKS {
                x_a = load_x(device, block + 4);
            }
            add_res_store(device, sum1, &rv1, &mut held);
            drop(rv1);
            rv0 = load_res_vrf(device, &r_a);
            if block + 4 < R::BLOCKS {
                r_a = load_res(device, block + 4);
            }
            store_out(device, &held, &mut out_tiled, block + 1);
        }
        let last_block = R::BLOCKS - 2;
        let next = prefetch(device);
        let sum_last0 = contract_matmul(device, &w_dm, &trf0);
        let trf1 = fill_trf(device, &x_b);
        drop(x_a);
        drop(x_b);
        drop(trf0);
        add_res_store(device, sum_last0, &rv0, &mut kept);
        drop(rv0);
        let rv1 = load_res_vrf(device, &r_b);
        drop(r_a);
        drop(r_b);
        store_out(device, &kept, &mut out_tiled, last_block);
        let sum_last1 = contract_matmul(device, &w_dm, &trf1);
        drop(trf1);
        add_res_store(device, sum_last1, &rv1, &mut held);
        drop(rv1);
        store_out(device, &held, &mut out_tiled, last_block + 1);
        next
    };
    (out_tiled, next)
}

/// Zero-switch `Sl = [4, 64]` fused in-DM `RMSNorm` + 3-way pipelined 8x-systolic Gate+Up+SwiGLU
/// over all three MLP thirds (`2048 -> 6144`): `g0_w` and `g1_w` are already staged during
/// attention & `o_proj`, so `g2_w` and `down_w` overlap 100% with SwiGLU compute!
#[allow(clippy::too_many_arguments)]
fn prefill_swiglu_all_thirds_staged<R: PrefillShape, N>(
    device: &mut Device,
    gate_up: &[AsrSwiGluOut4In64; MlpThirds::SIZE],
    g0_w: AsrSwiGluWeightDm,
    g1_w: AsrSwiGluWeightDm,
    input: &HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>,
    norm_w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        Sl464Cl<TalkMlpThird>,
        Sl464Sl<TalkMlpThird>,
        m![TalkLayers = 1 # 28, TalkHidden % 32],
    >,
    prefetch_down: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, Blk32<R, TalkInter>>, N) {
    type Cl = Sl464Cl<TalkMlpThird>;
    type Sl = Sl464Sl<TalkMlpThird>;
    type Kept = m![
        TalkMlpThird % ({ HalfOf<TalkMlpThird> }) / 32,
        Tile64 / 32,
        Tile64 % 32 / 8
    ];
    type XDm = DmTensor<bf16, Chip, Cl, Sl, m![Tile64, TalkHidden % 32]>;
    type Out3Dm = DmTensor<bf16, Chip, Cl, Kept, m![MlpThirds, Tile64 % 8, TalkMlpThird % 32]>;
    type XTrf = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![Tile64 % 8],
        m![
            TalkHidden % 32 / 4,
            Tile64 / 32,
            Tile64 % 32 / 8,
            TalkHidden % 4
        ],
    >;

    let normed_hbm: Option<HbmTensor<bf16, Chip, Blk32<R, TalkHidden>>> = if const { R::BLOCKS >= 2 }
    {
        Some(rms_norm_prefill_blk32_hoisted::<R, TalkMlpThird>(
            device, input, norm_w_dm,
        ))
    } else {
        None
    };
    let x_tiled = match normed_hbm.as_ref() {
        Some(t) => t.view(),
        None => input.view(),
    };
    let mut act_3d: HbmTensor<
        bf16,
        Chip,
        m![{ Tiles64<R> }, MlpThirds, TalkMlpThird / 32, Tile64, TalkMlpThird % 32],
    > = HbmTensor::new();

    let load_x = |dev: &mut Device, tile: usize| -> XDm {
        x_tiled
            .tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                TalkHidden / 32,
                Tile64,
                TalkHidden % 32
            ]>(tile)
            .to_dm(&mut dev.tdma)
    };
    let fill_trf = |dev: &mut Device, x_dm: &XDm| -> XTrf {
        if const { R::BLOCKS == 1 } {
            let y_dm =
                rms_norm_sl464_dm::<TalkMlpThird, m![Tile64], _>(dev, x_dm.view(), norm_w_dm);
            dev.sub
                .begin(y_dm.view())
                .fetch::<
                    m![Tile64 % 8, TalkHidden % 32 / 4, Tile64 / 32],
                    m![Tile64 % 32 / 8, TalkHidden % 4],
                >()
                .collect::<
                    m![Tile64 % 8, TalkHidden % 32 / 4, Tile64 / 32],
                    m![Tile64 % 32 / 8, TalkHidden % 4],
                >()
                .to_trf()
        } else {
            dev.sub
                .begin(x_dm.view())
                .fetch::<
                    m![Tile64 % 8, TalkHidden % 32 / 4, Tile64 / 32],
                    m![Tile64 % 32 / 8, TalkHidden % 4],
                >()
                .collect::<
                    m![Tile64 % 8, TalkHidden % 32 / 4, Tile64 / 32],
                    m![Tile64 % 32 / 8, TalkHidden % 4],
                >()
                .to_trf()
        }
    };
    let contract_swiglu_into = |dev: &mut Device,
                                w_dm: &AsrSwiGluWeightDm,
                                x_trf: &XTrf,
                                dst: &mut Out3Dm,
                                third: usize| {
        let sum_dm: DmTensor<
            f32,
            Chip,
            Cl,
            Kept,
            m![GateUpSplit, Tile64 % 8, TalkMlpThird % 32],
        > = dev
            .main
            .begin(w_dm.view())
            .fetch::<
                m![
                    GateUpSplit,
                    TalkMlpThird % 256 / 32,
                    TalkMlpThird % 32 / 8,
                    TalkHidden % 32 / 4
                ],
                m![TalkMlpThird % 8, TalkHidden % 4],
            >()
            .collect::<
                m![
                    (
                        GateUpSplit,
                        TalkMlpThird % 256 / 32,
                        TalkMlpThird % 32 / 8,
                        TalkHidden % 32 / 4
                    ),
                    TalkMlpThird % 8 / 4
                ],
                m![TalkMlpThird % 4, TalkHidden % 4],
            >()
            .contract_outer::<
                m![
                    GateUpSplit,
                    TalkMlpThird % 256 / 32,
                    TalkMlpThird % 32 / 8,
                    TalkHidden % 32 / 4,
                    Tile64 / 32,
                    Tile64 % 32 / 8
                ],
                m![TalkMlpThird % 8, TalkHidden % 4],
                _,
                _,
                _,
            >(x_trf)
            .contract_packet::<m![TalkMlpThird % 8]>()
            .contract_time::<
                m![
                    GateUpSplit,
                    TalkMlpThird % 256 / 32,
                    TalkMlpThird % 32 / 8,
                    Tile64 / 32,
                    Tile64 % 32 / 8
                ],
            >()
            .contract_lane::<
                m![
                    GateUpSplit,
                    TalkMlpThird % 256 / 32,
                    TalkMlpThird % 32 / 8,
                    Tile64 / 32,
                    Tile64 % 32 / 8,
                    TalkMlpThird % 8
                ],
                m![Tile64 % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                Kept,
                m![GateUpSplit, TalkMlpThird % 32 / 8, TalkMlpThird % 8],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .transpose::<
                m![GateUpSplit, TalkMlpThird % 32 / 2, Tile64 % 8],
                m![TalkMlpThird % 2 # 8],
            >()
            .commit_trim::<m![TalkMlpThird % 2]>()
            .commit();

        let up_vrf: VrfTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, TalkMlpThird % 32]> = dev
            .sub
            .begin(sum_dm.view().tile::<
                m![GateUpSplit],
                1,
                m![GateUpSplit = 1 # 2, Tile64 % 8, TalkMlpThird % 32],
            >(1))
            .fetch::<m![Tile64 % 8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
            .collect::<m![Tile64 % 8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
            .to_vrf();
        dev.main
            .begin(sum_dm.view().tile::<
                m![GateUpSplit],
                1,
                m![GateUpSplit = 1 # 2, Tile64 % 8, TalkMlpThird % 32],
            >(0))
            .fetch::<m![Tile64 % 8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
            .collect::<m![Tile64 % 8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Tile64 % 8, TalkMlpThird % 32 / 4], m![TalkMlpThird % 4]>()
            .vector_silu()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
            .vector_widen_concat::<m![Tile64 % 8, TalkMlpThird % 32 / 8], m![TalkMlpThird % 8]>()
            .vector_final()
            .cast::<bf16, m![TalkMlpThird % 8 # 16]>()
            .commit_trim::<m![TalkMlpThird % 8]>()
            .commit_view(dst.view_mut().tile::<
                m![MlpThirds],
                1,
                m![MlpThirds = 1 #{!} 3, Tile64 % 8, TalkMlpThird % 32],
            >(third));
    };
    let store_out_block = |dev: &mut Device,
                           src: &Out3Dm,
                           out_3d: &mut HbmTensor<
        bf16,
        Chip,
        m![{ Tiles64<R> }, MlpThirds, TalkMlpThird / 32, Tile64, TalkMlpThird % 32],
    >,
                           tile: usize| {
        src.view().to_hbm_view(
            &mut dev.tdma,
            out_3d.view_mut().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 #{!} ({ Tiles64<R> }),
                MlpThirds,
                TalkMlpThird / 32,
                Tile64,
                TalkMlpThird % 32
            ]>(tile),
        );
    };

    let mut kept: Out3Dm = DmTensor::new();
    let mut held: Out3Dm = DmTensor::new();
    let next_down = if const { R::BLOCKS == 1 } {
        let x_a = load_x(device, 0);
        let g2_w = gate_up[2].stage_weight(device);
        let x_trf = fill_trf(device, &x_a);
        drop(x_a);
        contract_swiglu_into(device, &g0_w, &x_trf, &mut kept, 0);
        drop(g0_w);
        let down_w = prefetch_down(device);
        contract_swiglu_into(device, &g1_w, &x_trf, &mut kept, 1);
        drop(g1_w);
        contract_swiglu_into(device, &g2_w, &x_trf, &mut kept, 2);
        drop(g2_w);
        store_out_block(device, &kept, &mut act_3d, 0);
        down_w
    } else if const { R::BLOCKS == 2 } {
        let x_a = load_x(device, 0);
        let x_b = load_x(device, 1);
        let g2_w = gate_up[2].stage_weight(device);
        let trf0 = fill_trf(device, &x_a);
        drop(x_a);
        contract_swiglu_into(device, &g0_w, &trf0, &mut kept, 0);
        let trf1 = fill_trf(device, &x_b);
        drop(x_b);
        contract_swiglu_into(device, &g1_w, &trf0, &mut kept, 1);
        contract_swiglu_into(device, &g2_w, &trf0, &mut kept, 2);
        drop(trf0);
        store_out_block(device, &kept, &mut act_3d, 0);
        let down_w = prefetch_down(device);
        contract_swiglu_into(device, &g0_w, &trf1, &mut held, 0);
        drop(g0_w);
        contract_swiglu_into(device, &g1_w, &trf1, &mut held, 1);
        drop(g1_w);
        contract_swiglu_into(device, &g2_w, &trf1, &mut held, 2);
        drop(g2_w);
        store_out_block(device, &held, &mut act_3d, 1);
        down_w
    } else {
        let mut x_a = load_x(device, 0);
        let mut x_b = load_x(device, 1);
        let mut trf0 = fill_trf(device, &x_a);
        x_a = load_x(device, 2);
        let g2_w = gate_up[2].stage_weight(device);
        contract_swiglu_into(device, &g0_w, &trf0, &mut kept, 0);
        let mut trf1 = fill_trf(device, &x_b);
        x_b = load_x(device, 3);
        contract_swiglu_into(device, &g1_w, &trf0, &mut kept, 1);
        contract_swiglu_into(device, &g2_w, &trf0, &mut kept, 2);
        drop(trf0);
        store_out_block(device, &kept, &mut act_3d, 0);

        contract_swiglu_into(device, &g0_w, &trf1, &mut held, 0);
        trf0 = fill_trf(device, &x_a);
        if const { R::BLOCKS > 4 } {
            x_a = load_x(device, 4);
        }
        contract_swiglu_into(device, &g1_w, &trf1, &mut held, 1);
        contract_swiglu_into(device, &g2_w, &trf1, &mut held, 2);
        drop(trf1);
        store_out_block(device, &held, &mut act_3d, 1);

        if const { R::BLOCKS >= 6 } {
            #[unroll]
            for pair in 1..R::BLOCKS / 2 - 1 {
                let block = 2 * pair;
                contract_swiglu_into(device, &g0_w, &trf0, &mut kept, 0);
                trf1 = fill_trf(device, &x_b);
                x_b = load_x(device, block + 3);
                contract_swiglu_into(device, &g1_w, &trf0, &mut kept, 1);
                contract_swiglu_into(device, &g2_w, &trf0, &mut kept, 2);
                drop(trf0);
                store_out_block(device, &kept, &mut act_3d, block);

                contract_swiglu_into(device, &g0_w, &trf1, &mut held, 0);
                trf0 = fill_trf(device, &x_a);
                if block + 4 < R::BLOCKS {
                    x_a = load_x(device, block + 4);
                }
                contract_swiglu_into(device, &g1_w, &trf1, &mut held, 1);
                contract_swiglu_into(device, &g2_w, &trf1, &mut held, 2);
                drop(trf1);
                store_out_block(device, &held, &mut act_3d, block + 1);
            }
        }

        let last_block = R::BLOCKS - 2;
        contract_swiglu_into(device, &g0_w, &trf0, &mut kept, 0);
        trf1 = fill_trf(device, &x_b);
        drop(x_a);
        drop(x_b);
        let down_w = prefetch_down(device);
        contract_swiglu_into(device, &g1_w, &trf0, &mut kept, 1);
        contract_swiglu_into(device, &g2_w, &trf0, &mut kept, 2);
        drop(trf0);
        store_out_block(device, &kept, &mut act_3d, last_block);

        contract_swiglu_into(device, &g0_w, &trf1, &mut held, 0);
        drop(g0_w);
        contract_swiglu_into(device, &g1_w, &trf1, &mut held, 1);
        drop(g1_w);
        contract_swiglu_into(device, &g2_w, &trf1, &mut held, 2);
        drop(g2_w);
        store_out_block(device, &held, &mut act_3d, last_block + 1);
        down_w
    };
    let act: HbmTensor<bf16, Chip, Blk32<R, TalkInter>> = unsafe { act_3d.reshape() };
    (act, next_down)
}

fn gather_prefill_rope<R: PrefillShape>(
    device: &mut Device,
    model: &FastAsrDecoder,
    rope_offsets: &HbmTensor<i32, Chip, m![R]>,
) -> (
    HbmTensor<bf16, Chip, m![R, HalfHead]>,
    HbmTensor<bf16, Chip, m![R, HalfHead]>,
) {
    macro_rules! gather_one {
        ($cl:ty, $sl:ty, $src:expr, $offs:expr) => {{
            let tmp: DmTensor<bf16, Chip, $cl, $sl, m![HalfHead]> = $src
                .view()
                .gather::<m![AsrKvCap], m![HalfHead]>()
                .by_byte_offsets($offs)
                .to_dm(&mut device.tdma);
            tmp
        }};
    }
    if const { R::BLOCKS <= 4 } {
        let c = gather_one!(
            m![1 # 2],
            m![R / 64 # 4, R % 64],
            model.rope_cos,
            rope_offsets
        );
        let s = gather_one!(
            m![1 # 2],
            m![R / 64 # 4, R % 64],
            model.rope_sin,
            rope_offsets
        );
        (c.to_hbm(&mut device.tdma), s.to_hbm(&mut device.tdma))
    } else if const { R::BLOCKS == 6 } {
        let c = gather_one!(
            m![R / 128 # 4 / 2],
            m![R / 128 # 4 % 2, R % 128],
            model.rope_cos,
            rope_offsets
        );
        let s = gather_one!(
            m![R / 128 # 4 / 2],
            m![R / 128 # 4 % 2, R % 128],
            model.rope_sin,
            rope_offsets
        );
        (c.to_hbm(&mut device.tdma), s.to_hbm(&mut device.tdma))
    } else if const { R::BLOCKS == 8 } {
        let c = gather_one!(
            m![R / ({ HalfOf<R> })],
            m![R % ({ HalfOf<R> })],
            model.rope_cos,
            rope_offsets
        );
        let s = gather_one!(
            m![R / ({ HalfOf<R> })],
            m![R % ({ HalfOf<R> })],
            model.rope_sin,
            rope_offsets
        );
        (c.to_hbm(&mut device.tdma), s.to_hbm(&mut device.tdma))
    } else {
        let rope_2d: HbmTensorView<'_, i32, Chip, m![{ Tiles64<R> }, PrefillQBatch]> =
            unsafe { rope_offsets.view().reshape() };
        let mut cos_2d: HbmTensor<bf16, Chip, m![{ Tiles64<R> }, PrefillQBatch, HalfHead]> =
            HbmTensor::new();
        let mut sin_2d: HbmTensor<bf16, Chip, m![{ Tiles64<R> }, PrefillQBatch, HalfHead]> =
            HbmTensor::new();
        let mut r0: HbmTensor<i32, Chip, m![{ Tiles64<R> } = 8, PrefillQBatch]> = HbmTensor::new();
        rope_2d
            .tile::<m![{ Tiles64<R> }], 8, m![{ Tiles64<R> } = 8 # ({ Tiles64<R> }), PrefillQBatch]>(0)
            .to_hbm_view(&mut device.tdma, r0.view_mut());
        let cos0 = gather_one!(
            m![{ Tiles64<R> } = 8 / 4],
            m![{ Tiles64<R> } = 8 % 4, PrefillQBatch],
            model.rope_cos,
            &r0
        );
        let sin0 = gather_one!(
            m![{ Tiles64<R> } = 8 / 4],
            m![{ Tiles64<R> } = 8 % 4, PrefillQBatch],
            model.rope_sin,
            &r0
        );
        cos0.view().to_hbm_view(&mut device.tdma, cos_2d.view_mut().tile::<m![{ Tiles64<R> }], 8, m![{ Tiles64<R> } = 8 #{!} ({ Tiles64<R> }), PrefillQBatch, HalfHead]>(0));
        sin0.view().to_hbm_view(&mut device.tdma, sin_2d.view_mut().tile::<m![{ Tiles64<R> }], 8, m![{ Tiles64<R> } = 8 #{!} ({ Tiles64<R> }), PrefillQBatch, HalfHead]>(0));
        drop(cos0);
        drop(sin0);
        macro_rules! gather_rope_tail {
            ($c:literal) => {{
                let mut rt: HbmTensor<i32, Chip, m![{ Tiles64<R> } = $c, PrefillQBatch]> = HbmTensor::new();
                rope_2d
                    .tile::<m![{ Tiles64<R> }], $c, m![{ Tiles64<R> } = $c # ({ Tiles64<R> }), PrefillQBatch]>(8)
                    .to_hbm_view(&mut device.tdma, rt.view_mut());
                let cost = gather_one!(m![1 # 2], m![{ Tiles64<R> } = $c # 4, PrefillQBatch], model.rope_cos, &rt);
                let sint = gather_one!(m![1 # 2], m![{ Tiles64<R> } = $c # 4, PrefillQBatch], model.rope_sin, &rt);
                cost.view().to_hbm_view(&mut device.tdma, cos_2d.view_mut().tile::<m![{ Tiles64<R> }], $c, m![{ Tiles64<R> } = $c #{!} ({ Tiles64<R> }), PrefillQBatch, HalfHead]>(8));
                sint.view().to_hbm_view(&mut device.tdma, sin_2d.view_mut().tile::<m![{ Tiles64<R> }], $c, m![{ Tiles64<R> } = $c #{!} ({ Tiles64<R> }), PrefillQBatch, HalfHead]>(8));
            }};
        }
        if const { R::BLOCKS == 10 } {
            gather_rope_tail!(2);
        } else {
            gather_rope_tail!(4);
        }
        (unsafe { cos_2d.reshape() }, unsafe { sin_2d.reshape() })
    }
}

/// Fused single-pass attention finalization (`acc / (running_sum + 1e-6) -> bf16`), eliminating the
/// intermediate `normed_f32` DM write+readback.
fn finalize_attend_dm_g<GHeads: AxisName, S: M>(
    device: &mut Device,
    running_sum: &DmTensor<f32, Chip, AttnCluster, S, m![GHeads, 1 # 8]>,
    acc: &DmTensor<f32, Chip, AttnCluster, S, m![Head / 32, GHeads # 8, Head % 32]>,
) -> DmTensor<bf16, Chip, AttnCluster, S, m![GHeads, Head]> {
    let mass_dm: DmTensor<f32, Chip, AttnCluster, S, m![GHeads, 1 # 8]> = device
        .main
        .begin(running_sum.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
        .vector_widen_concat::<m![GHeads], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mass_vrf: VrfTensor<f32, Chip, AttnCluster, S, m![GHeads, 1 # 8]> = device
        .sub
        .begin(mass_dm.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .to_vrf();
    device
        .main
        .begin(acc.view())
        .fetch::<m![GHeads, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![GHeads, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, Head / 32, Head % 32 / 4], m![Head % 4]>()
        .vector_fp_div(&mass_vrf)
        .vector_widen_concat::<m![GHeads, Head / 32, Head % 32 / 8], m![Head % 8]>()
        .vector_final()
        .cast::<bf16, m![Head % 8 # 16]>()
        .commit_trim::<m![Head % 8]>()
        .commit()
}

/// Multi-block (`G in {1, 2, 4}`) homogeneous switch-broadcast prefill attention.
/// Packs `G * 2 <= 8` query heads per slice into `q_trf` and `probs_trf` (reaching 100% TRF lane
/// utilization at `G = 4` = 256 rows!) while reading each KV chunk ONCE via `KvSplitSlices`
/// (`256 B/slice`) + `SwitchConfig::CustomBroadcast { ring_size: 64 }`.
#[allow(clippy::too_many_arguments)]
fn attend_asr_prefill_group<
    R: PrefillShape,
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
    P,
>(
    device: &mut Device,
    k_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    v_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    q_flat: DmTensorView<'_, bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, Head]>,
    pos_all_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, 1 # 8]>,
    b0: usize,
    consts: &HoistedAsrAttnConsts<PrefillAttnSlices>,
    slot: usize,
    active_chunks: usize,
    prefetch: impl FnOnce(&mut Device) -> P,
) -> (
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, Head]>,
    P,
) {
    let q_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![GHeads # 8],
        m![Head / 16, Head % 16 # 16],
    > = device
        .sub
        .begin(q_flat)
        .fetch::<m![GHeads # 8, Head / 16], m![Head % 16]>()
        .collect::<m![GHeads # 8, Head / 16], m![Head % 16 # 16]>()
        .to_trf();
    attend_asr_prefill_group_trf::<R, G, GHeads, Gr, _>(
        device,
        k_layer,
        v_layer,
        &q_trf,
        pos_all_dm,
        b0,
        consts,
        slot,
        active_chunks,
        prefetch,
    )
}

#[allow(clippy::too_many_arguments)]
fn attend_asr_prefill_group_trf<
    R: PrefillShape,
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
    P,
>(
    device: &mut Device,
    k_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    v_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    q_trf: &TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![GHeads # 8],
        m![Head / 16, Head % 16 # 16],
    >,
    pos_all_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, 1 # 8]>,
    b0: usize,
    consts: &HoistedAsrAttnConsts<PrefillAttnSlices>,
    slot: usize,
    active_chunks: usize,
    prefetch: impl FnOnce(&mut Device) -> P,
) -> (
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, Head]>,
    P,
) {
    let k_slot = k_layer.view().tile::<m![AsrBatch], 1, m![
        TalkKvHeads,
        AsrBatch = 1 # 64,
        MaxAsrKvChunks,
        KvChunk,
        Head
    ]>(slot);
    let v_slot = v_layer.view().tile::<m![AsrBatch], 1, m![
        TalkKvHeads,
        AsrBatch = 1 # 64,
        MaxAsrKvChunks,
        KvChunk,
        Head
    ]>(slot);
    let k_layer_128: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            TalkKvHeads,
            AsrBatch,
            MaxAsrKvChunks128,
            TwoChunks,
            KvChunk,
            Head
        ],
    > = unsafe { k_layer.view().reshape() };
    let v_layer_128: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            TalkKvHeads,
            AsrBatch,
            MaxAsrKvChunks128,
            TwoChunks,
            KvChunk,
            Head
        ],
    > = unsafe { v_layer.view().reshape() };
    let k_slot_128 = k_layer_128.tile::<m![AsrBatch], 1, m![
        TalkKvHeads,
        AsrBatch = 1 # 64,
        MaxAsrKvChunks128,
        TwoChunks,
        KvChunk,
        Head
    ]>(slot);
    let v_slot_128 = v_layer_128.tile::<m![AsrBatch], 1, m![
        TalkKvHeads,
        AsrBatch = 1 # 64,
        MaxAsrKvChunks128,
        TwoChunks,
        KvChunk,
        Head
    ]>(slot);
    let load_k = |dev: &mut Device,
                  c: usize|
     -> DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Head]> {
        k_slot
            .tile::<m![MaxAsrKvChunks], 1, m![
                TalkKvHeads,
                AsrBatch = 1 # 64,
                MaxAsrKvChunks = 1 # 16,
                KvChunk,
                Head
            ]>(c)
            .to_dm(&mut dev.tdma)
    };
    let load_v = |dev: &mut Device,
                  c: usize|
     -> DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Head]> {
        v_slot
            .tile::<m![MaxAsrKvChunks], 1, m![
                TalkKvHeads,
                AsrBatch = 1 # 64,
                MaxAsrKvChunks = 1 # 16,
                KvChunk,
                Head
            ]>(c)
            .to_dm(&mut dev.tdma)
    };
    let load_k128 = |dev: &mut Device,
                     c128: usize|
     -> DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![TwoChunks, Head]> {
        k_slot_128
            .tile::<m![MaxAsrKvChunks128], 1, m![
                TalkKvHeads,
                AsrBatch = 1 # 64,
                MaxAsrKvChunks128 = 1 # 8,
                TwoChunks,
                KvChunk,
                Head
            ]>(c128)
            .to_dm(&mut dev.tdma)
    };
    let load_v128 = |dev: &mut Device,
                     c128: usize|
     -> DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![TwoChunks, Head]> {
        v_slot_128
            .tile::<m![MaxAsrKvChunks128], 1, m![
                TalkKvHeads,
                AsrBatch = 1 # 64,
                MaxAsrKvChunks128 = 1 # 8,
                TwoChunks,
                KvChunk,
                Head
            ]>(c128)
            .to_dm(&mut dev.tdma)
    };

    if active_chunks <= 1 {
        let k0 = load_k(device, 0);
        let v0 = load_v(device, 0);
        let next = prefetch(device);
        let (_r_max, r_sum, acc, _diff_dm) = attend_chunk_first_split_g::<R, G, GHeads, Gr>(
            device,
            q_trf,
            k0,
            v0,
            pos_all_dm,
            b0,
            &consts.offsets_dm,
        );
        (
            finalize_attend_dm_g::<GHeads, _>(device, &r_sum, &acc),
            next,
        )
    } else if active_chunks <= 2 {
        let k0 = load_k128(device, 0);
        let v0 = load_v128(device, 0);
        let next = prefetch(device);
        let (_r_max, r_sum, acc, _diff_dm) =
            attend_chunk_first_split_g_k::<R, G, GHeads, Gr, TwoChunks, KvChunk128>(
                device,
                q_trf,
                k0,
                v0,
                pos_all_dm,
                b0,
                &consts.offsets_128,
            );
        (
            finalize_attend_dm_g::<GHeads, _>(device, &r_sum, &acc),
            next,
        )
    } else if active_chunks <= 4 {
        let k0 = load_k128(device, 0);
        let v0 = load_v128(device, 0);
        let k1 = load_k128(device, 1);
        let v1 = load_v128(device, 1);
        let next = prefetch(device);
        let (mut r_max, mut r_sum, mut acc, mut diff_dm) =
            attend_chunk_first_split_g_k::<R, G, GHeads, Gr, TwoChunks, KvChunk128>(
                device,
                q_trf,
                k0,
                v0,
                pos_all_dm,
                b0,
                &consts.offsets_128,
            );
        attend_chunk_next_split_g_k::<G, GHeads, Gr, TwoChunks, KvChunk128>(
            device,
            q_trf,
            k1,
            v1,
            &mut diff_dm,
            &mut r_max,
            &mut r_sum,
            &mut acc,
        );
        (
            finalize_attend_dm_g::<GHeads, _>(device, &r_sum, &acc),
            next,
        )
    } else {
        let k0 = load_k128(device, 0);
        let v0 = load_v128(device, 0);
        let mut k_cur = load_k128(device, 1);
        let mut v_cur = load_v128(device, 1);
        let (mut r_max, mut r_sum, mut acc, mut diff_dm) =
            attend_chunk_first_split_g_k::<R, G, GHeads, Gr, TwoChunks, KvChunk128>(
                device,
                q_trf,
                k0,
                v0,
                pos_all_dm,
                b0,
                &consts.offsets_128,
            );
        let last_c128 = (active_chunks - 1) / 2;
        for c128 in 1..last_c128 {
            let k_next = load_k128(device, c128 + 1);
            let v_next = load_v128(device, c128 + 1);
            attend_chunk_next_split_g_k::<G, GHeads, Gr, TwoChunks, KvChunk128>(
                device,
                q_trf,
                k_cur,
                v_cur,
                &mut diff_dm,
                &mut r_max,
                &mut r_sum,
                &mut acc,
            );
            k_cur = k_next;
            v_cur = v_next;
        }
        let next = prefetch(device);
        attend_chunk_next_split_g_k::<G, GHeads, Gr, TwoChunks, KvChunk128>(
            device,
            q_trf,
            k_cur,
            v_cur,
            &mut diff_dm,
            &mut r_max,
            &mut r_sum,
            &mut acc,
        );
        (
            finalize_attend_dm_g::<GHeads, _>(device, &r_sum, &acc),
            next,
        )
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn attend_chunk_first_split_g<
    R: PrefillShape,
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
>(
    device: &mut Device,
    q_trf: &TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![GHeads # 8],
        m![Head / 16, Head % 16 # 16],
    >,
    k_split: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Head]>,
    v_split: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Head]>,
    pos_all_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, 1 # 8]>,
    b0: usize,
    offsets_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KvChunk]>,
) -> (
    DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![Head / 32, GHeads # 8, Head % 32]>,
    DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KvChunk]>,
) {
    use BitReq::{Ignore, One};
    let mut diff_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KvChunk]> =
        DmTensor::new();
    #[unroll]
    for g in 0..Gr::COUNT {
        let pos_vrf: VrfTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = device
            .sub
            .begin(pos_all_dm.view().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                1 # 8
            ]>(b0 + g))
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(offsets_dm.view())
            .fetch::<m![KvChunk / 8], m![KvChunk % 8]>()
            .collect::<m![KvChunk / 8], m![KvChunk % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, &pos_vrf)
            .vector_final()
            .commit_trim::<m![KvChunk % 8]>()
            .commit_view(
                diff_dm
                    .view_mut()
                    .tile::<m![G], 1, m![G = 1 #{!} ({ Symbol<G> }), KvChunk]>(g),
            );
    }
    let gt = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let mask_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![G, KvChunk]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![G, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![G, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_reinterpret::<f32>()
        .vector_narrow_split::<m![G, KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(gt, MASKED_ATTN))
        .vector_widen_concat::<m![G, KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![G, KvChunk]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![G, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![G, KvChunk / 8], m![KvChunk % 8]>()
        .to_vrf();

    let scores_raw: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads # 8, KvChunk]> =
        device
            .main
            .begin(k_split.view())
            .fetch::<m![Head / 16], m![Head % 16]>()
            .switch::<PrefillAttnSlices, m![Head / 16, KvChunk]>(SwitchConfig::CustomBroadcast {
                ring_size: 64,
            })
            .collect::<m![Head / 16, KvChunk], m![Head % 16 # 16]>()
            .contract_outer::<m![Head / 16, KvChunk], m![Head % 16 # 16], _, _, _>(q_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![KvChunk]>()
            .contract_lane::<m![KvChunk], m![GHeads # 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![KvChunk, GHeads # 8 / 4], m![GHeads # 8 % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
            .vector_widen_concat::<m![KvChunk], m![GHeads # 8]>()
            .vector_final()
            .transpose::<m![KvChunk / 2, GHeads # 8], m![KvChunk % 2 # 8]>()
            .commit_trim::<m![KvChunk % 2]>()
            .commit();
    drop(k_split);
    let scores_raw_3d: DmTensorView<
        '_,
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![G # 4, TalkGroups, KvChunk],
    > = unsafe { scores_raw.view().reshape() };
    let scores_3d: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![G, TalkGroups, KvChunk]> =
        device
            .main
            .begin(scores_raw_3d)
            .fetch::<m![G, TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
            .collect::<m![G, TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![G, TalkGroups, KvChunk / 4], m![KvChunk % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
            .vector_widen_concat::<m![G, TalkGroups, KvChunk / 8], m![KvChunk % 8]>()
            .vector_final()
            .commit_trim::<m![KvChunk % 8]>()
            .commit();
    let scores: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, KvChunk]> =
        unsafe { scores_3d.reshape() };

    let c_max_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<m![GHeads, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![GHeads, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KvChunk / 4], m![KvChunk % 4]>()
        .vector_intra_slice_reduce::<KvChunk, m![GHeads], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let c_max_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .sub
        .begin(c_max_dm.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .to_vrf();
    let probs: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, KvChunk]> = device
        .main
        .begin(scores.view())
        .fetch::<m![GHeads, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![GHeads, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &c_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![GHeads, KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .cast::<bf16, m![KvChunk % 8 # 16]>()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    let c_sum_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<m![GHeads, KvChunk / 8], m![KvChunk % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![GHeads, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KvChunk / 4], m![KvChunk % 4]>()
        .vector_intra_slice_reduce::<KvChunk, m![GHeads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![GHeads # 8],
        m![KvChunk / 16, KvChunk % 16],
    > = device
        .sub
        .begin(probs.view())
        .fetch::<m![GHeads # 8, KvChunk / 16], m![KvChunk % 16]>()
        .collect::<m![GHeads # 8, KvChunk / 16], m![KvChunk % 16]>()
        .to_trf();

    let acc: DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![Head / 32, GHeads # 8, Head % 32],
    > = device
        .main
        .begin(v_split.view())
        .fetch::<m![Head / 32], m![Head % 32]>()
        .switch::<PrefillAttnSlices, m![Head / 32, KvChunk]>(SwitchConfig::CustomBroadcast {
            ring_size: 64,
        })
        .collect::<m![Head / 32, KvChunk, Head % 32 / 16], m![Head % 16]>()
        .contract_outer::<m![Head / 32, KvChunk], m![Head % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Head % 32]>()
        .contract_time::<m![Head / 32]>()
        .contract_lane::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    (c_max_dm, c_sum_dm, acc, diff_dm)
}

/// 128-key (`TwoChunks * KvChunk`) first-chunk grouped switch-broadcast prefill FlashAttention:
/// halves the number of online softmax/rescaling steps (`128` keys per `CustomBroadcast` pass).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn attend_chunk_first_split_g_k<
    R: PrefillShape,
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
    Chunks: AxisName,
    KLen: AxisName,
>(
    device: &mut Device,
    q_trf: &TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![GHeads # 8],
        m![Head / 16, Head % 16 # 16],
    >,
    k_split2: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Chunks, Head]>,
    v_split2: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Chunks, Head]>,
    pos_all_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, 1 # 8]>,
    b0: usize,
    offsets_128: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![KLen]>,
) -> (
    DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]>,
    DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![Head / 32, GHeads # 8, Head % 32]>,
    DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]>,
) {
    use BitReq::{Ignore, One};
    let mut diff_dm: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]> =
        DmTensor::new();
    #[unroll]
    for g in 0..Gr::COUNT {
        let pos_vrf: VrfTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![1 # 8]> = device
            .sub
            .begin(pos_all_dm.view().tile::<m![{ Tiles64<R> }], 1, m![
                { Tiles64<R> } = 1 # ({ Tiles64<R> }),
                1 # 8
            ]>(b0 + g))
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(offsets_128.view())
            .fetch::<m![KLen / 8], m![KLen % 8]>()
            .collect::<m![KLen / 8], m![KLen % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, &pos_vrf)
            .vector_final()
            .commit_trim::<m![KLen % 8]>()
            .commit_view(
                diff_dm
                    .view_mut()
                    .tile::<m![G], 1, m![G = 1 #{!} ({ Symbol<G> }), KLen]>(g),
            );
    }
    let gt = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let mask_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![G, KLen / 8], m![KLen % 8]>()
        .collect::<m![G, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_reinterpret::<f32>()
        .vector_narrow_split::<m![G, KLen / 4], m![KLen % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(gt, MASKED_ATTN))
        .vector_widen_concat::<m![G, KLen / 8], m![KLen % 8]>()
        .vector_final()
        .commit_trim::<m![KLen % 8]>()
        .commit();
    let mask_3d: DmTensorView<
        '_,
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![G, Chunks, KvChunk],
    > = unsafe { mask_dm.view().reshape() };
    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![G, Chunks, KvChunk]> =
        device
            .sub
            .begin(mask_3d)
            .fetch::<m![G, Chunks, KvChunk / 8], m![KvChunk % 8]>()
            .collect::<m![G, Chunks, KvChunk / 8], m![KvChunk % 8]>()
            .to_vrf();

    let scores_raw: DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![Chunks, GHeads # 8, KvChunk],
    > = device
        .main
        .begin(k_split2.view())
        .fetch::<m![Chunks, Head / 16], m![Head % 16]>()
        .switch::<PrefillAttnSlices, m![Chunks, Head / 16, KvChunk]>(
            SwitchConfig::CustomBroadcast { ring_size: 64 },
        )
        .collect::<m![Chunks, Head / 16, KvChunk], m![Head % 16 # 16]>()
        .contract_outer::<m![Chunks, Head / 16, KvChunk], m![Head % 16 # 16], _, _, _>(q_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Chunks, KvChunk]>()
        .contract_lane::<m![Chunks, KvChunk], m![GHeads # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunks, KvChunk, GHeads # 8 / 4], m![GHeads # 8 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
        .vector_widen_concat::<m![Chunks, KvChunk], m![GHeads # 8]>()
        .vector_final()
        .transpose::<m![Chunks, KvChunk / 2, GHeads # 8], m![KvChunk % 2 # 8]>()
        .commit_trim::<m![KvChunk % 2]>()
        .commit();
    drop(k_split2);
    let scores_raw_4d: DmTensorView<
        '_,
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![Chunks, G # 4, TalkGroups, KvChunk],
    > = unsafe { scores_raw.view().reshape() };
    let scores_4d: DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![G, TalkGroups, Chunks, KvChunk],
    > = device
        .main
        .begin(scores_raw_4d)
        .fetch::<m![G, TalkGroups, Chunks, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![G, TalkGroups, Chunks, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G, TalkGroups, Chunks, KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![G, TalkGroups, Chunks, KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    drop(mask_vrf);
    let scores: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, KLen]> =
        unsafe { scores_4d.reshape() };

    let c_max_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .collect::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![GHeads], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let c_max_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .sub
        .begin(c_max_dm.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .to_vrf();
    let probs: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, KLen]> = device
        .main
        .begin(scores.view())
        .fetch::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .collect::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KLen / 4], m![KLen % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &c_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_final()
        .cast::<bf16, m![KLen % 8 # 16]>()
        .commit_trim::<m![KLen % 8]>()
        .commit();
    let c_sum_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![GHeads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let probs_3d: DmTensorView<
        '_,
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![GHeads, Chunks, KvChunk],
    > = unsafe { probs.view().reshape() };
    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![GHeads # 8],
        m![Chunks, KvChunk / 16, KvChunk % 16],
    > = device
        .sub
        .begin(probs_3d)
        .fetch::<m![GHeads # 8, Chunks, KvChunk / 16], m![KvChunk % 16]>()
        .collect::<m![GHeads # 8, Chunks, KvChunk / 16], m![KvChunk % 16]>()
        .to_trf();

    let acc: DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![Head / 32, GHeads # 8, Head % 32],
    > = device
        .main
        .begin(v_split2.view())
        .fetch::<m![Head / 32, Chunks], m![Head % 32]>()
        .switch::<PrefillAttnSlices, m![Head / 32, Chunks, KvChunk]>(
            SwitchConfig::CustomBroadcast { ring_size: 64 },
        )
        .collect::<m![Head / 32, Chunks, KvChunk, Head % 32 / 16], m![Head % 16]>()
        .contract_outer::<m![Head / 32, Chunks, KvChunk], m![Head % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Head % 32]>()
        .contract_time::<m![Head / 32]>()
        .contract_lane::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    (c_max_dm, c_sum_dm, acc, diff_dm)
}

#[allow(clippy::too_many_arguments)]
fn attend_chunk_next_split_g_k<
    G: AxisName,
    GHeads: AxisName,
    Gr: AttnGroup<G, GHeads>,
    Chunks: AxisName,
    KLen: AxisName,
>(
    device: &mut Device,
    q_trf: &TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![GHeads # 8],
        m![Head / 16, Head % 16 # 16],
    >,
    k_split2: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Chunks, Head]>,
    v_split2: DmTensor<bf16, Chip, AttnCluster, KvSplitSlices, m![Chunks, Head]>,
    diff_dm: &mut DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]>,
    running_max: &mut DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]>,
    running_sum: &mut DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]>,
    acc: &mut DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![Head / 32, GHeads # 8, Head % 32],
    >,
) {
    use BitReq::{Ignore, One};
    let next_diff: DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![G, KLen / 8], m![KLen % 8]>()
        .collect::<m![G, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, KLen::SIZE as i32)
        .vector_final()
        .commit_trim::<m![KLen % 8]>()
        .commit();
    *diff_dm = next_diff;
    let gt = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let mask_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![G, KLen]> = device
        .main
        .begin(diff_dm.view())
        .fetch::<m![G, KLen / 8], m![KLen % 8]>()
        .collect::<m![G, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_reinterpret::<f32>()
        .vector_narrow_split::<m![G, KLen / 4], m![KLen % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, Branched::imm(gt, MASKED_ATTN))
        .vector_widen_concat::<m![G, KLen / 8], m![KLen % 8]>()
        .vector_final()
        .commit_trim::<m![KLen % 8]>()
        .commit();
    let mask_3d: DmTensorView<
        '_,
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![G, Chunks, KvChunk],
    > = unsafe { mask_dm.view().reshape() };
    let mask_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![G, Chunks, KvChunk]> =
        device
            .sub
            .begin(mask_3d)
            .fetch::<m![G, Chunks, KvChunk / 8], m![KvChunk % 8]>()
            .collect::<m![G, Chunks, KvChunk / 8], m![KvChunk % 8]>()
            .to_vrf();

    let scores_raw: DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![Chunks, GHeads # 8, KvChunk],
    > = device
        .main
        .begin(k_split2.view())
        .fetch::<m![Chunks, Head / 16], m![Head % 16]>()
        .switch::<PrefillAttnSlices, m![Chunks, Head / 16, KvChunk]>(
            SwitchConfig::CustomBroadcast { ring_size: 64 },
        )
        .collect::<m![Chunks, Head / 16, KvChunk], m![Head % 16 # 16]>()
        .contract_outer::<m![Chunks, Head / 16, KvChunk], m![Head % 16 # 16], _, _, _>(q_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Chunks, KvChunk]>()
        .contract_lane::<m![Chunks, KvChunk], m![GHeads # 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Chunks, KvChunk, GHeads # 8 / 4], m![GHeads # 8 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_SCALE)
        .vector_widen_concat::<m![Chunks, KvChunk], m![GHeads # 8]>()
        .vector_final()
        .transpose::<m![Chunks, KvChunk / 2, GHeads # 8], m![KvChunk % 2 # 8]>()
        .commit_trim::<m![KvChunk % 2]>()
        .commit();
    drop(k_split2);
    let scores_raw_4d: DmTensorView<
        '_,
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![Chunks, G # 4, TalkGroups, KvChunk],
    > = unsafe { scores_raw.view().reshape() };
    let scores_4d: DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![G, TalkGroups, Chunks, KvChunk],
    > = device
        .main
        .begin(scores_raw_4d)
        .fetch::<m![G, TalkGroups, Chunks, KvChunk / 8], m![KvChunk % 8]>()
        .collect::<m![G, TalkGroups, Chunks, KvChunk / 8], m![KvChunk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![G, TalkGroups, Chunks, KvChunk / 4], m![KvChunk % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![G, TalkGroups, Chunks, KvChunk / 8], m![KvChunk % 8]>()
        .vector_final()
        .commit_trim::<m![KvChunk % 8]>()
        .commit();
    drop(mask_vrf);
    let scores: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, KLen]> =
        unsafe { scores_4d.reshape() };

    let r_max_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .sub
        .begin(running_max.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .to_vrf();
    let new_max_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .main
        .begin(scores.view())
        .fetch::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .collect::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![GHeads], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, &r_max_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let new_max_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> =
        device
            .sub
            .begin(new_max_dm.view())
            .fetch::<m![GHeads], m![1 # 8]>()
            .collect::<m![GHeads], m![1 # 8]>()
            .to_vrf();
    let alpha_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .main
        .begin(running_max.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![GHeads], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    *running_max = new_max_dm;
    let probs: DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, KLen]> = device
        .main
        .begin(scores.view())
        .fetch::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .collect::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KLen / 4], m![KLen % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &new_max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_final()
        .cast::<bf16, m![KLen % 8 # 16]>()
        .commit_trim::<m![KLen % 8]>()
        .commit();
    let c_sum_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .main
        .begin(probs.view())
        .fetch::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![GHeads, KLen / 8], m![KLen % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, KLen / 4], m![KLen % 4]>()
        .vector_intra_slice_reduce::<KLen, m![GHeads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let alpha_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .to_vrf();
    let c_sum_vrf: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .sub
        .begin(c_sum_dm.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .to_vrf();
    let new_sum_dm: DmTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, 1 # 8]> = device
        .main
        .begin(running_sum.view())
        .fetch::<m![GHeads], m![1 # 8]>()
        .collect::<m![GHeads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![GHeads, 1 # 4], m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &c_sum_vrf)
        .vector_widen_concat::<m![GHeads], m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    *running_sum = new_sum_dm;
    drop(c_sum_vrf);
    let alpha_bcast: VrfTensor<f32, Chip, AttnCluster, PrefillAttnSlices, m![GHeads # 8, 1 # 8]> =
        device
            .sub
            .begin(alpha_dm.view())
            .fetch::<m![GHeads # 8], m![1 # 8]>()
            .collect::<m![GHeads # 8], m![1 # 8]>()
            .to_vrf();
    let scaled_acc_dm: DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![Head / 32, GHeads # 8, Head % 32],
    > = device
        .main
        .begin(acc.view())
        .fetch::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Head / 32, GHeads # 8, Head % 32 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_bcast)
        .vector_widen_concat::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    let scaled_acc_vrf: VrfTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![Head / 32, GHeads # 8, Head % 32],
    > = device
        .sub
        .begin(scaled_acc_dm.view())
        .fetch::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
        .collect::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
        .to_vrf();
    let probs_3d: DmTensorView<
        '_,
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![GHeads, Chunks, KvChunk],
    > = unsafe { probs.view().reshape() };
    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![GHeads # 8],
        m![Chunks, KvChunk / 16, KvChunk % 16],
    > = device
        .sub
        .begin(probs_3d)
        .fetch::<m![GHeads # 8, Chunks, KvChunk / 16], m![KvChunk % 16]>()
        .collect::<m![GHeads # 8, Chunks, KvChunk / 16], m![KvChunk % 16]>()
        .to_trf();
    let new_acc: DmTensor<
        f32,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![Head / 32, GHeads # 8, Head % 32],
    > = device
        .main
        .begin(v_split2.view())
        .fetch::<m![Head / 32, Chunks], m![Head % 32]>()
        .switch::<PrefillAttnSlices, m![Head / 32, Chunks, KvChunk]>(
            SwitchConfig::CustomBroadcast { ring_size: 64 },
        )
        .collect::<m![Head / 32, Chunks, KvChunk, Head % 32 / 16], m![Head % 16]>()
        .contract_outer::<m![Head / 32, Chunks, KvChunk], m![Head % 32], _, _, _>(&probs_trf)
        .contract_packet::<m![Head % 32]>()
        .contract_time::<m![Head / 32]>()
        .contract_lane::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>(
            LaneMode::Sequential,
        )
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Head / 32, GHeads # 8, Head % 32 / 4], m![Head % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &scaled_acc_vrf)
        .vector_widen_concat::<m![Head / 32, GHeads # 8, Head % 32 / 8], m![Head % 8]>()
        .vector_final()
        .commit_trim::<m![Head % 8]>()
        .commit();
    *acc = new_acc;
}

// ============================================================================
// Fused Mixed Prefill + Active Decode Single-Launch (`FastAsrMixedLaunch`)
// ============================================================================
//
// SPM-lean single-launch 28-layer mixed prefill (`0..R::BLOCKS-1` 64-row aligned blocks)
// + active decode (`R::BLOCKS-1`, `WAVES in {1, 2, 8}`) + unified 151,936 LM head & argmax.
// Eliminates redundant `pf_chunk_ts` (`chunks[b] = aligned_chunks[b] + 1`), `pf_pair_slot_ts`
// (5-bit `pair_attn_flags`), and 6-descriptor `PreparedDecodeKvOffsets` so R=128..768 all fit
// comfortably inside RNGD Core SPM.

/// Minimal single-descriptor decode KV scatter for `FastAsrMixedLaunch`.
/// Inactive/prefill slots carry `SINK_POS` byte offsets so all 64 slots execute in one parallel
/// 256-slice TDMA scatter with zero per-layer offset-tiling copies or extra SPM descriptors.
#[inline(always)]
fn scatter_kv_decode_mixed<const WAVES: usize>(
    device: &mut Device,
    k_layer: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    v_layer: &mut HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    k_dm: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    v_dm: DmTensorView<'_, bf16, Chip, AttnCluster, AttnSlices, m![Head]>,
    kv_write_offsets: &HbmTensor<i32, Chip, m![TalkKvHeads, AsrBatch]>,
) {
    let k_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
        unsafe { k_layer.view_mut().reshape() };
    let v_flat: HbmTensorViewMut<'_, bf16, Chip, m![AsrKvSlots, Head]> =
        unsafe { v_layer.view_mut().reshape() };
    k_flat
        .scatter::<m![AsrKvSlots], m![Head]>()
        .by_byte_offsets(kv_write_offsets.view())
        .from_dm_view(&mut device.tdma, k_dm);
    v_flat
        .scatter::<m![AsrKvSlots], m![Head]>()
        .by_byte_offsets(kv_write_offsets.view())
        .from_dm_view(&mut device.tdma, v_dm);
}

/// Compact selective-wave decode attention using unified `KvChunk256` selective Pass-0 + ping-pong
/// (skips upper 128 keys for every wave with `wave_chunks[w] <= 2` and skips empty waves with
/// `wave_chunks[w] == 0`), keeping CoreImpCmd SPM tiny even for `R = 640 / 768`!
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn attend_asr_decode_dm_compact<const WAVES: usize, P>(
    device: &mut Device,
    k_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    v_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    q_dm_w: &DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TalkGroups, Head]>,
    mask_1024: &DmTensor<f32, Chip, AttnCluster, AttnSlicesW, m![MaxAsrKvChunks256, KvChunk256]>,
    active_chunks: usize,
    wave_chunks: &[usize; 8],
    wasted_128_256: usize,
    prefetch_last: impl FnOnce(&mut Device) -> P,
) -> (
    DmTensor<bf16, Chip, AttnCluster, AttnSlicesW, m![TalkGroups, Head]>,
    P,
) {
    let kv_lanes = 8usize;
    if active_chunks <= 4 {
        let (k0, v0) = load_decode_kv_256_pass0_pair::<WAVES>(
            device,
            k_layer,
            v_layer,
            wasted_128_256,
            wave_chunks,
            kv_lanes,
        );
        let pref = prefetch_last(device);
        let m0 = mask_1024
            .view()
            .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>(0);
        let s0 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
            device,
            q_dm_w,
            unsafe { k0.view().reshape() },
            m0,
        );
        drop(k0);
        let (_r_max, r_sum, acc) =
            attend_decode_pv_first::<KvChunk256, AttnSlicesW>(device, s0, unsafe {
                v0.view().reshape()
            });
        drop(v0);
        (
            finalize_attend_dm_g::<TalkGroups, AttnSlicesW>(device, &r_sum, &acc),
            pref,
        )
    } else {
        let (mut k_buf, mut v_buf) = load_decode_kv_256_pass0_pair::<WAVES>(
            device,
            k_layer,
            v_layer,
            wasted_128_256,
            wave_chunks,
            kv_lanes,
        );
        let m0 = mask_1024
            .view()
            .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>(0);
        let s0 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
            device,
            q_dm_w,
            unsafe { k_buf.view().reshape() },
            m0,
        );
        load_decode_kv_256_next_selective_into::<WAVES>(
            device,
            k_layer,
            &mut k_buf,
            1,
            active_chunks,
            wave_chunks,
            kv_lanes,
        );
        let (r_max, r_sum, acc) =
            attend_decode_pv_first::<KvChunk256, AttnSlicesW>(device, s0, unsafe {
                v_buf.view().reshape()
            });
        load_decode_kv_256_next_selective_into::<WAVES>(
            device,
            v_layer,
            &mut v_buf,
            1,
            active_chunks,
            wave_chunks,
            kv_lanes,
        );

        let m1 = mask_1024
            .view()
            .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>(1);
        let (r_sum, acc, pref) = if active_chunks <= 8 {
            let pref = prefetch_last(device);
            let s1 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                device,
                q_dm_w,
                unsafe { k_buf.view().reshape() },
                m1,
            );
            drop(k_buf);
            let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                device,
                s1,
                unsafe { v_buf.view().reshape() },
                r_max,
                r_sum,
                acc,
            );
            drop(r_max);
            drop(v_buf);
            (r_sum, acc, pref)
        } else {
            let s1 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                device,
                q_dm_w,
                unsafe { k_buf.view().reshape() },
                m1,
            );
            load_decode_kv_256_next_selective_into::<WAVES>(
                device,
                k_layer,
                &mut k_buf,
                2,
                active_chunks,
                wave_chunks,
                kv_lanes,
            );
            let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                device,
                s1,
                unsafe { v_buf.view().reshape() },
                r_max,
                r_sum,
                acc,
            );
            load_decode_kv_256_next_selective_into::<WAVES>(
                device,
                v_layer,
                &mut v_buf,
                2,
                active_chunks,
                wave_chunks,
                kv_lanes,
            );
            let m2 = mask_1024
                .view()
                .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>(2);
            if active_chunks <= 12 {
                let pref = prefetch_last(device);
                let s2 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                    device,
                    q_dm_w,
                    unsafe { k_buf.view().reshape() },
                    m2,
                );
                drop(k_buf);
                let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                    device,
                    s2,
                    unsafe { v_buf.view().reshape() },
                    r_max,
                    r_sum,
                    acc,
                );
                drop(r_max);
                drop(v_buf);
                (r_sum, acc, pref)
            } else {
                let s2 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                    device,
                    q_dm_w,
                    unsafe { k_buf.view().reshape() },
                    m2,
                );
                load_decode_kv_256_next_selective_into::<WAVES>(
                    device,
                    k_layer,
                    &mut k_buf,
                    3,
                    active_chunks,
                    wave_chunks,
                    kv_lanes,
                );
                let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                    device,
                    s2,
                    unsafe { v_buf.view().reshape() },
                    r_max,
                    r_sum,
                    acc,
                );
                load_decode_kv_256_next_selective_into::<WAVES>(
                    device,
                    v_layer,
                    &mut v_buf,
                    3,
                    active_chunks,
                    wave_chunks,
                    kv_lanes,
                );
                let m3 = mask_1024
                    .view()
                    .tile::<m![MaxAsrKvChunks256], 1, m![MaxAsrKvChunks256 = 1 # 4, KvChunk256]>(3);
                let pref = prefetch_last(device);
                let s3 = attend_decode_qk::<KvChunk256, AttnSlicesW, _>(
                    device,
                    q_dm_w,
                    unsafe { k_buf.view().reshape() },
                    m3,
                );
                drop(k_buf);
                let (r_max, r_sum, acc) = attend_decode_pv_next::<KvChunk256, AttnSlicesW>(
                    device,
                    s3,
                    unsafe { v_buf.view().reshape() },
                    r_max,
                    r_sum,
                    acc,
                );
                drop(r_max);
                drop(v_buf);
                (r_sum, acc, pref)
            }
        };
        (
            finalize_attend_dm_g::<TalkGroups, AttnSlicesW>(device, &r_sum, &acc),
            pref,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run_group_q_only<R: PrefillShape, G: AxisName, GHeads: AxisName, Gr: AttnGroup<G, GHeads>, P>(
    device: &mut Device,
    k_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    v_layer: &HbmTensor<bf16, Chip, m![TalkKvHeads, AsrBatch, MaxAsrKvChunks, KvChunk, Head]>,
    qkv_q: &HbmTensorView<
        '_,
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
    >,
    cos_all_dm: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, HalfHead]>,
    sin_all_dm: &DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, HalfHead]>,
    pos_all_dm: &DmTensor<i32, Chip, AttnCluster, PrefillAttnSlices, m![{ Tiles64<R> }, 1 # 8]>,
    q_w_dm: &DmTensorView<
        '_,
        bf16,
        Chip,
        AttnCluster,
        PrefillAttnSlices,
        m![TalkLayers = 1 # 28, Head],
    >,
    consts: &HoistedAsrAttnConsts<PrefillAttnSlices>,
    b0: usize,
    slot: usize,
    active_chunks: usize,
    prefetch: impl FnOnce(&mut Device) -> P,
) -> (
    DmTensor<bf16, Chip, AttnCluster, PrefillAttnSlices, m![G, TalkGroups, Head]>,
    P,
) {
    let q_group = Gr::load_and_rope_q_group::<R>(device, qkv_q, q_w_dm, cos_all_dm, sin_all_dm, b0);

    let q_flat: DmTensorView<'_, bf16, Chip, AttnCluster, PrefillAttnSlices, m![GHeads, Head]> =
        unsafe { q_group.view().reshape() };
    let (out_flat, next) = attend_asr_prefill_group::<R, G, GHeads, Gr, _>(
        device,
        k_layer,
        v_layer,
        q_flat,
        pos_all_dm,
        b0,
        consts,
        slot,
        active_chunks,
        prefetch,
    );
    (unsafe { out_flat.reshape() }, next)
}

def_store_attn_all!(store_single_to_attn_all, AttnG1, 1, []);
def_store_attn_all!(store_pair_to_attn_all, AttnG2, 2, [{ Tiles64<R> } = 2,]);
def_store_attn_all!(store_quad_to_attn_all, AttnG4, 4, [{ Tiles64<R> } = 4,]);
