//! 512-slice batched sparse/compressed multi-head latent attention (`C4`, `C128`, `SWA`) and
//! `64-B Key4` Top-K index selection leaves at full FP8 DPE throughput (`K_slice = 128`, `256-B` bursts).
//!
//! - Uses `[MaxRows / 128, Rw, HeadDim / 128, Heads, HeadDim % 128]` (`2,048-B` contiguous bursts)
//!   for `Q` and attention output so both load and store hit `1.40 TB/s` with zero DM-to-DM copy.
//! - Uses `256-B` full HBM3 gather bursts for BOTH paged KV (`KvLandSl` + `Sub InterTranspose(2, 1)`)
//!   and `64-B Key4` (`4`-key `256-B` coalesced blocks, `0` `InterSliceReduce`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::ops::attention::compressed::{Key4, RecordCodec};
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const UNMATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
const NEGATIVE: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const ZERO_TAG: TagGuard = TagGuard::matches([Ignore, One, Ignore, Ignore]);

axes![
    Rw = 128,
    RwSmall = 16,
    Kblk = 128,
    IdxGrp = 4,
    Key4Grp = 4,
    Key4Page = 32,
    Key4Block = 128,
    Key4Super256 = 256,
    Key4Pages8 = 8,
    KvPage32 = 32,
    CandPages = 80,
    GrpPages = 20,
    GrpPad = 24,
    TopBlocks4 = 4
];

type Cl = m![Rw / 64];
type AttnSl<Hd> = m![Rw % 64, Hd / 128];
type KvLandSl<Hd> = m![Rw % 64, Hd / 256, Kblk / 64];
type ScoreRedSl = m![Rw % 64, Kblk / 32];
type IdxSl = m![Rw % 64, IdxGrp];
type SelSl = m![Rw % 64, 1 # 4];

type SmallCl = m![RwSmall / 8];
type SmallAttnSl<Hd> = m![RwSmall % 8 # 64, Hd / 128];
type SmallKvLandSl<Hd> = m![RwSmall % 8 # 64, Hd / 256, Kblk / 64];
type SmallScoreRedSl = m![RwSmall % 8 # 64, Kblk / 32];
type SmallIdxSl = m![RwSmall % 8 # 64, IdxGrp];
type SmallSelSl = m![RwSmall % 8 # 64, 1 # 4];

/// Paged FP8 compressed KV cache (`[Pages, HeadDim]` = `512 B` per token).
pub type PagedLatentFp8<Pages, HeadDim, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![Pages, HeadDim]>;

/// Paged `16-KiB` contiguous `32`-token FP8 KV cache (`[Pages / 32, KvPage32(32), HeadDim]`).
pub type PagedLatentBlocks<Pages, HeadDim, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![Pages / 32, KvPage32, HeadDim]>;

/// Per-wave block gather byte offsets `[MaxRows / 128, MaxBlocks, Rw(128), Kblk(128)]`.
pub type BlockOffsets<MaxRows, MaxBlocks, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, MaxBlocks, Rw, Kblk]>;

/// Per-wave `32`-token page gather byte offsets `[MaxRows / 128, MaxBlocks, Rw(128), Kblk / 32]`.
pub type PageBlockOffsets<MaxRows, MaxBlocks, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, MaxBlocks, Rw, Kblk / 32]>;

/// Contiguous slice-blocked FP8 queries `[MaxRows, HeadDim / 128, Heads, HeadDim % 128]` (`2,048-B` bursts).
pub type QueryFp8<MaxRows, Heads, HeadDim, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![MaxRows, HeadDim / 128, Heads, HeadDim % 128]>;

/// Contiguous slice-blocked FP8 attention output `[MaxRows, HeadDim / 128, Heads, HeadDim % 128]` (`2,048-B` bursts).
pub type AttnOutFp8<MaxRows, Heads, HeadDim, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![MaxRows, HeadDim / 128, Heads, HeadDim % 128]>;

/// Paged `256-B` coalesced `4 × 64-B Key4` (`i8` packed E2M1) index cache `[Pages / 4, Key4Grp(4), IndexDim / 2]`.
pub type PagedKey4<Pages, IndexDim, Chips = Chip> =
    HbmTensor<i8, Chips, m![Pages / 4, Key4Grp, IndexDim / 2]>;

/// Paged `2,048-B` contiguous `32 × 64-B Key4` (`i8` packed E2M1) index cache `[Pages / 32, Key4Page(32), IndexDim / 2]`.
pub type PagedKey4Blocks<Pages, IndexDim, Chips = Chip> =
    HbmTensor<i8, Chips, m![Pages / 32, Key4Page, IndexDim / 2]>;

pub type PagedKey4SuperBlocks<Pages, IndexDim, Chips = Chip> =
    HbmTensor<i8, Chips, m![Pages / 128, Key4Block, IndexDim / 2]>;

pub type PagedKey4Blocks256<Pages, IndexDim, Chips = Chip> =
    HbmTensor<i8, Chips, m![Pages / 256, Key4Super256, IndexDim / 2]>;

/// Per-row index queries `[MaxRows, IndexHeads(64), IndexDim(128)]` in FP8.
pub type IndexQueryFp8<MaxRows, IndexHeads, IndexDim, Chips = Chip> =
    HbmTensor<f8e4m3, Chips, m![MaxRows, IndexHeads, IndexDim]>;

/// Candidate `256-B` block byte offsets for `BatchedIndexSelect`: `[MaxRows / 128, CandIters, Rw(128), IdxGrp(4), Kblk / 4]`.
pub type IndexCandOffsets<MaxRows, CandIters, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, CandIters, Rw, IdxGrp, Kblk / 4]>;

/// Candidate `2,048-B` page byte offsets for `BatchedIndexSelect`: `[MaxRows / 128, CandIters, Rw(128), IdxGrp(4), Kblk / 32]`.
pub type IndexPageOffsets<MaxRows, CandIters, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, CandIters, Rw, IdxGrp, Kblk / 32]>;

pub type IndexBlockOffsets<MaxRows, CandIters, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, CandIters, Rw, IdxGrp]>;

pub type IndexSuper256Offsets<MaxRows, FullIters, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, FullIters, Rw, IdxGrp]>;

pub type IndexTail32Offsets<MaxRows, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, Rw, IdxGrp]>;

pub type IndexCandKvPages<MaxRows, Chips = Chip> =
    HbmTensor<i32, Chips, m![MaxRows / 128, Rw, IdxGrp, GrpPad]>;

/// Selected candidate score summary `[MaxRows / 128, CandIters, Rw(128), IdxGrp(4), Kblk(128)]` in BF16.
pub type IndexScoresBf16<MaxRows, CandIters, Chips = Chip> =
    HbmTensor<bf16, Chips, m![MaxRows / 128, CandIters, Rw, IdxGrp, Kblk]>;

pub type IndexScores256Bf16<MaxRows, FullIters, Chips = Chip> =
    HbmTensor<bf16, Chips, m![MaxRows / 128, FullIters, Rw, IdxGrp, Key4Super256]>;

pub type IndexScores32Bf16<MaxRows, Chips = Chip> =
    HbmTensor<bf16, Chips, m![MaxRows / 128, Rw, IdxGrp, Key4Page]>;

/// 512-slice batched `64-B Key4` E2M1 -> FP8 DPE index scorer (`256-B` 4-key bursts, `0` `InterSliceReduce`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct BatchedIndexSelect<
    IndexHeads: AxisName,
    IndexDim: AxisName,
    MaxRows: AxisName,
    Chips: M = Chip,
>(PhantomData<fn() -> (IndexHeads, IndexDim, MaxRows, Chips)>);

impl<IndexHeads: AxisName, IndexDim: AxisName, MaxRows: AxisName, Chips: M + 'static>
    BatchedIndexSelect<IndexHeads, IndexDim, MaxRows, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_key4<Pages: AxisName, CandIters: AxisName, Rotary: AxisName>(
        &self,
        device: &mut Device,
        queries: &IndexQueryFp8<MaxRows, IndexHeads, IndexDim, Chips>,
        keys: &PagedKey4<Pages, IndexDim, Chips>,
        offsets: &IndexCandOffsets<MaxRows, CandIters, Chips>,
        live: &Value<Chips>,
        active_iters: usize,
        scale: f32,
        scores_out: &mut IndexScoresBf16<MaxRows, CandIters, Chips>,
    ) {
        let off_w = offsets.view();
        self.score_waves::<CandIters, Rotary>(
            device,
            queries,
            live,
            active_iters,
            scale,
            scores_out,
            |dev, wave_idx, it_idx, dst| {
                let it_off: HbmTensor<i32, Chips, m![Rw, IdxGrp, Kblk / 4]> = unsafe {
                    off_w
                        .clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters, Rw, IdxGrp, Kblk / 4]>(wave_idx)
                        .tile::<m![CandIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw, IdxGrp, Kblk / 4]>(it_idx)
                        .alias()
                };
                keys.view()
                    .gather::<m![Pages / 4], m![Key4Grp, IndexDim / 2]>()
                    .by_byte_offsets::<m![Rw, IdxGrp, Kblk / 4]>(&it_off)
                    .to_dm_view(&mut dev.tdma, unsafe {
                        dst.view_mut()
                            .reshape::<Chips, Cl, IdxSl, m![Kblk / 4, Key4Grp, IndexDim / 2]>()
                    });
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_key4_pages<Pages: AxisName, CandIters: AxisName, Rotary: AxisName>(
        &self,
        device: &mut Device,
        queries: &IndexQueryFp8<MaxRows, IndexHeads, IndexDim, Chips>,
        keys: &PagedKey4Blocks<Pages, IndexDim, Chips>,
        offsets: &IndexPageOffsets<MaxRows, CandIters, Chips>,
        live: &Value<Chips>,
        active_iters: usize,
        scale: f32,
        scores_out: &mut IndexScoresBf16<MaxRows, CandIters, Chips>,
    ) {
        let n_rows = live.extent::<m![MaxRows]>();
        if n_rows == 0 || active_iters == 0 {
            return;
        }
        if n_rows <= RwSmall::SIZE {
            self.score_key4_small::<Pages, CandIters, Rotary>(
                device,
                queries,
                keys,
                offsets,
                active_iters,
                scale,
                scores_out,
            );
            return;
        }
        let off_w = offsets.view();
        self.score_waves::<CandIters, Rotary>(
            device,
            queries,
            live,
            active_iters,
            scale,
            scores_out,
            |dev, wave_idx, it_idx, dst| {
                let it_off: HbmTensor<i32, Chips, m![Rw, IdxGrp, Kblk / 32]> = unsafe {
                    off_w
                        .clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters, Rw, IdxGrp, Kblk / 32]>(wave_idx)
                        .tile::<m![CandIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw, IdxGrp, Kblk / 32]>(it_idx)
                        .alias()
                };
                keys.view()
                    .gather::<m![Pages / 32], m![Key4Page, IndexDim / 2]>()
                    .by_byte_offsets::<m![Rw, IdxGrp, Kblk / 32]>(&it_off)
                    .to_dm_view(&mut dev.tdma, unsafe {
                        dst.view_mut()
                            .reshape::<Chips, Cl, IdxSl, m![Kblk / 32, Key4Page, IndexDim / 2]>()
                    });
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_key4_blocks<Pages: AxisName, CandIters: AxisName, Rotary: AxisName>(
        &self,
        device: &mut Device,
        queries: &IndexQueryFp8<MaxRows, IndexHeads, IndexDim, Chips>,
        keys: &PagedKey4SuperBlocks<Pages, IndexDim, Chips>,
        offsets: &IndexBlockOffsets<MaxRows, CandIters, Chips>,
        live: &Value<Chips>,
        active_iters: usize,
        scale: f32,
        scores_out: &mut IndexScoresBf16<MaxRows, CandIters, Chips>,
    ) {
        let off_w = offsets.view();
        self.score_waves::<CandIters, Rotary>(
            device,
            queries,
            live,
            active_iters,
            scale,
            scores_out,
            |dev, wave_idx, it_idx, dst| {
                let it_off: HbmTensor<i32, Chips, m![Rw, IdxGrp]> = unsafe {
                    off_w
                        .clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters, Rw, IdxGrp]>(wave_idx)
                        .tile::<m![CandIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw, IdxGrp]>(it_idx)
                        .alias()
                };
                keys.view()
                    .gather::<m![Pages / 128], m![Key4Block, IndexDim / 2]>()
                    .by_byte_offsets::<m![Rw, IdxGrp]>(&it_off)
                    .to_dm_view(&mut dev.tdma, unsafe {
                        dst.view_mut()
                            .reshape::<Chips, Cl, IdxSl, m![Key4Block, IndexDim / 2]>()
                    });
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_key4_256_plus_tail<Pages: AxisName, FullIters: AxisName, Rotary: AxisName>(
        &self,
        device: &mut Device,
        queries: &IndexQueryFp8<MaxRows, IndexHeads, IndexDim, Chips>,
        keys_256: &PagedKey4Blocks256<Pages, IndexDim, Chips>,
        keys_32: &PagedKey4Blocks<Pages, IndexDim, Chips>,
        off_256: &IndexSuper256Offsets<MaxRows, FullIters, Chips>,
        off_32: &IndexTail32Offsets<MaxRows, Chips>,
        live: &Value<Chips>,
        scale: f32,
        scores_256: &mut IndexScores256Bf16<MaxRows, FullIters, Chips>,
        scores_32: &mut IndexScores32Bf16<MaxRows, Chips>,
    ) {
        const {
            assert!(IndexHeads::SIZE == 64);
            assert!(IndexDim::SIZE == 128);
            assert!(FullIters::SIZE == 2);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        if waves == 0 {
            return;
        }
        let _ = RecordCodec::<IndexDim, Rotary, Key4<1>, Chips>::new();
        let q_w = unsafe {
            queries
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, IndexHeads, IndexDim]>()
        };
        let off256_w = off_256.view();
        let off32_w = off_32.view();

        type Idx1xSl<H> = m![Rw % 64, H / (H / 4)];
        let load_q = |dev: &mut Device,
                      wave_idx: usize,
                      dst: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            Idx1xSl<IndexHeads>,
            m![IndexHeads % 16, IndexDim],
        >| {
            q_w.clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IndexHeads, IndexDim]>(wave_idx)
                    .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let gather_256 = |dev: &mut Device,
                          wave_idx: usize,
                          it_idx: usize,
                          dst: &mut DmTensor<
            i8,
            Chips,
            Cl,
            IdxSl,
            m![Key4Super256, IndexDim / 2],
        >| {
            let it_off: HbmTensor<i32, Chips, m![Rw, IdxGrp]> = unsafe {
                off256_w
                        .clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), FullIters, Rw, IdxGrp]>(wave_idx)
                        .tile::<m![FullIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), FullIters = 1 # FullIters, Rw, IdxGrp]>(it_idx)
                        .alias()
            };
            keys_256
                .view()
                .gather::<m![Pages / 256], m![Key4Super256, IndexDim / 2]>()
                .by_byte_offsets::<m![Rw, IdxGrp]>(&it_off)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let gather_32 =
            |dev: &mut Device,
             wave_idx: usize,
             dst: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Key4Page, IndexDim / 2]>| {
                let it_off: HbmTensor<i32, Chips, m![Rw, IdxGrp]> = unsafe {
                    off32_w
                        .clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IdxGrp]>(wave_idx)
                        .alias()
                };
                keys_32
                    .view()
                    .gather::<m![Pages / 32], m![Key4Page, IndexDim / 2]>()
                    .by_byte_offsets::<m![Rw, IdxGrp]>(&it_off)
                    .to_dm_view(&mut dev.tdma, dst.view_mut());
            };

        let pos = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
        let score_256 =
            |dev: &mut Device,
             w: usize,
             it: usize,
             k4_buf: &DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]>,
             q_trf: &TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                IdxSl,
                m![IndexHeads % 8],
                m![
                    IndexDim / 64,
                    IndexHeads % 16 / 8,
                    IndexHeads / 16,
                    IndexDim % 64
                ],
            >,
             scores_256_dm: &mut DmTensor<
                bf16,
                Chips,
                Cl,
                IdxSl,
                m![MaxRows / 128, FullIters, Key4Super256],
            >| {
                let k_f4_view = unsafe {
                    k4_buf
                        .view()
                        .reinterpret::<f4e2m1, m![Key4Super256, IndexDim]>()
                };
                dev.main
                    .begin(k_f4_view)
                    .fetch::<m![Key4Super256, IndexDim / 32], m![IndexDim % 32]>()
                    .fetch_table_lookup::<f8e4m3>()
                    .collect::<m![Key4Super256, IndexDim / 32], m![IndexDim % 32]>()
                    .contract_outer::<
                        m![Key4Super256, IndexDim / 64, IndexHeads % 16 / 8, IndexHeads / 16],
                        m![IndexDim % 64],
                        _,
                        _,
                        _,
                    >(q_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Key4Super256, IndexHeads % 16 / 8, IndexHeads / 16]>()
                    .contract_lane::<
                        m![Key4Super256, IndexHeads % 16 / 8, IndexHeads / 16],
                        m![IndexHeads % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32); 4]))
                    .vector_narrow_split::<
                        m![Key4Super256, IndexHeads % 16 / 8, IndexHeads / 16, IndexHeads % 8 / 4],
                        m![IndexHeads % 4],
                    >()
                    .vector_fp_binary(
                        FpBinaryOp::MulF(FpMulAlu::Mul0),
                        Branched::imm(pos, scale).imm(TagGuard::all(), 0.0f32),
                    )
                    .vector_intra_slice_reduce::<IndexHeads, m![Key4Super256], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .cast::<bf16, m![1 # 16]>()
                    .transpose::<m![Key4Super256 / 4], m![Key4Super256 % 4 # 16]>()
                    .commit_trim::<m![Key4Super256 % 4]>()
                    .commit_view(
                        scores_256_dm
                            .view_mut()
                            .tile::<
                                m![MaxRows / 128],
                                1,
                                m![MaxRows / 128 = 1 #{!} (MaxRows / 128), FullIters, Key4Super256],
                            >(w)
                            .tile::<
                                m![FullIters],
                                1,
                                m![
                                    MaxRows / 128 = 1 #{!} (MaxRows / 128),
                                    FullIters = 1 #{!} FullIters,
                                    Key4Super256
                                ],
                            >(it),
                    );
            };
        let score_32 = |dev: &mut Device,
                        w: usize,
                        k4_buf: &DmTensor<i8, Chips, Cl, IdxSl, m![Key4Page, IndexDim / 2]>,
                        q_trf: &TrfTensor<
            f8e4m3,
            Chips,
            Cl,
            IdxSl,
            m![IndexHeads % 8],
            m![
                IndexDim / 64,
                IndexHeads % 16 / 8,
                IndexHeads / 16,
                IndexDim % 64
            ],
        >,
                        scores_32_dm: &mut DmTensor<
            bf16,
            Chips,
            Cl,
            IdxSl,
            m![MaxRows / 128, Key4Page],
        >| {
            let k_f4_view = unsafe {
                k4_buf
                    .view()
                    .reinterpret::<f4e2m1, m![Key4Page, IndexDim]>()
            };
            dev.main
                .begin(k_f4_view)
                .fetch::<m![Key4Page, IndexDim / 32], m![IndexDim % 32]>()
                .fetch_table_lookup::<f8e4m3>()
                .collect::<m![Key4Page, IndexDim / 32], m![IndexDim % 32]>()
                .contract_outer::<
                    m![Key4Page, IndexDim / 64, IndexHeads % 16 / 8, IndexHeads / 16],
                    m![IndexDim % 64],
                    _,
                    _,
                    _,
                >(q_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Key4Page, IndexHeads % 16 / 8, IndexHeads / 16]>()
                .contract_lane::<
                    m![Key4Page, IndexHeads % 16 / 8, IndexHeads / 16],
                    m![IndexHeads % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32); 4]))
                .vector_narrow_split::<
                    m![Key4Page, IndexHeads % 16 / 8, IndexHeads / 16, IndexHeads % 8 / 4],
                    m![IndexHeads % 4],
                >()
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    Branched::imm(pos, scale).imm(TagGuard::all(), 0.0f32),
                )
                .vector_intra_slice_reduce::<IndexHeads, m![Key4Page], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .cast::<bf16, m![1 # 16]>()
                .transpose::<m![Key4Page / 4], m![Key4Page % 4 # 16]>()
                .commit_trim::<m![Key4Page % 4]>()
                .commit_view(scores_32_dm.view_mut().tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Key4Page],
                >(w));
        };
        let run_wave = |dev: &mut Device,
                        w: usize,
                        has_next: bool,
                        q_cur: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            Idx1xSl<IndexHeads>,
            m![IndexHeads % 16, IndexDim],
        >,
                        q_next: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            Idx1xSl<IndexHeads>,
            m![IndexHeads % 16, IndexDim],
        >,
                        k4_a: &mut DmTensor<
            i8,
            Chips,
            Cl,
            IdxSl,
            m![Key4Super256, IndexDim / 2],
        >,
                        k4_b: &mut DmTensor<
            i8,
            Chips,
            Cl,
            IdxSl,
            m![Key4Super256, IndexDim / 2],
        >,
                        k4_t: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Key4Page, IndexDim / 2]>,
                        scores_256_dm: &mut DmTensor<
            bf16,
            Chips,
            Cl,
            IdxSl,
            m![MaxRows / 128, FullIters, Key4Super256],
        >,
                        scores_32_dm: &mut DmTensor<
            bf16,
            Chips,
            Cl,
            IdxSl,
            m![MaxRows / 128, Key4Page],
        >| {
            gather_256(dev, w, 1, k4_b);
            gather_32(dev, w, k4_t);
            if has_next {
                load_q(dev, w + 1, q_next);
            }
            let q_trf: TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                IdxSl,
                m![IndexHeads % 8],
                m![
                    IndexDim / 64,
                    IndexHeads % 16 / 8,
                    IndexHeads / 16,
                    IndexDim % 64
                ],
            > = dev
                .sub
                .begin(q_cur.view())
                .fetch::<m![IndexHeads % 8, IndexDim / 64, IndexHeads % 16 / 8], m![IndexDim % 64]>(
                )
                .switch::<IdxSl, m![
                    IndexHeads % 8,
                    IndexDim / 64,
                    IndexHeads % 16 / 8,
                    IndexHeads / 16
                ]>(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 1,
                })
                .collect::<m![
                    IndexHeads % 8,
                    IndexDim / 64,
                    IndexHeads % 16 / 8,
                    IndexHeads / 16,
                    IndexDim % 64 / 32
                ], m![IndexDim % 32]>()
                .to_trf();
            score_256(dev, w, 0, k4_a, &q_trf, scores_256_dm);
            if has_next {
                gather_256(dev, w + 1, 0, k4_a);
            }
            score_256(dev, w, 1, k4_b, &q_trf, scores_256_dm);
            score_32(dev, w, k4_t, &q_trf, scores_32_dm);
        };

        let mut q_a: DmTensor<
            f8e4m3,
            Chips,
            Cl,
            Idx1xSl<IndexHeads>,
            m![IndexHeads % 16, IndexDim],
        > = DmTensor::new();
        let mut q_b: DmTensor<
            f8e4m3,
            Chips,
            Cl,
            Idx1xSl<IndexHeads>,
            m![IndexHeads % 16, IndexDim],
        > = DmTensor::new();
        let mut k4_a: DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]> =
            DmTensor::new();
        let mut k4_b: DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]> =
            DmTensor::new();
        let mut k4_t: DmTensor<i8, Chips, Cl, IdxSl, m![Key4Page, IndexDim / 2]> = DmTensor::new();
        let mut scores_256_dm: DmTensor<
            bf16,
            Chips,
            Cl,
            IdxSl,
            m![MaxRows / 128, FullIters, Key4Super256],
        > = DmTensor::new();
        let mut scores_32_dm: DmTensor<bf16, Chips, Cl, IdxSl, m![MaxRows / 128, Key4Page]> =
            DmTensor::new();
        let make_q_trf = |dev: &mut Device,
                          q_cur: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            Idx1xSl<IndexHeads>,
            m![IndexHeads % 16, IndexDim],
        >|
         -> TrfTensor<
            f8e4m3,
            Chips,
            Cl,
            IdxSl,
            m![IndexHeads % 8],
            m![
                IndexDim / 64,
                IndexHeads % 16 / 8,
                IndexHeads / 16,
                IndexDim % 64
            ],
        > {
            dev.sub
                .begin(q_cur.view())
                .fetch::<m![IndexHeads % 8, IndexDim / 64, IndexHeads % 16 / 8], m![IndexDim % 64]>(
                )
                .switch::<IdxSl, m![
                    IndexHeads % 8,
                    IndexDim / 64,
                    IndexHeads % 16 / 8,
                    IndexHeads / 16
                ]>(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 1,
                })
                .collect::<m![
                    IndexHeads % 8,
                    IndexDim / 64,
                    IndexHeads % 16 / 8,
                    IndexHeads / 16,
                    IndexDim % 64 / 32
                ], m![IndexDim % 32]>()
                .to_trf()
        };
        let score_256_dm_out =
            |dev: &mut Device,
             k4_buf: &DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]>,
             q_trf: &TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                IdxSl,
                m![IndexHeads % 8],
                m![
                    IndexDim / 64,
                    IndexHeads % 16 / 8,
                    IndexHeads / 16,
                    IndexDim % 64
                ],
            >|
             -> DmTensor<bf16, Chips, Cl, IdxSl, m![Key4Super256]> {
                let k_f4_view = unsafe {
                    k4_buf
                        .view()
                        .reinterpret::<f4e2m1, m![Key4Super256, IndexDim]>()
                };
                dev.main
                    .begin(k_f4_view)
                    .fetch::<m![Key4Super256, IndexDim / 32], m![IndexDim % 32]>()
                    .fetch_table_lookup::<f8e4m3>()
                    .collect::<m![Key4Super256, IndexDim / 32], m![IndexDim % 32]>()
                    .contract_outer::<
                        m![Key4Super256, IndexDim / 64, IndexHeads % 16 / 8, IndexHeads / 16],
                        m![IndexDim % 64],
                        _,
                        _,
                        _,
                    >(q_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Key4Super256, IndexHeads % 16 / 8, IndexHeads / 16]>()
                    .contract_lane::<
                        m![Key4Super256, IndexHeads % 16 / 8, IndexHeads / 16],
                        m![IndexHeads % 8],
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32); 4]))
                    .vector_narrow_split::<
                        m![Key4Super256, IndexHeads % 16 / 8, IndexHeads / 16, IndexHeads % 8 / 4],
                        m![IndexHeads % 4],
                    >()
                    .vector_fp_binary(
                        FpBinaryOp::MulF(FpMulAlu::Mul0),
                        Branched::imm(pos, scale).imm(TagGuard::all(), 0.0f32),
                    )
                    .vector_intra_slice_reduce::<IndexHeads, m![Key4Super256], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .cast::<bf16, m![1 # 16]>()
                    .transpose::<m![Key4Super256 / 4], m![Key4Super256 % 4 # 16]>()
                    .commit_trim::<m![Key4Super256 % 4]>()
                    .commit()
            };
        let store_s256 =
            |dev: &mut Device,
             w: usize,
             it: usize,
             s_dm: DmTensor<bf16, Chips, Cl, IdxSl, m![Key4Super256]>,
             scores_256: &mut IndexScores256Bf16<MaxRows, FullIters, Chips>| {
                s_dm.view().to_hbm_view(
                &mut dev.tdma,
                scores_256
                    .view_mut()
                    .tile::<
                        m![MaxRows / 128],
                        1,
                        m![MaxRows / 128 = 1 #{!} (MaxRows / 128), FullIters, Rw, IdxGrp, Key4Super256],
                    >(w)
                    .tile::<
                        m![FullIters],
                        1,
                        m![
                            MaxRows / 128 = 1 #{!} (MaxRows / 128),
                            FullIters = 1 #{!} FullIters,
                            Rw,
                            IdxGrp,
                            Key4Super256
                        ],
                    >(it),
            );
            };
        let run_wave_stream =
            |dev: &mut Device,
             w: usize,
             has_next: bool,
             q_cur: &DmTensor<
                f8e4m3,
                Chips,
                Cl,
                Idx1xSl<IndexHeads>,
                m![IndexHeads % 16, IndexDim],
            >,
             q_next: &mut DmTensor<
                f8e4m3,
                Chips,
                Cl,
                Idx1xSl<IndexHeads>,
                m![IndexHeads % 16, IndexDim],
            >,
             k4_a: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]>,
             k4_b: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]>,
             k4_t: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Key4Page, IndexDim / 2]>,
             scores_32_dm: &mut DmTensor<bf16, Chips, Cl, IdxSl, m![MaxRows / 128, Key4Page]>,
             scores_256: &mut IndexScores256Bf16<MaxRows, FullIters, Chips>| {
                gather_256(dev, w, 1, k4_b);
                gather_32(dev, w, k4_t);
                if has_next {
                    load_q(dev, w + 1, q_next);
                }
                let q_trf = make_q_trf(dev, q_cur);
                let s0 = score_256_dm_out(dev, k4_a, &q_trf);
                if has_next {
                    gather_256(dev, w + 1, 0, k4_a);
                }
                let s1 = score_256_dm_out(dev, k4_b, &q_trf);
                store_s256(dev, w, 0, s0, scores_256);
                score_32(dev, w, k4_t, &q_trf, scores_32_dm);
                store_s256(dev, w, 1, s1, scores_256);
            };
        type Scores32BurstSl<R> = m![Rw % 64, R / 128 % 4];
        let store_s32_burst = |dev: &mut Device,
                               scores_32_dm: &DmTensor<
            bf16,
            Chips,
            Cl,
            IdxSl,
            m![MaxRows / 128, Key4Page],
        >,
                               scores_32: &mut IndexScores32Bf16<MaxRows, Chips>,
                               half: bool| {
            let s32_burst: DmTensor<
                bf16,
                Chips,
                Cl,
                Scores32BurstSl<MaxRows>,
                m![MaxRows / 128 / 4, IdxGrp, Key4Page],
            > = dev
                .sub
                .begin(scores_32_dm.view())
                .fetch::<m![MaxRows / 128 / 4, MaxRows / 128 % 4, Key4Page / 16], m![Key4Page % 16]>()
                .switch::<Scores32BurstSl<MaxRows>, m![MaxRows / 128 / 4, Key4Page / 16, IdxGrp]>(
                    SwitchConfig::InterTranspose {
                        slice1: 4,
                        slice0: 1,
                        time0: 2,
                    },
                )
                .collect::<m![MaxRows / 128 / 4, Key4Page / 16, IdxGrp], m![Key4Page % 16]>()
                .commit_trim::<m![Key4Page % 16]>()
                .commit();
            if half {
                s32_burst
                    .view()
                    .tile::<
                        m![MaxRows / 128 / 4],
                        1,
                        m![MaxRows / 128 / 4 = 1 # (MaxRows / 128 / 4), IdxGrp, Key4Page],
                    >(0)
                    .to_hbm_view(
                        &mut dev.tdma,
                        unsafe {
                            scores_32.view_mut().reshape::<
                                Chips,
                                m![MaxRows / 128 / 4, MaxRows / 128 % 4, Rw, IdxGrp, Key4Page],
                            >()
                        }
                        .tile::<
                            m![MaxRows / 128 / 4],
                            1,
                            m![
                                MaxRows / 128 / 4 = 1 #{!} (MaxRows / 128 / 4),
                                MaxRows / 128 % 4,
                                Rw,
                                IdxGrp,
                                Key4Page
                            ],
                        >(0),
                    );
            } else {
                s32_burst.view().to_hbm_view(&mut dev.tdma, unsafe {
                    scores_32.view_mut().reshape::<Chips, m![
                        MaxRows / 128 / 4,
                        MaxRows / 128 % 4,
                        Rw,
                        IdxGrp,
                        Key4Page
                    ]>()
                });
            }
        };
        load_q(device, 0, &mut q_a);
        gather_256(device, 0, 0, &mut k4_a);

        if waves == 4 {
            run_wave_stream(
                device,
                0,
                true,
                &q_a,
                &mut q_b,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            run_wave_stream(
                device,
                1,
                true,
                &q_b,
                &mut q_a,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            run_wave_stream(
                device,
                2,
                true,
                &q_a,
                &mut q_b,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            run_wave_stream(
                device,
                3,
                false,
                &q_b,
                &mut q_a,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            drop(q_a);
            drop(q_b);
            drop(k4_a);
            drop(k4_b);
            drop(k4_t);
            store_s32_burst(device, &scores_32_dm, scores_32, true);
        } else if waves == 8 {
            run_wave_stream(
                device,
                0,
                true,
                &q_a,
                &mut q_b,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            run_wave_stream(
                device,
                1,
                true,
                &q_b,
                &mut q_a,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            run_wave_stream(
                device,
                2,
                true,
                &q_a,
                &mut q_b,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            run_wave_stream(
                device,
                3,
                true,
                &q_b,
                &mut q_a,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            run_wave_stream(
                device,
                4,
                true,
                &q_a,
                &mut q_b,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            run_wave_stream(
                device,
                5,
                true,
                &q_b,
                &mut q_a,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            run_wave_stream(
                device,
                6,
                true,
                &q_a,
                &mut q_b,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            run_wave_stream(
                device,
                7,
                false,
                &q_b,
                &mut q_a,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                &mut scores_32_dm,
                scores_256,
            );
            drop(q_a);
            drop(q_b);
            drop(k4_a);
            drop(k4_b);
            drop(k4_t);
            store_s32_burst(device, &scores_32_dm, scores_32, false);
        } else {
            let pairs = waves / 2;
            for pair in 0..pairs {
                let w0 = pair * 2;
                let w1 = w0 + 1;
                run_wave(
                    device,
                    w0,
                    true,
                    &q_a,
                    &mut q_b,
                    &mut k4_a,
                    &mut k4_b,
                    &mut k4_t,
                    &mut scores_256_dm,
                    &mut scores_32_dm,
                );
                run_wave(
                    device,
                    w1,
                    w1 + 1 < waves,
                    &q_b,
                    &mut q_a,
                    &mut k4_a,
                    &mut k4_b,
                    &mut k4_t,
                    &mut scores_256_dm,
                    &mut scores_32_dm,
                );
            }
            if waves % 2 == 1 {
                run_wave(
                    device,
                    waves - 1,
                    false,
                    &q_a,
                    &mut q_b,
                    &mut k4_a,
                    &mut k4_b,
                    &mut k4_t,
                    &mut scores_256_dm,
                    &mut scores_32_dm,
                );
            }
            drop(q_a);
            drop(q_b);
            drop(k4_a);
            drop(k4_b);
            drop(k4_t);
            if waves <= 4 {
                scores_256_dm
                    .view()
                    .tile::<
                        m![MaxRows / 128],
                        4,
                        m![MaxRows / 128 = 4 # (MaxRows / 128), FullIters, Key4Super256],
                    >(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        scores_256.view_mut().tile::<
                            m![MaxRows / 128],
                            4,
                            m![MaxRows / 128 = 4 #{!} (MaxRows / 128), FullIters, Rw, IdxGrp, Key4Super256],
                        >(0),
                    );
                scores_32_dm
                    .view()
                    .tile::<m![MaxRows / 128], 4, m![MaxRows / 128 = 4 # (MaxRows / 128), Key4Page]>(0)
                    .to_hbm_view(
                        &mut device.tdma,
                        scores_32.view_mut().tile::<
                            m![MaxRows / 128],
                            4,
                            m![MaxRows / 128 = 4 #{!} (MaxRows / 128), Rw, IdxGrp, Key4Page],
                        >(0),
                    );
            } else {
                scores_256_dm
                    .view()
                    .to_hbm_view(&mut device.tdma, scores_256.view_mut());
                scores_32_dm
                    .view()
                    .to_hbm_view(&mut device.tdma, scores_32.view_mut());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_key4_256_plus_tail_topk<
        Pages: AxisName,
        FullIters: AxisName,
        Rotary: AxisName,
        MaxBlocks: AxisName,
    >(
        &self,
        device: &mut Device,
        queries: &IndexQueryFp8<MaxRows, IndexHeads, IndexDim, Chips>,
        keys_256: &PagedKey4Blocks256<Pages, IndexDim, Chips>,
        keys_32: &PagedKey4Blocks<Pages, IndexDim, Chips>,
        off_256: &IndexSuper256Offsets<MaxRows, FullIters, Chips>,
        off_32: &IndexTail32Offsets<MaxRows, Chips>,
        cand_kv_pages: &IndexCandKvPages<MaxRows, Chips>,
        ranks: &HbmTensor<i32, Chips, m![GrpPad]>,
        live: &Value<Chips>,
        scale: f32,
        out_offsets: &mut PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
    ) {
        const {
            assert!(IndexHeads::SIZE == 64);
            assert!(IndexDim::SIZE == 128);
            assert!(FullIters::SIZE == 2);
            assert!(GrpPad::SIZE == 24);
            assert!(MaxBlocks::SIZE >= 5);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        if n_rows == 0 {
            return;
        }
        if n_rows <= RwSmall::SIZE {
            self.score_key4_256_plus_tail_topk_small::<Pages, FullIters, Rotary, MaxBlocks>(
                device,
                queries,
                keys_256,
                keys_32,
                off_256,
                off_32,
                cand_kv_pages,
                ranks,
                scale,
                out_offsets,
            );
            return;
        }
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        let _ = RecordCodec::<IndexDim, Rotary, Key4<1>, Chips>::new();

        let ranks_dm: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> =
            ranks.view().to_dm(&mut device.tdma);
        let ranks_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .to_vrf();

        let q_w = unsafe {
            queries
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, IndexHeads, IndexDim]>()
        };
        let off256_w = off_256.view();
        let off32_w = off_32.view();
        let cand_w = cand_kv_pages.view();

        let load_q =
            |dev: &mut Device,
             wave_idx: usize,
             dst: &mut DmTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads, IndexDim]>| {
                q_w.clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IndexHeads, IndexDim]>(wave_idx)
                    .to_dm_view(&mut dev.tdma, dst.view_mut());
            };
        let gather_256 = |dev: &mut Device,
                          wave_idx: usize,
                          it_idx: usize,
                          dst: &mut DmTensor<
            i8,
            Chips,
            Cl,
            IdxSl,
            m![Key4Super256, IndexDim / 2],
        >| {
            let it_off: HbmTensor<i32, Chips, m![Rw, IdxGrp]> = unsafe {
                off256_w
                        .clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), FullIters, Rw, IdxGrp]>(wave_idx)
                        .tile::<m![FullIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), FullIters = 1 # FullIters, Rw, IdxGrp]>(it_idx)
                        .alias()
            };
            keys_256
                .view()
                .gather::<m![Pages / 256], m![Key4Super256, IndexDim / 2]>()
                .by_byte_offsets::<m![Rw, IdxGrp]>(&it_off)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let gather_32 =
            |dev: &mut Device,
             wave_idx: usize,
             dst: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Key4Page, IndexDim / 2]>| {
                let it_off: HbmTensor<i32, Chips, m![Rw, IdxGrp]> = unsafe {
                    off32_w
                        .clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IdxGrp]>(wave_idx)
                        .alias()
                };
                keys_32
                    .view()
                    .gather::<m![Pages / 32], m![Key4Page, IndexDim / 2]>()
                    .by_byte_offsets::<m![Rw, IdxGrp]>(&it_off)
                    .to_dm_view(&mut dev.tdma, dst.view_mut());
            };

        let pos = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        let score_256_pmax =
            |dev: &mut Device,
             slot: usize,
             k4_buf: &DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]>,
             q_trf: &TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                IdxSl,
                m![IndexHeads % 8],
                m![IndexHeads / 8, IndexDim],
            >,
             page_scores: &mut DmTensor<f32, Chips, Cl, IdxSl, m![GrpPad]>| {
                let k_f4_view = unsafe {
                    k4_buf
                        .view()
                        .reinterpret::<f4e2m1, m![Key4Super256, IndexDim]>()
                };
                let s_dm: DmTensor<bf16, Chips, Cl, IdxSl, m![Key4Super256]> = dev
                .main
                .begin(k_f4_view)
                .fetch::<m![Key4Super256, IndexDim / 32], m![IndexDim % 32]>()
                .fetch_table_lookup::<f8e4m3>()
                .collect::<m![Key4Super256, IndexDim / 32], m![IndexDim % 32]>()
                .contract_outer::<
                    m![Key4Super256, IndexDim / 64, IndexHeads / 8],
                    m![IndexDim % 64],
                    _,
                    _,
                    _,
                >(q_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Key4Super256, IndexHeads / 8]>()
                .contract_lane::<m![Key4Super256, IndexHeads / 8], m![IndexHeads % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32); 4]))
                .vector_narrow_split::<
                    m![Key4Super256, IndexHeads / 8, IndexHeads % 8 / 4],
                    m![IndexHeads % 4],
                >()
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    Branched::imm(pos, scale).imm(TagGuard::all(), 0.0f32),
                )
                .vector_intra_slice_reduce::<IndexHeads, m![Key4Super256], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .cast::<bf16, m![1 # 16]>()
                .transpose::<m![Key4Super256 / 4], m![Key4Super256 % 4 # 16]>()
                .commit_trim::<m![Key4Super256 % 4]>()
                .commit();
                let s_pages = unsafe {
                    s_dm.view()
                        .reshape::<Chips, Cl, IdxSl, m![Key4Pages8, Key4Page]>()
                };
                dev.main
                .begin(s_pages)
                .fetch::<m![Key4Pages8, Key4Page / 16], m![Key4Page % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Key4Pages8, Key4Page / 16, Key4Page % 16 / 8], m![Key4Page % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Key4Pages8, Key4Page / 4], m![Key4Page % 4]>()
                .vector_intra_slice_reduce::<Key4Page, m![Key4Pages8], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .transpose::<m![Key4Pages8 / 2], m![Key4Pages8 % 2 # 8]>()
                .commit_trim::<m![Key4Pages8 % 2]>()
                .commit_view(
                    unsafe {
                        page_scores.view_mut().reshape::<
                            Chips,
                            Cl,
                            IdxSl,
                            m![GrpPad / 8, Key4Pages8 / 2, Key4Pages8 % 2],
                        >()
                    }
                    .tile::<
                        m![GrpPad / 8],
                        1,
                        m![GrpPad / 8 = 1 #{!} (GrpPad / 8), Key4Pages8 / 2, Key4Pages8 % 2],
                    >(slot),
                );
            };
        let score_32_pmax =
            |dev: &mut Device,
             k4_buf: &DmTensor<i8, Chips, Cl, IdxSl, m![Key4Page, IndexDim / 2]>,
             q_trf: &TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                IdxSl,
                m![IndexHeads % 8],
                m![IndexHeads / 8, IndexDim],
            >,
             page_scores: &mut DmTensor<f32, Chips, Cl, IdxSl, m![GrpPad]>| {
                let k_f4_view = unsafe {
                    k4_buf
                        .view()
                        .reinterpret::<f4e2m1, m![Key4Page, IndexDim]>()
                };
                let s_dm: DmTensor<bf16, Chips, Cl, IdxSl, m![Key4Page]> = dev
                .main
                .begin(k_f4_view)
                .fetch::<m![Key4Page, IndexDim / 32], m![IndexDim % 32]>()
                .fetch_table_lookup::<f8e4m3>()
                .collect::<m![Key4Page, IndexDim / 32], m![IndexDim % 32]>()
                .contract_outer::<
                    m![Key4Page, IndexDim / 64, IndexHeads / 8],
                    m![IndexDim % 64],
                    _,
                    _,
                    _,
                >(q_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Key4Page, IndexHeads / 8]>()
                .contract_lane::<m![Key4Page, IndexHeads / 8], m![IndexHeads % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32); 4]))
                .vector_narrow_split::<
                    m![Key4Page, IndexHeads / 8, IndexHeads % 8 / 4],
                    m![IndexHeads % 4],
                >()
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    Branched::imm(pos, scale).imm(TagGuard::all(), 0.0f32),
                )
                .vector_intra_slice_reduce::<IndexHeads, m![Key4Page], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .cast::<bf16, m![1 # 16]>()
                .transpose::<m![Key4Page / 4], m![Key4Page % 4 # 16]>()
                .commit_trim::<m![Key4Page % 4]>()
                .commit();
                dev.main
                    .begin(s_dm.view())
                    .fetch::<m![Key4Page / 16], m![Key4Page % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Key4Page / 16, Key4Page % 16 / 8], m![Key4Page % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Key4Page / 4], m![Key4Page % 4]>()
                    .vector_intra_slice_reduce::<Key4Page, m![1], m![1 # 4]>(
                        IntraSliceReduceOpF32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit_view(
                        unsafe {
                            page_scores
                                .view_mut()
                                .reshape::<Chips, Cl, IdxSl, m![GrpPad / 8, 1 # 8]>()
                        }
                        .tile::<m![GrpPad / 8], 1, m![GrpPad / 8 = 1 #{!} (GrpPad / 8), 1 # 8]>(2),
                    );
            };

        let run_wave =
            |dev: &mut Device,
             w: usize,
             has_next: bool,
             q_cur: &DmTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads, IndexDim]>,
             q_next: &mut DmTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads, IndexDim]>,
             k4_a: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]>,
             k4_b: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]>,
             k4_t: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Key4Page, IndexDim / 2]>,
             out_offsets: &mut PageBlockOffsets<MaxRows, MaxBlocks, Chips>| {
                gather_256(dev, w, 1, k4_b);
                let cand_off_dm: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = cand_w
                    .clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IdxGrp, GrpPad]>(w)
                    .to_dm(&mut dev.tdma);
                let q_trf: TrfTensor<
                    f8e4m3,
                    Chips,
                    Cl,
                    IdxSl,
                    m![IndexHeads % 8],
                    m![IndexHeads / 8, IndexDim],
                > = dev
                    .sub
                    .begin(q_cur.view())
                    .fetch::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 32], m![IndexDim % 32]>()
                    .collect::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 32], m![IndexDim % 32]>()
                    .to_trf();

                let mut page_scores: DmTensor<f32, Chips, Cl, IdxSl, m![GrpPad]> = DmTensor::new();
                score_256_pmax(dev, 0, k4_a, &q_trf, &mut page_scores);
                gather_32(dev, w, k4_t);
                if has_next {
                    load_q(dev, w + 1, q_next);
                    gather_256(dev, w + 1, 0, k4_a);
                }
                score_256_pmax(dev, 1, k4_b, &q_trf, &mut page_scores);
                score_32_pmax(dev, k4_t, &q_trf, &mut page_scores);
                drop(q_trf);

                let off_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = dev
                    .sub
                    .begin(cand_off_dm.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .to_vrf();
                drop(cand_off_dm);

                let elig_raw: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = dev
                    .main
                    .begin(page_scores.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Less(0.0_f32),
                        Cmp::Equal(0.0_f32),
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
                    .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO_TAG, 0))
                    .vector_final()
                    .commit_trim::<m![GrpPad % 8]>()
                    .commit();
                drop(page_scores);

                let elig_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = dev
                    .sub
                    .begin(elig_raw.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .to_vrf();
                drop(elig_raw);

                // Reversed ranks put valid pages 0..17 at values 23..=7 and padded lanes at 6..=0.
                let mut eligible: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = dev
                    .main
                    .begin(ranks_dm.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Greater(6),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(
                        LogicBinaryOpI32::BitOr,
                        Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &elig_vrf),
                    )
                    .vector_final()
                    .commit_trim::<m![GrpPad % 8]>()
                    .commit();
                drop(elig_vrf);

                for blk in 0..TopBlocks4::SIZE {
                    let best_key: DmTensor<i32, Chips, Cl, IdxSl, m![1 # 8]> = dev
                        .main
                        .begin(eligible.view())
                        .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                        .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    let best_key_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![1 # 8]> = dev
                        .sub
                        .begin(best_key.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                    drop(best_key);

                    let key_diff: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = dev
                        .main
                        .begin(eligible.view())
                        .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key_vrf)
                        .vector_final()
                        .commit_trim::<m![GrpPad % 8]>()
                        .commit();
                    drop(best_key_vrf);

                    let best_rank: DmTensor<i32, Chips, Cl, IdxSl, m![1 # 8]> = dev
                        .main
                        .begin(key_diff.view())
                        .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Equal(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                        .vector_logic(
                            LogicBinaryOpI32::BitOr,
                            Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &ranks_vrf),
                        )
                        .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                        .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    drop(key_diff);

                    let best_rank_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![1 # 8]> = dev
                        .sub
                        .begin(best_rank.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                    drop(best_rank);

                    let rank_diff: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = dev
                        .main
                        .begin(ranks_dm.view())
                        .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::SubFxpSat, &best_rank_vrf)
                        .vector_final()
                        .commit_trim::<m![GrpPad % 8]>()
                        .commit();
                    drop(best_rank_vrf);

                    let picked: DmTensor<i32, Chips, Cl, IdxSl, m![1 # 8]> = dev
                        .main
                        .begin(rank_diff.view())
                        .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Equal(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                        .vector_logic(
                            LogicBinaryOpI32::BitOr,
                            Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &off_vrf),
                        )
                        .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                        .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();

                    let gathered_4: DmTensor<i32, Chips, Cl, SelSl, m![IdxGrp, 1 # 8]> = dev
                        .sub
                        .begin(picked.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .switch::<SelSl, m![IdxGrp]>(SwitchConfig::Broadcast1 {
                            slice1: 4,
                            slice0: 1,
                        })
                        .collect::<m![IdxGrp], m![1 # 8]>()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    drop(picked);

                    let packed_blk: DmTensor<i32, Chips, Cl, SelSl, m![IdxGrp / 2, IdxGrp % 2]> =
                        dev.main
                            .begin(gathered_4.view())
                            .fetch::<m![IdxGrp], m![1 # 8]>()
                            .collect::<m![IdxGrp], m![1 # 8]>()
                            .transpose::<m![IdxGrp / 2], m![IdxGrp % 2 # 8]>()
                            .commit_trim::<m![IdxGrp % 2]>()
                            .commit();
                    drop(gathered_4);
                    let out_blk: DmTensor<i32, Chips, Cl, SelSl, m![Kblk / 32]> =
                        unsafe { packed_blk.reshape() };
                    out_blk.view().to_hbm_view(
                        &mut dev.tdma,
                        out_offsets
                            .view_mut()
                            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks, Rw, Kblk / 32]>(w)
                            .tile::<m![MaxBlocks], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks = 1 #{!} MaxBlocks, Rw, Kblk / 32]>(1 + blk),
                    );

                    let prev_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = dev
                        .sub
                        .begin(eligible.view())
                        .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .to_vrf();
                    eligible = dev
                        .main
                        .begin(rank_diff.view())
                        .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Comparison([
                            Cmp::Equal(0),
                            Cmp::False,
                            Cmp::False,
                            Cmp::False,
                        ]))
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                        .vector_logic(
                            LogicBinaryOpI32::BitOr,
                            Branched::imm(MATCHED, i32::MIN).rf(UNMATCHED, &prev_vrf),
                        )
                        .vector_final()
                        .commit_trim::<m![GrpPad % 8]>()
                        .commit();
                    drop(prev_vrf);
                    drop(rank_diff);
                }
                drop(off_vrf);
            };

        let mut q_a: DmTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads, IndexDim]> = DmTensor::new();
        let mut q_b: DmTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads, IndexDim]> = DmTensor::new();
        let mut k4_a: DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]> =
            DmTensor::new();
        let mut k4_b: DmTensor<i8, Chips, Cl, IdxSl, m![Key4Super256, IndexDim / 2]> =
            DmTensor::new();
        let mut k4_t: DmTensor<i8, Chips, Cl, IdxSl, m![Key4Page, IndexDim / 2]> = DmTensor::new();
        load_q(device, 0, &mut q_a);
        gather_256(device, 0, 0, &mut k4_a);

        let pairs = waves / 2;
        for pair in 0..pairs {
            let w0 = pair * 2;
            let w1 = w0 + 1;
            run_wave(
                device,
                w0,
                true,
                &q_a,
                &mut q_b,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                out_offsets,
            );
            run_wave(
                device,
                w1,
                w1 + 1 < waves,
                &q_b,
                &mut q_a,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                out_offsets,
            );
        }
        if waves % 2 == 1 {
            run_wave(
                device,
                waves - 1,
                false,
                &q_a,
                &mut q_b,
                &mut k4_a,
                &mut k4_b,
                &mut k4_t,
                out_offsets,
            );
        }
        drop(ranks_vrf);
        drop(ranks_dm);
    }

    #[allow(clippy::too_many_arguments)]
    fn score_key4_256_plus_tail_topk_small<
        Pages: AxisName,
        FullIters: AxisName,
        Rotary: AxisName,
        MaxBlocks: AxisName,
    >(
        &self,
        device: &mut Device,
        queries: &IndexQueryFp8<MaxRows, IndexHeads, IndexDim, Chips>,
        keys_256: &PagedKey4Blocks256<Pages, IndexDim, Chips>,
        keys_32: &PagedKey4Blocks<Pages, IndexDim, Chips>,
        off_256: &IndexSuper256Offsets<MaxRows, FullIters, Chips>,
        off_32: &IndexTail32Offsets<MaxRows, Chips>,
        cand_kv_pages: &IndexCandKvPages<MaxRows, Chips>,
        ranks: &HbmTensor<i32, Chips, m![GrpPad]>,
        scale: f32,
        out_offsets: &mut PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
    ) {
        let _ = RecordCodec::<IndexDim, Rotary, Key4<1>, Chips>::new();
        let ranks_dm: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> =
            ranks.view().to_dm(&mut device.tdma);
        let ranks_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .to_vrf();

        let q_dm: DmTensor<f8e4m3, Chips, SmallCl, SmallIdxSl, m![IndexHeads, IndexDim]> = unsafe {
            queries
                .view()
                .reshape::<Chips, m![MaxRows / 16, RwSmall, IndexHeads, IndexDim]>()
        }
        .tile::<m![MaxRows / 16], 1, m![MaxRows / 16 = 1 # (MaxRows / 16), RwSmall, IndexHeads, IndexDim]>(0)
        .to_dm(&mut device.tdma);

        let mut k4_a: DmTensor<i8, Chips, SmallCl, SmallIdxSl, m![Key4Super256, IndexDim / 2]> =
            DmTensor::new();
        let mut k4_b: DmTensor<i8, Chips, SmallCl, SmallIdxSl, m![Key4Super256, IndexDim / 2]> =
            DmTensor::new();
        let mut k4_t: DmTensor<i8, Chips, SmallCl, SmallIdxSl, m![Key4Page, IndexDim / 2]> =
            DmTensor::new();

        let gather_256 = |dev: &mut Device,
                          it_idx: usize,
                          dst: &mut DmTensor<
            i8,
            Chips,
            SmallCl,
            SmallIdxSl,
            m![Key4Super256, IndexDim / 2],
        >| {
            let it_off: HbmTensor<i32, Chips, m![RwSmall, IdxGrp]> = unsafe {
                off_256
                    .view()
                    .reshape::<Chips, m![MaxRows / 128, FullIters, Rw / 16, RwSmall, IdxGrp]>()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), FullIters, Rw / 16, RwSmall, IdxGrp]>(0)
                    .tile::<m![FullIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), FullIters = 1 # FullIters, Rw / 16, RwSmall, IdxGrp]>(it_idx)
                    .tile::<m![Rw / 16], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), FullIters = 1 # FullIters, Rw / 16 = 1 # (Rw / 16), RwSmall, IdxGrp]>(0)
                    .alias()
            };
            keys_256
                .view()
                .gather::<m![Pages / 256], m![Key4Super256, IndexDim / 2]>()
                .by_byte_offsets::<m![RwSmall, IdxGrp]>(&it_off)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        gather_256(device, 0, &mut k4_a);
        gather_256(device, 1, &mut k4_b);
        {
            let it_off: HbmTensor<i32, Chips, m![RwSmall, IdxGrp]> = unsafe {
                off_32
                    .view()
                    .reshape::<Chips, m![MaxRows / 128, Rw / 16, RwSmall, IdxGrp]>()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw / 16, RwSmall, IdxGrp]>(0)
                    .tile::<m![Rw / 16], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw / 16 = 1 # (Rw / 16), RwSmall, IdxGrp]>(0)
                    .alias()
            };
            keys_32
                .view()
                .gather::<m![Pages / 32], m![Key4Page, IndexDim / 2]>()
                .by_byte_offsets::<m![RwSmall, IdxGrp]>(&it_off)
                .to_dm_view(&mut device.tdma, k4_t.view_mut());
        }
        let cand_off_dm: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = unsafe {
            cand_kv_pages
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw / 16, RwSmall, IdxGrp, GrpPad]>()
        }
        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw / 16, RwSmall, IdxGrp, GrpPad]>(0)
        .tile::<m![Rw / 16], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw / 16 = 1 # (Rw / 16), RwSmall, IdxGrp, GrpPad]>(0)
        .to_dm(&mut device.tdma);

        let q_trf: TrfTensor<
            f8e4m3,
            Chips,
            SmallCl,
            SmallIdxSl,
            m![IndexHeads % 8],
            m![IndexHeads / 8, IndexDim],
        > = device
            .sub
            .begin(q_dm.view())
            .fetch::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 32], m![IndexDim % 32]>()
            .collect::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 32], m![IndexDim % 32]>()
            .to_trf();
        drop(q_dm);

        let pos = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        let mut page_scores: DmTensor<f32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> =
            DmTensor::new();
        let score_256_small =
            |dev: &mut Device,
             slot: usize,
             k4_buf: &DmTensor<i8, Chips, SmallCl, SmallIdxSl, m![Key4Super256, IndexDim / 2]>,
             page_scores: &mut DmTensor<f32, Chips, SmallCl, SmallIdxSl, m![GrpPad]>| {
                let k_f4_view = unsafe {
                    k4_buf
                        .view()
                        .reinterpret::<f4e2m1, m![Key4Super256, IndexDim]>()
                };
                let s_dm: DmTensor<bf16, Chips, SmallCl, SmallIdxSl, m![Key4Super256]> = dev
                    .main
                    .begin(k_f4_view)
                    .fetch::<m![Key4Super256, IndexDim / 32], m![IndexDim % 32]>()
                    .fetch_table_lookup::<f8e4m3>()
                    .collect::<m![Key4Super256, IndexDim / 32], m![IndexDim % 32]>()
                    .contract_outer::<
                        m![Key4Super256, IndexDim / 64, IndexHeads / 8],
                        m![IndexDim % 64],
                        _,
                        _,
                        _,
                    >(&q_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Key4Super256, IndexHeads / 8]>()
                    .contract_lane::<m![Key4Super256, IndexHeads / 8], m![IndexHeads % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32); 4]))
                    .vector_narrow_split::<
                        m![Key4Super256, IndexHeads / 8, IndexHeads % 8 / 4],
                        m![IndexHeads % 4],
                    >()
                    .vector_fp_binary(
                        FpBinaryOp::MulF(FpMulAlu::Mul0),
                        Branched::imm(pos, scale).imm(TagGuard::all(), 0.0f32),
                    )
                    .vector_intra_slice_reduce::<IndexHeads, m![Key4Super256], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .cast::<bf16, m![1 # 16]>()
                    .transpose::<m![Key4Super256 / 4], m![Key4Super256 % 4 # 16]>()
                    .commit_trim::<m![Key4Super256 % 4]>()
                    .commit();
                let s_pages = unsafe {
                    s_dm.view()
                        .reshape::<Chips, SmallCl, SmallIdxSl, m![Key4Pages8, Key4Page]>()
                };
                dev.main
                    .begin(s_pages)
                    .fetch::<m![Key4Pages8, Key4Page / 16], m![Key4Page % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Key4Pages8, Key4Page / 16, Key4Page % 16 / 8], m![Key4Page % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Key4Pages8, Key4Page / 4], m![Key4Page % 4]>()
                    .vector_intra_slice_reduce::<Key4Page, m![Key4Pages8], m![1 # 4]>(
                        IntraSliceReduceOpF32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .transpose::<m![Key4Pages8 / 2], m![Key4Pages8 % 2 # 8]>()
                    .commit_trim::<m![Key4Pages8 % 2]>()
                    .commit_view(
                        unsafe {
                            page_scores.view_mut().reshape::<
                                Chips,
                                SmallCl,
                                SmallIdxSl,
                                m![GrpPad / 8, Key4Pages8 / 2, Key4Pages8 % 2],
                            >()
                        }
                        .tile::<
                            m![GrpPad / 8],
                            1,
                            m![GrpPad / 8 = 1 #{!} (GrpPad / 8), Key4Pages8 / 2, Key4Pages8 % 2],
                        >(slot),
                    );
            };
        score_256_small(device, 0, &k4_a, &mut page_scores);
        score_256_small(device, 1, &k4_b, &mut page_scores);
        drop(k4_a);
        drop(k4_b);
        {
            let k_f4_view = unsafe { k4_t.view().reinterpret::<f4e2m1, m![Key4Page, IndexDim]>() };
            let s_dm: DmTensor<bf16, Chips, SmallCl, SmallIdxSl, m![Key4Page]> = device
                .main
                .begin(k_f4_view)
                .fetch::<m![Key4Page, IndexDim / 32], m![IndexDim % 32]>()
                .fetch_table_lookup::<f8e4m3>()
                .collect::<m![Key4Page, IndexDim / 32], m![IndexDim % 32]>()
                .contract_outer::<
                    m![Key4Page, IndexDim / 64, IndexHeads / 8],
                    m![IndexDim % 64],
                    _,
                    _,
                    _,
                >(&q_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Key4Page, IndexHeads / 8]>()
                .contract_lane::<m![Key4Page, IndexHeads / 8], m![IndexHeads % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32); 4]))
                .vector_narrow_split::<
                    m![Key4Page, IndexHeads / 8, IndexHeads % 8 / 4],
                    m![IndexHeads % 4],
                >()
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    Branched::imm(pos, scale).imm(TagGuard::all(), 0.0f32),
                )
                .vector_intra_slice_reduce::<IndexHeads, m![Key4Page], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .cast::<bf16, m![1 # 16]>()
                .transpose::<m![Key4Page / 4], m![Key4Page % 4 # 16]>()
                .commit_trim::<m![Key4Page % 4]>()
                .commit();
            device
                .main
                .begin(s_dm.view())
                .fetch::<m![Key4Page / 16], m![Key4Page % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Key4Page / 16, Key4Page % 16 / 8], m![Key4Page % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Key4Page / 4], m![Key4Page % 4]>()
                .vector_intra_slice_reduce::<Key4Page, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit_view(
                    unsafe {
                        page_scores
                            .view_mut()
                            .reshape::<Chips, SmallCl, SmallIdxSl, m![GrpPad / 8, 1 # 8]>()
                    }
                    .tile::<m![GrpPad / 8], 1, m![GrpPad / 8 = 1 #{!} (GrpPad / 8), 1 # 8]>(2),
                );
        }
        drop(k4_t);
        drop(q_trf);

        let off_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
            .sub
            .begin(cand_off_dm.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .to_vrf();
        drop(cand_off_dm);

        let elig_raw: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
            .main
            .begin(page_scores.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0.0_f32),
                Cmp::Equal(0.0_f32),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_reinterpret::<i32>()
            .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
            .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO_TAG, 0))
            .vector_final()
            .commit_trim::<m![GrpPad % 8]>()
            .commit();
        drop(page_scores);

        let elig_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
            .sub
            .begin(elig_raw.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .to_vrf();
        drop(elig_raw);

        let mut eligible: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
            .main
            .begin(ranks_dm.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Greater(6),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &elig_vrf),
            )
            .vector_final()
            .commit_trim::<m![GrpPad % 8]>()
            .commit();
        drop(elig_vrf);

        for blk in 0..TopBlocks4::SIZE {
            let best_key: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![1 # 8]> = device
                .main
                .begin(eligible.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let best_key_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![1 # 8]> = device
                .sub
                .begin(best_key.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            drop(best_key);

            let key_diff: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
                .main
                .begin(eligible.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key_vrf)
                .vector_final()
                .commit_trim::<m![GrpPad % 8]>()
                .commit();
            drop(best_key_vrf);

            let best_rank: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![1 # 8]> = device
                .main
                .begin(key_diff.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &ranks_vrf),
                )
                .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(key_diff);

            let best_rank_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![1 # 8]> = device
                .sub
                .begin(best_rank.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            drop(best_rank);

            let rank_diff: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
                .main
                .begin(ranks_dm.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &best_rank_vrf)
                .vector_final()
                .commit_trim::<m![GrpPad % 8]>()
                .commit();
            drop(best_rank_vrf);

            let picked: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![1 # 8]> = device
                .main
                .begin(rank_diff.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &off_vrf),
                )
                .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();

            let gathered_4: DmTensor<i32, Chips, SmallCl, SmallSelSl, m![IdxGrp, 1 # 8]> = device
                .sub
                .begin(picked.view())
                .fetch::<m![1], m![1 # 8]>()
                .switch::<SmallSelSl, m![IdxGrp]>(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 1,
                })
                .collect::<m![IdxGrp], m![1 # 8]>()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(picked);

            let packed_blk: DmTensor<i32, Chips, SmallCl, SmallSelSl, m![IdxGrp / 2, IdxGrp % 2]> =
                device
                    .main
                    .begin(gathered_4.view())
                    .fetch::<m![IdxGrp], m![1 # 8]>()
                    .collect::<m![IdxGrp], m![1 # 8]>()
                    .transpose::<m![IdxGrp / 2], m![IdxGrp % 2 # 8]>()
                    .commit_trim::<m![IdxGrp % 2]>()
                    .commit();
            drop(gathered_4);
            let out_blk: DmTensor<i32, Chips, SmallCl, SmallSelSl, m![Kblk / 32]> =
                unsafe { packed_blk.reshape() };
            let out_dst = unsafe {
                out_offsets
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 128, MaxBlocks, Rw / 16, RwSmall, Kblk / 32]>()
            };
            out_blk.view().to_hbm_view(
                &mut device.tdma,
                out_dst
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks, Rw / 16, RwSmall, Kblk / 32]>(0)
                    .tile::<m![MaxBlocks], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks = 1 #{!} MaxBlocks, Rw / 16, RwSmall, Kblk / 32]>(1 + blk)
                    .tile::<m![Rw / 16], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks = 1 #{!} MaxBlocks, Rw / 16 = 1 #{!} (Rw / 16), RwSmall, Kblk / 32]>(0),
            );

            let prev_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
                .sub
                .begin(eligible.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .to_vrf();
            eligible = device
                .main
                .begin(rank_diff.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(MATCHED, i32::MIN).rf(UNMATCHED, &prev_vrf),
                )
                .vector_final()
                .commit_trim::<m![GrpPad % 8]>()
                .commit();
            drop(prev_vrf);
            drop(rank_diff);
        }
        drop(off_vrf);
        drop(ranks_vrf);
        drop(ranks_dm);
    }

    #[allow(clippy::too_many_arguments)]
    fn score_key4_small<Pages: AxisName, CandIters: AxisName, Rotary: AxisName>(
        &self,
        device: &mut Device,
        queries: &IndexQueryFp8<MaxRows, IndexHeads, IndexDim, Chips>,
        keys: &PagedKey4Blocks<Pages, IndexDim, Chips>,
        offsets: &IndexPageOffsets<MaxRows, CandIters, Chips>,
        active_iters: usize,
        scale: f32,
        scores_out: &mut IndexScoresBf16<MaxRows, CandIters, Chips>,
    ) {
        const {
            assert!(IndexHeads::SIZE == 64);
            assert!(IndexDim::SIZE == 128);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
        }
        let _ = RecordCodec::<IndexDim, Rotary, Key4<1>, Chips>::new();
        let q_dm: DmTensor<f8e4m3, Chips, SmallCl, SmallIdxSl, m![IndexHeads, IndexDim]> = unsafe {
            queries
                .view()
                .reshape::<Chips, m![MaxRows / 16, RwSmall, IndexHeads, IndexDim]>()
        }
        .tile::<m![MaxRows / 16], 1, m![MaxRows / 16 = 1 # (MaxRows / 16), RwSmall, IndexHeads, IndexDim]>(0)
        .to_dm(&mut device.tdma);

        let q_trf: TrfTensor<
            f8e4m3,
            Chips,
            SmallCl,
            SmallIdxSl,
            m![IndexHeads % 8],
            m![IndexHeads / 8, IndexDim],
        > = device
            .sub
            .begin(q_dm.view())
            .fetch::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 32], m![IndexDim % 32]>()
            .collect::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 32], m![IndexDim % 32]>()
            .to_trf();
        drop(q_dm);

        let off_w0 = unsafe {
            offsets.view().reshape::<Chips, m![
                MaxRows / 128,
                CandIters,
                Rw / 16,
                RwSmall,
                IdxGrp,
                Kblk / 32
            ]>()
        };
        let mut k4_buf: DmTensor<i8, Chips, SmallCl, SmallIdxSl, m![Kblk, IndexDim / 2]> =
            DmTensor::new();
        let pos = TagGuard::matches([One, Ignore, Ignore, Ignore]);

        for it in 0..active_iters {
            let it_off: HbmTensor<i32, Chips, m![RwSmall, IdxGrp, Kblk / 32]> = unsafe {
                off_w0
                    .clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters, Rw / 16, RwSmall, IdxGrp, Kblk / 32]>(0)
                    .tile::<m![CandIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw / 16, RwSmall, IdxGrp, Kblk / 32]>(it)
                    .tile::<m![Rw / 16], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw / 16 = 1 # (Rw / 16), RwSmall, IdxGrp, Kblk / 32]>(0)
                    .alias()
            };
            keys.view()
                .gather::<m![Pages / 32], m![Key4Page, IndexDim / 2]>()
                .by_byte_offsets::<m![RwSmall, IdxGrp, Kblk / 32]>(&it_off)
                .to_dm_view(&mut device.tdma, unsafe {
                    k4_buf.view_mut().reshape::<
                        Chips,
                        SmallCl,
                        SmallIdxSl,
                        m![Kblk / 32, Key4Page, IndexDim / 2],
                    >()
                });

            let k_f4_view = unsafe { k4_buf.view().reinterpret::<f4e2m1, m![Kblk, IndexDim]>() };
            let s_dm: DmTensor<bf16, Chips, SmallCl, SmallIdxSl, m![Kblk]> = device
                .main
                .begin(k_f4_view)
                .fetch::<m![Kblk, IndexDim / 32], m![IndexDim % 32]>()
                .fetch_table_lookup::<f8e4m3>()
                .collect::<m![Kblk, IndexDim / 32], m![IndexDim % 32]>()
                .contract_outer::<m![Kblk, IndexDim / 64, IndexHeads / 8], m![IndexDim % 64], _, _, _>(
                    &q_trf,
                )
                .contract_packet::<m![1]>()
                .contract_time::<m![Kblk, IndexHeads / 8]>()
                .contract_lane::<m![Kblk, IndexHeads / 8], m![IndexHeads % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32); 4]))
                .vector_narrow_split::<
                    m![Kblk, IndexHeads / 8, IndexHeads % 8 / 4],
                    m![IndexHeads % 4],
                >()
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    Branched::imm(pos, scale).imm(TagGuard::all(), 0.0f32),
                )
                .vector_intra_slice_reduce::<IndexHeads, m![Kblk], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .cast::<bf16, m![1 # 16]>()
                .transpose::<m![Kblk / 4], m![Kblk % 4 # 16]>()
                .commit_trim::<m![Kblk % 4]>()
                .commit();

            s_dm.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    scores_out
                        .view_mut()
                        .reshape::<Chips, m![MaxRows / 128, CandIters, Rw / 16, RwSmall, IdxGrp, Kblk]>()
                }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), CandIters, Rw / 16, RwSmall, IdxGrp, Kblk]>(0)
                .tile::<m![CandIters], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), CandIters = 1 #{!} CandIters, Rw / 16, RwSmall, IdxGrp, Kblk]>(it)
                .tile::<m![Rw / 16], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), CandIters = 1 #{!} CandIters, Rw / 16 = 1 #{!} (Rw / 16), RwSmall, IdxGrp, Kblk]>(0),
            );
        }
        drop(q_trf);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn select_top16_pages<CandIters: AxisName, MaxBlocks: AxisName>(
        &self,
        device: &mut Device,
        scores: &IndexScoresBf16<MaxRows, CandIters, Chips>,
        cand_kv_offsets: &IndexPageOffsets<MaxRows, CandIters, Chips>,
        ranks: &HbmTensor<i32, Chips, m![GrpPad]>,
        live: &Value<Chips>,
        out_offsets: &mut PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
    ) {
        const {
            assert!(CandIters::SIZE * (Kblk::SIZE / 32) == GrpPages::SIZE);
            assert!(GrpPad::SIZE == 24);
            assert!(MaxBlocks::SIZE >= 5);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        if n_rows == 0 {
            return;
        }
        if n_rows <= RwSmall::SIZE {
            self.select_top16_small::<CandIters, MaxBlocks>(
                device,
                scores,
                cand_kv_offsets,
                ranks,
                out_offsets,
            );
            return;
        }
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        let ranks_dm: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> =
            ranks.view().to_dm(&mut device.tdma);
        let ranks_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .to_vrf();
        let scores_4d = unsafe {
            scores
                .view()
                .reshape::<Chips, m![MaxRows / 128, CandIters, Rw, IdxGrp, Kblk / 32, Key4Page]>()
        };

        for w in 0..waves {
            let mut page_scores_pad: DmTensor<f32, Chips, Cl, IdxSl, m![GrpPad]> = device
                .main
                .begin(ranks_dm.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, f32::NEG_INFINITY.to_bits() as i32)
                .vector_reinterpret::<f32>()
                .vector_final()
                .commit_trim::<m![GrpPad % 8]>()
                .commit();
            let mut cand_off_pad: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = DmTensor::new();

            for it in 0..CandIters::SIZE {
                let s_dm: DmTensor<bf16, Chips, Cl, IdxSl, m![Kblk / 32, Key4Page]> = scores_4d
                    .clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters, Rw, IdxGrp, Kblk / 32, Key4Page]>(w)
                    .tile::<m![CandIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw, IdxGrp, Kblk / 32, Key4Page]>(it)
                    .to_dm(&mut device.tdma);

                let pmax_packed: DmTensor<f32, Chips, Cl, IdxSl, m![Kblk / 32 / 2, Kblk / 32 % 2]> =
                    device
                        .main
                        .begin(s_dm.view())
                        .fetch::<m![Kblk / 32, Key4Page / 16], m![Key4Page % 16]>()
                        .fetch_cast::<f32>()
                        .collect::<m![Kblk / 32, Key4Page / 16, Key4Page % 16 / 8], m![Key4Page % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Kblk / 32, Key4Page / 4], m![Key4Page % 4]>()
                        .vector_intra_slice_reduce::<Key4Page, m![Kblk / 32], m![1 # 4]>(
                            IntraSliceReduceOpF32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .transpose::<m![Kblk / 32 / 2], m![Kblk / 32 % 2 # 8]>()
                        .commit_trim::<m![Kblk / 32 % 2]>()
                        .commit();
                drop(s_dm);
                let pmax_dm: DmTensor<f32, Chips, Cl, IdxSl, m![Kblk / 32]> =
                    unsafe { pmax_packed.reshape() };
                pmax_dm.view().to_dm_view(
                    &mut device.tdma,
                    unsafe {
                        page_scores_pad
                            .view_mut()
                            .reshape::<Chips, Cl, IdxSl, m![GrpPad / 4, Kblk / 32]>()
                    }
                    .tile::<m![GrpPad / 4], 1, m![GrpPad / 4 = 1 #{!} (GrpPad / 4), Kblk / 32]>(it),
                );
                drop(pmax_dm);

                cand_kv_offsets
                    .view()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters, Rw, IdxGrp, Kblk / 32]>(w)
                    .tile::<m![CandIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw, IdxGrp, Kblk / 32]>(it)
                    .to_dm_view(
                        &mut device.tdma,
                        unsafe {
                            cand_off_pad
                                .view_mut()
                                .reshape::<Chips, Cl, IdxSl, m![GrpPad / 4, Kblk / 32]>()
                        }
                        .tile::<m![GrpPad / 4], 1, m![GrpPad / 4 = 1 #{!} (GrpPad / 4), Kblk / 32]>(
                            it,
                        ),
                    );
            }

            let off_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = device
                .sub
                .begin(cand_off_pad.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .to_vrf();
            drop(cand_off_pad);

            let mut eligible: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = device
                .main
                .begin(page_scores_pad.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0.0_f32),
                    Cmp::Equal(0.0_f32),
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_reinterpret::<i32>()
                .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
                .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO_TAG, 0))
                .vector_final()
                .commit_trim::<m![GrpPad % 8]>()
                .commit();
            drop(page_scores_pad);

            for blk in 0..TopBlocks4::SIZE {
                let best_key: DmTensor<i32, Chips, Cl, IdxSl, m![1 # 8]> = device
                    .main
                    .begin(eligible.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                    .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let best_key_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![1 # 8]> = device
                    .sub
                    .begin(best_key.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                drop(best_key);

                let key_diff: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = device
                    .main
                    .begin(eligible.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key_vrf)
                    .vector_final()
                    .commit_trim::<m![GrpPad % 8]>()
                    .commit();
                drop(best_key_vrf);

                let best_rank: DmTensor<i32, Chips, Cl, IdxSl, m![1 # 8]> = device
                    .main
                    .begin(key_diff.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Equal(0),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(
                        LogicBinaryOpI32::BitOr,
                        Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &ranks_vrf),
                    )
                    .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                    .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                drop(key_diff);

                let best_rank_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![1 # 8]> = device
                    .sub
                    .begin(best_rank.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                drop(best_rank);

                let rank_diff: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = device
                    .main
                    .begin(ranks_dm.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &best_rank_vrf)
                    .vector_final()
                    .commit_trim::<m![GrpPad % 8]>()
                    .commit();
                drop(best_rank_vrf);

                let picked: DmTensor<i32, Chips, Cl, IdxSl, m![1 # 8]> = device
                    .main
                    .begin(rank_diff.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Equal(0),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(
                        LogicBinaryOpI32::BitOr,
                        Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &off_vrf),
                    )
                    .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                    .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();

                let gathered_4: DmTensor<i32, Chips, Cl, SelSl, m![IdxGrp, 1 # 8]> = device
                    .sub
                    .begin(picked.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .switch::<SelSl, m![IdxGrp]>(SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 1,
                    })
                    .collect::<m![IdxGrp], m![1 # 8]>()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                drop(picked);

                let packed_blk: DmTensor<i32, Chips, Cl, SelSl, m![IdxGrp / 2, IdxGrp % 2]> =
                    device
                        .main
                        .begin(gathered_4.view())
                        .fetch::<m![IdxGrp], m![1 # 8]>()
                        .collect::<m![IdxGrp], m![1 # 8]>()
                        .transpose::<m![IdxGrp / 2], m![IdxGrp % 2 # 8]>()
                        .commit_trim::<m![IdxGrp % 2]>()
                        .commit();
                drop(gathered_4);
                let out_blk: DmTensor<i32, Chips, Cl, SelSl, m![Kblk / 32]> =
                    unsafe { packed_blk.reshape() };
                out_blk.view().to_hbm_view(
                    &mut device.tdma,
                    out_offsets
                        .view_mut()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks, Rw, Kblk / 32]>(w)
                        .tile::<m![MaxBlocks], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks = 1 #{!} MaxBlocks, Rw, Kblk / 32]>(1 + blk),
                );

                let prev_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = device
                    .sub
                    .begin(eligible.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .to_vrf();
                eligible = device
                    .main
                    .begin(rank_diff.view())
                    .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Comparison([
                        Cmp::Equal(0),
                        Cmp::False,
                        Cmp::False,
                        Cmp::False,
                    ]))
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(
                        LogicBinaryOpI32::BitOr,
                        Branched::imm(MATCHED, i32::MIN).rf(UNMATCHED, &prev_vrf),
                    )
                    .vector_final()
                    .commit_trim::<m![GrpPad % 8]>()
                    .commit();
                drop(rank_diff);
                drop(prev_vrf);
            }
            drop(off_vrf);
        }
        drop(ranks_vrf);
        drop(ranks_dm);
    }

    #[allow(clippy::too_many_arguments)]
    fn select_top16_small<CandIters: AxisName, MaxBlocks: AxisName>(
        &self,
        device: &mut Device,
        scores: &IndexScoresBf16<MaxRows, CandIters, Chips>,
        cand_kv_offsets: &IndexPageOffsets<MaxRows, CandIters, Chips>,
        ranks: &HbmTensor<i32, Chips, m![GrpPad]>,
        out_offsets: &mut PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
    ) {
        let ranks_dm: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> =
            ranks.view().to_dm(&mut device.tdma);
        let ranks_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .to_vrf();

        let mut page_scores_pad: DmTensor<f32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
            .main
            .begin(ranks_dm.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, f32::NEG_INFINITY.to_bits() as i32)
            .vector_reinterpret::<f32>()
            .vector_final()
            .commit_trim::<m![GrpPad % 8]>()
            .commit();
        let mut cand_off_pad: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> =
            DmTensor::new();

        let scores_w0 = unsafe {
            scores.view().reshape::<Chips, m![
                MaxRows / 128,
                CandIters,
                Rw / 16,
                RwSmall,
                IdxGrp,
                Kblk / 32,
                Key4Page
            ]>()
        };
        let cand_w0 = unsafe {
            cand_kv_offsets.view().reshape::<Chips, m![
                MaxRows / 128,
                CandIters,
                Rw / 16,
                RwSmall,
                IdxGrp,
                Kblk / 32
            ]>()
        };

        for it in 0..CandIters::SIZE {
            let s_dm: DmTensor<bf16, Chips, SmallCl, SmallIdxSl, m![Kblk / 32, Key4Page]> =
                scores_w0
                    .clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters, Rw / 16, RwSmall, IdxGrp, Kblk / 32, Key4Page]>(0)
                    .tile::<m![CandIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw / 16, RwSmall, IdxGrp, Kblk / 32, Key4Page]>(it)
                    .tile::<m![Rw / 16], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw / 16 = 1 # (Rw / 16), RwSmall, IdxGrp, Kblk / 32, Key4Page]>(0)
                    .to_dm(&mut device.tdma);

            let pmax_packed: DmTensor<
                f32,
                Chips,
                SmallCl,
                SmallIdxSl,
                m![Kblk / 32 / 2, Kblk / 32 % 2],
            > = device
                .main
                .begin(s_dm.view())
                .fetch::<m![Kblk / 32, Key4Page / 16], m![Key4Page % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Kblk / 32, Key4Page / 16, Key4Page % 16 / 8], m![Key4Page % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Kblk / 32, Key4Page / 4], m![Key4Page % 4]>()
                .vector_intra_slice_reduce::<Key4Page, m![Kblk / 32], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .transpose::<m![Kblk / 32 / 2], m![Kblk / 32 % 2 # 8]>()
                .commit_trim::<m![Kblk / 32 % 2]>()
                .commit();
            drop(s_dm);
            let pmax_dm: DmTensor<f32, Chips, SmallCl, SmallIdxSl, m![Kblk / 32]> =
                unsafe { pmax_packed.reshape() };
            pmax_dm.view().to_dm_view(
                &mut device.tdma,
                unsafe {
                    page_scores_pad
                        .view_mut()
                        .reshape::<Chips, SmallCl, SmallIdxSl, m![GrpPad / 4, Kblk / 32]>()
                }
                .tile::<m![GrpPad / 4], 1, m![GrpPad / 4 = 1 #{!} (GrpPad / 4), Kblk / 32]>(it),
            );
            drop(pmax_dm);

            cand_w0
                .clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters, Rw / 16, RwSmall, IdxGrp, Kblk / 32]>(0)
                .tile::<m![CandIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw / 16, RwSmall, IdxGrp, Kblk / 32]>(it)
                .tile::<m![Rw / 16], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), CandIters = 1 # CandIters, Rw / 16 = 1 # (Rw / 16), RwSmall, IdxGrp, Kblk / 32]>(0)
                .to_dm_view(
                    &mut device.tdma,
                    unsafe {
                        cand_off_pad
                            .view_mut()
                            .reshape::<Chips, SmallCl, SmallIdxSl, m![GrpPad / 4, Kblk / 32]>()
                    }
                    .tile::<m![GrpPad / 4], 1, m![GrpPad / 4 = 1 #{!} (GrpPad / 4), Kblk / 32]>(it),
                );
        }

        let off_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
            .sub
            .begin(cand_off_pad.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .to_vrf();
        drop(cand_off_pad);

        let mut eligible: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
            .main
            .begin(page_scores_pad.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0.0_f32),
                Cmp::Equal(0.0_f32),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_reinterpret::<i32>()
            .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
            .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO_TAG, 0))
            .vector_final()
            .commit_trim::<m![GrpPad % 8]>()
            .commit();
        drop(page_scores_pad);

        for blk in 0..TopBlocks4::SIZE {
            let best_key: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![1 # 8]> = device
                .main
                .begin(eligible.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let best_key_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![1 # 8]> = device
                .sub
                .begin(best_key.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            drop(best_key);

            let key_diff: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
                .main
                .begin(eligible.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &best_key_vrf)
                .vector_final()
                .commit_trim::<m![GrpPad % 8]>()
                .commit();
            drop(best_key_vrf);

            let best_rank: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![1 # 8]> = device
                .main
                .begin(key_diff.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &ranks_vrf),
                )
                .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(key_diff);

            let best_rank_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![1 # 8]> = device
                .sub
                .begin(best_rank.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            drop(best_rank);

            let rank_diff: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
                .main
                .begin(ranks_dm.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &best_rank_vrf)
                .vector_final()
                .commit_trim::<m![GrpPad % 8]>()
                .commit();
            drop(best_rank_vrf);

            let picked: DmTensor<i32, Chips, SmallCl, SmallIdxSl, m![1 # 8]> = device
                .main
                .begin(rank_diff.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &off_vrf),
                )
                .vector_narrow_split::<m![GrpPad / 4], m![GrpPad % 4]>()
                .vector_intra_slice_reduce::<GrpPad, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();

            let gathered_4: DmTensor<i32, Chips, SmallCl, SmallSelSl, m![IdxGrp, 1 # 8]> = device
                .sub
                .begin(picked.view())
                .fetch::<m![1], m![1 # 8]>()
                .switch::<SmallSelSl, m![IdxGrp]>(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 1,
                })
                .collect::<m![IdxGrp], m![1 # 8]>()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(picked);

            let packed_blk: DmTensor<i32, Chips, SmallCl, SmallSelSl, m![IdxGrp / 2, IdxGrp % 2]> =
                device
                    .main
                    .begin(gathered_4.view())
                    .fetch::<m![IdxGrp], m![1 # 8]>()
                    .collect::<m![IdxGrp], m![1 # 8]>()
                    .transpose::<m![IdxGrp / 2], m![IdxGrp % 2 # 8]>()
                    .commit_trim::<m![IdxGrp % 2]>()
                    .commit();
            drop(gathered_4);
            let out_blk: DmTensor<i32, Chips, SmallCl, SmallSelSl, m![Kblk / 32]> =
                unsafe { packed_blk.reshape() };
            out_blk.view().to_hbm_view(
                &mut device.tdma,
                unsafe {
                    out_offsets
                        .view_mut()
                        .reshape::<Chips, m![MaxRows / 128, MaxBlocks, Rw / 16, RwSmall, Kblk / 32]>()
                }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks, Rw / 16, RwSmall, Kblk / 32]>(0)
                .tile::<m![MaxBlocks], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks = 1 #{!} MaxBlocks, Rw / 16, RwSmall, Kblk / 32]>(1 + blk)
                .tile::<m![Rw / 16], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks = 1 #{!} MaxBlocks, Rw / 16 = 1 #{!} (Rw / 16), RwSmall, Kblk / 32]>(0),
            );

            let prev_vrf: VrfTensor<i32, Chips, SmallCl, SmallIdxSl, m![GrpPad]> = device
                .sub
                .begin(eligible.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .to_vrf();
            eligible = device
                .main
                .begin(rank_diff.view())
                .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
                .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(MATCHED, i32::MIN).rf(UNMATCHED, &prev_vrf),
                )
                .vector_final()
                .commit_trim::<m![GrpPad % 8]>()
                .commit();
            drop(rank_diff);
            drop(prev_vrf);
        }
        drop(off_vrf);
        drop(ranks_vrf);
        drop(ranks_dm);
    }

    #[allow(clippy::too_many_arguments)]
    fn score_waves<CandIters: AxisName, Rotary: AxisName>(
        &self,
        device: &mut Device,
        queries: &IndexQueryFp8<MaxRows, IndexHeads, IndexDim, Chips>,
        live: &Value<Chips>,
        active_iters: usize,
        scale: f32,
        scores_out: &mut IndexScoresBf16<MaxRows, CandIters, Chips>,
        gather_k4: impl Fn(
            &mut Device,
            usize,
            usize,
            &mut DmTensor<i8, Chips, Cl, IdxSl, m![Kblk, IndexDim / 2]>,
        ),
    ) {
        const {
            assert!(IndexHeads::SIZE == 64);
            assert!(IndexDim::SIZE == 128);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        if waves == 0 || active_iters == 0 {
            return;
        }
        let _ = RecordCodec::<IndexDim, Rotary, Key4<1>, Chips>::new();
        let q_w = unsafe {
            queries
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, IndexHeads, IndexDim]>()
        };

        let load_q =
            |dev: &mut Device,
             wave_idx: usize,
             dst: &mut DmTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads, IndexDim]>| {
                q_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IndexHeads, IndexDim]>(wave_idx)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
            };

        let pos = TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
        let score_one =
            |dev: &mut Device,
             w: usize,
             it: usize,
             k4_buf: &DmTensor<i8, Chips, Cl, IdxSl, m![Kblk, IndexDim / 2]>,
             q_trf: &TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                IdxSl,
                m![IndexHeads % 8],
                m![IndexHeads / 8, IndexDim],
            >,
             scores_out: &mut IndexScoresBf16<MaxRows, CandIters, Chips>| {
                let k_f4_view =
                    unsafe { k4_buf.view().reinterpret::<f4e2m1, m![Kblk, IndexDim]>() };
                let s_dm: DmTensor<bf16, Chips, Cl, IdxSl, m![Kblk]> = dev
                .main
                .begin(k_f4_view)
                .fetch::<m![Kblk, IndexDim / 32], m![IndexDim % 32]>()
                .fetch_table_lookup::<f8e4m3>()
                .collect::<m![Kblk, IndexDim / 32], m![IndexDim % 32]>()
                .contract_outer::<m![Kblk, IndexDim / 64, IndexHeads / 8], m![IndexDim % 64], _, _, _>(q_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Kblk, IndexHeads / 8]>()
                .contract_lane::<m![Kblk, IndexHeads / 8], m![IndexHeads % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32); 4]))
                .vector_narrow_split::<
                    m![Kblk, IndexHeads / 8, IndexHeads % 8 / 4],
                    m![IndexHeads % 4],
                >()
                .vector_fp_binary(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    Branched::imm(pos, scale).imm(TagGuard::all(), 0.0f32),
                )
                .vector_intra_slice_reduce::<IndexHeads, m![Kblk], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .cast::<bf16, m![1 # 16]>()
                .transpose::<m![Kblk / 4], m![Kblk % 4 # 16]>()
                .commit_trim::<m![Kblk % 4]>()
                .commit();
                s_dm.view().to_hbm_view(
                &mut dev.tdma,
                scores_out
                    .view_mut()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), CandIters, Rw, IdxGrp, Kblk]>(w)
                    .tile::<m![CandIters], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), CandIters = 1 #{!} CandIters, Rw, IdxGrp, Kblk]>(it),
            );
            };
        let run_wave =
            |dev: &mut Device,
             w: usize,
             has_next_wave: bool,
             q_cur: &DmTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads, IndexDim]>,
             q_next: &mut DmTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads, IndexDim]>,
             k4_cur: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Kblk, IndexDim / 2]>,
             k4_other: &mut DmTensor<i8, Chips, Cl, IdxSl, m![Kblk, IndexDim / 2]>,
             scores_out: &mut IndexScoresBf16<MaxRows, CandIters, Chips>| {
                let q_trf: TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                IdxSl,
                m![IndexHeads % 8],
                m![IndexHeads / 8, IndexDim],
            > = dev
                .sub
                .begin(q_cur.view())
                .fetch::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 32], m![IndexDim % 32]>()
                .collect::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 32], m![IndexDim % 32]>()
                .to_trf();

                let iter_pairs = active_iters / 2;
                for ip in 0..iter_pairs {
                    let it0 = ip * 2;
                    let it1 = it0 + 1;
                    gather_k4(dev, w, it1, k4_other);
                    score_one(dev, w, it0, k4_cur, &q_trf, scores_out);
                    if it1 + 1 < active_iters {
                        gather_k4(dev, w, it1 + 1, k4_cur);
                    } else if has_next_wave {
                        load_q(dev, w + 1, q_next);
                        gather_k4(dev, w + 1, 0, k4_cur);
                    }
                    score_one(dev, w, it1, k4_other, &q_trf, scores_out);
                }
                if active_iters % 2 == 1 {
                    let last = active_iters - 1;
                    if has_next_wave {
                        load_q(dev, w + 1, q_next);
                        gather_k4(dev, w + 1, 0, k4_other);
                    }
                    score_one(dev, w, last, k4_cur, &q_trf, scores_out);
                }
            };

        let mut q_a: DmTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads, IndexDim]> = DmTensor::new();
        let mut q_b: DmTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads, IndexDim]> = DmTensor::new();
        let mut k4_a: DmTensor<i8, Chips, Cl, IdxSl, m![Kblk, IndexDim / 2]> = DmTensor::new();
        let mut k4_b: DmTensor<i8, Chips, Cl, IdxSl, m![Kblk, IndexDim / 2]> = DmTensor::new();
        load_q(device, 0, &mut q_a);
        gather_k4(device, 0, 0, &mut k4_a);

        let pairs = waves / 2;
        if active_iters % 2 == 1 {
            for pair in 0..pairs {
                let w0 = pair * 2;
                let w1 = w0 + 1;
                run_wave(
                    device, w0, true, &q_a, &mut q_b, &mut k4_a, &mut k4_b, scores_out,
                );
                run_wave(
                    device,
                    w1,
                    w1 + 1 < waves,
                    &q_b,
                    &mut q_a,
                    &mut k4_b,
                    &mut k4_a,
                    scores_out,
                );
            }
            if waves % 2 == 1 {
                run_wave(
                    device,
                    waves - 1,
                    false,
                    &q_a,
                    &mut q_b,
                    &mut k4_a,
                    &mut k4_b,
                    scores_out,
                );
            }
        } else {
            for pair in 0..pairs {
                let w0 = pair * 2;
                let w1 = w0 + 1;
                run_wave(
                    device, w0, true, &q_a, &mut q_b, &mut k4_a, &mut k4_b, scores_out,
                );
                run_wave(
                    device,
                    w1,
                    w1 + 1 < waves,
                    &q_b,
                    &mut q_a,
                    &mut k4_a,
                    &mut k4_b,
                    scores_out,
                );
            }
            if waves % 2 == 1 {
                run_wave(
                    device,
                    waves - 1,
                    false,
                    &q_a,
                    &mut q_b,
                    &mut k4_a,
                    &mut k4_b,
                    scores_out,
                );
            }
        }
    }
}

/// 512-slice batched paged FP8 multi-head latent attention (`256-B` KV gather, `2,048-B` Q/O bursts).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct BatchedSparseLatentAttend<
    Heads: AxisName,
    HeadDim: AxisName,
    MaxRows: AxisName,
    Chips: M = Chip,
>(PhantomData<fn() -> (Heads, HeadDim, MaxRows, Chips)>);

impl<Heads: AxisName, HeadDim: AxisName, MaxRows: AxisName, Chips: M + 'static>
    BatchedSparseLatentAttend<Heads, HeadDim, MaxRows, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_blocks<Pages: AxisName, MaxBlocks: AxisName, const BLOCKS: usize>(
        &self,
        device: &mut Device,
        queries: &QueryFp8<MaxRows, Heads, HeadDim, Chips>,
        cache: &PagedLatentFp8<Pages, HeadDim, Chips>,
        offsets: &BlockOffsets<MaxRows, MaxBlocks, Chips>,
        live: &Value<Chips>,
        scale: f32,
        out_fp8: &mut AttnOutFp8<MaxRows, Heads, HeadDim, Chips>,
    ) {
        let off_w = offsets.view();
        self.attend_waves::<MaxBlocks, BLOCKS>(
            device,
            queries,
            live,
            scale,
            out_fp8,
            |dev, wave_idx, blk_idx, dst| {
                let b_off: HbmTensor<i32, Chips, m![Rw, Kblk]> = unsafe {
                    off_w
                        .clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks, Rw, Kblk]>(wave_idx)
                        .tile::<m![MaxBlocks], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks = 1 # MaxBlocks, Rw, Kblk]>(blk_idx)
                        .alias()
                };
                cache
                    .view()
                    .gather::<m![Pages], m![HeadDim]>()
                    .by_byte_offsets::<m![Rw, Kblk]>(&b_off)
                    .to_dm_view(&mut dev.tdma, dst.view_mut());
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_block_pages<Pages: AxisName, MaxBlocks: AxisName, const BLOCKS: usize>(
        &self,
        device: &mut Device,
        queries: &QueryFp8<MaxRows, Heads, HeadDim, Chips>,
        cache: &PagedLatentBlocks<Pages, HeadDim, Chips>,
        offsets: &PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
        live: &Value<Chips>,
        scale: f32,
        out_fp8: &mut AttnOutFp8<MaxRows, Heads, HeadDim, Chips>,
    ) {
        let n_rows = live.extent::<m![MaxRows]>();
        if n_rows == 0 {
            return;
        }
        if n_rows <= RwSmall::SIZE {
            self.attend_small_pages::<Pages, MaxBlocks, BLOCKS>(
                device, queries, cache, offsets, scale, out_fp8,
            );
            return;
        }
        let off_w = offsets.view();
        self.attend_waves::<MaxBlocks, BLOCKS>(
            device,
            queries,
            live,
            scale,
            out_fp8,
            |dev, wave_idx, blk_idx, dst| {
                let b_off: HbmTensor<i32, Chips, m![Rw, Kblk / 32]> = unsafe {
                    off_w
                        .clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks, Rw, Kblk / 32]>(wave_idx)
                        .tile::<m![MaxBlocks], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks = 1 # MaxBlocks, Rw, Kblk / 32]>(blk_idx)
                        .alias()
                };
                cache
                    .view()
                    .gather::<m![Pages / 32], m![KvPage32, HeadDim]>()
                    .by_byte_offsets::<m![Rw, Kblk / 32]>(&b_off)
                    .to_dm_view(&mut dev.tdma, unsafe {
                        dst.view_mut().reshape::<
                            Chips,
                            Cl,
                            KvLandSl<HeadDim>,
                            m![Kblk % 64 / 32, KvPage32, HeadDim % 256],
                        >()
                    });
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_small_pages<Pages: AxisName, MaxBlocks: AxisName, const BLOCKS: usize>(
        &self,
        device: &mut Device,
        queries: &QueryFp8<MaxRows, Heads, HeadDim, Chips>,
        cache: &PagedLatentBlocks<Pages, HeadDim, Chips>,
        offsets: &PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
        scale: f32,
        out_fp8: &mut AttnOutFp8<MaxRows, Heads, HeadDim, Chips>,
    ) {
        const {
            assert!(Heads::SIZE >= 8 && Heads::SIZE.is_multiple_of(8));
            assert!(HeadDim::SIZE == 512);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
            assert!(BLOCKS >= 1 && BLOCKS <= MaxBlocks::SIZE && BLOCKS <= 5);
        }
        let q_dm: DmTensor<f8e4m3, Chips, SmallCl, SmallAttnSl<HeadDim>, m![Heads, HeadDim % 128]> =
            unsafe {
                queries
                    .view()
                    .reshape::<Chips, m![MaxRows / 16, RwSmall, HeadDim / 128, Heads, HeadDim % 128]>()
            }
            .tile::<m![MaxRows / 16], 1, m![MaxRows / 16 = 1 # (MaxRows / 16), RwSmall, HeadDim / 128, Heads, HeadDim % 128]>(0)
            .to_dm(&mut device.tdma);

        let off_w0 = unsafe {
            offsets
                .view()
                .reshape::<Chips, m![MaxRows / 128, MaxBlocks, Rw / 16, RwSmall, Kblk / 32]>()
        };
        let mut kv_land: DmTensor<
            f8e4m3,
            Chips,
            SmallCl,
            SmallKvLandSl<HeadDim>,
            m![Kblk % 64, HeadDim % 256],
        > = DmTensor::new();

        let run_blk = |dev: &mut Device,
                       blk_idx: usize,
                       kv_buf: &mut DmTensor<
            f8e4m3,
            Chips,
            SmallCl,
            SmallKvLandSl<HeadDim>,
            m![Kblk % 64, HeadDim % 256],
        >|
         -> (
            DmTensor<f32, Chips, SmallCl, SmallAttnSl<HeadDim>, m![Heads, HeadDim % 128]>,
            DmTensor<f32, Chips, SmallCl, SmallAttnSl<HeadDim>, m![Heads, 1 # 8]>,
        ) {
            let b_off: HbmTensor<i32, Chips, m![RwSmall, Kblk / 32]> = unsafe {
                off_w0
                    .clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks, Rw / 16, RwSmall, Kblk / 32]>(0)
                    .tile::<m![MaxBlocks], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks = 1 # MaxBlocks, Rw / 16, RwSmall, Kblk / 32]>(blk_idx)
                    .tile::<m![Rw / 16], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks = 1 # MaxBlocks, Rw / 16 = 1 # (Rw / 16), RwSmall, Kblk / 32]>(0)
                    .alias()
            };
            cache
                .view()
                .gather::<m![Pages / 32], m![KvPage32, HeadDim]>()
                .by_byte_offsets::<m![RwSmall, Kblk / 32]>(&b_off)
                .to_dm_view(&mut dev.tdma, unsafe {
                    kv_buf.view_mut().reshape::<
                        Chips,
                        SmallCl,
                        SmallKvLandSl<HeadDim>,
                        m![Kblk % 64 / 32, KvPage32, HeadDim % 256],
                    >()
                });

            let kv_split = unsafe {
                kv_buf.view().reshape::<
                    Chips,
                    SmallCl,
                    SmallKvLandSl<HeadDim>,
                    m![Kblk % 64, HeadDim % 256 / 128, HeadDim % 128],
                >()
            };
            let kv_attn_raw: DmTensor<
                f8e4m3,
                Chips,
                SmallCl,
                SmallAttnSl<HeadDim>,
                m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
            > = dev
                .sub
                .begin(kv_split)
                .fetch::<m![HeadDim % 128 / 64, Kblk % 64, HeadDim % 256 / 128], m![HeadDim % 64]>()
                .switch::<SmallAttnSl<HeadDim>, m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64]>(
                    SwitchConfig::InterTranspose {
                        slice1: 2,
                        slice0: 1,
                        time0: 1,
                    },
                )
                .collect::<m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64 / 32], m![HeadDim % 32]>()
                .commit_trim::<m![HeadDim % 32]>()
                .commit();
            let kv_cur: DmTensor<
                f8e4m3,
                Chips,
                SmallCl,
                SmallAttnSl<HeadDim>,
                m![HeadDim % 128 / 64, Kblk, HeadDim % 64],
            > = unsafe { kv_attn_raw.reshape() };

            let k_trf: TrfTensor<
                f8e4m3,
                Chips,
                SmallCl,
                SmallAttnSl<HeadDim>,
                m![Kblk % 8],
                m![Kblk / 8, HeadDim % 128],
            > = dev
                .sub
                .begin(kv_cur.view())
                .fetch::<m![Kblk % 8, Kblk / 8, HeadDim % 128 / 64, HeadDim % 64 / 32], m![HeadDim % 32]>()
                .collect::<m![Kblk % 8, Kblk / 8, HeadDim % 128 / 32], m![HeadDim % 32]>()
                .to_trf();

            let p_red: DmTensor<f8e4m3, Chips, SmallCl, SmallScoreRedSl, m![Heads, Kblk % 32]> =
                dev.main
                    .begin(q_dm.view())
                    .fetch::<m![Heads, HeadDim % 128 / 32], m![HeadDim % 32]>()
                    .collect::<m![Heads, HeadDim % 128 / 32], m![HeadDim % 32]>()
                    .contract_outer::<m![Heads, HeadDim % 128 / 64, Kblk / 8], m![HeadDim % 64], _, _, _>(
                        &k_trf,
                    )
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Heads, Kblk / 8]>()
                    .contract_lane::<m![Heads, Kblk / 8], m![Kblk % 8]>(LaneMode::Interleaved)
                    .vector_init()
                    .vector_inter_slice_reduce::<SmallScoreRedSl, m![Heads, Kblk % 32 / 8]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Heads, Kblk % 32 / 4], m![Kblk % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), scale)
                    .vector_fp_unary(FpUnaryOp::Exp)
                    .vector_widen_concat::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
                    .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
                    .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                    .vector_final()
                    .cast::<f8e4m3, m![Kblk % 8 # 32]>()
                    .commit_trim::<m![Kblk % 8]>()
                    .commit();
            drop(k_trf);

            let p_full: DmTensor<f8e4m3, Chips, SmallCl, SmallAttnSl<HeadDim>, m![Heads, Kblk]> =
                dev.sub
                    .begin(p_red.view())
                    .fetch::<m![Heads], m![Kblk % 32]>()
                    .switch::<SmallAttnSl<HeadDim>, m![Heads, Kblk / 32]>(
                        SwitchConfig::Broadcast1 {
                            slice1: 4,
                            slice0: 1,
                        },
                    )
                    .collect::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                    .commit_trim::<m![Kblk % 32]>()
                    .commit();
            drop(p_red);

            let v_t: DmTensor<
                f8e4m3,
                Chips,
                SmallCl,
                SmallAttnSl<HeadDim>,
                m![HeadDim % 128, Kblk],
            > = dev
                .main
                .begin(kv_cur.view())
                .fetch::<m![HeadDim % 128 / 64, HeadDim % 64 / 8, Kblk], m![HeadDim % 8 # 32]>()
                .collect::<m![HeadDim % 128 / 8, Kblk], m![HeadDim % 8 # 32]>()
                .transpose::<m![HeadDim % 128 / 8, Kblk / 8, HeadDim % 8], m![Kblk % 8 # 32]>()
                .commit_trim::<m![Kblk % 8]>()
                .commit();
            drop(kv_cur);

            let v_trf: TrfTensor<
                f8e4m3,
                Chips,
                SmallCl,
                SmallAttnSl<HeadDim>,
                m![HeadDim % 8],
                m![HeadDim % 128 / 8, Kblk],
            > = dev
                .sub
                .begin(v_t.view())
                .fetch::<m![HeadDim % 8, HeadDim % 128 / 8, Kblk / 32], m![Kblk % 32]>()
                .collect::<m![HeadDim % 8, HeadDim % 128 / 8, Kblk / 32], m![Kblk % 32]>()
                .to_trf();
            drop(v_t);

            let blk_sum: DmTensor<f32, Chips, SmallCl, SmallAttnSl<HeadDim>, m![Heads, 1 # 8]> =
                dev.main
                    .begin(p_full.view())
                    .fetch::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Heads, Kblk / 8], m![Kblk % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Heads, Kblk / 4], m![Kblk % 4]>()
                    .vector_intra_slice_reduce::<Kblk, m![Heads], m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();

            let pv_dm: DmTensor<
                f32,
                Chips,
                SmallCl,
                SmallAttnSl<HeadDim>,
                m![Heads, HeadDim % 128],
            > = dev
                .main
                .begin(p_full.view())
                .fetch::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                .collect::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                .contract_outer::<m![Heads, Kblk / 64, HeadDim % 128 / 8], m![Kblk % 64], _, _, _>(
                    &v_trf,
                )
                .contract_packet::<m![1]>()
                .contract_time::<m![Heads, HeadDim % 128 / 8]>()
                .contract_lane::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>(
                    LaneMode::Interleaved,
                )
                .commit_trim::<m![HeadDim % 8]>()
                .commit();
            drop(v_trf);
            drop(p_full);
            (pv_dm, blk_sum)
        };

        let (mut acc_num, mut acc_sum) = run_blk(device, 0, &mut kv_land);
        for blk in 1..BLOCKS {
            let (pv_dm, blk_sum) = run_blk(device, blk, &mut kv_land);
            let sum_vrf: VrfTensor<f32, Chips, SmallCl, SmallAttnSl<HeadDim>, m![Heads, 1 # 8]> =
                device
                    .sub
                    .begin(blk_sum.view())
                    .fetch::<m![Heads], m![1 # 8]>()
                    .collect::<m![Heads], m![1 # 8]>()
                    .to_vrf();
            acc_sum = device
                .main
                .begin(acc_sum.view())
                .fetch::<m![Heads], m![1 # 8]>()
                .collect::<m![Heads], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &sum_vrf)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let pv_vrf: VrfTensor<
                f32,
                Chips,
                SmallCl,
                SmallAttnSl<HeadDim>,
                m![Heads, HeadDim % 128],
            > = device
                .sub
                .begin(pv_dm.view())
                .fetch::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                .to_vrf();
            acc_num = device
                .main
                .begin(acc_num.view())
                .fetch::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &pv_vrf)
                .vector_final()
                .commit_trim::<m![HeadDim % 8]>()
                .commit();
        }
        drop(q_dm);

        let inv_sum: DmTensor<f32, Chips, SmallCl, SmallAttnSl<HeadDim>, m![Heads, 1 # 8]> = device
            .main
            .begin(acc_sum.view())
            .fetch::<m![Heads], m![1 # 8]>()
            .collect::<m![Heads], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let inv_vrf: VrfTensor<f32, Chips, SmallCl, SmallAttnSl<HeadDim>, m![Heads, 1 # 8]> =
            device
                .sub
                .begin(inv_sum.view())
                .fetch::<m![Heads], m![1 # 8]>()
                .collect::<m![Heads], m![1 # 8]>()
                .to_vrf();
        let out_dm: DmTensor<
            f8e4m3,
            Chips,
            SmallCl,
            SmallAttnSl<HeadDim>,
            m![Heads, HeadDim % 128],
        > = device
            .main
            .begin(acc_num.view())
            .fetch::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
            .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Heads, HeadDim % 128 / 4], m![HeadDim % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_vrf)
            .vector_widen_concat::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
            .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
            .vector_final()
            .cast::<f8e4m3, m![HeadDim % 8 # 32]>()
            .commit_trim::<m![HeadDim % 8]>()
            .commit();

        out_dm.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                out_fp8.view_mut().reshape::<
                    Chips,
                    m![MaxRows / 16, RwSmall, HeadDim / 128, Heads, HeadDim % 128],
                >()
            }
            .tile::<
                m![MaxRows / 16],
                1,
                m![MaxRows / 16 = 1 #{!} (MaxRows / 16), RwSmall, HeadDim / 128, Heads, HeadDim % 128],
            >(0),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_waves<MaxBlocks: AxisName, const BLOCKS: usize>(
        &self,
        device: &mut Device,
        queries: &QueryFp8<MaxRows, Heads, HeadDim, Chips>,
        live: &Value<Chips>,
        scale: f32,
        out_fp8: &mut AttnOutFp8<MaxRows, Heads, HeadDim, Chips>,
        gather_into: impl Fn(
            &mut Device,
            usize,
            usize,
            &mut DmTensor<f8e4m3, Chips, Cl, KvLandSl<HeadDim>, m![Kblk % 64, HeadDim % 256]>,
        ),
    ) {
        const {
            assert!(Heads::SIZE >= 8 && Heads::SIZE.is_multiple_of(8));
            assert!(HeadDim::SIZE == 512);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
            assert!(BLOCKS >= 1 && BLOCKS <= MaxBlocks::SIZE && BLOCKS <= 5);
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        if waves == 0 {
            return;
        }
        let q_w = unsafe {
            queries
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, Heads, HeadDim % 128]>()
        };

        let load_q = |dev: &mut Device,
                      wave_idx: usize,
                      dst: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Heads, HeadDim % 128],
        >| {
            q_w.clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, Heads, HeadDim % 128],
                >(wave_idx)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };

        let prep_kv_into = |dev: &mut Device,
                            kv_land: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            KvLandSl<HeadDim>,
            m![Kblk % 64, HeadDim % 256],
        >,
                            dst: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
        >| {
            let kv_land_split = unsafe {
                kv_land.view().reshape::<
                    Chips,
                    Cl,
                    KvLandSl<HeadDim>,
                    m![Kblk % 64, HeadDim % 256 / 128, HeadDim % 128],
                >()
            };
            dev.sub
                .begin(kv_land_split)
                .fetch::<m![HeadDim % 128 / 64, Kblk % 64, HeadDim % 256 / 128], m![HeadDim % 64]>()
                .switch::<AttnSl<HeadDim>, m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64]>(
                    SwitchConfig::InterTranspose {
                        slice1: 2,
                        slice0: 1,
                        time0: 1,
                    },
                )
                .collect::<m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64 / 32], m![HeadDim % 32]>()
                .commit_trim::<m![HeadDim % 32]>()
                .commit_view(dst.view_mut());
        };

        let make_k_trf = |dev: &mut Device,
                          kv_cur_raw: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
        >|
         -> TrfTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Kblk % 8],
            m![Kblk / 8, HeadDim % 128],
        > {
            let kv_cur = unsafe {
                kv_cur_raw.view().reshape::<
                    Chips,
                    Cl,
                    AttnSl<HeadDim>,
                    m![HeadDim % 128 / 64, Kblk, HeadDim % 64],
                >()
            };
            dev.sub
                .begin(kv_cur)
                .fetch::<m![Kblk % 8, Kblk / 8, HeadDim % 128 / 64, HeadDim % 64 / 32], m![HeadDim % 32]>()
                .collect::<m![Kblk % 8, Kblk / 8, HeadDim % 128 / 32], m![HeadDim % 32]>()
                .to_trf()
        };

        let run_step = |dev: &mut Device,
                        q_cur: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Heads, HeadDim % 128],
        >,
                        kv_cur_raw: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
        >,
                        kv_cur_next: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
        >,
                        kv_a_buf: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            KvLandSl<HeadDim>,
            m![Kblk % 64, HeadDim % 256],
        >,
                        kv_b_buf: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            KvLandSl<HeadDim>,
            m![Kblk % 64, HeadDim % 256],
        >,
                        q_prefetch: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Heads, HeadDim % 128],
        >,
                        do_kv: bool,
                        do_prep: bool,
                        gather_a: bool,
                        prep_a: bool,
                        do_q: bool,
                        nw: usize,
                        nb: usize|
         -> (
            DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]>,
            DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]>,
            TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![Kblk % 8],
                m![Kblk / 8, HeadDim % 128],
            >,
        ) {
            if do_kv {
                if gather_a {
                    gather_into(dev, nw, nb, kv_a_buf);
                } else {
                    gather_into(dev, nw, nb, kv_b_buf);
                }
            }
            if do_q {
                load_q(dev, nw, q_prefetch);
            }
            let kv_cur = unsafe {
                kv_cur_raw.view().reshape::<
                    Chips,
                    Cl,
                    AttnSl<HeadDim>,
                    m![HeadDim % 128 / 64, Kblk, HeadDim % 64],
                >()
            };

            let k_trf = make_k_trf(dev, kv_cur_raw);

            let v_t: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 128, Kblk]> = dev
                .main
                .begin(kv_cur)
                .fetch::<m![HeadDim % 128 / 64, HeadDim % 64 / 16, Kblk], m![HeadDim % 16 # 32]>()
                .collect::<m![HeadDim % 128 / 16, Kblk], m![HeadDim % 16 # 32]>()
                .transpose::<m![HeadDim % 128 / 16, Kblk / 8, HeadDim % 16], m![Kblk % 8 # 32]>()
                .commit_trim::<m![Kblk % 8]>()
                .commit();

            let p_red: DmTensor<f8e4m3, Chips, Cl, ScoreRedSl, m![Heads, Kblk % 32]> = dev
                .main
                .begin(q_cur.view())
                .fetch::<m![Heads, HeadDim % 128 / 32], m![HeadDim % 32]>()
                .collect::<m![Heads, HeadDim % 128 / 32], m![HeadDim % 32]>()
                .contract_outer::<m![Heads, HeadDim % 128 / 64, Kblk / 8], m![HeadDim % 64], _, _, _>(&k_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Heads, Kblk / 8]>()
                .contract_lane::<m![Heads, Kblk / 8], m![Kblk % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<ScoreRedSl, m![Heads, Kblk % 32 / 8]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Heads, Kblk % 32 / 4], m![Kblk % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), scale)
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_widen_concat::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![Kblk % 8 # 32]>()
                .commit_trim::<m![Kblk % 8]>()
                .commit();

            let v_trf: TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![HeadDim % 8],
                m![HeadDim % 128 / 8, Kblk],
            > = dev
                .sub
                .begin(v_t.view())
                .fetch::<m![HeadDim % 8, HeadDim % 128 / 8, Kblk / 32], m![Kblk % 32]>()
                .collect::<m![HeadDim % 8, HeadDim % 128 / 8, Kblk / 32], m![Kblk % 32]>()
                .to_trf();
            drop(v_t);
            drop(k_trf);

            let p_full: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, Kblk]> = dev
                .sub
                .begin(p_red.view())
                .fetch::<m![Heads], m![Kblk % 32]>()
                .switch::<AttnSl<HeadDim>, m![Heads, Kblk / 32]>(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 1,
                })
                .collect::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                .commit_trim::<m![Kblk % 32]>()
                .commit();
            drop(p_red);

            let pv_dm: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> = dev
                .main
                .begin(p_full.view())
                .fetch::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                .collect::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                .contract_outer::<m![Heads, Kblk / 64, HeadDim % 128 / 8], m![Kblk % 64], _, _, _>(
                    &v_trf,
                )
                .contract_packet::<m![1]>()
                .contract_time::<m![Heads, HeadDim % 128 / 8]>()
                .contract_lane::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>(
                    LaneMode::Interleaved,
                )
                .commit_trim::<m![HeadDim % 8]>()
                .commit();
            if do_prep {
                if prep_a {
                    prep_kv_into(dev, kv_a_buf, kv_cur_next);
                } else {
                    prep_kv_into(dev, kv_b_buf, kv_cur_next);
                }
            }
            drop(v_trf);

            let blk_sum: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
                .main
                .begin(p_full.view())
                .fetch::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                .fetch_cast::<f32>()
                .collect::<m![Heads, Kblk / 8], m![Kblk % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Heads, Kblk / 4], m![Kblk % 4]>()
                .vector_intra_slice_reduce::<Kblk, m![Heads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let next_k_trf = make_k_trf(dev, kv_cur_next);
            drop(p_full);
            (pv_dm, blk_sum, next_k_trf)
        };

        let run_step_acc_core = |dev: &mut Device,
                                 q_cur: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Heads, HeadDim % 128],
        >,
                                 kv_cur_raw: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
        >,
                                 k_trf: TrfTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Kblk % 8],
            m![Kblk / 8, HeadDim % 128],
        >,
                                 kv_cur_next: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
        >,
                                 kv_a_buf: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            KvLandSl<HeadDim>,
            m![Kblk % 64, HeadDim % 256],
        >,
                                 kv_b_buf: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            KvLandSl<HeadDim>,
            m![Kblk % 64, HeadDim % 256],
        >,
                                 q_prefetch: &mut DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Heads, HeadDim % 128],
        >,
                                 acc_num: DmTensor<
            f32,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Heads, HeadDim % 128],
        >,
                                 acc_sum: DmTensor<
            f32,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Heads, 1 # 8],
        >,
                                 do_kv: bool,
                                 do_prep: bool,
                                 gather_a: bool,
                                 prep_a: bool,
                                 do_q: bool,
                                 nw: usize,
                                 nb: usize,
                                 nqw: usize|
         -> (
            DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]>,
            DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]>,
        ) {
            if do_kv {
                if gather_a {
                    gather_into(dev, nw, nb, kv_a_buf);
                } else {
                    gather_into(dev, nw, nb, kv_b_buf);
                }
            }
            if do_q {
                load_q(dev, nqw, q_prefetch);
            }
            let kv_cur = unsafe {
                kv_cur_raw.view().reshape::<
                    Chips,
                    Cl,
                    AttnSl<HeadDim>,
                    m![HeadDim % 128 / 64, Kblk, HeadDim % 64],
                >()
            };

            let v_t: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 128, Kblk]> = dev
                .main
                .begin(kv_cur)
                .fetch::<m![HeadDim % 128 / 64, HeadDim % 64 / 16, Kblk], m![HeadDim % 16 # 32]>()
                .collect::<m![HeadDim % 128 / 16, Kblk], m![HeadDim % 16 # 32]>()
                .transpose::<m![HeadDim % 128 / 16, Kblk / 8, HeadDim % 16], m![Kblk % 8 # 32]>()
                .commit_trim::<m![Kblk % 8]>()
                .commit();

            let p_red: DmTensor<f8e4m3, Chips, Cl, ScoreRedSl, m![Heads, Kblk % 32]> = dev
                .main
                .begin(q_cur.view())
                .fetch::<m![Heads, HeadDim % 128 / 32], m![HeadDim % 32]>()
                .collect::<m![Heads, HeadDim % 128 / 32], m![HeadDim % 32]>()
                .contract_outer::<m![Heads, HeadDim % 128 / 64, Kblk / 8], m![HeadDim % 64], _, _, _>(&k_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Heads, Kblk / 8]>()
                .contract_lane::<m![Heads, Kblk / 8], m![Kblk % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<ScoreRedSl, m![Heads, Kblk % 32 / 8]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Heads, Kblk % 32 / 4], m![Kblk % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), scale)
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_widen_concat::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, 0.0f32)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![Kblk % 8 # 32]>()
                .commit_trim::<m![Kblk % 8]>()
                .commit();

            let v_trf: TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![HeadDim % 8],
                m![HeadDim % 128 / 8, Kblk],
            > = dev
                .sub
                .begin(v_t.view())
                .fetch::<m![HeadDim % 8, HeadDim % 128 / 8, Kblk / 32], m![Kblk % 32]>()
                .collect::<m![HeadDim % 8, HeadDim % 128 / 8, Kblk / 32], m![Kblk % 32]>()
                .to_trf();
            drop(v_t);
            drop(k_trf);

            let acc_num_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> =
                dev.sub
                    .begin(acc_num.view())
                    .fetch::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                    .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                    .to_vrf();
            drop(acc_num);

            let p_full: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, Kblk]> = dev
                .sub
                .begin(p_red.view())
                .fetch::<m![Heads], m![Kblk % 32]>()
                .switch::<AttnSl<HeadDim>, m![Heads, Kblk / 32]>(SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 1,
                })
                .collect::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                .commit_trim::<m![Kblk % 32]>()
                .commit();
            drop(p_red);

            let next_num: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> = dev
                .main
                .begin(p_full.view())
                .fetch::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                .collect::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                .contract_outer::<m![Heads, Kblk / 64, HeadDim % 128 / 8], m![Kblk % 64], _, _, _>(
                    &v_trf,
                )
                .contract_packet::<m![1]>()
                .contract_time::<m![Heads, HeadDim % 128 / 8]>()
                .contract_lane::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, &acc_num_vrf)
                .vector_final()
                .commit_trim::<m![HeadDim % 8]>()
                .commit();
            if do_prep {
                if prep_a {
                    prep_kv_into(dev, kv_a_buf, kv_cur_next);
                } else {
                    prep_kv_into(dev, kv_b_buf, kv_cur_next);
                }
            }
            drop(acc_num_vrf);
            drop(v_trf);

            let acc_sum_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
                .sub
                .begin(acc_sum.view())
                .fetch::<m![Heads], m![1 # 8]>()
                .collect::<m![Heads], m![1 # 8]>()
                .to_vrf();
            drop(acc_sum);

            let next_sum: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
                .main
                .begin(p_full.view())
                .fetch::<m![Heads, Kblk / 32], m![Kblk % 32]>()
                .fetch_cast::<f32>()
                .collect::<m![Heads, Kblk / 8], m![Kblk % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Heads, Kblk / 4], m![Kblk % 4]>()
                .vector_intra_slice_reduce::<Kblk, m![Heads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Add, &acc_sum_vrf)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(acc_sum_vrf);
            drop(p_full);
            (next_num, next_sum)
        };

        let run_wave =
            |dev: &mut Device,
             w: usize,
             has_next_wave: bool,
             q_cur: &DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]>,
             q_next: &mut DmTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![Heads, HeadDim % 128],
            >,
             kv_cur: &mut DmTensor<
                f8e4m3,
                Chips,
                Cl,
                KvLandSl<HeadDim>,
                m![Kblk % 64, HeadDim % 256],
            >,
             kv_other: &mut DmTensor<
                f8e4m3,
                Chips,
                Cl,
                KvLandSl<HeadDim>,
                m![Kblk % 64, HeadDim % 256],
            >,
             cur_a: &mut DmTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
            >,
             cur_b: &mut DmTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
            >,
             out_fp8: &mut AttnOutFp8<MaxRows, Heads, HeadDim, Chips>| {
                let (acc_num, acc_sum) = if BLOCKS == 4 {
                    let (mut an, mut asum, mut kt) = run_step(
                        dev, q_cur, cur_a, cur_b, kv_cur, kv_other, q_next, true, true, true,
                        false, false, w, 2,
                    );
                    (an, asum) = run_step_acc_core(
                        dev,
                        q_cur,
                        cur_b,
                        kt,
                        cur_a,
                        kv_cur,
                        kv_other,
                        q_next,
                        an,
                        asum,
                        true,
                        true,
                        false,
                        true,
                        false,
                        w,
                        3,
                        w + 1,
                    );
                    kt = make_k_trf(dev, cur_a);
                    (an, asum) = run_step_acc_core(
                        dev,
                        q_cur,
                        cur_a,
                        kt,
                        cur_b,
                        kv_cur,
                        kv_other,
                        q_next,
                        an,
                        asum,
                        has_next_wave,
                        true,
                        true,
                        false,
                        has_next_wave,
                        w + 1,
                        0,
                        w + 1,
                    );
                    kt = make_k_trf(dev, cur_b);
                    (an, asum) = run_step_acc_core(
                        dev,
                        q_cur,
                        cur_b,
                        kt,
                        cur_a,
                        kv_cur,
                        kv_other,
                        q_next,
                        an,
                        asum,
                        has_next_wave,
                        has_next_wave,
                        false,
                        true,
                        false,
                        w + 1,
                        1,
                        w + 1,
                    );
                    (an, asum)
                } else if BLOCKS == 1 {
                    let (an, asum, kt) = run_step(
                        dev,
                        q_cur,
                        cur_a,
                        cur_b,
                        kv_cur,
                        kv_other,
                        q_next,
                        has_next_wave,
                        has_next_wave,
                        false,
                        false,
                        has_next_wave,
                        w + 1,
                        0,
                    );
                    drop(kt);
                    (an, asum)
                } else {
                    let (mut an, mut asum, mut kt) = run_step(
                        dev, q_cur, cur_a, cur_b, kv_cur, kv_other, q_next, true, true, false,
                        false, false, w, 1,
                    );
                    if BLOCKS == 2 {
                        (an, asum) = run_step_acc_core(
                            dev,
                            q_cur,
                            cur_b,
                            kt,
                            cur_a,
                            kv_cur,
                            kv_other,
                            q_next,
                            an,
                            asum,
                            has_next_wave,
                            has_next_wave,
                            true,
                            true,
                            has_next_wave,
                            w + 1,
                            0,
                            w + 1,
                        );
                    } else {
                        (an, asum) = run_step_acc_core(
                            dev,
                            q_cur,
                            cur_b,
                            kt,
                            cur_a,
                            kv_cur,
                            kv_other,
                            q_next,
                            an,
                            asum,
                            true,
                            true,
                            true,
                            true,
                            false,
                            w,
                            2,
                            w + 1,
                        );
                        kt = make_k_trf(dev, cur_a);
                        if BLOCKS == 3 {
                            (an, asum) = run_step_acc_core(
                                dev,
                                q_cur,
                                cur_a,
                                kt,
                                cur_b,
                                kv_cur,
                                kv_other,
                                q_next,
                                an,
                                asum,
                                has_next_wave,
                                has_next_wave,
                                false,
                                false,
                                has_next_wave,
                                w + 1,
                                0,
                                w + 1,
                            );
                        } else {
                            (an, asum) = run_step_acc_core(
                                dev,
                                q_cur,
                                cur_a,
                                kt,
                                cur_b,
                                kv_cur,
                                kv_other,
                                q_next,
                                an,
                                asum,
                                true,
                                true,
                                false,
                                false,
                                false,
                                w,
                                3,
                                w + 1,
                            );
                            kt = make_k_trf(dev, cur_b);
                            (an, asum) = run_step_acc_core(
                                dev,
                                q_cur,
                                cur_b,
                                kt,
                                cur_a,
                                kv_cur,
                                kv_other,
                                q_next,
                                an,
                                asum,
                                true,
                                true,
                                true,
                                true,
                                has_next_wave,
                                w,
                                4,
                                w + 1,
                            );
                            kt = make_k_trf(dev, cur_a);
                            (an, asum) = run_step_acc_core(
                                dev,
                                q_cur,
                                cur_a,
                                kt,
                                cur_b,
                                kv_cur,
                                kv_other,
                                q_next,
                                an,
                                asum,
                                has_next_wave,
                                has_next_wave,
                                false,
                                false,
                                false,
                                w + 1,
                                0,
                                w + 1,
                            );
                        }
                    }
                    (an, asum)
                };

                let inv_sum: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
                    .main
                    .begin(acc_sum.view())
                    .fetch::<m![Heads], m![1 # 8]>()
                    .collect::<m![Heads], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
                    .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let inv_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
                    .sub
                    .begin(inv_sum.view())
                    .fetch::<m![Heads], m![1 # 8]>()
                    .collect::<m![Heads], m![1 # 8]>()
                    .to_vrf();
                let out_dm: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> =
                    dev.main
                        .begin(acc_num.view())
                        .fetch::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                        .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Heads, HeadDim % 128 / 4], m![HeadDim % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_vrf)
                        .vector_widen_concat::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                        .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                        .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                        .vector_final()
                        .cast::<f8e4m3, m![HeadDim % 8 # 32]>()
                        .commit_trim::<m![HeadDim % 8]>()
                        .commit();

                out_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        out_fp8.view_mut().reshape::<
                            Chips,
                            m![MaxRows / 128, Rw, HeadDim / 128, Heads, HeadDim % 128],
                        >()
                    }
                    .tile::<
                        m![MaxRows / 128],
                        1,
                        m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rw, HeadDim / 128, Heads, HeadDim % 128],
                    >(w),
                );
            };

        let mut q_a: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> =
            DmTensor::new();
        let mut q_b: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> =
            DmTensor::new();
        let mut kv_a: DmTensor<f8e4m3, Chips, Cl, KvLandSl<HeadDim>, m![Kblk % 64, HeadDim % 256]> =
            DmTensor::new();
        let mut kv_b: DmTensor<f8e4m3, Chips, Cl, KvLandSl<HeadDim>, m![Kblk % 64, HeadDim % 256]> =
            DmTensor::new();
        let mut cur_a: DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
        > = DmTensor::new();
        let mut cur_b: DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
        > = DmTensor::new();

        load_q(device, 0, &mut q_a);
        gather_into(device, 0, 0, &mut kv_a);
        prep_kv_into(device, &kv_a, &mut cur_a);
        if BLOCKS == 4 {
            gather_into(device, 0, 1, &mut kv_b);
        }

        if BLOCKS % 2 == 0 && waves == 4 {
            run_wave(
                device, 0, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
            run_wave(
                device, 1, true, &q_b, &mut q_a, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
            run_wave(
                device, 2, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
            run_wave(
                device, 3, false, &q_b, &mut q_a, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
        } else if BLOCKS % 2 == 0 && waves == 8 {
            run_wave(
                device, 0, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
            run_wave(
                device, 1, true, &q_b, &mut q_a, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
            run_wave(
                device, 2, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
            run_wave(
                device, 3, true, &q_b, &mut q_a, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
            run_wave(
                device, 4, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
            run_wave(
                device, 5, true, &q_b, &mut q_a, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
            run_wave(
                device, 6, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
            run_wave(
                device, 7, false, &q_b, &mut q_a, &mut kv_a, &mut kv_b, &mut cur_a, &mut cur_b,
                out_fp8,
            );
        } else {
            let pairs = waves / 2;
            if BLOCKS % 2 == 1 {
                for pair in 0..pairs {
                    let w0 = pair * 2;
                    let w1 = w0 + 1;
                    run_wave(
                        device, w0, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, &mut cur_a,
                        &mut cur_b, out_fp8,
                    );
                    run_wave(
                        device,
                        w1,
                        w1 + 1 < waves,
                        &q_b,
                        &mut q_a,
                        &mut kv_b,
                        &mut kv_a,
                        &mut cur_b,
                        &mut cur_a,
                        out_fp8,
                    );
                }
                if waves % 2 == 1 {
                    run_wave(
                        device,
                        waves - 1,
                        false,
                        &q_a,
                        &mut q_b,
                        &mut kv_a,
                        &mut kv_b,
                        &mut cur_a,
                        &mut cur_b,
                        out_fp8,
                    );
                }
            } else {
                for pair in 0..pairs {
                    let w0 = pair * 2;
                    let w1 = w0 + 1;
                    run_wave(
                        device, w0, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, &mut cur_a,
                        &mut cur_b, out_fp8,
                    );
                    run_wave(
                        device,
                        w1,
                        w1 + 1 < waves,
                        &q_b,
                        &mut q_a,
                        &mut kv_a,
                        &mut kv_b,
                        &mut cur_a,
                        &mut cur_b,
                        out_fp8,
                    );
                }
                if waves % 2 == 1 {
                    run_wave(
                        device,
                        waves - 1,
                        false,
                        &q_a,
                        &mut q_b,
                        &mut kv_a,
                        &mut kv_b,
                        &mut cur_a,
                        &mut cur_b,
                        out_fp8,
                    );
                }
            }
        }
    }
}
