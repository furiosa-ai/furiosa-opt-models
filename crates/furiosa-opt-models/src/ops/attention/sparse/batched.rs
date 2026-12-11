//! 512-slice batched sparse/compressed multi-head latent attention (`C4`, `C128`, `SWA`) and
//! `64-B Key4` Top-K index selection leaves at full FP8 DPE throughput (`K_slice = 128`, `256-B` bursts).
//!
//! - Uses `[MaxRows / 128, Rw, HeadDim / 128, Heads, HeadDim % 128]` (`2,048-B` contiguous bursts)
//!   for `Q` and attention output so both load and store hit `1.40 TB/s` with zero DM-to-DM copy.
//! - Uses `256-B` full HBM3 gather bursts for BOTH paged KV (`KvLandSl` + `Sub InterTranspose(2, 1)`)
//!   and `64-B Key4` (`4`-key `256-B` coalesced blocks, `0` `InterSliceReduce`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::ops::attention::compressed::{Key4, RecordCodec};
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

axes![
    Rw = 128,
    Kblk = 128,
    IdxGrp = 4,
    Key4Grp = 4,
    Key4Page = 32,
    Key4Block = 128,
    Key4Super256 = 256,
    KvPage32 = 32
];

type Cl = m![Rw / 64];
type AttnSl<Hd> = m![Rw % 64, Hd / 128];
type KvLandSl<Hd> = m![Rw % 64, Hd / 256, Kblk / 64];
type ScoreRedSl = m![Rw % 64, Kblk / 32];
type IdxSl = m![Rw % 64, IdxGrp];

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

    /// Scores `2,048-B` (`32`-key) contiguous `Key4` pages (`4` page gathers/slice vs `32`).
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
                m![IndexHeads / 8, IndexDim],
            >,
             scores_256: &mut IndexScores256Bf16<MaxRows, FullIters, Chips>| {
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
                            m![MaxRows / 128 = 1 #{!} (MaxRows / 128), FullIters = 1 #{!} FullIters, Rw, IdxGrp, Key4Super256],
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
            m![IndexHeads / 8, IndexDim],
        >,
                        scores_32: &mut IndexScores32Bf16<MaxRows, Chips>| {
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
            s_dm.view().to_hbm_view(
                    &mut dev.tdma,
                    scores_32.view_mut().tile::<
                        m![MaxRows / 128],
                        1,
                        m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rw, IdxGrp, Key4Page],
                    >(w),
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
             scores_256: &mut IndexScores256Bf16<MaxRows, FullIters, Chips>,
             scores_32: &mut IndexScores32Bf16<MaxRows, Chips>| {
                gather_256(dev, w, 1, k4_b);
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
                score_256(dev, w, 0, k4_a, &q_trf, scores_256);
                gather_32(dev, w, k4_t);
                if has_next {
                    load_q(dev, w + 1, q_next);
                    gather_256(dev, w + 1, 0, k4_a);
                }
                score_256(dev, w, 1, k4_b, &q_trf, scores_256);
                score_32(dev, w, k4_t, &q_trf, scores_32);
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
                device, w0, true, &q_a, &mut q_b, &mut k4_a, &mut k4_b, &mut k4_t, scores_256,
                scores_32,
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
                scores_256,
                scores_32,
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
                scores_256,
                scores_32,
            );
        }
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

        let run_step = |dev: &mut Device,
                        q_cur: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Heads, HeadDim % 128],
        >,
                        kv_land: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            KvLandSl<HeadDim>,
            m![Kblk % 64, HeadDim % 256],
        >,
                        kv_prefetch: &mut DmTensor<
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
                        do_q: bool,
                        nw: usize,
                        nb: usize|
         -> (
            DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]>,
            DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]>,
        ) {
            let kv_land_split = unsafe {
                kv_land.view().reshape::<
                    Chips,
                    Cl,
                    KvLandSl<HeadDim>,
                    m![Kblk % 64, HeadDim % 256 / 128, HeadDim % 128],
                >()
            };
            let kv_attn_raw: DmTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
            > = dev
                .sub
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
                .commit();
            let kv_cur: DmTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![HeadDim % 128 / 64, Kblk, HeadDim % 64],
            > = unsafe { kv_attn_raw.reshape() };

            if do_kv {
                gather_into(dev, nw, nb, kv_prefetch);
            }
            if do_q {
                load_q(dev, nw, q_prefetch);
            }

            let k_trf: TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![Kblk % 8],
                m![Kblk / 8, HeadDim % 128],
            > = dev
                .sub
                .begin(kv_cur.view())
                .fetch::<m![Kblk % 8, Kblk / 8, HeadDim % 128 / 64, HeadDim % 64 / 32], m![HeadDim % 32]>()
                .collect::<m![Kblk % 8, Kblk / 8, HeadDim % 128 / 32], m![HeadDim % 32]>()
                .to_trf();

            let v_t: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 128, Kblk]> = dev
                .main
                .begin(kv_cur.view())
                .fetch::<m![HeadDim % 128 / 64, HeadDim % 64 / 8, Kblk], m![HeadDim % 8 # 32]>()
                .collect::<m![HeadDim % 128 / 8, Kblk], m![HeadDim % 8 # 32]>()
                .transpose::<m![HeadDim % 128 / 8, Kblk / 8, HeadDim % 8], m![Kblk % 8 # 32]>()
                .commit_trim::<m![Kblk % 8]>()
                .commit();
            drop(kv_cur);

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
            drop(v_trf);
            drop(p_full);
            (pv_dm, blk_sum)
        };

        let run_step_acc = |dev: &mut Device,
                            q_cur: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            AttnSl<HeadDim>,
            m![Heads, HeadDim % 128],
        >,
                            kv_land: &DmTensor<
            f8e4m3,
            Chips,
            Cl,
            KvLandSl<HeadDim>,
            m![Kblk % 64, HeadDim % 256],
        >,
                            kv_prefetch: &mut DmTensor<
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
                            do_q: bool,
                            nw: usize,
                            nb: usize|
         -> (
            DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]>,
            DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]>,
        ) {
            let kv_land_split = unsafe {
                kv_land.view().reshape::<
                    Chips,
                    Cl,
                    KvLandSl<HeadDim>,
                    m![Kblk % 64, HeadDim % 256 / 128, HeadDim % 128],
                >()
            };
            let kv_attn_raw: DmTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64],
            > = dev
                .sub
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
                .commit();
            let kv_cur: DmTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![HeadDim % 128 / 64, Kblk, HeadDim % 64],
            > = unsafe { kv_attn_raw.reshape() };

            if do_kv {
                gather_into(dev, nw, nb, kv_prefetch);
            }
            if do_q {
                load_q(dev, nw, q_prefetch);
            }

            let k_trf: TrfTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![Kblk % 8],
                m![Kblk / 8, HeadDim % 128],
            > = dev
                .sub
                .begin(kv_cur.view())
                .fetch::<m![Kblk % 8, Kblk / 8, HeadDim % 128 / 64, HeadDim % 64 / 32], m![HeadDim % 32]>()
                .collect::<m![Kblk % 8, Kblk / 8, HeadDim % 128 / 32], m![HeadDim % 32]>()
                .to_trf();

            let v_t: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 128, Kblk]> = dev
                .main
                .begin(kv_cur.view())
                .fetch::<m![HeadDim % 128 / 64, HeadDim % 64 / 8, Kblk], m![HeadDim % 8 # 32]>()
                .collect::<m![HeadDim % 128 / 8, Kblk], m![HeadDim % 8 # 32]>()
                .transpose::<m![HeadDim % 128 / 8, Kblk / 8, HeadDim % 8], m![Kblk % 8 # 32]>()
                .commit_trim::<m![Kblk % 8]>()
                .commit();
            drop(kv_cur);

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

            let acc_sum_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
                .sub
                .begin(acc_sum.view())
                .fetch::<m![Heads], m![1 # 8]>()
                .collect::<m![Heads], m![1 # 8]>()
                .to_vrf();
            drop(acc_sum);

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

            let acc_num_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> =
                dev.sub
                    .begin(acc_num.view())
                    .fetch::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                    .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                    .to_vrf();
            drop(acc_num);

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
            drop(acc_num_vrf);
            drop(v_trf);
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
             out_fp8: &mut AttnOutFp8<MaxRows, Heads, HeadDim, Chips>| {
                let (acc_num, acc_sum) = if BLOCKS == 1 {
                    run_step(
                        dev,
                        q_cur,
                        kv_cur,
                        kv_other,
                        q_next,
                        has_next_wave,
                        has_next_wave,
                        w + 1,
                        0,
                    )
                } else {
                    let (mut an, mut asum) =
                        run_step(dev, q_cur, kv_cur, kv_other, q_next, true, false, w, 1);
                    if BLOCKS == 2 {
                        (an, asum) = run_step_acc(
                            dev,
                            q_cur,
                            kv_other,
                            kv_cur,
                            q_next,
                            an,
                            asum,
                            has_next_wave,
                            has_next_wave,
                            w + 1,
                            0,
                        );
                    } else {
                        (an, asum) = run_step_acc(
                            dev, q_cur, kv_other, kv_cur, q_next, an, asum, true, false, w, 2,
                        );
                        if BLOCKS == 3 {
                            (an, asum) = run_step_acc(
                                dev,
                                q_cur,
                                kv_cur,
                                kv_other,
                                q_next,
                                an,
                                asum,
                                has_next_wave,
                                has_next_wave,
                                w + 1,
                                0,
                            );
                        } else {
                            (an, asum) = run_step_acc(
                                dev, q_cur, kv_cur, kv_other, q_next, an, asum, true, false, w, 3,
                            );
                            if BLOCKS == 4 {
                                (an, asum) = run_step_acc(
                                    dev,
                                    q_cur,
                                    kv_other,
                                    kv_cur,
                                    q_next,
                                    an,
                                    asum,
                                    has_next_wave,
                                    has_next_wave,
                                    w + 1,
                                    0,
                                );
                            } else {
                                (an, asum) = run_step_acc(
                                    dev, q_cur, kv_other, kv_cur, q_next, an, asum, true, false, w,
                                    4,
                                );
                                (an, asum) = run_step_acc(
                                    dev,
                                    q_cur,
                                    kv_cur,
                                    kv_other,
                                    q_next,
                                    an,
                                    asum,
                                    has_next_wave,
                                    has_next_wave,
                                    w + 1,
                                    0,
                                );
                            }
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

        load_q(device, 0, &mut q_a);
        gather_into(device, 0, 0, &mut kv_a);

        let pairs = waves / 2;
        if BLOCKS % 2 == 1 {
            for pair in 0..pairs {
                let w0 = pair * 2;
                let w1 = w0 + 1;
                run_wave(
                    device, w0, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, out_fp8,
                );
                run_wave(
                    device,
                    w1,
                    w1 + 1 < waves,
                    &q_b,
                    &mut q_a,
                    &mut kv_b,
                    &mut kv_a,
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
                    out_fp8,
                );
            }
        } else {
            for pair in 0..pairs {
                let w0 = pair * 2;
                let w1 = w0 + 1;
                run_wave(
                    device, w0, true, &q_a, &mut q_b, &mut kv_a, &mut kv_b, out_fp8,
                );
                run_wave(
                    device,
                    w1,
                    w1 + 1 < waves,
                    &q_b,
                    &mut q_a,
                    &mut kv_a,
                    &mut kv_b,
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
                    out_fp8,
                );
            }
        }
    }
}
