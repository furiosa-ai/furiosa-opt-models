//! Single-function runtime-count `64-B Key4` E2M1 -> FP8 DPE Top-K index scorer ([`BatchedIndexSelect`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One};
use furiosa_opt_std::prelude::*;

use super::select::{pick_topk, score_tail32};
use super::{
    Cl, GrpPad, IdxGrp, IdxSl, IndexCandKvPages, IndexQueryFp8, IndexSuper256Offsets,
    IndexTail32Offsets, Key4Page, Key4Pages8, Key4Super256, PageBlockOffsets, PagedKey4Blocks,
    PagedKey4Blocks256, Rw,
};
use crate::load::Load;
use crate::ops::attention::compressed::{Key4, RecordCodec};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

/// 512-slice batched `64-B Key4` E2M1 -> FP8 DPE index scorer + top-16 page selector.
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

    /// Scores up to `FullIters` 256-key superblocks + 32-key tail in DM and selects top-16 KV page offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn score_topk<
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
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        self.score_topk_waves::<Pages, FullIters, Rotary, MaxBlocks>(
            device,
            queries,
            keys_256,
            keys_32,
            off_256,
            off_32,
            cand_kv_pages,
            ranks,
            0,
            waves,
            FullIters::SIZE,
            scale,
            out_offsets,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_topk_waves<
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
        w_start: usize,
        w_end: usize,
        n_iters: usize,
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
        if w_end <= w_start || n_iters == 0 {
            return;
        }
        let waves = w_end - w_start;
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

        type QLowSl<Id> = m![Rw % 64, Id / 32];
        type QTile<Ih, Id, C> = DmTensor<f8e4m3, C, Cl, QLowSl<Id>, m![Ih, Id % 32]>;
        type K256Tile<Id, C> = DmTensor<i8, C, Cl, IdxSl, m![Key4Super256, Id / 2]>;
        type K32Tile<Id, C> = DmTensor<i8, C, Cl, IdxSl, m![Key4Page, Id / 2]>;
        type QTrf<Ih, Id, C> = TrfTensor<f8e4m3, C, Cl, IdxSl, m![Ih % 8], m![Ih / 8, Id]>;

        let load_q = |dev: &mut Device, w: usize, dst: &mut QTile<IndexHeads, IndexDim, Chips>| {
            q_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IndexHeads, IndexDim]>(
                    w,
                )
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let gather_256 = |dev: &mut Device,
                          w: usize,
                          it: usize,
                          dst: &mut K256Tile<IndexDim, Chips>| {
            let it_off: HbmTensor<i32, Chips, m![Rw, IdxGrp]> = unsafe {
                off256_w
                        .clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), FullIters, Rw, IdxGrp]>(w)
                        .tile::<m![FullIters], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), FullIters = 1 # FullIters, Rw, IdxGrp]>(it)
                        .alias()
            };
            keys_256
                .view()
                .gather::<m![Pages / 256], m![Key4Super256, IndexDim / 2]>()
                .by_byte_offsets::<m![Rw, IdxGrp]>(&it_off)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let gather_32 = |dev: &mut Device, w: usize, dst: &mut K32Tile<IndexDim, Chips>| {
            let it_off: HbmTensor<i32, Chips, m![Rw, IdxGrp]> = unsafe {
                off32_w
                    .clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IdxGrp]>(w)
                    .alias()
            };
            keys_32
                .view()
                .gather::<m![Pages / 32], m![Key4Page, IndexDim / 2]>()
                .by_byte_offsets::<m![Rw, IdxGrp]>(&it_off)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };

        let pos = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        let score_256 =
            |dev: &mut Device,
             slot: usize,
             k4: &K256Tile<IndexDim, Chips>,
             q_trf: &QTrf<IndexHeads, IndexDim, Chips>,
             scores: &mut DmTensor<f32, Chips, Cl, IdxSl, m![GrpPad]>| {
                let k_f4 = unsafe {
                    k4.view()
                        .reinterpret::<f4e2m1, m![Key4Super256, IndexDim]>()
                };
                let s_dm: DmTensor<bf16, Chips, Cl, IdxSl, m![Key4Super256]> = dev
                .main
                .begin(k_f4)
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
                        scores.view_mut().reshape::<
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
        let mut k4_tmp = K256Tile::<IndexDim, Chips>::new();
        let mut k4_t = K32Tile::<IndexDim, Chips>::new();
        let mut run_wave =
            |dev: &mut Device,
             w: usize,
             has_next: bool,
             q_cur: &QTile<IndexHeads, IndexDim, Chips>,
             q_nxt: &mut QTile<IndexHeads, IndexDim, Chips>,
             k4_cur: &K256Tile<IndexDim, Chips>,
             k4_nxt: &mut K256Tile<IndexDim, Chips>,
             out: &mut PageBlockOffsets<MaxRows, MaxBlocks, Chips>| {
                let q_trf: QTrf<IndexHeads, IndexDim, Chips> = dev
                .sub
                .begin(q_cur.view())
                .fetch::<m![IndexHeads % 8, IndexHeads / 8], m![IndexDim % 32]>()
                .switch::<IdxSl, m![IndexHeads % 8, IndexHeads / 8, IndexDim / 32]>(
                    SwitchConfig::Broadcast1 {
                        slice1: 4,
                        slice0: 1,
                    },
                )
                .collect::<m![IndexHeads % 8, IndexHeads / 8, IndexDim / 32], m![IndexDim % 32]>()
                .to_trf();
                let cand_off: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = cand_w
                .clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IdxGrp, GrpPad]>(w)
                .to_dm(&mut dev.tdma);
                if n_iters > 1 {
                    gather_256(dev, w, 1, &mut k4_tmp);
                } else {
                    gather_32(dev, w, &mut k4_t);
                    if has_next {
                        load_q(dev, w + 1, q_nxt);
                        gather_256(dev, w + 1, 0, k4_nxt);
                    }
                }
                let mut page_scores: DmTensor<f32, Chips, Cl, IdxSl, m![GrpPad]> = DmTensor::new();
                score_256(dev, 0, k4_cur, &q_trf, &mut page_scores);
                for it in 1..n_iters {
                    gather_32(dev, w, &mut k4_t);
                    if has_next {
                        load_q(dev, w + 1, q_nxt);
                        gather_256(dev, w + 1, 0, k4_nxt);
                    }
                    score_256(dev, it, &k4_tmp, &q_trf, &mut page_scores);
                }
                score_tail32(dev, &k4_t, &q_trf, scale, &mut page_scores);
                drop(q_trf);
                pick_topk(
                    dev,
                    w,
                    n_iters,
                    page_scores,
                    cand_off,
                    &ranks_dm,
                    &ranks_vrf,
                    out,
                );
            };

        let (mut q_a, mut q_b) = (
            QTile::<IndexHeads, IndexDim, Chips>::new(),
            QTile::<IndexHeads, IndexDim, Chips>::new(),
        );
        let (mut k4_a, mut k4_b) = (
            K256Tile::<IndexDim, Chips>::new(),
            K256Tile::<IndexDim, Chips>::new(),
        );
        load_q(device, w_start, &mut q_a);
        gather_256(device, w_start, 0, &mut k4_a);
        for step in 0..waves {
            let w = w_start + step;
            let has_next = w + 1 < w_end;
            if step % 2 == 0 {
                run_wave(
                    device,
                    w,
                    has_next,
                    &q_a,
                    &mut q_b,
                    &k4_a,
                    &mut k4_b,
                    out_offsets,
                );
            } else {
                run_wave(
                    device,
                    w,
                    has_next,
                    &q_b,
                    &mut q_a,
                    &k4_b,
                    &mut k4_a,
                    out_offsets,
                );
            }
        }
        drop(ranks_vrf);
        drop(ranks_dm);
    }
}
