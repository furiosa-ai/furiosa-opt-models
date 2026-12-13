//! Top-16 candidate page selection helper for [`BatchedIndexSelect`].

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use super::{
    Cl, GrpPad, IdxGrp, IdxSl, Kblk, Key4Page, MATCHED, NEGATIVE, PageBlockOffsets, Rw, SelSl,
    TopBlocks4, UNMATCHED, ZERO_TAG,
};

pub(super) fn score_tail32<IndexHeads: AxisName, IndexDim: AxisName, Chips: M + 'static>(
    dev: &mut Device,
    k4: &DmTensor<i8, Chips, Cl, IdxSl, m![Key4Page, IndexDim / 2]>,
    q_trf: &TrfTensor<f8e4m3, Chips, Cl, IdxSl, m![IndexHeads % 8], m![IndexHeads / 8, IndexDim]>,
    scale: f32,
    scores: &mut DmTensor<f32, Chips, Cl, IdxSl, m![GrpPad]>,
) {
    let pos = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let k_f4 = unsafe { k4.view().reinterpret::<f4e2m1, m![Key4Page, IndexDim]>() };
    let s_dm: DmTensor<bf16, Chips, Cl, IdxSl, m![Key4Page]> = dev
        .main
        .begin(k_f4)
        .fetch::<m![Key4Page, IndexDim / 32], m![IndexDim % 32]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![Key4Page, IndexDim / 32], m![IndexDim % 32]>()
        .contract_outer::<m![Key4Page, IndexDim / 64, IndexHeads / 8], m![IndexDim % 64], _, _, _>(
            q_trf,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![Key4Page, IndexHeads / 8]>()
        .contract_lane::<m![Key4Page, IndexHeads / 8], m![IndexHeads % 8]>(LaneMode::Interleaved)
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
        .vector_intra_slice_reduce::<IndexHeads, m![Key4Page], m![1 # 4]>(IntraSliceReduceOpF32::Add)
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
        .vector_intra_slice_reduce::<Key4Page, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit_view(
            unsafe {
                scores
                    .view_mut()
                    .reshape::<Chips, Cl, IdxSl, m![GrpPad / 8, 1 # 8]>()
            }
            .tile::<m![GrpPad / 8], 1, m![GrpPad / 8 = 1 #{!} (GrpPad / 8), 1 # 8]>(2),
        );
}

/// Selects top-4 page groups (16 pages) per row from `page_scores` and writes `out_offsets[wave, 1..5]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn pick_topk<MaxRows: AxisName, MaxBlocks: AxisName, Chips: M + 'static>(
    dev: &mut Device,
    w: usize,
    n_iters: usize,
    page_scores: DmTensor<f32, Chips, Cl, IdxSl, m![GrpPad]>,
    cand_off_dm: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]>,
    ranks_dm: &DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]>,
    ranks_vrf: &VrfTensor<i32, Chips, Cl, IdxSl, m![GrpPad]>,
    out_offsets: &mut PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
) {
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
        .vector_logic(
            LogicBinaryOpI32::BitAnd,
            Branched::imm(ZERO_TAG, 0).imm(TagGuard::all(), -32_i32),
        )
        .vector_logic(LogicBinaryOpI32::BitOr, ranks_vrf)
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

    let eligible: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = if n_iters == 1 {
        let inactive = TagGuard::matches([Zero, Zero, Ignore, Ignore]);
        dev.main
            .begin(ranks_dm.view())
            .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
            .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Greater(15),
                Cmp::Equal(7),
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(inactive, i32::MIN).rf(TagGuard::all(), &elig_vrf),
            )
            .vector_final()
            .commit_trim::<m![GrpPad % 8]>()
            .commit()
    } else {
        dev.main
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
            .commit()
    };
    drop(elig_vrf);

    axes![CandRival = 24, PickFlit = 8];
    let elig_r_vrf: VrfTensor<i32, Chips, Cl, IdxSl, m![CandRival]> = dev
        .sub
        .begin(unsafe { eligible.view().reshape::<Chips, Cl, IdxSl, m![CandRival]>() })
        .fetch::<m![CandRival / 8], m![CandRival % 8]>()
        .collect::<m![CandRival / 8], m![CandRival % 8]>()
        .to_vrf();
    let pairs: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad / 8, CandRival, GrpPad % 8]> = dev
        .main
        .begin(eligible.view())
        .fetch::<m![GrpPad / 8, CandRival], m![GrpPad % 8]>()
        .collect::<m![GrpPad / 8, CandRival], m![GrpPad % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxpSat, &elig_r_vrf)
        .vector_final()
        .commit_trim::<m![GrpPad % 8]>()
        .commit();
    drop(eligible);
    drop(elig_r_vrf);

    let top_rank: DmTensor<i32, Chips, Cl, IdxSl, m![GrpPad]> = dev
        .main
        .begin(pairs.view())
        .fetch::<m![GrpPad / 8, CandRival], m![GrpPad % 8]>()
        .collect::<m![GrpPad / 8, CandRival], m![GrpPad % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
        .vector_narrow_split::<m![GrpPad / 8, CandRival, GrpPad % 8 / 4], m![GrpPad % 4]>()
        .vector_intra_slice_reduce::<CandRival, m![GrpPad / 8, GrpPad % 8 / 4], m![GrpPad % 4]>(
            IntraSliceReduceOpI32::AddSat,
        )
        .vector_widen_concat::<m![GrpPad / 8], m![GrpPad % 8]>()
        .vector_final()
        .commit_trim::<m![GrpPad % 8]>()
        .commit();
    drop(pairs);

    let picked_flit: DmTensor<i32, Chips, Cl, IdxSl, m![1, GrpPad % 8]> = dev
        .main
        .begin(top_rank.view())
        .fetch::<m![GrpPad / 8], m![GrpPad % 8]>()
        .collect::<m![GrpPad / 8], m![GrpPad % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(TopBlocks4::SIZE as i32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(MATCHED, &off_vrf))
        .vector_filter::<m![1]>(MATCHED)
        .vector_final()
        .commit_trim::<m![GrpPad % 8]>()
        .commit();
    drop(top_rank);
    drop(off_vrf);

    let gathered: DmTensor<i32, Chips, Cl, SelSl, m![IdxGrp, TopBlocks4 # 8]> = dev
        .sub
        .begin(unsafe {
            picked_flit
                .view()
                .reshape::<Chips, Cl, IdxSl, m![TopBlocks4 # 8]>()
        })
        .fetch::<m![1], m![TopBlocks4 # 8]>()
        .switch::<SelSl, m![IdxGrp]>(SwitchConfig::Broadcast1 {
            slice1: 4,
            slice0: 1,
        })
        .collect::<m![IdxGrp], m![TopBlocks4 # 8]>()
        .commit_trim::<m![TopBlocks4 # 8]>()
        .commit();
    drop(picked_flit);

    let packed_half: DmTensor<i32, Chips, Cl, SelSl, m![IdxGrp / 2, TopBlocks4, IdxGrp % 2]> = dev
        .main
        .begin(gathered.view())
        .fetch::<m![IdxGrp / 2, IdxGrp % 2], m![TopBlocks4 # 8]>()
        .collect::<m![IdxGrp / 2, IdxGrp % 2], m![TopBlocks4 # 8]>()
        .transpose::<m![IdxGrp / 2, TopBlocks4], m![IdxGrp % 2 # 8]>()
        .commit_trim::<m![IdxGrp % 2]>()
        .commit();
    drop(gathered);
    let packed: DmTensor<i32, Chips, Cl, SelSl, m![TopBlocks4, IdxGrp / 2, IdxGrp % 2]> = dev
        .main
        .begin(packed_half.view())
        .fetch::<m![TopBlocks4, IdxGrp / 2], m![IdxGrp % 2]>()
        .collect::<m![TopBlocks4, IdxGrp / 2], m![IdxGrp % 2 # 8]>()
        .commit_trim::<m![IdxGrp % 2]>()
        .commit();
    drop(packed_half);

    // Coalesce 16 rows/slice so each block writes a contiguous 256-B HBM3 burst (0 RMW cliff).
    type BurstSl = m![Rw % 64 / 16, 1 # 64];
    let burst: DmTensor<i32, Chips, Cl, BurstSl, m![TopBlocks4, Rw % 16, Kblk / 32]> = dev
        .sub
        .begin(unsafe {
            packed
                .view()
                .reshape::<Chips, Cl, m![Rw % 64 / 16, Rw % 16, 1 # 4], m![TopBlocks4, Kblk / 32]>()
        })
        .fetch::<m![TopBlocks4], m![Kblk / 32]>()
        .switch::<BurstSl, m![TopBlocks4, Rw % 16]>(SwitchConfig::Broadcast1 {
            slice1: 16,
            slice0: 4,
        })
        .collect::<m![TopBlocks4, Rw % 16], m![Kblk / 32 # 8]>()
        .commit_trim::<m![Kblk / 32]>()
        .commit();
    drop(packed);
    let out_blk: DmTensor<i32, Chips, Cl, BurstSl, m![MaxBlocks = 4, Rw % 16, Kblk / 32]> =
        unsafe { burst.reshape() };
    out_blk.view().to_hbm_view(
        &mut dev.tdma,
        out_offsets
            .view_mut()
            .tile::<
                m![MaxRows / 128],
                1,
                m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks, Rw, Kblk / 32],
            >(w)
            .tile::<
                m![MaxBlocks],
                4,
                m![MaxRows / 128 = 1 #{!} (MaxRows / 128), MaxBlocks = 4 #{!} MaxBlocks, Rw, Kblk / 32],
            >(1),
    );
}
