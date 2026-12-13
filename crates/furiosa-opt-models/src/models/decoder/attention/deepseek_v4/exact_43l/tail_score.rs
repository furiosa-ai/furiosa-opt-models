//! Per-tile scalar-FP8 logit contraction and `HeadRedSl` `(max, rev_id)` scorer for `VocabShard`.

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::tail::{Exact43TailWeights, TailLane, VocabTile};
use super::tail_head::{HeadCl, HeadRedSl, HeadWave, WTileDm, XTileTrf};
use super::types::C4Hidden;

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const UNMATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

#[allow(clippy::too_many_arguments)]
pub(super) fn score_tile_red(
    dev: &mut Device,
    tail: &Exact43TailWeights,
    apply_mask: bool,
    w_cur: &WTileDm,
    x_trf: &XTileTrf,
    sc_dm: &DmTensor<f32, Chips, HeadCl, HeadRedSl, m![1 # 8]>,
    rev0_dm: &DmTensor<i32, Chips, HeadCl, HeadRedSl, m![VocabTile % 256, HeadWave % 8]>,
    tile_off_dm: &mut DmTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]>,
) -> (
    DmTensor<f32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]>,
    DmTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]>,
) {
    let sc_vrf: VrfTensor<f32, Chips, HeadCl, HeadRedSl, m![1 # 8]> = dev
        .sub
        .begin(sc_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let mut logits: DmTensor<f32, Chips, HeadCl, HeadRedSl, m![VocabTile % 256, HeadWave % 8]> = dev
        .main
        .begin(w_cur.view())
        .fetch::<m![VocabTile % 512, C4Hidden % 64 / 32], m![C4Hidden % 32]>()
        .collect::<m![VocabTile % 512, C4Hidden % 64 / 32], m![C4Hidden % 32]>()
        .contract_outer::<
            m![VocabTile % 512, C4Hidden % 64 / 64, HeadWave % 256 / 8],
            m![C4Hidden % 64],
            _,
            _,
            _,
        >(x_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![VocabTile % 512, HeadWave % 256 / 8]>()
        .contract_lane::<m![VocabTile % 512, HeadWave % 256 / 8], m![HeadWave % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<HeadRedSl, m![VocabTile % 256]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![VocabTile % 256, HeadWave % 8 / 4], m![HeadWave % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sc_vrf)
        .vector_widen_concat::<m![VocabTile % 256], m![HeadWave % 8]>()
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();
    drop(sc_vrf);

    if apply_mask {
        let mask_dm: DmTensor<f32, Chips, HeadCl, HeadRedSl, m![VocabTile % 256, HeadWave % 8]> = unsafe {
            tail.head_mask
                .view()
                .to_dm::<HeadCl, HeadRedSl, m![VocabTile % 256, TailLane]>(&mut dev.tdma)
                .reshape()
        };
        let mask_vrf: VrfTensor<f32, Chips, HeadCl, HeadRedSl, m![VocabTile % 256, HeadWave % 8]> =
            dev.sub
                .begin(mask_dm.view())
                .fetch::<m![VocabTile % 256], m![HeadWave % 8]>()
                .collect::<m![VocabTile % 256], m![HeadWave % 8]>()
                .to_vrf();
        drop(mask_dm);
        logits = dev
            .main
            .begin(logits.view())
            .fetch::<m![VocabTile % 256], m![HeadWave % 8]>()
            .collect::<m![VocabTile % 256], m![HeadWave % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![VocabTile % 256, HeadWave % 8 / 4], m![HeadWave % 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
            .vector_widen_concat::<m![VocabTile % 256], m![HeadWave % 8]>()
            .vector_final()
            .commit_trim::<m![HeadWave % 8]>()
            .commit();
        drop(mask_vrf);
    }

    let p_max: DmTensor<f32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .main
        .begin(logits.view())
        .fetch::<m![VocabTile % 256], m![HeadWave % 8]>()
        .collect::<m![VocabTile % 256], m![HeadWave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![VocabTile % 256, HeadWave % 8 / 4], m![HeadWave % 4]>()
        .vector_intra_slice_reduce::<VocabTile, m![HeadWave % 8 / 4], m![HeadWave % 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_concat::<m![1], m![HeadWave % 8]>()
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();

    let p_max_vrf: VrfTensor<f32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .sub
        .begin(p_max.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .to_vrf();

    let diff: DmTensor<f32, Chips, HeadCl, HeadRedSl, m![VocabTile % 256, HeadWave % 8]> = dev
        .main
        .begin(logits.view())
        .fetch::<m![VocabTile % 256], m![HeadWave % 8]>()
        .collect::<m![VocabTile % 256], m![HeadWave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![VocabTile % 256, HeadWave % 8 / 4], m![HeadWave % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &p_max_vrf)
        .vector_widen_concat::<m![VocabTile % 256], m![HeadWave % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 0.0_f32)
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();
    drop(logits);
    drop(p_max_vrf);

    let rev_vrf: VrfTensor<i32, Chips, HeadCl, HeadRedSl, m![VocabTile % 256, HeadWave % 8]> = dev
        .sub
        .begin(rev0_dm.view())
        .fetch::<m![VocabTile % 256], m![HeadWave % 8]>()
        .collect::<m![VocabTile % 256], m![HeadWave % 8]>()
        .to_vrf();

    let p_rev0: DmTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .main
        .begin(diff.view())
        .fetch::<m![VocabTile % 256], m![HeadWave % 8]>()
        .collect::<m![VocabTile % 256], m![HeadWave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Equal(0.0_f32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &rev_vrf),
        )
        .vector_narrow_split::<m![VocabTile % 256, HeadWave % 8 / 4], m![HeadWave % 4]>()
        .vector_intra_slice_reduce::<VocabTile, m![HeadWave % 8 / 4], m![HeadWave % 4]>(
            IntraSliceReduceOpI32::Max,
        )
        .vector_widen_concat::<m![1], m![HeadWave % 8]>()
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();
    drop(diff);
    drop(rev_vrf);

    let off_vrf: VrfTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .sub
        .begin(tile_off_dm.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .to_vrf();
    let p_rev: DmTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .main
        .begin(p_rev0.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &off_vrf)
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();
    drop(p_rev0);
    drop(off_vrf);
    *tile_off_dm = dev
        .main
        .begin(tile_off_dm.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, VocabTile::SIZE as i32)
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();
    (p_max, p_rev)
}
