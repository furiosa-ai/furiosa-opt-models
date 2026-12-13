//! Tie-breaking `(max, rev_id)` pair reduction and scalar `HeadRedSl` DM tile merge for `VocabShard`.

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use super::super::Chips;
use super::tail_head::{HeadCl, HeadRedSl, HeadWave};

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const UNMATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

pub(super) fn reduce_pair<Sl: M, Red: AxisName, G: M>(
    dev: &mut Device,
    vals: DmTensor<f32, Chips, HeadCl, Sl, m![{ G }, HeadWave % 8]>,
    revs: DmTensor<i32, Chips, HeadCl, Sl, m![{ G }, HeadWave % 8]>,
) -> (
    DmTensor<f32, Chips, HeadCl, Sl, m![HeadWave % 8]>,
    DmTensor<i32, Chips, HeadCl, Sl, m![HeadWave % 8]>,
) {
    let best_v: DmTensor<f32, Chips, HeadCl, Sl, m![HeadWave % 8]> = dev
        .main
        .begin(vals.view())
        .fetch::<G, m![HeadWave % 8]>()
        .collect::<G, m![HeadWave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ G }, HeadWave % 8 / 4], m![HeadWave % 4]>()
        .vector_intra_slice_reduce::<Red, m![HeadWave % 8 / 4], m![HeadWave % 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_concat::<m![1], m![HeadWave % 8]>()
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();

    let best_v_vrf: VrfTensor<f32, Chips, HeadCl, Sl, m![HeadWave % 8]> = dev
        .sub
        .begin(best_v.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .to_vrf();
    let revs_vrf: VrfTensor<i32, Chips, HeadCl, Sl, m![{ G }, HeadWave % 8]> = dev
        .sub
        .begin(revs.view())
        .fetch::<G, m![HeadWave % 8]>()
        .collect::<G, m![HeadWave % 8]>()
        .to_vrf();
    drop(revs);

    let diff: DmTensor<f32, Chips, HeadCl, Sl, m![{ G }, HeadWave % 8]> = dev
        .main
        .begin(vals.view())
        .fetch::<G, m![HeadWave % 8]>()
        .collect::<G, m![HeadWave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ G }, HeadWave % 8 / 4], m![HeadWave % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &best_v_vrf)
        .vector_widen_concat::<G, m![HeadWave % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 0.0_f32)
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();
    drop(vals);
    drop(best_v_vrf);

    let best_r: DmTensor<i32, Chips, HeadCl, Sl, m![HeadWave % 8]> = dev
        .main
        .begin(diff.view())
        .fetch::<G, m![HeadWave % 8]>()
        .collect::<G, m![HeadWave % 8]>()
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
            Branched::imm(UNMATCHED, i32::MIN).rf(MATCHED, &revs_vrf),
        )
        .vector_narrow_split::<m![{ G }, HeadWave % 8 / 4], m![HeadWave % 4]>()
        .vector_intra_slice_reduce::<Red, m![HeadWave % 8 / 4], m![HeadWave % 4]>(
            IntraSliceReduceOpI32::Max,
        )
        .vector_widen_concat::<m![1], m![HeadWave % 8]>()
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();
    drop(diff);
    drop(revs_vrf);
    (best_v, best_r)
}

pub(super) fn merge_red_dm(
    dev: &mut Device,
    acc_m: DmTensor<f32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]>,
    acc_r: DmTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]>,
    p_max: DmTensor<f32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]>,
    p_rev: DmTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]>,
) -> (
    DmTensor<f32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]>,
    DmTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]>,
) {
    let pm_vrf: VrfTensor<f32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .sub
        .begin(p_max.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .to_vrf();
    let pr_vrf: VrfTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .sub
        .begin(p_rev.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .to_vrf();
    drop(p_max);
    drop(p_rev);

    let prev_r_vrf: VrfTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .sub
        .begin(acc_r.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .to_vrf();
    drop(acc_r);

    let diff: DmTensor<f32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .main
        .begin(acc_m.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![HeadWave % 8 / 4], m![HeadWave % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &pm_vrf)
        .vector_widen_concat::<m![1], m![HeadWave % 8]>()
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();

    let new_m: DmTensor<f32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .main
        .begin(acc_m.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &pm_vrf)
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();
    drop(acc_m);
    drop(pm_vrf);

    // Increasing vocab order means later tiles strictly decrease rev_id: replace only on diff < 0.
    let new_r: DmTensor<i32, Chips, HeadCl, HeadRedSl, m![HeadWave % 8]> = dev
        .main
        .begin(diff.view())
        .fetch::<m![1], m![HeadWave % 8]>()
        .collect::<m![1], m![HeadWave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0_f32),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(MATCHED, &pr_vrf))
        .vector_fxp(FxpBinaryOp::AddFxp, Branched::rf(UNMATCHED, &prev_r_vrf))
        .vector_final()
        .commit_trim::<m![HeadWave % 8]>()
        .commit();
    drop(diff);
    drop(pr_vrf);
    drop(prev_r_vrf);
    (new_m, new_r)
}
