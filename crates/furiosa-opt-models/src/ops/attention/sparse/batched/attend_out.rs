//! In-DM `128`-block FP8 output quantizer for [`SparseAttend`](super::SparseAttend).

use furiosa_opt_std::prelude::*;

use super::attend_step::{AccTile, QTile, StatTile};
use super::{AttnSl, Cl, INV_FP8_MAX, MAG_MASK, Rw, SCALE_FLOOR, ScoreRedSl};
use crate::ops::pointwise::cast::Finite;

pub(super) fn init_wave<Heads: AxisName, HeadDim: AxisName, Chips: M + 'static>(
    dev: &mut Device,
    q_cur: &QTile<Heads, HeadDim, Chips>,
    qs_cur: &DmTensor<f32, Chips, Cl, ScoreRedSl, m![Heads]>,
    sink_init: &StatTile<Heads, HeadDim, Chips>,
    base_qk_scale: f32,
) -> (
    VrfTensor<f32, Chips, Cl, ScoreRedSl, m![Heads, 1 # 8]>,
    StatTile<Heads, HeadDim, Chips>,
    StatTile<Heads, HeadDim, Chips>,
    AccTile<Heads, HeadDim, Chips>,
) {
    let qs_sc: DmTensor<f32, Chips, Cl, ScoreRedSl, m![Heads, 1 # 8]> = dev
        .main
        .begin(qs_cur.view())
        .fetch::<m![Heads / 8], m![Heads % 8]>()
        .collect::<m![Heads / 8], m![Heads % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads / 4], m![Heads % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), base_qk_scale)
        .vector_widen_concat::<m![Heads / 8], m![Heads % 8]>()
        .vector_final()
        .transpose::<m![Heads / 8, Heads % 8], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let qk_scale_vrf: VrfTensor<f32, Chips, Cl, ScoreRedSl, m![Heads, 1 # 8]> = dev
        .sub
        .begin(qs_sc.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    drop(qs_sc);
    let m_acc: StatTile<Heads, HeadDim, Chips> = dev
        .main
        .begin(sink_init.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let l_acc: StatTile<Heads, HeadDim, Chips> = dev
        .main
        .begin(sink_init.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
        .vector_clip(ClipBinaryOpF32::Add, 1.0_f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let acc_num: AccTile<Heads, HeadDim, Chips> = dev
        .main
        .begin(q_cur.view())
        .fetch::<m![Heads, HeadDim % 128 / 32], m![HeadDim % 32]>()
        .fetch_cast::<f32>()
        .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
        .vector_final()
        .commit_trim::<m![HeadDim % 8]>()
        .commit();
    (qk_scale_vrf, m_acc, l_acc, acc_num)
}

/// Quantizes `acc_num * inv_l_vrf` in DM into `256-B` burst grouped FP8 codes and scales.
#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_out<
    Heads: AxisName,
    HeadDim: AxisName,
    Groups: AxisName,
    Chips: M + 'static,
    QDst: M,
    SDst: M,
>(
    dev: &mut Device,
    acc_num: AccTile<Heads, HeadDim, Chips>,
    inv_l_vrf: &VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]>,
    q_dst: HbmTensorViewMut<'_, f8e4m3, Chips, QDst>,
    s_dst: HbmTensorViewMut<'_, f32, Chips, SDst>,
) {
    type QBurstSl<H, Hd> = m![Rw % 64, Hd / 256, H % 2];
    type ScSl1<H, Hd> = m![Rw % 64 / 8, H % 8, Hd / 128];
    type ScSl2<H, Hd> = m![H / 8, H % 8, Hd / 128];

    let sc_row: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
        .main
        .begin(acc_num.view())
        .fetch::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAG_MASK)
        .vector_narrow_split::<m![Heads, HeadDim % 128 / 4], m![HeadDim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_l_vrf)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), INV_FP8_MAX)
        .vector_intra_slice_reduce::<HeadDim, m![Heads], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, SCALE_FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let q_mul_dm: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
        .main
        .begin(sc_row.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_l_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let q_mul_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
        .sub
        .begin(q_mul_dm.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    drop(q_mul_dm);

    let q_dm: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> = dev
        .main
        .begin(acc_num.view())
        .fetch::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, HeadDim % 128 / 4], m![HeadDim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &q_mul_vrf)
        .vector_widen_concat::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
        .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
        .vector_final()
        .cast::<f8e4m3, m![HeadDim % 8 # 32]>()
        .commit_trim::<m![HeadDim % 8]>()
        .commit();
    drop(acc_num);
    drop(q_mul_vrf);

    let q_burst: DmTensor<
        f8e4m3,
        Chips,
        Cl,
        QBurstSl<Heads, HeadDim>,
        m![Heads / 2, HeadDim % 256],
    > = dev
        .sub
        .begin(q_dm.view())
        .fetch::<m![Heads / 2, Heads % 2, HeadDim % 128 / 64], m![HeadDim % 64]>()
        .switch::<QBurstSl<Heads, HeadDim>, m![Heads / 2, HeadDim % 128 / 64, HeadDim % 256 / 128]>(
            SwitchConfig::InterTranspose {
                slice1: 2,
                slice0: 1,
                time0: 2,
            },
        )
        .collect::<m![
            Heads / 2,
            HeadDim % 128 / 64,
            HeadDim % 256 / 128,
            HeadDim % 64 / 32
        ], m![HeadDim % 32]>()
        .commit_trim::<m![HeadDim % 32]>()
        .commit();
    drop(q_dm);
    q_burst.view().to_hbm_view(&mut dev.tdma, q_dst);
    drop(q_burst);

    let sc_grp: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads % 8, Heads / 8]> = dev
        .main
        .begin(sc_row.view())
        .fetch::<m![Heads % 8, Heads / 8], m![1 # 8]>()
        .collect::<m![Heads % 8, Heads / 8], m![1 # 8]>()
        .transpose::<m![Heads % 8, Heads / 8 / 2], m![Heads / 8 % 2 # 8]>()
        .commit_trim::<m![Heads / 8 % 2]>()
        .commit();
    drop(sc_row);

    let sc_s1: DmTensor<f32, Chips, Cl, ScSl1<Heads, HeadDim>, m![Rw % 8, Heads / 8]> = dev
        .sub
        .begin(sc_grp.view())
        .fetch::<m![Heads % 8], m![Heads / 8]>()
        .switch::<ScSl1<Heads, HeadDim>, m![Rw % 8]>(SwitchConfig::InterTranspose {
            slice1: 8,
            slice0: 4,
            time0: 1,
        })
        .collect::<m![Rw % 8], m![Heads / 8]>()
        .commit_trim::<m![Heads / 8]>()
        .commit();
    drop(sc_grp);

    let sc_t: DmTensor<f32, Chips, Cl, ScSl1<Heads, HeadDim>, m![Heads / 8, Rw % 8]> = dev
        .main
        .begin(sc_s1.view())
        .fetch::<m![Rw % 8], m![Heads / 8]>()
        .collect::<m![Rw % 8], m![Heads / 8]>()
        .transpose::<m![Rw % 8 / 2, Heads / 8], m![Rw % 2 # 8]>()
        .commit_trim::<m![Rw % 2]>()
        .commit();
    drop(sc_s1);

    let sc_burst: DmTensor<f32, Chips, Cl, ScSl2<Heads, HeadDim>, m![Rw % 64]> = dev
        .sub
        .begin(sc_t.view())
        .fetch::<m![Heads / 8], m![Rw % 8]>()
        .switch::<ScSl2<Heads, HeadDim>, m![Rw % 64 / 8]>(SwitchConfig::InterTranspose {
            slice1: 8,
            slice0: 32,
            time0: 1,
        })
        .collect::<m![Rw % 64 / 8], m![Rw % 8]>()
        .commit_trim::<m![Rw % 8]>()
        .commit();
    drop(sc_t);
    let _ = Groups::SIZE;
    sc_burst.view().to_hbm_view(&mut dev.tdma, s_dst);
}
