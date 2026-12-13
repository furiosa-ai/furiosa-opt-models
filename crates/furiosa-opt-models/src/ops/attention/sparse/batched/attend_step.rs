//! Per-block online-softmax attention step with fused max/sum reduction and hidden `v_trf`
//! for [`SparseAttend`](super::SparseAttend).

use furiosa_opt_std::prelude::*;

use super::attend_out::stage_qk;
use super::{ATTN_P_SCALE, AttnRedSl, AttnSl, Cl, Kblk, KvLandSl, Pair2, ScoreRedSl};
use crate::ops::pointwise::cast::Finite;

pub(crate) type QTile<H, Hd, C> = DmTensor<f8e4m3, C, Cl, AttnSl<Hd>, m![H, Hd % 128]>;
pub(crate) type KvTile<Hd, C> = DmTensor<f8e4m3, C, Cl, KvLandSl<Hd>, m![Kblk % 64, Hd % 256]>;
pub(crate) type MaskTile<C> = DmTensor<f32, C, Cl, ScoreRedSl, m![Kblk % 32]>;
pub(super) type StatTile<H, C> = DmTensor<f32, C, Cl, AttnRedSl, m![H, 1 # 8]>;
pub(super) type AccTile<H, Hd, C> = DmTensor<f32, C, Cl, AttnSl<Hd>, m![H, Hd % 128]>;

#[allow(clippy::too_many_arguments)]
fn softmax_pv<Heads: AxisName, HeadDim: AxisName, Chips: M + 'static>(
    dev: &mut Device,
    s_red: DmTensor<f32, Chips, Cl, ScoreRedSl, m![Heads, Kblk % 32]>,
    v_trf: TrfTensor<
        f8e4m3,
        Chips,
        Cl,
        AttnSl<HeadDim>,
        m![HeadDim % 8],
        m![HeadDim % 128 / 8, Kblk],
    >,
    m_prev: &StatTile<Heads, Chips>,
) -> (
    StatTile<Heads, Chips>,
    StatTile<Heads, Chips>,
    VrfTensor<f32, Chips, Cl, AttnRedSl, m![Heads, 1 # 8]>,
    VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]>,
    VrfTensor<f32, Chips, Cl, AttnRedSl, m![Heads, 1 # 8]>,
    AccTile<Heads, HeadDim, Chips>,
) {
    let m_prev_vrf: VrfTensor<f32, Chips, Cl, AttnRedSl, m![Heads, 1 # 8]> = dev
        .sub
        .begin(m_prev.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    let m_part: DmTensor<f32, Chips, Cl, ScoreRedSl, m![Heads, 1 # 8]> = dev
        .main
        .begin(s_red.view())
        .fetch::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
        .collect::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Kblk % 32 / 4], m![Kblk % 4]>()
        .vector_intra_slice_reduce::<Kblk, m![Heads], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let m_new: StatTile<Heads, Chips> = dev
        .main
        .begin(m_part.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<AttnRedSl, m![Heads]>(InterSliceReduceOpF32::Max)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &m_prev_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(m_part);
    drop(m_prev_vrf);

    let m_score_vrf: VrfTensor<f32, Chips, Cl, ScoreRedSl, m![Heads, 1 # 8]> = dev
        .sub
        .begin(unsafe {
            m_new
                .view()
                .reshape::<Chips, Cl, ScoreRedSl, m![Heads, 1 # 8]>()
        })
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    let m_new_vrf: VrfTensor<f32, Chips, Cl, AttnRedSl, m![Heads, 1 # 8]> = dev
        .sub
        .begin(m_new.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    let p_red: DmTensor<f8e4m3, Chips, Cl, ScoreRedSl, m![Heads, Kblk % 32]> = dev
        .main
        .begin(s_red.view())
        .fetch::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
        .collect::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Kblk % 32 / 4], m![Kblk % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &m_score_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_P_SCALE)
        .vector_widen_concat::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 0.0_f32)
        .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
        .vector_final()
        .cast::<f8e4m3, m![Kblk % 8 # 32]>()
        .commit_trim::<m![Kblk % 8]>()
        .commit();
    drop(s_red);
    drop(m_score_vrf);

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

    let alpha_dm: StatTile<Heads, Chips> = dev
        .main
        .begin(m_prev.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &m_new_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(m_new_vrf);

    let bsum_part: DmTensor<f32, Chips, Cl, ScoreRedSl, m![Heads, 1 # 8]> = dev
        .main
        .begin(p_red.view())
        .fetch::<m![Heads, Kblk % 32 / 32], m![Kblk % 32]>()
        .fetch_cast::<f32>()
        .collect::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Kblk % 32 / 4], m![Kblk % 4]>()
        .vector_intra_slice_reduce::<Kblk, m![Heads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(p_red);
    let blk_sum: StatTile<Heads, Chips> = dev
        .main
        .begin(bsum_part.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<AttnRedSl, m![Heads]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(bsum_part);
    let alpha_red: VrfTensor<f32, Chips, Cl, AttnRedSl, m![Heads, 1 # 8]> = dev
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    let alpha_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
        .sub
        .begin(unsafe {
            alpha_dm
                .view()
                .reshape::<Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]>()
        })
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    let bsum_vrf: VrfTensor<f32, Chips, Cl, AttnRedSl, m![Heads, 1 # 8]> = dev
        .sub
        .begin(blk_sum.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    drop(blk_sum);

    let pv_dm: AccTile<Heads, HeadDim, Chips> = dev
        .main
        .begin(p_full.view())
        .fetch::<m![Heads, Kblk / 32], m![Kblk % 32]>()
        .collect::<m![Heads, Kblk / 32], m![Kblk % 32]>()
        .contract_outer::<m![Heads, Kblk / 64, HeadDim % 128 / 8], m![Kblk % 64], _, _, _>(&v_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Heads, HeadDim % 128 / 8]>()
        .contract_lane::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![HeadDim % 8]>()
        .commit();
    drop(v_trf);
    drop(p_full);
    (m_new, alpha_dm, alpha_red, alpha_vrf, bsum_vrf, pv_dm)
}

/// First 128-key block: skips `acc_num` zeroing and `acc_next` merge (`acc = pv_dm`).
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_first<Heads: AxisName, HeadDim: AxisName, Chips: M + 'static>(
    dev: &mut Device,
    q_cur: &QTile<Heads, HeadDim, Chips>,
    qk_scale: f32,
    kvd: &KvTile<HeadDim, Chips>,
    md: &MaskTile<Chips>,
    sink_init: &StatTile<Heads, Chips>,
) -> (
    StatTile<Heads, Chips>,
    StatTile<Heads, Chips>,
    AccTile<Heads, HeadDim, Chips>,
) {
    let (s_red, v_trf) = stage_qk(dev, q_cur, qk_scale, kvd, md);
    let (m_new, alpha_dm, alpha_red, alpha_vrf, bsum_vrf, pv_dm) =
        softmax_pv(dev, s_red, v_trf, sink_init);
    drop(alpha_red);
    drop(alpha_vrf);
    let l_next: StatTile<Heads, Chips> = dev
        .main
        .begin(alpha_dm.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ATTN_P_SCALE)
        .vector_fp_binary(FpBinaryOp::AddF, &bsum_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(alpha_dm);
    drop(bsum_vrf);
    (m_new, l_next, pv_dm)
}

/// Subsequent 128-key online-softmax block update `(m_acc, l_acc, acc_num)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_block<Heads: AxisName, HeadDim: AxisName, Chips: M + 'static>(
    dev: &mut Device,
    q_cur: &QTile<Heads, HeadDim, Chips>,
    qk_scale: f32,
    kvd: &KvTile<HeadDim, Chips>,
    md: &MaskTile<Chips>,
    m_acc: StatTile<Heads, Chips>,
    l_acc: StatTile<Heads, Chips>,
    acc_num: AccTile<Heads, HeadDim, Chips>,
) -> (
    StatTile<Heads, Chips>,
    StatTile<Heads, Chips>,
    AccTile<Heads, HeadDim, Chips>,
) {
    let (s_red, v_trf) = stage_qk(dev, q_cur, qk_scale, kvd, md);
    let (m_new, alpha_dm, alpha_red, alpha_vrf, bsum_vrf, pv_dm) =
        softmax_pv(dev, s_red, v_trf, &m_acc);
    drop(m_acc);
    drop(alpha_dm);

    let l_next: StatTile<Heads, Chips> = dev
        .main
        .begin(l_acc.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_red)
        .vector_fp_binary(FpBinaryOp::AddF, &bsum_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(l_acc);
    drop(alpha_red);
    drop(bsum_vrf);
    let acc_next: AccTile<Heads, HeadDim, Chips> = dev
        .main
        .begin_interleaved::<Pair2, _, _, _, _, _>(acc_num.view(), pv_dm.view())
        .fetch::<m![Heads, Pair2, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .collect::<m![Heads, Pair2, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Pair2, m![Heads, HeadDim % 128 / 8]>()
        .vector_narrow_split::<m![Heads, HeadDim % 128 / 4], m![HeadDim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf, ())
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .vector_final()
        .commit_trim::<m![HeadDim % 8]>()
        .commit();
    drop(alpha_vrf);
    drop(acc_num);
    drop(pv_dm);
    (m_new, l_next, acc_next)
}
