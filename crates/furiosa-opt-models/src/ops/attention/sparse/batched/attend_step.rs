//! Per-block online-softmax attention step with canonical `[Kblk / 64, Kblk % 64]` layout
//! and `16-B` V-transpose for [`SparseAttend`](super::SparseAttend).

use furiosa_opt_std::prelude::*;

use super::{
    ATTN_P_SCALE, AttnRedSl, AttnSl, Cl, INV_ATTN_P_SCALE, Kblk, KvLandSl, Pair2, ScoreRedSl,
};
use crate::ops::pointwise::cast::Finite;

pub(super) type QTile<H, Hd, C> = DmTensor<f8e4m3, C, Cl, AttnSl<Hd>, m![H, Hd % 128]>;
pub(super) type KvTile<Hd, C> = DmTensor<f8e4m3, C, Cl, KvLandSl<Hd>, m![Kblk % 64, Hd % 256]>;
pub(super) type MaskTile<C> = DmTensor<f32, C, Cl, ScoreRedSl, m![Kblk % 32]>;
pub(super) type StatTile<H, Hd, C> = DmTensor<f32, C, Cl, AttnSl<Hd>, m![H, 1 # 8]>;
pub(super) type AccTile<H, Hd, C> = DmTensor<f32, C, Cl, AttnSl<Hd>, m![H, Hd % 128]>;

/// Executes one 128-key online-softmax block update `(m_acc, l_acc, acc_num)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend_block<Heads: AxisName, HeadDim: AxisName, Chips: M + 'static>(
    dev: &mut Device,
    q_cur: &QTile<Heads, HeadDim, Chips>,
    qk_scale_vrf: &VrfTensor<f32, Chips, Cl, ScoreRedSl, m![Heads, 1 # 8]>,
    kvd: &KvTile<HeadDim, Chips>,
    md: &MaskTile<Chips>,
    m_acc: StatTile<Heads, HeadDim, Chips>,
    l_acc: StatTile<Heads, HeadDim, Chips>,
    acc_num: AccTile<Heads, HeadDim, Chips>,
) -> (
    StatTile<Heads, HeadDim, Chips>,
    StatTile<Heads, HeadDim, Chips>,
    AccTile<Heads, HeadDim, Chips>,
) {
    let kv_split = unsafe {
        kvd.view().reshape::<
            Chips,
            Cl,
            KvLandSl<HeadDim>,
            m![Kblk % 64, HeadDim % 256 / 128, HeadDim % 128],
        >()
    };
    let kv_raw: DmTensor<
        f8e4m3,
        Chips,
        Cl,
        AttnSl<HeadDim>,
        m![HeadDim % 128 / 64, Kblk / 64, Kblk % 64, HeadDim % 64],
    > = dev
        .sub
        .begin(kv_split)
        .fetch::<m![HeadDim % 128 / 64, Kblk % 64, HeadDim % 256 / 128], m![HeadDim % 64]>()
        .switch::<AttnSl<HeadDim>, m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64]>(
            SwitchConfig::InterTranspose {
                slice1: 2,
                slice0: 1,
                time0: 1,
            },
        )
        .collect::<
            m![HeadDim % 128 / 64, Kblk % 64, Kblk / 64, HeadDim % 64 / 32],
            m![HeadDim % 32],
        >()
        .commit_trim::<m![HeadDim % 32]>()
        .commit();
    let kv_cur: DmTensor<
        f8e4m3,
        Chips,
        Cl,
        AttnSl<HeadDim>,
        m![HeadDim % 128 / 64, Kblk, HeadDim % 64],
    > = unsafe { kv_raw.reshape() };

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
        .fetch::<m![HeadDim % 128 / 64, HeadDim % 64 / 16, Kblk], m![HeadDim % 16 # 32]>()
        .collect::<m![HeadDim % 128 / 16, Kblk], m![HeadDim % 16 # 32]>()
        .transpose::<m![HeadDim % 128 / 16, Kblk / 8, HeadDim % 16], m![Kblk % 8 # 32]>()
        .commit_trim::<m![Kblk % 8]>()
        .commit();
    drop(kv_cur);

    let mask_vrf: VrfTensor<f32, Chips, Cl, ScoreRedSl, m![Kblk % 32]> = dev
        .sub
        .begin(md.view())
        .fetch::<m![Kblk % 32 / 8], m![Kblk % 8]>()
        .collect::<m![Kblk % 32 / 8], m![Kblk % 8]>()
        .to_vrf();

    let s_red: DmTensor<f32, Chips, Cl, ScoreRedSl, m![Heads, Kblk % 32]> = dev
        .main
        .begin(q_cur.view())
        .fetch::<m![Heads, HeadDim % 128 / 32], m![HeadDim % 32]>()
        .collect::<m![Heads, HeadDim % 128 / 32], m![HeadDim % 32]>()
        .contract_outer::<m![Heads, HeadDim % 128 / 64, Kblk / 8], m![HeadDim % 64], _, _, _>(
            &k_trf,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![Heads, Kblk / 8]>()
        .contract_lane::<m![Heads, Kblk / 8], m![Kblk % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<ScoreRedSl, m![Heads, Kblk % 32 / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Kblk % 32 / 4], m![Kblk % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), qk_scale_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
        .vector_final()
        .commit_trim::<m![Kblk % 8]>()
        .commit();
    drop(k_trf);
    drop(mask_vrf);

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
    let m_blk_red: DmTensor<f32, Chips, Cl, AttnRedSl, m![Heads, 1 # 8]> = dev
        .main
        .begin(m_part.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<AttnRedSl, m![Heads]>(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(m_part);
    let m_blk_bc: StatTile<Heads, HeadDim, Chips> = unsafe { m_blk_red.reshape() };
    let m_blk_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
        .sub
        .begin(m_blk_bc.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    drop(m_blk_bc);

    let m_new: StatTile<Heads, HeadDim, Chips> = dev
        .main
        .begin(m_acc.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, &m_blk_vrf)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(m_blk_vrf);
    let m_new_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
        .sub
        .begin(m_new.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    let alpha_dm: StatTile<Heads, HeadDim, Chips> = dev
        .main
        .begin(m_acc.view())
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
    drop(m_acc);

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

    let blk_sum: StatTile<Heads, HeadDim, Chips> = dev
        .main
        .begin(p_full.view())
        .fetch::<m![Heads, Kblk / 32], m![Kblk % 32]>()
        .fetch_cast::<f32>()
        .collect::<m![Heads, Kblk / 8], m![Kblk % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Kblk / 4], m![Kblk % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), INV_ATTN_P_SCALE)
        .vector_intra_slice_reduce::<Kblk, m![Heads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let pv_dm: AccTile<Heads, HeadDim, Chips> = dev
        .main
        .begin(p_full.view())
        .fetch::<m![Heads, Kblk / 32], m![Kblk % 32]>()
        .collect::<m![Heads, Kblk / 32], m![Kblk % 32]>()
        .contract_outer::<m![Heads, Kblk / 64, HeadDim % 128 / 8], m![Kblk % 64], _, _, _>(&v_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![Heads, HeadDim % 128 / 8]>()
        .contract_lane::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, HeadDim % 128 / 4], m![HeadDim % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), INV_ATTN_P_SCALE)
        .vector_widen_concat::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .vector_final()
        .commit_trim::<m![HeadDim % 8]>()
        .commit();
    drop(v_trf);
    drop(p_full);

    let alpha_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
        .sub
        .begin(alpha_dm.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    let bsum_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
        .sub
        .begin(blk_sum.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    drop(alpha_dm);
    drop(blk_sum);

    let l_next: StatTile<Heads, HeadDim, Chips> = dev
        .main
        .begin(l_acc.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &alpha_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, &bsum_vrf)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(l_acc);
    drop(bsum_vrf);

    let acc_next: AccTile<Heads, HeadDim, Chips> = dev
        .main
        .begin_interleaved::<Pair2, _, _, _, _, _>(acc_num.view(), pv_dm.view())
        .fetch::<m![Heads, HeadDim % 128 / 8, Pair2], m![HeadDim % 8]>()
        .collect::<m![Heads, HeadDim % 128 / 8, Pair2], m![HeadDim % 8]>()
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
