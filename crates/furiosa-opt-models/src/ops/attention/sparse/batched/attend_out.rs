//! QK staging, wave-0 preloading, and static-scale FP8 `256-B` burst output quantization for
//! [`SparseAttend`](super::SparseAttend).

use furiosa_opt_std::prelude::*;

use super::attend_step::{AccTile, KvTile, MaskTile, QTile, StatTile};
use super::rotary::RotaryRTile;
use super::rotary_ops::rope_to_vrf;
use super::{
    AttnSl, Cl, Half2, Kblk, KvLandSl, KvPage32, MaskBiasBlocks, OutPair, PageBlockOffsets,
    PagedLatentBlocks, Pair2, QueryFp8, R32, Rw, ScoreRedSl,
};
use crate::ops::pointwise::cast::Finite;

#[allow(clippy::too_many_arguments)]
pub(super) fn preload_wave0<
    MaxRows: AxisName,
    Heads: AxisName,
    HeadDim: AxisName,
    Pages: AxisName,
    MaxBlocks: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    queries: &QueryFp8<MaxRows, Heads, HeadDim, Chips>,
    cache: &PagedLatentBlocks<Pages, HeadDim, Chips>,
    offsets: &PageBlockOffsets<MaxRows, MaxBlocks, Chips>,
    mask_bias: &MaskBiasBlocks<MaxRows, MaxBlocks, Chips>,
    qd: &mut QTile<Heads, HeadDim, Chips>,
    kvd: &mut KvTile<HeadDim, Chips>,
    md: &mut MaskTile<Chips>,
) {
    unsafe {
        queries
            .view()
            .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, Heads, HeadDim % 128]>()
    }
    .tile::<
        m![MaxRows / 128],
        1,
        m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, Heads, HeadDim % 128],
    >(0)
    .to_dm_view(&mut device.tdma, qd.view_mut());
    let b_off: HbmTensor<i32, Chips, m![Rw, Kblk / 32]> = unsafe {
        offsets
            .view()
            .tile::<
                m![MaxRows / 128],
                1,
                m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks, Rw, Kblk / 32],
            >(0)
            .tile::<
                m![MaxBlocks],
                1,
                m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks = 1 # MaxBlocks, Rw, Kblk / 32],
            >(0)
            .alias()
    };
    cache
        .view()
        .gather::<m![Pages / 32], m![KvPage32, HeadDim]>()
        .by_byte_offsets::<m![Rw, Kblk / 32]>(&b_off)
        .to_dm_view(&mut device.tdma, unsafe {
            kvd.view_mut().reshape::<
                Chips,
                Cl,
                KvLandSl<HeadDim>,
                m![Kblk % 64 / 32, KvPage32, HeadDim % 256],
            >()
        });
    mask_bias
        .view()
        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks, Rw, Kblk]>(
            0,
        )
        .tile::<
            m![MaxBlocks],
            1,
            m![MaxRows / 128 = 1 # (MaxRows / 128), MaxBlocks = 1 # MaxBlocks, Rw, Kblk],
        >(0)
        .to_dm_view(&mut device.tdma, md.view_mut());
}

pub(super) fn stage_qk<Heads: AxisName, HeadDim: AxisName, Chips: M + 'static>(
    dev: &mut Device,
    q_cur: &QTile<Heads, HeadDim, Chips>,
    qk_scale: f32,
    kvd: &KvTile<HeadDim, Chips>,
    md: &MaskTile<Chips>,
) -> (
    DmTensor<f32, Chips, Cl, ScoreRedSl, m![Heads, Kblk % 32]>,
    TrfTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 8], m![HeadDim % 128 / 8, Kblk]>,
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
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), qk_scale)
        .vector_fp_binary(FpBinaryOp::AddF, &mask_vrf)
        .vector_widen_concat::<m![Heads, Kblk % 32 / 8], m![Kblk % 8]>()
        .vector_final()
        .commit_trim::<m![Kblk % 8]>()
        .commit();
    drop(k_trf);
    drop(mask_vrf);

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
    (s_red, v_trf)
}

/// Scales `acc_num * (out_scale / l_acc)`, applies conjugate R-RoPE on the rotary half, and stores `256-B` FP8 bursts.
#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_out_scaled<
    Heads: AxisName,
    HeadDim: AxisName,
    Chips: M + 'static,
    QDst: M,
>(
    dev: &mut Device,
    l_acc: StatTile<Heads, Chips>,
    out_scale: f32,
    acc_num: AccTile<Heads, HeadDim, Chips>,
    rc_back: RotaryRTile<HeadDim, Chips>,
    rs_back: RotaryRTile<HeadDim, Chips>,
    q_dst: HbmTensorViewMut<'_, f8e4m3, Chips, QDst>,
) {
    type QBurstSl<H, Hd> = m![Rw % 64, Hd / 256, H % 2];
    let (lco_vrf, rco_vrf) = rope_to_vrf::<HeadDim, Chips>(dev, rc_back, rs_back);
    let inv_l: StatTile<Heads, Chips> = dev
        .main
        .begin(l_acc.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, out_scale)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(l_acc);
    let inv_l_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
        .sub
        .begin(unsafe {
            inv_l
                .view()
                .reshape::<Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]>()
        })
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf();
    drop(inv_l);

    let mut q_h: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, Half2, OutPair, R32]> =
        DmTensor::new();
    let acc_h0: DmTensorView<'_, f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, Half2, OutPair, R32]> =
        unsafe { acc_num.view().reshape() };
    dev.main
        .begin(acc_h0.tile::<m![Half2], 1, m![Heads, Half2 = 1 # 2, OutPair, R32]>(0))
        .fetch::<m![Heads, OutPair, R32 / 8], m![R32 % 8]>()
        .collect::<m![Heads, OutPair, R32 / 8], m![R32 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, OutPair, R32 / 4], m![R32 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_l_vrf)
        .vector_widen_concat::<m![Heads, OutPair, R32 / 8], m![R32 % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
        .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
        .vector_final()
        .cast::<f8e4m3, m![R32 % 8 # 32]>()
        .commit_trim::<m![R32 % 8]>()
        .commit_view(
            q_h.view_mut()
                .tile::<m![Half2], 1, m![Heads, Half2 = 1 #{!} 2, OutPair, R32]>(0),
        );

    let acc_h1_v: DmTensorView<'_, f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, Half2, Pair2, R32]> =
        unsafe { acc_num.view().reshape() };
    let acc_h1: DmTensor<bf16, Chips, Cl, AttnSl<HeadDim>, m![Heads, Pair2, R32]> = dev
        .main
        .begin(acc_h1_v.tile::<m![Half2], 1, m![Heads, Half2 = 1 # 2, Pair2, R32]>(1))
        .fetch::<m![Heads, Pair2, R32 / 8], m![R32 % 8]>()
        .collect::<m![Heads, Pair2, R32 / 8], m![R32 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, Pair2, R32 / 4], m![R32 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_l_vrf)
        .vector_widen_concat::<m![Heads, Pair2, R32 / 8], m![R32 % 8]>()
        .vector_final()
        .cast::<bf16, m![R32 % 8 # 16]>()
        .commit_trim::<m![R32 % 8]>()
        .commit();
    drop(acc_num);
    drop(inv_l_vrf);
    dev.main
        .begin_interleaved::<OutPair, _, _, _, _, _>(acc_h1.view(), acc_h1.view())
        .fetch::<m![Heads, OutPair, Pair2, R32 / 16], m![R32 % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Heads, OutPair, Pair2, R32 / 8], m![R32 % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Pair2, m![Heads, OutPair, R32 / 8]>()
        .vector_narrow_split::<m![Heads, OutPair, R32 / 4], m![R32 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &lco_vrf, ())
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), &rco_vrf)
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Heads, OutPair, R32 / 8], m![R32 % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
        .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
        .vector_final()
        .cast::<f8e4m3, m![R32 % 8 # 32]>()
        .commit_trim::<m![R32 % 8]>()
        .commit_view(
            q_h.view_mut()
                .tile::<m![Half2], 1, m![Heads, Half2 = 1 #{!} 2, OutPair, R32]>(1),
        );
    drop(acc_h1);
    drop(lco_vrf);
    drop(rco_vrf);
    let q_dm: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> =
        unsafe { q_h.reshape() };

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
}
