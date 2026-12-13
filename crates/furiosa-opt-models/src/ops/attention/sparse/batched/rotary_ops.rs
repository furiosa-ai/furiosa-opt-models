//! Shared per-head RMS normalization and direct conjugate R-RoPE VRF loader.

use furiosa_opt_std::prelude::*;

use super::rotary::{RotaryQTile, RotaryRTile};
use super::{AttnRedSl, AttnSl, Cl, OutPair, R32, Rw};

pub(super) fn head_inv_rms<Heads: AxisName, HeadDim: AxisName, Chips: M>(
    dev: &mut Device,
    qd: &RotaryQTile<Heads, HeadDim, Chips>,
    eps: f32,
    q_scale: f32,
) -> VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> {
    let inv_hd = const { 1.0_f32 / HeadDim::SIZE as f32 };
    let part_sq: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
        .main
        .begin(qd.view())
        .fetch::<m![Heads, HeadDim % 128 / 16], m![HeadDim % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Heads, HeadDim % 128 / 4], m![HeadDim % 4]>()
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0_f32,
        )
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_hd)
        .vector_intra_slice_reduce::<HeadDim, m![Heads], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let inv_red: DmTensor<f32, Chips, Cl, AttnRedSl, m![Heads, 1 # 8]> = dev
        .main
        .begin(part_sq.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<AttnRedSl, m![Heads]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, eps)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, q_scale)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(part_sq);
    let inv_bc: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> =
        unsafe { inv_red.reshape() };
    dev.sub
        .begin(inv_bc.view())
        .fetch::<m![Heads], m![1 # 8]>()
        .collect::<m![Heads], m![1 # 8]>()
        .to_vrf()
}

pub(super) fn load_rope_tile<MaxRows: AxisName, HeadDim: AxisName, Chips: M>(
    dev: &mut Device,
    wave: usize,
    rope_c: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
    rope_s: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
) -> (RotaryRTile<HeadDim, Chips>, RotaryRTile<HeadDim, Chips>) {
    let rc_dm: RotaryRTile<HeadDim, Chips> = unsafe {
        rope_c
            .view()
            .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, OutPair, R32]>()
    }
    .tile::<
        m![MaxRows / 128],
        1,
        m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, OutPair, R32],
    >(wave)
    .to_dm(&mut dev.tdma);
    let rs_dm: RotaryRTile<HeadDim, Chips> = unsafe {
        rope_s
            .view()
            .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, OutPair, R32]>()
    }
    .tile::<
        m![MaxRows / 128],
        1,
        m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, OutPair, R32],
    >(wave)
    .to_dm(&mut dev.tdma);
    (rc_dm, rs_dm)
}

pub(super) fn rope_to_vrf<HeadDim: AxisName, Chips: M>(
    dev: &mut Device,
    rc_dm: RotaryRTile<HeadDim, Chips>,
    rs_dm: RotaryRTile<HeadDim, Chips>,
) -> (
    VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![OutPair, R32]>,
    VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![OutPair, R32]>,
) {
    let lco_vrf = dev
        .sub
        .begin(rc_dm.view())
        .fetch::<m![OutPair, R32 / 8], m![R32 % 8]>()
        .collect::<m![OutPair, R32 / 8], m![R32 % 8]>()
        .to_vrf();
    let rco_vrf = dev
        .sub
        .begin(rs_dm.view())
        .fetch::<m![OutPair, R32 / 8], m![R32 % 8]>()
        .collect::<m![OutPair, R32 / 8], m![R32 % 8]>()
        .to_vrf();
    drop(rc_dm);
    drop(rs_dm);
    (lco_vrf, rco_vrf)
}
