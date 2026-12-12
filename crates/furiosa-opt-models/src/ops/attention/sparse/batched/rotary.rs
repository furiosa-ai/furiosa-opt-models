//! Double-buffered interleaved R-RoPE + per-head dynamic FP8 query quantization and
//! KV RMSNorm + R-RoPE + Window KV scatter append ([`RotaryQuant`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    AttnRedSl, AttnSl, Cl, Half2, INV_FP8_MAX, MAG_MASK, OutPair, Pair2, QueryFp8, R32, Rw,
    SCALE_FLOOR,
};
use crate::load::Load;
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

/// Interleaved R-RoPE + dynamic FP8 query quantizer and Window KV cache appender.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct RotaryQuant<MaxRows: AxisName, HeadDim: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (MaxRows, HeadDim, Chips)>,
);

impl<MaxRows: AxisName, HeadDim: AxisName, Chips: M + 'static>
    RotaryQuant<MaxRows, HeadDim, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Applies interleaved R-RoPE and per-(row, head) dynamic FP8 quantization (`QueryFp8` + `q_scales`).
    #[allow(clippy::too_many_arguments)]
    pub fn quant_queries<Heads: AxisName>(
        &self,
        device: &mut Device,
        q_bf16: &HbmTensor<bf16, Chips, m![MaxRows, Heads, HeadDim]>,
        rope_c: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        rope_s: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        live: &Value<Chips>,
        q_fp8: &mut QueryFp8<MaxRows, Heads, HeadDim, Chips>,
        q_scales: &mut HbmTensor<f32, Chips, m![MaxRows, Heads]>,
    ) {
        const {
            assert!(Heads::SIZE >= 8 && Heads::SIZE.is_multiple_of(8));
            assert!(HeadDim::SIZE == 512);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
        }
        type QTile<H, Hd, C> = DmTensor<bf16, C, Cl, AttnSl<Hd>, m![H, Hd % 128]>;
        type RTile<Hd, C> = DmTensor<f32, C, Cl, AttnSl<Hd>, m![OutPair, R32]>;
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        if waves == 0 {
            return;
        }
        let q_w = unsafe {
            q_bf16
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, Heads, HeadDim / 128, HeadDim % 128]>()
        };
        let rc_w = unsafe {
            rope_c
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, OutPair, R32]>()
        };
        let rs_w = unsafe {
            rope_s
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, OutPair, R32]>()
        };
        let (mut q_a, mut q_b) = (
            QTile::<Heads, HeadDim, Chips>::new(),
            QTile::<Heads, HeadDim, Chips>::new(),
        );
        let (mut c_a, mut c_b) = (
            RTile::<HeadDim, Chips>::new(),
            RTile::<HeadDim, Chips>::new(),
        );
        let (mut s_a, mut s_b) = (
            RTile::<HeadDim, Chips>::new(),
            RTile::<HeadDim, Chips>::new(),
        );

        let load_qr = |dev: &mut Device,
                       w: usize,
                       qd: &mut QTile<Heads, HeadDim, Chips>,
                       cd: &mut RTile<HeadDim, Chips>,
                       sd: &mut RTile<HeadDim, Chips>| {
            q_w.clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, Heads, HeadDim / 128, HeadDim % 128],
                >(w)
                .to_dm_view(&mut dev.tdma, qd.view_mut());
            rc_w.clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, OutPair, R32],
                >(w)
                .to_dm_view(&mut dev.tdma, cd.view_mut());
            rs_w.clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, OutPair, R32],
                >(w)
                .to_dm_view(&mut dev.tdma, sd.view_mut());
        };
        let run_qr = |dev: &mut Device,
                      w: usize,
                      qd: &QTile<Heads, HeadDim, Chips>,
                      cd: &RTile<HeadDim, Chips>,
                      sd: &RTile<HeadDim, Chips>,
                      qf: &mut QueryFp8<MaxRows, Heads, HeadDim, Chips>,
                      qs: &mut HbmTensor<f32, Chips, m![MaxRows, Heads]>| {
            let lco_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![OutPair, R32]> = dev
                .sub
                .begin(cd.view())
                .fetch::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .collect::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .to_vrf();
            let rco_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![OutPair, R32]> = dev
                .sub
                .begin(sd.view())
                .fetch::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .collect::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .to_vrf();

            let mut y_rot_h: DmTensor<
                f32,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![Heads, Half2, OutPair, R32],
            > = DmTensor::new();
            let q_h0: DmTensorView<
                '_,
                bf16,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![Heads, Half2, OutPair, R32],
            > = unsafe { qd.view().reshape() };
            dev.main
                .begin(q_h0.tile::<m![Half2], 1, m![Heads, Half2 = 1 # 2, OutPair, R32]>(0))
                .fetch::<m![Heads, OutPair, R32 / 16], m![R32 % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Heads, OutPair, R32 / 8], m![R32 % 8]>()
                .commit_trim::<m![R32 % 8]>()
                .commit_view(
                    y_rot_h
                        .view_mut()
                        .tile::<m![Half2], 1, m![Heads, Half2 = 1 #{!} 2, OutPair, R32]>(0),
                );
            let q_h: DmTensorView<
                '_,
                bf16,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![Heads, Half2, Pair2, R32],
            > = unsafe { qd.view().reshape() };
            let q_h1 = q_h.tile::<m![Half2], 1, m![Heads, Half2 = 1 # 2, Pair2, R32]>(1);
            dev.main
                .begin_interleaved::<OutPair, _, _, _, _, _>(q_h1.clone(), q_h1)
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
                .vector_final()
                .commit_trim::<m![R32 % 8]>()
                .commit_view(
                    y_rot_h
                        .view_mut()
                        .tile::<m![Half2], 1, m![Heads, Half2 = 1 #{!} 2, OutPair, R32]>(1),
                );
            drop(lco_vrf);
            drop(rco_vrf);
            let y_rot: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> =
                unsafe { y_rot_h.reshape() };

            let part_sc: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
                .main
                .begin(y_rot.view())
                .fetch::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, MAG_MASK)
                .vector_narrow_split::<m![Heads, HeadDim % 128 / 4], m![HeadDim % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), INV_FP8_MAX)
                .vector_intra_slice_reduce::<HeadDim, m![Heads], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Max, SCALE_FLOOR)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let sc_red: DmTensor<f32, Chips, Cl, AttnRedSl, m![Heads, 1 # 8]> = dev
                .main
                .begin(part_sc.view())
                .fetch::<m![Heads], m![1 # 8]>()
                .collect::<m![Heads], m![1 # 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<AttnRedSl, m![Heads]>(InterSliceReduceOpF32::Max)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(part_sc);
            let sc_flat: DmTensor<f32, Chips, Cl, AttnRedSl, m![Heads]> = dev
                .main
                .begin(sc_red.view())
                .fetch::<m![Heads], m![1 # 8]>()
                .collect::<m![Heads], m![1 # 8]>()
                .transpose::<m![Heads / 2], m![Heads % 2 # 8]>()
                .commit_trim::<m![Heads % 2]>()
                .commit();
            sc_flat.view().to_hbm_view(
                &mut dev.tdma,
                unsafe { qs.view_mut().reshape::<Chips, m![MaxRows / 128, Rw, Heads]>() }
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rw, Heads]>(
                        w,
                    ),
            );
            drop(sc_flat);

            let sc_bc: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> =
                unsafe { sc_red.reshape() };
            let sc_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![Heads, 1 # 8]> = dev
                .sub
                .begin(sc_bc.view())
                .fetch::<m![Heads], m![1 # 8]>()
                .collect::<m![Heads], m![1 # 8]>()
                .to_vrf();
            drop(sc_bc);

            let q_out: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> = dev
                .main
                .begin(y_rot.view())
                .fetch::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                .collect::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Heads, HeadDim % 128 / 4], m![HeadDim % 4]>()
                .vector_fp_div(&sc_vrf)
                .vector_widen_concat::<m![Heads, HeadDim % 128 / 8], m![HeadDim % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![HeadDim % 8 # 32]>()
                .commit_trim::<m![HeadDim % 8]>()
                .commit();
            drop(y_rot);
            drop(sc_vrf);
            q_out.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    qf.view_mut()
                        .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, Heads, HeadDim % 128]>()
                }
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rw, HeadDim / 128, Heads, HeadDim % 128],
                >(w),
            );
        };

        load_qr(device, 0, &mut q_a, &mut c_a, &mut s_a);
        let pairs = waves / 2;
        for pair in 0..pairs {
            let w0 = pair * 2;
            let w1 = w0 + 1;
            load_qr(device, w1, &mut q_b, &mut c_b, &mut s_b);
            run_qr(device, w0, &q_a, &c_a, &s_a, q_fp8, q_scales);
            if w1 + 1 < waves {
                load_qr(device, w1 + 1, &mut q_a, &mut c_a, &mut s_a);
            }
            run_qr(device, w1, &q_b, &c_b, &s_b, q_fp8, q_scales);
        }
        if waves % 2 == 1 {
            run_qr(device, waves - 1, &q_a, &c_a, &s_a, q_fp8, q_scales);
        }
    }
}
