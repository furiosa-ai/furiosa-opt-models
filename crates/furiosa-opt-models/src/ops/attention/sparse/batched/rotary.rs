//! Double-buffered interleaved R-RoPE + per-head dynamic FP8 query quantization and
//! KV RMSNorm + R-RoPE + Window KV scatter append ([`RotaryQuant`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::rotary_ops::head_inv_rms;
use super::{AttnSl, Cl, Half2, OutPair, Pair2, QueryFp8, R32, Rw};
use crate::load::Load;
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

pub(crate) type RotaryQTile<H, Hd, C> = DmTensor<bf16, C, Cl, AttnSl<Hd>, m![H, Hd % 128]>;
pub(crate) type RotaryRTile<Hd, C> = DmTensor<f32, C, Cl, AttnSl<Hd>, m![OutPair, R32]>;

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

    #[allow(clippy::too_many_arguments)]
    pub fn preload_q0_into<Heads: AxisName>(
        &self,
        device: &mut Device,
        q_bf16: &HbmTensor<bf16, Chips, m![MaxRows, Heads, HeadDim]>,
        rope_c: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        rope_s: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        qd: &mut RotaryQTile<Heads, HeadDim, Chips>,
        cd: &mut RotaryRTile<HeadDim, Chips>,
        sd: &mut RotaryRTile<HeadDim, Chips>,
    ) {
        unsafe {
            q_bf16
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, Heads, HeadDim / 128, HeadDim % 128]>()
        }
        .tile::<
            m![MaxRows / 128],
            1,
            m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, Heads, HeadDim / 128, HeadDim % 128],
        >(0)
        .to_dm_view(&mut device.tdma, qd.view_mut());
        unsafe {
            rope_c
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, OutPair, R32]>()
        }
        .tile::<
            m![MaxRows / 128],
            1,
            m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, OutPair, R32],
        >(0)
        .to_dm_view(&mut device.tdma, cd.view_mut());
        unsafe {
            rope_s
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, OutPair, R32]>()
        }
        .tile::<
            m![MaxRows / 128],
            1,
            m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, OutPair, R32],
        >(0)
        .to_dm_view(&mut device.tdma, sd.view_mut());
    }

    /// Applies interleaved R-RoPE and static-scale FP8 query quantization (`QueryFp8`) in 2 passes
    /// starting from preloaded wave-0 tiles and firing `on_last_wave` during the last wave.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_preloaded<Heads: AxisName>(
        &self,
        device: &mut Device,
        mut q_a: RotaryQTile<Heads, HeadDim, Chips>,
        mut c_a: RotaryRTile<HeadDim, Chips>,
        mut s_a: RotaryRTile<HeadDim, Chips>,
        q_bf16: &HbmTensor<bf16, Chips, m![MaxRows, Heads, HeadDim]>,
        rope_c: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        rope_s: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        live: &Value<Chips>,
        eps: f32,
        q_scale: f32,
        q_fp8: &mut QueryFp8<MaxRows, Heads, HeadDim, Chips>,
        mut on_last_wave: impl FnMut(&mut Device, &QueryFp8<MaxRows, Heads, HeadDim, Chips>),
    ) {
        const {
            assert!(Heads::SIZE >= 8 && Heads::SIZE.is_multiple_of(8));
            assert!(HeadDim::SIZE == 512);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
        }
        type QTile<H, Hd, C> = RotaryQTile<H, Hd, C>;
        type RTile<Hd, C> = RotaryRTile<Hd, C>;
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        if waves == 0 {
            drop(q_a);
            drop(c_a);
            drop(s_a);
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
        let mut q_b = QTile::<Heads, HeadDim, Chips>::new();
        let mut c_b = RTile::<HeadDim, Chips>::new();
        let mut s_b = RTile::<HeadDim, Chips>::new();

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
                      qf: &mut QueryFp8<MaxRows, Heads, HeadDim, Chips>| {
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
            let inv_rms = head_inv_rms::<Heads, HeadDim, Chips>(dev, qd, eps, q_scale);

            let mut q_out_h: DmTensor<
                f8e4m3,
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
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Heads, OutPair, R32 / 4], m![R32 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
                .vector_widen_concat::<m![Heads, OutPair, R32 / 8], m![R32 % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![R32 % 8 # 32]>()
                .commit_trim::<m![R32 % 8]>()
                .commit_view(
                    q_out_h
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
            let rot_bf16: DmTensor<bf16, Chips, Cl, AttnSl<HeadDim>, m![Heads, OutPair, R32]> = dev
                .main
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
                .cast::<bf16, m![R32 % 8 # 16]>()
                .commit_trim::<m![R32 % 8]>()
                .commit();
            drop(lco_vrf);
            drop(rco_vrf);
            dev.main
                .begin(rot_bf16.view())
                .fetch::<m![Heads, OutPair, R32 / 16], m![R32 % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Heads, OutPair, R32 / 8], m![R32 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Heads, OutPair, R32 / 4], m![R32 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
                .vector_widen_concat::<m![Heads, OutPair, R32 / 8], m![R32 % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![R32 % 8 # 32]>()
                .commit_trim::<m![R32 % 8]>()
                .commit_view(
                    q_out_h
                        .view_mut()
                        .tile::<m![Half2], 1, m![Heads, Half2 = 1 #{!} 2, OutPair, R32]>(1),
                );
            drop(rot_bf16);
            drop(inv_rms);
            let q_out: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![Heads, HeadDim % 128]> =
                unsafe { q_out_h.reshape() };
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

        for w in 0..waves {
            if w % 2 == 0 {
                if w + 1 < waves {
                    load_qr(device, w + 1, &mut q_b, &mut c_b, &mut s_b);
                } else if w > 0 {
                    on_last_wave(device, q_fp8);
                }
                run_qr(device, w, &q_a, &c_a, &s_a, q_fp8);
            } else {
                if w + 1 < waves {
                    load_qr(device, w + 1, &mut q_a, &mut c_a, &mut s_a);
                } else {
                    on_last_wave(device, q_fp8);
                }
                run_qr(device, w, &q_b, &c_b, &s_b, q_fp8);
            }
        }
        if waves == 1 {
            on_last_wave(device, q_fp8);
        }
        drop(q_a);
        drop(c_a);
        drop(s_a);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quant_queries_scaled<Heads: AxisName>(
        &self,
        device: &mut Device,
        q_bf16: &HbmTensor<bf16, Chips, m![MaxRows, Heads, HeadDim]>,
        rope_c: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        rope_s: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        live: &Value<Chips>,
        eps: f32,
        q_scale: f32,
        q_fp8: &mut QueryFp8<MaxRows, Heads, HeadDim, Chips>,
    ) {
        let mut q_a = RotaryQTile::<Heads, HeadDim, Chips>::new();
        let mut c_a = RotaryRTile::<HeadDim, Chips>::new();
        let mut s_a = RotaryRTile::<HeadDim, Chips>::new();
        self.preload_q0_into(device, q_bf16, rope_c, rope_s, &mut q_a, &mut c_a, &mut s_a);
        self.quant_preloaded(
            device,
            q_a,
            c_a,
            s_a,
            q_bf16,
            rope_c,
            rope_s,
            live,
            eps,
            q_scale,
            q_fp8,
            |_, _| {},
        );
    }
}
