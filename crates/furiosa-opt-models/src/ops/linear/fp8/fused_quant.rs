//! Fused `256-B` burst dynamic quantizers for RMSNorm ([`RmsQuant`]) and clamped SwiGLU ([`SwiGluQuant`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::batched::{Bf16Rows, Fp8Rows};
use super::block_linear::{BlkRow, BlockScales, Cl, HalfTwo};
use super::quant::{QSl, quantize_burst};
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

/// Fused RMSNorm + `256-B` burst dynamic 128-block FP8 quantization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct RmsQuant<MaxRows: AxisName, Width: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (MaxRows, Width, Chips)>,
);

impl<MaxRows: AxisName, Width: AxisName, Chips: M> RmsQuant<MaxRows, Width, Chips> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Normalizes `x` with `weight` and quantizes to `256-B` burst `(q_out, s_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        device: &mut Device,
        x: &Bf16Rows<MaxRows, Width, Chips>,
        weight: &HbmTensor<bf16, Chips, m![Width]>,
        live: &Value<Chips>,
        eps: f32,
        q_out: &mut Fp8Rows<MaxRows, Width, Chips>,
        s_out: &mut BlockScales<MaxRows, Width, Chips>,
    ) {
        const {
            assert!(Width::SIZE >= 512 && Width::SIZE <= 4096 && Width::SIZE.is_multiple_of(256));
            assert!(MaxRows::SIZE >= BlkRow::SIZE && MaxRows::SIZE.is_multiple_of(BlkRow::SIZE));
        }
        type RmsRedSl<W> = m![1 # (32 / (W / 128)), BlkRow % 64 / 8, 1 # (W / 128)];
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + BlkRow::SIZE - 1) / BlkRow::SIZE;
        if waves == 0 {
            return;
        }
        let inv_w = const { 1.0_f32 / Width::SIZE as f32 };
        let w_dm: DmTensor<bf16, Chips, Cl, QSl<Width>, m![Width % 128]> =
            weight.view().to_dm(&mut device.tdma);
        let gain_vrf: VrfTensor<f32, Chips, Cl, QSl<Width>, m![Width % 128]> = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Width % 128 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % 128 / 8], m![Width % 8]>()
            .to_vrf();
        drop(w_dm);
        let x_w = unsafe {
            x.view()
                .reshape::<Chips, m![MaxRows / 128, BlkRow, Width]>()
        };

        for w in 0..waves {
            let x_dm: DmTensor<bf16, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]> = x_w
                .clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), BlkRow, Width]>(
                    w,
                )
                .to_dm(&mut device.tdma);
            let sq_part: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, 1 # 8]> = device
                .main
                .begin(x_dm.view())
                .fetch::<m![BlkRow % 8, Width % 128 / 16], m![Width % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![BlkRow % 8, Width % 128 / 4], m![Width % 4]>()
                .vector_stash()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_w)
                .vector_intra_slice_reduce::<Width, m![BlkRow % 8], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let inv_rms_red: DmTensor<f32, Chips, Cl, RmsRedSl<Width>, m![BlkRow % 8, 1 # 8]> =
                device
                    .main
                    .begin(sq_part.view())
                    .fetch::<m![BlkRow % 8], m![1 # 8]>()
                    .collect::<m![BlkRow % 8], m![1 # 8]>()
                    .vector_init()
                    .vector_inter_slice_reduce::<RmsRedSl<Width>, m![BlkRow % 8]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, eps)
                    .vector_fp_unary(FpUnaryOp::Sqrt)
                    .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            drop(sq_part);
            let inv_rms_bc: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, 1 # 8]> =
                unsafe { inv_rms_red.reshape() };
            let inv_rms_vrf: VrfTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, 1 # 8]> = device
                .sub
                .begin(inv_rms_bc.view())
                .fetch::<m![BlkRow % 8], m![1 # 8]>()
                .collect::<m![BlkRow % 8], m![1 # 8]>()
                .to_vrf();
            drop(inv_rms_bc);

            let norm_f32: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]> =
                device
                    .main
                    .begin(x_dm.view())
                    .fetch::<m![BlkRow % 8, Width % 128 / 16], m![Width % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![BlkRow % 8, Width % 128 / 4], m![Width % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms_vrf)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gain_vrf)
                    .vector_widen_concat::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
                    .vector_final()
                    .commit_trim::<m![Width % 8]>()
                    .commit();
            drop(x_dm);
            drop(inv_rms_vrf);

            let q_dst = unsafe {
                q_out
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 128, BlkRow, Width]>()
            }
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), BlkRow, Width]>(
                w,
            );
            let s_dst = s_out.view_mut().tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 #{!} (MaxRows / 128),
                BlkRow / 64,
                Width / 128,
                BlkRow % 64
            ]>(w);
            quantize_burst::<Width, Chips, _, _>(device, &norm_f32, q_dst, s_dst);
        }
        drop(gain_vrf);
    }
}

/// Fused clamped SwiGLU (`gate <= limit`, `up in [-limit, limit]`) + `256-B` burst quantization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct SwiGluQuant<MaxRows: AxisName, Width: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (MaxRows, Width, Chips)>,
);

impl<MaxRows: AxisName, Width: AxisName, Chips: M> SwiGluQuant<MaxRows, Width, Chips> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        device: &mut Device,
        gate: &Bf16Rows<MaxRows, Width, Chips>,
        up: &Bf16Rows<MaxRows, Width, Chips>,
        live: &Value<Chips>,
        limit: f32,
        q_out: &mut Fp8Rows<MaxRows, Width, Chips>,
        s_out: &mut BlockScales<MaxRows, Width, Chips>,
    ) {
        const {
            assert!(Width::SIZE >= 512 && Width::SIZE <= 4096 && Width::SIZE.is_multiple_of(256));
            assert!(MaxRows::SIZE >= BlkRow::SIZE && MaxRows::SIZE.is_multiple_of(BlkRow::SIZE));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + BlkRow::SIZE - 1) / BlkRow::SIZE;
        if waves == 0 {
            return;
        }
        let g_w = unsafe {
            gate.view()
                .reshape::<Chips, m![MaxRows / 128, BlkRow, Width]>()
        };
        let u_w = unsafe {
            up.view()
                .reshape::<Chips, m![MaxRows / 128, BlkRow, Width]>()
        };

        for w in 0..waves {
            let g_dm: DmTensor<bf16, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]> = g_w
                .clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), BlkRow, Width]>(
                    w,
                )
                .to_dm(&mut device.tdma);
            let u_dm: DmTensor<bf16, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]> = u_w
                .clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), BlkRow, Width]>(
                    w,
                )
                .to_dm(&mut device.tdma);
            let clamped_g: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]> =
                device
                    .main
                    .begin(g_dm.view())
                    .fetch::<m![BlkRow % 8, Width % 128 / 16], m![Width % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Min, limit)
                    .vector_final()
                    .commit_trim::<m![Width % 8]>()
                    .commit();
            drop(g_dm);
            let silu_g: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]> = device
                .main
                .begin(clamped_g.view())
                .fetch::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
                .collect::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![BlkRow % 8, Width % 128 / 4], m![Width % 4]>()
                .vector_stash()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                .vector_widen_concat::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
                .vector_final()
                .commit_trim::<m![Width % 8]>()
                .commit();
            drop(clamped_g);
            let clamped_u: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]> =
                device
                    .main
                    .begin(u_dm.view())
                    .fetch::<m![BlkRow % 8, Width % 128 / 16], m![Width % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpF32::Max, -limit)
                    .vector_clip(ClipBinaryOpF32::Min, limit)
                    .vector_final()
                    .commit_trim::<m![Width % 8]>()
                    .commit();
            drop(u_dm);
            let prod: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]> = device
                .main
                .begin_interleaved::<HalfTwo, _, _, _, _, _>(silu_g.view(), clamped_u.view())
                .fetch::<m![BlkRow % 8, HalfTwo, Width % 128 / 8], m![Width % 8]>()
                .collect::<m![BlkRow % 8, HalfTwo, Width % 128 / 8], m![Width % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<HalfTwo, m![BlkRow % 8, Width % 128 / 8]>()
                .vector_narrow_split::<m![BlkRow % 8, Width % 128 / 4], m![Width % 4]>()
                .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
                .vector_widen_concat::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
                .vector_final()
                .commit_trim::<m![Width % 8]>()
                .commit();
            drop(silu_g);
            drop(clamped_u);
            let q_dst = unsafe {
                q_out
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 128, BlkRow, Width]>()
            }
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), BlkRow, Width]>(
                w,
            );
            let s_dst = s_out.view_mut().tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 #{!} (MaxRows / 128),
                BlkRow / 64,
                Width / 128,
                BlkRow % 64
            ]>(w);
            quantize_burst::<Width, Chips, _, _>(device, &prod, q_dst, s_dst);
        }
    }
}
