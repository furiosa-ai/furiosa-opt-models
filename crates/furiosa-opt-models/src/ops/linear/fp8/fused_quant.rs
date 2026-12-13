//! Fused `256-B` burst static-scale FP8 quantizers for RMSNorm ([`RmsQuant`]) and clamped SwiGLU
//! ([`SwiGluQuant`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::batched::{Bf16Rows, Fp8Rows};
use super::block_linear::{BlkRow, Cl, HalfTwo};
use super::quant::{BSl, QSl};
use crate::load::Load;
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

type QBurstSl<W> = m![1 # (32 / (W / 128)), BlkRow % 64 / 8, W / 256, BlkRow % 8 / 4];
type BBurstSl<W> = m![1 # (32 / (W / 128)), W / 256, BlkRow % 64 / 8, BlkRow % 8 / 4];

/// Fused RMSNorm + `256-B` burst static-scale FP8 quantization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct RmsQuant<MaxRows: AxisName, Width: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (MaxRows, Width, Chips)>,
);

impl<MaxRows: AxisName, Width: AxisName, Chips: M> RmsQuant<MaxRows, Width, Chips> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Normalizes `x` with `weight`, scales by `fp8_scale`, and stores `256-B` burst `q_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_scaled(
        &self,
        device: &mut Device,
        x: &Bf16Rows<MaxRows, Width, Chips>,
        weight: &HbmTensor<bf16, Chips, m![Width]>,
        live: &Value<Chips>,
        eps: f32,
        fp8_scale: f32,
        q_out: &mut Fp8Rows<MaxRows, Width, Chips>,
    ) {
        const {
            assert!(Width::SIZE >= 512 && Width::SIZE.is_multiple_of(256));
            assert!(MaxRows::SIZE >= BlkRow::SIZE && MaxRows::SIZE.is_multiple_of(BlkRow::SIZE));
        }
        type RmsRedSl<W> = m![1 # (32 / (W / 128)), BlkRow % 64 / 8, 1 # (W / 128)];
        type XTile<W, C> = DmTensor<bf16, C, Cl, QSl<W>, m![BlkRow % 8, W % 128]>;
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
        let (mut x_a, mut x_b) = (XTile::<Width, Chips>::new(), XTile::<Width, Chips>::new());
        let load_x = |dev: &mut Device, w: usize, dst: &mut XTile<Width, Chips>| {
            x_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), BlkRow, Width]>(
                    w,
                )
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_w = |dev: &mut Device,
                     w: usize,
                     x_dm: &XTile<Width, Chips>,
                     qo: &mut Fp8Rows<MaxRows, Width, Chips>| {
            let sq_part: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, 1 # 8]> = dev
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
            let inv_rms_red: DmTensor<f32, Chips, Cl, RmsRedSl<Width>, m![BlkRow % 8, 1 # 8]> = dev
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
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, fp8_scale)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(sq_part);
            let inv_rms_bc: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, 1 # 8]> =
                unsafe { inv_rms_red.reshape() };
            let inv_rms_vrf: VrfTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, 1 # 8]> = dev
                .sub
                .begin(inv_rms_bc.view())
                .fetch::<m![BlkRow % 8], m![1 # 8]>()
                .collect::<m![BlkRow % 8], m![1 # 8]>()
                .to_vrf();
            drop(inv_rms_bc);

            let q_dm: DmTensor<f8e4m3, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]> = dev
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
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![Width % 8 # 32]>()
                .commit_trim::<m![Width % 8]>()
                .commit();
            drop(inv_rms_vrf);

            let q_burst: DmTensor<f8e4m3, Chips, Cl, QBurstSl<Width>, m![BlkRow % 4, Width % 256]> =
                dev.sub
                    .begin(q_dm.view())
                    .fetch::<m![BlkRow % 4, BlkRow % 8 / 4, Width % 128 / 64], m![Width % 64]>()
                    .switch::<QBurstSl<Width>, m![BlkRow % 4, Width % 128 / 64, Width % 256 / 128]>(
                        SwitchConfig::InterTranspose {
                            slice1: 2,
                            slice0: 1,
                            time0: 2,
                        },
                    )
                    .collect::<m![
                        BlkRow % 4,
                        Width % 128 / 64,
                        Width % 256 / 128,
                        Width % 64 / 32
                    ], m![Width % 32]>()
                    .commit_trim::<m![Width % 32]>()
                    .commit();
            drop(q_dm);
            q_burst.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    qo.view_mut()
                        .reshape::<Chips, m![MaxRows / 128, BlkRow, Width]>()
                }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), BlkRow, Width]>(w),
            );
        };
        load_x(device, 0, &mut x_a);
        for pair in 0..(waves / 2) {
            let (w0, w1) = (pair * 2, pair * 2 + 1);
            load_x(device, w1, &mut x_b);
            run_w(device, w0, &x_a, q_out);
            if w1 + 1 < waves {
                load_x(device, w1 + 1, &mut x_a);
            }
            run_w(device, w1, &x_b, q_out);
        }
        if waves % 2 == 1 {
            run_w(device, waves - 1, &x_a, q_out);
        }
        drop(gain_vrf);
    }
}

/// Fused clamped SwiGLU (`gate <= limit`, `up in [-limit, limit]`) + `256-B` static-scale FP8.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct SwiGluQuant<MaxRows: AxisName, Width: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (MaxRows, Width, Chips)>,
);

impl<MaxRows: AxisName, Width: AxisName, Chips: M> SwiGluQuant<MaxRows, Width, Chips> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_scaled(
        &self,
        device: &mut Device,
        gate: &Bf16Rows<MaxRows, Width, Chips>,
        up: &Bf16Rows<MaxRows, Width, Chips>,
        live: &Value<Chips>,
        limit: f32,
        fp8_scale: f32,
        q_out: &mut Fp8Rows<MaxRows, Width, Chips>,
    ) {
        const {
            assert!(Width::SIZE >= 512 && Width::SIZE.is_multiple_of(256));
            assert!(MaxRows::SIZE >= BlkRow::SIZE && MaxRows::SIZE.is_multiple_of(BlkRow::SIZE));
        }
        type Tile<W, C> = DmTensor<bf16, C, Cl, BSl<W>, m![BlkRow % 8, W % 128]>;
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
        let (mut g_a, mut g_b) = (Tile::<Width, Chips>::new(), Tile::<Width, Chips>::new());
        let (mut u_a, mut u_b) = (Tile::<Width, Chips>::new(), Tile::<Width, Chips>::new());
        let load_gu = |dev: &mut Device,
                       w: usize,
                       gd: &mut Tile<Width, Chips>,
                       ud: &mut Tile<Width, Chips>| {
            g_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), BlkRow, Width]>(
                    w,
                )
                .to_dm_view(&mut dev.tdma, gd.view_mut());
            u_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), BlkRow, Width]>(
                    w,
                )
                .to_dm_view(&mut dev.tdma, ud.view_mut());
        };
        let run_gu = |dev: &mut Device,
                      w: usize,
                      g_dm: &Tile<Width, Chips>,
                      u_dm: &Tile<Width, Chips>,
                      qo: &mut Fp8Rows<MaxRows, Width, Chips>| {
            let clamped_g: DmTensor<f32, Chips, Cl, BSl<Width>, m![BlkRow % 8, Width % 128]> = dev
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
            let silu_g: DmTensor<f32, Chips, Cl, BSl<Width>, m![BlkRow % 8, Width % 128]> = dev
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
            let clamped_u: DmTensor<f32, Chips, Cl, BSl<Width>, m![BlkRow % 8, Width % 128]> = dev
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
            let q_dm: DmTensor<f8e4m3, Chips, Cl, BSl<Width>, m![BlkRow % 8, Width % 128]> = dev
                .main
                .begin_interleaved::<HalfTwo, _, _, _, _, _>(silu_g.view(), clamped_u.view())
                .fetch::<m![BlkRow % 8, HalfTwo, Width % 128 / 8], m![Width % 8]>()
                .collect::<m![BlkRow % 8, HalfTwo, Width % 128 / 8], m![Width % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<HalfTwo, m![BlkRow % 8, Width % 128 / 8]>()
                .vector_narrow_split::<m![BlkRow % 8, Width % 128 / 4], m![Width % 4]>()
                .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), fp8_scale)
                .vector_widen_concat::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![Width % 8 # 32]>()
                .commit_trim::<m![Width % 8]>()
                .commit();
            drop(silu_g);
            drop(clamped_u);
            let q_burst: DmTensor<f8e4m3, Chips, Cl, BBurstSl<Width>, m![BlkRow % 4, Width % 256]> =
                dev.sub
                    .begin(q_dm.view())
                    .fetch::<m![BlkRow % 4, BlkRow % 8 / 4, Width % 128 / 64], m![Width % 64]>()
                    .switch::<BBurstSl<Width>, m![BlkRow % 4, Width % 128 / 64, Width % 256 / 128]>(
                        SwitchConfig::InterTranspose {
                            slice1: 2,
                            slice0: 1,
                            time0: 2,
                        },
                    )
                    .collect::<m![
                        BlkRow % 4,
                        Width % 128 / 64,
                        Width % 256 / 128,
                        Width % 64 / 32
                    ], m![Width % 32]>()
                    .commit_trim::<m![Width % 32]>()
                    .commit();
            drop(q_dm);
            q_burst.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    qo.view_mut()
                        .reshape::<Chips, m![MaxRows / 128, BlkRow, Width]>()
                }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), BlkRow, Width]>(w),
            );
        };
        load_gu(device, 0, &mut g_a, &mut u_a);
        for pair in 0..(waves / 2) {
            let (w0, w1) = (pair * 2, pair * 2 + 1);
            load_gu(device, w1, &mut g_b, &mut u_b);
            run_gu(device, w0, &g_a, &u_a, q_out);
            if w1 + 1 < waves {
                load_gu(device, w1 + 1, &mut g_a, &mut u_a);
            }
            run_gu(device, w1, &g_b, &u_b, q_out);
        }
        if waves % 2 == 1 {
            run_gu(device, waves - 1, &g_a, &u_a, q_out);
        }
    }
}
