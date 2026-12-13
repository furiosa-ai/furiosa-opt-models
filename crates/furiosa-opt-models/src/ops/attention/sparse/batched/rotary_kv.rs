//! KV RMSNorm + interleaved R-RoPE + Window KV scatter append for [`RotaryQuant`].

use furiosa_opt_std::prelude::*;

use super::rotary::RotaryQuant;
use super::{AttnRedSl, AttnSl, Cl, Half2, OutPair, Pair2, R32, Rw};
use crate::ops::linear::fp8::Bf16Rows;
use crate::ops::pointwise::cast::Finite;
use crate::tensor::scalar::Value;

impl<MaxRows: AxisName, HeadDim: AxisName, Chips: M + 'static>
    RotaryQuant<MaxRows, HeadDim, Chips>
{
    /// Applies KV RMSNorm, interleaved R-RoPE, `kv_scale` FP8 encode, and scatters 512-B entries
    /// directly into paged `kv_cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn append_kv<PhysSlots: AxisName>(
        &self,
        device: &mut Device,
        kv_a: &Bf16Rows<MaxRows, HeadDim, Chips>,
        kv_norm_w: &HbmTensor<bf16, Chips, m![HeadDim]>,
        rope_c: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        rope_s: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        win_write_offsets: &HbmTensor<i32, Chips, m![MaxRows]>,
        live: &Value<Chips>,
        eps: f32,
        kv_scale: f32,
        kv_cache: &mut HbmTensor<f8e4m3, Chips, m![PhysSlots, HeadDim]>,
    ) {
        self.append_kv_view::<PhysSlots>(
            device,
            kv_a,
            kv_norm_w,
            rope_c,
            rope_s,
            win_write_offsets,
            live,
            eps,
            kv_scale,
            |dev, w_off, kv_fp8| {
                kv_cache
                    .view_mut()
                    .scatter::<m![PhysSlots], m![HeadDim]>()
                    .by_byte_offsets::<m![Rw]>(w_off)
                    .from_dm_view(&mut dev.tdma, kv_fp8);
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_kv_layer<Layers: AxisName, PhysSlots: AxisName>(
        &self,
        device: &mut Device,
        kv_a: &Bf16Rows<MaxRows, HeadDim, Chips>,
        kv_norm_w: &HbmTensor<bf16, Chips, m![HeadDim]>,
        rope_c: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        rope_s: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        win_write_offsets: &HbmTensor<i32, Chips, m![MaxRows]>,
        live: &Value<Chips>,
        eps: f32,
        kv_scale: f32,
        layer: usize,
        kv_pool: &mut HbmTensor<f8e4m3, Chips, m![Layers, PhysSlots, HeadDim]>,
    ) {
        self.append_kv_view::<PhysSlots>(
            device,
            kv_a,
            kv_norm_w,
            rope_c,
            rope_s,
            win_write_offsets,
            live,
            eps,
            kv_scale,
            |dev, w_off, kv_fp8| {
                kv_pool
                    .view_mut()
                    .tile::<m![Layers], 1, m![Layers = 1 #{!} Layers, PhysSlots, HeadDim]>(layer)
                    .scatter::<m![Layers = 1 #{!} Layers, PhysSlots], m![HeadDim]>()
                    .by_byte_offsets::<m![Rw]>(w_off)
                    .from_dm_view(&mut dev.tdma, kv_fp8);
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn append_kv_view<PhysSlots: AxisName>(
        &self,
        device: &mut Device,
        kv_a: &Bf16Rows<MaxRows, HeadDim, Chips>,
        kv_norm_w: &HbmTensor<bf16, Chips, m![HeadDim]>,
        rope_c: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        rope_s: &HbmTensor<f32, Chips, m![MaxRows, HeadDim / 2]>,
        win_write_offsets: &HbmTensor<i32, Chips, m![MaxRows]>,
        live: &Value<Chips>,
        eps: f32,
        kv_scale: f32,
        mut scatter_wave: impl FnMut(
            &mut Device,
            HbmTensorView<'_, i32, Chips, m![Rw]>,
            DmTensorView<'_, f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 128]>,
        ),
    ) {
        const {
            assert!(HeadDim::SIZE == 512);
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        if waves == 0 {
            return;
        }
        let inv_hd = const { 1.0_f32 / HeadDim::SIZE as f32 };
        let g_dm: DmTensor<bf16, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 128]> =
            kv_norm_w.to_dm(&mut device.tdma);
        let g_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 128]> = device
            .sub
            .begin(g_dm.view())
            .fetch::<m![HeadDim % 128 / 16], m![HeadDim % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![HeadDim % 128 / 8], m![HeadDim % 8]>()
            .to_vrf();
        drop(g_dm);

        let kv_w = unsafe {
            kv_a.view()
                .reshape::<Chips, m![MaxRows / 128, Rw, HeadDim / 128, HeadDim % 128]>()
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
        let off_w = unsafe {
            win_write_offsets
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw]>()
        };

        for w in 0..waves {
            let x_dm: DmTensor<bf16, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 128]> = kv_w
                .clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, HeadDim % 128],
                >(w)
                .to_dm(&mut device.tdma);
            let part_sq: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![1 # 8]> = device
                .main
                .begin(x_dm.view())
                .fetch::<m![HeadDim % 128 / 16], m![HeadDim % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![HeadDim % 128 / 8], m![HeadDim % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![HeadDim % 128 / 4], m![HeadDim % 4]>()
                .vector_fp_binary_with_mode(
                    FpBinaryOp::MulF(FpMulAlu::Mul0),
                    BinaryArgMode::Mode00,
                    0.0_f32,
                )
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_hd)
                .vector_intra_slice_reduce::<HeadDim, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let inv_rms_red: DmTensor<f32, Chips, Cl, AttnRedSl, m![1 # 8]> = device
                .main
                .begin(part_sq.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<AttnRedSl, m![1]>(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, eps)
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, kv_scale)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(part_sq);
            let inv_rms_bc: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![1 # 8]> =
                unsafe { inv_rms_red.reshape() };
            let inv_rms: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![1 # 8]> = device
                .sub
                .begin(inv_rms_bc.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            drop(inv_rms_bc);

            let normed: DmTensor<bf16, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 128]> = device
                .main
                .begin(x_dm.view())
                .fetch::<m![HeadDim % 128 / 16], m![HeadDim % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![HeadDim % 128 / 8], m![HeadDim % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![HeadDim % 128 / 4], m![HeadDim % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &g_vrf)
                .vector_widen_concat::<m![HeadDim % 128 / 8], m![HeadDim % 8]>()
                .vector_final()
                .cast::<bf16, m![HeadDim % 8 # 16]>()
                .commit_trim::<m![HeadDim % 8]>()
                .commit();
            drop(x_dm);
            drop(inv_rms);

            let lco_dm: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![OutPair, R32]> = rc_w
                .clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, OutPair, R32],
                >(w)
                .to_dm(&mut device.tdma);
            let rco_dm: DmTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![OutPair, R32]> = rs_w
                .clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, HeadDim / 128, OutPair, R32],
                >(w)
                .to_dm(&mut device.tdma);
            let lco_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![OutPair, R32]> = device
                .sub
                .begin(lco_dm.view())
                .fetch::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .collect::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .to_vrf();
            let rco_vrf: VrfTensor<f32, Chips, Cl, AttnSl<HeadDim>, m![OutPair, R32]> = device
                .sub
                .begin(rco_dm.view())
                .fetch::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .collect::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .to_vrf();
            drop(lco_dm);
            drop(rco_dm);

            let mut kv_fp8_h: DmTensor<
                f8e4m3,
                Chips,
                Cl,
                AttnSl<HeadDim>,
                m![Half2, OutPair, R32],
            > = DmTensor::new();
            let n_h0: DmTensorView<'_, bf16, Chips, Cl, AttnSl<HeadDim>, m![Half2, OutPair, R32]> =
                unsafe { normed.view().reshape() };
            device
                .main
                .begin(n_h0.tile::<m![Half2], 1, m![Half2 = 1 # 2, OutPair, R32]>(0))
                .fetch::<m![OutPair, R32 / 16], m![R32 % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![R32 % 8 # 32]>()
                .commit_trim::<m![R32 % 8]>()
                .commit_view(
                    kv_fp8_h
                        .view_mut()
                        .tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, OutPair, R32]>(0),
                );
            let n_h: DmTensorView<'_, bf16, Chips, Cl, AttnSl<HeadDim>, m![Half2, Pair2, R32]> =
                unsafe { normed.view().reshape() };
            let n_h1 = n_h.tile::<m![Half2], 1, m![Half2 = 1 # 2, Pair2, R32]>(1);
            device
                .main
                .begin_interleaved::<OutPair, _, _, _, _, _>(n_h1.clone(), n_h1)
                .fetch::<m![OutPair, Pair2, R32 / 16], m![R32 % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![OutPair, Pair2, R32 / 8], m![R32 % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Pair2, m![OutPair, R32 / 8]>()
                .vector_narrow_split::<m![OutPair, R32 / 4], m![R32 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &lco_vrf, ())
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), &rco_vrf)
                .vector_fp_zip(FpBinaryOp::AddF)
                .vector_widen_concat::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![R32 % 8 # 32]>()
                .commit_trim::<m![R32 % 8]>()
                .commit_view(
                    kv_fp8_h
                        .view_mut()
                        .tile::<m![Half2], 1, m![Half2 = 1 #{!} 2, OutPair, R32]>(1),
                );
            drop(normed);
            drop(lco_vrf);
            drop(rco_vrf);
            let kv_fp8: DmTensor<f8e4m3, Chips, Cl, AttnSl<HeadDim>, m![HeadDim % 128]> =
                unsafe { kv_fp8_h.reshape() };
            let w_off: HbmTensor<i32, Chips, m![Rw]> = unsafe {
                off_w
                    .clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw]>(w)
                    .alias()
            };
            scatter_wave(device, w_off.view(), kv_fp8.view());
        }
        drop(g_vrf);
    }
}
