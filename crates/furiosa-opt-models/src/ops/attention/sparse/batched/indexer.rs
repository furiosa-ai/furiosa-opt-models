//! Indexer R-RoPE + Sylvester Hadamard transform + dynamic FP8 quant + effective weight scale ([`IndexPrep`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    Cl, Half2, Half64, INV_FP8_MAX, IdxD128, IdxH64, IdxOut128, MAG_MASK, OutPair, Pair2, R32, Rw,
    SCALE_FLOOR,
};
use crate::load::Load;
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

/// Prepares index queries (R-RoPE + Hadamard + FP8 quant) and effective per-head weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct IndexPrep<MaxRows: AxisName, Chips: M = Chip>(PhantomData<fn() -> (MaxRows, Chips)>);

impl<MaxRows: AxisName, Chips: M> IndexPrep<MaxRows, Chips> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        device: &mut Device,
        idx_q_bf16: &HbmTensor<bf16, Chips, m![MaxRows, IdxH64, IdxD128]>,
        rope_c: &HbmTensor<f32, Chips, m![MaxRows, Half64]>,
        rope_s: &HbmTensor<f32, Chips, m![MaxRows, Half64]>,
        hadamard_128: &HbmTensor<bf16, Chips, m![IdxOut128, IdxD128]>,
        idx_w_f32: &HbmTensor<f32, Chips, m![MaxRows, IdxH64]>,
        live: &Value<Chips>,
        idx_q_fp8: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, IdxH64, IdxD128]>,
        idx_w_eff: &mut HbmTensor<f32, Chips, m![MaxRows, IdxH64]>,
    ) {
        const {
            assert!(MaxRows::SIZE >= Rw::SIZE && MaxRows::SIZE.is_multiple_of(Rw::SIZE));
        }
        type IdxQSl = m![Rw % 64, IdxH64 / 16];
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Rw::SIZE - 1) / Rw::SIZE;
        if waves == 0 {
            return;
        }
        let h_dm: DmTensor<bf16, Chips, Cl, IdxQSl, m![IdxOut128, IdxD128]> =
            hadamard_128.to_dm(&mut device.tdma);
        let h_trf: TrfTensor<
            bf16,
            Chips,
            Cl,
            IdxQSl,
            m![IdxOut128 % 8],
            m![IdxOut128 / 8, IdxD128],
        > = device
            .sub
            .begin(h_dm.view())
            .fetch::<m![IdxOut128 % 8, IdxOut128 / 8, IdxD128 / 16], m![IdxD128 % 16]>()
            .collect::<m![IdxOut128 % 8, IdxOut128 / 8, IdxD128 / 16], m![IdxD128 % 16]>()
            .to_trf();
        drop(h_dm);

        let q_w = unsafe {
            idx_q_bf16
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, IdxH64 / 16, IdxH64 % 16, IdxD128]>()
        };
        let rc_w = unsafe {
            rope_c
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, OutPair, R32]>()
        };
        let rs_w = unsafe {
            rope_s
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, OutPair, R32]>()
        };
        let wp_w = unsafe {
            idx_w_f32
                .view()
                .reshape::<Chips, m![MaxRows / 128, Rw, IdxH64 / 16, IdxH64 % 16]>()
        };

        type QTile<C> = DmTensor<bf16, C, Cl, IdxQSl, m![IdxH64 % 16, IdxD128]>;
        type RTile<C> = DmTensor<f32, C, Cl, IdxQSl, m![OutPair, R32]>;
        type WTile<C> = DmTensor<f32, C, Cl, IdxQSl, m![IdxH64 % 16]>;
        let (mut q_a, mut q_b) = (QTile::<Chips>::new(), QTile::<Chips>::new());
        let (mut c_a, mut c_b) = (RTile::<Chips>::new(), RTile::<Chips>::new());
        let (mut s_a, mut s_b) = (RTile::<Chips>::new(), RTile::<Chips>::new());
        let (mut w_a, mut w_b) = (WTile::<Chips>::new(), WTile::<Chips>::new());

        let load_w = |dev: &mut Device,
                      w: usize,
                      qd: &mut QTile<Chips>,
                      cd: &mut RTile<Chips>,
                      sd: &mut RTile<Chips>,
                      wd: &mut WTile<Chips>| {
            q_w.clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IdxH64 / 16, IdxH64 % 16, IdxD128],
                >(w)
                .to_dm_view(&mut dev.tdma, qd.view_mut());
            rc_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, OutPair, R32]>(
                    w,
                )
                .to_dm_view(&mut dev.tdma, cd.view_mut());
            rs_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, OutPair, R32]>(
                    w,
                )
                .to_dm_view(&mut dev.tdma, sd.view_mut());
            wp_w.clone()
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 # (MaxRows / 128), Rw, IdxH64 / 16, IdxH64 % 16],
                >(w)
                .to_dm_view(&mut dev.tdma, wd.view_mut());
        };
        let run_w = |dev: &mut Device,
                     w: usize,
                     q_dm: &QTile<Chips>,
                     lco_dm: &RTile<Chips>,
                     rco_dm: &RTile<Chips>,
                     wp_dm: &WTile<Chips>,
                     iq_out: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, IdxH64, IdxD128]>,
                     iw_out: &mut HbmTensor<f32, Chips, m![MaxRows, IdxH64]>| {
            let lco_vrf: VrfTensor<f32, Chips, Cl, IdxQSl, m![OutPair, R32]> = dev
                .sub
                .begin(lco_dm.view())
                .fetch::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .collect::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .to_vrf();
            let rco_vrf: VrfTensor<f32, Chips, Cl, IdxQSl, m![OutPair, R32]> = dev
                .sub
                .begin(rco_dm.view())
                .fetch::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .collect::<m![OutPair, R32 / 8], m![R32 % 8]>()
                .to_vrf();

            let mut rot_h: DmTensor<bf16, Chips, Cl, IdxQSl, m![IdxH64 % 16, Half2, OutPair, R32]> =
                DmTensor::new();
            let q_h0: DmTensorView<
                '_,
                bf16,
                Chips,
                Cl,
                IdxQSl,
                m![IdxH64 % 16, Half2, OutPair, R32],
            > = unsafe { q_dm.view().reshape() };
            dev.main
                .begin(q_h0.tile::<m![Half2], 1, m![IdxH64 % 16, Half2 = 1 # 2, OutPair, R32]>(0))
                .fetch::<m![IdxH64 % 16, OutPair, R32 / 16], m![R32 % 16]>()
                .collect::<m![IdxH64 % 16, OutPair, R32 / 16], m![R32 % 16]>()
                .commit_trim::<m![R32 % 16]>()
                .commit_view(
                    rot_h
                        .view_mut()
                        .tile::<m![Half2], 1, m![IdxH64 % 16, Half2 = 1 #{!} 2, OutPair, R32]>(0),
                );
            let q_h: DmTensorView<'_, bf16, Chips, Cl, IdxQSl, m![IdxH64 % 16, Half2, Pair2, R32]> =
                unsafe { q_dm.view().reshape() };
            let q_h1 = q_h.tile::<m![Half2], 1, m![IdxH64 % 16, Half2 = 1 # 2, Pair2, R32]>(1);
            dev.main
                .begin_interleaved::<OutPair, _, _, _, _, _>(q_h1.clone(), q_h1)
                .fetch::<m![IdxH64 % 16, OutPair, Pair2, R32 / 16], m![R32 % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![IdxH64 % 16, OutPair, Pair2, R32 / 8], m![R32 % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Pair2, m![IdxH64 % 16, OutPair, R32 / 8]>()
                .vector_narrow_split::<m![IdxH64 % 16, OutPair, R32 / 4], m![R32 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &lco_vrf, ())
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), &rco_vrf)
                .vector_fp_zip(FpBinaryOp::AddF)
                .vector_widen_concat::<m![IdxH64 % 16, OutPair, R32 / 8], m![R32 % 8]>()
                .vector_final()
                .cast::<bf16, m![R32 % 8 # 16]>()
                .commit_trim::<m![R32 % 8]>()
                .commit_view(
                    rot_h
                        .view_mut()
                        .tile::<m![Half2], 1, m![IdxH64 % 16, Half2 = 1 #{!} 2, OutPair, R32]>(1),
                );
            drop(lco_vrf);
            drop(rco_vrf);
            let rot_bf16: DmTensor<bf16, Chips, Cl, IdxQSl, m![IdxH64 % 16, IdxD128]> =
                unsafe { rot_h.reshape() };

            let had_out: DmTensor<f32, Chips, Cl, IdxQSl, m![IdxH64 % 16, IdxOut128]> = dev
                .main
                .begin(rot_bf16.view())
                .fetch::<m![IdxH64 % 16, IdxD128 / 16], m![IdxD128 % 16]>()
                .collect::<m![IdxH64 % 16, IdxD128 / 16], m![IdxD128 % 16]>()
                .contract_outer::<
                    m![IdxH64 % 16, IdxD128 / 32, IdxOut128 / 8],
                    m![IdxD128 % 32],
                    _,
                    _,
                    _,
                >(&h_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![IdxH64 % 16, IdxOut128 / 8]>()
                .contract_lane::<m![IdxH64 % 16, IdxOut128 / 8], m![IdxOut128 % 8]>(
                    LaneMode::Interleaved,
                )
                .commit_trim::<m![IdxOut128 % 8]>()
                .commit();
            drop(rot_bf16);
            let had_f32: DmTensor<f32, Chips, Cl, IdxQSl, m![IdxH64 % 16, IdxD128]> =
                unsafe { had_out.reshape() };

            let sc_dm: DmTensor<f32, Chips, Cl, IdxQSl, m![IdxH64 % 16, 1 # 8]> = dev
                .main
                .begin(had_f32.view())
                .fetch::<m![IdxH64 % 16, IdxD128 / 8], m![IdxD128 % 8]>()
                .collect::<m![IdxH64 % 16, IdxD128 / 8], m![IdxD128 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, MAG_MASK)
                .vector_narrow_split::<m![IdxH64 % 16, IdxD128 / 4], m![IdxD128 % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), INV_FP8_MAX)
                .vector_intra_slice_reduce::<IdxD128, m![IdxH64 % 16], m![1 # 4]>(
                    IntraSliceReduceOpF32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_clip(ClipBinaryOpF32::Max, SCALE_FLOOR)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let sc_flat: DmTensor<f32, Chips, Cl, IdxQSl, m![IdxH64 % 16]> = dev
                .main
                .begin(sc_dm.view())
                .fetch::<m![IdxH64 % 16], m![1 # 8]>()
                .collect::<m![IdxH64 % 16], m![1 # 8]>()
                .transpose::<m![IdxH64 % 16 / 2], m![IdxH64 % 2 # 8]>()
                .commit_trim::<m![IdxH64 % 2]>()
                .commit();
            let wp_eff: DmTensor<f32, Chips, Cl, IdxQSl, m![IdxH64 % 16]> = dev
                .main
                .begin_interleaved::<Pair2, _, _, _, _, _>(wp_dm.view(), sc_flat.view())
                .fetch::<m![IdxH64 % 16 / 8, Pair2], m![IdxH64 % 8]>()
                .collect::<m![IdxH64 % 16 / 8, Pair2], m![IdxH64 % 8]>()
                .vector_init()
                .vector_intra_slice_unzip::<Pair2, m![IdxH64 % 16 / 8]>()
                .vector_narrow_split::<m![IdxH64 % 16 / 4], m![IdxH64 % 4]>()
                .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
                .vector_widen_concat::<m![IdxH64 % 16 / 8], m![IdxH64 % 8]>()
                .vector_final()
                .commit_trim::<m![IdxH64 % 8]>()
                .commit();
            drop(sc_flat);
            wp_eff.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    iw_out
                        .view_mut()
                        .reshape::<Chips, m![MaxRows / 128, Rw, IdxH64 / 16, IdxH64 % 16]>()
                }
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rw, IdxH64 / 16, IdxH64 % 16],
                >(w),
            );
            drop(wp_eff);

            let sc_vrf: VrfTensor<f32, Chips, Cl, IdxQSl, m![IdxH64 % 16, 1 # 8]> = dev
                .sub
                .begin(sc_dm.view())
                .fetch::<m![IdxH64 % 16], m![1 # 8]>()
                .collect::<m![IdxH64 % 16], m![1 # 8]>()
                .to_vrf();
            drop(sc_dm);
            let q_out: DmTensor<f8e4m3, Chips, Cl, IdxQSl, m![IdxH64 % 16, IdxD128]> = dev
                .main
                .begin(had_f32.view())
                .fetch::<m![IdxH64 % 16, IdxD128 / 8], m![IdxD128 % 8]>()
                .collect::<m![IdxH64 % 16, IdxD128 / 8], m![IdxD128 % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![IdxH64 % 16, IdxD128 / 4], m![IdxD128 % 4]>()
                .vector_fp_div(&sc_vrf)
                .vector_widen_concat::<m![IdxH64 % 16, IdxD128 / 8], m![IdxD128 % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![IdxD128 % 8 # 32]>()
                .commit_trim::<m![IdxD128 % 8]>()
                .commit();
            drop(had_f32);
            drop(sc_vrf);
            q_out.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    iq_out
                        .view_mut()
                        .reshape::<Chips, m![MaxRows / 128, Rw, IdxH64 / 16, IdxH64 % 16, IdxD128]>()
                }
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Rw, IdxH64 / 16, IdxH64 % 16, IdxD128],
                >(w),
            );
        };

        load_w(device, 0, &mut q_a, &mut c_a, &mut s_a, &mut w_a);
        let pairs = waves / 2;
        for pair in 0..pairs {
            let w0 = pair * 2;
            let w1 = w0 + 1;
            load_w(device, w1, &mut q_b, &mut c_b, &mut s_b, &mut w_b);
            run_w(device, w0, &q_a, &c_a, &s_a, &w_a, idx_q_fp8, idx_w_eff);
            if w1 + 1 < waves {
                load_w(device, w1 + 1, &mut q_a, &mut c_a, &mut s_a, &mut w_a);
            }
            run_w(device, w1, &q_b, &c_b, &s_b, &w_b, idx_q_fp8, idx_w_eff);
        }
        if waves % 2 == 1 {
            run_w(
                device,
                waves - 1,
                &q_a,
                &c_a,
                &s_a,
                &w_a,
                idx_q_fp8,
                idx_w_eff,
            );
        }
        drop(h_trf);
    }
}
