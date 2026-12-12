//! Unbridged `ManifoldSite` collapse + RMSNorm + FP8 quantization pass.

use furiosa_opt_std::prelude::*;

use super::{
    FastRedSl, FastSl, ManifoldSiteCache, ManifoldSiteWeights, SiteCl, SiteWave, TermsPad8,
};
use crate::ops::hyper::StreamsHbm;
use crate::ops::linear::fp8::Fp8Rows;

#[allow(clippy::too_many_arguments)]
pub(super) fn read_collapse<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    weights: &ManifoldSiteWeights<Layers, Streams, Hidden, Chips>,
    layer: usize,
    streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    waves: usize,
    inv_h: f32,
    eps: f32,
    inv_scale: f32,
    cache: &ManifoldSiteCache<MaxRows, Chips>,
    act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
) {
    let s_waves = unsafe {
        streams
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
    };
    let norm_dm: DmTensor<bf16, Chips, SiteCl, FastSl<Hidden>, m![Hidden % (Hidden / 16)]> =
        weights
            .norm
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, Hidden]>(layer)
            .to_dm(&mut device.tdma);
    let gain_vrf: VrfTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![Hidden % (Hidden / 16)]> =
        device
            .sub
            .begin(norm_dm.view())
            .fetch::<m![Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
            .to_vrf();
    drop(norm_dm);

    let pre_waves = unsafe {
        cache
            .pre
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, TermsPad8]>()
    };
    let mut xc_a: DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, Streams, Hidden % (Hidden / 16)],
    > = DmTensor::new();
    let mut xc_b: DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, Streams, Hidden % (Hidden / 16)],
    > = DmTensor::new();
    let mut pr_a: DmTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, TermsPad8]> =
        DmTensor::new();
    let mut pr_b: DmTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, TermsPad8]> =
        DmTensor::new();
    let load_xp = |dev: &mut Device,
                   w: usize,
                   xd: &mut DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, Streams, Hidden % (Hidden / 16)],
    >,
                   pd: &mut DmTensor<
        f32,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, TermsPad8],
    >| {
        s_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 # (MaxRows / 128),
                SiteWave,
                Streams,
                Hidden
            ]>(w)
            .to_dm_view(&mut dev.tdma, xd.view_mut());
        pre_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 # (MaxRows / 128),
                SiteWave,
                TermsPad8
            ]>(w)
            .to_dm_view(&mut dev.tdma, pd.view_mut());
    };
    let run_xp =
        |dev: &mut Device,
         w: usize,
         x_dm: &DmTensor<
            bf16,
            Chips,
            SiteCl,
            FastSl<Hidden>,
            m![SiteWave % 4, Streams, Hidden % (Hidden / 16)],
        >,
         pre_dm: &DmTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, TermsPad8]>,
         act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>| {
            let pre_vrf: VrfTensor<
                f32,
                Chips,
                SiteCl,
                FastSl<Hidden>,
                m![SiteWave % 4, Streams, 1 # 8],
            > = dev
                .sub
                .begin(unsafe {
                    pre_dm.view().reshape::<
                    Chips,
                    SiteCl,
                    FastSl<Hidden>,
                    m![SiteWave % 4, Streams # TermsPad8],
                >()
                })
                .fetch::<m![SiteWave % 4, Streams], m![1 # 8]>()
                .collect::<m![SiteWave % 4, Streams], m![1 # 8]>()
                .to_vrf();

            let collapsed: DmTensor<
            f32,
            Chips,
            SiteCl,
            FastSl<Hidden>,
            m![SiteWave % 4, Hidden % (Hidden / 16)],
        > = dev
            .main
            .begin(x_dm.view())
            .fetch::<m![SiteWave % 4, Hidden % (Hidden / 16) / 16, Streams], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<
                m![SiteWave % 4, Hidden % (Hidden / 16) / 16, Streams, Hidden % 16 / 8],
                m![Hidden % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![SiteWave % 4, Hidden % (Hidden / 16) / 16, Streams, Hidden % 16 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &pre_vrf)
            .vector_intra_slice_reduce::<
                Streams,
                m![SiteWave % 4, Hidden % (Hidden / 16) / 16, Hidden % 16 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![SiteWave % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
            .vector_final()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
            drop(pre_vrf);

            let part_sq: DmTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, 1 # 8]> = dev
            .main
            .begin(collapsed.view())
            .fetch::<m![SiteWave % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
            .collect::<m![SiteWave % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![SiteWave % 4, Hidden % (Hidden / 16) / 4], m![Hidden % 4]>()
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0_f32,
            )
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_h)
            .vector_intra_slice_reduce::<Hidden, m![SiteWave % 4], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

            let inv_rms_red: DmTensor<f32, Chips, SiteCl, FastRedSl, m![SiteWave % 4, 1 # 8]> = dev
                .main
                .begin(part_sq.view())
                .fetch::<m![SiteWave % 4], m![1 # 8]>()
                .collect::<m![SiteWave % 4], m![1 # 8]>()
                .vector_init()
                .vector_inter_slice_reduce::<FastRedSl, m![SiteWave % 4]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, eps)
                .vector_fp_unary(FpUnaryOp::Sqrt)
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, inv_scale)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(part_sq);

            let inv_rms_bc: DmTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, 1 # 8]> =
                unsafe { inv_rms_red.reshape() };
            let inv_rms: VrfTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, 1 # 8]> =
                dev.sub
                    .begin(inv_rms_bc.view())
                    .fetch::<m![SiteWave % 4], m![1 # 8]>()
                    .collect::<m![SiteWave % 4], m![1 # 8]>()
                    .to_vrf();
            drop(inv_rms_bc);

            let q_dm: DmTensor<
            f8e4m3,
            Chips,
            SiteCl,
            FastSl<Hidden>,
            m![SiteWave % 4, Hidden % (Hidden / 16)],
        > = dev
            .main
            .begin(collapsed.view())
            .fetch::<m![SiteWave % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
            .collect::<m![SiteWave % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![SiteWave % 4, Hidden % (Hidden / 16) / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &gain_vrf)
            .vector_widen_concat::<m![SiteWave % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, -448.0_f32)
            .vector_clip(ClipBinaryOpF32::Min, 448.0_f32)
            .vector_final()
            .cast::<f8e4m3, m![Hidden % 8 # 32]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
            drop(collapsed);
            drop(inv_rms);

            q_dm.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    act_fp8
                        .view_mut()
                        .reshape::<Chips, m![MaxRows / 128, SiteWave, Hidden]>()
                }
                .tile::<m![MaxRows / 128], 1, m![
                    MaxRows / 128 = 1 #{!} (MaxRows / 128),
                    SiteWave,
                    Hidden
                ]>(w),
            );
        };

    load_xp(device, 0, &mut xc_a, &mut pr_a);
    let pairs = waves / 2;
    for pair in 0..pairs {
        let w0 = pair * 2;
        let w1 = w0 + 1;
        load_xp(device, w1, &mut xc_b, &mut pr_b);
        run_xp(device, w0, &xc_a, &pr_a, act_fp8);
        if w1 + 1 < waves {
            load_xp(device, w1 + 1, &mut xc_a, &mut pr_a);
        }
        run_xp(device, w1, &xc_b, &pr_b, act_fp8);
    }
    if waves % 2 == 1 {
        run_xp(device, waves - 1, &xc_a, &pr_a, act_fp8);
    }
    drop(gain_vrf);
}
