//! Zero-`StoS` 1-wave 512-slice VRF `Sinkhorn<20>` and 16-channel `512-B`-burst
//! single-pass `Terms(5)` `ManifoldMix` hyper-connection site leaves.

use furiosa_opt_std::prelude::*;

use super::{EPSILON, SINKHORN_ITERS, Sinkhorn, StreamsHbm, decode_eps};
use crate::ops::linear::fp8::{Bf16Rows, Fp8Rows};
use crate::tensor::scalar::Value;

axes![
    SiteWave = 128,
    SinkWave = 512,
    HcMix = 24,
    HcGrp = 6,
    HcDst = 4,
    Terms5 = 5,
    TermsPad8 = 8
];

type SiteCl = m![SiteWave / 64];
type SiteJoinSl<S, H> = m![S, H / 64];
type SiteJoin256Sl<S, H> = m![S, H / 128, SiteWave % 64 / 32];
type FastSl<H> = m![SiteWave % 64 / 4, H / (H / 16)];
type FastRedSl = m![SiteWave % 64 / 4, 1 # 16];
type SinkCl = m![SinkWave / 256];
type SinkSl = m![SinkWave % 256];

#[derive(DeviceSend)]
pub struct ManifoldSiteWeights<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Chips: M + 'static,
> {
    pub hc_w: HbmTensor<bf16, Chips, m![Layers, Streams, Hidden / 64, HcMix, Hidden % 64]>,
    pub hc_scale: HbmTensor<f32, Chips, m![Layers, HcMix]>,
    pub hc_base: HbmTensor<f32, Chips, m![Layers, HcMix]>,
    pub norm: HbmTensor<bf16, Chips, m![Layers, Hidden]>,
}

#[derive(DeviceSend)]
pub struct ManifoldSiteCache<MaxRows: AxisName, Chips: M + 'static> {
    pub hc_logits: HbmTensor<f32, Chips, m![MaxRows, HcMix]>,
    pub pre: HbmTensor<f32, Chips, m![MaxRows, TermsPad8]>,
    pub mix_w: HbmTensor<f32, Chips, m![MaxRows, TermsPad8, HcDst]>,
}

#[allow(clippy::too_many_arguments)]
pub fn run_manifold_site_read<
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
    live: &Value<Chips>,
    inv_scale: f32,
    cache: &mut ManifoldSiteCache<MaxRows, Chips>,
    act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
) {
    const {
        assert!(Streams::SIZE == 4);
        assert!(Hidden::SIZE == 4096);
        assert!(MaxRows::SIZE >= SinkWave::SIZE && MaxRows::SIZE.is_multiple_of(SinkWave::SIZE));
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let waves = (n_rows + SiteWave::SIZE - 1) / SiteWave::SIZE;
    if waves == 0 {
        return;
    }

    let eps = const { decode_eps::<EPSILON>() };
    let inv_joined = const { 1.0_f32 / (Streams::SIZE * Hidden::SIZE) as f32 };
    let eps_part = const { decode_eps::<EPSILON>() / 256.0_f32 };
    let inv_h = const { 1.0_f32 / Hidden::SIZE as f32 };

    let w_dm: DmTensor<bf16, Chips, SiteCl, SiteJoinSl<Streams, Hidden>, m![HcMix, Hidden % 64]> =
        weights
            .hc_w
            .view()
            .tile::<m![Layers], 1, m![
                Layers = 1 # Layers,
                Streams,
                Hidden / 64,
                HcMix,
                Hidden % 64
            ]>(layer)
            .to_dm(&mut device.tdma);
    let w_trf: TrfTensor<
        bf16,
        Chips,
        SiteCl,
        SiteJoinSl<Streams, Hidden>,
        m![HcMix % 8],
        m![HcMix / 8, Hidden % 64],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![HcMix % 8, HcMix / 8, Hidden % 64 / 16], m![Hidden % 16]>()
        .collect::<m![HcMix % 8, HcMix / 8, Hidden % 64 / 16], m![Hidden % 16]>()
        .to_trf();
    drop(w_dm);

    let s_waves = unsafe {
        streams
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
    };
    let mut xj_a: DmTensor<
        bf16,
        Chips,
        SiteCl,
        SiteJoin256Sl<Streams, Hidden>,
        m![SiteWave % 32, Hidden % 128],
    > = DmTensor::new();
    let mut xj_b: DmTensor<
        bf16,
        Chips,
        SiteCl,
        SiteJoin256Sl<Streams, Hidden>,
        m![SiteWave % 32, Hidden % 128],
    > = DmTensor::new();
    let load_xj = |dev: &mut Device,
                   w: usize,
                   dst: &mut DmTensor<
        bf16,
        Chips,
        SiteCl,
        SiteJoin256Sl<Streams, Hidden>,
        m![SiteWave % 32, Hidden % 128],
    >| {
        s_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 # (MaxRows / 128),
                SiteWave,
                Streams,
                Hidden
            ]>(w)
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    let run_xj = |dev: &mut Device,
                  w: usize,
                  x_256: &DmTensor<
        bf16,
        Chips,
        SiteCl,
        SiteJoin256Sl<Streams, Hidden>,
        m![SiteWave % 32, Hidden % 128],
    >,
                  hc_logits: &mut HbmTensor<f32, Chips, m![MaxRows, HcMix]>| {
        let x_join_raw: DmTensor<
            bf16,
            Chips,
            SiteCl,
            SiteJoinSl<Streams, Hidden>,
            m![SiteWave % 32, Hidden % 64 / 16, SiteWave % 64 / 32, Hidden % 16],
        > = dev
            .sub
            .begin(x_256.view())
            .fetch::<m![SiteWave % 32, Hidden % 64 / 16, Hidden % 128 / 64], m![Hidden % 16]>()
            .switch::<
                SiteJoinSl<Streams, Hidden>,
                m![SiteWave % 32, Hidden % 64 / 16, SiteWave % 64 / 32],
            >(SwitchConfig::InterTranspose {
                slice1: 2,
                slice0: 1,
                time0: 1,
            })
            .collect::<m![SiteWave % 32, Hidden % 64 / 16, SiteWave % 64 / 32], m![Hidden % 16]>()
            .commit_trim::<m![Hidden % 16]>()
            .commit();

        let mean_sq: DmTensor<f32, Chips, SiteCl, m![1 # 256], m![SiteWave % 64, 1 # 8]> = dev
            .main
            .begin(x_join_raw.view())
            .fetch::<m![SiteWave % 64 / 32, SiteWave % 32, Hidden % 64 / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![SiteWave % 64, Hidden % 64 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![SiteWave % 64, Hidden % 64 / 4], m![Hidden % 4]>()
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0_f32,
            )
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_joined)
            .vector_intra_slice_reduce::<Hidden, m![SiteWave % 64], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, eps_part)
            .vector_inter_slice_reduce::<m![1 # 256], m![SiteWave % 64]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();

        let mean_sq_bc: DmTensor<
            f32,
            Chips,
            SiteCl,
            SiteJoinSl<Streams, Hidden>,
            m![SiteWave % 64, 1 # 8],
        > = unsafe { mean_sq.reshape() };
        let inv_rms_join: VrfTensor<
            f32,
            Chips,
            SiteCl,
            SiteJoinSl<Streams, Hidden>,
            m![SiteWave % 64, 1 # 8],
        > = dev
            .sub
            .begin(mean_sq_bc.view())
            .fetch::<m![SiteWave % 64], m![1 # 8]>()
            .collect::<m![SiteWave % 64], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
        drop(mean_sq_bc);

        let x_norm: DmTensor<
            bf16,
            Chips,
            SiteCl,
            SiteJoinSl<Streams, Hidden>,
            m![SiteWave % 64, Hidden % 64],
        > = dev
            .main
            .begin(x_join_raw.view())
            .fetch::<m![SiteWave % 64 / 32, SiteWave % 32, Hidden % 64 / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![SiteWave % 64, Hidden % 64 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![SiteWave % 64, Hidden % 64 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms_join)
            .vector_widen_concat::<m![SiteWave % 64, Hidden % 64 / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
        drop(x_join_raw);
        drop(inv_rms_join);

        let mix_all: DmTensor<f32, Chips, SiteCl, m![1 # 256], m![SiteWave % 64, HcMix]> = dev
            .main
            .begin(x_norm.view())
            .fetch::<m![SiteWave % 64, Hidden % 64 / 16], m![Hidden % 16]>()
            .collect::<m![SiteWave % 64, Hidden % 64 / 16], m![Hidden % 16]>()
            .contract_outer::<
                m![SiteWave % 64, Hidden % 64 / 16, HcMix / 8],
                m![Hidden % 16],
                _,
                _,
                _,
            >(&w_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![SiteWave % 64, HcMix / 8]>()
            .contract_lane::<m![SiteWave % 64, HcMix / 8], m![HcMix % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<m![1 # 256], m![SiteWave % 64, HcMix / 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![HcMix % 8]>()
            .commit();
        drop(x_norm);

        mix_all.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                hc_logits
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 128, SiteWave, HcMix]>()
            }
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 #{!} (MaxRows / 128),
                SiteWave,
                HcMix
            ]>(w),
        );
    };

    load_xj(device, 0, &mut xj_a);
    let pairs = waves / 2;
    for pair in 0..pairs {
        let w0 = pair * 2;
        let w1 = w0 + 1;
        load_xj(device, w1, &mut xj_b);
        run_xj(device, w0, &xj_a, &mut cache.hc_logits);
        if w1 + 1 < waves {
            load_xj(device, w1 + 1, &mut xj_a);
        }
        run_xj(device, w1, &xj_b, &mut cache.hc_logits);
    }
    if waves % 2 == 1 {
        run_xj(device, waves - 1, &xj_a, &mut cache.hc_logits);
    }
    drop(xj_a);
    drop(xj_b);
    drop(w_trf);

    let scale_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = weights
        .hc_scale
        .view()
        .tile::<m![Layers], 1, m![Layers = 1 # Layers, HcMix]>(layer)
        .to_dm(&mut device.tdma);
    let scale_vrf: VrfTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = device
        .sub
        .begin(scale_dm.view())
        .fetch::<m![HcMix / 8], m![HcMix % 8]>()
        .collect::<m![HcMix / 8], m![HcMix % 8]>()
        .to_vrf();
    drop(scale_dm);

    let base_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = weights
        .hc_base
        .view()
        .tile::<m![Layers], 1, m![Layers = 1 # Layers, HcMix]>(layer)
        .to_dm(&mut device.tdma);
    let base_vrf: VrfTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = device
        .sub
        .begin(base_dm.view())
        .fetch::<m![HcMix / 8], m![HcMix % 8]>()
        .collect::<m![HcMix / 8], m![HcMix % 8]>()
        .to_vrf();
    drop(base_dm);

    let sink_chunks = (n_rows + SinkWave::SIZE - 1) / SinkWave::SIZE;
    let logits_chunks = unsafe {
        cache
            .hc_logits
            .view()
            .reshape::<Chips, m![MaxRows / 512, SinkWave, HcMix]>()
    };
    for chunk in 0..sink_chunks {
        let raw_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = logits_chunks
            .clone()
            .tile::<m![MaxRows / 512], 1, m![MaxRows / 512 = 1 # (MaxRows / 512), SinkWave, HcMix]>(
                chunk,
            )
            .to_dm(&mut device.tdma);

        let mix_aff: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = device
            .main
            .begin(raw_dm.view())
            .fetch::<m![HcMix / 8], m![HcMix % 8]>()
            .collect::<m![HcMix / 8], m![HcMix % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![HcMix / 4], m![HcMix % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &base_vrf)
            .vector_widen_concat::<m![HcMix / 8], m![HcMix % 8]>()
            .vector_final()
            .commit_trim::<m![HcMix % 8]>()
            .commit();
        drop(raw_dm);

        let mix_grp = unsafe {
            mix_aff
                .view()
                .reshape::<Chips, SinkCl, SinkSl, m![HcGrp, HcDst]>()
        };

        let pre_dm_pad: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcDst # 8]> = device
            .main
            .begin(
                mix_grp
                    .clone()
                    .tile::<m![HcGrp], 1, m![HcGrp = 1 # HcGrp, HcDst]>(0),
            )
            .fetch::<m![1], m![HcDst # 8]>()
            .collect::<m![1], m![HcDst # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![HcDst # 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::AddF, eps)
            .vector_widen_pad::<m![HcDst # 8]>()
            .vector_final()
            .commit_trim::<m![HcDst # 8]>()
            .commit();
        let pre_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![TermsPad8]> =
            unsafe { pre_dm_pad.reshape() };
        pre_dm.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                cache
                    .pre
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 512, SinkWave, TermsPad8]>()
            }
            .tile::<m![MaxRows / 512], 1, m![
                MaxRows / 512 = 1 #{!} (MaxRows / 512),
                SinkWave,
                TermsPad8
            ]>(chunk),
        );
        drop(pre_dm);

        let mut mix_w_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![1, TermsPad8, HcDst]> =
            DmTensor::new();
        device
            .main
            .begin(
                mix_grp
                    .clone()
                    .tile::<m![HcGrp], 1, m![HcGrp = 1 # HcGrp, HcDst]>(1),
            )
            .fetch::<m![1], m![HcDst # 8]>()
            .collect::<m![1], m![HcDst # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![HcDst # 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 2.0_f32)
            .vector_widen_pad::<m![HcDst # 8]>()
            .vector_final()
            .commit_trim::<m![HcDst]>()
            .commit_view(
                mix_w_dm
                    .view_mut()
                    .tile::<m![TermsPad8], 1, m![1, TermsPad8 = 1 #{!} TermsPad8, HcDst]>(
                        Streams::SIZE,
                    ),
            );

        let res_logits_raw: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcGrp = 4, HcDst]> = device
            .main
            .begin(mix_grp.tile::<m![HcGrp], 4, m![HcGrp = 4 # HcGrp, HcDst]>(2))
            .fetch::<m![HcGrp = 4], m![HcDst # 8]>()
            .collect::<m![HcGrp = 4], m![HcDst # 8]>()
            .commit_trim::<m![HcDst]>()
            .commit();
        drop(mix_aff);
        let res_logits: DmTensor<f32, Chips, SinkCl, SinkSl, m![1, Streams, HcDst]> =
            unsafe { res_logits_raw.reshape() };

        Sinkhorn::<Streams, SINKHORN_ITERS, EPSILON>::balance_dm::<
            Chips,
            SinkCl,
            SinkSl,
            m![1],
            Streams,
            HcDst,
            _,
        >(device, res_logits.view(), unsafe {
            mix_w_dm
                .view_mut()
                .reshape::<Chips, SinkCl, SinkSl, m![1, Streams # TermsPad8, HcDst]>()
        });
        drop(res_logits);

        unsafe {
            mix_w_dm
                .view()
                .reshape::<Chips, SinkCl, SinkSl, m![TermsPad8, HcDst]>()
        }
        .to_hbm_view(
            &mut device.tdma,
            unsafe {
                cache
                    .mix_w
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 512, SinkWave, TermsPad8, HcDst]>()
            }
            .tile::<m![MaxRows / 512], 1, m![
                MaxRows / 512 = 1 #{!} (MaxRows / 512),
                SinkWave,
                TermsPad8,
                HcDst
            ]>(chunk),
        );
        drop(mix_w_dm);
    }
    drop(scale_vrf);
    drop(base_vrf);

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

#[allow(clippy::too_many_arguments)]
pub fn run_manifold_site_write<
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    branch: &Bf16Rows<MaxRows, Hidden, Chips>,
    cache: &ManifoldSiteCache<MaxRows, Chips>,
    live: &Value<Chips>,
    out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
) {
    const {
        assert!(Streams::SIZE == 4);
        assert!(Hidden::SIZE == 4096);
        assert!(MaxRows::SIZE >= SiteWave::SIZE && MaxRows::SIZE.is_multiple_of(SiteWave::SIZE));
    }
    let n_rows = live.extent::<m![MaxRows]>();
    let waves = (n_rows + SiteWave::SIZE - 1) / SiteWave::SIZE;
    if waves == 0 {
        return;
    }

    let s_waves = unsafe {
        streams
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
    };
    let b_waves = unsafe {
        branch
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, Hidden]>()
    };
    let w_waves = unsafe {
        cache
            .mix_w
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, TermsPad8, HcDst]>()
    };

    let mut t_a: DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, Terms5, Hidden % (Hidden / 16)],
    > = DmTensor::new();
    let mut t_b: DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, Terms5, Hidden % (Hidden / 16)],
    > = DmTensor::new();
    let mut f_a: DmTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, TermsPad8, HcDst]> =
        DmTensor::new();
    let mut f_b: DmTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, TermsPad8, HcDst]> =
        DmTensor::new();

    let load_tf = |dev: &mut Device,
                   w: usize,
                   td: &mut DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, Terms5, Hidden % (Hidden / 16)],
    >,
                   fd: &mut DmTensor<
        f32,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, TermsPad8, HcDst],
    >| {
        s_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 # (MaxRows / 128),
                SiteWave,
                Streams,
                Hidden
            ]>(w)
            .to_dm_view(&mut dev.tdma, unsafe {
                td.view_mut().reshape::<
                    Chips,
                    SiteCl,
                    FastSl<Hidden>,
                    m![SiteWave % 4, Streams # Terms5, Hidden % (Hidden / 16)],
                >()
            });
        b_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, Hidden]>(
                w,
            )
            .to_dm_view(
                &mut dev.tdma,
                td.view_mut().tile::<m![Terms5], 1, m![
                    SiteWave % 4,
                    Terms5 = 1 #{!} Terms5,
                    Hidden % (Hidden / 16)
                ]>(Streams::SIZE),
            );
        w_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 # (MaxRows / 128),
                SiteWave,
                TermsPad8,
                HcDst
            ]>(w)
            .to_dm_view(&mut dev.tdma, fd.view_mut());
    };

    let run_tf = |dev: &mut Device,
                  w: usize,
                  terms: &DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, Terms5, Hidden % (Hidden / 16)],
    >,
                  factors: &DmTensor<
        f32,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, TermsPad8, HcDst],
    >,
                  out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>| {
        let coeff: VrfTensor<
            f32,
            Chips,
            SiteCl,
            FastSl<Hidden>,
            m![SiteWave % 4, Terms5, HcDst, 1 # 8],
        > = dev
            .sub
            .begin(unsafe {
                factors.view().reshape::<
                    Chips,
                    SiteCl,
                    FastSl<Hidden>,
                    m![SiteWave % 4, Terms5 # TermsPad8, HcDst],
                >()
            })
            .fetch::<m![SiteWave % 4, Terms5, HcDst], m![1 # 8]>()
            .collect::<m![SiteWave % 4, Terms5, HcDst], m![1 # 8]>()
            .to_vrf();

        let next_dm: DmTensor<
            bf16,
            Chips,
            SiteCl,
            FastSl<Hidden>,
            m![SiteWave % 4, HcDst, Hidden % (Hidden / 16)],
        > = dev
            .main
            .begin(terms.view())
            .fetch::<
                m![SiteWave % 4, HcDst, Hidden % (Hidden / 16) / 16, Terms5],
                m![Hidden % 16],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![SiteWave % 4, HcDst, Hidden % (Hidden / 16) / 16, Terms5, Hidden % 16 / 8],
                m![Hidden % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![SiteWave % 4, HcDst, Hidden % (Hidden / 16) / 16, Terms5, Hidden % 16 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &coeff)
            .vector_intra_slice_reduce::<
                Terms5,
                m![SiteWave % 4, HcDst, Hidden % (Hidden / 16) / 16, Hidden % 16 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<
                m![SiteWave % 4, HcDst, Hidden % (Hidden / 16) / 8],
                m![Hidden % 8],
            >()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
        drop(coeff);

        let next_streams: DmTensor<
            bf16,
            Chips,
            SiteCl,
            FastSl<Hidden>,
            m![SiteWave % 4, Streams, Hidden % (Hidden / 16)],
        > = unsafe { next_dm.reshape() };

        next_streams.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out_streams
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
            }
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 #{!} (MaxRows / 128),
                SiteWave,
                Streams,
                Hidden
            ]>(w),
        );
    };

    load_tf(device, 0, &mut t_a, &mut f_a);
    let pairs = waves / 2;
    for pair in 0..pairs {
        let w0 = pair * 2;
        let w1 = w0 + 1;
        load_tf(device, w1, &mut t_b, &mut f_b);
        run_tf(device, w0, &t_a, &f_a, out_streams);
        if w1 + 1 < waves {
            load_tf(device, w1 + 1, &mut t_a, &mut f_a);
        }
        run_tf(device, w1, &t_b, &f_b, out_streams);
    }
    if waves % 2 == 1 {
        run_tf(device, waves - 1, &t_a, &f_a, out_streams);
    }
}
