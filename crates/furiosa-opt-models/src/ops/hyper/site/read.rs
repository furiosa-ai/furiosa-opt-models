//! Unbridged `ManifoldSite` read pass: joined-stream projection, Sinkhorn, and collapse.

use furiosa_opt_std::prelude::*;

use super::read_collapse::read_collapse;
use super::read_sink::read_sink;
use super::{
    HcMix, ManifoldSiteCache, ManifoldSiteWeights, SinkWave, SiteCl, SiteJoin256Sl, SiteJoinSl,
    SiteWave,
};
use crate::ops::hyper::{EPSILON, StreamsHbm, decode_eps};
use crate::ops::linear::fp8::Fp8Rows;
use crate::tensor::scalar::Value;

#[allow(clippy::too_many_arguments)]
pub fn site_read<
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
        assert!(
            Hidden::SIZE >= 512
                && Hidden::SIZE.is_multiple_of(512)
                && Streams::SIZE * (Hidden::SIZE / 64) <= 256
        );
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

    read_sink::<Layers, Streams, Hidden, MaxRows, Chips>(
        device, weights, layer, n_rows, eps, cache,
    );
    read_collapse::<Layers, Streams, Hidden, MaxRows, Chips>(
        device, weights, layer, streams, waves, inv_h, eps, inv_scale, cache, act_fp8,
    );
}
