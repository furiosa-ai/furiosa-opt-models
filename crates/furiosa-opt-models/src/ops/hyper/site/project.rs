//! Fast 32-channel DM-resident `hc_proj` and single-read site-0 entry (`2 -> 1` HBM read).

use furiosa_opt_std::prelude::*;

use super::balance::{balance_chunk, load_affine};
use super::sinkhorn::collapse_dual_dm;
use super::{
    ChunkBuf, ChunkWaves4, FastRed32Sl, FastSl32, FastW32Dm, FastW32Trf, HcMix, JoinedSlice32,
    ManifoldSiteCache, SinkWave, SiteCl, SiteWave, SiteWeightsFast, TermsPad8,
};
use crate::ops::hyper::{EPSILON, StreamsHbm, decode_eps};
use crate::ops::linear::fp8::{Bf16Rows, Fp8Rows};

pub(super) fn w32_trf<Streams: AxisName, Hidden: AxisName, Chips: M + 'static>(
    device: &mut Device,
    w_dm: FastW32Dm<Streams, Hidden, Chips>,
) -> FastW32Trf<Streams, Hidden, Chips> {
    let w_trf: FastW32Trf<Streams, Hidden, Chips> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![HcMix % 8, HcMix / 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .collect::<m![HcMix % 8, HcMix / 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>(
        )
        .to_trf();
    drop(w_dm);
    w_trf
}

pub(super) fn load_gain_vrf<Layers: AxisName, Hidden: AxisName, Chips: M + 'static>(
    device: &mut Device,
    norm: &HbmTensor<bf16, Chips, m![Layers, Hidden]>,
    layer: usize,
) -> VrfTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]> {
    let norm_dm: DmTensor<bf16, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]> = norm
        .view()
        .tile::<m![Layers], 1, m![Layers = 1 # Layers, Hidden]>(layer)
        .to_dm(&mut device.tdma);
    let gain_vrf = device
        .sub
        .begin(norm_dm.view())
        .fetch::<m![Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .to_vrf();
    drop(norm_dm);
    gain_vrf
}

#[allow(clippy::too_many_arguments)]
pub(super) fn hc_proj_dm<
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    dev: &mut Device,
    w_abs: usize,
    x_dm: DmTensorView<
        '_,
        bf16,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![ChunkWaves4 = 1 # 4, SiteWave % 8, Streams, Hidden % (Hidden / 32)],
    >,
    w_trf: &FastW32Trf<Streams, Hidden, Chips>,
    hc_logits: &mut HbmTensor<f32, Chips, m![MaxRows, HcMix]>,
) {
    type J<S, H> = Symbol<JoinedSlice32<S, H>>;
    let eps = const { decode_eps::<EPSILON>() };
    let inv_joined = const { 1.0_f32 / (Streams::SIZE * Hidden::SIZE) as f32 };

    let x_joined = unsafe {
        x_dm.clone().reshape::<
            Chips,
            SiteCl,
            FastSl32<Hidden>,
            m![ChunkWaves4 = 1 # 4, SiteWave % 8, { J<Streams, Hidden> }],
        >()
    };
    let part_sq: DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, 1 # 8]> = dev
        .main
        .begin(x_joined)
        .fetch::<
            m![SiteWave % 8, { J<Streams, Hidden> } / 16],
            m![{ J<Streams, Hidden> } % 16],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![SiteWave % 8, { J<Streams, Hidden> } / 8],
            m![{ J<Streams, Hidden> } % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![SiteWave % 8, { J<Streams, Hidden> } / 4],
            m![{ J<Streams, Hidden> } % 4],
        >()
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0_f32,
        )
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_joined)
        .vector_intra_slice_reduce::<JoinedSlice32<Streams, Hidden>, m![SiteWave % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let inv_rms_red: DmTensor<f32, Chips, SiteCl, FastRed32Sl, m![SiteWave % 8, 1 # 8]> = dev
        .main
        .begin(part_sq.view())
        .fetch::<m![SiteWave % 8], m![1 # 8]>()
        .collect::<m![SiteWave % 8], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<FastRed32Sl, m![SiteWave % 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, eps)
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(part_sq);

    let inv_rms_bc: DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, 1 # 8]> =
        unsafe { inv_rms_red.reshape() };
    let inv_rms_join: VrfTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, 1 # 8]> =
        dev.sub
            .begin(inv_rms_bc.view())
            .fetch::<m![SiteWave % 8], m![1 # 8]>()
            .collect::<m![SiteWave % 8], m![1 # 8]>()
            .to_vrf();
    drop(inv_rms_bc);

    let x_norm: DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![SiteWave % 8, Streams, Hidden % (Hidden / 32)],
    > = dev
        .main
        .begin(x_dm)
        .fetch::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms_join)
        .vector_widen_concat::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(inv_rms_join);

    let mix_all: DmTensor<f32, Chips, SiteCl, FastRed32Sl, m![SiteWave % 8, HcMix]> = dev
        .main
        .begin(x_norm.view())
        .fetch::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .collect::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .contract_outer::<m![
            SiteWave % 8,
            Streams,
            Hidden % (Hidden / 32) / 16,
            HcMix / 8
        ], m![Hidden % 16], _, _, _>(w_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![SiteWave % 8, HcMix / 8]>()
        .contract_lane::<m![SiteWave % 8, HcMix / 8], m![HcMix % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<FastRed32Sl, m![SiteWave % 8, HcMix / 8]>(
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
        ]>(w_abs),
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn read_fast_waves<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    weights: &SiteWeightsFast<Layers, Streams, Hidden, Chips>,
    layer: usize,
    streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    n_rows: usize,
    fp8_scale: f32,
    cache: &mut ManifoldSiteCache<MaxRows, Chips>,
    act_bf16: &mut Bf16Rows<MaxRows, Hidden, Chips>,
    act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
    mut on_before_sinkhorn: impl FnMut(&mut Device),
) {
    let waves = (n_rows + SiteWave::SIZE - 1) / SiteWave::SIZE;
    let sink_chunks = (n_rows + SinkWave::SIZE - 1) / SinkWave::SIZE;
    let s_waves = unsafe {
        streams
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
    };
    let w_dm: FastW32Dm<Streams, Hidden, Chips> = weights
        .hc_w
        .view()
        .tile::<m![Layers], 1, m![
            Layers = 1 # Layers,
            Hidden / (Hidden / 32),
            HcMix,
            Streams,
            Hidden % (Hidden / 32)
        ]>(layer)
        .to_dm(&mut device.tdma);
    let (scale_vrf, base_vrf) = load_affine(device, &weights.hc_scale, &weights.hc_base, layer);
    let gain_vrf = load_gain_vrf(device, &weights.norm, layer);
    let w_trf = w32_trf(device, w_dm);

    for chunk in 0..sink_chunks {
        let w_start = chunk * ChunkWaves4::SIZE;
        let rem = waves - w_start;
        let chunk_waves = if rem < ChunkWaves4::SIZE {
            rem
        } else {
            ChunkWaves4::SIZE
        };
        let mut x_buf: ChunkBuf<Streams, Hidden, Chips> = DmTensor::new();
        let load_s = |dev: &mut Device,
                      w_abs: usize,
                      w_loc: usize,
                      xb: &mut ChunkBuf<Streams, Hidden, Chips>| {
            s_waves
                .clone()
                .tile::<m![MaxRows / 128], 1, m![
                    MaxRows / 128 = 1 # (MaxRows / 128),
                    SiteWave,
                    Streams,
                    Hidden
                ]>(w_abs)
                .to_dm_view(
                    &mut dev.tdma,
                    xb.view_mut().tile::<m![ChunkWaves4], 1, m![
                        ChunkWaves4 = 1 #{!} 4,
                        SiteWave % 8,
                        Streams,
                        Hidden % (Hidden / 32)
                    ]>(w_loc),
                );
        };
        load_s(device, w_start, 0, &mut x_buf);
        for w_loc in 0..chunk_waves {
            let w_abs = w_start + w_loc;
            if w_loc + 1 < chunk_waves {
                load_s(device, w_abs + 1, w_loc + 1, &mut x_buf);
            }
            let xv = x_buf.view().tile::<m![ChunkWaves4], 1, m![
                ChunkWaves4 = 1 # 4,
                SiteWave % 8,
                Streams,
                Hidden % (Hidden / 32)
            ]>(w_loc);
            hc_proj_dm::<Streams, Hidden, MaxRows, Chips>(
                device,
                w_abs,
                xv,
                &w_trf,
                &mut cache.hc_logits,
            );
        }

        if chunk == 0 {
            on_before_sinkhorn(device);
        }
        balance_chunk::<Streams, MaxRows, Chips>(device, chunk, &scale_vrf, &base_vrf, cache);

        let pre_waves = unsafe {
            cache
                .pre
                .view()
                .reshape::<Chips, m![MaxRows / 128, SiteWave, TermsPad8]>()
        };
        type PreDm<H, C> = DmTensor<f32, C, SiteCl, FastSl32<H>, m![SiteWave % 8, TermsPad8]>;
        let (mut pr_a, mut pr_b) = (PreDm::<Hidden, Chips>::new(), PreDm::<Hidden, Chips>::new());
        let load_pr = |dev: &mut Device, w_abs: usize, pd: &mut PreDm<Hidden, Chips>| {
            pre_waves
                .clone()
                .tile::<m![MaxRows / 128], 1, m![
                    MaxRows / 128 = 1 # (MaxRows / 128),
                    SiteWave,
                    TermsPad8
                ]>(w_abs)
                .to_dm_view(&mut dev.tdma, pd.view_mut());
        };
        load_pr(device, w_start, &mut pr_a);
        for w_loc in 0..chunk_waves {
            let w_abs = w_start + w_loc;
            let xv = x_buf.view().tile::<m![ChunkWaves4], 1, m![
                ChunkWaves4 = 1 # 4,
                SiteWave % 8,
                Streams,
                Hidden % (Hidden / 32)
            ]>(w_loc);
            if w_loc % 2 == 0 {
                if w_loc + 1 < chunk_waves {
                    load_pr(device, w_abs + 1, &mut pr_b);
                }
                collapse_dual_dm::<Streams, Hidden, MaxRows, Chips>(
                    device, w_abs, xv, &pr_a, &gain_vrf, fp8_scale, act_bf16, act_fp8,
                );
            } else {
                if w_loc + 1 < chunk_waves {
                    load_pr(device, w_abs + 1, &mut pr_a);
                }
                collapse_dual_dm::<Streams, Hidden, MaxRows, Chips>(
                    device, w_abs, xv, &pr_b, &gain_vrf, fp8_scale, act_bf16, act_fp8,
                );
            }
        }
        drop(pr_a);
        drop(pr_b);
        drop(x_buf);
    }

    drop(w_trf);
    drop(scale_vrf);
    drop(base_vrf);
    drop(gain_vrf);
}
