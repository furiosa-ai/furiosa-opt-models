//! Bridged `ManifoldSite` seam fusing `ManifoldMix` write with next-site `hc_proj`.

use furiosa_opt_std::prelude::*;

use super::bridge_tail::bridge_tail;
use super::fast_proj::hc_proj_dm;
use super::fast_sink::mix_fast;
use super::{
    ChunkWaves4, FastSl32, FastW32Dm, FastW32Trf, HcAff2, HcDst, HcMix, ManifoldSiteCache,
    ManifoldSiteFastWeights, SinkCl, SinkSl, SinkWave, SiteCl, SiteWave, Terms5, TermsPad8,
};
use crate::ops::hyper::StreamsHbm;
use crate::ops::linear::fp8::{Bf16Rows, Fp8Rows};
use crate::tensor::scalar::Value;

type TermsDm<H, C> = DmTensor<bf16, C, SiteCl, FastSl32<H>, m![SiteWave % 8, Terms5, H % (H / 32)]>;
type MixDm<H, C> = DmTensor<f32, C, SiteCl, FastSl32<H>, m![SiteWave % 8, TermsPad8, HcDst]>;
type NextBuf<S, H, C> =
    DmTensor<bf16, C, SiteCl, FastSl32<H>, m![ChunkWaves4, SiteWave % 8, S, H % (H / 32)]>;

#[allow(clippy::too_many_arguments)]
pub fn site_bridge<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    next_weights: &ManifoldSiteFastWeights<Layers, Streams, Hidden, Chips>,
    next_layer: usize,
    streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    branch: &Bf16Rows<MaxRows, Hidden, Chips>,
    prev_cache: &ManifoldSiteCache<MaxRows, Chips>,
    live: &Value<Chips>,
    inv_scale: f32,
    out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    next_cache: &mut ManifoldSiteCache<MaxRows, Chips>,
    next_act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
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
    let sink_chunks = (n_rows + SinkWave::SIZE - 1) / SinkWave::SIZE;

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
        prev_cache
            .mix_w
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, TermsPad8, HcDst]>()
    };

    let load_tf = |dev: &mut Device,
                   w_abs: usize,
                   td: &mut TermsDm<Hidden, Chips>,
                   fd: &mut MixDm<Hidden, Chips>| {
        s_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 # (MaxRows / 128),
                SiteWave,
                Streams,
                Hidden
            ]>(w_abs)
            .to_dm_view(&mut dev.tdma, unsafe {
                td.view_mut().reshape::<
                    Chips,
                    SiteCl,
                    FastSl32<Hidden>,
                    m![SiteWave % 8, Streams # Terms5, Hidden % (Hidden / 32)],
                >()
            });
        b_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 # (MaxRows / 128),
                SiteWave,
                Hidden
            ]>(w_abs)
            .to_dm_view(
                &mut dev.tdma,
                td.view_mut().tile::<m![Terms5], 1, m![
                    SiteWave % 8,
                    Terms5 = 1 #{!} Terms5,
                    Hidden % (Hidden / 32)
                ]>(Streams::SIZE),
            );
        w_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 # (MaxRows / 128),
                SiteWave,
                TermsPad8,
                HcDst
            ]>(w_abs)
            .to_dm_view(&mut dev.tdma, fd.view_mut());
    };

    let mut t0_a: TermsDm<Hidden, Chips> = DmTensor::new();
    let mut f0_a: MixDm<Hidden, Chips> = DmTensor::new();
    load_tf(device, 0, &mut t0_a, &mut f0_a);
    let w_dm: FastW32Dm<Streams, Hidden, Chips> = next_weights
        .hc_w
        .view()
        .tile::<m![Layers], 1, m![
            Layers = 1 # Layers,
            Hidden / (Hidden / 32),
            HcMix,
            Streams,
            Hidden % (Hidden / 32)
        ]>(next_layer)
        .to_dm(&mut device.tdma);

    let mut next_buf: NextBuf<Streams, Hidden, Chips> = DmTensor::new();
    mix_fast::<Streams, Hidden, Chips>(device, 0, &t0_a, &f0_a, &mut next_buf);
    let w_trf: FastW32Trf<Streams, Hidden, Chips> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![HcMix % 8, HcMix / 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .collect::<m![HcMix % 8, HcMix / 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>(
        )
        .to_trf();
    drop(w_dm);

    let emit_wave =
        |dev: &mut Device,
         w_abs: usize,
         w_loc: usize,
         buf: &DmTensor<
            bf16,
            Chips,
            SiteCl,
            FastSl32<Hidden>,
            m![ChunkWaves4, SiteWave % 8, Streams, Hidden % (Hidden / 32)],
        >,
         out_s: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
         hc_logits: &mut HbmTensor<f32, Chips, m![MaxRows, HcMix]>| {
            let wave_view = buf.view().tile::<m![ChunkWaves4], 1, m![
                ChunkWaves4 = 1 # 4,
                SiteWave % 8,
                Streams,
                Hidden % (Hidden / 32)
            ]>(w_loc);
            wave_view.clone().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    out_s
                        .view_mut()
                        .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
                }
                .tile::<m![MaxRows / 128], 1, m![
                    MaxRows / 128 = 1 #{!} (MaxRows / 128),
                    SiteWave,
                    Streams,
                    Hidden
                ]>(w_abs),
            );
            hc_proj_dm::<Streams, Hidden, MaxRows, Chips>(dev, w_abs, wave_view, &w_trf, hc_logits);
        };

    let mut aff_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcAff2, HcMix]> = DmTensor::new();
    let mut norm_dm: DmTensor<bf16, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]> =
        DmTensor::new();

    for chunk in 0..sink_chunks {
        let w_start = chunk * ChunkWaves4::SIZE;
        let rem = waves - w_start;
        let chunk_waves = if rem < ChunkWaves4::SIZE {
            rem
        } else {
            ChunkWaves4::SIZE
        };

        let mut t_a: TermsDm<Hidden, Chips> = DmTensor::new();
        let mut t_b: TermsDm<Hidden, Chips> = DmTensor::new();
        let mut f_a: MixDm<Hidden, Chips> = DmTensor::new();
        let mut f_b: MixDm<Hidden, Chips> = DmTensor::new();

        if chunk == 0 {
            if 1 < chunk_waves {
                load_tf(device, 1, &mut t_b, &mut f_b);
            }
            emit_wave(
                device,
                0,
                0,
                &next_buf,
                out_streams,
                &mut next_cache.hc_logits,
            );
            if 1 < chunk_waves {
                if 2 < chunk_waves {
                    load_tf(device, 2, &mut t_a, &mut f_a);
                }
                mix_fast::<Streams, Hidden, Chips>(device, 1, &t_b, &f_b, &mut next_buf);
                emit_wave(
                    device,
                    1,
                    1,
                    &next_buf,
                    out_streams,
                    &mut next_cache.hc_logits,
                );
            }
            if 2 < chunk_waves {
                if 3 < chunk_waves {
                    load_tf(device, 3, &mut t_b, &mut f_b);
                }
                mix_fast::<Streams, Hidden, Chips>(device, 2, &t_a, &f_a, &mut next_buf);
                emit_wave(
                    device,
                    2,
                    2,
                    &next_buf,
                    out_streams,
                    &mut next_cache.hc_logits,
                );
            }
            next_weights
                .hc_aff
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, HcAff2, HcMix]>(next_layer)
                .to_dm_view(&mut device.tdma, aff_dm.view_mut());
            next_weights
                .norm
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Hidden]>(next_layer)
                .to_dm_view(&mut device.tdma, norm_dm.view_mut());
            if 3 < chunk_waves {
                mix_fast::<Streams, Hidden, Chips>(device, 3, &t_b, &f_b, &mut next_buf);
                emit_wave(
                    device,
                    3,
                    3,
                    &next_buf,
                    out_streams,
                    &mut next_cache.hc_logits,
                );
            }
        } else {
            load_tf(device, w_start, &mut t_a, &mut f_a);
            let pairs = chunk_waves / 2;
            for p in 0..pairs {
                let l0 = p * 2;
                let l1 = l0 + 1;
                load_tf(device, w_start + l1, &mut t_b, &mut f_b);
                mix_fast::<Streams, Hidden, Chips>(device, l0, &t_a, &f_a, &mut next_buf);
                emit_wave(
                    device,
                    w_start + l0,
                    l0,
                    &next_buf,
                    out_streams,
                    &mut next_cache.hc_logits,
                );
                if l1 + 1 < chunk_waves {
                    load_tf(device, w_start + l1 + 1, &mut t_a, &mut f_a);
                }
                mix_fast::<Streams, Hidden, Chips>(device, l1, &t_b, &f_b, &mut next_buf);
                emit_wave(
                    device,
                    w_start + l1,
                    l1,
                    &next_buf,
                    out_streams,
                    &mut next_cache.hc_logits,
                );
            }
            if chunk_waves % 2 == 1 {
                let last = chunk_waves - 1;
                mix_fast::<Streams, Hidden, Chips>(device, last, &t_a, &f_a, &mut next_buf);
                emit_wave(
                    device,
                    w_start + last,
                    last,
                    &next_buf,
                    out_streams,
                    &mut next_cache.hc_logits,
                );
            }
        }
        drop(t_a);
        drop(t_b);
        drop(f_a);
        drop(f_b);

        bridge_tail::<Streams, Hidden, MaxRows, Chips>(
            device,
            chunk,
            w_start,
            chunk_waves,
            &aff_dm,
            &norm_dm,
            &next_buf,
            inv_scale,
            next_cache,
            next_act_fp8,
        );
    }
    drop(next_buf);
    drop(aff_dm);
    drop(norm_dm);
    drop(w_trf);
}
