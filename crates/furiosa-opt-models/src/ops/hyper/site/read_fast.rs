//! Fast single-read site-0 entry keeping 512 rows DM-resident across `hc_proj` and `collapse`.

use furiosa_opt_std::prelude::*;

use super::fast_collapse::collapse_dm;
use super::fast_proj::{finish_vrf, hc_proj_dm, start_dma};
use super::fast_sink::sinkhorn_chunk;
use super::{
    ChunkWaves4, FastSl32, ManifoldSiteCache, ManifoldSiteFastWeights, SinkWave, SiteCl, SiteWave,
    TermsPad8,
};
use crate::ops::hyper::StreamsHbm;
use crate::ops::linear::fp8::Fp8Rows;
use crate::tensor::scalar::Value;

/// Fast single-read site-0 entry (`2 -> 1` `streams` HBM read using `FastSl32` + DM-resident
/// `512`-row `streams` buffer across `hc_proj`, `Sinkhorn<20>`, and `collapse`).
#[allow(clippy::too_many_arguments)]
pub fn site_read_fast<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    weights: &ManifoldSiteFastWeights<Layers, Streams, Hidden, Chips>,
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
    let sink_chunks = (n_rows + SinkWave::SIZE - 1) / SinkWave::SIZE;

    let (w_dm, aff_dm, norm_dm) = start_dma(device, weights, layer);
    let (w_trf, scale_vrf, base_vrf, gain_vrf) = finish_vrf(device, w_dm, aff_dm, norm_dm);
    let s_waves = unsafe {
        streams
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
    };

    for chunk in 0..sink_chunks {
        let w_start = chunk * ChunkWaves4::SIZE;
        let rem = waves - w_start;
        let chunk_waves = if rem < ChunkWaves4::SIZE {
            rem
        } else {
            ChunkWaves4::SIZE
        };

        let mut x_buf: DmTensor<
            bf16,
            Chips,
            SiteCl,
            FastSl32<Hidden>,
            m![ChunkWaves4, SiteWave % 8, Streams, Hidden % (Hidden / 32)],
        > = DmTensor::new();

        for w_loc in 0..chunk_waves {
            let w_abs = w_start + w_loc;
            s_waves
                .clone()
                .tile::<m![MaxRows / 128], 1, m![
                    MaxRows / 128 = 1 # (MaxRows / 128),
                    SiteWave,
                    Streams,
                    Hidden
                ]>(w_abs)
                .to_dm_view(
                    &mut device.tdma,
                    x_buf.view_mut().tile::<m![ChunkWaves4], 1, m![
                        ChunkWaves4 = 1 #{!} 4,
                        SiteWave % 8,
                        Streams,
                        Hidden % (Hidden / 32)
                    ]>(w_loc),
                );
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

        sinkhorn_chunk::<Streams, MaxRows, Chips>(device, chunk, &scale_vrf, &base_vrf, cache);

        let pre_waves = unsafe {
            cache
                .pre
                .view()
                .reshape::<Chips, m![MaxRows / 128, SiteWave, TermsPad8]>()
        };
        let mut pr: DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, TermsPad8]> =
            DmTensor::new();
        for w_loc in 0..chunk_waves {
            let w_abs = w_start + w_loc;
            pre_waves
                .clone()
                .tile::<m![MaxRows / 128], 1, m![
                    MaxRows / 128 = 1 # (MaxRows / 128),
                    SiteWave,
                    TermsPad8
                ]>(w_abs)
                .to_dm_view(&mut device.tdma, pr.view_mut());
            let xv = x_buf.view().tile::<m![ChunkWaves4], 1, m![
                ChunkWaves4 = 1 # 4,
                SiteWave % 8,
                Streams,
                Hidden % (Hidden / 32)
            ]>(w_loc);
            collapse_dm::<Streams, Hidden, MaxRows, Chips>(
                device, w_abs, xv, &pr, &gain_vrf, inv_scale, act_fp8,
            );
        }
        drop(pr);
        drop(x_buf);
    }

    drop(w_trf);
    drop(scale_vrf);
    drop(base_vrf);
    drop(gain_vrf);
}
