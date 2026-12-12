//! Bridged `ManifoldSite` per-chunk tail: `Sinkhorn<20>` and double-buffered `collapse_dm`.

use furiosa_opt_std::prelude::*;

use super::fast_collapse::collapse_dm;
use super::fast_sink::sinkhorn_chunk;
use super::{
    ChunkWaves4, FastSl32, HcAff2, HcMix, ManifoldSiteCache, SinkCl, SinkSl, SiteCl, SiteWave,
    TermsPad8,
};
use crate::ops::linear::fp8::Fp8Rows;

#[allow(clippy::too_many_arguments)]
pub(super) fn bridge_tail<
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    chunk: usize,
    w_start: usize,
    chunk_waves: usize,
    aff_dm: &DmTensor<f32, Chips, SinkCl, SinkSl, m![HcAff2, HcMix]>,
    norm_dm: &DmTensor<bf16, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]>,
    next_buf: &DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![ChunkWaves4, SiteWave % 8, Streams, Hidden % (Hidden / 32)],
    >,
    inv_scale: f32,
    next_cache: &mut ManifoldSiteCache<MaxRows, Chips>,
    next_act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
) {
    let scale_vrf: VrfTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = device
        .sub
        .begin(
            aff_dm
                .view()
                .tile::<m![HcAff2], 1, m![HcAff2 = 1 # 2, HcMix]>(0),
        )
        .fetch::<m![HcMix / 8], m![HcMix % 8]>()
        .collect::<m![HcMix / 8], m![HcMix % 8]>()
        .to_vrf();
    let base_vrf: VrfTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = device
        .sub
        .begin(
            aff_dm
                .view()
                .tile::<m![HcAff2], 1, m![HcAff2 = 1 # 2, HcMix]>(1),
        )
        .fetch::<m![HcMix / 8], m![HcMix % 8]>()
        .collect::<m![HcMix / 8], m![HcMix % 8]>()
        .to_vrf();

    sinkhorn_chunk::<Streams, MaxRows, Chips>(device, chunk, &scale_vrf, &base_vrf, next_cache);
    drop(scale_vrf);
    drop(base_vrf);

    let gain_vrf: VrfTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]> =
        device
            .sub
            .begin(norm_dm.view())
            .fetch::<m![Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
            .to_vrf();

    let pre_waves = unsafe {
        next_cache
            .pre
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, TermsPad8]>()
    };
    let mut pr_a: DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, TermsPad8]> =
        DmTensor::new();
    let mut pr_b: DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, TermsPad8]> =
        DmTensor::new();
    let load_pre = |dev: &mut Device,
                    w_abs: usize,
                    pd: &mut DmTensor<
        f32,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![SiteWave % 8, TermsPad8],
    >| {
        pre_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 # (MaxRows / 128),
                SiteWave,
                TermsPad8
            ]>(w_abs)
            .to_dm_view(&mut dev.tdma, pd.view_mut());
    };

    let pairs = chunk_waves / 2;
    load_pre(device, w_start, &mut pr_a);
    for p in 0..pairs {
        let l0 = p * 2;
        let l1 = l0 + 1;
        load_pre(device, w_start + l1, &mut pr_b);
        collapse_dm::<Streams, Hidden, MaxRows, Chips>(
            device,
            w_start + l0,
            next_buf.view().tile::<m![ChunkWaves4], 1, m![
                ChunkWaves4 = 1 # 4,
                SiteWave % 8,
                Streams,
                Hidden % (Hidden / 32)
            ]>(l0),
            &pr_a,
            &gain_vrf,
            inv_scale,
            next_act_fp8,
        );
        if l1 + 1 < chunk_waves {
            load_pre(device, w_start + l1 + 1, &mut pr_a);
        }
        collapse_dm::<Streams, Hidden, MaxRows, Chips>(
            device,
            w_start + l1,
            next_buf.view().tile::<m![ChunkWaves4], 1, m![
                ChunkWaves4 = 1 # 4,
                SiteWave % 8,
                Streams,
                Hidden % (Hidden / 32)
            ]>(l1),
            &pr_b,
            &gain_vrf,
            inv_scale,
            next_act_fp8,
        );
    }
    if chunk_waves % 2 == 1 {
        let last = chunk_waves - 1;
        collapse_dm::<Streams, Hidden, MaxRows, Chips>(
            device,
            w_start + last,
            next_buf.view().tile::<m![ChunkWaves4], 1, m![
                ChunkWaves4 = 1 # 4,
                SiteWave % 8,
                Streams,
                Hidden % (Hidden / 32)
            ]>(last),
            &pr_a,
            &gain_vrf,
            inv_scale,
            next_act_fp8,
        );
    }
    drop(pr_a);
    drop(pr_b);
    drop(gain_vrf);
}
