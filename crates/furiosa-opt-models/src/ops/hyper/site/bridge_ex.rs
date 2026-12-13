//! DM-resident `FastSl32` fused 4-peer FP8 sum + `ManifoldSite::bridge_fp8` inter-layer seam.

use furiosa_opt_std::prelude::*;

use super::balance::{balance_chunk, load_affine};
use super::mix::{Mix32Dm, Terms32Dm, mix_into_buf};
use super::project::{hc_proj_dm, load_gain_vrf, w32_trf};
use super::sinkhorn::collapse_dual_dm;
use super::{
    ChunkBuf, ChunkWaves4, FastSl32, FastW32Dm, HcDst, HcMix, ManifoldSiteCache, SinkWave, SiteCl,
    SiteWave, SiteWeightsFast, Terms5, TermsPad8,
};
use crate::ops::hyper::StreamsHbm;
use crate::ops::linear::fp8::{Bf16Rows, Fp8Rows};

axes![ExPeers4 = 4];

type Peers32Dm<H, C> =
    DmTensor<f8e4m3, C, SiteCl, FastSl32<H>, m![SiteWave % 8, ExPeers4, H % (H / 32)]>;
type Sh32Dm<H, C> = DmTensor<bf16, C, SiteCl, FastSl32<H>, m![SiteWave % 8, H % (H / 32)]>;

fn fuse_branch<Streams: AxisName, Hidden: AxisName, Chips: M + 'static>(
    dev: &mut Device,
    pr: &Peers32Dm<Hidden, Chips>,
    sh: &Sh32Dm<Hidden, Chips>,
    inv_a2a_scale: f32,
    tm: &mut Terms32Dm<Hidden, Chips>,
) {
    let sh_vrf: VrfTensor<
        f32,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![SiteWave % 8, Hidden % (Hidden / 32)],
    > = dev
        .sub
        .begin(sh.view())
        .fetch::<m![SiteWave % 8, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![SiteWave % 8, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .to_vrf();

    dev.main
        .begin(pr.view())
        .fetch::<m![SiteWave % 8, Hidden % (Hidden / 32) / 32, ExPeers4], m![Hidden % 32]>()
        .fetch_cast::<f32>()
        .collect::<
            m![SiteWave % 8, Hidden % (Hidden / 32) / 32, ExPeers4, Hidden % 32 / 8],
            m![Hidden % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![SiteWave % 8, Hidden % (Hidden / 32) / 32, ExPeers4, Hidden % 32 / 4],
            m![Hidden % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inv_a2a_scale)
        .vector_intra_slice_reduce::<
            ExPeers4,
            m![SiteWave % 8, Hidden % (Hidden / 32) / 32, Hidden % 32 / 4],
            m![Hidden % 4],
        >(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![SiteWave % 8, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &sh_vrf)
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit_view(tm.view_mut().tile::<
            m![Terms5],
            1,
            m![SiteWave % 8, Terms5 = 1 #{!} Terms5, Hidden % (Hidden / 32)],
        >(Streams::SIZE));
    drop(sh_vrf);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bridge_exchange_waves<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    w_dm: FastW32Dm<Streams, Hidden, Chips>,
    ex_fp8: &HbmTensor<f8e4m3, Chips, m![ExPeers4, MaxRows, Hidden]>,
    shared_out: &Bf16Rows<MaxRows, Hidden, Chips>,
    streams_in: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    prev_cache: &ManifoldSiteCache<MaxRows, Chips>,
    next_weights: &SiteWeightsFast<Layers, Streams, Hidden, Chips>,
    next_layer: usize,
    n_rows: usize,
    inv_a2a_scale: f32,
    fp8_scale: f32,
    out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    next_cache: &mut ManifoldSiteCache<MaxRows, Chips>,
    act_bf16: &mut Bf16Rows<MaxRows, Hidden, Chips>,
    act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
    mut on_before_sinkhorn: impl FnMut(&mut Device),
) {
    let waves = (n_rows + SiteWave::SIZE - 1) / SiteWave::SIZE;
    let sink_chunks = (n_rows + SinkWave::SIZE - 1) / SinkWave::SIZE;
    let w_trf = w32_trf(device, w_dm);
    let (scale_vrf, base_vrf) = load_affine(
        device,
        &next_weights.hc_scale,
        &next_weights.hc_base,
        next_layer,
    );
    let gain_vrf = load_gain_vrf(device, &next_weights.norm, next_layer);

    let ex_w = unsafe {
        ex_fp8
            .view()
            .reshape::<Chips, m![ExPeers4, MaxRows / 128, SiteWave, Hidden]>()
    };
    let sh_w = unsafe {
        shared_out
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, Hidden]>()
    };
    let s_w = unsafe {
        streams_in
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
    };
    let mw_w = unsafe {
        prev_cache
            .mix_w
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, TermsPad8, HcDst]>()
    };

    let load_wave = |dev: &mut Device,
                     w_abs: usize,
                     pr: &mut Peers32Dm<Hidden, Chips>,
                     sh: &mut Sh32Dm<Hidden, Chips>,
                     tm: &mut Terms32Dm<Hidden, Chips>,
                     fc: &mut Mix32Dm<Hidden, Chips>| {
        #[unroll]
        for p in 0..4 {
            ex_w.clone()
                .tile::<m![ExPeers4], 1, m![ExPeers4 = 1 # 4, MaxRows / 128, SiteWave, Hidden]>(p)
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![ExPeers4 = 1 # 4, MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, Hidden],
                >(w_abs)
                .to_dm_view(
                    &mut dev.tdma,
                    pr.view_mut().tile::<
                        m![ExPeers4],
                        1,
                        m![SiteWave % 8, ExPeers4 = 1 #{!} 4, Hidden % (Hidden / 32)],
                    >(p),
                );
        }
        sh_w.clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, Hidden]>(w_abs)
            .to_dm_view(&mut dev.tdma, sh.view_mut());
        s_w.clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, Streams, Hidden]>(w_abs)
            .to_dm_view(&mut dev.tdma, unsafe {
                tm.view_mut().reshape::<
                    Chips,
                    SiteCl,
                    FastSl32<Hidden>,
                    m![SiteWave % 8, Streams # Terms5, Hidden % (Hidden / 32)],
                >()
            });
        mw_w.clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, TermsPad8, HcDst]>(w_abs)
            .to_dm_view(&mut dev.tdma, fc.view_mut());
    };

    let emit_wave =
        |dev: &mut Device,
         w_abs: usize,
         w_loc: usize,
         buf: &ChunkBuf<Streams, Hidden, Chips>,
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
                .tile::<
                    m![MaxRows / 128],
                    1,
                    m![MaxRows / 128 = 1 #{!} (MaxRows / 128), SiteWave, Streams, Hidden],
                >(w_abs),
            );
            hc_proj_dm::<Streams, Hidden, MaxRows, Chips>(dev, w_abs, wave_view, &w_trf, hc_logits);
        };

    for chunk in 0..sink_chunks {
        let w_start = chunk * ChunkWaves4::SIZE;
        let rem = waves - w_start;
        let chunk_waves = if rem < ChunkWaves4::SIZE {
            rem
        } else {
            ChunkWaves4::SIZE
        };
        let mut next_buf: ChunkBuf<Streams, Hidden, Chips> = DmTensor::new();
        let (mut pr_a, mut pr_b) = (
            Peers32Dm::<Hidden, Chips>::new(),
            Peers32Dm::<Hidden, Chips>::new(),
        );
        let (mut sh_a, mut sh_b) = (
            Sh32Dm::<Hidden, Chips>::new(),
            Sh32Dm::<Hidden, Chips>::new(),
        );
        let (mut t_a, mut t_b) = (
            Terms32Dm::<Hidden, Chips>::new(),
            Terms32Dm::<Hidden, Chips>::new(),
        );
        let (mut f_a, mut f_b) = (
            Mix32Dm::<Hidden, Chips>::new(),
            Mix32Dm::<Hidden, Chips>::new(),
        );
        load_wave(device, w_start, &mut pr_a, &mut sh_a, &mut t_a, &mut f_a);
        let pairs = chunk_waves / 2;
        for p in 0..pairs {
            let (l0, l1) = (p * 2, p * 2 + 1);
            load_wave(
                device,
                w_start + l1,
                &mut pr_b,
                &mut sh_b,
                &mut t_b,
                &mut f_b,
            );
            fuse_branch::<Streams, Hidden, Chips>(device, &pr_a, &sh_a, inv_a2a_scale, &mut t_a);
            mix_into_buf::<Streams, Hidden, Chips>(device, l0, &t_a, &f_a, &mut next_buf);
            emit_wave(
                device,
                w_start + l0,
                l0,
                &next_buf,
                out_streams,
                &mut next_cache.hc_logits,
            );
            if l1 + 1 < chunk_waves {
                load_wave(
                    device,
                    w_start + l1 + 1,
                    &mut pr_a,
                    &mut sh_a,
                    &mut t_a,
                    &mut f_a,
                );
            }
            fuse_branch::<Streams, Hidden, Chips>(device, &pr_b, &sh_b, inv_a2a_scale, &mut t_b);
            mix_into_buf::<Streams, Hidden, Chips>(device, l1, &t_b, &f_b, &mut next_buf);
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
            fuse_branch::<Streams, Hidden, Chips>(device, &pr_a, &sh_a, inv_a2a_scale, &mut t_a);
            mix_into_buf::<Streams, Hidden, Chips>(device, last, &t_a, &f_a, &mut next_buf);
            emit_wave(
                device,
                w_start + last,
                last,
                &next_buf,
                out_streams,
                &mut next_cache.hc_logits,
            );
        }
        drop(pr_a);
        drop(pr_b);
        drop(sh_a);
        drop(sh_b);
        drop(t_a);
        drop(t_b);
        drop(f_a);
        drop(f_b);

        if chunk == 0 {
            on_before_sinkhorn(device);
        }
        balance_chunk::<Streams, MaxRows, Chips>(device, chunk, &scale_vrf, &base_vrf, next_cache);

        let pre_waves = unsafe {
            next_cache
                .pre
                .view()
                .reshape::<Chips, m![MaxRows / 128, SiteWave, TermsPad8]>()
        };
        type PreDm<H, C> = DmTensor<f32, C, SiteCl, FastSl32<H>, m![SiteWave % 8, TermsPad8]>;
        let (mut p_a, mut p_b) = (PreDm::<Hidden, Chips>::new(), PreDm::<Hidden, Chips>::new());
        let load_pr = |dev: &mut Device, w_abs: usize, pd: &mut PreDm<Hidden, Chips>| {
            pre_waves
                .clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, TermsPad8]>(w_abs)
                .to_dm_view(&mut dev.tdma, pd.view_mut());
        };
        load_pr(device, w_start, &mut p_a);
        for w_loc in 0..chunk_waves {
            let w_abs = w_start + w_loc;
            let xv = next_buf.view().tile::<m![ChunkWaves4], 1, m![
                ChunkWaves4 = 1 # 4,
                SiteWave % 8,
                Streams,
                Hidden % (Hidden / 32)
            ]>(w_loc);
            if w_loc % 2 == 0 {
                if w_loc + 1 < chunk_waves {
                    load_pr(device, w_abs + 1, &mut p_b);
                }
                collapse_dual_dm::<Streams, Hidden, MaxRows, Chips>(
                    device, w_abs, xv, &p_a, &gain_vrf, fp8_scale, act_bf16, act_fp8,
                );
            } else {
                if w_loc + 1 < chunk_waves {
                    load_pr(device, w_abs + 1, &mut p_a);
                }
                collapse_dual_dm::<Streams, Hidden, MaxRows, Chips>(
                    device, w_abs, xv, &p_b, &gain_vrf, fp8_scale, act_bf16, act_fp8,
                );
            }
        }
        drop(p_a);
        drop(p_b);
        drop(next_buf);
    }

    drop(w_trf);
    drop(scale_vrf);
    drop(base_vrf);
    drop(gain_vrf);
}
