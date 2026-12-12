//! Double-buffered 16-channel `FastSl` `Terms(5)` stream mix for `write` and fused `bridge`.

use furiosa_opt_std::prelude::*;

use super::project::project_dm_hilo;
use super::{
    FastSl, HcDst, HcMix, ManifoldSiteCache, SiteCl, SiteWave, SiteWeightsHiLo, Terms5, TermsPad8,
};
use crate::ops::hyper::StreamsHbm;
use crate::ops::linear::fp8::Bf16Rows;
use crate::tensor::scalar::Value;

type TermsDm<H, C> = DmTensor<bf16, C, SiteCl, FastSl<H>, m![SiteWave % 4, Terms5, H % (H / 16)]>;
type FactorsDm<H, C> = DmTensor<f32, C, SiteCl, FastSl<H>, m![SiteWave % 4, TermsPad8, HcDst]>;
type OutStreamsDm<S, H, C> =
    DmTensor<bf16, C, SiteCl, FastSl<H>, m![SiteWave % 4, S, H % (H / 16)]>;

fn mix_dm<Streams: AxisName, Hidden: AxisName, Chips: M + 'static>(
    device: &mut Device,
    terms: &TermsDm<Hidden, Chips>,
    factors: &FactorsDm<Hidden, Chips>,
) -> OutStreamsDm<Streams, Hidden, Chips> {
    let coeff: VrfTensor<
        f32,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, Terms5, HcDst, 1 # 8],
    > = device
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
    > = device
        .main
        .begin(terms.view())
        .fetch::<m![SiteWave % 4, HcDst, Hidden % (Hidden / 16) / 16, Terms5], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![
            SiteWave % 4,
            HcDst,
            Hidden % (Hidden / 16) / 16,
            Terms5,
            Hidden % 16 / 8
        ], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![
            SiteWave % 4,
            HcDst,
            Hidden % (Hidden / 16) / 16,
            Terms5,
            Hidden % 16 / 4
        ], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &coeff)
        .vector_intra_slice_reduce::<Terms5, m![
            SiteWave % 4,
            HcDst,
            Hidden % (Hidden / 16) / 16,
            Hidden % 16 / 4
        ], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![SiteWave % 4, HcDst, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>(
        )
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(coeff);
    unsafe { next_dm.reshape() }
}

/// Double-buffered stream write + next-site `(hi, lo)` projection directly from DM `next_streams`.
#[allow(clippy::too_many_arguments)]
pub(super) fn bridge_waves_hilo<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    branch: &Bf16Rows<MaxRows, Hidden, Chips>,
    prev_cache: &ManifoldSiteCache<MaxRows, Chips>,
    next_weights: &SiteWeightsHiLo<Layers, Streams, Hidden, Chips>,
    next_layer: usize,
    waves: usize,
    inv_joined: f32,
    eps: f32,
    out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    next_logits: &mut HbmTensor<f32, Chips, m![MaxRows, HcMix]>,
) {
    let w_hi_dm: DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![HcMix, Streams, Hidden % (Hidden / 16)],
    > = next_weights
        .hc_w_hi
        .view()
        .tile::<
            m![Layers],
            1,
            m![Layers = 1 # Layers, Hidden / (Hidden / 16), HcMix, Streams, Hidden % (Hidden / 16)],
        >(next_layer)
        .to_dm(&mut device.tdma);
    let w_lo_dm: DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![HcMix, Streams, Hidden % (Hidden / 16)],
    > = next_weights
        .hc_w_lo
        .view()
        .tile::<
            m![Layers],
            1,
            m![Layers = 1 # Layers, Hidden / (Hidden / 16), HcMix, Streams, Hidden % (Hidden / 16)],
        >(next_layer)
        .to_dm(&mut device.tdma);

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
    let (mut t_a, mut t_b) = (
        TermsDm::<Hidden, Chips>::new(),
        TermsDm::<Hidden, Chips>::new(),
    );
    let (mut f_a, mut f_b) = (
        FactorsDm::<Hidden, Chips>::new(),
        FactorsDm::<Hidden, Chips>::new(),
    );

    let load_tf = |dev: &mut Device,
                   w: usize,
                   td: &mut TermsDm<Hidden, Chips>,
                   fd: &mut FactorsDm<Hidden, Chips>| {
        s_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, Streams, Hidden]>(w)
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
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, Hidden]>(w)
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
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, TermsPad8, HcDst]>(w)
            .to_dm_view(&mut dev.tdma, fd.view_mut());
    };
    let run_tf = |dev: &mut Device,
                  w: usize,
                  td: &TermsDm<Hidden, Chips>,
                  fd: &FactorsDm<Hidden, Chips>,
                  out_s: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
                  out_l: &mut HbmTensor<f32, Chips, m![MaxRows, HcMix]>| {
        let next_s = mix_dm::<Streams, Hidden, Chips>(dev, td, fd);
        next_s.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out_s
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
            }
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), SiteWave, Streams, Hidden]>(w),
        );
        let logits = project_dm_hilo(dev, &next_s, &w_hi_dm, &w_lo_dm, inv_joined, eps);
        drop(next_s);
        logits.view().to_hbm_view(
            &mut dev.tdma,
            unsafe { out_l.view_mut().reshape::<Chips, m![MaxRows / 128, SiteWave, HcMix]>() }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), SiteWave, HcMix]>(w),
        );
    };

    load_tf(device, 0, &mut t_a, &mut f_a);
    let pairs = waves / 2;
    for pair in 0..pairs {
        let w0 = pair * 2;
        let w1 = w0 + 1;
        load_tf(device, w1, &mut t_b, &mut f_b);
        run_tf(device, w0, &t_a, &f_a, out_streams, next_logits);
        if w1 + 1 < waves {
            load_tf(device, w1 + 1, &mut t_a, &mut f_a);
        }
        run_tf(device, w1, &t_b, &f_b, out_streams, next_logits);
    }
    if waves % 2 == 1 {
        run_tf(device, waves - 1, &t_a, &f_a, out_streams, next_logits);
    }
    drop(w_hi_dm);
    drop(w_lo_dm);
}

/// Double-buffered `FastSl` `Terms(5)` stream mix (`write`).
#[allow(clippy::too_many_arguments)]
pub(super) fn write_waves<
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
        assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(256));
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
    let (mut t_a, mut t_b) = (
        TermsDm::<Hidden, Chips>::new(),
        TermsDm::<Hidden, Chips>::new(),
    );
    let (mut f_a, mut f_b) = (
        FactorsDm::<Hidden, Chips>::new(),
        FactorsDm::<Hidden, Chips>::new(),
    );
    let load_tf = |dev: &mut Device,
                   w: usize,
                   td: &mut TermsDm<Hidden, Chips>,
                   fd: &mut FactorsDm<Hidden, Chips>| {
        s_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, Streams, Hidden]>(w)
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
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, Hidden]>(w)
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
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, TermsPad8, HcDst]>(w)
            .to_dm_view(&mut dev.tdma, fd.view_mut());
    };
    let run_tf = |dev: &mut Device,
                  w: usize,
                  td: &TermsDm<Hidden, Chips>,
                  fd: &FactorsDm<Hidden, Chips>,
                  out_s: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>| {
        let next_s = mix_dm::<Streams, Hidden, Chips>(dev, td, fd);
        next_s.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out_s
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
            }
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), SiteWave, Streams, Hidden]>(w),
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
