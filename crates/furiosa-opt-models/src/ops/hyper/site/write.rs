//! Unbridged `ManifoldSite` write pass (`Terms(5)` `ManifoldMix`).

use furiosa_opt_std::prelude::*;

use super::{FastSl, HcDst, ManifoldSiteCache, SiteCl, SiteWave, Terms5, TermsPad8};
use crate::ops::hyper::StreamsHbm;
use crate::ops::linear::fp8::Bf16Rows;
use crate::tensor::scalar::Value;

#[allow(clippy::too_many_arguments)]
pub fn site_write<Streams: AxisName, Hidden: AxisName, MaxRows: AxisName, Chips: M + 'static>(
    device: &mut Device,
    streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    branch: &Bf16Rows<MaxRows, Hidden, Chips>,
    cache: &ManifoldSiteCache<MaxRows, Chips>,
    live: &Value<Chips>,
    out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
) {
    const {
        assert!(Streams::SIZE == 4);
        assert!(
            Hidden::SIZE >= 512
                && Hidden::SIZE.is_multiple_of(512)
                && Streams::SIZE * (Hidden::SIZE / 64) <= 256
        );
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
