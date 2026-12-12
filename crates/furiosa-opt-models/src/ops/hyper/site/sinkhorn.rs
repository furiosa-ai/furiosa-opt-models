//! Double-buffered 16-channel `FastSl` pre-collapse + RMSNorm -> `act_bf16`.

use furiosa_opt_std::prelude::*;

use super::balance::balance_chunks;
use super::{FastRedSl, FastSl, HcMix, ManifoldSiteCache, SiteCl, SiteWave, TermsPad8};
use crate::ops::hyper::{EPSILON, StreamsHbm, decode_eps};
use crate::ops::linear::fp8::Bf16Rows;

/// Runs Sinkhorn balancing + double-buffered `FastSl` collapse + RMSNorm -> `act_bf16`.
#[allow(clippy::too_many_arguments)]
pub(super) fn sinkhorn_collapse_bf16<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    hc_scale: &HbmTensor<f32, Chips, m![Layers, HcMix]>,
    hc_base: &HbmTensor<f32, Chips, m![Layers, HcMix]>,
    norm: &HbmTensor<bf16, Chips, m![Layers, Hidden]>,
    layer: usize,
    streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    n_rows: usize,
    waves: usize,
    cache: &mut ManifoldSiteCache<MaxRows, Chips>,
    act_bf16: &mut Bf16Rows<MaxRows, Hidden, Chips>,
) {
    type XTile<S, H, C> = DmTensor<bf16, C, SiteCl, FastSl<H>, m![SiteWave % 4, S, H % (H / 16)]>;
    type PTile<H, C> = DmTensor<f32, C, SiteCl, FastSl<H>, m![SiteWave % 4, TermsPad8]>;
    balance_chunks::<Layers, Streams, MaxRows, Chips>(
        device, hc_scale, hc_base, layer, n_rows, cache,
    );

    let eps = const { decode_eps::<EPSILON>() };
    let inv_h = const { 1.0_f32 / Hidden::SIZE as f32 };
    let norm_dm: DmTensor<bf16, Chips, SiteCl, FastSl<Hidden>, m![Hidden % (Hidden / 16)]> = norm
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

    let s_waves = unsafe {
        streams
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
    };
    let pre_waves = unsafe {
        cache
            .pre
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, TermsPad8]>()
    };
    let (mut x_a, mut x_b) = (
        XTile::<Streams, Hidden, Chips>::new(),
        XTile::<Streams, Hidden, Chips>::new(),
    );
    let (mut p_a, mut p_b) = (PTile::<Hidden, Chips>::new(), PTile::<Hidden, Chips>::new());
    let load_xp = |dev: &mut Device,
                   w: usize,
                   xd: &mut XTile<Streams, Hidden, Chips>,
                   pd: &mut PTile<Hidden, Chips>| {
        s_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, Streams, Hidden]>(w)
            .to_dm_view(&mut dev.tdma, xd.view_mut());
        pre_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, TermsPad8]>(w)
            .to_dm_view(&mut dev.tdma, pd.view_mut());
    };
    let run_xp = |dev: &mut Device,
                  w: usize,
                  xd: &XTile<Streams, Hidden, Chips>,
                  pd: &PTile<Hidden, Chips>,
                  out: &mut Bf16Rows<MaxRows, Hidden, Chips>| {
        let pre_vrf: VrfTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, Streams, 1 # 8]> =
            dev.sub
                .begin(unsafe {
                    pd.view()
                        .reshape::<Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, Streams # TermsPad8]>()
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
            .begin(xd.view())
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
            .vector_inter_slice_reduce::<FastRedSl, m![SiteWave % 4]>(InterSliceReduceOpF32::Add)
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
        let inv_rms_bc: DmTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, 1 # 8]> =
            unsafe { inv_rms_red.reshape() };
        let inv_rms: VrfTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, 1 # 8]> = dev
            .sub
            .begin(inv_rms_bc.view())
            .fetch::<m![SiteWave % 4], m![1 # 8]>()
            .collect::<m![SiteWave % 4], m![1 # 8]>()
            .to_vrf();
        drop(inv_rms_bc);
        let y_dm: DmTensor<
            bf16,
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
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
        drop(collapsed);
        drop(inv_rms);
        y_dm.view().to_hbm_view(
            &mut dev.tdma,
            unsafe { out.view_mut().reshape::<Chips, m![MaxRows / 128, SiteWave, Hidden]>() }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), SiteWave, Hidden]>(
                    w,
                ),
        );
    };

    load_xp(device, 0, &mut x_a, &mut p_a);
    let pairs = waves / 2;
    for pair in 0..pairs {
        let w0 = pair * 2;
        let w1 = w0 + 1;
        load_xp(device, w1, &mut x_b, &mut p_b);
        run_xp(device, w0, &x_a, &p_a, act_bf16);
        if w1 + 1 < waves {
            load_xp(device, w1 + 1, &mut x_a, &mut p_a);
        }
        run_xp(device, w1, &x_b, &p_b, act_bf16);
    }
    if waves % 2 == 1 {
        run_xp(device, waves - 1, &x_a, &p_a, act_bf16);
    }
    drop(gain_vrf);
}
