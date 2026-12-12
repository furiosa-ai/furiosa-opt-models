//! Double-buffered 16-channel `FastSl` `(hi, lo)` and single-BF16 `hc_logits` projection.

use furiosa_opt_std::prelude::*;

use super::{FastRedSl, FastSl, HcMix, JoinedSlice, SiteCl, SitePair2, SiteWave, SiteWeightsHiLo};
use crate::ops::hyper::StreamsHbm;

type FastStreamsDm<S, H, C> =
    DmTensor<bf16, C, SiteCl, FastSl<H>, m![SiteWave % 4, S, H % (H / 16)]>;
type HcWeightDm<S, H, C> = DmTensor<bf16, C, SiteCl, FastSl<H>, m![HcMix, S, H % (H / 16)]>;
type LogitsDm<C> = DmTensor<f32, C, SiteCl, FastRedSl, m![SiteWave % 4, HcMix]>;

/// RMS-normalizes joined streams in DM on `FastSl` (`16` channels).
fn normalize_joined<Streams: AxisName, Hidden: AxisName, Chips: M + 'static>(
    device: &mut Device,
    x_fast: &FastStreamsDm<Streams, Hidden, Chips>,
    inv_joined: f32,
    eps: f32,
) -> FastStreamsDm<Streams, Hidden, Chips> {
    type J<S, H> = Symbol<JoinedSlice<S, H>>;
    let x_join: DmTensorView<
        '_,
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![SiteWave % 4, { J<Streams, Hidden> }],
    > = unsafe { x_fast.view().reshape() };
    let part_sq: DmTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, 1 # 8]> = device
        .main
        .begin(x_join)
        .fetch::<m![SiteWave % 4, { J<Streams, Hidden> } / 16], m![{ J<Streams, Hidden> } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![SiteWave % 4, { J<Streams, Hidden> } / 8], m![{ J<Streams, Hidden> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![SiteWave % 4, { J<Streams, Hidden> } / 4],
            m![{ J<Streams, Hidden> } % 4],
        >()
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0_f32,
        )
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_joined)
        .vector_intra_slice_reduce::<JoinedSlice<Streams, Hidden>, m![SiteWave % 4], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let inv_rms_red: DmTensor<f32, Chips, SiteCl, FastRedSl, m![SiteWave % 4, 1 # 8]> = device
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
    let inv_rms_vrf: VrfTensor<f32, Chips, SiteCl, FastSl<Hidden>, m![SiteWave % 4, 1 # 8]> =
        device
            .sub
            .begin(inv_rms_bc.view())
            .fetch::<m![SiteWave % 4], m![1 # 8]>()
            .collect::<m![SiteWave % 4], m![1 # 8]>()
            .to_vrf();
    drop(inv_rms_bc);

    let x_norm: FastStreamsDm<Streams, Hidden, Chips> = device
        .main
        .begin(x_fast.view())
        .fetch::<m![SiteWave % 4, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![SiteWave % 4, Streams, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![SiteWave % 4, Streams, Hidden % (Hidden / 16) / 4],
            m![Hidden % 4],
        >()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms_vrf)
        .vector_widen_concat::<
            m![SiteWave % 4, Streams, Hidden % (Hidden / 16) / 8],
            m![Hidden % 8],
        >()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(inv_rms_vrf);
    x_norm
}

fn contract_hc<Streams: AxisName, Hidden: AxisName, Chips: M + 'static>(
    device: &mut Device,
    x_norm: &FastStreamsDm<Streams, Hidden, Chips>,
    w_dm: &HcWeightDm<Streams, Hidden, Chips>,
) -> LogitsDm<Chips> {
    let w_trf: TrfTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl<Hidden>,
        m![HcMix % 8],
        m![HcMix / 8, Streams, Hidden % (Hidden / 16)],
    > = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![HcMix % 8, HcMix / 8, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
        .collect::<m![HcMix % 8, HcMix / 8, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>(
        )
        .to_trf();
    let out: LogitsDm<Chips> = device
        .main
        .begin(x_norm.view())
        .fetch::<m![SiteWave % 4, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
        .collect::<m![SiteWave % 4, Streams, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
        .contract_outer::<m![
            SiteWave % 4,
            Streams,
            Hidden % (Hidden / 16) / 32,
            HcMix / 8
        ], m![Hidden % 32], _, _, _>(&w_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![SiteWave % 4, HcMix / 8]>()
        .contract_lane::<m![SiteWave % 4, HcMix / 8], m![HcMix % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<FastRedSl, m![SiteWave % 4, HcMix / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![HcMix % 8]>()
        .commit();
    drop(w_trf);
    out
}

/// Projects DM `x_fast` against `(hi, lo)` BF16 weights into FP32 `hc_logits`.
pub(super) fn project_dm_hilo<Streams: AxisName, Hidden: AxisName, Chips: M + 'static>(
    device: &mut Device,
    x_fast: &FastStreamsDm<Streams, Hidden, Chips>,
    w_hi_dm: &HcWeightDm<Streams, Hidden, Chips>,
    w_lo_dm: &HcWeightDm<Streams, Hidden, Chips>,
    inv_joined: f32,
    eps: f32,
) -> LogitsDm<Chips> {
    let x_norm = normalize_joined(device, x_fast, inv_joined, eps);
    let hi_sum = contract_hc(device, &x_norm, w_hi_dm);
    let lo_sum = contract_hc(device, &x_norm, w_lo_dm);
    drop(x_norm);
    let total: LogitsDm<Chips> = device
        .main
        .begin_interleaved::<SitePair2, _, _, _, _, _>(hi_sum.view(), lo_sum.view())
        .fetch::<m![SiteWave % 4, HcMix / 8, SitePair2], m![HcMix % 8]>()
        .collect::<m![SiteWave % 4, HcMix / 8, SitePair2], m![HcMix % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<SitePair2, m![SiteWave % 4, HcMix / 8]>()
        .vector_narrow_split::<m![SiteWave % 4, HcMix / 4], m![HcMix % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![SiteWave % 4, HcMix / 8], m![HcMix % 8]>()
        .vector_final()
        .commit_trim::<m![HcMix % 8]>()
        .commit();
    drop(hi_sum);
    drop(lo_sum);
    total
}

/// Double-buffered wave projection for `(hi, lo)` BF16 site read.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_waves_hilo<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    weights: &SiteWeightsHiLo<Layers, Streams, Hidden, Chips>,
    layer: usize,
    streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    waves: usize,
    inv_joined: f32,
    eps: f32,
    hc_logits: &mut HbmTensor<f32, Chips, m![MaxRows, HcMix]>,
) {
    let w_hi_dm: HcWeightDm<Streams, Hidden, Chips> = weights
        .hc_w_hi
        .view()
        .tile::<
            m![Layers],
            1,
            m![Layers = 1 # Layers, Hidden / (Hidden / 16), HcMix, Streams, Hidden % (Hidden / 16)],
        >(layer)
        .to_dm(&mut device.tdma);
    let w_lo_dm: HcWeightDm<Streams, Hidden, Chips> = weights
        .hc_w_lo
        .view()
        .tile::<
            m![Layers],
            1,
            m![Layers = 1 # Layers, Hidden / (Hidden / 16), HcMix, Streams, Hidden % (Hidden / 16)],
        >(layer)
        .to_dm(&mut device.tdma);

    let s_waves = unsafe {
        streams
            .view()
            .reshape::<Chips, m![MaxRows / 128, SiteWave, Streams, Hidden]>()
    };
    let (mut x_a, mut x_b) = (
        FastStreamsDm::<Streams, Hidden, Chips>::new(),
        FastStreamsDm::<Streams, Hidden, Chips>::new(),
    );
    let load_x = |dev: &mut Device, w: usize, dst: &mut FastStreamsDm<Streams, Hidden, Chips>| {
        s_waves
            .clone()
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), SiteWave, Streams, Hidden]>(
                w,
            )
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    let run_x = |dev: &mut Device,
                 w: usize,
                 src: &FastStreamsDm<Streams, Hidden, Chips>,
                 out: &mut HbmTensor<f32, Chips, m![MaxRows, HcMix]>| {
        let logits = project_dm_hilo(dev, src, &w_hi_dm, &w_lo_dm, inv_joined, eps);
        logits.view().to_hbm_view(
            &mut dev.tdma,
            unsafe { out.view_mut().reshape::<Chips, m![MaxRows / 128, SiteWave, HcMix]>() }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), SiteWave, HcMix]>(
                    w,
                ),
        );
    };
    load_x(device, 0, &mut x_a);
    let pairs = waves / 2;
    for pair in 0..pairs {
        let w0 = pair * 2;
        let w1 = w0 + 1;
        load_x(device, w1, &mut x_b);
        run_x(device, w0, &x_a, hc_logits);
        if w1 + 1 < waves {
            load_x(device, w1 + 1, &mut x_a);
        }
        run_x(device, w1, &x_b, hc_logits);
    }
    if waves % 2 == 1 {
        run_x(device, waves - 1, &x_a, hc_logits);
    }
    drop(w_hi_dm);
    drop(w_lo_dm);
}
