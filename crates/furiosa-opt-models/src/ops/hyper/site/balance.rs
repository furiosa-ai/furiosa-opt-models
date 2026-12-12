//! 1-wave `512`-slice VRF `Sinkhorn<20>` balancing for [`ManifoldSite`](super::ManifoldSite).

use furiosa_opt_std::prelude::*;

use super::{HcDst, HcGrp, HcMix, ManifoldSiteCache, SinkCl, SinkSl, SinkWave, TermsPad8};
use crate::ops::hyper::{EPSILON, SINKHORN_ITERS, Sinkhorn, decode_eps};

/// Balances `cache.hc_logits` via 1-wave 512-slice VRF `Sinkhorn<20>` into `(cache.pre, cache.mix_w)`.
pub(super) fn balance_chunks<
    Layers: AxisName,
    Streams: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    hc_scale: &HbmTensor<f32, Chips, m![Layers, HcMix]>,
    hc_base: &HbmTensor<f32, Chips, m![Layers, HcMix]>,
    layer: usize,
    n_rows: usize,
    cache: &mut ManifoldSiteCache<MaxRows, Chips>,
) {
    let eps = const { decode_eps::<EPSILON>() };
    let scale_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = hc_scale
        .view()
        .tile::<m![Layers], 1, m![Layers = 1 # Layers, HcMix]>(layer)
        .to_dm(&mut device.tdma);
    let scale_vrf: VrfTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = device
        .sub
        .begin(scale_dm.view())
        .fetch::<m![HcMix / 8], m![HcMix % 8]>()
        .collect::<m![HcMix / 8], m![HcMix % 8]>()
        .to_vrf();
    drop(scale_dm);

    let base_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = hc_base
        .view()
        .tile::<m![Layers], 1, m![Layers = 1 # Layers, HcMix]>(layer)
        .to_dm(&mut device.tdma);
    let base_vrf: VrfTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = device
        .sub
        .begin(base_dm.view())
        .fetch::<m![HcMix / 8], m![HcMix % 8]>()
        .collect::<m![HcMix / 8], m![HcMix % 8]>()
        .to_vrf();
    drop(base_dm);

    let sink_chunks = (n_rows + SinkWave::SIZE - 1) / SinkWave::SIZE;
    let logits_chunks = unsafe {
        cache
            .hc_logits
            .view()
            .reshape::<Chips, m![MaxRows / 512, SinkWave, HcMix]>()
    };
    for chunk in 0..sink_chunks {
        let raw_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = logits_chunks
            .clone()
            .tile::<m![MaxRows / 512], 1, m![MaxRows / 512 = 1 # (MaxRows / 512), SinkWave, HcMix]>(
                chunk,
            )
            .to_dm(&mut device.tdma);
        let mix_aff: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = device
            .main
            .begin(raw_dm.view())
            .fetch::<m![HcMix / 8], m![HcMix % 8]>()
            .collect::<m![HcMix / 8], m![HcMix % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![HcMix / 4], m![HcMix % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale_vrf)
            .vector_fp_binary(FpBinaryOp::AddF, &base_vrf)
            .vector_widen_concat::<m![HcMix / 8], m![HcMix % 8]>()
            .vector_final()
            .commit_trim::<m![HcMix % 8]>()
            .commit();
        drop(raw_dm);

        let mix_grp = unsafe {
            mix_aff
                .view()
                .reshape::<Chips, SinkCl, SinkSl, m![HcGrp, HcDst]>()
        };
        let pre_pad: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcDst # 8]> = device
            .main
            .begin(
                mix_grp
                    .clone()
                    .tile::<m![HcGrp], 1, m![HcGrp = 1 # HcGrp, HcDst]>(0),
            )
            .fetch::<m![1], m![HcDst # 8]>()
            .collect::<m![1], m![HcDst # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![HcDst # 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::AddF, eps)
            .vector_widen_pad::<m![HcDst # 8]>()
            .vector_final()
            .commit_trim::<m![HcDst # 8]>()
            .commit();
        let pre_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![TermsPad8]> =
            unsafe { pre_pad.reshape() };
        pre_dm.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                cache
                    .pre
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 512, SinkWave, TermsPad8]>()
            }
            .tile::<m![MaxRows / 512], 1, m![MaxRows / 512 = 1 #{!} (MaxRows / 512), SinkWave, TermsPad8]>(
                chunk,
            ),
        );
        drop(pre_dm);

        let mut mix_w_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![1, TermsPad8, HcDst]> =
            DmTensor::new();
        device
            .main
            .begin(
                mix_grp
                    .clone()
                    .tile::<m![HcGrp], 1, m![HcGrp = 1 # HcGrp, HcDst]>(1),
            )
            .fetch::<m![1], m![HcDst # 8]>()
            .collect::<m![1], m![HcDst # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![HcDst # 4]>()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 2.0_f32)
            .vector_widen_pad::<m![HcDst # 8]>()
            .vector_final()
            .commit_trim::<m![HcDst]>()
            .commit_view(
                mix_w_dm
                    .view_mut()
                    .tile::<m![TermsPad8], 1, m![1, TermsPad8 = 1 #{!} TermsPad8, HcDst]>(
                        Streams::SIZE,
                    ),
            );
        let res_raw: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcGrp = 4, HcDst]> = device
            .main
            .begin(mix_grp.tile::<m![HcGrp], 4, m![HcGrp = 4 # HcGrp, HcDst]>(2))
            .fetch::<m![HcGrp = 4], m![HcDst # 8]>()
            .collect::<m![HcGrp = 4], m![HcDst # 8]>()
            .commit_trim::<m![HcDst]>()
            .commit();
        drop(mix_aff);
        let res_logits: DmTensor<f32, Chips, SinkCl, SinkSl, m![1, Streams, HcDst]> =
            unsafe { res_raw.reshape() };
        Sinkhorn::<Streams, SINKHORN_ITERS, EPSILON>::balance_dm::<
            Chips,
            SinkCl,
            SinkSl,
            m![1],
            Streams,
            HcDst,
            _,
        >(device, res_logits.view(), unsafe {
            mix_w_dm
                .view_mut()
                .reshape::<Chips, SinkCl, SinkSl, m![1, Streams # TermsPad8, HcDst]>()
        });
        drop(res_logits);
        unsafe {
            mix_w_dm
                .view()
                .reshape::<Chips, SinkCl, SinkSl, m![TermsPad8, HcDst]>()
        }
        .to_hbm_view(
            &mut device.tdma,
            unsafe {
                cache
                    .mix_w
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 512, SinkWave, TermsPad8, HcDst]>()
            }
            .tile::<
                m![MaxRows / 512],
                1,
                m![MaxRows / 512 = 1 #{!} (MaxRows / 512), SinkWave, TermsPad8, HcDst],
            >(chunk),
        );
        drop(mix_w_dm);
    }
    drop(scale_vrf);
    drop(base_vrf);
}
