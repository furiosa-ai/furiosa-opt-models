//! Fast 512-slice VRF `Sinkhorn<20>` chunk and DM-resident `ManifoldMix` wave.

use furiosa_opt_std::prelude::*;

use super::{
    ChunkWaves4, FastSl32, HcDst, HcGrp, HcMix, ManifoldSiteCache, SinkCl, SinkSl, SinkWave,
    SiteCl, SiteWave, Terms5, TermsPad8,
};
use crate::ops::hyper::{EPSILON, SINKHORN_ITERS, Sinkhorn, decode_eps};

pub(super) fn sinkhorn_chunk<Streams: AxisName, MaxRows: AxisName, Chips: M + 'static>(
    device: &mut Device,
    chunk: usize,
    scale_vrf: &VrfTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]>,
    base_vrf: &VrfTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]>,
    cache: &mut ManifoldSiteCache<MaxRows, Chips>,
) {
    let eps = const { decode_eps::<EPSILON>() };
    let logits_chunks = unsafe {
        cache
            .hc_logits
            .view()
            .reshape::<Chips, m![MaxRows / 512, SinkWave, HcMix]>()
    };
    let raw_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]> = logits_chunks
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
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale_vrf)
        .vector_fp_binary(FpBinaryOp::AddF, base_vrf)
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

    let pre_dm_pad: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcDst # 8]> = device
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
        unsafe { pre_dm_pad.reshape() };
    pre_dm.view().to_hbm_view(
        &mut device.tdma,
        unsafe {
            cache
                .pre
                .view_mut()
                .reshape::<Chips, m![MaxRows / 512, SinkWave, TermsPad8]>()
        }
        .tile::<m![MaxRows / 512], 1, m![
            MaxRows / 512 = 1 #{!} (MaxRows / 512),
            SinkWave,
            TermsPad8
        ]>(chunk),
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

    let res_logits_raw: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcGrp = 4, HcDst]> = device
        .main
        .begin(mix_grp.tile::<m![HcGrp], 4, m![HcGrp = 4 # HcGrp, HcDst]>(2))
        .fetch::<m![HcGrp = 4], m![HcDst # 8]>()
        .collect::<m![HcGrp = 4], m![HcDst # 8]>()
        .commit_trim::<m![HcDst]>()
        .commit();
    drop(mix_aff);
    let res_logits: DmTensor<f32, Chips, SinkCl, SinkSl, m![1, Streams, HcDst]> =
        unsafe { res_logits_raw.reshape() };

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
        .tile::<m![MaxRows / 512], 1, m![
            MaxRows / 512 = 1 #{!} (MaxRows / 512),
            SinkWave,
            TermsPad8,
            HcDst
        ]>(chunk),
    );
    drop(mix_w_dm);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn mix_fast<Streams: AxisName, Hidden: AxisName, Chips: M + 'static>(
    dev: &mut Device,
    w_loc: usize,
    terms: &DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![SiteWave % 8, Terms5, Hidden % (Hidden / 32)],
    >,
    factors: &DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, TermsPad8, HcDst]>,
    buf: &mut DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![ChunkWaves4, SiteWave % 8, Streams, Hidden % (Hidden / 32)],
    >,
) {
    let coeff: VrfTensor<
        f32,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![SiteWave % 8, Terms5, HcDst, 1 # 8],
    > = dev
        .sub
        .begin(unsafe {
            factors.view().reshape::<
                Chips,
                SiteCl,
                FastSl32<Hidden>,
                m![SiteWave % 8, Terms5 # TermsPad8, HcDst],
            >()
        })
        .fetch::<m![SiteWave % 8, Terms5, HcDst], m![1 # 8]>()
        .collect::<m![SiteWave % 8, Terms5, HcDst], m![1 # 8]>()
        .to_vrf();

    dev.main
        .begin(terms.view())
        .fetch::<m![SiteWave % 8, HcDst, Hidden % (Hidden / 32) / 16, Terms5], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![
            SiteWave % 8,
            HcDst,
            Hidden % (Hidden / 32) / 16,
            Terms5,
            Hidden % 16 / 8
        ], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![
            SiteWave % 8,
            HcDst,
            Hidden % (Hidden / 32) / 16,
            Terms5,
            Hidden % 16 / 4
        ], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &coeff)
        .vector_intra_slice_reduce::<Terms5, m![
            SiteWave % 8,
            HcDst,
            Hidden % (Hidden / 32) / 16,
            Hidden % 16 / 4
        ], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![SiteWave % 8, HcDst, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>(
        )
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit_view(unsafe {
            buf.view_mut()
                .tile::<m![ChunkWaves4], 1, m![
                    ChunkWaves4 = 1 #{!} 4,
                    SiteWave % 8,
                    Streams,
                    Hidden % (Hidden / 32)
                ]>(w_loc)
                .reshape::<
                    Chips,
                    SiteCl,
                    FastSl32<Hidden>,
                    m![ChunkWaves4 = 1 #{!} 4, SiteWave % 8, HcDst, Hidden % (Hidden / 32)],
                >()
        });
    drop(coeff);
}
