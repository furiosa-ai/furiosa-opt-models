//! Fast 32-channel `ManifoldSite` weight preload and DM-resident `hc_proj`.

use furiosa_opt_std::prelude::*;

use super::{
    ChunkWaves4, FastRed32Sl, FastSl32, FastW32Dm, FastW32Trf, HcAff2, HcMix, Joined512,
    ManifoldSiteFastWeights, SinkCl, SinkSl, SiteCl, SiteWave,
};
use crate::ops::hyper::{EPSILON, decode_eps};

pub(super) fn start_dma<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    weights: &ManifoldSiteFastWeights<Layers, Streams, Hidden, Chips>,
    layer: usize,
) -> (
    FastW32Dm<Streams, Hidden, Chips>,
    DmTensor<f32, Chips, SinkCl, SinkSl, m![HcAff2, HcMix]>,
    DmTensor<bf16, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]>,
) {
    let w_dm: FastW32Dm<Streams, Hidden, Chips> = weights
        .hc_w
        .view()
        .tile::<m![Layers], 1, m![
            Layers = 1 # Layers,
            Hidden / (Hidden / 32),
            HcMix,
            Streams,
            Hidden % (Hidden / 32)
        ]>(layer)
        .to_dm(&mut device.tdma);
    let aff_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcAff2, HcMix]> = weights
        .hc_aff
        .view()
        .tile::<m![Layers], 1, m![Layers = 1 # Layers, HcAff2, HcMix]>(layer)
        .to_dm(&mut device.tdma);
    let norm_dm: DmTensor<bf16, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]> =
        weights
            .norm
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, Hidden]>(layer)
            .to_dm(&mut device.tdma);
    (w_dm, aff_dm, norm_dm)
}

pub(super) fn finish_vrf<Streams: AxisName, Hidden: AxisName, Chips: M + 'static>(
    device: &mut Device,
    w_dm: FastW32Dm<Streams, Hidden, Chips>,
    aff_dm: DmTensor<f32, Chips, SinkCl, SinkSl, m![HcAff2, HcMix]>,
    norm_dm: DmTensor<bf16, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]>,
) -> (
    FastW32Trf<Streams, Hidden, Chips>,
    VrfTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]>,
    VrfTensor<f32, Chips, SinkCl, SinkSl, m![HcMix]>,
    VrfTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]>,
) {
    let w_trf: FastW32Trf<Streams, Hidden, Chips> = device
        .sub
        .begin(w_dm.view())
        .fetch::<m![HcMix % 8, HcMix / 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .collect::<m![HcMix % 8, HcMix / 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>(
        )
        .to_trf();
    drop(w_dm);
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
    drop(aff_dm);
    let gain_vrf: VrfTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![Hidden % (Hidden / 32)]> =
        device
            .sub
            .begin(norm_dm.view())
            .fetch::<m![Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
            .to_vrf();
    drop(norm_dm);
    (w_trf, scale_vrf, base_vrf, gain_vrf)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn hc_proj_dm<
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(
    dev: &mut Device,
    w_abs: usize,
    x_dm: DmTensorView<
        '_,
        bf16,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![ChunkWaves4 = 1 # 4, SiteWave % 8, Streams, Hidden % (Hidden / 32)],
    >,
    w_trf: &FastW32Trf<Streams, Hidden, Chips>,
    hc_logits: &mut HbmTensor<f32, Chips, m![MaxRows, HcMix]>,
) {
    let eps = const { decode_eps::<EPSILON>() };
    let inv_joined = const { 1.0_f32 / (Streams::SIZE * Hidden::SIZE) as f32 };

    let x_joined = unsafe {
        x_dm.clone().reshape::<
            Chips,
            SiteCl,
            FastSl32<Hidden>,
            m![ChunkWaves4 = 1 # 4, SiteWave % 8, Joined512],
        >()
    };
    let part_sq: DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, 1 # 8]> = dev
        .main
        .begin(x_joined)
        .fetch::<m![SiteWave % 8, Joined512 / 16], m![Joined512 % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![SiteWave % 8, Joined512 / 8], m![Joined512 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![SiteWave % 8, Joined512 / 4], m![Joined512 % 4]>()
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            BinaryArgMode::Mode00,
            0.0_f32,
        )
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_joined)
        .vector_intra_slice_reduce::<Joined512, m![SiteWave % 8], m![1 # 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let inv_rms_red: DmTensor<f32, Chips, SiteCl, FastRed32Sl, m![SiteWave % 8, 1 # 8]> = dev
        .main
        .begin(part_sq.view())
        .fetch::<m![SiteWave % 8], m![1 # 8]>()
        .collect::<m![SiteWave % 8], m![1 # 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<FastRed32Sl, m![SiteWave % 8]>(InterSliceReduceOpF32::Add)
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

    let inv_rms_bc: DmTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, 1 # 8]> =
        unsafe { inv_rms_red.reshape() };
    let inv_rms_join: VrfTensor<f32, Chips, SiteCl, FastSl32<Hidden>, m![SiteWave % 8, 1 # 8]> =
        dev.sub
            .begin(inv_rms_bc.view())
            .fetch::<m![SiteWave % 8], m![1 # 8]>()
            .collect::<m![SiteWave % 8], m![1 # 8]>()
            .to_vrf();
    drop(inv_rms_bc);

    let x_norm: DmTensor<
        bf16,
        Chips,
        SiteCl,
        FastSl32<Hidden>,
        m![SiteWave % 8, Streams, Hidden % (Hidden / 32)],
    > = dev
        .main
        .begin(x_dm)
        .fetch::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 4], m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_rms_join)
        .vector_widen_concat::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 8], m![Hidden % 8]>()
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<m![Hidden % 8]>()
        .commit();
    drop(inv_rms_join);

    let mix_all: DmTensor<f32, Chips, SiteCl, FastRed32Sl, m![SiteWave % 8, HcMix]> = dev
        .main
        .begin(x_norm.view())
        .fetch::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .collect::<m![SiteWave % 8, Streams, Hidden % (Hidden / 32) / 16], m![Hidden % 16]>()
        .contract_outer::<m![
            SiteWave % 8,
            Streams,
            Hidden % (Hidden / 32) / 16,
            HcMix / 8
        ], m![Hidden % 16], _, _, _>(w_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![SiteWave % 8, HcMix / 8]>()
        .contract_lane::<m![SiteWave % 8, HcMix / 8], m![HcMix % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<FastRed32Sl, m![SiteWave % 8, HcMix / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![HcMix % 8]>()
        .commit();
    drop(x_norm);

    mix_all.view().to_hbm_view(
        &mut dev.tdma,
        unsafe {
            hc_logits
                .view_mut()
                .reshape::<Chips, m![MaxRows / 128, SiteWave, HcMix]>()
        }
        .tile::<m![MaxRows / 128], 1, m![
            MaxRows / 128 = 1 #{!} (MaxRows / 128),
            SiteWave,
            HcMix
        ]>(w_abs),
    );
}
