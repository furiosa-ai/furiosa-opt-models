//! Fused 1-wave `512`-slice `Sinkhorn<20>` hyper-connection site (`ManifoldSite`):
//! double-buffered 16-channel `FastSl` read, bridge (write + next-site projection), and write.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{EPSILON, StreamsHbm, decode_eps};
use crate::load::Load;
use crate::ops::linear::fp8::Bf16Rows;
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;

mod balance;
mod mix;
mod project;
mod sinkhorn;

axes![
    HcMix = 24,
    HcGrp = 6,
    HcDst = 4,
    SiteWave = 128,
    SinkWave = 512,
    Terms5 = 5,
    TermsPad8 = 8,
    SitePair2 = 2
];

#[derive(Clone, Copy, Debug)]
pub(super) struct JoinedSlice<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

impl<Streams: AxisName, Hidden: AxisName> AxisName for JoinedSlice<Streams, Hidden> {
    const NAME: Ident = Ident::new("JoinedSlice");
    const SIZE: usize = {
        assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(256));
        Streams::SIZE * (Hidden::SIZE / 16)
    };
}

pub(super) type SiteCl = m![SiteWave / 64];
pub(super) type FastSl<H> = m![SiteWave % 64 / 4, H / (H / 16)];
pub(super) type FastRedSl = m![SiteWave % 64 / 4, 1 # 16];
pub(super) type SinkCl = m![SinkWave / 256];
pub(super) type SinkSl = m![SinkWave % 256];

/// Per-layer `(hi, lo)` BF16 hyper-connection weights for exact FP32-grade coefficient projection.
#[derive(DeviceSend)]
pub struct SiteWeightsHiLo<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Chips: M + 'static,
> {
    pub hc_w_hi: HbmTensor<
        bf16,
        Chips,
        m![
            Layers,
            Hidden / (Hidden / 16),
            HcMix,
            Streams,
            Hidden % (Hidden / 16)
        ],
    >,
    pub hc_w_lo: HbmTensor<
        bf16,
        Chips,
        m![
            Layers,
            Hidden / (Hidden / 16),
            HcMix,
            Streams,
            Hidden % (Hidden / 16)
        ],
    >,
    pub hc_scale: HbmTensor<f32, Chips, m![Layers, HcMix]>,
    pub hc_base: HbmTensor<f32, Chips, m![Layers, HcMix]>,
    pub norm: HbmTensor<bf16, Chips, m![Layers, Hidden]>,
}

/// Scratch coefficients cached between site read and site write/bridge.
#[derive(DeviceSend)]
pub struct ManifoldSiteCache<MaxRows: AxisName, Chips: M + 'static> {
    pub hc_logits: HbmTensor<f32, Chips, m![MaxRows, HcMix]>,
    pub pre: HbmTensor<f32, Chips, m![MaxRows, TermsPad8]>,
    pub mix_w: HbmTensor<f32, Chips, m![MaxRows, TermsPad8, HcDst]>,
}

/// Unified 512-slice `Sinkhorn<20>` hyper-connection site operator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct ManifoldSite<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static,
>(PhantomData<fn() -> (Layers, Streams, Hidden, MaxRows, Chips)>);

impl<Layers: AxisName, Streams: AxisName, Hidden: AxisName, MaxRows: AxisName, Chips: M + 'static>
    ManifoldSite<Layers, Streams, Hidden, MaxRows, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Projects `(hi, lo)` BF16 logits, runs 1-wave `Sinkhorn<20>`, collapses streams, and RMSNorms
    /// into `act_bf16`.
    #[allow(clippy::too_many_arguments)]
    pub fn read(
        &self,
        device: &mut Device,
        weights: &SiteWeightsHiLo<Layers, Streams, Hidden, Chips>,
        layer: usize,
        streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        live: &Value<Chips>,
        cache: &mut ManifoldSiteCache<MaxRows, Chips>,
        act_bf16: &mut Bf16Rows<MaxRows, Hidden, Chips>,
    ) {
        const {
            assert!(Streams::SIZE == 4);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(256));
            assert!(
                MaxRows::SIZE >= SinkWave::SIZE && MaxRows::SIZE.is_multiple_of(SinkWave::SIZE)
            );
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + SiteWave::SIZE - 1) / SiteWave::SIZE;
        if waves == 0 {
            return;
        }
        let eps = const { decode_eps::<EPSILON>() };
        let inv_joined = const { 1.0_f32 / (Streams::SIZE * Hidden::SIZE) as f32 };
        project::project_waves_hilo(
            device,
            weights,
            layer,
            streams,
            waves,
            inv_joined,
            eps,
            &mut cache.hc_logits,
        );
        sinkhorn::sinkhorn_collapse_bf16(
            device,
            &weights.hc_scale,
            &weights.hc_base,
            &weights.norm,
            layer,
            streams,
            n_rows,
            waves,
            cache,
            act_bf16,
        );
    }

    /// Fuses previous-site write (`next_streams`) with next-site `(hi, lo)` logit projection in DM
    /// (zero `out_streams` HBM reload), then runs `Sinkhorn<20>` + pre-collapse + RMSNorm.
    #[allow(clippy::too_many_arguments)]
    pub fn bridge(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        branch: &Bf16Rows<MaxRows, Hidden, Chips>,
        prev_cache: &ManifoldSiteCache<MaxRows, Chips>,
        next_weights: &SiteWeightsHiLo<Layers, Streams, Hidden, Chips>,
        next_layer: usize,
        live: &Value<Chips>,
        out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        next_cache: &mut ManifoldSiteCache<MaxRows, Chips>,
        act_bf16: &mut Bf16Rows<MaxRows, Hidden, Chips>,
    ) {
        const {
            assert!(Streams::SIZE == 4);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(256));
            assert!(
                MaxRows::SIZE >= SinkWave::SIZE && MaxRows::SIZE.is_multiple_of(SinkWave::SIZE)
            );
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + SiteWave::SIZE - 1) / SiteWave::SIZE;
        if waves == 0 {
            return;
        }
        let eps = const { decode_eps::<EPSILON>() };
        let inv_joined = const { 1.0_f32 / (Streams::SIZE * Hidden::SIZE) as f32 };
        mix::bridge_waves_hilo(
            device,
            streams,
            branch,
            prev_cache,
            next_weights,
            next_layer,
            waves,
            inv_joined,
            eps,
            out_streams,
            &mut next_cache.hc_logits,
        );
        sinkhorn::sinkhorn_collapse_bf16(
            device,
            &next_weights.hc_scale,
            &next_weights.hc_base,
            &next_weights.norm,
            next_layer,
            out_streams,
            n_rows,
            waves,
            next_cache,
            act_bf16,
        );
    }

    /// Mixes `streams` and `branch` via cached Sinkhorn weights into `out_streams`.
    #[allow(clippy::too_many_arguments)]
    pub fn write(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        branch: &Bf16Rows<MaxRows, Hidden, Chips>,
        cache: &ManifoldSiteCache<MaxRows, Chips>,
        live: &Value<Chips>,
        out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
    ) {
        mix::write_waves(device, streams, branch, cache, live, out_streams);
    }
}
