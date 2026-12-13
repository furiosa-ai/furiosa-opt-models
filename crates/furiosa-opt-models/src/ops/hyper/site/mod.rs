//! Fused 1-wave `512`-slice `Sinkhorn<20>` hyper-connection site (`ManifoldSite`):
//! DM-resident `FastSl32` `read`, `bridge_fp8` (with fused FP8 emission), and `write`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::StreamsHbm;
use crate::load::Load;
use crate::ops::linear::fp8::{Bf16Rows, Fp8Rows};
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;

mod balance;
mod bridge_ex;
mod mix;
mod project;
mod sinkhorn;
mod write;

pub use bridge_ex::ExPeers4;

axes![
    HcMix = 24,
    HcGrp = 6,
    HcDst = 4,
    SiteWave = 128,
    SinkWave = 512,
    ChunkWaves4 = 4,
    Terms5 = 5,
    TermsPad8 = 8
];

#[derive(Clone, Copy, Debug)]
pub(super) struct JoinedSlice32<Streams, Hidden>(PhantomData<(Streams, Hidden)>);

impl<Streams: AxisName, Hidden: AxisName> AxisName for JoinedSlice32<Streams, Hidden> {
    const NAME: Ident = Ident::new("JoinedSlice32");
    const SIZE: usize = {
        assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
        Streams::SIZE * (Hidden::SIZE / 32)
    };
}

pub(super) type SiteCl = m![SiteWave / 64];
pub(super) type FastSl<H> = m![SiteWave % 64 / 4, H / (H / 16)];
pub(super) type FastSl32<H> = m![SiteWave % 64 / 8, H / (H / 32)];
pub(super) type FastRed32Sl = m![SiteWave % 64 / 8, 1 # 32];
pub(super) type SinkCl = m![SinkWave / 256];
pub(super) type SinkSl = m![SinkWave % 256];

pub type FastW32Dm<Streams, Hidden, Chips> =
    DmTensor<bf16, Chips, SiteCl, FastSl32<Hidden>, m![Streams, HcMix, Hidden % (Hidden / 32)]>;
pub(super) type FastW32Trf<Streams, Hidden, Chips> = TrfTensor<
    bf16,
    Chips,
    SiteCl,
    FastSl32<Hidden>,
    m![HcMix % 8],
    m![HcMix / 8, Streams, Hidden % (Hidden / 32)],
>;
pub(super) type ChunkBuf<Streams, Hidden, Chips> = DmTensor<
    bf16,
    Chips,
    SiteCl,
    FastSl32<Hidden>,
    m![ChunkWaves4, SiteWave % 8, Streams, Hidden % (Hidden / 32)],
>;

/// Per-layer single-BF16 `FastSl32` hyper-connection weights.
#[derive(DeviceSend)]
pub struct SiteWeightsFast<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Chips: M + 'static,
> {
    pub hc_w: HbmTensor<
        bf16,
        Chips,
        m![
            Layers,
            Hidden / (Hidden / 32),
            HcMix,
            Streams,
            Hidden % (Hidden / 32)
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

    /// Reads `streams` once into DM-resident `512`-row `FastSl32` chunks, runs `hc_proj`,
    /// `Sinkhorn<20>`, and pre-collapse + RMSNorm into both `act_bf16` and `act_fp8`.
    #[allow(clippy::too_many_arguments)]
    pub fn read_fp8(
        &self,
        device: &mut Device,
        weights: &SiteWeightsFast<Layers, Streams, Hidden, Chips>,
        layer: usize,
        streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        live: &Value<Chips>,
        fp8_scale: f32,
        cache: &mut ManifoldSiteCache<MaxRows, Chips>,
        act_bf16: &mut Bf16Rows<MaxRows, Hidden, Chips>,
        act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
    ) {
        self.read_hooked(
            device,
            weights,
            layer,
            streams,
            live,
            fp8_scale,
            cache,
            act_bf16,
            act_fp8,
            |_| {},
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn read_hooked(
        &self,
        device: &mut Device,
        weights: &SiteWeightsFast<Layers, Streams, Hidden, Chips>,
        layer: usize,
        streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        live: &Value<Chips>,
        fp8_scale: f32,
        cache: &mut ManifoldSiteCache<MaxRows, Chips>,
        act_bf16: &mut Bf16Rows<MaxRows, Hidden, Chips>,
        act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
        on_before_sinkhorn: impl FnMut(&mut Device),
    ) {
        const {
            assert!(Streams::SIZE == 4);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
            assert!(
                MaxRows::SIZE >= SinkWave::SIZE && MaxRows::SIZE.is_multiple_of(SinkWave::SIZE)
            );
        }
        let n_rows = live.extent::<m![MaxRows]>();
        if n_rows == 0 {
            return;
        }
        project::read_fast_waves(
            device,
            weights,
            layer,
            streams,
            n_rows,
            fp8_scale,
            cache,
            act_bf16,
            act_fp8,
            on_before_sinkhorn,
        );
    }

    pub fn preload_hc(
        &self,
        device: &mut Device,
        weights: &SiteWeightsFast<Layers, Streams, Hidden, Chips>,
        layer: usize,
        w_dm: &mut FastW32Dm<Streams, Hidden, Chips>,
    ) {
        weights
            .hc_w
            .view()
            .tile::<m![Layers], 1, m![
                Layers = 1 # Layers,
                Hidden / (Hidden / 32),
                HcMix,
                Streams,
                Hidden % (Hidden / 32)
            ]>(layer)
            .to_dm_view(&mut device.tdma, w_dm.view_mut());
    }

    /// Fuses previous-site write with next-site `hc_proj` (from preloaded `w_dm`) + `Sinkhorn<20>`
    /// + dual `(act_bf16, act_fp8)` collapse directly from DM-resident `512`-row chunks.
    #[allow(clippy::too_many_arguments)]
    pub fn bridge_fp8_preloaded(
        &self,
        device: &mut Device,
        w_dm: FastW32Dm<Streams, Hidden, Chips>,
        streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        branch: &Bf16Rows<MaxRows, Hidden, Chips>,
        prev_cache: &ManifoldSiteCache<MaxRows, Chips>,
        next_weights: &SiteWeightsFast<Layers, Streams, Hidden, Chips>,
        next_layer: usize,
        live: &Value<Chips>,
        fp8_scale: f32,
        out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        next_cache: &mut ManifoldSiteCache<MaxRows, Chips>,
        act_bf16: &mut Bf16Rows<MaxRows, Hidden, Chips>,
        act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
    ) {
        const {
            assert!(Streams::SIZE == 4);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
            assert!(
                MaxRows::SIZE >= SinkWave::SIZE && MaxRows::SIZE.is_multiple_of(SinkWave::SIZE)
            );
        }
        let n_rows = live.extent::<m![MaxRows]>();
        if n_rows == 0 {
            drop(w_dm);
            return;
        }
        mix::bridge_fast_waves(
            device,
            w_dm,
            streams,
            branch,
            prev_cache,
            next_weights,
            next_layer,
            n_rows,
            fp8_scale,
            out_streams,
            next_cache,
            act_bf16,
            act_fp8,
        );
    }

    /// Fuses previous-site write with next-site `hc_proj` + `Sinkhorn<20>` + dual `(act_bf16, act_fp8)`
    /// collapse directly from DM-resident `512`-row chunks (`0` `out_streams` HBM reload).
    #[allow(clippy::too_many_arguments)]
    pub fn bridge_fp8(
        &self,
        device: &mut Device,
        streams: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        branch: &Bf16Rows<MaxRows, Hidden, Chips>,
        prev_cache: &ManifoldSiteCache<MaxRows, Chips>,
        next_weights: &SiteWeightsFast<Layers, Streams, Hidden, Chips>,
        next_layer: usize,
        live: &Value<Chips>,
        fp8_scale: f32,
        out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        next_cache: &mut ManifoldSiteCache<MaxRows, Chips>,
        act_bf16: &mut Bf16Rows<MaxRows, Hidden, Chips>,
        act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
    ) {
        let mut w_dm = FastW32Dm::<Streams, Hidden, Chips>::new();
        self.preload_hc(device, next_weights, next_layer, &mut w_dm);
        self.bridge_fp8_preloaded(
            device,
            w_dm,
            streams,
            branch,
            prev_cache,
            next_weights,
            next_layer,
            live,
            fp8_scale,
            out_streams,
            next_cache,
            act_bf16,
            act_fp8,
        );
    }

    /// Fuses 4-peer FP8 sum + `shared_out` + site write + next-layer `hc_proj` + `Sinkhorn<20>` +
    /// dual `(act_bf16, act_fp8)` collapse in DM (`0` branch or stream HBM reload).
    #[allow(clippy::too_many_arguments)]
    pub fn bridge_exchange(
        &self,
        device: &mut Device,
        w_dm: FastW32Dm<Streams, Hidden, Chips>,
        ex_fp8: &HbmTensor<f8e4m3, Chips, m![ExPeers4, MaxRows, Hidden]>,
        shared_out: &Bf16Rows<MaxRows, Hidden, Chips>,
        streams_in: &StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        prev_cache: &ManifoldSiteCache<MaxRows, Chips>,
        next_weights: &SiteWeightsFast<Layers, Streams, Hidden, Chips>,
        next_layer: usize,
        live: &Value<Chips>,
        inv_a2a_scale: f32,
        fp8_scale: f32,
        out_streams: &mut StreamsHbm<Chips, MaxRows, Streams, Hidden>,
        next_cache: &mut ManifoldSiteCache<MaxRows, Chips>,
        act_bf16: &mut Bf16Rows<MaxRows, Hidden, Chips>,
        act_fp8: &mut Fp8Rows<MaxRows, Hidden, Chips>,
        on_before_sinkhorn: impl FnMut(&mut Device),
    ) {
        const {
            assert!(Streams::SIZE == 4);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
            assert!(
                MaxRows::SIZE >= SinkWave::SIZE && MaxRows::SIZE.is_multiple_of(SinkWave::SIZE)
            );
        }
        let n_rows = live.extent::<m![MaxRows]>();
        if n_rows == 0 {
            drop(w_dm);
            return;
        }
        bridge_ex::bridge_exchange_waves(
            device,
            w_dm,
            ex_fp8,
            shared_out,
            streams_in,
            prev_cache,
            next_weights,
            next_layer,
            n_rows,
            inv_a2a_scale,
            fp8_scale,
            out_streams,
            next_cache,
            act_bf16,
            act_fp8,
            on_before_sinkhorn,
        );
    }

    /// Runs double-buffered `FastSl` `Terms(5)` stream mix into `out_streams`.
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
        const {
            assert!(Streams::SIZE == 4);
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(256));
            assert!(
                MaxRows::SIZE >= SiteWave::SIZE && MaxRows::SIZE.is_multiple_of(SiteWave::SIZE)
            );
        }
        write::write_waves(device, streams, branch, cache, live, out_streams);
    }
}
