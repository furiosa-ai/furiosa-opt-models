//! Zero-`StoS` 1-wave 512-slice VRF `Sinkhorn<20>` and 16/32-channel
//! `ManifoldMix` hyper-connection site leaves.

mod bridge;
mod bridge_tail;
mod fast_collapse;
mod fast_proj;
mod fast_sink;
mod read;
mod read_collapse;
mod read_fast;
mod read_sink;
mod write;

pub use bridge::site_bridge;
pub use read::site_read;
pub use read_fast::site_read_fast;
pub use write::site_write;

use furiosa_opt_std::prelude::*;

axes![
    SiteWave = 128,
    SinkWave = 512,
    ChunkWaves4 = 4,
    HcAff2 = 2,
    HcMix = 24,
    HcGrp = 6,
    HcDst = 4,
    Terms5 = 5,
    TermsPad8 = 8,
    Joined512 = 512
];

pub(super) type SiteCl = m![SiteWave / 64];
pub(super) type SiteJoinSl<S, H> = m![S, H / 64];
pub(super) type SiteJoin256Sl<S, H> = m![S, H / 128, SiteWave % 64 / 32];
pub(super) type FastSl<H> = m![SiteWave % 64 / 4, H / (H / 16)];
pub(super) type FastRedSl = m![SiteWave % 64 / 4, 1 # 16];
pub(super) type FastSl32<H> = m![SiteWave % 64 / 8, H / (H / 32)];
pub(super) type FastRed32Sl = m![SiteWave % 64 / 8, 1 # 32];
pub(super) type SinkCl = m![SinkWave / 256];
pub(super) type SinkSl = m![SinkWave % 256];

pub(super) type FastW32Dm<Streams, Hidden, Chips> =
    DmTensor<bf16, Chips, SiteCl, FastSl32<Hidden>, m![Streams, HcMix, Hidden % (Hidden / 32)]>;
pub(super) type FastW32Trf<Streams, Hidden, Chips> = TrfTensor<
    bf16,
    Chips,
    SiteCl,
    FastSl32<Hidden>,
    m![HcMix % 8],
    m![HcMix / 8, Streams, Hidden % (Hidden / 32)],
>;

#[derive(DeviceSend)]
pub struct ManifoldSiteWeights<
    Layers: AxisName,
    Streams: AxisName,
    Hidden: AxisName,
    Chips: M + 'static,
> {
    pub hc_w: HbmTensor<bf16, Chips, m![Layers, Streams, Hidden / 64, HcMix, Hidden % 64]>,
    pub hc_scale: HbmTensor<f32, Chips, m![Layers, HcMix]>,
    pub hc_base: HbmTensor<f32, Chips, m![Layers, HcMix]>,
    pub norm: HbmTensor<bf16, Chips, m![Layers, Hidden]>,
}

#[derive(DeviceSend)]
pub struct ManifoldSiteCache<MaxRows: AxisName, Chips: M + 'static> {
    pub hc_logits: HbmTensor<f32, Chips, m![MaxRows, HcMix]>,
    pub pre: HbmTensor<f32, Chips, m![MaxRows, TermsPad8]>,
    pub mix_w: HbmTensor<f32, Chips, m![MaxRows, TermsPad8, HcDst]>,
}

#[derive(DeviceSend)]
pub struct ManifoldSiteFastWeights<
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
    pub hc_aff: HbmTensor<f32, Chips, m![Layers, HcAff2, HcMix]>,
    pub norm: HbmTensor<bf16, Chips, m![Layers, Hidden]>,
}
