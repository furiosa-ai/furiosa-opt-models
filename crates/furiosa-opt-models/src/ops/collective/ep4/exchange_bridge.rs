//! Single-command FP8 `AllToAll<4>` bridged directly into next-layer `ManifoldSite::bridge_exchange`.

use furiosa_opt_std::prelude::*;

use super::{ExchangedFp8, GlobalRows, O4, PeerExchange};
use crate::ops::collective::ChipMap;
use crate::ops::hyper::{
    ExPeers4, FastW32Dm, ManifoldSite, ManifoldSiteCache, SiteWeightsFast, StreamsHbm,
};
use crate::ops::linear::fp8::{Bf16Rows, Fp8Rows};
use crate::tensor::{parallel::Shard, scalar::Value};

impl<MaxLocal: AxisName, Hidden: AxisName> PeerExchange<MaxLocal, Hidden> {
    /// Exchanges scaled FP8 prefixes on `pdma` overlapped with `work0`/`work1` + next-site weight
    /// preload, then fuses 4-peer add + `shared_out` + next-layer `ManifoldSite` in `FastSl32` DM.
    #[allow(clippy::too_many_arguments)]
    pub fn exchange_bridge<Layers: AxisName, Streams: AxisName>(
        &self,
        device: &mut Device,
        local_fp8: &GlobalRows<f8e4m3, MaxLocal, Hidden>,
        shared_out: &mut Bf16Rows<MaxLocal, Hidden, ChipMap<4>>,
        streams_in: &StreamsHbm<ChipMap<4>, MaxLocal, Streams, Hidden>,
        prev_cache: &ManifoldSiteCache<MaxLocal, ChipMap<4>>,
        next_weights: &SiteWeightsFast<Layers, Streams, Hidden, ChipMap<4>>,
        next_layer: usize,
        live_local: &Value<ChipMap<4>>,
        n_local: usize,
        inv_a2a_scale: f32,
        fp8_scale: f32,
        ex_fp8: &mut ExchangedFp8<MaxLocal, Hidden>,
        out_streams: &mut StreamsHbm<ChipMap<4>, MaxLocal, Streams, Hidden>,
        next_cache: &mut ManifoldSiteCache<MaxLocal, ChipMap<4>>,
        act_bf16: &mut Bf16Rows<MaxLocal, Hidden, ChipMap<4>>,
        act_fp8: &mut Fp8Rows<MaxLocal, Hidden, ChipMap<4>>,
        mut work0: impl FnMut(&mut Device, &mut Bf16Rows<MaxLocal, Hidden, ChipMap<4>>),
        mut work1: impl FnMut(&mut Device),
        on_before_sinkhorn: impl FnMut(&mut Device),
    ) {
        if n_local == 0 {
            return;
        }
        let src_f8 = unsafe {
            local_fp8
                .view()
                .reshape::<ChipMap<4>, m![{ O4 }, MaxLocal, Hidden]>()
        };
        let dst_f8 = unsafe {
            ex_fp8
                .view_mut()
                .reshape::<m![{ O4 }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>()
        };
        src_f8.to_hbm_prefix::<m![MaxLocal], _, _, _, _>(&mut device.pdma, dst_f8, n_local);

        let mut w_dm = FastW32Dm::<Streams, Hidden, ChipMap<4>>::new();
        work0(device, shared_out);
        work1(device);
        let site = ManifoldSite::<Layers, Streams, Hidden, MaxLocal, ChipMap<4>>::new();
        site.preload_hc(device, next_weights, next_layer, &mut w_dm);

        let ex_view: HbmTensor<f8e4m3, ChipMap<4>, m![ExPeers4, MaxLocal, Hidden]> = unsafe {
            ex_fp8
                .view()
                .reshape::<ChipMap<4>, m![ExPeers4, MaxLocal, Hidden]>()
                .alias()
        };
        site.bridge_exchange(
            device,
            w_dm,
            &ex_view,
            shared_out,
            streams_in,
            prev_cache,
            next_weights,
            next_layer,
            live_local,
            inv_a2a_scale,
            fp8_scale,
            out_streams,
            next_cache,
            act_bf16,
            act_fp8,
            on_before_sinkhorn,
        );
    }
}
