//! Shared-input paired FP8 projection (`w1` + `w3`) for [`BlockLinear`].

use furiosa_opt_std::prelude::*;

use super::batched::{Bf16Rows, Fp8Rows};
use super::block_linear::{
    BlockFp8Scale, BlockFp8Weight, BlockLinear, BlockScales, ChunkCount, ChunkOut, Cl2, LowMcastSl,
    Row128, Sl, SlBlock, WideCl, WideRow,
};
use crate::tensor::scalar::Value;

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    BlockLinear<In, Out, MaxRows, Chips>
{
    /// Loads one `Row128`-per-cluster DM activation `(xd, sxd)` directly into local `(x_trf, sx_vrf)`.
    pub(super) fn load_rf<Cluster: M, Ex: M, Es: M>(
        dev: &mut Device,
        xd: DmTensorView<'_, f8e4m3, Chips, Cluster, Sl<In, Out>, Ex>,
        sxd: DmTensorView<'_, f32, Chips, Cluster, Sl<In, Out>, Es>,
    ) -> (
        TrfTensor<
            f8e4m3,
            Chips,
            Cluster,
            Sl<In, Out>,
            m![Row128 % 8],
            m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
        >,
        VrfTensor<f32, Chips, Cluster, Sl<In, Out>, m![Row128 / 64, Row128 % 64 / 8, Row128 % 8]>,
    ) {
        let x_trf: TrfTensor<
            f8e4m3,
            Chips,
            Cluster,
            Sl<In, Out>,
            m![Row128 % 8],
            m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
        > = dev
            .sub
            .begin(xd)
            .fetch::<m![
                Row128 % 8,
                In % 128 / 64,
                Row128 / 64,
                Row128 % 64 / 8,
                In % 64 / 32
            ], m![In % 32]>()
            .collect::<m![
                Row128 % 8,
                In % 128 / 64,
                Row128 / 64,
                Row128 % 64 / 8,
                In % 64 / 32
            ], m![In % 32]>()
            .to_trf();
        let sx_vrf: VrfTensor<
            f32,
            Chips,
            Cluster,
            Sl<In, Out>,
            m![Row128 / 64, Row128 % 64 / 8, Row128 % 8],
        > = dev
            .sub
            .begin(sxd)
            .fetch::<m![Row128 / 64, Row128 % 64 / 8], m![Row128 % 8]>()
            .collect::<m![Row128 / 64, Row128 % 64 / 8], m![Row128 % 8]>()
            .to_vrf();
        (x_trf, sx_vrf)
    }

    /// Broadcasts `4x`-per-cluster `In == 1024` activation via PE-local `Broadcast1(8, 8)`.
    pub(super) fn load_low_rf<Cluster: M>(
        dev: &mut Device,
        xd: DmTensorView<
            '_,
            f8e4m3,
            Chips,
            Cluster,
            LowMcastSl<In, Out>,
            m![Row128 / 64, Row128 % 8, In % 128],
        >,
        sxd: DmTensorView<
            '_,
            f32,
            Chips,
            Cluster,
            LowMcastSl<In, Out>,
            m![Row128 / 64, Row128 % 8],
        >,
    ) -> (
        TrfTensor<
            f8e4m3,
            Chips,
            Cluster,
            Sl<In, Out>,
            m![Row128 % 8],
            m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
        >,
        VrfTensor<f32, Chips, Cluster, Sl<In, Out>, m![Row128 / 64, Row128 % 64 / 8, Row128 % 8]>,
    ) {
        let x_trf: TrfTensor<
            f8e4m3,
            Chips,
            Cluster,
            Sl<In, Out>,
            m![Row128 % 8],
            m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
        > = dev
            .sub
            .begin(xd)
            .fetch::<m![Row128 % 8, In % 128 / 64, Row128 / 64], m![In % 64]>()
            .switch::<Sl<In, Out>, m![Row128 % 8, In % 128 / 64, Row128 / 64, Row128 % 64 / 8]>(
                SwitchConfig::Broadcast1 {
                    slice1: 8,
                    slice0: 8,
                },
            )
            .collect::<m![
                Row128 % 8,
                In % 128 / 64,
                Row128 / 64,
                Row128 % 64 / 8,
                In % 64 / 32
            ], m![In % 32]>()
            .to_trf();
        let sx_vrf: VrfTensor<
            f32,
            Chips,
            Cluster,
            Sl<In, Out>,
            m![Row128 / 64, Row128 % 64 / 8, Row128 % 8],
        > = dev
            .sub
            .begin(sxd)
            .fetch::<m![Row128 / 64], m![Row128 % 8]>()
            .switch::<Sl<In, Out>, m![Row128 / 64, Row128 % 64 / 8]>(SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 8,
            })
            .collect::<m![Row128 / 64, Row128 % 64 / 8], m![Row128 % 8]>()
            .to_vrf();
        (x_trf, sx_vrf)
    }
    /// Runs two single-chunk projections (`w1`, `w3`) sharing one `(x, x_scale)` load and RF fill.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_pair<Layers: AxisName>(
        &self,
        device: &mut Device,
        w1: &BlockFp8Weight<Layers, In, Out, Chips>,
        ws1: &BlockFp8Scale<Layers, In, Out, Chips>,
        w2: &BlockFp8Weight<Layers, In, Out, Chips>,
        ws2: &BlockFp8Scale<Layers, In, Out, Chips>,
        layer: usize,
        x: &Fp8Rows<MaxRows, In, Chips>,
        x_scale: &BlockScales<MaxRows, In, Chips>,
        live: &Value<Chips>,
        out1: &mut Bf16Rows<MaxRows, Out, Chips>,
        out2: &mut Bf16Rows<MaxRows, Out, Chips>,
    ) {
        const {
            assert!(In::SIZE >= 2048 && In::SIZE <= 8192 && In::SIZE.is_multiple_of(1024));
            assert!(ChunkCount::<In, Out>::SIZE == 1);
            assert!(MaxRows::SIZE >= WideRow::SIZE && MaxRows::SIZE.is_multiple_of(WideRow::SIZE));
        }
        type ChOut<I, O> = Symbol<ChunkOut<I, O>>;
        type Sb<I, O> = Symbol<SlBlock<I, O>>;
        type Wdm<I, O, C> =
            DmTensor<f8e4m3, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, O % 128, I % 128]>;
        type Wsdm<I, O, C> =
            DmTensor<f32, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, 1 # 8]>;
        type XDir<I, O, C> =
            DmTensor<f8e4m3, C, WideCl, Sl<I, O>, m![Row128 / 64, Row128 % 64, I % 128]>;
        type SxDir<I, O, C> = DmTensor<f32, C, WideCl, Sl<I, O>, m![Row128 / 64, Row128 % 64]>;

        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + WideRow::SIZE - 1) / WideRow::SIZE;
        if waves == 0 {
            return;
        }
        let load_pair_w = |dev: &mut Device,
                           w: &BlockFp8Weight<Layers, In, Out, Chips>,
                           ws: &BlockFp8Scale<Layers, In, Out, Chips>| {
            let wd: Wdm<In, Out, Chips> = unsafe {
                w.view()
                    .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out / 128, In / 128, Out % 128, In % 128]>(layer)
                    .reshape::<Chips, m![Out % ({ ChOut<In, Out> }) / ({ Sb<In, Out> }), Out % ({ Sb<In, Out> }) / 128, In / 128, Out % 128, In % 128]>()
            }
            .to_dm(&mut dev.tdma);
            let wsd: Wsdm<In, Out, Chips> = unsafe {
                ws.view()
                    .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out / 128, In / 128, 1 # 8]>(layer)
                    .reshape::<Chips, m![Out % ({ ChOut<In, Out> }) / ({ Sb<In, Out> }), Out % ({ Sb<In, Out> }) / 128, In / 128, 1 # 8]>()
            }
            .to_dm(&mut dev.tdma);
            let sw = dev
                .sub
                .begin(wsd.view())
                .fetch::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
                .collect::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
                .to_vrf();
            drop(wsd);
            (wd, sw)
        };
        let (w1_dm, sw1) = load_pair_w(device, w1, ws1);
        let (w2_dm, sw2) = load_pair_w(device, w2, ws2);
        let x_w = unsafe {
            x.view()
                .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, In]>()
        };
        let sx_w = unsafe {
            x_scale
                .view()
                .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, In / 128, Row128 % 64]>()
        };
        let (mut x_a, mut x_b) = (XDir::<In, Out, Chips>::new(), XDir::<In, Out, Chips>::new());
        let (mut sx_a, mut sx_b) = (
            SxDir::<In, Out, Chips>::new(),
            SxDir::<In, Out, Chips>::new(),
        );
        let load_x = |dev: &mut Device,
                      w: usize,
                      xd: &mut XDir<In, Out, Chips>,
                      sxd: &mut SxDir<In, Out, Chips>| {
            x_w.clone()
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, In]>(w)
                .to_dm_view(&mut dev.tdma, xd.view_mut());
            sx_w.clone()
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), Row128 / 64, Cl2, In / 128, Row128 % 64]>(w)
                .to_dm_view(&mut dev.tdma, sxd.view_mut());
        };
        let run_w = |dev: &mut Device,
                     w: usize,
                     xd: &XDir<In, Out, Chips>,
                     sxd: &SxDir<In, Out, Chips>,
                     o1: &mut Bf16Rows<MaxRows, Out, Chips>,
                     o2: &mut Bf16Rows<MaxRows, Out, Chips>| {
            let (x_trf, sx_vrf) = Self::load_rf(dev, xd.view(), sxd.view());
            let d1 = unsafe {
                o1.view_mut()
                    .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
            }
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(w);
            Self::contract_store(dev, &w1_dm, &sw1, &x_trf, &sx_vrf, d1);
            let d2 = unsafe {
                o2.view_mut()
                    .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
            }
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(w);
            Self::contract_store(dev, &w2_dm, &sw2, &x_trf, &sx_vrf, d2);
            drop(x_trf);
            drop(sx_vrf);
        };
        load_x(device, 0, &mut x_a, &mut sx_a);
        for pair in 0..(waves / 2) {
            let (w0, w1_i) = (pair * 2, pair * 2 + 1);
            load_x(device, w1_i, &mut x_b, &mut sx_b);
            run_w(device, w0, &x_a, &sx_a, out1, out2);
            if w1_i + 1 < waves {
                load_x(device, w1_i + 1, &mut x_a, &mut sx_a);
            }
            run_w(device, w1_i, &x_b, &sx_b, out1, out2);
        }
        if waves % 2 == 1 {
            run_w(device, waves - 1, &x_a, &sx_a, out1, out2);
        }
        drop(w1_dm);
        drop(w2_dm);
        drop(sw1);
        drop(sw2);
    }
}
