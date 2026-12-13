//! Preloaded cluster-sharded `1x` weight (`OutCl`) FP8 projections with last-wave preload hook.

use furiosa_opt_std::prelude::*;

use super::batched::{Bf16Rows, Fp8Rows};
use super::block_linear::{
    BlockFp8Scale, BlockFp8Weight, BlockLinear, ChunkCount, LowMcastSl, Row128, Sl, SlBlock,
};
use crate::tensor::scalar::Value;

pub(crate) type OutClWeightDm<In, Out, Chips> = DmTensor<
    f8e4m3,
    Chips,
    m![Out / (Out / 2)],
    Sl<In, Out>,
    m![Out % ({ Symbol<SlBlock<In, Out>> }) / 128, Out % 128, In % 128],
>;

pub(crate) type OutClScaleVrf<In, Out, Chips> = VrfTensor<
    f32,
    Chips,
    m![Out / (Out / 2)],
    Sl<In, Out>,
    m![Out % ({ Symbol<SlBlock<In, Out>> }) / 128, 1 # 8],
>;

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    BlockLinear<In, Out, MaxRows, Chips>
{
    pub fn preload_outcl_w<Layers: AxisName>(
        &self,
        device: &mut Device,
        weight: &BlockFp8Weight<Layers, In, Out, Chips>,
        layer: usize,
        w_dm: &mut OutClWeightDm<In, Out, Chips>,
    ) {
        const {
            assert!(ChunkCount::<In, Out>::SIZE == 2);
        }
        type Sb<I, O> = Symbol<SlBlock<I, O>>;
        unsafe {
            weight
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out / 128, In / 128, Out % 128, In % 128]>(
                    layer,
                )
                .reshape::<Chips, m![
                    Layers = 1 # Layers,
                    Out / (Out / 2),
                    Out % (Out / 2) / ({ Sb<In, Out> }),
                    Out % ({ Sb<In, Out> }) / 128,
                    In / 128,
                    Out % 128,
                    In % 128
                ]>()
        }
        .to_dm_view(&mut device.tdma, w_dm.view_mut());
    }

    pub fn load_outcl_scales<Layers: AxisName>(
        &self,
        device: &mut Device,
        w_scale: &BlockFp8Scale<Layers, In, Out, Chips>,
        layer: usize,
    ) -> OutClScaleVrf<In, Out, Chips> {
        const {
            assert!(ChunkCount::<In, Out>::SIZE == 2);
        }
        type Sb<I, O> = Symbol<SlBlock<I, O>>;
        type OutCl<O> = m![O / (O / 2)];
        type Wsdm<I, O, C> =
            DmTensor<f32, C, OutCl<O>, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, 1 # 8]>;
        let ws_dm: Wsdm<In, Out, Chips> = unsafe {
            w_scale
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out / 128, In / 128, 1 # 8]>(layer)
                .reshape::<Chips, m![
                    Layers = 1 # Layers,
                    Out / (Out / 2),
                    Out % (Out / 2) / ({ Sb<In, Out> }),
                    Out % ({ Sb<In, Out> }) / 128,
                    In / 128,
                    1 # 8
                ]>()
        }
        .to_dm(&mut device.tdma);
        let sw_vrf: OutClScaleVrf<In, Out, Chips> = device
            .sub
            .begin(ws_dm.view())
            .fetch::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
            .collect::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
            .to_vrf();
        drop(ws_dm);
        sw_vrf
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_preloaded_hook(
        &self,
        device: &mut Device,
        w_dm: OutClWeightDm<In, Out, Chips>,
        sw_vrf: OutClScaleVrf<In, Out, Chips>,
        x: &Fp8Rows<MaxRows, In, Chips>,
        inv_x_scale: f32,
        live: &Value<Chips>,
        out: &mut Bf16Rows<MaxRows, Out, Chips>,
        mut on_last_wave: impl FnMut(&mut Device, &Bf16Rows<MaxRows, Out, Chips>),
    ) {
        const {
            assert!(ChunkCount::<In, Out>::SIZE == 2);
        }
        type OutCl<O> = m![O / (O / 2)];
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Row128::SIZE - 1) / Row128::SIZE;
        if waves == 0 {
            drop(w_dm);
            drop(sw_vrf);
            return;
        }
        let x_w = unsafe { x.view().reshape::<Chips, m![MaxRows / 128, Row128, In]>() };
        if const { In::SIZE == 1024 } {
            type XLow<I, O, C> = DmTensor<
                f8e4m3,
                C,
                OutCl<O>,
                LowMcastSl<I, O>,
                m![Row128 / 64, Row128 % 8, I % 128],
            >;
            let (mut x_a, mut x_b) = (XLow::<In, Out, Chips>::new(), XLow::<In, Out, Chips>::new());
            let load_x = |dev: &mut Device, w: usize, xd: &mut XLow<In, Out, Chips>| {
                x_w.clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, In]>(w)
                    .to_dm_view(&mut dev.tdma, xd.view_mut());
            };
            load_x(device, 0, &mut x_a);
            for w in 0..waves {
                let cur = if w % 2 == 0 {
                    let t = Self::load_low_trf(device, x_a.view());
                    if w + 1 < waves {
                        load_x(device, w + 1, &mut x_b);
                    } else if w > 0 {
                        on_last_wave(device, out);
                    }
                    t
                } else {
                    let t = Self::load_low_trf(device, x_b.view());
                    if w + 1 < waves {
                        load_x(device, w + 1, &mut x_a);
                    } else {
                        on_last_wave(device, out);
                    }
                    t
                };
                let dst = unsafe {
                    out.view_mut().reshape::<Chips, m![MaxRows / 128, Row128, Out / (Out / 2), Out % (Out / 2)]>()
                }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Out / (Out / 2), Out % (Out / 2)]>(w);
                Self::contract_store_scaled(device, &w_dm, &sw_vrf, &cur, inv_x_scale, dst);
                drop(cur);
            }
            if waves == 1 {
                on_last_wave(device, out);
            }
        } else {
            type XDir<I, O, C> =
                DmTensor<f8e4m3, C, OutCl<O>, Sl<I, O>, m![Row128 / 64, Row128 % 64, I % 128]>;
            let (mut x_a, mut x_b) = (XDir::<In, Out, Chips>::new(), XDir::<In, Out, Chips>::new());
            let load_x = |dev: &mut Device, w: usize, xd: &mut XDir<In, Out, Chips>| {
                x_w.clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, In]>(w)
                    .to_dm_view(&mut dev.tdma, xd.view_mut());
            };
            load_x(device, 0, &mut x_a);
            for w in 0..waves {
                let cur = if w % 2 == 0 {
                    let t = Self::load_trf(device, x_a.view());
                    if w + 1 < waves {
                        load_x(device, w + 1, &mut x_b);
                    } else if w > 0 {
                        on_last_wave(device, out);
                    }
                    t
                } else {
                    let t = Self::load_trf(device, x_b.view());
                    if w + 1 < waves {
                        load_x(device, w + 1, &mut x_a);
                    } else {
                        on_last_wave(device, out);
                    }
                    t
                };
                let dst = unsafe {
                    out.view_mut().reshape::<Chips, m![MaxRows / 128, Row128, Out / (Out / 2), Out % (Out / 2)]>()
                }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Out / (Out / 2), Out % (Out / 2)]>(w);
                Self::contract_store_scaled(device, &w_dm, &sw_vrf, &cur, inv_x_scale, dst);
                drop(cur);
            }
            if waves == 1 {
                on_last_wave(device, out);
            }
        }
        drop(w_dm);
        drop(sw_vrf);
    }
}
