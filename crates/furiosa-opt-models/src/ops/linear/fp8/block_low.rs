//! Cluster-sharded `1x` weight (`OutCl`) and single-chunk `WideCl` FP8 projections with scalar
//! activation scale (`0` `sx` DMA/VRF) and `load_x(0) -> load_trf(0) -> load_w` HoL avoidance.

use furiosa_opt_std::prelude::*;

use super::batched::{Bf16Rows, Fp8Rows};
use super::block_linear::{
    BlockLinear, ChunkCount, ChunkOut, Cl2, LowMcastSl, Row128, Sl, SlBlock, WideCl, WideRow,
};
use crate::tensor::scalar::Value;

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    BlockLinear<In, Out, MaxRows, Chips>
{
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunks_scaled(
        &self,
        device: &mut Device,
        weight: HbmTensorView<'_, f8e4m3, Chips, m![Out / 128, In / 128, Out % 128, In % 128]>,
        w_scale: HbmTensorView<'_, f32, Chips, m![Out / 128, In / 128, 1 # 8]>,
        x: &Fp8Rows<MaxRows, In, Chips>,
        inv_x_scale: f32,
        live: &Value<Chips>,
        out: &mut Bf16Rows<MaxRows, Out, Chips>,
    ) {
        type ChOut<I, O> = Symbol<ChunkOut<I, O>>;
        type Sb<I, O> = Symbol<SlBlock<I, O>>;
        type OutCl<O> = m![O / (O / 2)];

        let n_rows = live.extent::<m![MaxRows]>();
        if n_rows == 0 {
            return;
        }
        if const { ChunkCount::<In, Out>::SIZE == 2 } {
            type Wdm<I, O, C> = DmTensor<
                f8e4m3,
                C,
                OutCl<O>,
                Sl<I, O>,
                m![O % ({ Sb<I, O> }) / 128, O % 128, I % 128],
            >;
            type Wsdm<I, O, C> =
                DmTensor<f32, C, OutCl<O>, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, 1 # 8]>;
            type SwVrf<I, O, C> =
                VrfTensor<f32, C, OutCl<O>, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, 1 # 8]>;
            let waves = (n_rows + Row128::SIZE - 1) / Row128::SIZE;
            let ws_dm: Wsdm<In, Out, Chips> = unsafe {
                w_scale.reshape::<Chips, m![
                    Out / (Out / 2),
                    Out % (Out / 2) / ({ Sb<In, Out> }),
                    Out % ({ Sb<In, Out> }) / 128,
                    In / 128,
                    1 # 8
                ]>()
            }
            .to_dm(&mut device.tdma);
            let sw_vrf: SwVrf<In, Out, Chips> = device
                .sub
                .begin(ws_dm.view())
                .fetch::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
                .collect::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
                .to_vrf();
            drop(ws_dm);
            let x_w = unsafe { x.view().reshape::<Chips, m![MaxRows / 128, Row128, In]>() };
            let load_w_dm = |dev: &mut Device| -> Wdm<In, Out, Chips> {
                unsafe {
                    weight.reshape::<Chips, m![
                        Out / (Out / 2),
                        Out % (Out / 2) / ({ Sb<In, Out> }),
                        Out % ({ Sb<In, Out> }) / 128,
                        In / 128,
                        Out % 128,
                        In % 128
                    ]>()
                }
                .to_dm(&mut dev.tdma)
            };
            if const { In::SIZE == 1024 } {
                type XLow<I, O, C> = DmTensor<
                    f8e4m3,
                    C,
                    OutCl<O>,
                    LowMcastSl<I, O>,
                    m![Row128 / 64, Row128 % 8, I % 128],
                >;
                let (mut x_a, mut x_b) =
                    (XLow::<In, Out, Chips>::new(), XLow::<In, Out, Chips>::new());
                let load_x = |dev: &mut Device, w: usize, xd: &mut XLow<In, Out, Chips>| {
                    x_w.clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, In]>(w)
                        .to_dm_view(&mut dev.tdma, xd.view_mut());
                };
                load_x(device, 0, &mut x_a);
                let t0 = Self::load_low_trf(device, x_a.view());
                let w_dm = load_w_dm(device);
                if waves > 1 {
                    load_x(device, 1, &mut x_b);
                }
                let dst0 = unsafe {
                    out.view_mut().reshape::<Chips, m![MaxRows / 128, Row128, Out / (Out / 2), Out % (Out / 2)]>()
                }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Out / (Out / 2), Out % (Out / 2)]>(0);
                Self::contract_store_scaled(device, &w_dm, &sw_vrf, &t0, inv_x_scale, dst0);
                drop(t0);
                for w in 1..waves {
                    let cur = if w % 2 == 1 {
                        if w + 1 < waves {
                            load_x(device, w + 1, &mut x_a);
                        }
                        Self::load_low_trf(device, x_b.view())
                    } else {
                        if w + 1 < waves {
                            load_x(device, w + 1, &mut x_b);
                        }
                        Self::load_low_trf(device, x_a.view())
                    };
                    let dst = unsafe {
                        out.view_mut().reshape::<Chips, m![MaxRows / 128, Row128, Out / (Out / 2), Out % (Out / 2)]>()
                    }
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Out / (Out / 2), Out % (Out / 2)]>(w);
                    Self::contract_store_scaled(device, &w_dm, &sw_vrf, &cur, inv_x_scale, dst);
                    drop(cur);
                }
                drop(w_dm);
            } else {
                type XDir<I, O, C> =
                    DmTensor<f8e4m3, C, OutCl<O>, Sl<I, O>, m![Row128 / 64, Row128 % 64, I % 128]>;
                let (mut x_a, mut x_b) =
                    (XDir::<In, Out, Chips>::new(), XDir::<In, Out, Chips>::new());
                let load_x = |dev: &mut Device, w: usize, xd: &mut XDir<In, Out, Chips>| {
                    x_w.clone()
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, In]>(w)
                        .to_dm_view(&mut dev.tdma, xd.view_mut());
                };
                load_x(device, 0, &mut x_a);
                let t0 = Self::load_trf(device, x_a.view());
                let w_dm = load_w_dm(device);
                if waves > 1 {
                    load_x(device, 1, &mut x_b);
                }
                let dst0 = unsafe {
                    out.view_mut().reshape::<Chips, m![MaxRows / 128, Row128, Out / (Out / 2), Out % (Out / 2)]>()
                }
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Out / (Out / 2), Out % (Out / 2)]>(0);
                Self::contract_store_scaled(device, &w_dm, &sw_vrf, &t0, inv_x_scale, dst0);
                drop(t0);
                for w in 1..waves {
                    let cur = if w % 2 == 1 {
                        if w + 1 < waves {
                            load_x(device, w + 1, &mut x_a);
                        }
                        Self::load_trf(device, x_b.view())
                    } else {
                        if w + 1 < waves {
                            load_x(device, w + 1, &mut x_b);
                        }
                        Self::load_trf(device, x_a.view())
                    };
                    let dst = unsafe {
                        out.view_mut().reshape::<Chips, m![MaxRows / 128, Row128, Out / (Out / 2), Out % (Out / 2)]>()
                    }
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Out / (Out / 2), Out % (Out / 2)]>(w);
                    Self::contract_store_scaled(device, &w_dm, &sw_vrf, &cur, inv_x_scale, dst);
                    drop(cur);
                }
                drop(w_dm);
            }
            drop(sw_vrf);
            return;
        }

        type ChCnt<I, O> = Symbol<ChunkCount<I, O>>;
        type Wdm<I, O, C> =
            DmTensor<f8e4m3, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, O % 128, I % 128]>;
        type Wsdm<I, O, C> =
            DmTensor<f32, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, 1 # 8]>;
        type SwVrf<I, O, C> =
            VrfTensor<f32, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, 1 # 8]>;
        let waves = (n_rows + WideRow::SIZE - 1) / WideRow::SIZE;
        let ws_dm: Wsdm<In, Out, Chips> = unsafe {
            w_scale.reshape::<Chips, m![
                { ChCnt<In, Out> },
                Out % ({ ChOut<In, Out> }) / ({ Sb<In, Out> }),
                Out % ({ Sb<In, Out> }) / 128,
                In / 128,
                1 # 8
            ]>()
        }
        .tile::<m![{ ChCnt<In, Out> }], 1, m![
            { ChCnt<In, Out> } = 1 # ({ ChCnt<In, Out> }),
            Out % ({ ChOut<In, Out> }) / ({ Sb<In, Out> }),
            Out % ({ Sb<In, Out> }) / 128,
            In / 128,
            1 # 8
        ]>(0)
        .to_dm(&mut device.tdma);
        let sw_vrf: SwVrf<In, Out, Chips> = device
            .sub
            .begin(ws_dm.view())
            .fetch::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
            .collect::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
            .to_vrf();
        drop(ws_dm);
        let x_w = unsafe {
            x.view()
                .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, In]>()
        };
        let load_w_dm = |dev: &mut Device| -> Wdm<In, Out, Chips> {
            unsafe {
                weight.reshape::<Chips, m![
                    { ChCnt<In, Out> },
                    Out % ({ ChOut<In, Out> }) / ({ Sb<In, Out> }),
                    Out % ({ Sb<In, Out> }) / 128,
                    In / 128,
                    Out % 128,
                    In % 128
                ]>()
            }
            .tile::<m![{ ChCnt<In, Out> }], 1, m![
                { ChCnt<In, Out> } = 1 # ({ ChCnt<In, Out> }),
                Out % ({ ChOut<In, Out> }) / ({ Sb<In, Out> }),
                Out % ({ Sb<In, Out> }) / 128,
                In / 128,
                Out % 128,
                In % 128
            ]>(0)
            .to_dm(&mut dev.tdma)
        };
        if const { In::SIZE == 1024 } {
            type XLow<I, O, C> =
                DmTensor<f8e4m3, C, WideCl, LowMcastSl<I, O>, m![Row128 / 64, Row128 % 8, I % 128]>;
            let (mut x_a, mut x_b) = (XLow::<In, Out, Chips>::new(), XLow::<In, Out, Chips>::new());
            let load_x = |dev: &mut Device, w: usize, xd: &mut XLow<In, Out, Chips>| {
                x_w.clone()
                    .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, In]>(w)
                    .to_dm_view(&mut dev.tdma, xd.view_mut());
            };
            load_x(device, 0, &mut x_a);
            let t0 = Self::load_low_trf(device, x_a.view());
            let w_dm = load_w_dm(device);
            if waves > 1 {
                load_x(device, 1, &mut x_b);
            }
            let dst0 = unsafe {
                out.view_mut().reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
            }
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(0);
            Self::contract_store_scaled(device, &w_dm, &sw_vrf, &t0, inv_x_scale, dst0);
            drop(t0);
            for w in 1..waves {
                let cur = if w % 2 == 1 {
                    if w + 1 < waves {
                        load_x(device, w + 1, &mut x_a);
                    }
                    Self::load_low_trf(device, x_b.view())
                } else {
                    if w + 1 < waves {
                        load_x(device, w + 1, &mut x_b);
                    }
                    Self::load_low_trf(device, x_a.view())
                };
                let dst = unsafe {
                    out.view_mut().reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
                }
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(w);
                Self::contract_store_scaled(device, &w_dm, &sw_vrf, &cur, inv_x_scale, dst);
                drop(cur);
            }
            drop(w_dm);
        } else {
            type XDir<I, O, C> =
                DmTensor<f8e4m3, C, WideCl, Sl<I, O>, m![Row128 / 64, Row128 % 64, I % 128]>;
            let (mut x_a, mut x_b) = (XDir::<In, Out, Chips>::new(), XDir::<In, Out, Chips>::new());
            let load_x = |dev: &mut Device, w: usize, xd: &mut XDir<In, Out, Chips>| {
                x_w.clone()
                    .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, In]>(w)
                    .to_dm_view(&mut dev.tdma, xd.view_mut());
            };
            load_x(device, 0, &mut x_a);
            let t0 = Self::load_trf(device, x_a.view());
            let w_dm = load_w_dm(device);
            if waves > 1 {
                load_x(device, 1, &mut x_b);
            }
            let dst0 = unsafe {
                out.view_mut().reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
            }
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(0);
            Self::contract_store_scaled(device, &w_dm, &sw_vrf, &t0, inv_x_scale, dst0);
            drop(t0);
            for w in 1..waves {
                let cur = if w % 2 == 1 {
                    if w + 1 < waves {
                        load_x(device, w + 1, &mut x_a);
                    }
                    Self::load_trf(device, x_b.view())
                } else {
                    if w + 1 < waves {
                        load_x(device, w + 1, &mut x_b);
                    }
                    Self::load_trf(device, x_a.view())
                };
                let dst = unsafe {
                    out.view_mut().reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
                }
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(w);
                Self::contract_store_scaled(device, &w_dm, &sw_vrf, &cur, inv_x_scale, dst);
                drop(cur);
            }
            drop(w_dm);
        }
        drop(sw_vrf);
    }
}
