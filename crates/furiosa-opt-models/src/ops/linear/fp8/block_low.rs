//! Cluster-sharded `1x` weight (`OutCl`), single-chunk `WideCl`, and shared-input `forward_pair`.

use furiosa_opt_std::prelude::*;

use super::batched::{Bf16Rows, Fp8Rows};
use super::block_linear::{
    BlockLinear, BlockScales, ChunkCount, ChunkOut, Cl2, LowMcastSl, Row128, Sl, SlBlock, WideCl,
    WideRow,
};
use crate::tensor::scalar::Value;

fn run_waves<A, B, Out>(
    dev: &mut Device,
    waves: usize,
    a: &mut (A, B),
    b: &mut (A, B),
    out: &mut Out,
    mut load: impl FnMut(&mut Device, usize, &mut (A, B)),
    mut run: impl FnMut(&mut Device, usize, &(A, B), &mut Out),
) {
    load(dev, 0, a);
    for pair in 0..(waves / 2) {
        let (w0, w1) = (pair * 2, pair * 2 + 1);
        load(dev, w1, b);
        run(dev, w0, a, out);
        if w1 + 1 < waves {
            load(dev, w1 + 1, a);
        }
        run(dev, w1, b, out);
    }
    if waves % 2 == 1 {
        run(dev, waves - 1, a, out);
    }
}

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    BlockLinear<In, Out, MaxRows, Chips>
{
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_chunks(
        &self,
        device: &mut Device,
        weight: HbmTensorView<'_, f8e4m3, Chips, m![Out / 128, In / 128, Out % 128, In % 128]>,
        w_scale: HbmTensorView<'_, f32, Chips, m![Out / 128, In / 128, 1 # 8]>,
        x: &Fp8Rows<MaxRows, In, Chips>,
        x_scale: &BlockScales<MaxRows, In, Chips>,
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
            let w_dm: Wdm<In, Out, Chips> = unsafe {
                weight.reshape::<Chips, m![
                    Out / (Out / 2),
                    Out % (Out / 2) / ({ Sb<In, Out> }),
                    Out % ({ Sb<In, Out> }) / 128,
                    In / 128,
                    Out % 128,
                    In % 128
                ]>()
            }
            .to_dm(&mut device.tdma);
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
            if const { In::SIZE == 1024 } {
                type XLow<I, O, C> = DmTensor<
                    f8e4m3,
                    C,
                    OutCl<O>,
                    LowMcastSl<I, O>,
                    m![Row128 / 64, Row128 % 8, I % 128],
                >;
                type SxLow<I, O, C> =
                    DmTensor<f32, C, OutCl<O>, LowMcastSl<I, O>, m![Row128 / 64, Row128 % 8]>;
                let sx_low = unsafe {
                    x_scale.view().reshape::<Chips, m![
                        MaxRows / 128,
                        Row128 / 64,
                        In / 128,
                        Row128 % 64 / 8,
                        Row128 % 8
                    ]>()
                };
                let mut a = (
                    XLow::<In, Out, Chips>::new(),
                    SxLow::<In, Out, Chips>::new(),
                );
                let mut b = (
                    XLow::<In, Out, Chips>::new(),
                    SxLow::<In, Out, Chips>::new(),
                );
                run_waves(
                    device,
                    waves,
                    &mut a,
                    &mut b,
                    out,
                    |dev, w, (xd, sxd)| {
                        x_w.clone()
                            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, In]>(w)
                            .to_dm_view(&mut dev.tdma, xd.view_mut());
                        sx_low.clone()
                            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128 / 64, In / 128, Row128 % 64 / 8, Row128 % 8]>(w)
                            .to_dm_view(&mut dev.tdma, sxd.view_mut());
                    },
                    |dev, w, (xd, sxd), out| {
                        let (x_trf, sx_vrf) = Self::load_low_rf(dev, xd.view(), sxd.view());
                        let dst = unsafe {
                            out.view_mut().reshape::<Chips, m![MaxRows / 128, Row128, Out / (Out / 2), Out % (Out / 2)]>()
                        }
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Out / (Out / 2), Out % (Out / 2)]>(w);
                        Self::contract_store(dev, &w_dm, &sw_vrf, &x_trf, &sx_vrf, dst);
                        drop(x_trf);
                        drop(sx_vrf);
                    },
                );
            } else {
                type XDir<I, O, C> =
                    DmTensor<f8e4m3, C, OutCl<O>, Sl<I, O>, m![Row128 / 64, Row128 % 64, I % 128]>;
                type SxDir<I, O, C> =
                    DmTensor<f32, C, OutCl<O>, Sl<I, O>, m![Row128 / 64, Row128 % 64]>;
                let sx_w = unsafe {
                    x_scale
                        .view()
                        .reshape::<Chips, m![MaxRows / 128, Row128 / 64, In / 128, Row128 % 64]>()
                };
                let mut a = (
                    XDir::<In, Out, Chips>::new(),
                    SxDir::<In, Out, Chips>::new(),
                );
                let mut b = (
                    XDir::<In, Out, Chips>::new(),
                    SxDir::<In, Out, Chips>::new(),
                );
                run_waves(
                    device,
                    waves,
                    &mut a,
                    &mut b,
                    out,
                    |dev, w, (xd, sxd)| {
                        x_w.clone()
                            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, In]>(w)
                            .to_dm_view(&mut dev.tdma, xd.view_mut());
                        sx_w.clone()
                            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128 / 64, In / 128, Row128 % 64]>(w)
                            .to_dm_view(&mut dev.tdma, sxd.view_mut());
                    },
                    |dev, w, (xd, sxd), out| {
                        let (x_trf, sx_vrf) = Self::load_rf(dev, xd.view(), sxd.view());
                        let dst = unsafe {
                            out.view_mut().reshape::<Chips, m![MaxRows / 128, Row128, Out / (Out / 2), Out % (Out / 2)]>()
                        }
                        .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Out / (Out / 2), Out % (Out / 2)]>(w);
                        Self::contract_store(dev, &w_dm, &sw_vrf, &x_trf, &sx_vrf, dst);
                        drop(x_trf);
                        drop(sx_vrf);
                    },
                );
            }
            drop(w_dm);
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
        let w_dm: Wdm<In, Out, Chips> = unsafe {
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
        .to_dm(&mut device.tdma);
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
        if const { In::SIZE == 1024 } {
            type XLow<I, O, C> =
                DmTensor<f8e4m3, C, WideCl, LowMcastSl<I, O>, m![Row128 / 64, Row128 % 8, I % 128]>;
            type SxLow<I, O, C> =
                DmTensor<f32, C, WideCl, LowMcastSl<I, O>, m![Row128 / 64, Row128 % 8]>;
            let sx_low = unsafe {
                x_scale.view().reshape::<Chips, m![
                    MaxRows / 256,
                    Row128 / 64,
                    Cl2,
                    In / 128,
                    Row128 % 64 / 8,
                    Row128 % 8
                ]>()
            };
            let mut a = (
                XLow::<In, Out, Chips>::new(),
                SxLow::<In, Out, Chips>::new(),
            );
            let mut b = (
                XLow::<In, Out, Chips>::new(),
                SxLow::<In, Out, Chips>::new(),
            );
            run_waves(
                device,
                waves,
                &mut a,
                &mut b,
                out,
                |dev, w, (xd, sxd)| {
                    x_w.clone()
                        .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, In]>(w)
                        .to_dm_view(&mut dev.tdma, xd.view_mut());
                    sx_low.clone()
                        .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), Row128 / 64, Cl2, In / 128, Row128 % 64 / 8, Row128 % 8]>(w)
                        .to_dm_view(&mut dev.tdma, sxd.view_mut());
                },
                |dev, w, (xd, sxd), out| {
                    let (x_trf, sx_vrf) = Self::load_low_rf(dev, xd.view(), sxd.view());
                    let dst = unsafe {
                        out.view_mut().reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
                    }
                    .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(w);
                    Self::contract_store(dev, &w_dm, &sw_vrf, &x_trf, &sx_vrf, dst);
                    drop(x_trf);
                    drop(sx_vrf);
                },
            );
        } else {
            type XDir<I, O, C> =
                DmTensor<f8e4m3, C, WideCl, Sl<I, O>, m![Row128 / 64, Row128 % 64, I % 128]>;
            type SxDir<I, O, C> = DmTensor<f32, C, WideCl, Sl<I, O>, m![Row128 / 64, Row128 % 64]>;
            let sx_w = unsafe {
                x_scale
                    .view()
                    .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, In / 128, Row128 % 64]>()
            };
            let mut a = (
                XDir::<In, Out, Chips>::new(),
                SxDir::<In, Out, Chips>::new(),
            );
            let mut b = (
                XDir::<In, Out, Chips>::new(),
                SxDir::<In, Out, Chips>::new(),
            );
            run_waves(
                device,
                waves,
                &mut a,
                &mut b,
                out,
                |dev, w, (xd, sxd)| {
                    x_w.clone()
                        .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, In]>(w)
                        .to_dm_view(&mut dev.tdma, xd.view_mut());
                    sx_w.clone()
                        .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), Row128 / 64, Cl2, In / 128, Row128 % 64]>(w)
                        .to_dm_view(&mut dev.tdma, sxd.view_mut());
                },
                |dev, w, (xd, sxd), out| {
                    let (x_trf, sx_vrf) = Self::load_rf(dev, xd.view(), sxd.view());
                    let dst = unsafe {
                        out.view_mut().reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
                    }
                    .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(w);
                    Self::contract_store(dev, &w_dm, &sw_vrf, &x_trf, &sx_vrf, dst);
                    drop(x_trf);
                    drop(sx_vrf);
                },
            );
        }
        drop(w_dm);
        drop(sw_vrf);
    }
}
