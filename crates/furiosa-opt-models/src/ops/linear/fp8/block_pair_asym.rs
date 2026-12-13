//! Shared-input asymmetric paired FP8 projection (`Out1 = 2 * Out2`, `WideCl` `256`-row waves)
//! reusing DM-resident activations across both projections with zero second HBM input read.

use furiosa_opt_std::prelude::*;

use super::batched::{Bf16Rows, Fp8Rows};
use super::block_linear::{
    BlkPerSl, BlockFp8Scale, BlockFp8Weight, BlockLinear, ChunkCount, Cl2, Row128, Sl, SlBlock,
    WideCl, WideRow,
};
use crate::tensor::scalar::Value;

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    BlockLinear<In, Out, MaxRows, Chips>
{
    #[allow(clippy::too_many_arguments)]
    pub fn forward_pair_half<Layers: AxisName, Out2: AxisName>(
        &self,
        device: &mut Device,
        w1: &BlockFp8Weight<Layers, In, Out, Chips>,
        ws1: &BlockFp8Scale<Layers, In, Out, Chips>,
        w2: &BlockFp8Weight<Layers, In, Out2, Chips>,
        ws2: &BlockFp8Scale<Layers, In, Out2, Chips>,
        layer: usize,
        x: &Fp8Rows<MaxRows, In, Chips>,
        inv_x_scale: f32,
        live: &Value<Chips>,
        out1: &mut Bf16Rows<MaxRows, Out, Chips>,
        out2: &mut Bf16Rows<MaxRows, Out2, Chips>,
    ) {
        const {
            assert!(In::SIZE >= 1024 && In::SIZE.is_multiple_of(1024));
            assert!(Out::SIZE == 2 * Out2::SIZE && Out2::SIZE.is_multiple_of(128));
            assert!((Out::SIZE / 128) * (In::SIZE / 128) == 256);
            assert!(ChunkCount::<In, Out>::SIZE == 1 && BlkPerSl::<In, Out>::SIZE == 1);
            assert!(ChunkCount::<In, Out2>::SIZE == 1 && BlkPerSl::<In, Out2>::SIZE == 1);
            assert!(MaxRows::SIZE >= WideRow::SIZE && MaxRows::SIZE.is_multiple_of(WideRow::SIZE));
        }
        type Sb<I, O> = Symbol<SlBlock<I, O>>;
        type Wdm<I, O, C> =
            DmTensor<f8e4m3, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, O % 128, I % 128]>;
        type Wsdm<I, O, C> =
            DmTensor<f32, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, 1 # 8]>;
        type SwVrf<I, O, C> =
            VrfTensor<f32, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, 1 # 8]>;
        type XDir<I, O, C> =
            DmTensor<f8e4m3, C, WideCl, Sl<I, O>, m![Row128 / 64, Row128 % 64, I % 128]>;

        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + WideRow::SIZE - 1) / WideRow::SIZE;
        if waves == 0 {
            return;
        }
        let ws1_dm: Wsdm<In, Out, Chips> = unsafe {
            ws1.view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out / 128, In / 128, 1 # 8]>(layer)
                .reshape::<Chips, m![
                    Layers = 1 # Layers,
                    Out / ({ Sb<In, Out> }),
                    Out % ({ Sb<In, Out> }) / 128,
                    In / 128,
                    1 # 8
                ]>()
        }
        .to_dm(&mut device.tdma);
        let sw1: SwVrf<In, Out, Chips> = device
            .sub
            .begin(ws1_dm.view())
            .fetch::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
            .collect::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
            .to_vrf();
        drop(ws1_dm);

        let ws2_dm: Wsdm<In, Out2, Chips> = unsafe {
            ws2.view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out2 / 128, In / 128, 1 # 8]>(layer)
                .reshape::<Chips, m![
                    Layers = 1 # Layers,
                    Out2 / ({ Sb<In, Out2> }),
                    Out2 % ({ Sb<In, Out2> }) / 128,
                    In / 128,
                    1 # 8
                ]>()
        }
        .to_dm(&mut device.tdma);
        let sw2: SwVrf<In, Out2, Chips> = device
            .sub
            .begin(ws2_dm.view())
            .fetch::<m![Out2 % ({ Sb<In, Out2> }) / 128], m![1 # 8]>()
            .collect::<m![Out2 % ({ Sb<In, Out2> }) / 128], m![1 # 8]>()
            .to_vrf();
        drop(ws2_dm);

        let x_w = unsafe {
            x.view()
                .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, In]>()
        };
        let (mut x_a, mut x_b) = (XDir::<In, Out, Chips>::new(), XDir::<In, Out, Chips>::new());
        let load_x = |dev: &mut Device, w: usize, xd: &mut XDir<In, Out, Chips>| {
            x_w.clone()
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, In]>(w)
                .to_dm_view(&mut dev.tdma, xd.view_mut());
        };
        load_x(device, 0, &mut x_a);
        let t0 = Self::load_trf(device, x_a.view());
        let w1_dm: Wdm<In, Out, Chips> = unsafe {
            w1.view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out / 128, In / 128, Out % 128, In % 128]>(layer)
                .reshape::<Chips, m![
                    Layers = 1 # Layers,
                    Out / ({ Sb<In, Out> }),
                    Out % ({ Sb<In, Out> }) / 128,
                    In / 128,
                    Out % 128,
                    In % 128
                ]>()
        }
        .to_dm(&mut device.tdma);
        let w2_dm: Wdm<In, Out2, Chips> = unsafe {
            w2.view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out2 / 128, In / 128, Out2 % 128, In % 128]>(layer)
                .reshape::<Chips, m![
                    Layers = 1 # Layers,
                    Out2 / ({ Sb<In, Out2> }),
                    Out2 % ({ Sb<In, Out2> }) / 128,
                    In / 128,
                    Out2 % 128,
                    In % 128
                ]>()
        }
        .to_dm(&mut device.tdma);
        if waves > 1 {
            load_x(device, 1, &mut x_b);
        }
        let dst1_0 = unsafe {
            out1.view_mut()
                .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
        }
        .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(0);
        Self::contract_store_scaled(device, &w1_dm, &sw1, &t0, inv_x_scale, dst1_0);
        drop(t0);
        let t0_2 = BlockLinear::<In, Out2, MaxRows, Chips>::load_trf::<
            WideCl,
            m![Row128 / 64, Row128 % 64, In % 128],
        >(device, unsafe { x_a.view().reshape() });
        let dst2_0 = unsafe {
            out2.view_mut()
                .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out2]>()
        }
        .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out2]>(0);
        BlockLinear::<In, Out2, MaxRows, Chips>::contract_store_scaled(
            device,
            &w2_dm,
            &sw2,
            &t0_2,
            inv_x_scale,
            dst2_0,
        );
        drop(t0_2);

        for w in 1..waves {
            let (t1, t2) = if w % 2 == 1 {
                let ta = Self::load_trf(device, x_b.view());
                if w + 1 < waves {
                    load_x(device, w + 1, &mut x_a);
                }
                let dst1 = unsafe {
                    out1.view_mut()
                        .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
                }
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(w);
                Self::contract_store_scaled(device, &w1_dm, &sw1, &ta, inv_x_scale, dst1);
                drop(ta);
                let tb = BlockLinear::<In, Out2, MaxRows, Chips>::load_trf::<
                    WideCl,
                    m![Row128 / 64, Row128 % 64, In % 128],
                >(device, unsafe { x_b.view().reshape() });
                ((), tb)
            } else {
                let ta = Self::load_trf(device, x_a.view());
                if w + 1 < waves {
                    load_x(device, w + 1, &mut x_b);
                }
                let dst1 = unsafe {
                    out1.view_mut()
                        .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
                }
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(w);
                Self::contract_store_scaled(device, &w1_dm, &sw1, &ta, inv_x_scale, dst1);
                drop(ta);
                let tb = BlockLinear::<In, Out2, MaxRows, Chips>::load_trf::<
                    WideCl,
                    m![Row128 / 64, Row128 % 64, In % 128],
                >(device, unsafe { x_a.view().reshape() });
                ((), tb)
            };
            let _ = t1;
            let dst2 = unsafe {
                out2.view_mut()
                    .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out2]>()
            }
            .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out2]>(w);
            BlockLinear::<In, Out2, MaxRows, Chips>::contract_store_scaled(
                device,
                &w2_dm,
                &sw2,
                &t2,
                inv_x_scale,
                dst2,
            );
            drop(t2);
        }
        drop(w1_dm);
        drop(w2_dm);
        drop(sw1);
        drop(sw2);
    }
}
