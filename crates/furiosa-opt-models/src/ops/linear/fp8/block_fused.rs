//! Weight-stationary 4-groups-per-cluster grouped FP8 projection (`Cl = Groups % 2`,
//! `Sl = [Groups/2, Out/512, In/128]`): single-pass `In/128` K-reduce directly into `256-B`
//! contiguous FP8 HBM bursts (`0` DM->DM permutes, `0` Sub switches, `4` waves total).

use furiosa_opt_std::prelude::*;

use super::block_linear::{
    BlkPerSl, BlockLinear, ChunkCount, GroupedFp8Scale, GroupedFp8Weight, Row128,
};
use crate::tensor::scalar::Value;

pub(crate) type GroupedWdm<In, Out, Groups, Chips> = DmTensor<
    f8e4m3,
    Chips,
    m![Groups % 2],
    m![Groups / 2, Out / 512, In / 128],
    m![Out % 512 / 128, Out % 128, In % 128],
>;

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    BlockLinear<In, Out, MaxRows, Chips>
{
    pub fn preload_grouped<Layers: AxisName, Groups: AxisName>(
        &self,
        device: &mut Device,
        weight: &GroupedFp8Weight<Layers, Groups, In, Out, Chips>,
        layer: usize,
        w_dm: &mut GroupedWdm<In, Out, Groups, Chips>,
    ) {
        const {
            assert!(In::SIZE >= 128 && In::SIZE.is_multiple_of(128));
            assert!(Out::SIZE >= 512 && Out::SIZE.is_multiple_of(512));
            assert!(Groups::SIZE >= 2 && Groups::SIZE.is_multiple_of(2));
            assert!((Groups::SIZE / 2) * (Out::SIZE / 512) * (In::SIZE / 128) == 256);
        }
        unsafe {
            weight.view().reshape::<Chips, m![
                Layers,
                Groups / 2,
                Groups % 2,
                Out / 512,
                Out % 512 / 128,
                In / 128,
                Out % 128,
                In % 128
            ]>()
        }
        .tile::<m![Layers], 1, m![
            Layers = 1 # Layers,
            Groups / 2,
            Groups % 2,
            Out / 512,
            Out % 512 / 128,
            In / 128,
            Out % 128,
            In % 128
        ]>(layer)
        .to_dm_view(&mut device.tdma, w_dm.view_mut());
    }

    /// Runs `Groups` independent `[In -> Out]` FP8 projections with preloaded `w_dm`,
    /// single-pass `In/128` K-reduce, direct `256-B` FP8 stores, and `on_last_wave` hook.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_grouped<
        Layers: AxisName,
        Groups: AxisName,
        TotalOut: AxisName,
        OnLast: FnMut(&mut Device),
    >(
        &self,
        device: &mut Device,
        w_dm: GroupedWdm<In, Out, Groups, Chips>,
        w_scale: &GroupedFp8Scale<Layers, Groups, In, Out, Chips>,
        layer: usize,
        x_grouped: &HbmTensor<f8e4m3, Chips, m![MaxRows, Groups, In]>,
        inv_x_scale: f32,
        out_scale: f32,
        live: &Value<Chips>,
        q_out: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, TotalOut]>,
        mut on_last_wave: OnLast,
    ) {
        const {
            assert!(In::SIZE >= 128 && In::SIZE.is_multiple_of(128));
            assert!(Out::SIZE >= 512 && Out::SIZE.is_multiple_of(512));
            assert!(Groups::SIZE >= 2 && Groups::SIZE.is_multiple_of(2));
            assert!((Groups::SIZE / 2) * (Out::SIZE / 512) * (In::SIZE / 128) == 256);
            assert!(ChunkCount::<In, Out>::SIZE == 1 && BlkPerSl::<In, Out>::SIZE == 1);
            assert!(TotalOut::SIZE == Groups::SIZE * Out::SIZE);
            assert!(MaxRows::SIZE >= Row128::SIZE && MaxRows::SIZE.is_multiple_of(Row128::SIZE));
        }
        type GrpCl<G> = m![G % 2];
        type KSl<I, O, G> = m![G / 2, O / 512, I / 128];
        type GrpRedSl<O, G> = m![G / 2, O / 512, Row128 / 64, Row128 % 64 / 8, O % 512 / 256];

        type Wsdm<I, O, G, C> = DmTensor<f32, C, GrpCl<G>, KSl<I, O, G>, m![O % 512 / 128, 1 # 8]>;
        type SwVrf<I, O, G, C> =
            VrfTensor<f32, C, GrpCl<G>, KSl<I, O, G>, m![O % 512 / 128, 1 # 8]>;
        type XDir<I, O, G, C> =
            DmTensor<f8e4m3, C, GrpCl<G>, KSl<I, O, G>, m![Row128 / 64, Row128 % 64, I % 128]>;

        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Row128::SIZE - 1) / Row128::SIZE;
        if waves == 0 {
            drop(w_dm);
            return;
        }
        let combined_scale = inv_x_scale * out_scale;

        let ws_dm: Wsdm<In, Out, Groups, Chips> = unsafe {
            w_scale.view().reshape::<Chips, m![
                Layers,
                Groups / 2,
                Groups % 2,
                Out / 512,
                Out % 512 / 128,
                In / 128,
                1 # 8
            ]>()
        }
        .tile::<m![Layers], 1, m![
            Layers = 1 # Layers,
            Groups / 2,
            Groups % 2,
            Out / 512,
            Out % 512 / 128,
            In / 128,
            1 # 8
        ]>(layer)
        .to_dm(&mut device.tdma);
        let sw_vrf: SwVrf<In, Out, Groups, Chips> = device
            .sub
            .begin(ws_dm.view())
            .fetch::<m![Out % 512 / 128], m![1 # 8]>()
            .collect::<m![Out % 512 / 128], m![1 # 8]>()
            .to_vrf();
        drop(ws_dm);

        let x_w = unsafe {
            x_grouped
                .view()
                .reshape::<Chips, m![MaxRows / 128, Row128, Groups / 2, Groups % 2, In]>()
        };
        let (mut x_a, mut x_b) = (
            XDir::<In, Out, Groups, Chips>::new(),
            XDir::<In, Out, Groups, Chips>::new(),
        );
        let load_x = |d: &mut Device, wave: usize, xd: &mut XDir<In, Out, Groups, Chips>| {
            x_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, Groups / 2, Groups % 2, In]>(wave)
                .to_dm_view(&mut d.tdma, xd.view_mut());
        };
        let load_x_trf =
            |d: &mut Device,
             xd: &XDir<In, Out, Groups, Chips>|
             -> TrfTensor<
                f8e4m3,
                Chips,
                GrpCl<Groups>,
                KSl<In, Out, Groups>,
                m![Row128 % 8],
                m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
            > {
                d.sub
                .begin(xd.view())
                .fetch::<m![Row128 % 8, In % 128 / 64, Row128 / 64, Row128 % 64 / 8], m![In % 64]>()
                .collect::<
                    m![Row128 % 8, In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64 / 32],
                    m![In % 32],
                >()
                .to_trf()
            };

        let contract_store =
            |d: &mut Device,
             wave: usize,
             x_trf: TrfTensor<
                f8e4m3,
                Chips,
                GrpCl<Groups>,
                KSl<In, Out, Groups>,
                m![Row128 % 8],
                m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
            >,
             qo_hbm: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, TotalOut]>| {
                let q_dm: DmTensor<
                f8e4m3,
                Chips,
                GrpCl<Groups>,
                GrpRedSl<Out, Groups>,
                m![Row128 % 8, Out % 256],
            > = d
                .main
                .begin(w_dm.view())
                .fetch::<m![Out % 512 / 128, Out % 128, In % 128 / 32], m![In % 32]>()
                .collect::<m![Out % 512 / 128, Out % 128, In % 128 / 32], m![In % 32]>()
                .contract_outer::<
                    m![Out % 512 / 128, Out % 128, In % 128 / 64, Row128 / 64, Row128 % 64 / 8],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Out % 512 / 128, Out % 128, Row128 / 64, Row128 % 64 / 8]>()
                .contract_lane::<
                    m![Out % 512 / 128, Out % 128, Row128 / 64, Row128 % 64 / 8],
                    m![Row128 % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Out % 512 / 128, Out % 128, Row128 / 64, Row128 % 64 / 8, Row128 % 8 / 4],
                    m![Row128 % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sw_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), combined_scale)
                .vector_widen_concat::<
                    m![Out % 512 / 128, Out % 128, Row128 / 64, Row128 % 64 / 8],
                    m![Row128 % 8],
                >()
                .vector_inter_slice_reduce::<GrpRedSl<Out, Groups>, m![Out % 256]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_final()
                .cast::<f8e4m3, m![Row128 % 8 # 32]>()
                .transpose::<m![Out % 256 / 8, Row128 % 8], m![Out % 8 # 32]>()
                .commit_trim::<m![Out % 8]>()
                .commit();
                drop(x_trf);

                let q_dst = unsafe {
                qo_hbm
                    .view_mut()
                    .reshape::<Chips, m![MaxRows / 128, Row128, Groups / 2, Groups % 2, Out]>()
            }
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Groups / 2, Groups % 2, Out]>(wave);
                q_dm.view().to_hbm_view(&mut d.tdma, q_dst);
            };

        load_x(device, 0, &mut x_a);
        for w in 0..waves {
            let t = if w % 2 == 0 {
                let trf = load_x_trf(device, &x_a);
                if w + 1 < waves {
                    load_x(device, w + 1, &mut x_b);
                } else {
                    on_last_wave(device);
                }
                trf
            } else {
                let trf = load_x_trf(device, &x_b);
                if w + 1 < waves {
                    load_x(device, w + 1, &mut x_a);
                } else {
                    on_last_wave(device);
                }
                trf
            };
            contract_store(device, w, t, q_out);
        }
        drop(w_dm);
        drop(sw_vrf);
    }
}
