//! Grouped FP8 projection (`Cl = Groups % 2`, `1x` Split-K `Broadcast1(8, 8)`) + fused `oa_fp8` quant.

use furiosa_opt_std::prelude::*;

use super::block_fused_out::{GrpPartSl, reduce_grouped_out};
use super::block_linear::{
    BlkPerSl, BlockLinear, BlockScales, ChunkCount, GroupedBlockScales, GroupedFp8Scale,
    GroupedFp8Weight, Row128,
};
use crate::tensor::scalar::Value;

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    BlockLinear<In, Out, MaxRows, Chips>
{
    /// Runs `Groups` independent `[In -> Out]` FP8 projections with `2` groups across clusters,
    /// `1x` zero-multicast activation loads, PE-local `Broadcast1(8, 8)`, and fused `128`-block FP8 output.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_grouped_fp8<Layers: AxisName, Groups: AxisName, TotalOut: AxisName>(
        &self,
        device: &mut Device,
        weight: &GroupedFp8Weight<Layers, Groups, In, Out, Chips>,
        w_scale: &GroupedFp8Scale<Layers, Groups, In, Out, Chips>,
        layer: usize,
        x_grouped: &HbmTensor<f8e4m3, Chips, m![MaxRows, Groups, In]>,
        x_scales: &GroupedBlockScales<MaxRows, Groups, In, Chips>,
        live: &Value<Chips>,
        q_out: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, TotalOut]>,
        s_out: &mut BlockScales<MaxRows, TotalOut, Chips>,
    ) {
        const {
            assert!(In::SIZE >= 1024 && In::SIZE.is_multiple_of(1024));
            assert!(Out::SIZE >= 256 && Out::SIZE.is_multiple_of(256));
            assert!((In::SIZE / 1024) * (Out::SIZE / 128) * 8 == 256);
            assert!(ChunkCount::<In, Out>::SIZE == 1 && BlkPerSl::<In, Out>::SIZE == 1);
            assert!(Groups::SIZE >= 2 && Groups::SIZE.is_multiple_of(2));
            assert!(TotalOut::SIZE == Groups::SIZE * Out::SIZE);
            assert!(MaxRows::SIZE >= Row128::SIZE && MaxRows::SIZE.is_multiple_of(Row128::SIZE));
        }
        type GrpCl<G> = m![G % 2];
        type KSl<I, O> = m![I / 1024, O / 128, I % 1024 / 128];
        type XLowSl<I> = m![I / 1024, Row128 % 64 / 8, I % 1024 / 128];

        type Wdm<I, O, G, C> = DmTensor<f8e4m3, C, GrpCl<G>, KSl<I, O>, m![O % 128, I % 128]>;
        type Wsdm<I, O, G, C> = DmTensor<f32, C, GrpCl<G>, KSl<I, O>, m![1 # 8]>;
        type SwVrf<I, O, G, C> = VrfTensor<f32, C, GrpCl<G>, KSl<I, O>, m![1 # 8]>;
        type XLow<I, G, C> =
            DmTensor<f8e4m3, C, GrpCl<G>, XLowSl<I>, m![Row128 / 64, Row128 % 8, I % 128]>;
        type SxLow<I, G, C> = DmTensor<f32, C, GrpCl<G>, XLowSl<I>, m![Row128 / 64, Row128 % 8]>;

        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Row128::SIZE - 1) / Row128::SIZE;
        if waves == 0 {
            return;
        }
        let x_w = unsafe {
            x_grouped
                .view()
                .reshape::<Chips, m![MaxRows / 128, Row128, Groups / 2, Groups % 2, In]>()
        };
        let sx_w = unsafe {
            x_scales.view().reshape::<Chips, m![
                MaxRows / 128,
                Groups / 2,
                Groups % 2,
                Row128 / 64,
                In / 128,
                Row128 % 64 / 8,
                Row128 % 8
            ]>()
        };
        let (mut w_a, mut w_b) = (
            Wdm::<In, Out, Groups, Chips>::new(),
            Wdm::<In, Out, Groups, Chips>::new(),
        );
        let (mut ws_a, mut ws_b) = (
            Wsdm::<In, Out, Groups, Chips>::new(),
            Wsdm::<In, Out, Groups, Chips>::new(),
        );
        let (mut x_a, mut x_b) = (
            XLow::<In, Groups, Chips>::new(),
            XLow::<In, Groups, Chips>::new(),
        );
        let (mut sx_a, mut sx_b) = (
            SxLow::<In, Groups, Chips>::new(),
            SxLow::<In, Groups, Chips>::new(),
        );

        let load_gw = |dev: &mut Device,
                       gp: usize,
                       wd: &mut Wdm<In, Out, Groups, Chips>,
                       wsd: &mut Wsdm<In, Out, Groups, Chips>| {
            unsafe {
                weight.view().reshape::<Chips, m![
                    Layers,
                    Groups / 2,
                    Groups % 2,
                    Out / 128,
                    In / 1024,
                    In % 1024 / 128,
                    Out % 128,
                    In % 128
                ]>()
            }
            .tile::<m![Layers], 1, m![
                Layers = 1 # Layers,
                Groups / 2,
                Groups % 2,
                Out / 128,
                In / 1024,
                In % 1024 / 128,
                Out % 128,
                In % 128
            ]>(layer)
            .tile::<m![Groups / 2], 1, m![
                Layers = 1 # Layers,
                Groups / 2 = 1 # (Groups / 2),
                Groups % 2,
                Out / 128,
                In / 1024,
                In % 1024 / 128,
                Out % 128,
                In % 128
            ]>(gp)
            .to_dm_view(&mut dev.tdma, wd.view_mut());
            unsafe {
                w_scale.view().reshape::<Chips, m![
                    Layers,
                    Groups / 2,
                    Groups % 2,
                    Out / 128,
                    In / 1024,
                    In % 1024 / 128,
                    1 # 8
                ]>()
            }
            .tile::<m![Layers], 1, m![
                Layers = 1 # Layers,
                Groups / 2,
                Groups % 2,
                Out / 128,
                In / 1024,
                In % 1024 / 128,
                1 # 8
            ]>(layer)
            .tile::<m![Groups / 2], 1, m![
                Layers = 1 # Layers,
                Groups / 2 = 1 # (Groups / 2),
                Groups % 2,
                Out / 128,
                In / 1024,
                In % 1024 / 128,
                1 # 8
            ]>(gp)
            .to_dm_view(&mut dev.tdma, wsd.view_mut());
        };
        let load_sw = |dev: &mut Device,
                       wsd: &Wsdm<In, Out, Groups, Chips>|
         -> SwVrf<In, Out, Groups, Chips> {
            dev.sub
                .begin(wsd.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf()
        };

        let mut run_pair =
            |dev: &mut Device,
             gp: usize,
             has_next_w: bool,
             next_gp: usize,
             w_cur: &Wdm<In, Out, Groups, Chips>,
             sw_vrf: SwVrf<In, Out, Groups, Chips>,
             w_nxt: &mut Wdm<In, Out, Groups, Chips>,
             ws_nxt: &mut Wsdm<In, Out, Groups, Chips>,
             qo: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, TotalOut]>,
             so: &mut BlockScales<MaxRows, TotalOut, Chips>| {
                let load_x = |d: &mut Device,
                              wave: usize,
                              xd: &mut XLow<In, Groups, Chips>,
                              sxd: &mut SxLow<In, Groups, Chips>| {
                    x_w.clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, Groups / 2, Groups % 2, In]>(wave)
                    .tile::<m![Groups / 2], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, Groups / 2 = 1 # (Groups / 2), Groups % 2, In]>(gp)
                    .to_dm_view(&mut d.tdma, xd.view_mut());
                    sx_w.clone()
                    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Groups / 2, Groups % 2, Row128 / 64, In / 128, Row128 % 64 / 8, Row128 % 8]>(wave)
                    .tile::<m![Groups / 2], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Groups / 2 = 1 # (Groups / 2), Groups % 2, Row128 / 64, In / 128, Row128 % 64 / 8, Row128 % 8]>(gp)
                    .to_dm_view(&mut d.tdma, sxd.view_mut());
                };
                let run_w =
                    |d: &mut Device,
                     wave: usize,
                     xd: &XLow<In, Groups, Chips>,
                     sxd: &SxLow<In, Groups, Chips>,
                     qo: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, TotalOut]>,
                     so: &mut BlockScales<MaxRows, TotalOut, Chips>| {
                        let x_trf: TrfTensor<
                    f8e4m3,
                    Chips,
                    GrpCl<Groups>,
                    KSl<In, Out>,
                    m![Row128 % 8],
                    m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
                > = d
                    .sub
                    .begin(xd.view())
                    .fetch::<m![Row128 % 8, In % 128 / 64, Row128 / 64], m![In % 64]>()
                    .switch::<
                        KSl<In, Out>,
                        m![Row128 % 8, In % 128 / 64, Row128 / 64, Row128 % 64 / 8],
                    >(SwitchConfig::Broadcast1 {
                        slice1: 8,
                        slice0: 8,
                    })
                    .collect::<
                        m![Row128 % 8, In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64 / 32],
                        m![In % 32],
                    >()
                    .to_trf();
                        let sx_vrf: VrfTensor<
                            f32,
                            Chips,
                            GrpCl<Groups>,
                            KSl<In, Out>,
                            m![Row128 / 64, Row128 % 64 / 8, Row128 % 8],
                        > = d
                            .sub
                            .begin(sxd.view())
                            .fetch::<m![Row128 / 64], m![Row128 % 8]>()
                            .switch::<KSl<In, Out>, m![Row128 / 64, Row128 % 64 / 8]>(
                                SwitchConfig::Broadcast1 {
                                    slice1: 8,
                                    slice0: 8,
                                },
                            )
                            .collect::<m![Row128 / 64, Row128 % 64 / 8], m![Row128 % 8]>()
                            .to_vrf();
                        let y_part: DmTensor<
                    f32,
                    Chips,
                    GrpCl<Groups>,
                    GrpPartSl<In, Out>,
                    m![Row128 / 64, Row128 % 8, Out % 128],
                > = d
                    .main
                    .begin(w_cur.view())
                    .fetch::<m![Row128 / 64, Out % 128, In % 128 / 32], m![In % 32]>()
                    .collect::<m![Row128 / 64, Out % 128, In % 128 / 32], m![In % 32]>()
                    .contract_outer::<
                        m![Row128 / 64, Out % 128, In % 128 / 64, Row128 % 64 / 8],
                        m![In % 64],
                        _,
                        _,
                        _,
                    >(&x_trf)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![Row128 / 64, Out % 128, Row128 % 64 / 8]>()
                    .contract_lane::<m![Row128 / 64, Out % 128, Row128 % 64 / 8], m![Row128 % 8]>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![Row128 / 64, Out % 128, Row128 % 64 / 8, Row128 % 8 / 4],
                        m![Row128 % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sx_vrf)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &sw_vrf)
                    .vector_widen_concat::<
                        m![Row128 / 64, Out % 128, Row128 % 64 / 8],
                        m![Row128 % 8],
                    >()
                    .vector_inter_slice_reduce::<GrpPartSl<In, Out>, m![Row128 / 64, Out % 128]>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_final()
                    .transpose::<m![Row128 / 64, Out % 128 / 2, Row128 % 8], m![Out % 2 # 8]>()
                    .commit_trim::<m![Out % 2]>()
                    .commit();
                        drop(x_trf);
                        drop(sx_vrf);
                        reduce_grouped_out::<In, Out, MaxRows, Groups, TotalOut, Chips>(
                            d, wave, gp, y_part, qo, so,
                        );
                    };
                load_x(dev, 0, &mut x_a, &mut sx_a);
                let pairs = waves / 2;
                for pair in 0..pairs {
                    let (w0, w1) = (pair * 2, pair * 2 + 1);
                    load_x(dev, w1, &mut x_b, &mut sx_b);
                    if pair == 0 && has_next_w {
                        load_gw(dev, next_gp, w_nxt, ws_nxt);
                    }
                    run_w(dev, w0, &x_a, &sx_a, qo, so);
                    if w1 + 1 < waves {
                        load_x(dev, w1 + 1, &mut x_a, &mut sx_a);
                    }
                    run_w(dev, w1, &x_b, &sx_b, qo, so);
                }
                if waves % 2 == 1 {
                    if pairs == 0 && has_next_w {
                        load_gw(dev, next_gp, w_nxt, ws_nxt);
                    }
                    run_w(dev, waves - 1, &x_a, &sx_a, qo, so);
                }
                drop(sw_vrf);
            };

        let n_pairs = Groups::SIZE / 2;
        load_gw(device, 0, &mut w_a, &mut ws_a);
        for sp in 0..(n_pairs / 2) {
            let (p0, p1) = (sp * 2, sp * 2 + 1);
            let sw_a = load_sw(device, &ws_a);
            run_pair(
                device, p0, true, p1, &w_a, sw_a, &mut w_b, &mut ws_b, q_out, s_out,
            );
            let sw_b = load_sw(device, &ws_b);
            run_pair(
                device,
                p1,
                p1 + 1 < n_pairs,
                p1 + 1,
                &w_b,
                sw_b,
                &mut w_a,
                &mut ws_a,
                q_out,
                s_out,
            );
        }
        if n_pairs % 2 == 1 {
            let sw_a = load_sw(device, &ws_a);
            run_pair(
                device,
                n_pairs - 1,
                false,
                0,
                &w_a,
                sw_a,
                &mut w_b,
                &mut ws_b,
                q_out,
                s_out,
            );
        }
    }
}
