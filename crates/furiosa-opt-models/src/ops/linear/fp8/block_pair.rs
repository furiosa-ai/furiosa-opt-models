//! Fused shared-input paired FP8 SwiGLU (`w1` + `w3` + clamp + SiLU + FP8 `256-B` burst)
//! eliminating intermediate `shared_g`/`shared_u` HBM roundtrips.

use furiosa_opt_std::prelude::*;

use super::batched::Fp8Rows;
use super::block_linear::{
    BlockFp8Scale, BlockFp8Weight, BlockLinear, ChunkCount, ChunkOut, Cl2, HalfTwo, LowMcastSl,
    OutRed, RedSl, Row128, Sl, SlBlock, WideCl, WideRow,
};
use crate::ops::pointwise::cast::Finite;
use crate::tensor::scalar::Value;

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M>
    BlockLinear<In, Out, MaxRows, Chips>
{
    /// Loads one `Row128`-per-cluster DM activation `xd` directly into `x_trf`.
    pub(super) fn load_trf<Cluster: M, Ex: M>(
        dev: &mut Device,
        xd: DmTensorView<'_, f8e4m3, Chips, Cluster, Sl<In, Out>, Ex>,
    ) -> TrfTensor<
        f8e4m3,
        Chips,
        Cluster,
        Sl<In, Out>,
        m![Row128 % 8],
        m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
    > {
        dev.sub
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
            .to_trf()
    }

    /// Broadcasts `4x`-per-cluster `In == 1024` activation via PE-local `Broadcast1(8, 8)`.
    pub(super) fn load_low_trf<Cluster: M>(
        dev: &mut Device,
        xd: DmTensorView<
            '_,
            f8e4m3,
            Chips,
            Cluster,
            LowMcastSl<In, Out>,
            m![Row128 / 64, Row128 % 8, In % 128],
        >,
    ) -> TrfTensor<
        f8e4m3,
        Chips,
        Cluster,
        Sl<In, Out>,
        m![Row128 % 8],
        m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
    > {
        dev.sub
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
            .to_trf()
    }

    /// Fuses `w1` (gate <= `limit`) + `w3` (up in `[-limit, limit]`) + `silu(g) * u * out_scale`
    /// directly in DM, emitting `256-B` burst `out_fp8` with zero intermediate HBM buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_swiglu_fp8<Layers: AxisName>(
        &self,
        device: &mut Device,
        w1: &BlockFp8Weight<Layers, In, Out, Chips>,
        ws1: &BlockFp8Scale<Layers, In, Out, Chips>,
        w2: &BlockFp8Weight<Layers, In, Out, Chips>,
        ws2: &BlockFp8Scale<Layers, In, Out, Chips>,
        layer: usize,
        x: &Fp8Rows<MaxRows, In, Chips>,
        inv_x_scale: f32,
        limit: f32,
        out_scale: f32,
        live: &Value<Chips>,
        out_fp8: &mut Fp8Rows<MaxRows, Out, Chips>,
    ) {
        const {
            assert!(In::SIZE >= 2048 && In::SIZE <= 8192 && In::SIZE.is_multiple_of(1024));
            assert!(ChunkCount::<In, Out>::SIZE == 1);
            assert!(SlBlock::<In, Out>::SIZE == 256 && OutRed::<In, Out>::SIZE == 128);
            assert!(MaxRows::SIZE >= WideRow::SIZE && MaxRows::SIZE.is_multiple_of(WideRow::SIZE));
        }
        type ChOut<I, O> = Symbol<ChunkOut<I, O>>;
        type Sb<I, O> = Symbol<SlBlock<I, O>>;
        type Or<I, O> = Symbol<OutRed<I, O>>;
        type Wdm<I, O, C> =
            DmTensor<f8e4m3, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, O % 128, I % 128]>;
        type Wsdm<I, O, C> =
            DmTensor<f32, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, 1 # 8]>;
        type SwVrf<I, O, C> =
            VrfTensor<f32, C, WideCl, Sl<I, O>, m![O % ({ Sb<I, O> }) / 128, 1 # 8]>;
        type XDir<I, O, C> =
            DmTensor<f8e4m3, C, WideCl, Sl<I, O>, m![Row128 / 64, Row128 % 64, I % 128]>;
        type YF32<I, O, C> =
            DmTensor<f32, C, WideCl, RedSl<I, O>, m![Row128 % 8, O % ({ Or<I, O> })]>;
        type QBurstSl<O> = m![O / 256, Row128 / 64, Row128 % 64 / 8, Row128 % 8 / 4];

        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + WideRow::SIZE - 1) / WideRow::SIZE;
        if waves == 0 {
            return;
        }
        let load_sw = |dev: &mut Device,
                       ws: &BlockFp8Scale<Layers, In, Out, Chips>|
         -> SwVrf<In, Out, Chips> {
            let wsd: Wsdm<In, Out, Chips> = unsafe {
                ws.view()
                    .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out / 128, In / 128, 1 # 8]>(layer)
                    .reshape::<Chips, m![Layers = 1 # Layers, Out % ({ ChOut<In, Out> }) / ({ Sb<In, Out> }), Out % ({ Sb<In, Out> }) / 128, In / 128, 1 # 8]>()
            }
            .to_dm(&mut dev.tdma);
            let sw = dev
                .sub
                .begin(wsd.view())
                .fetch::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
                .collect::<m![Out % ({ Sb<In, Out> }) / 128], m![1 # 8]>()
                .to_vrf();
            drop(wsd);
            sw
        };
        let load_w = |dev: &mut Device,
                      w: &BlockFp8Weight<Layers, In, Out, Chips>|
         -> Wdm<In, Out, Chips> {
            unsafe {
                w.view()
                    .tile::<m![Layers], 1, m![Layers = 1 # Layers, Out / 128, In / 128, Out % 128, In % 128]>(layer)
                    .reshape::<Chips, m![Layers = 1 # Layers, Out % ({ ChOut<In, Out> }) / ({ Sb<In, Out> }), Out % ({ Sb<In, Out> }) / 128, In / 128, Out % 128, In % 128]>()
            }
            .to_dm(&mut dev.tdma)
        };
        let contract_raw = |dev: &mut Device,
                            wd: &Wdm<In, Out, Chips>,
                            sw: &SwVrf<In, Out, Chips>,
                            x_trf: &TrfTensor<
            f8e4m3,
            Chips,
            WideCl,
            Sl<In, Out>,
            m![Row128 % 8],
            m![In % 128 / 64, Row128 / 64, Row128 % 64 / 8, In % 64],
        >|
         -> YF32<In, Out, Chips> {
            dev
                .main
                .begin(wd.view())
                .fetch::<m![Out % ({ Sb<In, Out> }) / 128, Out % 128, In % 128 / 32], m![In % 32]>()
                .collect::<m![Out % ({ Sb<In, Out> }) / 128, Out % 128, In % 128 / 32], m![In % 32]>()
                .contract_outer::<
                    m![Out % ({ Sb<In, Out> }) / 128, Out % 128, In % 128 / 64, Row128 / 64, Row128 % 64 / 8],
                    m![In % 64],
                    _,
                    _,
                    _,
                >(x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 / 64, Row128 % 64 / 8]>()
                .contract_lane::<
                    m![Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 / 64, Row128 % 64 / 8],
                    m![Row128 % 8],
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 / 64, Row128 % 64 / 8, Row128 % 8 / 4],
                    m![Row128 % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), sw)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_x_scale)
                .vector_widen_concat::<
                    m![Out % ({ Sb<In, Out> }) / 128, Out % 128, Row128 / 64, Row128 % 64 / 8],
                    m![Row128 % 8],
                >()
                .vector_inter_slice_reduce::<RedSl<In, Out>, m![Out % ({ Or<In, Out> })]>(
                    InterSliceReduceOpF32::Add,
                )
                .vector_final()
                .transpose::<m![Out % ({ Or<In, Out> }) / 2, Row128 % 8], m![Out % 2 # 8]>()
                .commit_trim::<m![Out % 2]>()
                .commit()
        };
        let finish_swiglu = |dev: &mut Device,
                             w: usize,
                             g_raw: YF32<In, Out, Chips>,
                             u_raw: YF32<In, Out, Chips>,
                             qo: &mut Fp8Rows<MaxRows, Out, Chips>| {
            let g_dm: YF32<In, Out, Chips> = dev
                .main
                .begin(g_raw.view())
                .fetch::<m![Row128 % 8, Out % 128 / 8], m![Out % 8]>()
                .collect::<m![Row128 % 8, Out % 128 / 8], m![Out % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Min, limit)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(g_raw);
            let silu_g: YF32<In, Out, Chips> = dev
                .main
                .begin(g_dm.view())
                .fetch::<m![Row128 % 8, Out % 128 / 8], m![Out % 8]>()
                .collect::<m![Row128 % 8, Out % 128 / 8], m![Out % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Row128 % 8, Out % 128 / 4], m![Out % 4]>()
                .vector_stash()
                .vector_fp_unary(FpUnaryOp::Sigmoid)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                .vector_widen_concat::<m![Row128 % 8, Out % 128 / 8], m![Out % 8]>()
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(g_dm);
            let u_dm: YF32<In, Out, Chips> = dev
                .main
                .begin(u_raw.view())
                .fetch::<m![Row128 % 8, Out % 128 / 8], m![Out % 8]>()
                .collect::<m![Row128 % 8, Out % 128 / 8], m![Out % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Max, -limit)
                .vector_clip(ClipBinaryOpF32::Min, limit)
                .vector_final()
                .commit_trim::<m![Out % 8]>()
                .commit();
            drop(u_raw);
            let q_dm: DmTensor<f8e4m3, Chips, WideCl, RedSl<In, Out>, m![Row128 % 8, Out % 128]> =
                dev.main
                    .begin_interleaved::<HalfTwo, _, _, _, _, _>(silu_g.view(), u_dm.view())
                    .fetch::<m![Row128 % 8, HalfTwo, Out % 128 / 8], m![Out % 8]>()
                    .collect::<m![Row128 % 8, HalfTwo, Out % 128 / 8], m![Out % 8]>()
                    .vector_init()
                    .vector_intra_slice_unzip::<HalfTwo, m![Row128 % 8, Out % 128 / 8]>()
                    .vector_narrow_split::<m![Row128 % 8, Out % 128 / 4], m![Out % 4]>()
                    .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), out_scale)
                    .vector_widen_concat::<m![Row128 % 8, Out % 128 / 8], m![Out % 8]>()
                    .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                    .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                    .vector_final()
                    .cast::<f8e4m3, m![Out % 8 # 32]>()
                    .commit_trim::<m![Out % 8]>()
                    .commit();
            drop(silu_g);
            drop(u_dm);
            let q_pack: DmTensor<
                f8e4m3,
                Chips,
                WideCl,
                QBurstSl<Out>,
                m![Row128 % 4, Out % 128 / 64, Out % 256 / 128, Out % 64],
            > = dev
                .sub
                .begin(q_dm.view())
                .fetch::<m![Row128 % 4, Row128 % 8 / 4, Out % 128 / 64], m![Out % 64]>()
                .switch::<QBurstSl<Out>, m![Row128 % 4, Out % 128 / 64, Out % 256 / 128]>(
                    SwitchConfig::InterTranspose {
                        slice1: 2,
                        slice0: 1,
                        time0: 2,
                    },
                )
                .collect::<m![Row128 % 4, Out % 128 / 64, Out % 256 / 128, Out % 64 / 32], m![
                    Out % 32
                ]>()
                .commit_trim::<m![Out % 32]>()
                .commit();
            drop(q_dm);
            let q_burst: DmTensor<f8e4m3, Chips, WideCl, QBurstSl<Out>, m![Row128 % 4, Out % 256]> =
                dev.main
                    .begin(q_pack.view())
                    .fetch::<m![Row128 % 4, Out % 256 / 128, Out % 128 / 32], m![Out % 32]>()
                    .collect::<m![Row128 % 4, Out % 256 / 128, Out % 128 / 32], m![Out % 32]>()
                    .commit_trim::<m![Out % 32]>()
                    .commit();
            drop(q_pack);
            q_burst.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    qo.view_mut()
                        .reshape::<Chips, m![MaxRows / 256, Row128 / 64, Cl2, Row128 % 64, Out]>()
                }
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), Row128 / 64, Cl2, Row128 % 64, Out]>(w),
            );
        };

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
        let sw1 = load_sw(device, ws1);
        let w1_dm = load_w(device, w1);
        let w2_dm = load_w(device, w2);
        let g0 = contract_raw(device, &w1_dm, &sw1, &t0);
        let sw2 = load_sw(device, ws2);
        if waves > 1 {
            load_x(device, 1, &mut x_b);
        }
        let u0 = contract_raw(device, &w2_dm, &sw2, &t0);
        drop(t0);
        finish_swiglu(device, 0, g0, u0, out_fp8);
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
            let g = contract_raw(device, &w1_dm, &sw1, &cur);
            let u = contract_raw(device, &w2_dm, &sw2, &cur);
            drop(cur);
            finish_swiglu(device, w, g, u, out_fp8);
        }
        drop(w1_dm);
        drop(w2_dm);
        drop(sw1);
        drop(sw2);
    }
}
