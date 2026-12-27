//! Static window-batch (`Win1`/`Win2`/`Win4`/`Win8`) and frontend chunk-batch
//! (`Front8`/`Front16`/`Front32`/`Front64`) geometry traits and zero-cost dispatch impls.

use furiosa_opt_std::prelude::*;

use super::gemm_pipelined::{run_fc1_gelu_pairs, run_fc2_res_pairs, run_qkv_pairs};
use super::gemm_proj::{run_conv_out_pairs, run_linear1_gelu_quads, run_linear2_out_quads};
use super::gemm_res::{
    run_fc2_res_w1, run_out_proj_res_quads, run_out_proj_res_w1, run_out_proj_res_w2,
    run_out_proj_res_w8,
};
use super::gemm_single::{
    PackedLinear, run_conv_out_w1, run_fc1_gelu_w1, run_linear1_gelu_w1, run_linear1_gelu_w2,
    run_linear2_out_w1, run_linear2_out_w2, run_qkv_w1, stage_fc1_w1_half, stage_fc1_w1_quarter,
};
use super::types::{
    Chunks8, Chunks16, Chunks32, Chunks64, ConvOut1WeightDm, ConvOut2WeightDm, Fc11BiasLayersDm,
    Fc11WeightDm, Fc12BiasLayersDm, Fc12InDm, Fc12WeightDm, Fc21BiasLayersDm, Fc21WeightDm,
    Fc22BiasLayersDm, Fc22WeightDm, Ffn32, Flat, Head8, HeadMajor32, Hidden32, Inner, Intermediate,
    Layers24, Linear11WeightDm, Linear12WeightDm, Linear14WeightDm, Linear21WeightDm,
    Linear22WeightDm, Linear24WeightDm, Out1BiasLayersDm, Out2BiasLayersDm, Out4BiasLayersDm,
    Out8BiasLayersDm, OutProj1ResDm, OutProj1WeightDm, OutProj2ResDm, OutProj4ResDm,
    OutProj4WeightDm, OutProj8ResDm, OutProj8WeightDm, Proj32, Projected, QGroups4,
    Qkv1BiasLayersDm, Qkv1WeightDm, Qkv2BiasLayersDm, Qkv2InDm, Qkv2WeightDm, Qkv3Hbm, Qkv3072,
    Rows128, Rows256, Rows512, Rows1024, Text, Tile32, Tile64, Width, WinHalves, WinKeys, WinPair2,
    WinQuad4, Wins1, Wins2, Wins4, Wins8,
};
use crate::tensor::parallel::Chip;

/// Static window-batch geometry (`W = 1, 2, 4, 8` windows of 128 rows).
pub trait WindowSpan: Clone + core::fmt::Debug + Send + Sync + 'static {
    type Wins: AxisName + Send + Sync;
    type Rows: AxisName + Send + Sync;
    type LnBatch: AxisName + Send + Sync;
    type AttnQGroups: AxisName + Send + Sync;
    type AttnTile: AxisName + Send + Sync;
    type AttnSl: M;
    type ConvOutSlab;
    type QkvSlab;
    type OutSlab;
    type Fc1Slab;
    type Fc2Slab;
    type Linear1Slab;
    type Linear2Slab;
    type QkvBiasDm;
    type OutBiasDm;
    type Fc1BiasDm;
    type Fc2BiasDm;
    type QkvPreIn;
    type AttnPre;
    type Fc1PreIn;
    const WINDOWS: usize;

    fn stage_conv_out(d: &mut Device, p: &PackedLinear<Flat, Width, 512, 64>) -> Self::ConvOutSlab;
    fn run_conv_out(
        d: &mut Device,
        slab: Self::ConvOutSlab,
        input: &HbmTensor<bf16, Chip, m![{ Symbol<Self::Rows> }, Flat]>,
    ) -> Hidden32<Self>;

    fn stage_qkv_biases(
        d: &mut Device,
        b: &HbmTensor<bf16, Chip, m![Qkv3072 / 192, Layers24, Qkv3072 % 192]>,
    ) -> Self::QkvBiasDm;
    fn stage_out_biases(
        d: &mut Device,
        b: &HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
    ) -> Self::OutBiasDm;
    fn stage_fc1_biases(
        d: &mut Device,
        b: &HbmTensor<bf16, Chip, m![Intermediate / 128, Layers24, Intermediate % 128]>,
    ) -> Self::Fc1BiasDm;
    fn stage_fc2_biases(
        d: &mut Device,
        b: &HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
    ) -> Self::Fc2BiasDm;

    fn preload_qkv_in0(
        d: &mut Device,
        input: &HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Symbol<Self::Wins> }, Width / 32, WinKeys, Width % 32],
        >,
    ) -> Self::QkvPreIn;
    fn preload_fc1_in0(
        d: &mut Device,
        input: &HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Symbol<Self::Wins> }, Width / 32, WinKeys, Width % 32],
        >,
    ) -> Self::Fc1PreIn;
    fn preload_after_attn_v(
        d: &mut Device,
        fc1: &PackedLinear<Width, Intermediate, 512, 32>,
        residual: &Hidden32<Self>,
    ) -> Self::AttnPre;

    fn stage_qkv(d: &mut Device, p: &PackedLinear<Width, Qkv3072, 384, 32>) -> Self::QkvSlab;
    fn run_qkv<N>(
        d: &mut Device,
        slab: Self::QkvSlab,
        bias_dm: &Self::QkvBiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        pre_in0: Self::QkvPreIn,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Qkv3Hbm<Self>, N);

    fn stage_out_proj(d: &mut Device, p: &PackedLinear<Inner, Width, 512, 32>) -> Self::OutSlab;
    fn run_out_proj_res(
        d: &mut Device,
        slab: Self::OutSlab,
        bias_dm: &Self::OutBiasDm,
        layer_idx: usize,
        input: &HeadMajor32<Self, Inner>,
        attn_pre: Self::AttnPre,
        fc1: &PackedLinear<Width, Intermediate, 512, 32>,
    ) -> (Hidden32<Self>, Self::Fc1Slab);

    fn run_fc1_gelu<N>(
        d: &mut Device,
        slab: Self::Fc1Slab,
        bias_dm: &Self::Fc1BiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        pre_in0: Self::Fc1PreIn,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Ffn32<Self>, N);

    fn stage_fc2(d: &mut Device, p: &PackedLinear<Intermediate, Width, 512, 32>) -> Self::Fc2Slab;
    fn run_fc2_res<N>(
        d: &mut Device,
        slab: Self::Fc2Slab,
        bias_dm: &Self::Fc2BiasDm,
        layer_idx: usize,
        input: &Ffn32<Self>,
        residual: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Hidden32<Self>, N);

    fn stage_linear1(
        d: &mut Device,
        p: &PackedLinear<Width, Projected, 256, 32>,
    ) -> Self::Linear1Slab;
    fn run_linear1_gelu<N>(
        d: &mut Device,
        p: &PackedLinear<Width, Projected, 256, 32>,
        slab: Self::Linear1Slab,
        input: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Proj32<Self>, N);

    fn stage_linear2(
        d: &mut Device,
        p: &PackedLinear<Projected, Text, 512, 32>,
    ) -> Self::Linear2Slab;
    fn run_linear2(
        d: &mut Device,
        p: &PackedLinear<Projected, Text, 512, 32>,
        slab: Self::Linear2Slab,
        input: &Proj32<Self>,
    ) -> HbmTensor<bf16, Chip, m![{ Symbol<Self::Rows> }, Text]>;
}

/// Static frontend chunk-batch geometry (`C = 8, 16, 32, 64`).
pub trait FrontendSpan: Send + Sync + 'static {
    type Chunks: AxisName + Send + Sync;
    type Window: WindowSpan;
}

macro_rules! stage_weight {
    ($d:expr, $p:expr, direct) => {
        $p.weight.view().to_dm(&mut $d.tdma)
    };
    ($d:expr, $p:expr, reshape($shape:ty)) => {{
        let v: HbmTensorView<'_, bf16, Chip, $shape> = unsafe { $p.weight.view().reshape() };
        v.to_dm(&mut $d.tdma)
    }};
}

macro_rules! impl_window_span {
    (
        name = $name:ident,
        windows = $windows:literal,
        wins = $wins:ty,
        rows = $rows:ty,
        ln_batch = $ln_batch:ty,
        attn_sl = $attn_sl:ty,
        conv_out_slab = $conv_out_slab:ty,
        qkv_slab = $qkv_slab:ty,
        out_slab = $out_slab:ty,
        fc1_slab = $fc1_slab:ty,
        fc2_slab = $fc2_slab:ty,
        l1_slab = $l1_slab:ty,
        l2_slab = $l2_slab:ty,
        qkv_bias = $qkv_bias:ty,
        out_bias = $out_bias:ty,
        fc1_bias = $fc1_bias:ty,
        fc2_bias = $fc2_bias:ty,
        qkv_pre = $qkv_pre:ty,
        attn_pre = $attn_pre:ty,
        fc1_pre = $fc1_pre:ty,
        stage_conv_out = $s_co:tt,
        stage_qkv = $s_qkv:tt,
        stage_out = $s_out:tt,
        stage_fc2 = $s_fc2:tt,
        stage_l1 = $s_l1:tt,
        stage_l2 = $s_l2:tt,
        mode = $mode:ident $(($pairs:ty))?,
        preload_in0 = $preload_mode:ident,
        preload_after_v = ($pv_d:ident, $pv_fc1:ident, $pv_res:ident => $pv_body:expr),
        run_out = ($ro_d:ident, $ro_s:ident, $ro_b:ident, $ro_l:ident, $ro_i:ident, $ro_p:ident, $ro_f:ident => $ro_body:expr),
        run_l1 = ($r1_d:ident, $r1_p:ident, $r1_s:ident, $r1_i:ident, $r1_pf:ident => $r1_body:expr),
        run_l2 = ($r2_d:ident, $r2_p:ident, $r2_s:ident, $r2_i:ident => $r2_body:expr) $(,)?
    ) => {
        #[derive(Clone, Debug)]
        pub struct $name;

        impl WindowSpan for $name {
            type Wins = $wins;
            type Rows = $rows;
            type LnBatch = $ln_batch;
            type AttnQGroups = QGroups4;
            type AttnTile = Tile32;
            type AttnSl = $attn_sl;
            type ConvOutSlab = $conv_out_slab;
            type QkvSlab = $qkv_slab;
            type OutSlab = $out_slab;
            type Fc1Slab = $fc1_slab;
            type Fc2Slab = $fc2_slab;
            type Linear1Slab = $l1_slab;
            type Linear2Slab = $l2_slab;
            type QkvBiasDm = $qkv_bias;
            type OutBiasDm = $out_bias;
            type Fc1BiasDm = $fc1_bias;
            type Fc2BiasDm = $fc2_bias;
            type QkvPreIn = $qkv_pre;
            type AttnPre = $attn_pre;
            type Fc1PreIn = $fc1_pre;
            const WINDOWS: usize = $windows;

            fn stage_conv_out(d: &mut Device, p: &PackedLinear<Flat, Width, 512, 64>) -> Self::ConvOutSlab {
                impl_window_span!(@stage d, p, $s_co)
            }
            fn stage_qkv(d: &mut Device, p: &PackedLinear<Width, Qkv3072, 384, 32>) -> Self::QkvSlab {
                impl_window_span!(@stage d, p, $s_qkv)
            }
            fn stage_out_proj(d: &mut Device, p: &PackedLinear<Inner, Width, 512, 32>) -> Self::OutSlab {
                impl_window_span!(@stage d, p, $s_out)
            }
            fn stage_fc2(d: &mut Device, p: &PackedLinear<Intermediate, Width, 512, 32>) -> Self::Fc2Slab {
                impl_window_span!(@stage d, p, $s_fc2)
            }
            fn stage_linear1(d: &mut Device, p: &PackedLinear<Width, Projected, 256, 32>) -> Self::Linear1Slab {
                impl_window_span!(@stage d, p, $s_l1)
            }
            fn stage_linear2(d: &mut Device, p: &PackedLinear<Projected, Text, 512, 32>) -> Self::Linear2Slab {
                impl_window_span!(@stage d, p, $s_l2)
            }

            fn stage_qkv_biases(
                d: &mut Device,
                b: &HbmTensor<bf16, Chip, m![Qkv3072 / 192, Layers24, Qkv3072 % 192]>,
            ) -> Self::QkvBiasDm {
                b.to_dm(&mut d.tdma)
            }
            fn stage_out_biases(
                d: &mut Device,
                b: &HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
            ) -> Self::OutBiasDm {
                b.to_dm(&mut d.tdma)
            }
            fn stage_fc1_biases(
                d: &mut Device,
                b: &HbmTensor<bf16, Chip, m![Intermediate / 128, Layers24, Intermediate % 128]>,
            ) -> Self::Fc1BiasDm {
                b.to_dm(&mut d.tdma)
            }
            fn stage_fc2_biases(
                d: &mut Device,
                b: &HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
            ) -> Self::Fc2BiasDm {
                b.to_dm(&mut d.tdma)
            }

            impl_window_span!(@preload $preload_mode, $wins);
            impl_window_span!(@core_runs $mode $($pairs)?, $preload_mode, $rows);

            fn preload_after_attn_v(
                $pv_d: &mut Device,
                $pv_fc1: &PackedLinear<Width, Intermediate, 512, 32>,
                $pv_res: &Hidden32<Self>,
            ) -> Self::AttnPre {
                $pv_body
            }

            fn run_out_proj_res(
                $ro_d: &mut Device,
                $ro_s: Self::OutSlab,
                $ro_b: &Self::OutBiasDm,
                $ro_l: usize,
                $ro_i: &HeadMajor32<Self, Inner>,
                $ro_p: Self::AttnPre,
                $ro_f: &PackedLinear<Width, Intermediate, 512, 32>,
            ) -> (Hidden32<Self>, Self::Fc1Slab) {
                $ro_body
            }

            fn run_linear1_gelu<N>(
                $r1_d: &mut Device,
                $r1_p: &PackedLinear<Width, Projected, 256, 32>,
                $r1_s: Self::Linear1Slab,
                $r1_i: &Hidden32<Self>,
                $r1_pf: impl FnOnce(&mut Device) -> N,
            ) -> (Proj32<Self>, N) {
                $r1_body
            }

            fn run_linear2(
                $r2_d: &mut Device,
                $r2_p: &PackedLinear<Projected, Text, 512, 32>,
                $r2_s: Self::Linear2Slab,
                $r2_i: &Proj32<Self>,
            ) -> HbmTensor<bf16, Chip, m![{ Symbol<Self::Rows> }, Text]> {
                $r2_body
            }
        }
    };
    (@stage $d:expr, $p:expr, direct) => { stage_weight!($d, $p, direct) };
    (@stage $d:expr, $p:expr, ($shape:ty)) => { stage_weight!($d, $p, reshape($shape)) };
    (@preload none, $wins:ty) => {
        fn preload_qkv_in0(_: &mut Device, _: &HbmTensorView<'_, bf16, Chip, m![$wins, Width / 32, WinKeys, Width % 32]>) {}
        fn preload_fc1_in0(_: &mut Device, _: &HbmTensorView<'_, bf16, Chip, m![$wins, Width / 32, WinKeys, Width % 32]>) {}
    };
    (@preload win8_pair0, $wins:ty) => {
        fn preload_qkv_in0(
            d: &mut Device,
            input: &HbmTensorView<'_, bf16, Chip, m![$wins, Width / 32, WinKeys, Width % 32]>,
        ) -> Self::QkvPreIn {
            let in_p: HbmTensorView<'_, bf16, Chip, m![Wins4, WinPair2, Width / 32, WinKeys, Width % 32]> =
                unsafe { input.clone().reshape() };
            in_p.tile::<m![Wins4], 1, m![Wins4 = 1 # 4, WinPair2, Width / 32, WinKeys, Width % 32]>(0)
                .to_dm(&mut d.tdma)
        }
        fn preload_fc1_in0(
            d: &mut Device,
            input: &HbmTensorView<'_, bf16, Chip, m![$wins, Width / 32, WinKeys, Width % 32]>,
        ) -> Self::Fc1PreIn {
            let in_p: HbmTensorView<'_, bf16, Chip, m![Wins4, WinPair2, Width / 32, WinKeys, Width % 32]> =
                unsafe { input.clone().reshape() };
            in_p.tile::<m![Wins4], 1, m![Wins4 = 1 # 4, WinPair2, Width / 32, WinKeys, Width % 32]>(0)
                .to_dm(&mut d.tdma)
        }
    };
    (@core_runs single, none, $rows:ty) => {
        fn run_conv_out(d: &mut Device, slab: Self::ConvOutSlab, input: &HbmTensor<bf16, Chip, m![$rows, Flat]>) -> Hidden32<Self> {
            run_conv_out_w1(d, slab, input)
        }
        fn run_qkv<N>(d: &mut Device, slab: Self::QkvSlab, b: &Self::QkvBiasDm, l: usize, input: &Hidden32<Self>, _: (), pf: impl FnOnce(&mut Device) -> N) -> (Qkv3Hbm<Self>, N) {
            run_qkv_w1(d, b, l, slab, input, pf)
        }
        fn run_fc1_gelu<N>(d: &mut Device, slab: Self::Fc1Slab, b: &Self::Fc1BiasDm, l: usize, input: &Hidden32<Self>, _: (), pf: impl FnOnce(&mut Device) -> N) -> (Ffn32<Self>, N) {
            run_fc1_gelu_w1(d, b, l, slab, input, pf)
        }
        fn run_fc2_res<N>(d: &mut Device, slab: Self::Fc2Slab, b: &Self::Fc2BiasDm, l: usize, input: &Ffn32<Self>, res: &Hidden32<Self>, pf: impl FnOnce(&mut Device) -> N) -> (Hidden32<Self>, N) {
            run_fc2_res_w1(d, slab, b, l, input, res, pf)
        }
    };
    (@core_runs pairs $pairs:ty, $preload_mode:ident, $rows:ty) => {
        fn run_conv_out(d: &mut Device, slab: Self::ConvOutSlab, input: &HbmTensor<bf16, Chip, m![$rows, Flat]>) -> Hidden32<Self> {
            run_conv_out_pairs::<Self, $pairs>(d, slab, input)
        }
        fn run_qkv<N>(d: &mut Device, slab: Self::QkvSlab, b: &Self::QkvBiasDm, l: usize, input: &Hidden32<Self>, pre: Self::QkvPreIn, pf: impl FnOnce(&mut Device) -> N) -> (Qkv3Hbm<Self>, N) {
            run_qkv_pairs::<Self, $pairs, N>(d, slab, b, l, input, impl_window_span!(@opt_pre $preload_mode, pre), pf)
        }
        fn run_fc1_gelu<N>(d: &mut Device, slab: Self::Fc1Slab, b: &Self::Fc1BiasDm, l: usize, input: &Hidden32<Self>, pre: Self::Fc1PreIn, pf: impl FnOnce(&mut Device) -> N) -> (Ffn32<Self>, N) {
            run_fc1_gelu_pairs::<Self, $pairs, N>(d, slab, b, l, input, impl_window_span!(@opt_pre $preload_mode, pre), pf)
        }
        fn run_fc2_res<N>(d: &mut Device, slab: Self::Fc2Slab, b: &Self::Fc2BiasDm, l: usize, input: &Ffn32<Self>, res: &Hidden32<Self>, pf: impl FnOnce(&mut Device) -> N) -> (Hidden32<Self>, N) {
            run_fc2_res_pairs::<Self, $pairs, N>(d, slab, b, l, input, res, pf)
        }
    };
    (@opt_pre none, $pre:expr) => {{ let () = $pre; None }};
    (@opt_pre win8_pair0, $pre:expr) => { Some($pre) };
}

macro_rules! impl_frontend_span {
    ($($name:ident => ($chunks:ty, $win:ty)),+ $(,)?) => {
        $(
            pub struct $name;
            impl FrontendSpan for $name {
                type Chunks = $chunks;
                type Window = $win;
            }
        )+
    };
}

impl_window_span!(
    name = Win1, windows = 1, wins = Wins1, rows = Rows128, ln_batch = Wins1,
    attn_sl = m![Head8, 1 # 8, Wins1, QGroups4],
    conv_out_slab = ConvOut1WeightDm, qkv_slab = Qkv1WeightDm, out_slab = OutProj1WeightDm,
    fc1_slab = Fc11WeightDm, fc2_slab = Fc21WeightDm, l1_slab = Linear11WeightDm, l2_slab = Linear21WeightDm,
    qkv_bias = Qkv1BiasLayersDm, out_bias = Out1BiasLayersDm, fc1_bias = Fc11BiasLayersDm, fc2_bias = Fc21BiasLayersDm,
    qkv_pre = (), attn_pre = (Fc11WeightDm, OutProj1ResDm), fc1_pre = (),
    stage_conv_out = (m![Width / 512, Flat / 64, Width % 512 / 256, Width % 256, Flat % 64]),
    stage_qkv = (m![Qkv3072 / 384, Width / 32, Qkv3072 % 384 / 192, Qkv3072 % 192, Width % 32]),
    stage_out = (m![Width / 512, Inner / 32, Width % 512 / 256, Width % 256 / 128, Width % 128, Inner % 32]),
    stage_fc2 = (m![Width / 512, Intermediate / 32, Width % 512 / 256, Width % 256, Intermediate % 32]),
    stage_l1 = (m![Projected / 256, Width / 32, Projected % 256 / 64, Projected % 64, Width % 32]),
    stage_l2 = (m![Text / 512, Projected / 32, Text % 512 / 256, Text % 256, Projected % 32]),
    mode = single, preload_in0 = none,
    preload_after_v = (d, fc1, residual => {
        let mut fc1_slab: Fc11WeightDm = DmTensor::new();
        stage_fc1_w1_half(d, fc1, &mut fc1_slab, 0);
        stage_fc1_w1_quarter(d, fc1, &mut fc1_slab, 2);
        let res_v: HbmTensorView<'_, bf16, Chip, m![Width / 32, WinHalves, Tile64, Width % 32]> =
            unsafe { residual.view().reshape() };
        (fc1_slab, res_v.to_dm(&mut d.tdma))
    }),
    run_out = (d, slab, bias_dm, layer_idx, input, attn_pre, fc1 => {
        let (mut fc1_slab, res_dm) = attn_pre;
        let (out, ()) = run_out_proj_res_w1(d, slab, bias_dm, layer_idx, input, res_dm, |d| {
            stage_fc1_w1_quarter(d, fc1, &mut fc1_slab, 3);
        });
        (out, fc1_slab)
    }),
    run_l1 = (d, proj, slab, input, pf => run_linear1_gelu_w1(d, proj, slab, input, pf)),
    run_l2 = (d, proj, slab, input => run_linear2_out_w1(d, proj, slab, input)),
);

impl_window_span!(
    name = Win2, windows = 2, wins = Wins2, rows = Rows256, ln_batch = Wins2,
    attn_sl = m![Head8, 1 # 4, Wins2, QGroups4],
    conv_out_slab = ConvOut2WeightDm, qkv_slab = Qkv2WeightDm, out_slab = OutProj4WeightDm,
    fc1_slab = Fc12WeightDm, fc2_slab = Fc22WeightDm, l1_slab = Linear12WeightDm, l2_slab = Linear22WeightDm,
    qkv_bias = Qkv2BiasLayersDm, out_bias = Out2BiasLayersDm, fc1_bias = Fc12BiasLayersDm, fc2_bias = Fc22BiasLayersDm,
    qkv_pre = (), attn_pre = OutProj2ResDm, fc1_pre = (),
    stage_conv_out = direct, stage_qkv = direct,
    stage_out = (m![Width / 512, Inner / 32, Width % 512 / 256, Width % 256, Inner % 32]),
    stage_fc2 = direct,
    stage_l1 = (m![Projected / 256, Width / 32, Projected % 256 / 128, Projected % 128, Width % 32]),
    stage_l2 = (m![Text / 512, Projected / 32, Text % 512 / 256, Text % 256, Projected % 32]),
    mode = pairs(Wins1), preload_in0 = none,
    preload_after_v = (d, _fc1, residual => {
        let res_v: HbmTensorView<'_, bf16, Chip, m![WinPair2, Width / 64, Width % 64 / 32, WinHalves, Tile64, Width % 32]> =
            unsafe { residual.view().reshape() };
        res_v.to_dm(&mut d.tdma)
    }),
    run_out = (d, slab, bias_dm, layer_idx, input, res_dm, fc1 => run_out_proj_res_w2(
        d, slab, bias_dm, layer_idx, input, res_dm, |d| fc1.weight.view().to_dm(&mut d.tdma),
    )),
    run_l1 = (d, proj, slab, input, pf => run_linear1_gelu_w2(d, proj, slab, input, pf)),
    run_l2 = (d, proj, slab, input => run_linear2_out_w2(d, proj, slab, input)),
);

impl_window_span!(
    name = Win4, windows = 4, wins = Wins4, rows = Rows512, ln_batch = Wins4,
    attn_sl = m![Head8, 1 # 2, Wins4, QGroups4],
    conv_out_slab = ConvOut2WeightDm, qkv_slab = Qkv2WeightDm, out_slab = OutProj4WeightDm,
    fc1_slab = Fc12WeightDm, fc2_slab = Fc22WeightDm, l1_slab = Linear14WeightDm, l2_slab = Linear24WeightDm,
    qkv_bias = Qkv2BiasLayersDm, out_bias = Out4BiasLayersDm, fc1_bias = Fc12BiasLayersDm, fc2_bias = Fc22BiasLayersDm,
    qkv_pre = (), attn_pre = OutProj4ResDm, fc1_pre = (),
    stage_conv_out = direct, stage_qkv = direct,
    stage_out = (m![Width / 512, Inner / 32, Width % 512 / 256, Width % 256, Inner % 32]),
    stage_fc2 = direct, stage_l1 = direct, stage_l2 = direct,
    mode = pairs(Wins2), preload_in0 = none,
    preload_after_v = (d, _fc1, residual => {
        let res_v: HbmTensorView<'_, bf16, Chip, m![WinQuad4, Width / 128, Width % 128 / 32, WinKeys, Width % 32]> =
            unsafe { residual.view().reshape() };
        res_v.to_dm(&mut d.tdma)
    }),
    run_out = (d, slab, bias_dm, layer_idx, input, res_dm, fc1 => run_out_proj_res_quads::<Self, Wins1, _>(
        d, slab, bias_dm, layer_idx, input, res_dm, |d| fc1.weight.view().to_dm(&mut d.tdma),
    )),
    run_l1 = (d, proj, slab, input, pf => run_linear1_gelu_quads::<Self, Wins1, N>(d, proj, slab, input, pf)),
    run_l2 = (d, proj, slab, input => run_linear2_out_quads::<Self, Wins1>(d, proj, slab, input)),
);

impl_window_span!(
    name = Win8, windows = 8, wins = Wins8, rows = Rows1024, ln_batch = Wins4,
    attn_sl = m![Head8, Wins8, QGroups4],
    conv_out_slab = ConvOut2WeightDm, qkv_slab = Qkv2WeightDm, out_slab = OutProj8WeightDm,
    fc1_slab = Fc12WeightDm, fc2_slab = Fc22WeightDm, l1_slab = Linear14WeightDm, l2_slab = Linear24WeightDm,
    qkv_bias = Qkv2BiasLayersDm, out_bias = Out8BiasLayersDm, fc1_bias = Fc12BiasLayersDm, fc2_bias = Fc22BiasLayersDm,
    qkv_pre = Qkv2InDm, attn_pre = OutProj8ResDm, fc1_pre = Fc12InDm,
    stage_conv_out = direct, stage_qkv = direct, stage_out = direct,
    stage_fc2 = direct, stage_l1 = direct, stage_l2 = direct,
    mode = pairs(Wins4), preload_in0 = win8_pair0,
    preload_after_v = (d, _fc1, residual => {
        let res_v: HbmTensorView<'_, bf16, Chip, m![Wins8, Width / 256, Width % 256 / 32, WinKeys, Width % 32]> =
            unsafe { residual.view().reshape() };
        res_v.to_dm(&mut d.tdma)
    }),
    run_out = (d, slab, bias_dm, layer_idx, input, res_dm, fc1 => run_out_proj_res_w8(
        d, slab, bias_dm, layer_idx, input, res_dm, |d| fc1.weight.view().to_dm(&mut d.tdma),
    )),
    run_l1 = (d, proj, slab, input, pf => run_linear1_gelu_quads::<Self, Wins2, N>(d, proj, slab, input, pf)),
    run_l2 = (d, proj, slab, input => run_linear2_out_quads::<Self, Wins2>(d, proj, slab, input)),
);

impl_frontend_span!(
    Front8 => (Chunks8, Win1),
    Front16 => (Chunks16, Win2),
    Front32 => (Chunks32, Win4),
    Front64 => (Chunks64, Win8),
);
