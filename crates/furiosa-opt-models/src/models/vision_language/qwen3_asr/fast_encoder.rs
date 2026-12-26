//! Single-launch 8-PE (`#[device(chip = 1)]`, 2 clusters = 512 slices) fused Audio Encoder for
//! `Qwen/Qwen3-ASR-1.7B-hf`:
//! - [`FastAsrFrontendLaunch`]: 256-slice `p3` + double-buffered `conv2d1` + double-buffered
//!   4-time-parallel (`T4 x O2 x K32`) 64-byte-packet `conv2d2`/`conv2d3` + O-cluster-split
//!   `conv_out` + fused chunk compaction & sinusoidal positions -> `Hidden32<W>`.
//! - [`FastAsrTowerLaunch`]: all 24 bidirectional-attention transformer layers (in-DM `Hidden32`
//!   `LayerNorm`, O-cluster-split 1x-weight-traffic `KS=32` 64-byte-packet `qkv`/`out_proj+res`/
//!   `fc1+Gelu2x`/`fc2+res` with cross-op weight prefetch, 0-transpose 1-pass all-windows-parallel
//!   attention) + `ln_post` + `linear_1+Gelu2x` + `linear_2` -> row-major `[W::Rows, 2048]` BF16.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;

use crate::load::{Checkpoint, Context, Load, LoadError};

use crate::ops::linear::kernel::{Contraction, Rounded};

use crate::tensor::parallel::Chip;

axes![
    // Frontend axes
    Mel = 128,
    Mel102 = 102,
    Mel100 = 100,
    Pair2 = 2,
    TimeTap = 2,
    FreqPair = 2,
    T50 = 50,
    T51 = 51,
    T64 = 64,
    Pairs32 = 32,
    T40 = 40,
    Pairs20 = 20,
    T16 = 16,
    Chunk8 = 8,
    Chunk4 = 4,
    Tap3 = 3,
    Tap9 = 9,
    Freq64 = 64,
    Freq32 = 32,
    Freq16 = 16,
    Patch16 = 16,
    ConvIn = 512,
    ConvCh = 512,
    FlatIn = 4608,
    Row32 = 32,
    Row64 = 64,
    Row128 = 128,
    Flat = 8192,
    Phases16 = 16,
    // Chunk counts (all multiples of 8)
    Chunks8 = 8,
    Chunks16 = 16,
    Chunks32 = 32,
    Chunks64 = 64,
    // Tower + Projector axes
    Tile64 = 64,
    Tile32 = 32,
    Tile16 = 16,
    Tile8 = 8,
    QGroups4 = 4,
    QGroups8 = 8,
    QGroups16 = 16,
    WinHalves = 2,
    WinQuads = 4,
    WinPair2 = 2,
    WinQuad4 = 4,
    WinKeys = 128,
    Width = 1024,
    Inner = 1024,
    Projected = 1024,
    Qkv3072 = 3072,
    Qkv3 = 3,
    HeadCl = 2,
    Head8 = 8,
    Head64 = 64,
    Intermediate = 4096,
    Text = 2048,
    Layers24 = 24,
    LnGroups32 = 32,
    Ln4 = 4,
    // Window / row counts
    Wins1 = 1,
    Wins2 = 2,
    Wins4 = 4,
    Wins8 = 8,
    Rows128 = 128,
    Rows256 = 256,
    Rows512 = 512,
    Rows1024 = 1024
];

pub const LAYERS: usize = 24;

pub const CHUNK_FRAMES: usize = 100;

pub const CHUNK_OUT_ROWS: usize = 13;

pub const WINDOW_CHUNKS: usize = 8;

pub const WINDOW_FRAMES: usize = WINDOW_CHUNKS * CHUNK_FRAMES;

pub const WINDOW_ROWS: usize = 128;

const STORED_CH: usize = 480;

const LN_EPS: f32 = 1e-5_f32;

const _: () = assert!(FlatIn::SIZE == Tap9::SIZE * ConvIn::SIZE);

const _: () = assert!(Layers24::SIZE == LAYERS);

const _: () = assert!(Flat::SIZE == Freq16::SIZE * ConvCh::SIZE);

const _: () = assert!(Width::SIZE == HeadCl::SIZE * Head8::SIZE * Head64::SIZE);

const _: () = assert!(Qkv3072::SIZE == HeadCl::SIZE * Head8::SIZE * Qkv3::SIZE * Head64::SIZE);

const _: () = assert!(WinKeys::SIZE == QGroups4::SIZE * Tile32::SIZE);

const _: () = assert!(WinKeys::SIZE == QGroups8::SIZE * Tile16::SIZE);

const _: () = assert!(WinKeys::SIZE == QGroups16::SIZE * Tile8::SIZE);

const _: () = assert!(WinKeys::SIZE == WinQuads::SIZE * Tile32::SIZE);

const _: () = assert!(Mel100::SIZE == T50::SIZE * Pair2::SIZE);

const _: () = assert!(Mel102::SIZE == T51::SIZE * Pair2::SIZE);

const _: () = assert!(T64::SIZE == Pairs32::SIZE * TimeTap::SIZE);

const _: () = assert!(T40::SIZE == Pairs20::SIZE * TimeTap::SIZE);

const _: () = assert!(Row128::SIZE == Chunk4::SIZE * Freq32::SIZE);

const _: () = assert!(Row64::SIZE == Chunk4::SIZE * Freq16::SIZE);

#[derive(Clone, Debug)]
pub struct ChunkGroups8<C>(PhantomData<C>);

impl<C: AxisName> AxisName for ChunkGroups8<C> {
    const NAME: Ident = Ident::new("ChunkGroups8");
    const SIZE: usize = {
        assert!(C::SIZE.is_multiple_of(8));
        C::SIZE / 8
    };
}

type CG8<C> = Symbol<ChunkGroups8<C>>;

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

    fn stage_conv_out(
        device: &mut Device,
        proj: &PackedLinear<Flat, Width, 512, 64>,
    ) -> Self::ConvOutSlab;

    fn run_conv_out(
        device: &mut Device,
        slab: Self::ConvOutSlab,
        input: &HbmTensor<bf16, Chip, m![{ Symbol<Self::Rows> }, Flat]>,
    ) -> Hidden32<Self>;

    fn stage_qkv_biases(
        device: &mut Device,
        b: &HbmTensor<bf16, Chip, m![Qkv3072 / 192, Layers24, Qkv3072 % 192]>,
    ) -> Self::QkvBiasDm;
    fn stage_out_biases(
        device: &mut Device,
        b: &HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
    ) -> Self::OutBiasDm;
    fn stage_fc1_biases(
        device: &mut Device,
        b: &HbmTensor<bf16, Chip, m![Intermediate / 128, Layers24, Intermediate % 128]>,
    ) -> Self::Fc1BiasDm;
    fn stage_fc2_biases(
        device: &mut Device,
        b: &HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
    ) -> Self::Fc2BiasDm;

    fn preload_qkv_in0(
        device: &mut Device,
        input: &HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Symbol<Self::Wins> }, Width / 32, WinKeys, Width % 32],
        >,
    ) -> Self::QkvPreIn;

    fn preload_fc1_in0(
        device: &mut Device,
        input: &HbmTensorView<
            '_,
            bf16,
            Chip,
            m![{ Symbol<Self::Wins> }, Width / 32, WinKeys, Width % 32],
        >,
    ) -> Self::Fc1PreIn;

    fn preload_after_attn_v(
        device: &mut Device,
        fc1: &PackedLinear<Width, Intermediate, 512, 32>,
        residual: &Hidden32<Self>,
    ) -> Self::AttnPre;

    fn stage_qkv(
        device: &mut Device,
        proj: &PackedLinear<Width, Qkv3072, 384, 32>,
    ) -> Self::QkvSlab;

    fn run_qkv<N>(
        device: &mut Device,
        slab: Self::QkvSlab,
        bias_dm: &Self::QkvBiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        pre_in0: Self::QkvPreIn,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Qkv3Hbm<Self>, N);

    fn stage_out_proj(
        device: &mut Device,
        proj: &PackedLinear<Inner, Width, 512, 32>,
    ) -> Self::OutSlab;

    fn run_out_proj_res(
        device: &mut Device,
        slab: Self::OutSlab,
        bias_dm: &Self::OutBiasDm,
        layer_idx: usize,
        input: &HeadMajor32<Self, Inner>,
        attn_pre: Self::AttnPre,
        fc1: &PackedLinear<Width, Intermediate, 512, 32>,
    ) -> (Hidden32<Self>, Self::Fc1Slab);

    fn run_fc1_gelu<N>(
        device: &mut Device,
        slab: Self::Fc1Slab,
        bias_dm: &Self::Fc1BiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        pre_in0: Self::Fc1PreIn,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Ffn32<Self>, N);

    fn stage_fc2(
        device: &mut Device,
        proj: &PackedLinear<Intermediate, Width, 512, 32>,
    ) -> Self::Fc2Slab;

    fn run_fc2_res<N>(
        device: &mut Device,
        slab: Self::Fc2Slab,
        bias_dm: &Self::Fc2BiasDm,
        layer_idx: usize,
        input: &Ffn32<Self>,
        residual: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Hidden32<Self>, N);

    fn stage_linear1(
        device: &mut Device,
        proj: &PackedLinear<Width, Projected, 256, 32>,
    ) -> Self::Linear1Slab;

    fn run_linear1_gelu<N>(
        device: &mut Device,
        proj: &PackedLinear<Width, Projected, 256, 32>,
        slab: Self::Linear1Slab,
        input: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Proj32<Self>, N);

    fn stage_linear2(
        device: &mut Device,
        proj: &PackedLinear<Projected, Text, 512, 32>,
    ) -> Self::Linear2Slab;

    fn run_linear2(
        device: &mut Device,
        proj: &PackedLinear<Projected, Text, 512, 32>,
        slab: Self::Linear2Slab,
        input: &Proj32<Self>,
    ) -> HbmTensor<bf16, Chip, m![{ Symbol<Self::Rows> }, Text]>;
}

macro_rules! impl_win_stage_biases {
    () => {
        fn stage_qkv_biases(
            device: &mut Device,
            b: &HbmTensor<bf16, Chip, m![Qkv3072 / 192, Layers24, Qkv3072 % 192]>,
        ) -> Self::QkvBiasDm {
            b.to_dm(&mut device.tdma)
        }
        fn stage_out_biases(
            device: &mut Device,
            b: &HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
        ) -> Self::OutBiasDm {
            b.to_dm(&mut device.tdma)
        }
        fn stage_fc1_biases(
            device: &mut Device,
            b: &HbmTensor<bf16, Chip, m![Intermediate / 128, Layers24, Intermediate % 128]>,
        ) -> Self::Fc1BiasDm {
            b.to_dm(&mut device.tdma)
        }
        fn stage_fc2_biases(
            device: &mut Device,
            b: &HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
        ) -> Self::Fc2BiasDm {
            b.to_dm(&mut device.tdma)
        }
    };
}

#[derive(Clone, Debug)]
pub struct Win1;

impl WindowSpan for Win1 {
    type Wins = Wins1;
    type Rows = Rows128;
    type LnBatch = Wins1;
    type AttnQGroups = QGroups4;
    type AttnTile = Tile32;
    type AttnSl = m![Head8, 1 # 8, Wins1, QGroups4];
    type ConvOutSlab = ConvOut1WeightDm;
    type QkvSlab = Qkv1WeightDm;
    type OutSlab = OutProj1WeightDm;
    type Fc1Slab = Fc11WeightDm;
    type Fc2Slab = Fc21WeightDm;
    type Linear1Slab = Linear11WeightDm;
    type Linear2Slab = Linear21WeightDm;
    type QkvBiasDm = Qkv1BiasLayersDm;
    type OutBiasDm = Out1BiasLayersDm;
    type Fc1BiasDm = Fc11BiasLayersDm;
    type Fc2BiasDm = Fc21BiasLayersDm;
    type QkvPreIn = ();
    type AttnPre = (Fc11WeightDm, OutProj1ResDm);
    type Fc1PreIn = ();
    const WINDOWS: usize = 1;

    fn stage_conv_out(
        device: &mut Device,
        proj: &PackedLinear<Flat, Width, 512, 64>,
    ) -> Self::ConvOutSlab {
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                Width / 512,
                Flat / 64,
                Width % 512 / 256,
                Width % 256,
                Flat % 64
            ],
        > = unsafe { proj.weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    }

    fn run_conv_out(
        device: &mut Device,
        slab: Self::ConvOutSlab,
        input: &HbmTensor<bf16, Chip, m![Rows128, Flat]>,
    ) -> Hidden32<Self> {
        run_conv_out_w1(device, slab, input)
    }

    impl_win_stage_biases!();
    fn preload_qkv_in0(
        _: &mut Device,
        _: &HbmTensorView<'_, bf16, Chip, m![Wins1, Width / 32, WinKeys, Width % 32]>,
    ) {
    }
    fn preload_fc1_in0(
        _: &mut Device,
        _: &HbmTensorView<'_, bf16, Chip, m![Wins1, Width / 32, WinKeys, Width % 32]>,
    ) {
    }
    fn preload_after_attn_v(
        device: &mut Device,
        fc1: &PackedLinear<Width, Intermediate, 512, 32>,
        residual: &Hidden32<Self>,
    ) -> Self::AttnPre {
        let mut fc1_slab: Fc11WeightDm = DmTensor::new();
        // With PE-spread `AttnSl`, `v_dm` drops to ~2k leaving ~15k idle TDMA inside `attend`:
        // preload 3/4 of `fc1` (Half 0 + Quarter 2 = 6 MB) + `out_proj` `res_dm` (256 KB) here!
        stage_fc1_w1_half(device, fc1, &mut fc1_slab, 0);
        stage_fc1_w1_quarter(device, fc1, &mut fc1_slab, 2);
        let res_v: HbmTensorView<'_, bf16, Chip, m![Width / 32, WinHalves, Tile64, Width % 32]> =
            unsafe { residual.view().reshape() };
        let res_dm: OutProj1ResDm = res_v.to_dm(&mut device.tdma);
        (fc1_slab, res_dm)
    }

    fn stage_qkv(
        device: &mut Device,
        proj: &PackedLinear<Width, Qkv3072, 384, 32>,
    ) -> Self::QkvSlab {
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                Qkv3072 / 384,
                Width / 32,
                Qkv3072 % 384 / 192,
                Qkv3072 % 192,
                Width % 32
            ],
        > = unsafe { proj.weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    }

    fn run_qkv<N>(
        device: &mut Device,
        slab: Self::QkvSlab,
        bias_dm: &Self::QkvBiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        _: (),
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Qkv3Hbm<Self>, N) {
        run_qkv_w1(device, slab, bias_dm, layer_idx, input, prefetch)
    }

    fn stage_out_proj(
        device: &mut Device,
        proj: &PackedLinear<Inner, Width, 512, 32>,
    ) -> Self::OutSlab {
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                Width / 512,
                Inner / 32,
                Width % 512 / 256,
                Width % 256 / 128,
                Width % 128,
                Inner % 32
            ],
        > = unsafe { proj.weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    }

    fn run_out_proj_res(
        device: &mut Device,
        slab: Self::OutSlab,
        bias_dm: &Self::OutBiasDm,
        layer_idx: usize,
        input: &HeadMajor32<Self, Inner>,
        attn_pre: Self::AttnPre,
        fc1: &PackedLinear<Width, Intermediate, 512, 32>,
    ) -> (Hidden32<Self>, Self::Fc1Slab) {
        let (mut fc1_slab, res_dm) = attn_pre;
        let (out, ()) = run_out_proj_res_w1(device, slab, bias_dm, layer_idx, input, res_dm, |d| {
            // Only the final 1/4 of `fc1` (2 MB = 3.5k cyc) -> 100% hidden in `out_proj`'s 5.7k compute!
            stage_fc1_w1_quarter(d, fc1, &mut fc1_slab, 3);
        });
        (out, fc1_slab)
    }

    fn run_fc1_gelu<N>(
        device: &mut Device,
        slab: Self::Fc1Slab,
        bias_dm: &Self::Fc1BiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        _: (),
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Ffn32<Self>, N) {
        run_fc1_gelu_w1(device, slab, bias_dm, layer_idx, input, prefetch)
    }

    fn stage_fc2(
        device: &mut Device,
        proj: &PackedLinear<Intermediate, Width, 512, 32>,
    ) -> Self::Fc2Slab {
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                Width / 512,
                Intermediate / 32,
                Width % 512 / 256,
                Width % 256,
                Intermediate % 32
            ],
        > = unsafe { proj.weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    }

    fn run_fc2_res<N>(
        device: &mut Device,
        slab: Self::Fc2Slab,
        bias_dm: &Self::Fc2BiasDm,
        layer_idx: usize,
        input: &Ffn32<Self>,
        residual: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Hidden32<Self>, N) {
        run_fc2_res_w1(device, slab, bias_dm, layer_idx, input, residual, prefetch)
    }

    fn stage_linear1(
        device: &mut Device,
        proj: &PackedLinear<Width, Projected, 256, 32>,
    ) -> Self::Linear1Slab {
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                Projected / 256,
                Width / 32,
                Projected % 256 / 64,
                Projected % 64,
                Width % 32
            ],
        > = unsafe { proj.weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    }

    fn run_linear1_gelu<N>(
        device: &mut Device,
        proj: &PackedLinear<Width, Projected, 256, 32>,
        slab: Self::Linear1Slab,
        input: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Proj32<Self>, N) {
        run_linear1_gelu_w1(device, proj, slab, input, prefetch)
    }

    fn stage_linear2(
        device: &mut Device,
        proj: &PackedLinear<Projected, Text, 512, 32>,
    ) -> Self::Linear2Slab {
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                Text / 512,
                Projected / 32,
                Text % 512 / 256,
                Text % 256,
                Projected % 32
            ],
        > = unsafe { proj.weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    }

    fn run_linear2(
        device: &mut Device,
        proj: &PackedLinear<Projected, Text, 512, 32>,
        slab: Self::Linear2Slab,
        input: &Proj32<Self>,
    ) -> HbmTensor<bf16, Chip, m![{ Symbol<Self::Rows> }, Text]> {
        run_linear2_out_w1(device, proj, slab, input)
    }
}

#[derive(Clone, Debug)]
pub struct Win2;

impl WindowSpan for Win2 {
    type Wins = Wins2;
    type Rows = Rows256;
    type LnBatch = Wins2;
    type AttnQGroups = QGroups4;
    type AttnTile = Tile32;
    type AttnSl = m![Head8, 1 # 4, Wins2, QGroups4];
    type ConvOutSlab = ConvOut2WeightDm;
    type QkvSlab = Qkv2WeightDm;
    type OutSlab = OutProj4WeightDm;
    type Fc1Slab = Fc12WeightDm;
    type Fc2Slab = Fc22WeightDm;
    type Linear1Slab = Linear12WeightDm;
    type Linear2Slab = Linear22WeightDm;
    type QkvBiasDm = Qkv2BiasLayersDm;
    type OutBiasDm = Out2BiasLayersDm;
    type Fc1BiasDm = Fc12BiasLayersDm;
    type Fc2BiasDm = Fc22BiasLayersDm;
    type QkvPreIn = ();
    type AttnPre = OutProj2ResDm;
    type Fc1PreIn = ();
    const WINDOWS: usize = 2;

    fn stage_conv_out(
        device: &mut Device,
        proj: &PackedLinear<Flat, Width, 512, 64>,
    ) -> Self::ConvOutSlab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_conv_out(
        device: &mut Device,
        slab: Self::ConvOutSlab,
        input: &HbmTensor<bf16, Chip, m![Rows256, Flat]>,
    ) -> Hidden32<Self> {
        run_conv_out_pairs::<Self, Wins1>(device, slab, input)
    }

    impl_win_stage_biases!();
    fn preload_qkv_in0(
        _: &mut Device,
        _: &HbmTensorView<'_, bf16, Chip, m![Wins2, Width / 32, WinKeys, Width % 32]>,
    ) {
    }
    fn preload_fc1_in0(
        _: &mut Device,
        _: &HbmTensorView<'_, bf16, Chip, m![Wins2, Width / 32, WinKeys, Width % 32]>,
    ) {
    }
    fn preload_after_attn_v(
        device: &mut Device,
        _: &PackedLinear<Width, Intermediate, 512, 32>,
        residual: &Hidden32<Self>,
    ) -> Self::AttnPre {
        let res_v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                WinPair2,
                Width / 64,
                Width % 64 / 32,
                WinHalves,
                Tile64,
                Width % 32
            ],
        > = unsafe { residual.view().reshape() };
        res_v.to_dm(&mut device.tdma)
    }

    fn stage_qkv(
        device: &mut Device,
        proj: &PackedLinear<Width, Qkv3072, 384, 32>,
    ) -> Self::QkvSlab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_qkv<N>(
        device: &mut Device,
        slab: Self::QkvSlab,
        bias_dm: &Self::QkvBiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        _: (),
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Qkv3Hbm<Self>, N) {
        run_qkv_pairs::<Self, Wins1, N>(device, slab, bias_dm, layer_idx, input, None, prefetch)
    }

    fn stage_out_proj(
        device: &mut Device,
        proj: &PackedLinear<Inner, Width, 512, 32>,
    ) -> Self::OutSlab {
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                Width / 512,
                Inner / 32,
                Width % 512 / 256,
                Width % 256,
                Inner % 32
            ],
        > = unsafe { proj.weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    }

    fn run_out_proj_res(
        device: &mut Device,
        slab: Self::OutSlab,
        bias_dm: &Self::OutBiasDm,
        layer_idx: usize,
        input: &HeadMajor32<Self, Inner>,
        res_dm: Self::AttnPre,
        fc1: &PackedLinear<Width, Intermediate, 512, 32>,
    ) -> (Hidden32<Self>, Self::Fc1Slab) {
        run_out_proj_res_w2(device, slab, bias_dm, layer_idx, input, res_dm, |d| {
            fc1.weight.view().to_dm(&mut d.tdma)
        })
    }

    fn run_fc1_gelu<N>(
        device: &mut Device,
        slab: Self::Fc1Slab,
        bias_dm: &Self::Fc1BiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        _: (),
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Ffn32<Self>, N) {
        run_fc1_gelu_pairs::<Self, Wins1, N>(
            device, slab, bias_dm, layer_idx, input, None, prefetch,
        )
    }

    fn stage_fc2(
        device: &mut Device,
        proj: &PackedLinear<Intermediate, Width, 512, 32>,
    ) -> Self::Fc2Slab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_fc2_res<N>(
        device: &mut Device,
        slab: Self::Fc2Slab,
        bias_dm: &Self::Fc2BiasDm,
        layer_idx: usize,
        input: &Ffn32<Self>,
        residual: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Hidden32<Self>, N) {
        run_fc2_res_pairs::<Self, Wins1, N>(
            device, slab, bias_dm, layer_idx, input, residual, prefetch,
        )
    }

    fn stage_linear1(
        device: &mut Device,
        proj: &PackedLinear<Width, Projected, 256, 32>,
    ) -> Self::Linear1Slab {
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                Projected / 256,
                Width / 32,
                Projected % 256 / 128,
                Projected % 128,
                Width % 32
            ],
        > = unsafe { proj.weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    }

    fn run_linear1_gelu<N>(
        device: &mut Device,
        proj: &PackedLinear<Width, Projected, 256, 32>,
        slab: Self::Linear1Slab,
        input: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Proj32<Self>, N) {
        run_linear1_gelu_w2(device, proj, slab, input, prefetch)
    }

    fn stage_linear2(
        device: &mut Device,
        proj: &PackedLinear<Projected, Text, 512, 32>,
    ) -> Self::Linear2Slab {
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                Text / 512,
                Projected / 32,
                Text % 512 / 256,
                Text % 256,
                Projected % 32
            ],
        > = unsafe { proj.weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    }

    fn run_linear2(
        device: &mut Device,
        proj: &PackedLinear<Projected, Text, 512, 32>,
        slab: Self::Linear2Slab,
        input: &Proj32<Self>,
    ) -> HbmTensor<bf16, Chip, m![{ Symbol<Self::Rows> }, Text]> {
        run_linear2_out_w2(device, proj, slab, input)
    }
}

#[derive(Clone, Debug)]
pub struct Win4;

impl WindowSpan for Win4 {
    type Wins = Wins4;
    type Rows = Rows512;
    type LnBatch = Wins4;
    type AttnQGroups = QGroups4;
    type AttnTile = Tile32;
    type AttnSl = m![Head8, 1 # 2, Wins4, QGroups4];
    type ConvOutSlab = ConvOut2WeightDm;
    type QkvSlab = Qkv2WeightDm;
    type OutSlab = OutProj4WeightDm;
    type Fc1Slab = Fc12WeightDm;
    type Fc2Slab = Fc22WeightDm;
    type Linear1Slab = Linear14WeightDm;
    type Linear2Slab = Linear24WeightDm;
    type QkvBiasDm = Qkv2BiasLayersDm;
    type OutBiasDm = Out4BiasLayersDm;
    type Fc1BiasDm = Fc12BiasLayersDm;
    type Fc2BiasDm = Fc22BiasLayersDm;
    type QkvPreIn = ();
    type AttnPre = OutProj4ResDm;
    type Fc1PreIn = ();
    const WINDOWS: usize = 4;

    fn stage_conv_out(
        device: &mut Device,
        proj: &PackedLinear<Flat, Width, 512, 64>,
    ) -> Self::ConvOutSlab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_conv_out(
        device: &mut Device,
        slab: Self::ConvOutSlab,
        input: &HbmTensor<bf16, Chip, m![Rows512, Flat]>,
    ) -> Hidden32<Self> {
        run_conv_out_pairs::<Self, Wins2>(device, slab, input)
    }

    impl_win_stage_biases!();
    fn preload_qkv_in0(
        _: &mut Device,
        _: &HbmTensorView<'_, bf16, Chip, m![Wins4, Width / 32, WinKeys, Width % 32]>,
    ) {
    }
    fn preload_fc1_in0(
        _: &mut Device,
        _: &HbmTensorView<'_, bf16, Chip, m![Wins4, Width / 32, WinKeys, Width % 32]>,
    ) {
    }
    fn preload_after_attn_v(
        device: &mut Device,
        _: &PackedLinear<Width, Intermediate, 512, 32>,
        residual: &Hidden32<Self>,
    ) -> Self::AttnPre {
        let res_v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![WinQuad4, Width / 128, Width % 128 / 32, WinKeys, Width % 32],
        > = unsafe { residual.view().reshape() };
        res_v.to_dm(&mut device.tdma)
    }

    fn stage_qkv(
        device: &mut Device,
        proj: &PackedLinear<Width, Qkv3072, 384, 32>,
    ) -> Self::QkvSlab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_qkv<N>(
        device: &mut Device,
        slab: Self::QkvSlab,
        bias_dm: &Self::QkvBiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        _: (),
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Qkv3Hbm<Self>, N) {
        run_qkv_pairs::<Self, Wins2, N>(device, slab, bias_dm, layer_idx, input, None, prefetch)
    }

    fn stage_out_proj(
        device: &mut Device,
        proj: &PackedLinear<Inner, Width, 512, 32>,
    ) -> Self::OutSlab {
        let v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![
                Width / 512,
                Inner / 32,
                Width % 512 / 256,
                Width % 256,
                Inner % 32
            ],
        > = unsafe { proj.weight.view().reshape() };
        v.to_dm(&mut device.tdma)
    }

    fn run_out_proj_res(
        device: &mut Device,
        slab: Self::OutSlab,
        bias_dm: &Self::OutBiasDm,
        layer_idx: usize,
        input: &HeadMajor32<Self, Inner>,
        res_dm: Self::AttnPre,
        fc1: &PackedLinear<Width, Intermediate, 512, 32>,
    ) -> (Hidden32<Self>, Self::Fc1Slab) {
        run_out_proj_res_quads::<Self, Wins1, _>(
            device,
            slab,
            bias_dm,
            layer_idx,
            input,
            res_dm,
            |d| fc1.weight.view().to_dm(&mut d.tdma),
        )
    }

    fn run_fc1_gelu<N>(
        device: &mut Device,
        slab: Self::Fc1Slab,
        bias_dm: &Self::Fc1BiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        _: (),
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Ffn32<Self>, N) {
        run_fc1_gelu_pairs::<Self, Wins2, N>(
            device, slab, bias_dm, layer_idx, input, None, prefetch,
        )
    }

    fn stage_fc2(
        device: &mut Device,
        proj: &PackedLinear<Intermediate, Width, 512, 32>,
    ) -> Self::Fc2Slab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_fc2_res<N>(
        device: &mut Device,
        slab: Self::Fc2Slab,
        bias_dm: &Self::Fc2BiasDm,
        layer_idx: usize,
        input: &Ffn32<Self>,
        residual: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Hidden32<Self>, N) {
        run_fc2_res_pairs::<Self, Wins2, N>(
            device, slab, bias_dm, layer_idx, input, residual, prefetch,
        )
    }

    fn stage_linear1(
        device: &mut Device,
        proj: &PackedLinear<Width, Projected, 256, 32>,
    ) -> Self::Linear1Slab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_linear1_gelu<N>(
        device: &mut Device,
        proj: &PackedLinear<Width, Projected, 256, 32>,
        slab: Self::Linear1Slab,
        input: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Proj32<Self>, N) {
        run_linear1_gelu_quads::<Self, Wins1, N>(device, proj, slab, input, prefetch)
    }

    fn stage_linear2(
        device: &mut Device,
        proj: &PackedLinear<Projected, Text, 512, 32>,
    ) -> Self::Linear2Slab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_linear2(
        device: &mut Device,
        proj: &PackedLinear<Projected, Text, 512, 32>,
        slab: Self::Linear2Slab,
        input: &Proj32<Self>,
    ) -> HbmTensor<bf16, Chip, m![{ Symbol<Self::Rows> }, Text]> {
        run_linear2_out_quads::<Self, Wins1>(device, proj, slab, input)
    }
}

#[derive(Clone, Debug)]
pub struct Win8;

impl WindowSpan for Win8 {
    type Wins = Wins8;
    type Rows = Rows1024;
    type LnBatch = Wins4;
    type AttnQGroups = QGroups4;
    type AttnTile = Tile32;
    type AttnSl = m![Head8, Wins8, QGroups4];
    type ConvOutSlab = ConvOut2WeightDm;
    type QkvSlab = Qkv2WeightDm;
    type OutSlab = OutProj8WeightDm;
    type Fc1Slab = Fc12WeightDm;
    type Fc2Slab = Fc22WeightDm;
    type Linear1Slab = Linear14WeightDm;
    type Linear2Slab = Linear24WeightDm;
    type QkvBiasDm = Qkv2BiasLayersDm;
    type OutBiasDm = Out8BiasLayersDm;
    type Fc1BiasDm = Fc12BiasLayersDm;
    type Fc2BiasDm = Fc22BiasLayersDm;
    type QkvPreIn = Qkv2InDm;
    type AttnPre = OutProj8ResDm;
    type Fc1PreIn = Fc12InDm;
    const WINDOWS: usize = 8;

    fn stage_conv_out(
        device: &mut Device,
        proj: &PackedLinear<Flat, Width, 512, 64>,
    ) -> Self::ConvOutSlab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_conv_out(
        device: &mut Device,
        slab: Self::ConvOutSlab,
        input: &HbmTensor<bf16, Chip, m![Rows1024, Flat]>,
    ) -> Hidden32<Self> {
        run_conv_out_pairs::<Self, Wins4>(device, slab, input)
    }

    impl_win_stage_biases!();

    fn preload_qkv_in0(
        device: &mut Device,
        input: &HbmTensorView<'_, bf16, Chip, m![Wins8, Width / 32, WinKeys, Width % 32]>,
    ) -> Self::QkvPreIn {
        let in_p: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![Wins4, WinPair2, Width / 32, WinKeys, Width % 32],
        > = unsafe { input.clone().reshape() };
        in_p.tile::<m![Wins4], 1, m![Wins4 = 1 # 4, WinPair2, Width / 32, WinKeys, Width % 32]>(0)
            .to_dm(&mut device.tdma)
    }

    fn preload_fc1_in0(
        device: &mut Device,
        input: &HbmTensorView<'_, bf16, Chip, m![Wins8, Width / 32, WinKeys, Width % 32]>,
    ) -> Self::Fc1PreIn {
        let in_p: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![Wins4, WinPair2, Width / 32, WinKeys, Width % 32],
        > = unsafe { input.clone().reshape() };
        in_p.tile::<m![Wins4], 1, m![Wins4 = 1 # 4, WinPair2, Width / 32, WinKeys, Width % 32]>(0)
            .to_dm(&mut device.tdma)
    }

    fn preload_after_attn_v(
        device: &mut Device,
        _: &PackedLinear<Width, Intermediate, 512, 32>,
        residual: &Hidden32<Self>,
    ) -> Self::AttnPre {
        let res_v: HbmTensorView<
            '_,
            bf16,
            Chip,
            m![Wins8, Width / 256, Width % 256 / 32, WinKeys, Width % 32],
        > = unsafe { residual.view().reshape() };
        res_v.to_dm(&mut device.tdma)
    }

    fn stage_qkv(
        device: &mut Device,
        proj: &PackedLinear<Width, Qkv3072, 384, 32>,
    ) -> Self::QkvSlab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_qkv<N>(
        device: &mut Device,
        slab: Self::QkvSlab,
        bias_dm: &Self::QkvBiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        pre_in0: Self::QkvPreIn,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Qkv3Hbm<Self>, N) {
        run_qkv_pairs::<Self, Wins4, N>(
            device,
            slab,
            bias_dm,
            layer_idx,
            input,
            Some(pre_in0),
            prefetch,
        )
    }

    fn stage_out_proj(
        device: &mut Device,
        proj: &PackedLinear<Inner, Width, 512, 32>,
    ) -> Self::OutSlab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_out_proj_res(
        device: &mut Device,
        slab: Self::OutSlab,
        bias_dm: &Self::OutBiasDm,
        layer_idx: usize,
        input: &HeadMajor32<Self, Inner>,
        res_dm: Self::AttnPre,
        fc1: &PackedLinear<Width, Intermediate, 512, 32>,
    ) -> (Hidden32<Self>, Self::Fc1Slab) {
        run_out_proj_res_w8(device, slab, bias_dm, layer_idx, input, res_dm, |d| {
            fc1.weight.view().to_dm(&mut d.tdma)
        })
    }

    fn run_fc1_gelu<N>(
        device: &mut Device,
        slab: Self::Fc1Slab,
        bias_dm: &Self::Fc1BiasDm,
        layer_idx: usize,
        input: &Hidden32<Self>,
        pre_in0: Self::Fc1PreIn,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Ffn32<Self>, N) {
        run_fc1_gelu_pairs::<Self, Wins4, N>(
            device,
            slab,
            bias_dm,
            layer_idx,
            input,
            Some(pre_in0),
            prefetch,
        )
    }

    fn stage_fc2(
        device: &mut Device,
        proj: &PackedLinear<Intermediate, Width, 512, 32>,
    ) -> Self::Fc2Slab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_fc2_res<N>(
        device: &mut Device,
        slab: Self::Fc2Slab,
        bias_dm: &Self::Fc2BiasDm,
        layer_idx: usize,
        input: &Ffn32<Self>,
        residual: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Hidden32<Self>, N) {
        run_fc2_res_pairs::<Self, Wins4, N>(
            device, slab, bias_dm, layer_idx, input, residual, prefetch,
        )
    }

    fn stage_linear1(
        device: &mut Device,
        proj: &PackedLinear<Width, Projected, 256, 32>,
    ) -> Self::Linear1Slab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_linear1_gelu<N>(
        device: &mut Device,
        proj: &PackedLinear<Width, Projected, 256, 32>,
        slab: Self::Linear1Slab,
        input: &Hidden32<Self>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Proj32<Self>, N) {
        run_linear1_gelu_quads::<Self, Wins2, N>(device, proj, slab, input, prefetch)
    }

    fn stage_linear2(
        device: &mut Device,
        proj: &PackedLinear<Projected, Text, 512, 32>,
    ) -> Self::Linear2Slab {
        proj.weight.view().to_dm(&mut device.tdma)
    }

    fn run_linear2(
        device: &mut Device,
        proj: &PackedLinear<Projected, Text, 512, 32>,
        slab: Self::Linear2Slab,
        input: &Proj32<Self>,
    ) -> HbmTensor<bf16, Chip, m![{ Symbol<Self::Rows> }, Text]> {
        run_linear2_out_quads::<Self, Wins2>(device, proj, slab, input)
    }
}

/// Static frontend chunk-batch geometry (`C = 8, 16, 32, 64`).
pub trait FrontendSpan: Send + Sync + 'static {
    type Chunks: AxisName + Send + Sync;
    type Window: WindowSpan;
}

pub struct Front8;

impl FrontendSpan for Front8 {
    type Chunks = Chunks8;
    type Window = Win1;
}

pub struct Front16;

impl FrontendSpan for Front16 {
    type Chunks = Chunks16;
    type Window = Win2;
}

pub struct Front32;

impl FrontendSpan for Front32 {
    type Chunks = Chunks32;
    type Window = Win4;
}

pub struct Front64;

impl FrontendSpan for Front64 {
    type Chunks = Chunks64;
    type Window = Win8;
}

/// Bank-conflict-free block-contiguous hidden state: `[W::Wins, Width/32, WinKeys, Width%32]`
/// (`8 KB` linear per `(w, k_slice)` for `KS = 32` 32-way-reduce `qkv`/`fc1`/`linear_1`/`LayerNorm`
/// and single-pass `Wins8` `out_proj`!).
pub type Hidden32<W> =
    HbmTensor<bf16, Chip, m![{ Symbol<<W as WindowSpan>::Wins> }, Width / 32, WinKeys, Width % 32]>;

type Proj32<W> = HbmTensor<
    bf16,
    Chip,
    m![{ Symbol<<W as WindowSpan>::Wins> }, Projected / 32, WinKeys, Projected % 32],
>;

type Ffn32<W> = HbmTensor<
    bf16,
    Chip,
    m![{ Symbol<<W as WindowSpan>::Wins> }, Intermediate / 32, WinKeys, Intermediate % 32],
>;

pub type Qkv3Hbm<W> = HbmTensor<
    bf16,
    Chip,
    m![Qkv3072 / Head64, { Symbol<<W as WindowSpan>::Wins> }, WinKeys, Qkv3072 % Head64],
>;

pub type HeadMajor32<W, A> =
    HbmTensor<bf16, Chip, m![A / 32, { Symbol<<W as WindowSpan>::Wins> }, WinKeys, A % 32]>;

pub type ConvOut1WeightDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![Width % 512 / 256, Flat / 64],
    m![Width % 256, Flat % 64],
>;

pub type ConvOut2WeightDm =
    DmTensor<bf16, Chip, m![Width / 512], m![WinPair2, Flat / 64], m![Width % 512, Flat % 64]>;

pub type Qkv1WeightDm = DmTensor<
    bf16,
    Chip,
    m![Qkv3072 / 1536],
    m![Qkv3072 % 1536 / 384, Qkv3072 % 384 / 192, Width / 32],
    m![Qkv3072 % 192, Width % 32],
>;

pub type Qkv2WeightDm = DmTensor<
    bf16,
    Chip,
    m![Qkv3072 / 1536],
    m![WinPair2, Qkv3072 % 1536 / 384, Width / 32],
    m![Qkv3072 % 384, Width % 32],
>;

pub type Qkv2InDm = DmTensor<
    bf16,
    Chip,
    m![Qkv3072 / 1536],
    m![WinPair2, Qkv3072 % 1536 / 384, Width / 32],
    m![WinKeys, Width % 32],
>;

pub type OutProj1WeightDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![WinHalves, Width % 512 / 256, Width % 256 / 128, Inner / 32],
    m![Width % 128, Inner % 32],
>;

pub type OutProj4WeightDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![WinQuad4, Width % 512 / 256, Inner / 32],
    m![Width % 256, Inner % 32],
>;

pub type OutProj8WeightDm =
    DmTensor<bf16, Chip, m![Width / 512], m![Wins8, Inner / 32], m![Width % 512, Inner % 32]>;

pub type OutProj1ResDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![
        WinHalves,
        Width % 512 / 256,
        Width % 256 / 128,
        Width % 128 / 32,
        Tile64 / 8
    ],
    m![Tile64 % 8, Width % 32],
>;

pub type OutProj2ResDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![
        WinPair2,
        WinHalves,
        Width % 512 / 256,
        Width % 256 / 64,
        Tile64 / 8
    ],
    m![Width % 64 / 32, Tile64 % 8, Width % 32],
>;

pub type OutProj4ResDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![WinQuad4, Width % 512 / 256, Width % 256 / 128, WinKeys / 8],
    m![Width % 128 / 32, WinKeys % 8, Width % 32],
>;

pub type OutProj8ResDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![Wins8, Width % 512 / 256, WinKeys / 8],
    m![Width % 256 / 32, WinKeys % 8, Width % 32],
>;

pub type Linear11WeightDm = DmTensor<
    bf16,
    Chip,
    m![Projected / 512],
    m![Projected % 512 / 256, Projected % 256 / 64, Width / 32],
    m![Projected % 64, Width % 32],
>;

pub type Linear12WeightDm = DmTensor<
    bf16,
    Chip,
    m![Projected / 512],
    m![
        WinPair2,
        Projected % 512 / 256,
        Projected % 256 / 128,
        Width / 32
    ],
    m![Projected % 128, Width % 32],
>;

pub type Linear14WeightDm = DmTensor<
    bf16,
    Chip,
    m![Projected / 512],
    m![WinQuad4, Projected % 512 / 256, Width / 32],
    m![Projected % 256, Width % 32],
>;

pub type Linear21WeightDm = DmTensor<
    bf16,
    Chip,
    m![Text / 1024],
    m![1 # 2, Text % 1024 / 512, Text % 512 / 256, Projected / 32],
    m![Text % 256, Projected % 32],
>;

pub type Linear22WeightDm = DmTensor<
    bf16,
    Chip,
    m![Text / 1024],
    m![
        WinPair2,
        Text % 1024 / 512,
        Text % 512 / 256,
        Projected / 32
    ],
    m![Text % 256, Projected % 32],
>;

pub type Linear24WeightDm = DmTensor<
    bf16,
    Chip,
    m![Text / 1024],
    m![WinQuad4, Text % 1024 / 512, Projected / 32],
    m![Text % 512, Projected % 32],
>;

pub type Fc11WeightDm = DmTensor<
    bf16,
    Chip,
    m![Intermediate / 2048],
    m![
        Intermediate % 2048 / 512,
        Intermediate % 512 / 256,
        Width / 32
    ],
    m![Intermediate % 256, Width % 32],
>;

pub type Fc12WeightDm = DmTensor<
    bf16,
    Chip,
    m![Intermediate / 2048],
    m![WinPair2, Intermediate % 2048 / 512, Width / 32],
    m![Intermediate % 512, Width % 32],
>;

pub type Fc12InDm = DmTensor<
    bf16,
    Chip,
    m![Intermediate / 2048],
    m![WinPair2, Intermediate % 2048 / 512, Width / 32],
    m![WinKeys, Width % 32],
>;

pub type Fc21WeightDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![Width % 512 / 256, Intermediate / 32],
    m![Width % 256, Intermediate % 32],
>;

pub type Fc22WeightDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![WinPair2, Intermediate / 32],
    m![Width % 512, Intermediate % 32],
>;

pub type Qkv1BiasLayersDm = DmTensor<
    bf16,
    Chip,
    m![Qkv3072 / 1536],
    m![Qkv3072 % 1536 / 384, Qkv3072 % 384 / 192, 1 # 2, WinKeys / 8],
    m![Layers24, Qkv3072 % 192],
>;

pub type Qkv2BiasLayersDm = DmTensor<
    bf16,
    Chip,
    m![Qkv3072 / 1536],
    m![
        WinPair2,
        Qkv3072 % 1536 / 384,
        Qkv3072 % 384 / 192,
        WinKeys / 8
    ],
    m![Layers24, Qkv3072 % 192],
>;

pub type Out1BiasLayersDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![
        WinHalves,
        Width % 512 / 256,
        Width % 256 / 128,
        Width % 128 / 32,
        Tile64 / 8
    ],
    m![Layers24, Width % 32],
>;

pub type Out2BiasLayersDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![
        WinPair2,
        WinHalves,
        Width % 512 / 256,
        Width % 256 / 64,
        Tile64 / 8
    ],
    m![Width % 64 / 32, Layers24, Width % 32],
>;

pub type Out4BiasLayersDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![WinQuad4, Width % 512 / 256, Width % 256 / 128, WinKeys / 8],
    m![Width % 128 / 32, Layers24, Width % 32],
>;

pub type Out8BiasLayersDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![Wins8, Width % 512 / 256, WinKeys / 8],
    m![Width % 256 / 32, Layers24, Width % 32],
>;

pub type Fc11BiasLayersDm = DmTensor<
    bf16,
    Chip,
    m![Intermediate / 2048],
    m![
        Intermediate % 2048 / 512,
        Intermediate % 512 / 256,
        Intermediate % 256 / 128,
        WinKeys / 8
    ],
    m![Layers24, Intermediate % 128],
>;

pub type Fc12BiasLayersDm = DmTensor<
    bf16,
    Chip,
    m![Intermediate / 2048],
    m![
        WinPair2,
        Intermediate % 2048 / 512,
        Intermediate % 512 / 256,
        WinKeys / 8
    ],
    m![Intermediate % 256 / 128, Layers24, Intermediate % 128],
>;

pub type Fc21BiasLayersDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![Width % 512 / 256, Width % 256 / 32, WinKeys / 8],
    m![Layers24, Width % 32],
>;

pub type Fc22BiasLayersDm = DmTensor<
    bf16,
    Chip,
    m![Width / 512],
    m![WinPair2, Width % 512 / 64, WinKeys / 8],
    m![Width % 64 / 32, Layers24, Width % 32],
>;

// ============================================================================
// O-cluster-split (1x HBM weight traffic, KS=64 -> 16 K-quads/output for peak
// systolic efficiency + 16-way reduce!) 64-byte-packet GEMMs
// ============================================================================

#[derive(DeviceSend)]
pub struct PackedLinear<I: AxisName, O: AxisName, const NS: usize, const KS: usize> {
    pub weight: HbmTensor<bf16, Chip, m![O / { NS }, I / { KS }, O % { NS }, I % { KS }]>,
    pub bias: HbmTensor<f32, Chip, m![O]>,
}

impl<I: AxisName, O: AxisName, const NS: usize, const KS: usize> PackedLinear<I, O, NS, KS> {
    fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        let o_groups = O::SIZE / NS;
        let k_parts = I::SIZE / KS;
        let mut packed = Vec::with_capacity(O::SIZE * I::SIZE);
        for og in 0..o_groups {
            for kp in 0..k_parts {
                for ow in 0..NS {
                    let o = og * NS + ow;
                    for kw in 0..KS {
                        let i = kp * KS + kw;
                        packed.push(bf16::from_f32(coeff(o, i)));
                    }
                }
            }
        }
        // Undivided bias: applied post-`inter_slice_reduce` (`VeOrder::InterFirst`) on kept slices only.
        let biases: Vec<f32> = (0..O::SIZE).map(bias_fn).collect();
        Ok(Self {
            weight: cx.field("w", "", |cx| {
                HbmTensor::load(
                    cx,
                    HostTensor::<bf16, m![O / { NS }, I / { KS }, O % { NS }, I % { KS }]>::from_vec(
                        packed,
                    ),
                )
            })?,
            bias: cx.field("b", "", |cx| {
                HbmTensor::load(cx, HostTensor::<f32, m![O]>::from_vec(biases))
            })?,
        })
    }

    fn load_scaled(cx: &mut Context<'_>, from: &Checkpoint, scale: f32) -> Result<Self, LoadError> {
        let w = cx.field("weight", "weight", |cx| {
            cx.floats(from, &[O::SIZE, I::SIZE])
        })?;
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[O::SIZE]))?;
        Self::pack(cx, |o, i| w[o * I::SIZE + i] * scale, |o| b[o])
    }
}

/// 6a) `linear_2` for `W=1`: `NR = 128` (`256 B` contiguous row bursts, 1x weight DMA `4 MB`).
macro_rules! def_run_linear2_out_single {
    ($fn_name:ident, $win:ty, $slab:ty, $rows:ty, $sl:ty, $kept:ty, $in_hbm:ty, $out_hbm:ty $(,)?) => {
        fn $fn_name(
            device: &mut Device,
            proj: &PackedLinear<Projected, Text, 512, 32>,
            slab: $slab,
            input: &Proj32<$win>,
        ) -> HbmTensor<bf16, Chip, m![$rows, Text]> {
            type Cl = m![Text / 1024];
            type Sl = $sl;
            type Kept = $kept;
            type Folded = m![Text % 256 / 128, Text % 128 / 8, WinKeys / 8, Text % 8];
            type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Projected % 32]>;
            type OutDm = DmTensor<bf16, Chip, Cl, Kept, m![WinKeys % 8, Text % 128]>;

            let in_v: HbmTensorView<'_, bf16, Chip, $in_hbm> = unsafe { input.view().reshape() };
            let in_dm: InDm = in_v.to_dm(&mut device.tdma);
            let offsets = load_kept_bias::<Text, Cl, Kept, 128>(device, &proj.bias);
            let reg: TrfTensor<
                bf16,
                Chip,
                Cl,
                Sl,
                m![WinKeys % 8],
                m![Projected % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Projected % 4],
            > = device
                .sub
                .begin(in_dm.view())
                .fetch::<m![WinKeys % 8, Projected % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Projected % 4]>()
                .collect::<m![WinKeys % 8, Projected % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Projected % 4]>()
                .to_trf();
            drop(in_dm);

            let mut out_dm: OutDm = DmTensor::new();
            let sums = Contraction::<Projected, Text>::packets::<
                m![Text % 256 / 8],
                m![Projected % 32 / 4],
                m![Text % 8],
                m![WinKeys / 8],
                Folded,
                m![WinKeys % 8],
                4,
                _,
                _,
                _,
                _,
                _,
                _,
            >(device, &slab, &reg)
            .vector_init()
            .vector_inter_slice_reduce::<Kept, m![Text % 128 / 8, Text % 8]>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &offsets)
            .vector_final();
            Rounded::tail::<_, _, _, _, m![WinKeys % 8], m![Text % 128 / 4, WinKeys % 8], m![Text % 4], _, _>(
                sums,
                out_dm.view_mut(),
            );
            drop(reg);
            drop(slab);

            let mut out: HbmTensor<bf16, Chip, $out_hbm> = HbmTensor::new();
            out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
            unsafe { out.reshape() }
        }
    };
}

// ============================================================================
// In-DM 512-slice LayerNorm directly on `Hidden32<W>` with `g=1` preload overlap
// ============================================================================

#[derive(Clone, Debug)]
struct LnGroupsAxis<W>(PhantomData<W>);

impl<W: WindowSpan> AxisName for LnGroupsAxis<W> {
    const NAME: Ident = Ident::new("LnGroups");
    const SIZE: usize = W::WINDOWS / W::LnBatch::SIZE;
}

type LnG<W> = Symbol<LnGroupsAxis<W>>;

type LnCl = m![WinKeys / 64];

type LnSl = m![WinKeys % 64 / 8, Width / 32];

type LnAllRed = m![WinKeys % 64 / 8, LnGroups32];

type LnParamVrf = VrfTensor<f32, Chip, LnCl, LnSl, m![Width % 32]>;

type LnAllDm = DmTensor<bf16, Chip, LnCl, LnSl, m![Layers24, Ln4, Width % 32]>;

#[derive(DeviceSend)]
pub struct FastLayerNorm {
    pub weight: HbmTensor<bf16, Chip, m![Width]>,
    pub bias: HbmTensor<bf16, Chip, m![Width]>,
}

impl FastLayerNorm {
    fn load(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let w = cx.field("weight", "weight", |cx| cx.floats(from, &[Width::SIZE]))?;
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?;
        Ok(Self {
            weight: cx.field("w", "", |cx| {
                HbmTensor::load(
                    cx,
                    HostTensor::<bf16, m![Width]>::from_vec(w.into_iter().map(bf16::from_f32)),
                )
            })?,
            bias: cx.field("b", "", |cx| {
                HbmTensor::load(
                    cx,
                    HostTensor::<bf16, m![Width]>::from_vec(b.into_iter().map(bf16::from_f32)),
                )
            })?,
        })
    }

    fn forward_hidden32<W: WindowSpan, N>(
        &self,
        device: &mut Device,
        input: &Hidden32<W>,
        prefetch: impl FnOnce(&mut Device) -> N,
    ) -> (Hidden32<W>, N) {
        let w_dm: DmTensor<bf16, Chip, LnCl, LnSl, m![Width % 32]> =
            self.weight.to_dm(&mut device.tdma);
        let w_vrf: LnParamVrf = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % 32 / 8], m![Width % 8]>()
            .to_vrf();
        drop(w_dm);

        let b_dm: DmTensor<bf16, Chip, LnCl, LnSl, m![Width % 32]> =
            self.bias.to_dm(&mut device.tdma);
        let b_vrf: LnParamVrf = device
            .sub
            .begin(b_dm.view())
            .fetch::<m![Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % 32 / 8], m![Width % 8]>()
            .to_vrf();
        drop(b_dm);

        let (out, next, ()) =
            forward_hidden32_vrf::<W, _, _>(device, |_| (w_vrf, b_vrf), input, prefetch, |_, _| ());
        (out, next)
    }
}

// ============================================================================
// 0-transpose 1-pass all-windows-parallel attention (Qkv3072 -> HeadMajor32)
// ============================================================================

type AttnCl = m![HeadCl];

type AttnSl<W> = <W as WindowSpan>::AttnSl;

// ============================================================================
// Weights & Loader
// ============================================================================

#[derive(DeviceSend)]
pub struct FastAsrLayerWeights {
    pub qkv: PackedLinear<Width, Qkv3072, 384, 32>,
    pub out_proj: PackedLinear<Inner, Width, 512, 32>,
    pub fc1: PackedLinear<Width, Intermediate, 512, 32>,
    pub fc2: PackedLinear<Intermediate, Width, 512, 32>,
}

#[derive(DeviceSend)]
pub struct PackedConv2dT4 {
    pub weight: HbmTensor<bf16, Chip, m![ConvCh / 256, FlatIn / 144, ConvCh % 256, FlatIn % 144]>,
    pub bias: HbmTensor<f32, Chip, m![ConvCh]>,
}

#[derive(DeviceSend)]
pub struct FastAsrFrontendWeights {
    pub p3_weight:
        HbmTensor<bf16, Chip, m![Freq64 / 8, Mel / 16, Freq64 % 8, Patch16, Tap3, Mel % 16]>,
    pub conv1_weight: HbmTensor<bf16, Chip, m![ConvCh / 64, ConvCh % 64, Patch16]>,
    pub conv1_bias: HbmTensor<f32, Chip, m![ConvCh]>,
    pub conv2: PackedConv2dT4,
    pub conv3: PackedConv2dT4,
    pub conv_out: PackedLinear<Flat, Width, 512, 64>,
    pub positions: HbmTensor<bf16, Chip, m![Phases16, Width]>,
}

#[derive(DeviceSend)]
pub struct FastAsrEncoderWeights {
    pub frontend: FastAsrFrontendWeights,
    pub ln_all: HbmTensor<bf16, Chip, m![Width / 32, Layers24, Ln4, Width % 32]>,
    pub qkv_b_all: HbmTensor<bf16, Chip, m![Qkv3072 / 192, Layers24, Qkv3072 % 192]>,
    pub out_b_all: HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
    pub fc1_b_all: HbmTensor<bf16, Chip, m![Intermediate / 128, Layers24, Intermediate % 128]>,
    pub fc2_b_all: HbmTensor<bf16, Chip, m![Width / 32, Layers24, Width % 32]>,
    pub layers: [FastAsrLayerWeights; LAYERS],
    pub ln_post: FastLayerNorm,
    pub linear_1: PackedLinear<Width, Projected, 256, 32>,
    pub linear_2: PackedLinear<Projected, Text, 512, 32>,
}

struct LayerHostParams {
    ln1_w: Vec<bf16>,
    ln1_b: Vec<bf16>,
    ln2_w: Vec<bf16>,
    ln2_b: Vec<bf16>,
    qkv_b: Vec<bf16>,
    out_b: Vec<bf16>,
    fc1_b: Vec<bf16>,
    fc2_b: Vec<bf16>,
}

impl Load<&Checkpoint> for FastAsrEncoderWeights {
    fn load(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let (frontend, layers, ln_all, qkv_b_all, out_b_all, fc1_b_all, fc2_b_all, ln_post) =
            cx.field("audio_tower", "audio_tower", |cx| {
                let frontend = load_frontend_weights(cx, from)?;
                let mut ln1_w = Vec::with_capacity(LAYERS * Width::SIZE);
                let mut ln1_b = Vec::with_capacity(LAYERS * Width::SIZE);
                let mut ln2_w = Vec::with_capacity(LAYERS * Width::SIZE);
                let mut ln2_b = Vec::with_capacity(LAYERS * Width::SIZE);
                let mut qkv_b = Vec::with_capacity(LAYERS * Qkv3072::SIZE);
                let mut out_b = Vec::with_capacity(LAYERS * Width::SIZE);
                let mut fc1_b = Vec::with_capacity(LAYERS * Intermediate::SIZE);
                let mut fc2_b = Vec::with_capacity(LAYERS * Width::SIZE);
                let layers = cx.field("layers", "layers", |cx| {
                    let mut v = Vec::with_capacity(LAYERS);
                    for i in 0..LAYERS {
                        let key = i.to_string();
                        let (lw, lhp) = cx.field(&key, &key, |cx| load_layer_weights(cx, from))?;
                        ln1_w.extend_from_slice(&lhp.ln1_w);
                        ln1_b.extend_from_slice(&lhp.ln1_b);
                        ln2_w.extend_from_slice(&lhp.ln2_w);
                        ln2_b.extend_from_slice(&lhp.ln2_b);
                        qkv_b.extend_from_slice(&lhp.qkv_b);
                        out_b.extend_from_slice(&lhp.out_b);
                        fc1_b.extend_from_slice(&lhp.fc1_b);
                        fc2_b.extend_from_slice(&lhp.fc2_b);
                        v.push(lw);
                    }
                    Ok(v.try_into().ok().expect("exact layer count"))
                })?;

                // Pack all 4 LN tables block-contiguously `[Width/32, Layers24, Ln4, Width%32]`
                // and transpose linear biases `[O/BLK, Layers24, O%BLK]` so prologue hoisting
                // reads 1 contiguous block per slice instead of 24 tiny 64B strided scatters!
                let mut ln_packed = Vec::with_capacity(LAYERS * 4 * Width::SIZE);
                for b in 0..Width::SIZE / 32 {
                    for l in 0..LAYERS {
                        let base = l * Width::SIZE + b * 32;
                        ln_packed.extend_from_slice(&ln1_w[base..base + 32]);
                        ln_packed.extend_from_slice(&ln1_b[base..base + 32]);
                        ln_packed.extend_from_slice(&ln2_w[base..base + 32]);
                        ln_packed.extend_from_slice(&ln2_b[base..base + 32]);
                    }
                }
                let pack_blk = |src: &[bf16], dim: usize, blk: usize| -> Vec<bf16> {
                    let mut dst = Vec::with_capacity(LAYERS * dim);
                    for b in 0..dim / blk {
                        for l in 0..LAYERS {
                            let base = l * dim + b * blk;
                            dst.extend_from_slice(&src[base..base + blk]);
                        }
                    }
                    dst
                };

                let ln_all = cx.field("ln_all", "", |cx| {
                    HbmTensor::load(
                        cx,
                        HostTensor::<bf16, m![Width / 32, Layers24, Ln4, Width % 32]>::from_vec(
                            ln_packed,
                        ),
                    )
                })?;
                let qkv_b_all = cx.field("qkv_b_all", "", |cx| {
                    HbmTensor::load(
                        cx,
                        HostTensor::<bf16, m![Qkv3072 / 192, Layers24, Qkv3072 % 192]>::from_vec(
                            pack_blk(&qkv_b, Qkv3072::SIZE, 192),
                        ),
                    )
                })?;
                let out_b_all = cx.field("out_b_all", "", |cx| {
                    HbmTensor::load(
                        cx,
                        HostTensor::<bf16, m![Width / 32, Layers24, Width % 32]>::from_vec(
                            pack_blk(&out_b, Width::SIZE, 32),
                        ),
                    )
                })?;
                let fc1_b_all = cx.field("fc1_b_all", "", |cx| {
                    HbmTensor::load(
                        cx,
                        HostTensor::<bf16, m![Intermediate / 128, Layers24, Intermediate % 128]>::from_vec(
                            pack_blk(&fc1_b, Intermediate::SIZE, 128),
                        ),
                    )
                })?;
                let fc2_b_all = cx.field("fc2_b_all", "", |cx| {
                    HbmTensor::load(
                        cx,
                        HostTensor::<bf16, m![Width / 32, Layers24, Width % 32]>::from_vec(
                            pack_blk(&fc2_b, Width::SIZE, 32),
                        ),
                    )
                })?;
                let ln_post = cx.field("ln_post", "ln_post", |cx| FastLayerNorm::load(cx, from))?;
                Ok((
                    frontend, layers, ln_all, qkv_b_all, out_b_all, fc1_b_all, fc2_b_all, ln_post,
                ))
            })?;
        let (linear_1, linear_2) = cx.field("projector", "multi_modal_projector", |cx| {
            let linear_1 = cx.field("linear_1", "linear_1", |cx| {
                PackedLinear::<Width, Projected, 256, 32>::load_scaled(cx, from, 1.0)
            })?;
            let linear_2 = cx.field("linear_2", "linear_2", |cx| {
                PackedLinear::<Projected, Text, 512, 32>::load_scaled(cx, from, 0.5)
            })?;
            Ok((linear_1, linear_2))
        })?;
        Ok(Self {
            frontend,
            ln_all,
            qkv_b_all,
            out_b_all,
            fc1_b_all,
            fc2_b_all,
            layers,
            ln_post,
            linear_1,
            linear_2,
        })
    }
}

type C2Cl = m![Chunk8 / 4];

type C2Sl = m![Pairs32 = 4, ConvCh / 256, FlatIn / 144];

type C2HalfKept = m![Pairs32 = 4, ConvCh / 256, ConvCh % 256 / 64, Row64 / 8];

type C2HalfFolded = m![ConvCh % 256 / 64, ConvCh % 64 / 8, Row64 / 8, ConvCh % 8];

type C2WeightDm = DmTensor<bf16, Chip, C2Cl, C2Sl, m![ConvCh % 256, FlatIn % 144]>;

type C2HalfBiasVrf = VrfTensor<f32, Chip, C2Cl, C2HalfKept, m![ConvCh % 64 / 8, ConvCh % 8]>;

type C2HalfReg = TrfTensor<
    bf16,
    Chip,
    C2Cl,
    C2Sl,
    m![Row64 % 8],
    m![FlatIn % 144 / 4, Row64 / 32, Row64 % 32 / 8, FlatIn % 4],
>;

type C3Sl = m![Pairs20 = 4, ConvCh / 256, FlatIn / 144];

type C3Kept = m![Pairs20 = 4, ConvCh / 256, ConvCh % 256 / 64, Row64 / 8];

type C3Folded = m![ConvCh % 256 / 64, ConvCh % 64 / 8, Row64 / 8, ConvCh % 8];

type C3WeightDm = DmTensor<bf16, Chip, C2Cl, C3Sl, m![ConvCh % 256, FlatIn % 144]>;

type C3BiasVrf = VrfTensor<f32, Chip, C2Cl, C3Kept, m![ConvCh % 64 / 8, ConvCh % 8]>;

type C3Reg = TrfTensor<
    bf16,
    Chip,
    C2Cl,
    C3Sl,
    m![Row64 % 8],
    m![FlatIn % 144 / 4, Row64 / 32, Row64 % 32 / 8, FlatIn % 4],
>;

// ============================================================================
// Launch Modules
// ============================================================================

#[derive(DeviceSend)]
pub struct FastAsrFrontendLaunch<'a, S: FrontendSpan> {
    pub weights: &'a FastAsrFrontendWeights,
    pub _span: PhantomData<S>,
}

impl<'a, S: FrontendSpan, Env>
    Module<
        &HbmTensor<bf16, Chip, m![{ Symbol<S::Chunks> }, Mel / 16, Mel102, Mel % 16]>,
        Env,
        &mut (),
    > for FastAsrFrontendLaunch<'a, S>
{
    type Output = Hidden32<S::Window>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &mut (),
        mel: &HbmTensor<bf16, Chip, m![{ Symbol<S::Chunks> }, Mel / 16, Mel102, Mel % 16]>,
    ) -> Self::Output {
        let fw = self.weights;
        let (c1, c2_slab) = run_conv2d1_v6::<S::Chunks, _>(device, fw, mel, |d| {
            fw.conv2.weight.view().to_dm(&mut d.tdma)
        });
        let (c2, c3_slab) = run_conv2d2_v6::<S::Chunks, _>(device, &fw.conv2, c2_slab, &c1, |d| {
            fw.conv3.weight.view().to_dm(&mut d.tdma)
        });
        drop(c1);
        let (c3, conv_out_slab) =
            run_conv2d3_v6::<S::Chunks, _>(device, &fw.conv3, c3_slab, &c2, |d| {
                <S::Window as WindowSpan>::stage_conv_out(d, &fw.conv_out)
            });
        drop(c2);

        // SAFETY: `S::Chunks * T16 == S::Window::Rows`.
        let c3_2d: HbmTensor<bf16, Chip, m![{ Symbol<<S::Window as WindowSpan>::Rows> }, Flat]> =
            unsafe { c3.reshape() };
        let projected = <S::Window as WindowSpan>::run_conv_out(device, conv_out_slab, &c3_2d);
        drop(c3_2d);

        compact_and_add_positions_hidden32::<S::Window>(device, &projected, &fw.positions)
    }
}

#[derive(DeviceSend)]
pub struct FastAsrTowerLaunch<'a, W: WindowSpan> {
    pub weights: &'a FastAsrEncoderWeights,
    pub _span: PhantomData<W>,
}

impl<'a, W: WindowSpan, Env>
    Module<
        (
            &Hidden32<W>,
            &HbmTensor<bf16, Chip, m![{ Symbol<W::Wins> }, WinKeys]>,
        ),
        Env,
        &mut (),
    > for FastAsrTowerLaunch<'a, W>
{
    type Output = HbmTensor<bf16, Chip, m![{ Symbol<W::Rows> }, Text]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &mut (),
        (embedded, mask): (
            &Hidden32<W>,
            &HbmTensor<bf16, Chip, m![{ Symbol<W::Wins> }, WinKeys]>,
        ),
    ) -> Self::Output {
        // Hoist all 24 layers' packed LayerNorm params (`6 KB/slice`), block-contiguous BF16
        // linear biases (`~36 KB/slice`), and attention mask (`256 B/slice`) ONCE into DM!
        let ln_all_dm: LnAllDm = self.weights.ln_all.to_dm(&mut device.tdma);
        let qkv_b_dm = W::stage_qkv_biases(device, &self.weights.qkv_b_all);
        let out_b_dm = W::stage_out_biases(device, &self.weights.out_b_all);
        let fc1_b_dm = W::stage_fc1_biases(device, &self.weights.fc1_b_all);
        let fc2_b_dm = W::stage_fc2_biases(device, &self.weights.fc2_b_all);
        let mask_dm: DmTensor<bf16, Chip, AttnCl, AttnSl<W>, m![WinKeys]> =
            mask.to_dm(&mut device.tdma);

        let (mut hidden, mut qkv_slab): (Hidden32<W>, W::QkvSlab) = {
            let l0 = &self.weights.layers[0];
            let l1 = &self.weights.layers[1];
            let (normed, qkv_slab0, qkv_pre) = forward_hidden32_vrf::<W, _, _>(
                device,
                |d| {
                    (
                        load_ln_layer_vrf(d, &ln_all_dm, 0, 0),
                        load_ln_layer_vrf(d, &ln_all_dm, 0, 1),
                    )
                },
                embedded,
                |d| W::stage_qkv(d, &l0.qkv),
                |d, out| W::preload_qkv_in0(d, out),
            );
            let (qkv, out_slab) =
                W::run_qkv(device, qkv_slab0, &qkv_b_dm, 0, &normed, qkv_pre, |d| {
                    W::stage_out_proj(d, &l0.out_proj)
                });
            drop(normed);
            let (ctx, attn_pre) = attend_all_windows_1pass::<W, _>(device, &qkv, &mask_dm, |d| {
                W::preload_after_attn_v(d, &l0.fc1, embedded)
            });
            drop(qkv);
            let (after_attn, fc1_slab) =
                W::run_out_proj_res(device, out_slab, &out_b_dm, 0, &ctx, attn_pre, &l0.fc1);
            drop(ctx);

            let (normed2, (), fc1_pre) = forward_hidden32_vrf::<W, _, _>(
                device,
                |d| {
                    (
                        load_ln_layer_vrf(d, &ln_all_dm, 0, 2),
                        load_ln_layer_vrf(d, &ln_all_dm, 0, 3),
                    )
                },
                &after_attn,
                |_| (),
                |d, out| W::preload_fc1_in0(d, out),
            );
            let (ffn, fc2_slab) =
                W::run_fc1_gelu(device, fc1_slab, &fc1_b_dm, 0, &normed2, fc1_pre, |d| {
                    W::stage_fc2(d, &l0.fc2)
                });
            drop(normed2);
            W::run_fc2_res(device, fc2_slab, &fc2_b_dm, 0, &ffn, &after_attn, |d| {
                W::stage_qkv(d, &l1.qkv)
            })
        };

        for layer_idx in 1..LAYERS - 1 {
            let l = &self.weights.layers[layer_idx];
            let l_next = &self.weights.layers[layer_idx + 1];
            let (normed, (), qkv_pre) = forward_hidden32_vrf::<W, _, _>(
                device,
                |d| {
                    (
                        load_ln_layer_vrf(d, &ln_all_dm, layer_idx, 0),
                        load_ln_layer_vrf(d, &ln_all_dm, layer_idx, 1),
                    )
                },
                &hidden,
                |_| (),
                |d, out| W::preload_qkv_in0(d, out),
            );
            let (qkv, out_slab) = W::run_qkv(
                device,
                qkv_slab,
                &qkv_b_dm,
                layer_idx,
                &normed,
                qkv_pre,
                |d| W::stage_out_proj(d, &l.out_proj),
            );
            drop(normed);
            let (ctx, attn_pre) = attend_all_windows_1pass::<W, _>(device, &qkv, &mask_dm, |d| {
                W::preload_after_attn_v(d, &l.fc1, &hidden)
            });
            drop(qkv);
            drop(hidden);
            let (after_attn, fc1_slab) = W::run_out_proj_res(
                device, out_slab, &out_b_dm, layer_idx, &ctx, attn_pre, &l.fc1,
            );
            drop(ctx);

            let (normed2, (), fc1_pre) = forward_hidden32_vrf::<W, _, _>(
                device,
                |d| {
                    (
                        load_ln_layer_vrf(d, &ln_all_dm, layer_idx, 2),
                        load_ln_layer_vrf(d, &ln_all_dm, layer_idx, 3),
                    )
                },
                &after_attn,
                |_| (),
                |d, out| W::preload_fc1_in0(d, out),
            );
            let (ffn, fc2_slab) = W::run_fc1_gelu(
                device,
                fc1_slab,
                &fc1_b_dm,
                layer_idx,
                &normed2,
                fc1_pre,
                |d| W::stage_fc2(d, &l.fc2),
            );
            drop(normed2);
            let (next_hidden, next_qkv) = W::run_fc2_res(
                device,
                fc2_slab,
                &fc2_b_dm,
                layer_idx,
                &ffn,
                &after_attn,
                |d| W::stage_qkv(d, &l_next.qkv),
            );
            hidden = next_hidden;
            qkv_slab = next_qkv;
        }

        let (hidden, l1_slab) = {
            let last_idx = LAYERS - 1;
            let l = &self.weights.layers[last_idx];
            let (normed, (), qkv_pre) = forward_hidden32_vrf::<W, _, _>(
                device,
                |d| {
                    (
                        load_ln_layer_vrf(d, &ln_all_dm, last_idx, 0),
                        load_ln_layer_vrf(d, &ln_all_dm, last_idx, 1),
                    )
                },
                &hidden,
                |_| (),
                |d, out| W::preload_qkv_in0(d, out),
            );
            let (qkv, out_slab) = W::run_qkv(
                device,
                qkv_slab,
                &qkv_b_dm,
                last_idx,
                &normed,
                qkv_pre,
                |d| W::stage_out_proj(d, &l.out_proj),
            );
            drop(normed);
            let (ctx, attn_pre) = attend_all_windows_1pass::<W, _>(device, &qkv, &mask_dm, |d| {
                W::preload_after_attn_v(d, &l.fc1, &hidden)
            });
            drop(qkv);
            drop(hidden);
            let (after_attn, fc1_slab) = W::run_out_proj_res(
                device, out_slab, &out_b_dm, last_idx, &ctx, attn_pre, &l.fc1,
            );
            drop(ctx);

            let (normed2, (), fc1_pre) = forward_hidden32_vrf::<W, _, _>(
                device,
                |d| {
                    (
                        load_ln_layer_vrf(d, &ln_all_dm, last_idx, 2),
                        load_ln_layer_vrf(d, &ln_all_dm, last_idx, 3),
                    )
                },
                &after_attn,
                |_| (),
                |d, out| W::preload_fc1_in0(d, out),
            );
            let (ffn, fc2_slab) = W::run_fc1_gelu(
                device,
                fc1_slab,
                &fc1_b_dm,
                last_idx,
                &normed2,
                fc1_pre,
                |d| W::stage_fc2(d, &l.fc2),
            );
            drop(normed2);
            W::run_fc2_res(
                device,
                fc2_slab,
                &fc2_b_dm,
                last_idx,
                &ffn,
                &after_attn,
                |d| W::stage_linear1(d, &self.weights.linear_1),
            )
        };

        drop(mask_dm);
        drop(qkv_b_dm);
        drop(out_b_dm);
        drop(fc1_b_dm);
        drop(fc2_b_dm);
        drop(ln_all_dm);

        let (normed_post, ()) =
            self.weights
                .ln_post
                .forward_hidden32::<W, _>(device, &hidden, |_| ());
        drop(hidden);
        let (proj1, l2_slab) =
            W::run_linear1_gelu(device, &self.weights.linear_1, l1_slab, &normed_post, |d| {
                W::stage_linear2(d, &self.weights.linear_2)
            });
        drop(normed_post);
        W::run_linear2(device, &self.weights.linear_2, l2_slab, &proj1)
    }
}

/// Output rows produced by the 3 stride-2 conv2d stages for `frames` mel frames.
pub const fn audio_rows(frames: usize) -> usize {
    let full_chunks = frames / CHUNK_FRAMES;
    let rem = frames % CHUNK_FRAMES;
    let full_rows = full_chunks * CHUNK_OUT_ROWS;
    if rem == 0 {
        return full_rows;
    }
    let r1 = (rem - 1) / 2 + 1;
    let r2 = (r1 - 1) / 2 + 1;
    let r3 = (r2 - 1) / 2 + 1;
    full_rows + r3
}

fn load_kept_bias<O: AxisName, Cl: M, Kept: M, const NR: usize>(
    device: &mut Device,
    bias: &HbmTensor<f32, Chip, m![O]>,
) -> VrfTensor<f32, Chip, Cl, Kept, m![O % { NR } / 8, O % 8]> {
    let in_dm: DmTensor<f32, Chip, Cl, Kept, m![O % { NR }]> = bias.view().to_dm(&mut device.tdma);
    device
        .sub
        .begin(in_dm.view())
        .fetch::<m![O % { NR } / 8], m![O % 8]>()
        .collect::<m![O % { NR } / 8], m![O % 8]>()
        .to_vrf()
}

fn load_kept_bias_layer<O: AxisName, Cl: M, Kept: M, const NR: usize>(
    device: &mut Device,
    bias_dm: &DmTensor<bf16, Chip, Cl, Kept, m![Layers24, O % { NR }]>,
    layer_idx: usize,
) -> VrfTensor<f32, Chip, Cl, Kept, m![O % { NR } / 8, O % 8]> {
    device
        .sub
        .begin(
            bias_dm
                .view()
                .tile::<m![Layers24], 1, m![Layers24 = 1 # 24, O % { NR }]>(layer_idx),
        )
        .fetch::<m![O % { NR } / 16], m![O % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![O % { NR } / 8], m![O % 8]>()
        .to_vrf()
}

fn load_kept_bias_layer_blk<O: AxisName, Cl: M, Kept: M, const NR: usize, const BLK: usize>(
    device: &mut Device,
    bias_dm: &DmTensor<bf16, Chip, Cl, Kept, m![O % { NR } / { BLK }, Layers24, O % { BLK }]>,
    layer_idx: usize,
) -> VrfTensor<f32, Chip, Cl, Kept, m![O % { NR } / 8, O % 8]> {
    device
        .sub
        .begin(
            bias_dm
                .view()
                .tile::<m![Layers24], 1, m![O % { NR } / { BLK }, Layers24 = 1 # 24, O % { BLK }]>(
                    layer_idx,
                ),
        )
        .fetch::<m![O % { NR } / { BLK }, O % { BLK } / 16], m![O % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![O % { NR } / 8], m![O % 8]>()
        .to_vrf()
}

/// 1a) Exact `qkv` for `W=1`: 256/256 active slices (`Sl = [4, 2, 32]`), 1x HBM weight DMA (`6 MB`)!
fn run_qkv_w1<N>(
    device: &mut Device,
    slab: Qkv1WeightDm,
    bias_dm: &Qkv1BiasLayersDm,
    layer_idx: usize,
    input: &Hidden32<Win1>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Qkv3Hbm<Win1>, N) {
    type Cl = m![Qkv3072 / 1536];
    type Sl = m![Qkv3072 % 1536 / 384, Qkv3072 % 384 / 192, Width / 32];
    type Kept = m![Qkv3072 % 1536 / 384, Qkv3072 % 384 / 192, 1 # 2, WinKeys / 8];
    type Folded = m![Qkv3072 % 192 / 8, WinKeys / 8, Qkv3072 % 8];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Width % 32]>;
    type OutDm =
        DmTensor<bf16, Chip, Cl, Kept, m![Qkv3072 % 192 / Head64, WinKeys % 8, Qkv3072 % Head64]>;

    let in_dm: InDm = input.view().to_dm(&mut device.tdma);
    let offsets = load_kept_bias_layer::<Qkv3072, Cl, Kept, 192>(device, bias_dm, layer_idx);
    let next = prefetch(device);
    let reg: TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Width % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Width % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
        .collect::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
        .to_trf();
    drop(in_dm);

    let mut out_dm: OutDm = DmTensor::new();
    let sums = Contraction::<Width, Qkv3072>::packets::<
        m![Qkv3072 % 192 / 8],
        m![Width % 32 / 4],
        m![Qkv3072 % 8],
        m![WinKeys / 8],
        Folded,
        m![WinKeys % 8],
        4,
        _,
        _,
        _,
        _,
        _,
        _,
    >(device, &slab, &reg)
    .vector_init()
    .vector_inter_slice_reduce::<Kept, m![Qkv3072 % 192 / 8, Qkv3072 % 8]>(
        InterSliceReduceOpF32::Add,
    )
    .vector_intra_slice_tag(TagMode::Zero)
    .vector_clip(ClipBinaryOpF32::Add, &offsets)
    .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![WinKeys % 8],
        m![Qkv3072 % 192 / 4, WinKeys % 8],
        m![Qkv3072 % 4],
        _,
        _,
    >(sums, out_dm.view_mut());
    drop(reg);
    drop(slab);

    let mut out: Qkv3Hbm<Win1> = HbmTensor::new();
    out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    (out, next)
}

/// 1b) Exact `qkv` for `W=2, 4, 8`: `PackedLinear<Width, Qkv3072, 384, 32>` with `WinPair2` on slices
/// + optional `pre_in0` preloaded during `ln1(g=1)` on `Win8` (eliminates prologue stall!).
fn run_qkv_pairs<W: WindowSpan, Pairs: AxisName, N>(
    device: &mut Device,
    slab: Qkv2WeightDm,
    bias_dm: &Qkv2BiasLayersDm,
    layer_idx: usize,
    input: &Hidden32<W>,
    pre_in0: Option<Qkv2InDm>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Qkv3Hbm<W>, N) {
    type Cl = m![Qkv3072 / 1536];
    type Sl = m![WinPair2, Qkv3072 % 1536 / 384, Width / 32];
    type Kept = m![
        WinPair2,
        Qkv3072 % 1536 / 384,
        Qkv3072 % 384 / 192,
        WinKeys / 8
    ];
    type Folded = m![
        Qkv3072 % 384 / 192,
        Qkv3072 % 192 / 8,
        WinKeys / 8,
        Qkv3072 % 8
    ];
    type InDm = Qkv2InDm;
    type PairReg = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Width % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Width % 4],
    >;
    type OutDm =
        DmTensor<bf16, Chip, Cl, Kept, m![Qkv3072 % 192 / Head64, WinKeys % 8, Qkv3072 % Head64]>;

    let in_p: HbmTensorView<'_, bf16, Chip, m![Pairs, WinPair2, Width / 32, WinKeys, Width % 32]> =
        unsafe { input.view().reshape() };
    let mut out_p: HbmTensor<
        bf16,
        Chip,
        m![Qkv3072 / Head64, Pairs, WinPair2, WinKeys, Qkv3072 % Head64],
    > = HbmTensor::new();

    let load_in = |device: &mut Device, p: usize, dst: &mut InDm| {
        in_p.tile::<m![Pairs], 1, m![
            Pairs = 1 # Pairs,
            WinPair2,
            Width / 32,
            WinKeys,
            Width % 32
        ]>(p)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let fill = |device: &mut Device, in_dm: &InDm| -> PairReg {
        device
            .sub
            .begin(in_dm.view())
            .fetch::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
            .collect::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
            .to_trf()
    };

    let mut in0: InDm = match pre_in0 {
        Some(pre) => pre,
        None => {
            let mut buf: InDm = DmTensor::new();
            load_in(device, 0, &mut buf);
            buf
        }
    };
    let mut out0: OutDm = DmTensor::new();
    let offsets = load_kept_bias_layer::<Qkv3072, Cl, Kept, 192>(device, bias_dm, layer_idx);

    let contract = |device: &mut Device, reg: &PairReg, dst: &mut OutDm| {
        let sums = Contraction::<Width, Qkv3072>::packets::<
            m![Qkv3072 % 384 / 8],
            m![Width % 32 / 4],
            m![Qkv3072 % 8],
            m![WinKeys / 8],
            Folded,
            m![WinKeys % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, &slab, reg)
        .vector_init()
        .vector_inter_slice_reduce::<Kept, m![Qkv3072 % 192 / 8, Qkv3072 % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &offsets)
        .vector_final();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![WinKeys % 8],
            m![Qkv3072 % 192 / 4, WinKeys % 8],
            m![Qkv3072 % 4],
            _,
            _,
        >(sums, dst.view_mut());
    };
    let store = |device: &mut Device,
                 kept: &OutDm,
                 out_p: &mut HbmTensor<
        bf16,
        Chip,
        m![Qkv3072 / Head64, Pairs, WinPair2, WinKeys, Qkv3072 % Head64],
    >,
                 p: usize| {
        kept.view().to_hbm_view(
            &mut device.tdma,
            out_p.view_mut().tile::<m![Pairs], 1, m![
                Qkv3072 / Head64,
                Pairs = 1 #{!} Pairs,
                WinPair2,
                WinKeys,
                Qkv3072 % Head64
            ]>(p),
        );
    };

    if const { Pairs::SIZE == 1 } {
        let next = prefetch(device);
        let r0 = fill(device, &in0);
        contract(device, &r0, &mut out0);
        drop(r0);
        store(device, &out0, &mut out_p, 0);
        drop(slab);
        return (unsafe { out_p.reshape() }, next);
    }

    let mut in1: InDm = DmTensor::new();
    let mut out1: OutDm = DmTensor::new();
    let mut r0 = fill(device, &in0);
    load_in(device, 1, &mut in1);
    let next = if const { Pairs::SIZE == 2 } {
        contract(device, &r0, &mut out0);
        let r1 = fill(device, &in1);
        let next = prefetch(device);
        drop(r0);
        store(device, &out0, &mut out_p, 0);
        contract(device, &r1, &mut out1);
        drop(r1);
        store(device, &out1, &mut out_p, 1);
        next
    } else {
        // Fully unrolled `Pairs::SIZE == 4` (`Win8`): eliminates the loop-exit Cluster sync
        // AND uses a tiny `3 KB/slice` `out2` buffer so `stage_out_proj` (`29k` DMA) launches
        // right after `load_in(3)` BEFORE `store(1)` while Pair 2 & Pair 3 run back-to-back!
        let mut out2: OutDm = DmTensor::new();

        // Pair 0
        contract(device, &r0, &mut out0);
        let r1 = fill(device, &in1);
        load_in(device, 2, &mut in0);
        drop(r0);
        store(device, &out0, &mut out_p, 0);

        // Pair 1
        contract(device, &r1, &mut out1);
        r0 = fill(device, &in0);
        load_in(device, 3, &mut in1);
        drop(r1);

        // Issue `stage_out_proj` immediately after `load_in(3)` (6k earlier than after `store(1)`!)
        let next = prefetch(device);

        // Pair 2 -> `out0`
        contract(device, &r0, &mut out0);
        let r3 = fill(device, &in1);
        drop(r0);

        // Pair 3 -> `out2` (`out1` is still live for `store(1)`!)
        contract(device, &r3, &mut out2);
        drop(r3);

        store(device, &out1, &mut out_p, 1);
        store(device, &out0, &mut out_p, 2);
        store(device, &out2, &mut out_p, 3);
        next
    };
    drop(slab);
    (unsafe { out_p.reshape() }, next)
}

fn stage_fc1_w1_half(
    device: &mut Device,
    proj: &PackedLinear<Width, Intermediate, 512, 32>,
    dst: &mut Fc11WeightDm,
    half: usize,
) {
    let w_v: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            Intermediate / 512,
            Width / 32,
            Intermediate % 512 / 256,
            Intermediate % 256 / 128,
            Intermediate % 128,
            Width % 32
        ],
    > = unsafe { proj.weight.view().reshape() };
    let dst_v: DmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Intermediate / 2048],
        m![
            Intermediate % 2048 / 512,
            Intermediate % 512 / 256,
            Width / 32
        ],
        m![Intermediate % 256 / 128, Intermediate % 128, Width % 32],
    > = unsafe { dst.view_mut().reshape() };
    w_v.tile::<
        m![Intermediate % 256 / 128],
        1,
        m![
            Intermediate / 512,
            Width / 32,
            Intermediate % 512 / 256,
            Intermediate % 256 / 128 = 1 # 2,
            Intermediate % 128,
            Width % 32
        ],
    >(half)
    .to_dm_view(
        &mut device.tdma,
        dst_v.tile::<
            m![Intermediate % 256 / 128],
            1,
            m![Intermediate % 256 / 128 = 1 #{!} 2, Intermediate % 128, Width % 32],
        >(half),
    );
}

fn stage_fc1_w1_quarter(
    device: &mut Device,
    proj: &PackedLinear<Width, Intermediate, 512, 32>,
    dst: &mut Fc11WeightDm,
    q: usize,
) {
    let w_v: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            Intermediate / 512,
            Width / 32,
            Intermediate % 512 / 256,
            Intermediate % 256 / 64,
            Intermediate % 64,
            Width % 32
        ],
    > = unsafe { proj.weight.view().reshape() };
    let dst_v: DmTensorViewMut<
        '_,
        bf16,
        Chip,
        m![Intermediate / 2048],
        m![
            Intermediate % 2048 / 512,
            Intermediate % 512 / 256,
            Width / 32
        ],
        m![Intermediate % 256 / 64, Intermediate % 64, Width % 32],
    > = unsafe { dst.view_mut().reshape() };
    w_v.tile::<
        m![Intermediate % 256 / 64],
        1,
        m![
            Intermediate / 512,
            Width / 32,
            Intermediate % 512 / 256,
            Intermediate % 256 / 64 = 1 # 4,
            Intermediate % 64,
            Width % 32
        ],
    >(q)
    .to_dm_view(
        &mut device.tdma,
        dst_v.tile::<
            m![Intermediate % 256 / 64],
            1,
            m![Intermediate % 256 / 64 = 1 #{!} 4, Intermediate % 64, Width % 32],
        >(q),
    );
}

/// 2a) `out_proj + res` for `W=1`: `Sl = [WinHalves(2), Width%512/256(2), Width%256/128(2), Inner/32(32)]`!
fn run_out_proj_res_w1<N>(
    device: &mut Device,
    slab: OutProj1WeightDm,
    bias_dm: &Out1BiasLayersDm,
    layer_idx: usize,
    input: &HeadMajor32<Win1, Inner>,
    res_dm: OutProj1ResDm,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Hidden32<Win1>, N) {
    type Cl = m![Width / 512];
    type Sl = m![WinHalves, Width % 512 / 256, Width % 256 / 128, Inner / 32];
    type Kept = m![
        WinHalves,
        Width % 512 / 256,
        Width % 256 / 128,
        Width % 128 / 32,
        Tile64 / 8
    ];
    type Folded = m![Width % 128 / 32, Width % 32 / 8, Tile64 / 8, Width % 8];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![Tile64, Inner % 32]>;
    type ResDm = OutProj1ResDm;

    let in_v: HbmTensorView<'_, bf16, Chip, m![Inner / 32, WinHalves, Tile64, Inner % 32]> =
        unsafe { input.view().reshape() };

    let in_dm: InDm = in_v.to_dm(&mut device.tdma);
    let offsets = load_kept_bias_layer::<Width, Cl, Kept, 32>(device, bias_dm, layer_idx);
    let next = prefetch(device);
    let reg: TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![Tile64 % 8],
        m![Inner % 32 / 4, Tile64 / 32, Tile64 % 32 / 8, Inner % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<m![Tile64 % 8, Inner % 32 / 4, Tile64 / 32], m![Tile64 % 32 / 8, Inner % 4]>()
        .collect::<m![Tile64 % 8, Inner % 32 / 4, Tile64 / 32], m![Tile64 % 32 / 8, Inner % 4]>()
        .to_trf();
    drop(in_dm);

    let mut proj_dm: ResDm = DmTensor::new();
    let sums = Contraction::<Inner, Width>::packets::<
        m![Width % 128 / 8],
        m![Inner % 32 / 4],
        m![Width % 8],
        m![Tile64 / 8],
        Folded,
        m![Tile64 % 8],
        4,
        _,
        _,
        _,
        _,
        _,
        _,
    >(device, &slab, &reg)
    .vector_init()
    .vector_inter_slice_reduce::<Kept, m![Width % 32 / 8, Width % 8]>(InterSliceReduceOpF32::Add)
    .vector_intra_slice_tag(TagMode::Zero)
    .vector_clip(ClipBinaryOpF32::Add, &offsets)
    .vector_final();
    Rounded::tail::<_, _, _, _, m![Tile64 % 8], m![Width % 32 / 4, Tile64 % 8], m![Width % 4], _, _>(
        sums,
        proj_dm.view_mut(),
    );
    drop(reg);
    drop(slab);

    let res_vrf: VrfTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, Width % 32]> = device
        .sub
        .begin(res_dm.view())
        .fetch::<m![Tile64 % 8, Width % 32 / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tile64 % 8, Width % 32 / 8], m![Width % 8]>()
        .to_vrf();
    drop(res_dm);

    let mut out_dm: ResDm = DmTensor::new();
    device
        .main
        .begin(proj_dm.view())
        .fetch::<m![Tile64 % 8, Width % 32 / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tile64 % 8, Width % 32 / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
        .vector_final()
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit_view(out_dm.view_mut());
    drop(proj_dm);
    drop(res_vrf);

    let mut out: HbmTensor<bf16, Chip, m![Width / 32, WinHalves, Tile64, Width % 32]> =
        HbmTensor::new();
    out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    (unsafe { out.reshape() }, next)
}

/// 2b) `out_proj + res` for `W=2`: `Sl = [WinPair2(2), WinHalves(2), Width%512/256(2), Inner/32(32)]`!
fn run_out_proj_res_w2<N>(
    device: &mut Device,
    slab_raw: OutProj4WeightDm,
    bias_dm: &Out2BiasLayersDm,
    layer_idx: usize,
    input: &HeadMajor32<Win2, Inner>,
    res_dm: OutProj2ResDm,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Hidden32<Win2>, N) {
    type Cl = m![Width / 512];
    type Sl = m![WinPair2, WinHalves, Width % 512 / 256, Inner / 32];
    type Kept = m![
        WinPair2,
        WinHalves,
        Width % 512 / 256,
        Width % 256 / 64,
        Tile64 / 8
    ];
    type Folded = m![Width % 256 / 64, Width % 64 / 8, Tile64 / 8, Width % 8];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![Tile64, Inner % 32]>;
    type ResDm = OutProj2ResDm;

    let slab: DmTensor<bf16, Chip, Cl, Sl, m![Width % 256, Inner % 32]> =
        unsafe { slab_raw.reshape() };

    let in_v: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![Inner / 32, WinPair2, WinHalves, Tile64, Inner % 32],
    > = unsafe { input.view().reshape() };

    let in_dm: InDm = in_v.to_dm(&mut device.tdma);
    let offsets = load_kept_bias_layer_blk::<Width, Cl, Kept, 64, 32>(device, bias_dm, layer_idx);
    let next = prefetch(device);
    let reg: TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![Tile64 % 8],
        m![Inner % 32 / 4, Tile64 / 32, Tile64 % 32 / 8, Inner % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<m![Tile64 % 8, Inner % 32 / 4, Tile64 / 32], m![Tile64 % 32 / 8, Inner % 4]>()
        .collect::<m![Tile64 % 8, Inner % 32 / 4, Tile64 / 32], m![Tile64 % 32 / 8, Inner % 4]>()
        .to_trf();
    drop(in_dm);

    let mut proj_dm: ResDm = DmTensor::new();
    let sums = Contraction::<Inner, Width>::packets::<
        m![Width % 256 / 8],
        m![Inner % 32 / 4],
        m![Width % 8],
        m![Tile64 / 8],
        Folded,
        m![Tile64 % 8],
        4,
        _,
        _,
        _,
        _,
        _,
        _,
    >(device, &slab, &reg)
    .vector_init()
    .vector_inter_slice_reduce::<Kept, m![Width % 64 / 8, Width % 8]>(InterSliceReduceOpF32::Add)
    .vector_intra_slice_tag(TagMode::Zero)
    .vector_clip(ClipBinaryOpF32::Add, &offsets)
    .vector_final();
    Rounded::tail::<_, _, _, _, m![Tile64 % 8], m![Width % 64 / 4, Tile64 % 8], m![Width % 4], _, _>(
        sums,
        proj_dm.view_mut(),
    );
    drop(reg);
    drop(slab);

    let res_vrf: VrfTensor<f32, Chip, Cl, Kept, m![Width % 64 / 32, Tile64 % 8, Width % 32]> =
        device
            .sub
            .begin(res_dm.view())
            .fetch::<m![Width % 64 / 32, Tile64 % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % 64 / 32, Tile64 % 8, Width % 32 / 8], m![Width % 8]>()
            .to_vrf();
    drop(res_dm);

    let mut out_dm: ResDm = DmTensor::new();
    device
        .main
        .begin(proj_dm.view())
        .fetch::<m![Width % 64 / 32, Tile64 % 8, Width % 32 / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Width % 64 / 32, Tile64 % 8, Width % 32 / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
        .vector_final()
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit_view(out_dm.view_mut());
    drop(proj_dm);
    drop(res_vrf);

    let mut out: HbmTensor<
        bf16,
        Chip,
        m![
            WinPair2,
            Width / 64,
            Width % 64 / 32,
            WinHalves,
            Tile64,
            Width % 32
        ],
    > = HbmTensor::new();
    out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    (unsafe { out.reshape() }, next)
}

/// 2c) `out_proj + res` for `W=4`: `Sl = [WinQuad4(4), Width%512/256(2), Inner/32(32)]` (1 pass)!
fn run_out_proj_res_quads<W: WindowSpan, Quads: AxisName, N>(
    device: &mut Device,
    slab: OutProj4WeightDm,
    bias_dm: &Out4BiasLayersDm,
    layer_idx: usize,
    input: &HeadMajor32<W, Inner>,
    res0: OutProj4ResDm,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Hidden32<W>, N) {
    type Cl = m![Width / 512];
    type Sl = m![WinQuad4, Width % 512 / 256, Inner / 32];
    type Kept = m![WinQuad4, Width % 512 / 256, Width % 256 / 128, WinKeys / 8];
    type Folded = m![Width % 256 / 128, Width % 128 / 8, WinKeys / 8, Width % 8];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Inner % 32]>;
    type QuadReg = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Inner % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Inner % 4],
    >;
    type ResDm = OutProj4ResDm;
    type ResVrf = VrfTensor<f32, Chip, Cl, Kept, m![Width % 128 / 32, WinKeys % 8, Width % 32]>;

    let in_q: HbmTensorView<'_, bf16, Chip, m![Inner / 32, Quads, WinQuad4, WinKeys, Inner % 32]> =
        unsafe { input.view().reshape() };
    let mut out_q: HbmTensor<
        bf16,
        Chip,
        m![
            Quads,
            WinQuad4,
            Width / 128,
            Width % 128 / 32,
            WinKeys,
            Width % 32
        ],
    > = HbmTensor::new();

    let load_in = |device: &mut Device, q: usize, dst: &mut InDm| {
        in_q.tile::<m![Quads], 1, m![
            Inner / 32,
            Quads = 1 # Quads,
            WinQuad4,
            WinKeys,
            Inner % 32
        ]>(q)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };

    let mut in0: InDm = DmTensor::new();
    let mut proj0: ResDm = DmTensor::new();
    let mut out0: ResDm = DmTensor::new();
    load_in(device, 0, &mut in0);
    let offsets = load_kept_bias_layer_blk::<Width, Cl, Kept, 128, 32>(device, bias_dm, layer_idx);

    let fill = |device: &mut Device, in_dm: &InDm| -> QuadReg {
        device
            .sub
            .begin(in_dm.view())
            .fetch::<m![WinKeys % 8, Inner % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Inner % 4]>()
            .collect::<m![WinKeys % 8, Inner % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Inner % 4]>()
            .to_trf()
    };
    let load_res_vrf = |device: &mut Device, res_dm: &ResDm| -> ResVrf {
        device
            .sub
            .begin(res_dm.view())
            .fetch::<m![Width % 128 / 32, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % 128 / 32, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .to_vrf()
    };
    let contract = |device: &mut Device, reg: &QuadReg, proj_dm: &mut ResDm| {
        let sums = Contraction::<Inner, Width>::packets::<
            m![Width % 256 / 8],
            m![Inner % 32 / 4],
            m![Width % 8],
            m![WinKeys / 8],
            Folded,
            m![WinKeys % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, &slab, reg)
        .vector_init()
        .vector_inter_slice_reduce::<Kept, m![Width % 128 / 8, Width % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &offsets)
        .vector_final();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![WinKeys % 8],
            m![Width % 128 / 4, WinKeys % 8],
            m![Width % 4],
            _,
            _,
        >(sums, proj_dm.view_mut());
    };
    let add_res_main = |device: &mut Device, proj_dm: &ResDm, res_vrf: &ResVrf, dst: &mut ResDm| {
        device
            .main
            .begin(proj_dm.view())
            .fetch::<m![Width % 128 / 32, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % 128 / 32, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, res_vrf)
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit_view(dst.view_mut());
    };
    let store = |device: &mut Device,
                 kept: &ResDm,
                 out_q: &mut HbmTensor<
        bf16,
        Chip,
        m![
            Quads,
            WinQuad4,
            Width / 128,
            Width % 128 / 32,
            WinKeys,
            Width % 32
        ],
    >,
                 q: usize| {
        kept.view().to_hbm_view(
            &mut device.tdma,
            out_q.view_mut().tile::<m![Quads], 1, m![
                Quads = 1 #{!} Quads,
                WinQuad4,
                Width / 128,
                Width % 128 / 32,
                WinKeys,
                Width % 32
            ]>(q),
        );
    };

    let next = prefetch(device);
    let r0 = fill(device, &in0);
    drop(in0);
    let rv0 = load_res_vrf(device, &res0);
    drop(res0);
    contract(device, &r0, &mut proj0);
    drop(r0);
    add_res_main(device, &proj0, &rv0, &mut out0);
    drop(rv0);
    store(device, &out0, &mut out_q, 0);
    drop(slab);
    (unsafe { out_q.reshape() }, next)
}

/// 2d) `out_proj + res` for `W=8`: `Sl = [Wins8(8), Inner/32(32)]` -> ALL 8 WINDOWS IN 1 SINGLE PASS,
/// ZERO intra-cluster `load_in` replication (`4 MB` total vs `8 MB`!), `2 x 4 KB` VRF `add_res`,
/// and `stage_fc1` (`27k`) 100% hidden under `contract` + `add_res`!
fn run_out_proj_res_w8<N>(
    device: &mut Device,
    slab: OutProj8WeightDm,
    bias_dm: &Out8BiasLayersDm,
    layer_idx: usize,
    input: &HeadMajor32<Win8, Inner>,
    res_dm: OutProj8ResDm,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Hidden32<Win8>, N) {
    type Cl = m![Width / 512];
    type Sl = m![Wins8, Inner / 32];
    type Kept = m![Wins8, Width % 512 / 256, WinKeys / 8];
    type Folded = m![Width % 512 / 256, Width % 256 / 8, WinKeys / 8, Width % 8];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Inner % 32]>;
    type ResDm = OutProj8ResDm;

    let in_dm: InDm = input.view().to_dm(&mut device.tdma);
    let offsets = load_kept_bias_layer_blk::<Width, Cl, Kept, 256, 32>(device, bias_dm, layer_idx);
    let next = prefetch(device);
    let reg: TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Inner % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Inner % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<m![WinKeys % 8, Inner % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Inner % 4]>()
        .collect::<m![WinKeys % 8, Inner % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Inner % 4]>()
        .to_trf();
    drop(in_dm);

    let mut proj_dm: ResDm = DmTensor::new();
    let sums = Contraction::<Inner, Width>::packets::<
        m![Width % 512 / 8],
        m![Inner % 32 / 4],
        m![Width % 8],
        m![WinKeys / 8],
        Folded,
        m![WinKeys % 8],
        4,
        _,
        _,
        _,
        _,
        _,
        _,
    >(device, &slab, &reg)
    .vector_init()
    .vector_inter_slice_reduce::<Kept, m![Width % 256 / 8, Width % 8]>(InterSliceReduceOpF32::Add)
    .vector_intra_slice_tag(TagMode::Zero)
    .vector_clip(ClipBinaryOpF32::Add, &offsets)
    .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![WinKeys % 8],
        m![Width % 256 / 4, WinKeys % 8],
        m![Width % 4],
        _,
        _,
    >(sums, proj_dm.view_mut());
    drop(reg);
    drop(slab);
    drop(offsets);

    // Tile residual addition in 2 halves (`4 KB` VRF each < `8 KB` VRF cap).
    let mut out_dm: ResDm = DmTensor::new();
    for h in 0..2 {
        let res_vrf: VrfTensor<
            f32,
            Chip,
            Cl,
            Kept,
            m![Width % 256 / 32 = 4, WinKeys % 8, Width % 32],
        > = device
            .sub
            .begin(res_dm.view().tile::<
                m![Width % 256 / 32],
                4,
                m![Width % 256 / 32 = 4 # 8, WinKeys % 8, Width % 32],
            >(h * 4))
            .fetch::<m![Width % 256 / 32 = 4, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % 256 / 32 = 4, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .to_vrf();
        device
            .main
            .begin(proj_dm.view().tile::<
                m![Width % 256 / 32],
                4,
                m![Width % 256 / 32 = 4 # 8, WinKeys % 8, Width % 32],
            >(h * 4))
            .fetch::<m![Width % 256 / 32 = 4, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % 256 / 32 = 4, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit_view(out_dm.view_mut().tile::<
                m![Width % 256 / 32],
                4,
                m![Width % 256 / 32 = 4 #{!} 8, WinKeys % 8, Width % 32],
            >(h * 4));
        drop(res_vrf);
    }
    drop(res_dm);
    drop(proj_dm);

    let mut out: HbmTensor<
        bf16,
        Chip,
        m![Wins8, Width / 256, Width % 256 / 32, WinKeys, Width % 32],
    > = HbmTensor::new();
    out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    (unsafe { out.reshape() }, next)
}

/// 3a) `fc1 + Gelu2x` for `W=1`: 256/256 active slices (`Sl = [4, 2, 32]`), 1x weight DMA (`8 MB`)
/// -> `Ffn32<Win1>`.
fn run_fc1_gelu_w1<N>(
    device: &mut Device,
    slab: Fc11WeightDm,
    bias_dm: &Fc11BiasLayersDm,
    layer_idx: usize,
    input: &Hidden32<Win1>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Ffn32<Win1>, N) {
    type Cl = m![Intermediate / 2048];
    type Sl = m![
        Intermediate % 2048 / 512,
        Intermediate % 512 / 256,
        Width / 32
    ];
    type Kept = m![
        Intermediate % 2048 / 512,
        Intermediate % 512 / 256,
        Intermediate % 256 / 128,
        WinKeys / 8
    ];
    type Folded = m![
        Intermediate % 256 / 128,
        Intermediate % 128 / 8,
        WinKeys / 8,
        Intermediate % 8
    ];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Width % 32]>;
    type OutDm =
        DmTensor<bf16, Chip, Cl, Kept, m![Intermediate % 128 / 32, WinKeys % 8, Intermediate % 32]>;

    let in_dm: InDm = input.view().to_dm(&mut device.tdma);
    let offsets = load_kept_bias_layer::<Intermediate, Cl, Kept, 128>(device, bias_dm, layer_idx);
    let next = prefetch(device);
    let reg: TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Width % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Width % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
        .collect::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
        .to_trf();
    drop(in_dm);

    let mut proj_dm: OutDm = DmTensor::new();
    let sums = Contraction::<Width, Intermediate>::packets::<
        m![Intermediate % 256 / 8],
        m![Width % 32 / 4],
        m![Intermediate % 8],
        m![WinKeys / 8],
        Folded,
        m![WinKeys % 8],
        4,
        _,
        _,
        _,
        _,
        _,
        _,
    >(device, &slab, &reg)
    .vector_init()
    .vector_inter_slice_reduce::<Kept, m![Intermediate % 128 / 8, Intermediate % 8]>(
        InterSliceReduceOpF32::Add,
    )
    .vector_intra_slice_tag(TagMode::Zero)
    .vector_clip(ClipBinaryOpF32::Add, &offsets)
    .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![WinKeys % 8],
        m![Intermediate % 128 / 4, WinKeys % 8],
        m![Intermediate % 4],
        _,
        _,
    >(sums, proj_dm.view_mut());
    drop(reg);
    drop(slab);

    let mut out_dm: OutDm = DmTensor::new();
    device
        .main
        .begin(proj_dm.view())
        .fetch::<
            m![Intermediate % 128 / 32, WinKeys % 8, Intermediate % 32 / 16],
            m![Intermediate % 16],
        >()
        .fetch_cast::<f32>()
        .collect::<
            m![Intermediate % 128 / 32, WinKeys % 8, Intermediate % 32 / 8],
            m![Intermediate % 8],
        >()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![Intermediate % 128 / 32, WinKeys % 8, Intermediate % 32 / 4],
            m![Intermediate % 4],
        >()
        .vector_stash()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            core::f32::consts::FRAC_1_SQRT_2,
        )
        .vector_fp_unary(FpUnaryOp::Erf)
        .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul1),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<
            m![Intermediate % 128 / 32, WinKeys % 8, Intermediate % 32 / 8],
            m![Intermediate % 8],
        >()
        .vector_final()
        .cast::<bf16, m![Intermediate % 8 # 16]>()
        .commit_trim::<m![Intermediate % 8]>()
        .commit_view(out_dm.view_mut());
    drop(proj_dm);

    let mut out: HbmTensor<
        bf16,
        Chip,
        m![
            Wins1,
            Intermediate / 128,
            Intermediate % 128 / 32,
            WinKeys,
            Intermediate % 32
        ],
    > = HbmTensor::new();
    out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    (unsafe { out.reshape() }, next)
}

/// 3b) `fc1 + Gelu2x` for `W=2, 4, 8`: `PackedLinear<Width, Intermediate, 512, 32>` with `WinPair2`
/// + optional `pre_in0` preloaded during `ln2(g=1)` on `Win8` (eliminates prologue stall!).
fn run_fc1_gelu_pairs<W: WindowSpan, Pairs: AxisName, N>(
    device: &mut Device,
    slab: Fc12WeightDm,
    bias_dm: &Fc12BiasLayersDm,
    layer_idx: usize,
    input: &Hidden32<W>,
    pre_in0: Option<Fc12InDm>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Ffn32<W>, N) {
    type Cl = m![Intermediate / 2048];
    type Sl = m![WinPair2, Intermediate % 2048 / 512, Width / 32];
    type Kept = m![
        WinPair2,
        Intermediate % 2048 / 512,
        Intermediate % 512 / 256,
        WinKeys / 8
    ];
    type Folded = m![
        Intermediate % 512 / 256,
        Intermediate % 256 / 8,
        WinKeys / 8,
        Intermediate % 8
    ];
    type InDm = Fc12InDm;
    type PairReg = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Width % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Width % 4],
    >;
    type OutDm =
        DmTensor<bf16, Chip, Cl, Kept, m![Intermediate % 256 / 32, WinKeys % 8, Intermediate % 32]>;

    let in_p: HbmTensorView<'_, bf16, Chip, m![Pairs, WinPair2, Width / 32, WinKeys, Width % 32]> =
        unsafe { input.view().reshape() };
    let mut out_p: HbmTensor<
        bf16,
        Chip,
        m![
            Pairs,
            WinPair2,
            Intermediate / 256,
            Intermediate % 256 / 32,
            WinKeys,
            Intermediate % 32
        ],
    > = HbmTensor::new();

    let load_in = |device: &mut Device, p: usize, dst: &mut InDm| {
        in_p.tile::<m![Pairs], 1, m![
            Pairs = 1 # Pairs,
            WinPair2,
            Width / 32,
            WinKeys,
            Width % 32
        ]>(p)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let fill = |device: &mut Device, in_dm: &InDm| -> PairReg {
        device
            .sub
            .begin(in_dm.view())
            .fetch::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
            .collect::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
            .to_trf()
    };

    let mut in0: InDm = match pre_in0 {
        Some(pre) => pre,
        None => {
            let mut buf: InDm = DmTensor::new();
            load_in(device, 0, &mut buf);
            buf
        }
    };
    let mut proj_tmp: OutDm = DmTensor::new();
    let mut out0: OutDm = DmTensor::new();
    let offsets =
        load_kept_bias_layer_blk::<Intermediate, Cl, Kept, 256, 128>(device, bias_dm, layer_idx);

    let contract = |device: &mut Device, reg: &PairReg, proj_dm: &mut OutDm| {
        let sums = Contraction::<Width, Intermediate>::packets::<
            m![Intermediate % 512 / 8],
            m![Width % 32 / 4],
            m![Intermediate % 8],
            m![WinKeys / 8],
            Folded,
            m![WinKeys % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, &slab, reg)
        .vector_init()
        .vector_inter_slice_reduce::<Kept, m![Intermediate % 256 / 8, Intermediate % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &offsets)
        .vector_final();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![WinKeys % 8],
            m![Intermediate % 256 / 4, WinKeys % 8],
            m![Intermediate % 4],
            _,
            _,
        >(sums, proj_dm.view_mut());
    };
    let gelu = |device: &mut Device, proj_dm: &OutDm, dst: &mut OutDm| {
        device
            .main
            .begin(proj_dm.view())
            .fetch::<
                m![Intermediate % 256 / 32, WinKeys % 8, Intermediate % 32 / 16],
                m![Intermediate % 16],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![Intermediate % 256 / 32, WinKeys % 8, Intermediate % 32 / 8],
                m![Intermediate % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Intermediate % 256 / 32, WinKeys % 8, Intermediate % 32 / 4],
                m![Intermediate % 4],
            >()
            .vector_stash()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                core::f32::consts::FRAC_1_SQRT_2,
            )
            .vector_fp_unary(FpUnaryOp::Erf)
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul1),
                BinaryArgMode::Mode10,
                Stash,
            )
            .vector_widen_concat::<
                m![Intermediate % 256 / 32, WinKeys % 8, Intermediate % 32 / 8],
                m![Intermediate % 8],
            >()
            .vector_final()
            .cast::<bf16, m![Intermediate % 8 # 16]>()
            .commit_trim::<m![Intermediate % 8]>()
            .commit_view(dst.view_mut());
    };
    let store = |device: &mut Device,
                 kept: &OutDm,
                 out_p: &mut HbmTensor<
        bf16,
        Chip,
        m![
            Pairs,
            WinPair2,
            Intermediate / 256,
            Intermediate % 256 / 32,
            WinKeys,
            Intermediate % 32
        ],
    >,
                 p: usize| {
        kept.view().to_hbm_view(
            &mut device.tdma,
            out_p.view_mut().tile::<m![Pairs], 1, m![
                Pairs = 1 #{!} Pairs,
                WinPair2,
                Intermediate / 256,
                Intermediate % 256 / 32,
                WinKeys,
                Intermediate % 32
            ]>(p),
        );
    };

    if const { Pairs::SIZE == 1 } {
        let next = prefetch(device);
        let r0 = fill(device, &in0);
        contract(device, &r0, &mut proj_tmp);
        drop(r0);
        gelu(device, &proj_tmp, &mut out0);
        store(device, &out0, &mut out_p, 0);
        drop(slab);
        return (unsafe { out_p.reshape() }, next);
    }

    let mut in1: InDm = DmTensor::new();
    let mut out1: OutDm = DmTensor::new();
    let mut r0 = fill(device, &in0);
    load_in(device, 1, &mut in1);
    let next = if const { Pairs::SIZE == 2 } {
        contract(device, &r0, &mut proj_tmp);
        let r1 = fill(device, &in1);
        let next = prefetch(device);
        drop(r0);
        gelu(device, &proj_tmp, &mut out0);
        store(device, &out0, &mut out_p, 0);
        contract(device, &r1, &mut proj_tmp);
        drop(r1);
        gelu(device, &proj_tmp, &mut out1);
        store(device, &out1, &mut out_p, 1);
        next
    } else {
        // Fully unrolled `Pairs::SIZE == 4` (`Win8`): eliminates loop-exit Cluster sync
        // and runs all 4 pairs back-to-back with `stage_fc2` 100% hidden!
        // Pair 0
        contract(device, &r0, &mut proj_tmp);
        let r1 = fill(device, &in1);
        load_in(device, 2, &mut in0);
        drop(r0);
        gelu(device, &proj_tmp, &mut out0);
        store(device, &out0, &mut out_p, 0);

        // Pair 1
        contract(device, &r1, &mut proj_tmp);
        r0 = fill(device, &in0);
        load_in(device, 3, &mut in1);
        drop(r1);
        gelu(device, &proj_tmp, &mut out1);
        store(device, &out1, &mut out_p, 1);

        // Pair 2
        contract(device, &r0, &mut proj_tmp);
        let r3 = fill(device, &in1);
        let next = prefetch(device);
        drop(r0);
        gelu(device, &proj_tmp, &mut out0);
        store(device, &out0, &mut out_p, 2);

        // Pair 3 — runs IMMEDIATELY on TU with ZERO stall!
        contract(device, &r3, &mut proj_tmp);
        drop(r3);
        gelu(device, &proj_tmp, &mut out1);
        store(device, &out1, &mut out_p, 3);
        next
    };
    drop(slab);
    (unsafe { out_p.reshape() }, next)
}

/// 4a) `fc2 + res` for `W=1`: 256/256 active slices (`Sl = [2, 128]`), 1x weight DMA (`8 MB`),
/// 128-way reduce -> 2x LESS `load_in` (`4 MB` vs `8 MB`) & `fill`, + `stage_qkv`!
fn run_fc2_res_w1<N>(
    device: &mut Device,
    slab: Fc21WeightDm,
    bias_dm: &Fc21BiasLayersDm,
    layer_idx: usize,
    input: &Ffn32<Win1>,
    residual: &Hidden32<Win1>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Hidden32<Win1>, N) {
    type Cl = m![Width / 512];
    type Sl = m![Width % 512 / 256, Intermediate / 32];
    type Kept = m![Width % 512 / 256, Width % 256 / 32, WinKeys / 8];
    type Folded = m![Width % 256 / 32, Width % 32 / 8, WinKeys / 8, Width % 8];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Intermediate % 32]>;
    type ResDm = DmTensor<bf16, Chip, Cl, Kept, m![WinKeys % 8, Width % 32]>;
    type ResVrf = VrfTensor<f32, Chip, Cl, Kept, m![WinKeys % 8, Width % 32]>;

    let in_dm: InDm = input.view().to_dm(&mut device.tdma);
    let offsets = load_kept_bias_layer::<Width, Cl, Kept, 32>(device, bias_dm, layer_idx);
    let res_dm: ResDm = residual.view().to_dm(&mut device.tdma);
    let next = prefetch(device);

    let reg: TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Intermediate % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Intermediate % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<
            m![WinKeys % 8, Intermediate % 32 / 4, WinKeys / 32],
            m![WinKeys % 32 / 8, Intermediate % 4],
        >()
        .collect::<
            m![WinKeys % 8, Intermediate % 32 / 4, WinKeys / 32],
            m![WinKeys % 32 / 8, Intermediate % 4],
        >()
        .to_trf();
    drop(in_dm);

    let res_vrf: ResVrf = device
        .sub
        .begin(res_dm.view())
        .fetch::<m![WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
        .to_vrf();
    drop(res_dm);

    let mut proj_dm: ResDm = DmTensor::new();
    let sums = Contraction::<Intermediate, Width>::packets::<
        m![Width % 256 / 8],
        m![Intermediate % 32 / 4],
        m![Width % 8],
        m![WinKeys / 8],
        Folded,
        m![WinKeys % 8],
        4,
        _,
        _,
        _,
        _,
        _,
        _,
    >(device, &slab, &reg)
    .vector_init()
    .vector_inter_slice_reduce::<Kept, m![Width % 32 / 8, Width % 8]>(InterSliceReduceOpF32::Add)
    .vector_intra_slice_tag(TagMode::Zero)
    .vector_clip(ClipBinaryOpF32::Add, &offsets)
    .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![WinKeys % 8],
        m![Width % 32 / 4, WinKeys % 8],
        m![Width % 4],
        _,
        _,
    >(sums, proj_dm.view_mut());
    drop(reg);
    drop(slab);

    let mut out_dm: ResDm = DmTensor::new();
    device
        .main
        .begin(proj_dm.view())
        .fetch::<m![WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &res_vrf)
        .vector_final()
        .cast::<bf16, m![Width % 8 # 16]>()
        .commit_trim::<m![Width % 8]>()
        .commit_view(out_dm.view_mut());
    drop(proj_dm);
    drop(res_vrf);

    let mut out: Hidden32<Win1> = HbmTensor::new();
    out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    (out, next)
}

/// 4b) `fc2 + res` for `W=2, 4, 8`: `PackedLinear<Intermediate, Width, 512, 32>` with `WinPair2`,
/// 128-way reduce (2x LESS `load_in` & `fill`, zero intra-cluster replication!), fully unrolled
/// `Pairs == 4` + cross-op `stage_qkv` prefetch!
fn run_fc2_res_pairs<W: WindowSpan, Pairs: AxisName, N>(
    device: &mut Device,
    slab: Fc22WeightDm,
    bias_dm: &Fc22BiasLayersDm,
    layer_idx: usize,
    input: &Ffn32<W>,
    residual: &Hidden32<W>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Hidden32<W>, N) {
    type Cl = m![Width / 512];
    type Sl = m![WinPair2, Intermediate / 32];
    type Kept = m![WinPair2, Width % 512 / 64, WinKeys / 8];
    type Folded = m![Width % 512 / 64, Width % 64 / 8, WinKeys / 8, Width % 8];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Intermediate % 32]>;
    type PairReg = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![
            Intermediate % 32 / 4,
            WinKeys / 32,
            WinKeys % 32 / 8,
            Intermediate % 4
        ],
    >;
    type ResDm = DmTensor<bf16, Chip, Cl, Kept, m![Width % 64 / 32, WinKeys % 8, Width % 32]>;
    type ResVrf = VrfTensor<f32, Chip, Cl, Kept, m![Width % 64 / 32, WinKeys % 8, Width % 32]>;

    let in_p: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            Pairs,
            WinPair2,
            Intermediate / 32,
            WinKeys,
            Intermediate % 32
        ],
    > = unsafe { input.view().reshape() };
    let res_p: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![
            Pairs,
            WinPair2,
            Width / 64,
            Width % 64 / 32,
            WinKeys,
            Width % 32
        ],
    > = unsafe { residual.view().reshape() };
    let mut out_p: HbmTensor<
        bf16,
        Chip,
        m![
            Pairs,
            WinPair2,
            Width / 64,
            Width % 64 / 32,
            WinKeys,
            Width % 32
        ],
    > = HbmTensor::new();

    let load_in = |device: &mut Device, p: usize, dst: &mut InDm| {
        in_p.tile::<m![Pairs], 1, m![
            Pairs = 1 # Pairs,
            WinPair2,
            Intermediate / 32,
            WinKeys,
            Intermediate % 32
        ]>(p)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let load_res = |device: &mut Device, p: usize, dst: &mut ResDm| {
        res_p
            .tile::<m![Pairs], 1, m![
                Pairs = 1 # Pairs,
                WinPair2,
                Width / 64,
                Width % 64 / 32,
                WinKeys,
                Width % 32
            ]>(p)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };

    let mut in0: InDm = DmTensor::new();
    let mut res0: ResDm = DmTensor::new();
    let mut proj_tmp: ResDm = DmTensor::new();
    let mut out0: ResDm = DmTensor::new();
    load_in(device, 0, &mut in0);
    let offsets = load_kept_bias_layer_blk::<Width, Cl, Kept, 64, 32>(device, bias_dm, layer_idx);

    let fill = |device: &mut Device, in_dm: &InDm| -> PairReg {
        device
            .sub
            .begin(in_dm.view())
            .fetch::<
                m![WinKeys % 8, Intermediate % 32 / 4, WinKeys / 32],
                m![WinKeys % 32 / 8, Intermediate % 4],
            >()
            .collect::<
                m![WinKeys % 8, Intermediate % 32 / 4, WinKeys / 32],
                m![WinKeys % 32 / 8, Intermediate % 4],
            >()
            .to_trf()
    };
    let load_res_vrf = |device: &mut Device, res_dm: &ResDm| -> ResVrf {
        device
            .sub
            .begin(res_dm.view())
            .fetch::<m![Width % 64 / 32, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % 64 / 32, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .to_vrf()
    };
    let contract = |device: &mut Device, reg: &PairReg, proj_dm: &mut ResDm| {
        let sums = Contraction::<Intermediate, Width>::packets::<
            m![Width % 512 / 8],
            m![Intermediate % 32 / 4],
            m![Width % 8],
            m![WinKeys / 8],
            Folded,
            m![WinKeys % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, &slab, reg)
        .vector_init()
        .vector_inter_slice_reduce::<Kept, m![Width % 64 / 8, Width % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &offsets)
        .vector_final();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![WinKeys % 8],
            m![Width % 64 / 4, WinKeys % 8],
            m![Width % 4],
            _,
            _,
        >(sums, proj_dm.view_mut());
    };
    let add_res_main = |device: &mut Device, proj_dm: &ResDm, res_vrf: &ResVrf, dst: &mut ResDm| {
        device
            .main
            .begin(proj_dm.view())
            .fetch::<m![Width % 64 / 32, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % 64 / 32, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, res_vrf)
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit_view(dst.view_mut());
    };
    let store = |device: &mut Device,
                 kept: &ResDm,
                 out_p: &mut HbmTensor<
        bf16,
        Chip,
        m![
            Pairs,
            WinPair2,
            Width / 64,
            Width % 64 / 32,
            WinKeys,
            Width % 32
        ],
    >,
                 p: usize| {
        kept.view().to_hbm_view(
            &mut device.tdma,
            out_p.view_mut().tile::<m![Pairs], 1, m![
                Pairs = 1 #{!} Pairs,
                WinPair2,
                Width / 64,
                Width % 64 / 32,
                WinKeys,
                Width % 32
            ]>(p),
        );
    };

    let next = if const { Pairs::SIZE == 1 } {
        load_res(device, 0, &mut res0);
        let next = prefetch(device);
        let r0 = fill(device, &in0);
        let rv0 = load_res_vrf(device, &res0);
        contract(device, &r0, &mut proj_tmp);
        drop(r0);
        add_res_main(device, &proj_tmp, &rv0, &mut out0);
        drop(rv0);
        store(device, &out0, &mut out_p, 0);
        next
    } else if const { Pairs::SIZE == 2 } {
        let mut in1: InDm = DmTensor::new();
        let mut res1: ResDm = DmTensor::new();
        let mut out1: ResDm = DmTensor::new();

        let r0 = fill(device, &in0);
        load_res(device, 0, &mut res0);
        load_in(device, 1, &mut in1);
        load_res(device, 1, &mut res1);
        let next = prefetch(device);

        contract(device, &r0, &mut proj_tmp);
        let rv0 = load_res_vrf(device, &res0);
        let r1 = fill(device, &in1);
        drop(r0);
        add_res_main(device, &proj_tmp, &rv0, &mut out0);
        drop(rv0);
        store(device, &out0, &mut out_p, 0);

        contract(device, &r1, &mut proj_tmp);
        let rv1 = load_res_vrf(device, &res1);
        drop(r1);
        add_res_main(device, &proj_tmp, &rv1, &mut out1);
        drop(rv1);
        store(device, &out1, &mut out_p, 1);
        next
    } else {
        // Fully unrolled `Pairs::SIZE == 4` (`Win8`): eliminates the `8.8k` loop-exit Cluster sync
        // stall, defers `load_res(0)` past `fill(in0)`, and overlaps `stage_qkv` 100% with pairs 2 & 3!
        let mut in1: InDm = DmTensor::new();
        let mut res1: ResDm = DmTensor::new();
        let mut out1: ResDm = DmTensor::new();

        let r0 = fill(device, &in0);
        load_res(device, 0, &mut res0);
        load_in(device, 1, &mut in1);
        load_res(device, 1, &mut res1);

        // Pair 0
        contract(device, &r0, &mut proj_tmp);
        let rv0 = load_res_vrf(device, &res0);
        let r1 = fill(device, &in1);
        load_in(device, 2, &mut in0);
        drop(r0);
        add_res_main(device, &proj_tmp, &rv0, &mut out0);
        drop(rv0);
        store(device, &out0, &mut out_p, 0);
        load_res(device, 2, &mut res0);

        // Pair 1
        contract(device, &r1, &mut proj_tmp);
        let rv1 = load_res_vrf(device, &res1);
        let r2 = fill(device, &in0);
        load_in(device, 3, &mut in1);
        drop(r1);
        add_res_main(device, &proj_tmp, &rv1, &mut out1);
        drop(rv1);
        store(device, &out1, &mut out_p, 1);
        load_res(device, 3, &mut res1);

        // Free TDMA window (`42k` of pairs 2 & 3 compute!) -> 100% hidden `stage_qkv`!
        let next = prefetch(device);

        // Pair 2
        contract(device, &r2, &mut proj_tmp);
        let rv2 = load_res_vrf(device, &res0);
        let r3 = fill(device, &in1);
        drop(r2);
        add_res_main(device, &proj_tmp, &rv2, &mut out0);
        drop(rv2);
        store(device, &out0, &mut out_p, 2);

        // Pair 3 — runs IMMEDIATELY on TU with ZERO stall!
        contract(device, &r3, &mut proj_tmp);
        let rv3 = load_res_vrf(device, &res1);
        drop(r3);
        add_res_main(device, &proj_tmp, &rv3, &mut out1);
        drop(rv3);
        store(device, &out1, &mut out_p, 3);
        next
    };
    drop(slab);
    (unsafe { out_p.reshape() }, next)
}

/// 5a) `linear_1 + Gelu2x` for `W=1`: 1x weight DMA (`2 MB`, 256/256 slices).
fn run_linear1_gelu_w1<N>(
    device: &mut Device,
    proj: &PackedLinear<Width, Projected, 256, 32>,
    slab: Linear11WeightDm,
    input: &Hidden32<Win1>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Proj32<Win1>, N) {
    type Cl = m![Projected / 512];
    type Sl = m![Projected % 512 / 256, Projected % 256 / 64, Width / 32];
    type Kept = m![
        Projected % 512 / 256,
        Projected % 256 / 64,
        Projected % 64 / 32,
        WinKeys / 8
    ];
    type Folded = m![
        Projected % 64 / 32,
        Projected % 32 / 8,
        WinKeys / 8,
        Projected % 8
    ];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Width % 32]>;
    type OutDm = DmTensor<bf16, Chip, Cl, Kept, m![WinKeys % 8, Projected % 32]>;

    let in_dm: InDm = input.view().to_dm(&mut device.tdma);
    let offsets = load_kept_bias::<Projected, Cl, Kept, 32>(device, &proj.bias);
    let next = prefetch(device);
    let reg: TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Width % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Width % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
        .collect::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
        .to_trf();
    drop(in_dm);

    let mut proj_dm: OutDm = DmTensor::new();
    let sums = Contraction::<Width, Projected>::packets::<
        m![Projected % 64 / 8],
        m![Width % 32 / 4],
        m![Projected % 8],
        m![WinKeys / 8],
        Folded,
        m![WinKeys % 8],
        4,
        _,
        _,
        _,
        _,
        _,
        _,
    >(device, &slab, &reg)
    .vector_init()
    .vector_inter_slice_reduce::<Kept, m![Projected % 32 / 8, Projected % 8]>(
        InterSliceReduceOpF32::Add,
    )
    .vector_intra_slice_tag(TagMode::Zero)
    .vector_clip(ClipBinaryOpF32::Add, &offsets)
    .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![WinKeys % 8],
        m![Projected % 32 / 4, WinKeys % 8],
        m![Projected % 4],
        _,
        _,
    >(sums, proj_dm.view_mut());
    drop(reg);
    drop(slab);

    let mut out_dm: OutDm = DmTensor::new();
    device
        .main
        .begin(proj_dm.view())
        .fetch::<m![WinKeys % 8, Projected % 32 / 16], m![Projected % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![WinKeys % 8, Projected % 32 / 8], m![Projected % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![WinKeys % 8, Projected % 32 / 4], m![Projected % 4]>()
        .vector_stash()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            core::f32::consts::FRAC_1_SQRT_2,
        )
        .vector_fp_unary(FpUnaryOp::Erf)
        .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul1),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<m![WinKeys % 8, Projected % 32 / 8], m![Projected % 8]>()
        .vector_final()
        .cast::<bf16, m![Projected % 8 # 16]>()
        .commit_trim::<m![Projected % 8]>()
        .commit_view(out_dm.view_mut());
    drop(proj_dm);

    let mut out: Proj32<Win1> = HbmTensor::new();
    out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    (out, next)
}

/// 5b) `linear_1 + Gelu2x` for `W=2`: `WinPair2`, 256/256 slices, 1 pass!
fn run_linear1_gelu_w2<N>(
    device: &mut Device,
    proj: &PackedLinear<Width, Projected, 256, 32>,
    slab: Linear12WeightDm,
    input: &Hidden32<Win2>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Proj32<Win2>, N) {
    type Cl = m![Projected / 512];
    type Sl = m![
        WinPair2,
        Projected % 512 / 256,
        Projected % 256 / 128,
        Width / 32
    ];
    type Kept = m![
        WinPair2,
        Projected % 512 / 256,
        Projected % 256 / 128,
        Projected % 128 / 64,
        WinKeys / 8
    ];
    type Folded = m![
        Projected % 128 / 64,
        Projected % 64 / 8,
        WinKeys / 8,
        Projected % 8
    ];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Width % 32]>;
    type OutDm =
        DmTensor<bf16, Chip, Cl, Kept, m![Projected % 64 / 32, WinKeys % 8, Projected % 32]>;

    let in_v: HbmTensorView<'_, bf16, Chip, m![WinPair2, Width / 32, WinKeys, Width % 32]> =
        unsafe { input.view().reshape() };
    let in_dm: InDm = in_v.to_dm(&mut device.tdma);
    let offsets = load_kept_bias::<Projected, Cl, Kept, 64>(device, &proj.bias);
    let next = prefetch(device);
    let reg: TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Width % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Width % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
        .collect::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
        .to_trf();
    drop(in_dm);

    let mut proj_dm: OutDm = DmTensor::new();
    let sums = Contraction::<Width, Projected>::packets::<
        m![Projected % 128 / 8],
        m![Width % 32 / 4],
        m![Projected % 8],
        m![WinKeys / 8],
        Folded,
        m![WinKeys % 8],
        4,
        _,
        _,
        _,
        _,
        _,
        _,
    >(device, &slab, &reg)
    .vector_init()
    .vector_inter_slice_reduce::<Kept, m![Projected % 64 / 8, Projected % 8]>(
        InterSliceReduceOpF32::Add,
    )
    .vector_intra_slice_tag(TagMode::Zero)
    .vector_clip(ClipBinaryOpF32::Add, &offsets)
    .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![WinKeys % 8],
        m![Projected % 64 / 4, WinKeys % 8],
        m![Projected % 4],
        _,
        _,
    >(sums, proj_dm.view_mut());
    drop(reg);
    drop(slab);

    let mut out_dm: OutDm = DmTensor::new();
    device
        .main
        .begin(proj_dm.view())
        .fetch::<m![Projected % 64 / 32, WinKeys % 8, Projected % 32 / 16], m![Projected % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Projected % 64 / 32, WinKeys % 8, Projected % 32 / 8], m![Projected % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<
            m![Projected % 64 / 32, WinKeys % 8, Projected % 32 / 4],
            m![Projected % 4],
        >()
        .vector_stash()
        .vector_fp_binary(
            FpBinaryOp::MulF(FpMulAlu::Mul0),
            core::f32::consts::FRAC_1_SQRT_2,
        )
        .vector_fp_unary(FpUnaryOp::Erf)
        .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
        .vector_fp_binary_with_mode(
            FpBinaryOp::MulF(FpMulAlu::Mul1),
            BinaryArgMode::Mode10,
            Stash,
        )
        .vector_widen_concat::<
            m![Projected % 64 / 32, WinKeys % 8, Projected % 32 / 8],
            m![Projected % 8],
        >()
        .vector_final()
        .cast::<bf16, m![Projected % 8 # 16]>()
        .commit_trim::<m![Projected % 8]>()
        .commit_view(out_dm.view_mut());
    drop(proj_dm);

    let mut out: HbmTensor<
        bf16,
        Chip,
        m![
            WinPair2,
            Projected / 64,
            Projected % 64 / 32,
            WinKeys,
            Projected % 32
        ],
    > = HbmTensor::new();
    out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    (unsafe { out.reshape() }, next)
}

/// 5c) `linear_1 + Gelu2x` for `W=4, 8`: `WinQuad4`, 256/256 slices, 1 pass for `W=4`, 2 passes for `W=8`!
fn run_linear1_gelu_quads<W: WindowSpan, Quads: AxisName, N>(
    device: &mut Device,
    proj: &PackedLinear<Width, Projected, 256, 32>,
    slab: Linear14WeightDm,
    input: &Hidden32<W>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Proj32<W>, N) {
    type Cl = m![Projected / 512];
    type Sl = m![WinQuad4, Projected % 512 / 256, Width / 32];
    type Kept = m![
        WinQuad4,
        Projected % 512 / 256,
        Projected % 256 / 128,
        WinKeys / 8
    ];
    type Folded = m![
        Projected % 256 / 128,
        Projected % 128 / 8,
        WinKeys / 8,
        Projected % 8
    ];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Width % 32]>;
    type QuadReg = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Width % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, Width % 4],
    >;
    type OutDm =
        DmTensor<bf16, Chip, Cl, Kept, m![Projected % 128 / 32, WinKeys % 8, Projected % 32]>;

    let in_q: HbmTensorView<'_, bf16, Chip, m![Quads, WinQuad4, Width / 32, WinKeys, Width % 32]> =
        unsafe { input.view().reshape() };
    let mut out_q: HbmTensor<
        bf16,
        Chip,
        m![
            Quads,
            WinQuad4,
            Projected / 128,
            Projected % 128 / 32,
            WinKeys,
            Projected % 32
        ],
    > = HbmTensor::new();

    let load_in = |device: &mut Device, q: usize, dst: &mut InDm| {
        in_q.tile::<m![Quads], 1, m![
            Quads = 1 # Quads,
            WinQuad4,
            Width / 32,
            WinKeys,
            Width % 32
        ]>(q)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let fill = |device: &mut Device, in_dm: &InDm| -> QuadReg {
        device
            .sub
            .begin(in_dm.view())
            .fetch::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
            .collect::<m![WinKeys % 8, Width % 32 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Width % 4]>()
            .to_trf()
    };
    let offsets = load_kept_bias::<Projected, Cl, Kept, 128>(device, &proj.bias);
    let contract = |device: &mut Device, reg: &QuadReg, proj_dm: &mut OutDm| {
        let sums = Contraction::<Width, Projected>::packets::<
            m![Projected % 256 / 8],
            m![Width % 32 / 4],
            m![Projected % 8],
            m![WinKeys / 8],
            Folded,
            m![WinKeys % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, &slab, reg)
        .vector_init()
        .vector_inter_slice_reduce::<Kept, m![Projected % 128 / 8, Projected % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &offsets)
        .vector_final();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![WinKeys % 8],
            m![Projected % 128 / 4, WinKeys % 8],
            m![Projected % 4],
            _,
            _,
        >(sums, proj_dm.view_mut());
    };
    let gelu = |device: &mut Device, proj_dm: &OutDm, dst: &mut OutDm| {
        device
            .main
            .begin(proj_dm.view())
            .fetch::<
                m![Projected % 128 / 32, WinKeys % 8, Projected % 32 / 16],
                m![Projected % 16],
            >()
            .fetch_cast::<f32>()
            .collect::<
                m![Projected % 128 / 32, WinKeys % 8, Projected % 32 / 8],
                m![Projected % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Projected % 128 / 32, WinKeys % 8, Projected % 32 / 4],
                m![Projected % 4],
            >()
            .vector_stash()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                core::f32::consts::FRAC_1_SQRT_2,
            )
            .vector_fp_unary(FpUnaryOp::Erf)
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul1),
                BinaryArgMode::Mode10,
                Stash,
            )
            .vector_widen_concat::<
                m![Projected % 128 / 32, WinKeys % 8, Projected % 32 / 8],
                m![Projected % 8],
            >()
            .vector_final()
            .cast::<bf16, m![Projected % 8 # 16]>()
            .commit_trim::<m![Projected % 8]>()
            .commit_view(dst.view_mut());
    };
    let store = |device: &mut Device,
                 kept: &OutDm,
                 out_q: &mut HbmTensor<
        bf16,
        Chip,
        m![
            Quads,
            WinQuad4,
            Projected / 128,
            Projected % 128 / 32,
            WinKeys,
            Projected % 32
        ],
    >,
                 q: usize| {
        kept.view().to_hbm_view(
            &mut device.tdma,
            out_q.view_mut().tile::<m![Quads], 1, m![
                Quads = 1 #{!} Quads,
                WinQuad4,
                Projected / 128,
                Projected % 128 / 32,
                WinKeys,
                Projected % 32
            ]>(q),
        );
    };

    let mut in0: InDm = DmTensor::new();
    let mut proj_tmp: OutDm = DmTensor::new();
    let mut out0: OutDm = DmTensor::new();
    load_in(device, 0, &mut in0);
    let next = if const { Quads::SIZE == 1 } {
        let next = prefetch(device);
        let r0 = fill(device, &in0);
        contract(device, &r0, &mut proj_tmp);
        drop(r0);
        gelu(device, &proj_tmp, &mut out0);
        store(device, &out0, &mut out_q, 0);
        next
    } else {
        let mut in1: InDm = DmTensor::new();
        let mut out1: OutDm = DmTensor::new();
        let r0 = fill(device, &in0);
        load_in(device, 1, &mut in1);
        let next = prefetch(device);
        contract(device, &r0, &mut proj_tmp);
        let r1 = fill(device, &in1);
        drop(r0);
        gelu(device, &proj_tmp, &mut out0);
        store(device, &out0, &mut out_q, 0);
        contract(device, &r1, &mut proj_tmp);
        drop(r1);
        gelu(device, &proj_tmp, &mut out1);
        store(device, &out1, &mut out_q, 1);
        next
    };
    drop(slab);
    (unsafe { out_q.reshape() }, next)
}

def_run_linear2_out_single!(
    run_linear2_out_w1,
    Win1,
    Linear21WeightDm,
    Rows128,
    m![1 # 2, Text % 1024 / 512, Text % 512 / 256, Projected / 32],
    m![1 # 2, Text % 1024 / 512, Text % 512 / 256, Text % 256 / 128, WinKeys / 8],
    m![Wins1, Projected / 32, WinKeys, Projected % 32],
    m![WinKeys, Text],
);

def_run_linear2_out_single!(
    run_linear2_out_w2,
    Win2,
    Linear22WeightDm,
    Rows256,
    m![
        WinPair2,
        Text % 1024 / 512,
        Text % 512 / 256,
        Projected / 32
    ],
    m![
        WinPair2,
        Text % 1024 / 512,
        Text % 512 / 256,
        Text % 256 / 128,
        WinKeys / 8
    ],
    m![WinPair2, Projected / 32, WinKeys, Projected % 32],
    m![WinPair2, WinKeys, Text],
);

/// 6c) `linear_2` for `W=4, 8`: `WinQuad4`, 256/256 slices, `NR = 256` (`512 B` contiguous row
/// bursts — 4x wider HBM stores, 1 pass for `W=4`, 2 passes for `W=8`)!
fn run_linear2_out_quads<W: WindowSpan, Quads: AxisName>(
    device: &mut Device,
    proj: &PackedLinear<Projected, Text, 512, 32>,
    slab: Linear24WeightDm,
    input: &Proj32<W>,
) -> HbmTensor<bf16, Chip, m![{ Symbol<W::Rows> }, Text]> {
    type Cl = m![Text / 1024];
    type Sl = m![WinQuad4, Text % 1024 / 512, Projected / 32];
    type Kept = m![WinQuad4, Text % 1024 / 512, Text % 512 / 256, WinKeys / 8];
    type Folded = m![Text % 512 / 256, Text % 256 / 8, WinKeys / 8, Text % 8];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Projected % 32]>;
    type QuadReg = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![
            Projected % 32 / 4,
            WinKeys / 32,
            WinKeys % 32 / 8,
            Projected % 4
        ],
    >;
    type OutDm = DmTensor<bf16, Chip, Cl, Kept, m![WinKeys % 8, Text % 256]>;

    let in_q: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![Quads, WinQuad4, Projected / 32, WinKeys, Projected % 32],
    > = unsafe { input.view().reshape() };
    let mut out_q: HbmTensor<bf16, Chip, m![Quads, WinQuad4, WinKeys, Text]> = HbmTensor::new();

    let load_in = |device: &mut Device, q: usize, dst: &mut InDm| {
        in_q.tile::<m![Quads], 1, m![
            Quads = 1 # Quads,
            WinQuad4,
            Projected / 32,
            WinKeys,
            Projected % 32
        ]>(q)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let fill = |device: &mut Device, in_dm: &InDm| -> QuadReg {
        device
            .sub
            .begin(in_dm.view())
            .fetch::<
                m![WinKeys % 8, Projected % 32 / 4, WinKeys / 32],
                m![WinKeys % 32 / 8, Projected % 4],
            >()
            .collect::<
                m![WinKeys % 8, Projected % 32 / 4, WinKeys / 32],
                m![WinKeys % 32 / 8, Projected % 4],
            >()
            .to_trf()
    };
    let offsets = load_kept_bias::<Text, Cl, Kept, 256>(device, &proj.bias);
    let contract = |device: &mut Device, reg: &QuadReg, dst: &mut OutDm| {
        let sums = Contraction::<Projected, Text>::packets::<
            m![Text % 512 / 8],
            m![Projected % 32 / 4],
            m![Text % 8],
            m![WinKeys / 8],
            Folded,
            m![WinKeys % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, &slab, reg)
        .vector_init()
        .vector_inter_slice_reduce::<Kept, m![Text % 256 / 8, Text % 8]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &offsets)
        .vector_final();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![WinKeys % 8],
            m![Text % 256 / 4, WinKeys % 8],
            m![Text % 4],
            _,
            _,
        >(sums, dst.view_mut());
    };
    let store = |device: &mut Device,
                 kept: &OutDm,
                 out_q: &mut HbmTensor<bf16, Chip, m![Quads, WinQuad4, WinKeys, Text]>,
                 q: usize| {
        kept.view().to_hbm_view(
            &mut device.tdma,
            out_q.view_mut().tile::<m![Quads], 1, m![
                Quads = 1 #{!} Quads,
                WinQuad4,
                WinKeys,
                Text
            ]>(q),
        );
    };

    let mut in0: InDm = DmTensor::new();
    let mut out0: OutDm = DmTensor::new();
    load_in(device, 0, &mut in0);
    if const { Quads::SIZE == 1 } {
        let r0 = fill(device, &in0);
        contract(device, &r0, &mut out0);
        drop(r0);
        store(device, &out0, &mut out_q, 0);
    } else {
        let mut in1: InDm = DmTensor::new();
        let mut out1: OutDm = DmTensor::new();
        let r0 = fill(device, &in0);
        load_in(device, 1, &mut in1);
        contract(device, &r0, &mut out0);
        let r1 = fill(device, &in1);
        drop(r0);
        store(device, &out0, &mut out_q, 0);
        contract(device, &r1, &mut out1);
        drop(r1);
        store(device, &out1, &mut out_q, 1);
    }
    drop(slab);
    unsafe { out_q.reshape() }
}

/// 7a) `conv_out` for `W=1`: `[Rows128, Flat]` -> `Hidden32<Win1>` (1x weight DMA, 256/256 slices).
fn run_conv_out_w1(
    device: &mut Device,
    slab: ConvOut1WeightDm,
    input: &HbmTensor<bf16, Chip, m![Rows128, Flat]>,
) -> Hidden32<Win1> {
    type Cl = m![Width / 512];
    type Sl = m![Width % 512 / 256, Flat / 64];
    type Kept = m![Width % 512 / 256, Width % 256 / 32, WinKeys / 8];
    type Folded = m![Width % 256 / 32, Width % 32 / 8, WinKeys / 8, Width % 8];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Flat % 64]>;
    type OutDm = DmTensor<bf16, Chip, Cl, Kept, m![WinKeys % 8, Width % 32]>;

    let in_view: HbmTensorView<'_, bf16, Chip, m![WinKeys, Flat]> =
        unsafe { input.view().reshape() };
    let in_dm: InDm = in_view.to_dm(&mut device.tdma);
    let reg: TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Flat % 64 / 4, WinKeys / 32, WinKeys % 32 / 8, Flat % 4],
    > = device
        .sub
        .begin(in_dm.view())
        .fetch::<m![WinKeys % 8, Flat % 64 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Flat % 4]>()
        .collect::<m![WinKeys % 8, Flat % 64 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Flat % 4]>()
        .to_trf();
    drop(in_dm);

    let mut out_dm: OutDm = DmTensor::new();
    let sums = Contraction::<Flat, Width>::packets::<
        m![Width % 256 / 8],
        m![Flat % 64 / 4],
        m![Width % 8],
        m![WinKeys / 8],
        Folded,
        m![WinKeys % 8],
        4,
        _,
        _,
        _,
        _,
        _,
        _,
    >(device, &slab, &reg)
    .vector_init()
    .vector_inter_slice_reduce::<Kept, m![Width % 32 / 8, Width % 8]>(InterSliceReduceOpF32::Add)
    .vector_final();
    Rounded::tail::<
        _,
        _,
        _,
        _,
        m![WinKeys % 8],
        m![Width % 32 / 4, WinKeys % 8],
        m![Width % 4],
        _,
        _,
    >(sums, out_dm.view_mut());
    drop(reg);
    drop(slab);

    let mut out: Hidden32<Win1> = HbmTensor::new();
    out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    out
}

/// 7b) `conv_out` for `W=2, 4, 8`: `[W::Rows, Flat]` -> `Hidden32<W>` with `WinPair2` on slices
/// (`Sl = [WinPair2(2), Flat/64(128)]` -> ZERO intra-cluster `load_in` replication, 2x faster DMA!).
fn run_conv_out_pairs<W: WindowSpan, Pairs: AxisName>(
    device: &mut Device,
    slab: ConvOut2WeightDm,
    input: &HbmTensor<bf16, Chip, m![{ Symbol<W::Rows> }, Flat]>,
) -> Hidden32<W> {
    type Cl = m![Width / 512];
    type Sl = m![WinPair2, Flat / 64];
    type Kept = m![WinPair2, Width % 512 / 64, WinKeys / 8];
    type Folded = m![Width % 512 / 64, Width % 64 / 8, WinKeys / 8, Width % 8];
    type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Flat % 64]>;
    type PairReg = TrfTensor<
        bf16,
        Chip,
        Cl,
        Sl,
        m![WinKeys % 8],
        m![Flat % 64 / 4, WinKeys / 32, WinKeys % 32 / 8, Flat % 4],
    >;
    type OutDm = DmTensor<bf16, Chip, Cl, Kept, m![Width % 64 / 32, WinKeys % 8, Width % 32]>;

    let in_p: HbmTensorView<'_, bf16, Chip, m![Pairs, WinPair2, WinKeys, Flat]> =
        unsafe { input.view().reshape() };
    let mut out_p: HbmTensor<
        bf16,
        Chip,
        m![
            Pairs,
            WinPair2,
            Width / 64,
            Width % 64 / 32,
            WinKeys,
            Width % 32
        ],
    > = HbmTensor::new();

    let load_in = |device: &mut Device, p: usize, dst: &mut InDm| {
        in_p.tile::<m![Pairs], 1, m![Pairs = 1 # Pairs, WinPair2, WinKeys, Flat]>(p)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let fill = |device: &mut Device, in_dm: &InDm| -> PairReg {
        device
            .sub
            .begin(in_dm.view())
            .fetch::<m![WinKeys % 8, Flat % 64 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Flat % 4]>()
            .collect::<m![WinKeys % 8, Flat % 64 / 4, WinKeys / 32], m![WinKeys % 32 / 8, Flat % 4]>()
            .to_trf()
    };
    let contract = |device: &mut Device, reg: &PairReg, dst: &mut OutDm| {
        let sums = Contraction::<Flat, Width>::packets::<
            m![Width % 512 / 8],
            m![Flat % 64 / 4],
            m![Width % 8],
            m![WinKeys / 8],
            Folded,
            m![WinKeys % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, &slab, reg)
        .vector_init()
        .vector_inter_slice_reduce::<Kept, m![Width % 64 / 8, Width % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![WinKeys % 8],
            m![Width % 64 / 4, WinKeys % 8],
            m![Width % 4],
            _,
            _,
        >(sums, dst.view_mut());
    };
    let store = |device: &mut Device,
                 kept: &OutDm,
                 out_p: &mut HbmTensor<
        bf16,
        Chip,
        m![
            Pairs,
            WinPair2,
            Width / 64,
            Width % 64 / 32,
            WinKeys,
            Width % 32
        ],
    >,
                 p: usize| {
        kept.view().to_hbm_view(
            &mut device.tdma,
            out_p.view_mut().tile::<m![Pairs], 1, m![
                Pairs = 1 #{!} Pairs,
                WinPair2,
                Width / 64,
                Width % 64 / 32,
                WinKeys,
                Width % 32
            ]>(p),
        );
    };

    let mut in0: InDm = DmTensor::new();
    let mut out0: OutDm = DmTensor::new();
    load_in(device, 0, &mut in0);
    if const { Pairs::SIZE == 1 } {
        let r0 = fill(device, &in0);
        contract(device, &r0, &mut out0);
        drop(r0);
        store(device, &out0, &mut out_p, 0);
    } else {
        let mut in1: InDm = DmTensor::new();
        let mut out1: OutDm = DmTensor::new();
        let mut r0 = fill(device, &in0);
        load_in(device, 1, &mut in1);
        if const { Pairs::SIZE >= 4 } {
            for pair in 0..Pairs::SIZE / 2 - 1 {
                let p0 = 2 * pair;
                let p1 = p0 + 1;

                contract(device, &r0, &mut out0);
                let r1 = fill(device, &in1);
                load_in(device, p0 + 2, &mut in0);
                drop(r0);
                store(device, &out0, &mut out_p, p0);

                contract(device, &r1, &mut out1);
                r0 = fill(device, &in0);
                load_in(device, p1 + 2, &mut in1);
                drop(r1);
                store(device, &out1, &mut out_p, p1);
            }
        }
        let last0 = Pairs::SIZE - 2;
        let last1 = Pairs::SIZE - 1;
        contract(device, &r0, &mut out0);
        let r1 = fill(device, &in1);
        drop(r0);
        store(device, &out0, &mut out_p, last0);
        contract(device, &r1, &mut out1);
        drop(r1);
        store(device, &out1, &mut out_p, last1);
    }
    drop(slab);
    unsafe { out_p.reshape() }
}

fn load_ln_layer_vrf(
    device: &mut Device,
    dm: &LnAllDm,
    layer_idx: usize,
    slot: usize,
) -> LnParamVrf {
    device
        .sub
        .begin(
            dm.view()
                .tile::<m![Layers24], 1, m![Layers24 = 1 # 24, Ln4, Width % 32]>(layer_idx)
                .tile::<m![Ln4], 1, m![Layers24 = 1 # 24, Ln4 = 1 # 4, Width % 32]>(slot),
        )
        .fetch::<m![Width % 32 / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Width % 32 / 8], m![Width % 8]>()
        .to_vrf()
}

fn forward_hidden32_vrf<W: WindowSpan, N, P>(
    device: &mut Device,
    load_params: impl FnOnce(&mut Device) -> (LnParamVrf, LnParamVrf),
    input: &Hidden32<W>,
    prefetch: impl FnOnce(&mut Device) -> N,
    preload: impl FnOnce(
        &mut Device,
        &HbmTensorView<'_, bf16, Chip, m![{ Symbol<W::Wins> }, Width / 32, WinKeys, Width % 32]>,
    ) -> P,
) -> (Hidden32<W>, N, P) {
    type TileDm<W> = DmTensor<
        bf16,
        Chip,
        LnCl,
        LnSl,
        m![{ Symbol<<W as WindowSpan>::LnBatch> }, WinKeys % 8, Width % 32],
    >;

    let in_g: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ LnG<W> }, { Symbol<W::LnBatch> }, Width / 32, WinKeys, Width % 32],
    > = unsafe { input.view().reshape() };
    let load_g = |device: &mut Device, g: usize, dst: &mut TileDm<W>| {
        in_g.tile::<LnG<W>, 1, m![
            { LnG<W> } = 1 # ({ LnG<W> }),
            { Symbol<W::LnBatch> },
            Width / 32,
            WinKeys,
            Width % 32
        ]>(g)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };

    let mut x0: TileDm<W> = DmTensor::new();
    let mut y0: TileDm<W> = DmTensor::new();
    load_g(device, 0, &mut x0);
    // Overlap `sub` VRF fetch of hoisted LN params with `load_g(0)` DMA!
    let (w_vrf, b_vrf) = load_params(device);

    let norm_one = |device: &mut Device, x_dm: &TileDm<W>, y_dm: &mut TileDm<W>| {
        let mean_red: DmTensor<
            f32,
            Chip,
            LnCl,
            LnAllRed,
            m![{ Symbol<W::LnBatch> }, WinKeys % 8, 1 # 8],
        > = device
            .main
            .begin(x_dm.view())
            .fetch::<m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 4],
                m![Width % 4],
            >()
            .vector_intra_slice_reduce::<Width, m![{ Symbol<W::LnBatch> }, WinKeys % 8], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_fp_div(const { Width::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<LnAllRed, m![{ Symbol<W::LnBatch> }, WinKeys % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mean_dm: DmTensor<
            f32,
            Chip,
            LnCl,
            LnSl,
            m![{ Symbol<W::LnBatch> }, WinKeys % 8, 1 # 8],
        > = unsafe { mean_red.reshape() };
        let mean_vrf: VrfTensor<
            f32,
            Chip,
            LnCl,
            LnSl,
            m![{ Symbol<W::LnBatch> }, WinKeys % 8, 1 # 8],
        > = device
            .sub
            .begin(mean_dm.view())
            .fetch::<m![{ Symbol<W::LnBatch> }, WinKeys % 8], m![1 # 8]>()
            .collect::<m![{ Symbol<W::LnBatch> }, WinKeys % 8], m![1 # 8]>()
            .to_vrf();
        drop(mean_dm);

        let var_red: DmTensor<
            f32,
            Chip,
            LnCl,
            LnAllRed,
            m![{ Symbol<W::LnBatch> }, WinKeys % 8, 1 # 8],
        > = device
            .main
            .begin(x_dm.view())
            .fetch::<m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 4],
                m![Width % 4],
            >()
            .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_intra_slice_reduce::<Width, m![{ Symbol<W::LnBatch> }, WinKeys % 8], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_fp_div(const { Width::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<LnAllRed, m![{ Symbol<W::LnBatch> }, WinKeys % 8]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let var_dm: DmTensor<
            f32,
            Chip,
            LnCl,
            LnSl,
            m![{ Symbol<W::LnBatch> }, WinKeys % 8, 1 # 8],
        > = unsafe { var_red.reshape() };
        let rstd_vrf: VrfTensor<
            f32,
            Chip,
            LnCl,
            LnSl,
            m![{ Symbol<W::LnBatch> }, WinKeys % 8, 1 # 8],
        > = device
            .sub
            .begin(var_dm.view())
            .fetch::<m![{ Symbol<W::LnBatch> }, WinKeys % 8], m![1 # 8]>()
            .collect::<m![{ Symbol<W::LnBatch> }, WinKeys % 8], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, LN_EPS)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
        drop(var_dm);

        device
            .main
            .begin(x_dm.view())
            .fetch::<m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 4],
                m![Width % 4],
            >()
            .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &rstd_vrf)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &w_vrf)
            .vector_widen_concat::<
                m![{ Symbol<W::LnBatch> }, WinKeys % 8, Width % 32 / 8],
                m![Width % 8],
            >()
            .vector_clip(ClipBinaryOpF32::Add, &b_vrf)
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit_view(y_dm.view_mut());
        drop(mean_vrf);
        drop(rstd_vrf);
    };

    let mut out_g: HbmTensor<
        bf16,
        Chip,
        m![{ LnG<W> }, { Symbol<W::LnBatch> }, Width / 32, WinKeys, Width % 32],
    > = HbmTensor::new();
    let store_g = |device: &mut Device,
                   y_dm: &TileDm<W>,
                   out_g: &mut HbmTensor<
        bf16,
        Chip,
        m![{ LnG<W> }, { Symbol<W::LnBatch> }, Width / 32, WinKeys, Width % 32],
    >,
                   g: usize| {
        y_dm.view().to_hbm_view(
            &mut device.tdma,
            out_g.view_mut().tile::<LnG<W>, 1, m![
                { LnG<W> } = 1 #{!} ({ LnG<W> }),
                { Symbol<W::LnBatch> },
                Width / 32,
                WinKeys,
                Width % 32
            ]>(g),
        );
    };

    if const { LnGroupsAxis::<W>::SIZE == 1 } {
        let next = prefetch(device);
        norm_one(device, &x0, &mut y0);
        store_g(device, &y0, &mut out_g, 0);
        drop(w_vrf);
        drop(b_vrf);
        let out: Hidden32<W> = unsafe { out_g.reshape() };
        let pre = preload(device, &out.view());
        (out, next, pre)
    } else {
        let mut x1: TileDm<W> = DmTensor::new();
        let mut y1: TileDm<W> = DmTensor::new();
        load_g(device, 1, &mut x1);
        norm_one(device, &x0, &mut y0);
        store_g(device, &y0, &mut out_g, 0);
        drop(x0);
        drop(y0);
        let next = prefetch(device);
        // Overlap `qkv`/`fc1` pair-0 `load_in` (`8.8k` on TDMA, reading already-stored windows 0..2!)
        // with `norm_one(1)` (`6.5k` on `main`)!
        let pre = {
            let out_ref: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![{ Symbol<W::Wins> }, Width / 32, WinKeys, Width % 32],
            > = unsafe { out_g.view().reshape() };
            preload(device, &out_ref)
        };
        norm_one(device, &x1, &mut y1);
        store_g(device, &y1, &mut out_g, 1);
        drop(w_vrf);
        drop(b_vrf);
        (unsafe { out_g.reshape() }, next, pre)
    }
}

fn attend_all_windows_1pass<W: WindowSpan, P>(
    device: &mut Device,
    qkv: &Qkv3Hbm<W>,
    mask_dm: &DmTensor<bf16, Chip, AttnCl, AttnSl<W>, m![WinKeys]>,
    after_v: impl FnOnce(&mut Device) -> P,
) -> (HeadMajor32<W, Inner>, P) {
    type QG<W> = Symbol<<W as WindowSpan>::AttnQGroups>;
    type QT<W> = Symbol<<W as WindowSpan>::AttnTile>;

    // SAFETY: `Qkv3072/Head64 = 48 = HeadCl*Head8*Qkv3`, `WinKeys = QG * QT`.
    let qkv_6d: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![HeadCl, Head8, Qkv3, { Symbol<W::Wins> }, { QG<W> }, { QT<W> }, Head64],
    > = unsafe { qkv.view().reshape() };
    let qkv_k6d: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![HeadCl, Head8, Qkv3, { Symbol<W::Wins> }, WinKeys, Head64],
    > = unsafe { qkv.view().reshape() };

    let k_dm: DmTensor<bf16, Chip, AttnCl, AttnSl<W>, m![WinKeys, Head64]> = qkv_k6d
        .tile::<m![Qkv3], 1, m![HeadCl, Head8, Qkv3 = 1 # 3, { Symbol<W::Wins> }, WinKeys, Head64]>(
            1,
        )
        .to_dm(&mut device.tdma);
    // Overlap `mask_vrf` fetch from hoisted `mask_dm` with `k_dm` DMA (0 HBM DMA, 0 stall!).
    let mask_vrf: VrfTensor<f32, Chip, AttnCl, AttnSl<W>, m![WinKeys]> = device
        .sub
        .begin(mask_dm.view())
        .fetch::<m![WinKeys / 16], m![WinKeys % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![WinKeys / 8], m![WinKeys % 8]>()
        .to_vrf();
    let k_trf: TrfTensor<
        bf16,
        Chip,
        AttnCl,
        AttnSl<W>,
        m![WinKeys % 8],
        m![WinKeys / 8, Head64 / 16, Head64 % 16 # 16],
    > = device
        .sub
        .begin(k_dm.view())
        .fetch::<m![WinKeys % 8, WinKeys / 8, Head64 / 16], m![Head64 % 16]>()
        .collect::<m![WinKeys % 8, WinKeys / 8, Head64 / 16], m![Head64 % 16 # 16]>()
        .to_trf();
    drop(k_dm);

    let q_dm: DmTensor<bf16, Chip, AttnCl, AttnSl<W>, m![{ QT<W> }, Head64]> = qkv_6d
        .tile::<m![Qkv3], 1, m![
            HeadCl,
            Head8,
            Qkv3 = 1 # 3,
            { Symbol<W::Wins> },
            { QG<W> },
            { QT<W> },
            Head64
        ]>(0)
        .to_dm(&mut device.tdma);

    // Load `v_dm` right after `q_dm` so it overlaps 100% with the Q@K^T + softmax window!
    let v_dm: DmTensor<bf16, Chip, AttnCl, AttnSl<W>, m![WinKeys, Head64]> = qkv_k6d
        .tile::<m![Qkv3], 1, m![HeadCl, Head8, Qkv3 = 1 # 3, { Symbol<W::Wins> }, WinKeys, Head64]>(
            2,
        )
        .to_dm(&mut device.tdma);
    // Overlap post-V preloads (`out_proj` `res_dm`, plus `Win1` `fc1` Half 0) with P@V idle TDMA!
    let pre = after_v(device);

    let scores_masked: DmTensor<f32, Chip, AttnCl, AttnSl<W>, m![{ QT<W> }, WinKeys]> = device
        .main
        .begin(q_dm.view())
        .fetch::<m![{ QT<W> }, WinKeys / 8, Head64 / 16], m![Head64 % 16]>()
        .collect::<m![{ QT<W> }, WinKeys / 8, Head64 / 16], m![Head64 % 16 # 16]>()
        .contract_outer::<m![{ QT<W> }, WinKeys / 8, Head64 / 16], m![Head64 % 16 # 16], _, _, _>(
            &k_trf,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![{ QT<W> }, WinKeys / 8]>()
        .contract_lane::<m![{ QT<W> }, WinKeys / 8], m![WinKeys % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &mask_vrf)
        .vector_final()
        .commit_trim::<m![WinKeys % 8]>()
        .commit();
    drop(q_dm);
    drop(k_trf);
    drop(mask_vrf);

    let max_dm: DmTensor<f32, Chip, AttnCl, AttnSl<W>, m![{ QT<W> }, 1 # 8]> = device
        .main
        .begin(scores_masked.view())
        .fetch::<m![{ QT<W> }, WinKeys / 8], m![WinKeys % 8]>()
        .collect::<m![{ QT<W> }, WinKeys / 8], m![WinKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ QT<W> }, WinKeys / 4], m![WinKeys % 4]>()
        .vector_intra_slice_reduce::<WinKeys, m![{ QT<W> }], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let max_vrf: VrfTensor<f32, Chip, AttnCl, AttnSl<W>, m![{ QT<W> }, 1 # 8]> = device
        .sub
        .begin(max_dm.view())
        .fetch::<m![{ QT<W> }], m![1 # 8]>()
        .collect::<m![{ QT<W> }], m![1 # 8]>()
        .to_vrf();
    drop(max_dm);

    let probs_dm: DmTensor<bf16, Chip, AttnCl, AttnSl<W>, m![{ QT<W> }, WinKeys]> = device
        .main
        .begin(scores_masked.view())
        .fetch::<m![{ QT<W> }, WinKeys / 8], m![WinKeys % 8]>()
        .collect::<m![{ QT<W> }, WinKeys / 8], m![WinKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ QT<W> }, WinKeys / 4], m![WinKeys % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &max_vrf)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![{ QT<W> }, WinKeys / 8], m![WinKeys % 8]>()
        .vector_final()
        .cast::<bf16, m![WinKeys % 8 # 16]>()
        .commit_trim::<m![WinKeys % 8]>()
        .commit();
    drop(scores_masked);
    drop(max_vrf);

    let mass_dm: DmTensor<f32, Chip, AttnCl, AttnSl<W>, m![{ QT<W> }, 1 # 8]> = device
        .main
        .begin(probs_dm.view())
        .fetch::<m![{ QT<W> }, WinKeys / 8], m![WinKeys % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ QT<W> }, WinKeys / 8], m![WinKeys % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ QT<W> }, WinKeys / 4], m![WinKeys % 4]>()
        .vector_intra_slice_reduce::<WinKeys, m![{ QT<W> }], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Add, 1e-6_f32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    // Overlap `probs_trf` (`sub`, 2.36k) 100% with `mass_dm` (`main`, 2.45k)!
    let probs_trf: TrfTensor<
        bf16,
        Chip,
        AttnCl,
        AttnSl<W>,
        m![{ QT<W> } % 8],
        m![{ QT<W> } / 8, WinKeys / 16, WinKeys % 16],
    > = device
        .sub
        .begin(probs_dm.view())
        .fetch::<m![{ QT<W> } % 8, { QT<W> } / 8, WinKeys / 16], m![WinKeys % 16]>()
        .collect::<m![{ QT<W> } % 8, { QT<W> } / 8, WinKeys / 16], m![WinKeys % 16]>()
        .to_trf();
    drop(probs_dm);

    let mass_vrf: VrfTensor<f32, Chip, AttnCl, AttnSl<W>, m![{ QT<W> } / 8, { QT<W> } % 8, 1 # 8]> =
        device
            .sub
            .begin(mass_dm.view())
            .fetch::<m![{ QT<W> } / 8, { QT<W> } % 8], m![1 # 8]>()
            .collect::<m![{ QT<W> } / 8, { QT<W> } % 8], m![1 # 8]>()
            .to_vrf();
    drop(mass_dm);

    // Fused `P @ V / mass` + direct `f32 -> bf16` cast matching `HeadMajor32<W, Inner>`!
    let ctx_dm: DmTensor<bf16, Chip, AttnCl, AttnSl<W>, m![Head64 / 32, { QT<W> }, Head64 % 32]> =
        device
            .main
            .begin(v_dm.view())
            .fetch::<m![Head64 / 32, WinKeys], m![Head64 % 32]>()
            .collect::<m![Head64 / 32, WinKeys, Head64 % 32 / 16], m![Head64 % 16]>()
            .contract_outer::<m![Head64 / 32, WinKeys, { QT<W> } / 8], m![Head64 % 32], _, _, _>(
                &probs_trf,
            )
            .contract_packet::<m![Head64 % 32]>()
            .contract_time::<m![Head64 / 32, { QT<W> } / 8]>()
            .contract_lane::<
                m![Head64 / 32, { QT<W> } / 8, { QT<W> } % 8, Head64 % 32 / 8],
                m![Head64 % 8],
            >(LaneMode::Sequential)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Head64 / 32, { QT<W> } / 8, { QT<W> } % 8, Head64 % 32 / 4],
                m![Head64 % 4],
            >()
            .vector_fp_div(&mass_vrf)
            .vector_widen_concat::<
                m![Head64 / 32, { QT<W> } / 8, { QT<W> } % 8, Head64 % 32 / 8],
                m![Head64 % 8],
            >()
            .vector_final()
            .cast::<bf16, m![Head64 % 8 # 16]>()
            .commit_trim::<m![Head64 % 8]>()
            .commit();
    drop(v_dm);
    drop(probs_trf);
    drop(mass_vrf);

    let mut out_7d: HbmTensor<
        bf16,
        Chip,
        m![HeadCl, Head8, Head64 / 32, { Symbol<W::Wins> }, { QG<W> }, { QT<W> }, Head64 % 32],
    > = HbmTensor::new();
    ctx_dm
        .view()
        .to_hbm_view(&mut device.tdma, out_7d.view_mut());
    // SAFETY: `HeadCl*Head8*(Head64/32) == Inner/32`, `QG*QT == WinKeys`.
    (unsafe { out_7d.reshape() }, pre)
}

fn pack_conv2d_t4(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    weight_scale: f32,
) -> Result<PackedConv2dT4, LoadError> {
    let w = cx.field("weight", "weight", |cx| {
        cx.floats(from, &[STORED_CH, STORED_CH, 3, 3])
    })?;
    let b = cx.field("bias", "bias", |cx| cx.floats(from, &[STORED_CH]))?;

    let mut packed = Vec::with_capacity(ConvCh::SIZE * FlatIn::SIZE);
    for ob in 0..2 {
        for ip in 0..32 {
            for ow in 0..256 {
                let out_ch = ob * 256 + ow;
                for kt in 0..3 {
                    for kf in 0..3 {
                        for ic in 0..16 {
                            let in_ch = ip * 16 + ic;
                            let val = if out_ch < STORED_CH && in_ch < STORED_CH {
                                w[((out_ch * STORED_CH + in_ch) * 3 + kf) * 3 + kt] * weight_scale
                            } else {
                                0.0
                            };
                            packed.push(bf16::from_f32(val));
                        }
                    }
                }
            }
        }
    }

    // Full undivided bias: applied post-`inter_slice_reduce` (`VeOrder::InterFirst`) on kept slices.
    let mut bias = vec![0.0_f32; ConvCh::SIZE];
    bias[..STORED_CH].copy_from_slice(&b[..STORED_CH]);

    Ok(PackedConv2dT4 {
        weight: cx.field("w", "", |cx| {
            HbmTensor::load(
                        cx,
                        HostTensor::<
                            bf16,
                            m![ConvCh / 256, FlatIn / 144, ConvCh % 256, FlatIn % 144],
                        >::from_vec(packed),
                    )
        })?,
        bias: cx.field("b", "", |cx| {
            HbmTensor::load(cx, HostTensor::<f32, m![ConvCh]>::from_vec(bias))
        })?,
    })
}

fn load_layer_weights(
    cx: &mut Context<'_>,
    from: &Checkpoint,
) -> Result<(FastAsrLayerWeights, LayerHostParams), LoadError> {
    let (ln1_w, ln1_b) = cx.field("ln1", "self_attn_layer_norm", |cx| {
        let w = cx.field("weight", "weight", |cx| cx.floats(from, &[Width::SIZE]))?;
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?;
        Ok((
            w.into_iter().map(bf16::from_f32).collect(),
            b.into_iter().map(bf16::from_f32).collect(),
        ))
    })?;

    let q_scale = 1.0_f32 / (Head64::SIZE as f32).sqrt();
    let (qw, qb, kw, kb, vw, vb) = cx.field("self_attn", "self_attn", |cx| {
        let (qw, qb) = cx.field("q_proj", "q_proj", |cx| {
            Ok((
                cx.field("weight", "weight", |cx| {
                    cx.floats(from, &[Width::SIZE, Width::SIZE])
                })?,
                cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?,
            ))
        })?;
        let (kw, kb) = cx.field("k_proj", "k_proj", |cx| {
            Ok((
                cx.field("weight", "weight", |cx| {
                    cx.floats(from, &[Width::SIZE, Width::SIZE])
                })?,
                cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?,
            ))
        })?;
        let (vw, vb) = cx.field("v_proj", "v_proj", |cx| {
            Ok((
                cx.field("weight", "weight", |cx| {
                    cx.floats(from, &[Width::SIZE, Width::SIZE])
                })?,
                cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?,
            ))
        })?;
        Ok((qw, qb, kw, kb, vw, vb))
    })?;

    // Exact zero-padding layout: `[HeadCl(2), Head8(8), Qkv3(3), Head64(64)]` = 3072 outputs!
    let qkv_b_fn = |o: usize| {
        let h = o / 192;
        let rem = o % 192;
        let slot = rem / 64;
        let d = rem % 64;
        let orig_row = h * 64 + d;
        match slot {
            0 => qb[orig_row] * q_scale,
            1 => kb[orig_row],
            _ => vb[orig_row],
        }
    };
    let qkv_b: Vec<bf16> = (0..Qkv3072::SIZE)
        .map(|o| bf16::from_f32(qkv_b_fn(o)))
        .collect();
    let qkv = cx.field("qkv", "", |cx| {
        PackedLinear::<Width, Qkv3072, 384, 32>::pack(
            cx,
            |o, i| {
                let h = o / 192;
                let rem = o % 192;
                let slot = rem / 64;
                let d = rem % 64;
                let orig_row = h * 64 + d;
                match slot {
                    0 => qw[orig_row * Width::SIZE + i] * q_scale,
                    1 => kw[orig_row * Width::SIZE + i],
                    _ => vw[orig_row * Width::SIZE + i],
                }
            },
            qkv_b_fn,
        )
    })?;

    let (out_proj, out_b) = cx.field("self_attn", "self_attn", |cx| {
        cx.field("out_proj", "out_proj", |cx| {
            let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?;
            let p = PackedLinear::<Inner, Width, 512, 32>::load_scaled(cx, from, 1.0)?;
            Ok((p, b.into_iter().map(bf16::from_f32).collect()))
        })
    })?;

    let (ln2_w, ln2_b) = cx.field("ln2", "final_layer_norm", |cx| {
        let w = cx.field("weight", "weight", |cx| cx.floats(from, &[Width::SIZE]))?;
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?;
        Ok((
            w.into_iter().map(bf16::from_f32).collect(),
            b.into_iter().map(bf16::from_f32).collect(),
        ))
    })?;

    let (fc1, fc1_b) = cx.field("fc1", "fc1", |cx| {
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Intermediate::SIZE]))?;
        let p = PackedLinear::<Width, Intermediate, 512, 32>::load_scaled(cx, from, 1.0)?;
        Ok((p, b.into_iter().map(bf16::from_f32).collect()))
    })?;
    let (fc2, fc2_b) = cx.field("fc2", "fc2", |cx| {
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[Width::SIZE]))?;
        let p = PackedLinear::<Intermediate, Width, 512, 32>::load_scaled(cx, from, 0.5)?;
        Ok((p, b.into_iter().map(bf16::from_f32).collect()))
    })?;

    Ok((
        FastAsrLayerWeights {
            qkv,
            out_proj,
            fc1,
            fc2,
        },
        LayerHostParams {
            ln1_w,
            ln1_b,
            ln2_w,
            ln2_b,
            qkv_b,
            out_b,
            fc1_b,
            fc2_b,
        },
    ))
}

fn load_frontend_weights(
    cx: &mut Context<'_>,
    from: &Checkpoint,
) -> Result<FastAsrFrontendWeights, LoadError> {
    let mut p3 = vec![bf16::from_f32(0.0); Freq64::SIZE * Patch16::SIZE * Tap3::SIZE * Mel::SIZE];
    for f in 0..Freq64::SIZE {
        let fg = f / 8;
        let fl = f % 8;
        for kt in 0..3 {
            for kf in 0..3 {
                let src_f = (2 * f) as isize + (kf as isize) - 1;
                if src_f >= 0 && (src_f as usize) < Mel::SIZE {
                    let s = src_f as usize;
                    let mg = s / 16;
                    let ml = s % 16;
                    let patch = kt * 3 + kf;
                    let idx = (((((fg * (Mel::SIZE / 16) + mg) * 8 + fl) * Patch16::SIZE + patch)
                        * Tap3::SIZE
                        + kt)
                        * 16)
                        + ml;
                    p3[idx] = bf16::from_f32(1.0);
                }
            }
        }
    }
    let p3_weight = cx.field("p3", "", |cx| {
        HbmTensor::load(
            cx,
            HostTensor::<bf16, m![Freq64 / 8, Mel / 16, Freq64 % 8, Patch16, Tap3, Mel % 16]>::from_vec(
                p3,
            ),
        )
    })?;

    let (conv1_weight, conv1_bias) = cx.field("conv2d1", "conv2d1", |cx| {
        let w = cx.field("weight", "weight", |cx| {
            cx.floats(from, &[STORED_CH, 1, 3, 3])
        })?;
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[STORED_CH]))?;
        let mut packed = vec![bf16::from_f32(0.0); ConvCh::SIZE * Patch16::SIZE];
        for c in 0..STORED_CH {
            for kt in 0..3 {
                for kf in 0..3 {
                    packed[c * Patch16::SIZE + (kt * 3 + kf)] =
                        bf16::from_f32(w[(c * 3 + kf) * 3 + kt]);
                }
            }
        }
        let mut bias = vec![0.0_f32; ConvCh::SIZE];
        bias[..STORED_CH].copy_from_slice(&b);
        Ok((
            cx.field("w", "", |cx| {
                HbmTensor::load(
                    cx,
                    HostTensor::<bf16, m![ConvCh / 64, ConvCh % 64, Patch16]>::from_vec(packed),
                )
            })?,
            cx.field("b", "", |cx| {
                HbmTensor::load(cx, HostTensor::<f32, m![ConvCh]>::from_vec(bias))
            })?,
        ))
    })?;

    let conv2 = cx.field("conv2d2", "conv2d2", |cx| pack_conv2d_t4(cx, from, 0.5))?;
    let conv3 = cx.field("conv2d3", "conv2d3", |cx| pack_conv2d_t4(cx, from, 0.5))?;

    let conv_out = cx.field("conv_out", "conv_out", |cx| {
        let w = cx.field("weight", "weight", |cx| {
            cx.floats(from, &[Width::SIZE, STORED_CH * Freq16::SIZE])
        })?;
        PackedLinear::<Flat, Width, 512, 64>::pack(
            cx,
            |o, flat_i| {
                let block = flat_i / (Freq16::SIZE * 64);
                let rem = flat_i % (Freq16::SIZE * 64);
                let f = rem / 64;
                let ch_in_block = rem % 64;
                let ch = block * 64 + ch_in_block;
                if ch < STORED_CH {
                    w[o * (STORED_CH * Freq16::SIZE) + ch * Freq16::SIZE + f] * 0.5
                } else {
                    0.0
                }
            },
            |_| 0.0,
        )
    })?;

    let half = Width::SIZE / 2;
    let increment = (10000.0_f64).ln() / (half - 1) as f64;
    let mut pos = vec![bf16::from_f32(0.0); Phases16::SIZE * Width::SIZE];
    for t in 0..CHUNK_OUT_ROWS {
        for ch in 0..Width::SIZE {
            let inv = (-increment * (ch % half) as f64).exp() as f32;
            let scaled = (t as f32) * inv;
            let val = if ch < half {
                scaled.sin()
            } else {
                scaled.cos()
            };
            pos[t * Width::SIZE + ch] = bf16::from_f32(val);
        }
    }
    let positions = cx.field("positions", "", |cx| {
        HbmTensor::load(cx, HostTensor::<bf16, m![Phases16, Width]>::from_vec(pos))
    })?;

    Ok(FastAsrFrontendWeights {
        p3_weight,
        conv1_weight,
        conv1_bias,
        conv2,
        conv3,
        conv_out,
        positions,
    })
}

// ============================================================================
// Frontend Stages (V6)
// ============================================================================

/// Stage 1: 8-band `p3` (contiguous `[C, Mel/16, Mel102, Mel%16]` bursts, double-buffered across
/// `CG8`) + 4-chunk-parallel `conv2d1` (`C1Sl = [Chunk4, ConvCh/64, Freq64/8]`, 4x less `patches`
/// replication, fused `Gelu2x`, double-buffered across `CG8`).
fn run_conv2d1_v6<C: AxisName, N>(
    device: &mut Device,
    fw: &FastAsrFrontendWeights,
    mel: &HbmTensor<bf16, Chip, m![C, Mel / 16, Mel102, Mel % 16]>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (
    HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, ConvCh / 16, T64, Chunk8 / 4, Chunk4, Freq64, ConvCh % 16],
    >,
    N,
) {
    type P3Cl = m![Chunk8 / 4];
    type P3Sl = m![Chunk4, Freq64 / 8, Mel / 16];
    type P3Kept = m![Chunk4, Freq64 / 8, Freq64 % 8];
    type MelDm = DmTensor<bf16, Chip, P3Cl, P3Sl, m![Mel102, Mel % 16]>;
    type PatchDm = DmTensor<bf16, Chip, P3Cl, P3Kept, m![T50, Patch16]>;

    let p3_dm: DmTensor<bf16, Chip, P3Cl, P3Sl, m![Freq64 % 8, Patch16, Tap3, Mel % 16]> =
        fw.p3_weight.to_dm(&mut device.tdma);
    let p3_trf: TrfTensor<
        bf16,
        Chip,
        P3Cl,
        P3Sl,
        m![Patch16 % 8],
        m![Freq64 % 8, Patch16 / 8, Tap3, Mel % 16 # 16],
    > = device
        .sub
        .begin(p3_dm.view())
        .fetch::<m![Patch16 % 8, Freq64 % 8, Patch16 / 8, Tap3], m![Mel % 16]>()
        .collect::<m![Patch16 % 8, Freq64 % 8, Patch16 / 8, Tap3], m![Mel % 16 # 16]>()
        .to_trf();
    drop(p3_dm);

    let mel_g: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ CG8<C> }, Chunk8 / 4, Chunk4, Mel / 16, Mel102, Mel % 16],
    > = unsafe { mel.view().reshape() };
    let mut patches: HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, Chunk8 / 4, Chunk4, Freq64, T50, Patch16],
    > = HbmTensor::new();

    let load_mel = |device: &mut Device, cg: usize, dst: &mut MelDm| {
        mel_g
            .tile::<CG8<C>, 1, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                Chunk8 / 4,
                Chunk4,
                Mel / 16,
                Mel102,
                Mel % 16
            ]>(cg)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let run_p3 = |device: &mut Device, mel_dm: &MelDm, dst: &mut PatchDm| {
        let mel_51: DmTensorView<'_, bf16, Chip, P3Cl, P3Sl, m![T51, Pair2, Mel % 16]> =
            unsafe { mel_dm.view().reshape() };
        let mut col_dm: DmTensor<bf16, Chip, P3Cl, P3Sl, m![T50, Tap3, Mel % 16]> = DmTensor::new();
        let head_50 = mel_51.tile::<m![T51], 50, m![T51 = 50 # 51, Pair2, Mel % 16]>(0);
        let tail_50 = mel_51.tile::<m![T51], 50, m![T51 = 50 # 51, Pair2, Mel % 16]>(1);
        let col_t51: DmTensorViewMut<'_, bf16, Chip, P3Cl, P3Sl, m![T51 = 50, Tap3, Mel % 16]> =
            unsafe { col_dm.view_mut().reshape() };
        device
            .main
            .begin(head_50.tile::<m![Pair2], 1, m![T51 = 50 # 51, Pair2 = 1 # 2, Mel % 16]>(0))
            .fetch::<m![T51 = 50], m![Mel % 16]>()
            .collect::<m![T51 = 50], m![Mel % 16]>()
            .commit_trim::<m![Mel % 16]>()
            .commit_view(col_t51.tile::<m![Tap3], 1, m![T51 = 50, Tap3 = 1 #{!} 3, Mel % 16]>(0));
        let col_t51: DmTensorViewMut<'_, bf16, Chip, P3Cl, P3Sl, m![T51 = 50, Tap3, Mel % 16]> =
            unsafe { col_dm.view_mut().reshape() };
        device
            .main
            .begin(head_50.tile::<m![Pair2], 1, m![T51 = 50 # 51, Pair2 = 1 # 2, Mel % 16]>(1))
            .fetch::<m![T51 = 50], m![Mel % 16]>()
            .collect::<m![T51 = 50], m![Mel % 16]>()
            .commit_trim::<m![Mel % 16]>()
            .commit_view(col_t51.tile::<m![Tap3], 1, m![T51 = 50, Tap3 = 1 #{!} 3, Mel % 16]>(1));
        let col_t51: DmTensorViewMut<'_, bf16, Chip, P3Cl, P3Sl, m![T51 = 50, Tap3, Mel % 16]> =
            unsafe { col_dm.view_mut().reshape() };
        device
            .main
            .begin(tail_50.tile::<m![Pair2], 1, m![T51 = 50 # 51, Pair2 = 1 # 2, Mel % 16]>(0))
            .fetch::<m![T51 = 50], m![Mel % 16]>()
            .collect::<m![T51 = 50], m![Mel % 16]>()
            .commit_trim::<m![Mel % 16]>()
            .commit_view(col_t51.tile::<m![Tap3], 1, m![T51 = 50, Tap3 = 1 #{!} 3, Mel % 16]>(2));

        device
            .main
            .begin(col_dm.view())
            .fetch::<m![T50, Tap3], m![Mel % 16]>()
            .collect::<m![T50, Tap3], m![Mel % 16 # 16]>()
            .contract_outer::<m![T50, Tap3, Freq64 % 8, Patch16 / 8], m![Mel % 16 # 16], _, _, _>(
                &p3_trf,
            )
            .contract_packet::<m![1]>()
            .contract_time::<m![T50, Freq64 % 8, Patch16 / 8]>()
            .contract_lane::<m![T50, Freq64 % 8, Patch16 / 8], m![Patch16 % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<P3Kept, m![T50, Patch16 / 8]>(InterSliceReduceOpF32::Add)
            .vector_final()
            .cast::<bf16, m![Patch16 % 8 # 16]>()
            .commit_trim::<m![Patch16 % 8]>()
            .commit_view(dst.view_mut());
    };
    let store_patch = |device: &mut Device,
                       src: &PatchDm,
                       patches: &mut HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, Chunk8 / 4, Chunk4, Freq64, T50, Patch16],
    >,
                       cg: usize| {
        src.view().to_hbm_view(
            &mut device.tdma,
            patches.view_mut().tile::<CG8<C>, 1, m![
                { CG8<C> } = 1 #{!} ({ CG8<C> }),
                Chunk8 / 4,
                Chunk4,
                Freq64,
                T50,
                Patch16
            ]>(cg),
        );
    };

    let n_cg = ChunkGroups8::<C>::SIZE;
    let mut m0: MelDm = DmTensor::new();
    let mut m1: MelDm = DmTensor::new();
    let mut pa0: PatchDm = DmTensor::new();
    let mut pa1: PatchDm = DmTensor::new();

    load_mel(device, 0, &mut m0);
    if const { ChunkGroups8::<C>::SIZE > 1 } {
        load_mel(device, 1, &mut m1);
    }
    for pair in 0..n_cg / 2 {
        let cg = 2 * pair;
        run_p3(device, &m0, &mut pa0);
        store_patch(device, &pa0, &mut patches, cg);
        if cg + 2 < n_cg {
            load_mel(device, cg + 2, &mut m0);
        }
        run_p3(device, &m1, &mut pa1);
        store_patch(device, &pa1, &mut patches, cg + 1);
        if cg + 3 < n_cg {
            load_mel(device, cg + 3, &mut m1);
        }
    }
    if const { ChunkGroups8::<C>::SIZE % 2 == 1 } {
        run_p3(device, &m0, &mut pa0);
        store_patch(device, &pa0, &mut patches, n_cg - 1);
    }
    drop(p3_trf);
    drop(m0);
    drop(m1);
    drop(pa0);
    drop(pa1);

    // Conv2d1: ALL 4 chunks in parallel (`C1Sl = [Chunk4, ConvCh/64, Freq64/8]` -> 2x less
    // `patches` replication + 680 GB/s HBM writes on `store_c1`, fused `Gelu2x`, double-buffered).
    type C1Cl = m![Chunk8 / 4];
    type C1Sl = m![Chunk4, ConvCh / 64, Freq64 / 8];
    type PDm = DmTensor<bf16, Chip, C1Cl, C1Sl, m![Freq64 % 8, T50, Patch16]>;
    type B1Dm = DmTensor<f32, Chip, C1Cl, C1Sl, m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16]>;
    type YDm = DmTensor<bf16, Chip, C1Cl, C1Sl, m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16]>;

    let w1_dm: DmTensor<bf16, Chip, C1Cl, C1Sl, m![ConvCh % 64, Patch16]> =
        fw.conv1_weight.to_dm(&mut device.tdma);
    let w1_trf: TrfTensor<
        bf16,
        Chip,
        C1Cl,
        C1Sl,
        m![ConvCh % 8],
        m![ConvCh % 64 / 16, ConvCh % 16 / 8, Patch16 # 16],
    > = device
        .sub
        .begin(w1_dm.view())
        .fetch::<m![ConvCh % 8, ConvCh % 64 / 16, ConvCh % 16 / 8], m![Patch16]>()
        .collect::<m![ConvCh % 8, ConvCh % 64 / 16, ConvCh % 16 / 8], m![Patch16 # 16]>()
        .to_trf();
    drop(w1_dm);

    let b1_dm: DmTensor<f32, Chip, C1Cl, C1Sl, m![ConvCh % 64]> =
        fw.conv1_bias.to_dm(&mut device.tdma);
    let b1_vrf: VrfTensor<
        f32,
        Chip,
        C1Cl,
        C1Sl,
        m![ConvCh % 64 / 16, ConvCh % 16 / 8, ConvCh % 8],
    > = device
        .sub
        .begin(b1_dm.view())
        .fetch::<m![ConvCh % 64 / 16, ConvCh % 16 / 8], m![ConvCh % 8]>()
        .collect::<m![ConvCh % 64 / 16, ConvCh % 16 / 8], m![ConvCh % 8]>()
        .to_vrf();
    drop(b1_dm);

    let mut zero1: DmTensor<
        bf16,
        Chip,
        C1Cl,
        C1Sl,
        m![ConvCh % 64 / 16, T64 = 1, Freq64 % 8, ConvCh % 16],
    > = DmTensor::new();
    zero1
        .view_mut()
        .memset(const { bf16::from_bits(0) }, &mut device.sub);

    let mut conv1_out: HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, ConvCh / 64, ConvCh % 64 / 16, T64, Chunk8 / 4, Chunk4, Freq64, ConvCh % 16],
    > = HbmTensor::new();

    let load_p = |device: &mut Device, cg: usize, dst: &mut PDm| {
        patches
            .view()
            .tile::<CG8<C>, 1, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                Chunk8 / 4,
                Chunk4,
                Freq64,
                T50,
                Patch16
            ]>(cg)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let run_c1_mm_gelu = |device: &mut Device, p_dm: &PDm, b_dm: &mut B1Dm, y_dm: &mut YDm| {
        device
            .main
            .begin(p_dm.view())
            .fetch::<m![ConvCh % 64 / 16, T50, Freq64 % 8], m![Patch16]>()
            .collect::<m![ConvCh % 64 / 16, T50, Freq64 % 8], m![Patch16 # 16]>()
            .contract_outer::<
                m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 8],
                m![Patch16 # 16],
                _,
                _,
                _,
            >(&w1_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 8]>()
            .contract_lane::<
                m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 8],
                m![ConvCh % 8],
            >(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &b1_vrf)
            .vector_final()
            .commit_trim::<m![ConvCh % 8]>()
            .commit_view(b_dm.view_mut());
        device
            .main
            .begin(b_dm.view())
            .fetch::<m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 8], m![ConvCh % 8]>()
            .collect::<m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 8], m![ConvCh % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 4],
                m![ConvCh % 4],
            >()
            .vector_stash()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                core::f32::consts::FRAC_1_SQRT_2,
            )
            .vector_fp_unary(FpUnaryOp::Erf)
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul1),
                BinaryArgMode::Mode10,
                Stash,
            )
            .vector_widen_concat::<
                m![ConvCh % 64 / 16, T50, Freq64 % 8, ConvCh % 16 / 8],
                m![ConvCh % 8],
            >()
            .vector_final()
            .cast::<bf16, m![ConvCh % 8 # 16]>()
            .commit_trim::<m![ConvCh % 8]>()
            .commit_view(y_dm.view_mut());
    };
    let store_c1 = |device: &mut Device,
                    y_dm: &YDm,
                    conv1_out: &mut HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, ConvCh / 64, ConvCh % 64 / 16, T64, Chunk8 / 4, Chunk4, Freq64, ConvCh % 16],
    >,
                    cg: usize| {
        let y_t64: DmTensorView<
            '_,
            bf16,
            Chip,
            C1Cl,
            C1Sl,
            m![ConvCh % 64 / 16, T64 = 50, Freq64 % 8, ConvCh % 16],
        > = unsafe { y_dm.view().reshape() };
        y_t64.to_hbm_view(
            &mut device.tdma,
            conv1_out
                .view_mut()
                .tile::<CG8<C>, 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T64,
                    Chunk8 / 4,
                    Chunk4,
                    Freq64,
                    ConvCh % 16
                ]>(cg)
                .tile::<m![T64], 50, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T64 = 50 #{!} 64,
                    Chunk8 / 4,
                    Chunk4,
                    Freq64,
                    ConvCh % 16
                ]>(1),
        );
    };
    let store_c1_zeros = |device: &mut Device,
                          conv1_out: &mut HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, ConvCh / 64, ConvCh % 64 / 16, T64, Chunk8 / 4, Chunk4, Freq64, ConvCh % 16],
    >,
                          cg: usize| {
        zero1.view().to_hbm_view(
            &mut device.tdma,
            conv1_out
                .view_mut()
                .tile::<CG8<C>, 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T64,
                    Chunk8 / 4,
                    Chunk4,
                    Freq64,
                    ConvCh % 16
                ]>(cg)
                .tile::<m![T64], 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T64 = 1 #{!} 64,
                    Chunk8 / 4,
                    Chunk4,
                    Freq64,
                    ConvCh % 16
                ]>(0),
        );
        zero1.view().to_hbm_view(
            &mut device.tdma,
            conv1_out
                .view_mut()
                .tile::<CG8<C>, 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T64,
                    Chunk8 / 4,
                    Chunk4,
                    Freq64,
                    ConvCh % 16
                ]>(cg)
                .tile::<m![T64], 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T64 = 1 #{!} 64,
                    Chunk8 / 4,
                    Chunk4,
                    Freq64,
                    ConvCh % 16
                ]>(51),
        );
    };

    let mut p0: PDm = DmTensor::new();
    let mut p1: PDm = DmTensor::new();
    let mut b_tmp: B1Dm = DmTensor::new();
    let mut y0: YDm = DmTensor::new();
    let mut y1: YDm = DmTensor::new();

    load_p(device, 0, &mut p0);
    if const { ChunkGroups8::<C>::SIZE > 1 } {
        load_p(device, 1, &mut p1);
    }
    let next = if const { ChunkGroups8::<C>::SIZE % 2 == 1 } {
        for pair in 0..n_cg / 2 {
            let cg = 2 * pair;
            run_c1_mm_gelu(device, &p0, &mut b_tmp, &mut y0);
            store_c1(device, &y0, &mut conv1_out, cg);
            run_c1_mm_gelu(device, &p1, &mut b_tmp, &mut y1);
            if cg + 2 < n_cg {
                load_p(device, cg + 2, &mut p0);
            }
            store_c1(device, &y1, &mut conv1_out, cg + 1);
            if cg + 3 < n_cg {
                load_p(device, cg + 3, &mut p1);
            }
        }
        drop(p1);
        drop(y1);
        let next = prefetch(device);
        run_c1_mm_gelu(device, &p0, &mut b_tmp, &mut y0);
        store_c1(device, &y0, &mut conv1_out, n_cg - 1);
        next
    } else {
        for pair in 0..n_cg / 2 - 1 {
            let cg = 2 * pair;
            run_c1_mm_gelu(device, &p0, &mut b_tmp, &mut y0);
            store_c1(device, &y0, &mut conv1_out, cg);
            run_c1_mm_gelu(device, &p1, &mut b_tmp, &mut y1);
            load_p(device, cg + 2, &mut p0);
            store_c1(device, &y1, &mut conv1_out, cg + 1);
            load_p(device, cg + 3, &mut p1);
        }
        let cg = n_cg - 2;
        run_c1_mm_gelu(device, &p0, &mut b_tmp, &mut y0);
        store_c1(device, &y0, &mut conv1_out, cg);
        drop(p0);
        let next = prefetch(device);
        run_c1_mm_gelu(device, &p1, &mut b_tmp, &mut y1);
        store_c1(device, &y1, &mut conv1_out, cg + 1);
        next
    };
    for cg in 0..n_cg {
        store_c1_zeros(device, &mut conv1_out, cg);
    }

    drop(w1_trf);
    drop(b1_vrf);
    drop(zero1);
    drop(patches);
    // SAFETY: `(ConvCh/64) * (ConvCh%64/16) == ConvCh/16`.
    (unsafe { conv1_out.reshape() }, next)
}

/// Stage 2: 4-time-parallel (`T4 x O2 x K32`) `conv2d2` with `Row64` (full `Time=8` systolic peak!),
/// `VeOrder::InterFirst` bias, `build_col` overlapped with `fill_trf_half` on `sub` (before `store_half`),
/// and flattened `CG8 * 7` pipeline (zero `cg` boundary bubbles!).
fn run_conv2d2_v6<C: AxisName, N>(
    device: &mut Device,
    conv: &PackedConv2dT4,
    slab: C2WeightDm,
    input: &HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, ConvCh / 16, T64, Chunk8 / 4, Chunk4, Freq64, ConvCh % 16],
    >,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (
    HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, ConvCh / 16, T40, Chunk8 / 4, Chunk4, Freq32, ConvCh % 16],
    >,
    N,
) {
    let b_dm: DmTensor<f32, Chip, C2Cl, C2HalfKept, m![ConvCh % 64]> =
        conv.bias.to_dm(&mut device.tdma);
    let offsets: C2HalfBiasVrf = device
        .sub
        .begin(b_dm.view())
        .fetch::<m![ConvCh % 64 / 8], m![ConvCh % 8]>()
        .collect::<m![ConvCh % 64 / 8], m![ConvCh % 8]>()
        .to_vrf();
    drop(b_dm);

    let in_view: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ CG8<C> }, FlatIn / 144, Pairs32, TimeTap, Chunk8 / 4, Chunk4, Freq32, FreqPair, ConvIn % 16],
    > = unsafe { input.view().reshape() };

    let mut out_hbm: HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, ConvCh / 64, ConvCh % 64 / 16, T40, Chunk8 / 4, Chunk4, Freq32, ConvCh % 16],
    > = HbmTensor::new();

    type OutHalfKept = m![
        T40 = 4,
        ConvCh / 256,
        ConvCh % 256 / 64,
        Chunk4 = 2,
        Freq32 / 8
    ];
    type PairDm =
        DmTensor<bf16, Chip, C2Cl, C2Sl, m![TimeTap, Chunk4, Freq32, FreqPair, ConvIn % 16]>;
    type ThirdDm =
        DmTensor<bf16, Chip, C2Cl, C2Sl, m![TimeTap = 1, Chunk4, Freq32, FreqPair, ConvIn % 16]>;
    type ColDm = DmTensor<bf16, Chip, C2Cl, C2Sl, m![Chunk4, Freq32, Tap9, ConvIn % 16]>;
    type OutHalfDm =
        DmTensor<bf16, Chip, C2Cl, C2HalfKept, m![ConvCh % 64 / 16, Row64 % 8, ConvCh % 16]>;

    let load_tile = |device: &mut Device, k: usize, p: &mut PairDm, t: &mut ThirdDm| {
        let cg = k / 7;
        let ti = k % 7;
        let in_cg = in_view.tile::<CG8<C>, 1, m![
            { CG8<C> } = 1 # ({ CG8<C> }),
            FlatIn / 144,
            Pairs32,
            TimeTap,
            Chunk8 / 4,
            Chunk4,
            Freq32,
            FreqPair,
            ConvIn % 16
        ]>(cg);
        in_cg
            .tile::<m![Pairs32], 4, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                FlatIn / 144,
                Pairs32 = 4 # 32,
                TimeTap,
                Chunk8 / 4,
                Chunk4,
                Freq32,
                FreqPair,
                ConvIn % 16
            ]>(ti * 4)
            .to_dm_view(&mut device.tdma, p.view_mut());
        in_cg
            .tile::<m![Pairs32], 4, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                FlatIn / 144,
                Pairs32 = 4 # 32,
                TimeTap,
                Chunk8 / 4,
                Chunk4,
                Freq32,
                FreqPair,
                ConvIn % 16
            ]>(ti * 4 + 1)
            .tile::<m![TimeTap], 1, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                FlatIn / 144,
                Pairs32 = 4 # 32,
                TimeTap = 1 # 2,
                Chunk8 / 4,
                Chunk4,
                Freq32,
                FreqPair,
                ConvIn % 16
            ]>(0)
            .to_dm_view(&mut device.tdma, t.view_mut());
    };

    let build_col = |device: &mut Device,
                     pair_raw: &PairDm,
                     third_raw: &ThirdDm,
                     col_dm: &mut ColDm| {
        // Fuse adjacent `(Tap = kt*3 + 1, kt*3 + 2)` copies into a single `Tap9 = 2` TuExec ->
        // 6 fast `main` copies instead of 9 (-33% `build_col` time)!
        let pair_tap2: DmTensorView<
            '_,
            bf16,
            Chip,
            C2Cl,
            C2Sl,
            m![TimeTap, Chunk4, Freq32, Tap9 = 2, ConvIn % 16],
        > = unsafe { pair_raw.view().reshape() };
        for kt in 0..2 {
            device
                .main
                .begin(pair_tap2.tile::<m![TimeTap], 1, m![
                    TimeTap = 1 # 2,
                    Chunk4,
                    Freq32,
                    Tap9 = 2,
                    ConvIn % 16
                ]>(kt))
                .fetch::<m![Chunk4, Freq32, Tap9 = 2], m![ConvIn % 16]>()
                .collect::<m![Chunk4, Freq32, Tap9 = 2], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    col_dm
                        .view_mut()
                        .tile::<m![Tap9], 2, m![Chunk4, Freq32, Tap9 = 2 #{!} 9, ConvIn % 16]>(
                            kt * 3 + 1,
                        ),
                );

            let odd = pair_raw
                .view()
                .tile::<m![TimeTap], 1, m![TimeTap = 1 # 2, Chunk4, Freq32, FreqPair, ConvIn % 16]>(kt)
                .tile::<m![FreqPair], 1, m![TimeTap = 1 # 2, Chunk4, Freq32, FreqPair = 1 # 2, ConvIn % 16]>(1);
            // Freq32 = 0 of Tap9 = kt * 3 stays zero from initial `col0`/`col1` memset!
            device
                .main
                .begin(odd.tile::<m![Freq32], 31, m![TimeTap = 1 # 2, Chunk4, Freq32 = 31 # 32, FreqPair = 1 # 2, ConvIn % 16]>(0))
                .fetch::<m![Chunk4, Freq32 = 31], m![ConvIn % 16]>()
                .collect::<m![Chunk4, Freq32 = 31], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    col_dm
                        .view_mut()
                        .tile::<m![Tap9], 1, m![Chunk4, Freq32, Tap9 = 1 #{!} 9, ConvIn % 16]>(kt * 3)
                        .tile::<m![Freq32], 31, m![Chunk4, Freq32 = 31 #{!} 32, Tap9 = 1 #{!} 9, ConvIn % 16]>(1),
                );
        }
        {
            let third_tap2: DmTensorView<
                '_,
                bf16,
                Chip,
                C2Cl,
                C2Sl,
                m![Chunk4, Freq32, Tap9 = 2, ConvIn % 16],
            > = unsafe { third_raw.view().reshape() };
            device
                .main
                .begin(third_tap2)
                .fetch::<m![Chunk4, Freq32, Tap9 = 2], m![ConvIn % 16]>()
                .collect::<m![Chunk4, Freq32, Tap9 = 2], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    col_dm
                        .view_mut()
                        .tile::<m![Tap9], 2, m![Chunk4, Freq32, Tap9 = 2 #{!} 9, ConvIn % 16]>(7),
                );
            let odd = third_raw
                .view()
                .tile::<m![FreqPair], 1, m![TimeTap = 1, Chunk4, Freq32, FreqPair = 1 # 2, ConvIn % 16]>(1);
            device
                .main
                .begin(odd.tile::<m![Freq32], 31, m![TimeTap = 1, Chunk4, Freq32 = 31 # 32, FreqPair = 1 # 2, ConvIn % 16]>(0))
                .fetch::<m![Chunk4, Freq32 = 31], m![ConvIn % 16]>()
                .collect::<m![Chunk4, Freq32 = 31], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    col_dm
                        .view_mut()
                        .tile::<m![Tap9], 1, m![Chunk4, Freq32, Tap9 = 1 #{!} 9, ConvIn % 16]>(6)
                        .tile::<m![Freq32], 31, m![Chunk4, Freq32 = 31 #{!} 32, Tap9 = 1 #{!} 9, ConvIn % 16]>(1),
                );
        }
    };

    let fill_trf_half = |device: &mut Device, col_dm: &ColDm, half: usize| -> C2HalfReg {
        let col_2h: DmTensorView<'_, bf16, Chip, C2Cl, C2Sl, m![Pair2, Row64, FlatIn % 144]> =
            unsafe { col_dm.view().reshape() };
        device
            .sub
            .begin(col_2h.tile::<m![Pair2], 1, m![Pair2 = 1 # 2, Row64, FlatIn % 144]>(half))
            .fetch::<m![Row64 % 8, FlatIn % 144 / 4, Row64 / 32], m![Row64 % 32 / 8, FlatIn % 4]>()
            .collect::<m![Row64 % 8, FlatIn % 144 / 4, Row64 / 32], m![Row64 % 32 / 8, FlatIn % 4]>(
            )
            .to_trf()
    };

    let contract_gelu = |device: &mut Device, reg: &C2HalfReg, out_dm: &mut OutHalfDm| {
        let sums = Contraction::<FlatIn, ConvCh>::packets::<
            m![ConvCh % 256 / 8],
            m![FlatIn % 144 / 4],
            m![ConvCh % 8],
            m![Row64 / 8],
            C2HalfFolded,
            m![Row64 % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, &slab, reg)
        .vector_init()
        .vector_inter_slice_reduce::<C2HalfKept, m![ConvCh % 64 / 8, ConvCh % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &offsets)
        .vector_final();
        let mut proj_dm: OutHalfDm = DmTensor::new();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![Row64 % 8],
            m![ConvCh % 64 / 4, Row64 % 8],
            m![ConvCh % 4],
            _,
            _,
        >(sums, proj_dm.view_mut());
        device
            .main
            .begin(proj_dm.view())
            .fetch::<m![ConvCh % 64 / 16, Row64 % 8], m![ConvCh % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![ConvCh % 64 / 16, Row64 % 8, ConvCh % 16 / 8], m![ConvCh % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![ConvCh % 64 / 16, Row64 % 8, ConvCh % 16 / 4],
                m![ConvCh % 4],
            >()
            .vector_stash()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                core::f32::consts::FRAC_1_SQRT_2,
            )
            .vector_fp_unary(FpUnaryOp::Erf)
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul1),
                BinaryArgMode::Mode10,
                Stash,
            )
            .vector_widen_concat::<
                m![ConvCh % 64 / 16, Row64 % 8, ConvCh % 16 / 8],
                m![ConvCh % 8],
            >()
            .vector_final()
            .cast::<bf16, m![ConvCh % 8 # 16]>()
            .commit_trim::<m![ConvCh % 8]>()
            .commit_view(out_dm.view_mut());
    };

    let store_half = |device: &mut Device,
                      out_dm: &OutHalfDm,
                      out_hbm: &mut HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, ConvCh / 64, ConvCh % 64 / 16, T40, Chunk8 / 4, Chunk4, Freq32, ConvCh % 16],
    >,
                      k: usize,
                      half: usize| {
        let cg = k / 7;
        let ti = k % 7;
        let ov: DmTensorView<
            '_,
            bf16,
            Chip,
            C2Cl,
            OutHalfKept,
            m![ConvCh % 64 / 16, Freq32 % 8, ConvCh % 16],
        > = unsafe { out_dm.view().reshape() };
        ov.to_hbm_view(
            &mut device.tdma,
            out_hbm
                .view_mut()
                .tile::<CG8<C>, 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T40,
                    Chunk8 / 4,
                    Chunk4,
                    Freq32,
                    ConvCh % 16
                ]>(cg)
                .tile::<m![T40], 4, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T40 = 4 #{!} 40,
                    Chunk8 / 4,
                    Chunk4,
                    Freq32,
                    ConvCh % 16
                ]>(1 + ti * 4)
                .tile::<m![Chunk4], 2, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T40 = 4 #{!} 40,
                    Chunk8 / 4,
                    Chunk4 = 2 #{!} 4,
                    Freq32,
                    ConvCh % 16
                ]>(half * 2),
        );
    };

    type Z1Kept = m![[T40 = 1, ConvCh / 256, ConvCh % 256 / 64, Chunk4, Freq32 / 8] # 256];
    let mut z_zero: DmTensor<
        bf16,
        Chip,
        C2Cl,
        Z1Kept,
        m![ConvCh % 64 / 16, Freq32 % 8, ConvCh % 16],
    > = DmTensor::new();
    z_zero
        .view_mut()
        .memset(const { bf16::from_bits(0) }, &mut device.sub);

    let mut pair0: PairDm = DmTensor::new();
    let mut third0: ThirdDm = DmTensor::new();
    let mut pair1: PairDm = DmTensor::new();
    let mut third1: ThirdDm = DmTensor::new();
    let mut col0: ColDm = DmTensor::new();
    let mut col1: ColDm = DmTensor::new();
    let mut out0: OutHalfDm = DmTensor::new();
    let mut out1: OutHalfDm = DmTensor::new();

    let n_tiles = ChunkGroups8::<C>::SIZE * 7;
    let n_pairs = n_tiles / 2;
    load_tile(device, 0, &mut pair0, &mut third0);
    load_tile(device, 1, &mut pair1, &mut third1);
    // Overlap `col0`/`col1` zeroing (`sub`, 19k) 100% with `load_tile(0/1)` DMA (`35k`)!
    col0.view_mut()
        .memset(const { bf16::from_bits(0) }, &mut device.sub);
    col1.view_mut()
        .memset(const { bf16::from_bits(0) }, &mut device.sub);
    build_col(device, &pair0, &third0, &mut col0);
    let mut r_next0 = fill_trf_half(device, &col0, 0);

    let next = if const { (ChunkGroups8::<C>::SIZE * 7) % 2 == 1 } {
        for pair in 0..n_pairs {
            let k0 = 2 * pair;
            let k1 = k0 + 1;

            contract_gelu(device, &r_next0, &mut out0);
            drop(r_next0);
            let r_k0_h1 = fill_trf_half(device, &col0, 1);
            build_col(device, &pair1, &third1, &mut col1);
            store_half(device, &out0, &mut out_hbm, k0, 0);
            if k0 + 2 < n_tiles {
                load_tile(device, k0 + 2, &mut pair0, &mut third0);
            }

            contract_gelu(device, &r_k0_h1, &mut out1);
            drop(r_k0_h1);
            let r_k1_h0 = fill_trf_half(device, &col1, 0);
            store_half(device, &out1, &mut out_hbm, k0, 1);

            contract_gelu(device, &r_k1_h0, &mut out0);
            drop(r_k1_h0);
            let r_k1_h1 = fill_trf_half(device, &col1, 1);
            if k1 + 1 < n_tiles {
                build_col(device, &pair0, &third0, &mut col0);
            }
            store_half(device, &out0, &mut out_hbm, k1, 0);
            if k1 + 2 < n_tiles {
                load_tile(device, k1 + 2, &mut pair1, &mut third1);
            }

            contract_gelu(device, &r_k1_h1, &mut out1);
            drop(r_k1_h1);
            r_next0 = fill_trf_half(device, &col0, 0);
            store_half(device, &out1, &mut out_hbm, k1, 1);
        }
        // Last odd tile (`Front8` `k=6`): drop dead DM buffers (`144 KB` freed -> `183 KB < 256 KB`)
        // and prefetch `conv2d3.weight` (`61k`) overlapped with both halves (`45k`)!
        drop(pair0);
        drop(third0);
        drop(pair1);
        drop(third1);
        drop(col1);
        let k_last = n_tiles - 1;
        let next = prefetch(device);
        contract_gelu(device, &r_next0, &mut out0);
        drop(r_next0);
        let r_last_h1 = fill_trf_half(device, &col0, 1);
        store_half(device, &out0, &mut out_hbm, k_last, 0);

        contract_gelu(device, &r_last_h1, &mut out1);
        drop(r_last_h1);
        store_half(device, &out1, &mut out_hbm, k_last, 1);
        drop(col0);
        next
    } else {
        for pair in 0..n_pairs - 1 {
            let k0 = 2 * pair;
            let k1 = k0 + 1;

            contract_gelu(device, &r_next0, &mut out0);
            drop(r_next0);
            let r_k0_h1 = fill_trf_half(device, &col0, 1);
            build_col(device, &pair1, &third1, &mut col1);
            store_half(device, &out0, &mut out_hbm, k0, 0);
            load_tile(device, k0 + 2, &mut pair0, &mut third0);

            contract_gelu(device, &r_k0_h1, &mut out1);
            drop(r_k0_h1);
            let r_k1_h0 = fill_trf_half(device, &col1, 0);
            store_half(device, &out1, &mut out_hbm, k0, 1);

            contract_gelu(device, &r_k1_h0, &mut out0);
            drop(r_k1_h0);
            let r_k1_h1 = fill_trf_half(device, &col1, 1);
            build_col(device, &pair0, &third0, &mut col0);
            store_half(device, &out0, &mut out_hbm, k1, 0);
            load_tile(device, k1 + 2, &mut pair1, &mut third1);

            contract_gelu(device, &r_k1_h1, &mut out1);
            drop(r_k1_h1);
            r_next0 = fill_trf_half(device, &col0, 0);
            store_half(device, &out1, &mut out_hbm, k1, 1);
        }
        // Final even pair (`k_last0`, `k_last1`): after building `col1`, drop `pair0/1`, `third0/1`,
        // `col0` -> overlap `conv2d3.weight` prefetch (`61k`) with `k_last1`'s two halves (`45k`)!
        let k_last0 = n_tiles - 2;
        let k_last1 = n_tiles - 1;

        contract_gelu(device, &r_next0, &mut out0);
        drop(r_next0);
        let r_k0_h1 = fill_trf_half(device, &col0, 1);
        build_col(device, &pair1, &third1, &mut col1);
        store_half(device, &out0, &mut out_hbm, k_last0, 0);
        drop(pair0);
        drop(third0);
        drop(pair1);
        drop(third1);
        drop(col0);

        contract_gelu(device, &r_k0_h1, &mut out1);
        drop(r_k0_h1);
        let r_k1_h0 = fill_trf_half(device, &col1, 0);
        store_half(device, &out1, &mut out_hbm, k_last0, 1);

        let next = prefetch(device);
        contract_gelu(device, &r_k1_h0, &mut out0);
        drop(r_k1_h0);
        let r_k1_h1 = fill_trf_half(device, &col1, 1);
        store_half(device, &out0, &mut out_hbm, k_last1, 0);

        contract_gelu(device, &r_k1_h1, &mut out1);
        drop(r_k1_h1);
        store_half(device, &out1, &mut out_hbm, k_last1, 1);
        drop(col1);
        next
    };
    drop(slab);

    for cg in 0..ChunkGroups8::<C>::SIZE {
        z_zero.view().to_hbm_view(
            &mut device.tdma,
            out_hbm
                .view_mut()
                .tile::<CG8<C>, 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T40,
                    Chunk8 / 4,
                    Chunk4,
                    Freq32,
                    ConvCh % 16
                ]>(cg)
                .tile::<m![T40], 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T40 = 1 #{!} 40,
                    Chunk8 / 4,
                    Chunk4,
                    Freq32,
                    ConvCh % 16
                ]>(0),
        );
        z_zero.view().to_hbm_view(
            &mut device.tdma,
            out_hbm
                .view_mut()
                .tile::<CG8<C>, 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T40,
                    Chunk8 / 4,
                    Chunk4,
                    Freq32,
                    ConvCh % 16
                ]>(cg)
                .tile::<m![T40], 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    ConvCh / 64,
                    ConvCh % 64 / 16,
                    T40 = 1 #{!} 40,
                    Chunk8 / 4,
                    Chunk4,
                    Freq32,
                    ConvCh % 16
                ]>(26),
        );
    }

    // SAFETY: `(ConvCh/64)*(ConvCh%64/16) == ConvCh/16`.
    (unsafe { out_hbm.reshape() }, next)
}

/// Stage 3: 4-time-parallel (`T4 x O2 x K32`) `conv2d3` with double-buffered `18 KB` TRF,
/// fused `Gelu2x` inside `contract`, `device.sub`-overlapped `build_col` + `fill_trf`, and
/// flattened `CG8 * 4` pipeline.
fn run_conv2d3_v6<C: AxisName, N>(
    device: &mut Device,
    conv: &PackedConv2dT4,
    slab: C3WeightDm,
    input: &HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, ConvCh / 16, T40, Chunk8 / 4, Chunk4, Freq32, ConvCh % 16],
    >,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (HbmTensor<bf16, Chip, m![C, T16, Flat]>, N) {
    let b_dm: DmTensor<f32, Chip, C2Cl, C3Kept, m![ConvCh % 64]> =
        conv.bias.to_dm(&mut device.tdma);
    let offsets: C3BiasVrf = device
        .sub
        .begin(b_dm.view())
        .fetch::<m![ConvCh % 64 / 8], m![ConvCh % 8]>()
        .collect::<m![ConvCh % 64 / 8], m![ConvCh % 8]>()
        .to_vrf();
    drop(b_dm);

    let in_view: HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ CG8<C> }, FlatIn / 144, Pairs20, TimeTap, Chunk8 / 4, Chunk4, Freq16, FreqPair, ConvIn % 16],
    > = unsafe { input.view().reshape() };

    let mut out_hbm: HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, Chunk8 / 4, Chunk4, T16, ConvCh / 64, Freq16, ConvCh % 64],
    > = HbmTensor::new();

    type OutKept = m![T16 = 4, ConvCh / 256, ConvCh % 256 / 64, Chunk4, Freq16 / 8];
    type PairDm =
        DmTensor<bf16, Chip, C2Cl, C3Sl, m![TimeTap, Chunk4, Freq16, FreqPair, ConvIn % 16]>;
    type ThirdDm =
        DmTensor<bf16, Chip, C2Cl, C3Sl, m![TimeTap = 1, Chunk4, Freq16, FreqPair, ConvIn % 16]>;
    type ColDm = DmTensor<bf16, Chip, C2Cl, C3Sl, m![Chunk4, Freq16, Tap9, ConvIn % 16]>;
    type OutDm = DmTensor<bf16, Chip, C2Cl, C3Kept, m![Row64 % 8, ConvCh % 64]>;

    let load_tile = |device: &mut Device, k: usize, p: &mut PairDm, t: &mut ThirdDm| {
        let cg = k / 4;
        let ti = k % 4;
        let in_cg = in_view.tile::<CG8<C>, 1, m![
            { CG8<C> } = 1 # ({ CG8<C> }),
            FlatIn / 144,
            Pairs20,
            TimeTap,
            Chunk8 / 4,
            Chunk4,
            Freq16,
            FreqPair,
            ConvIn % 16
        ]>(cg);
        in_cg
            .tile::<m![Pairs20], 4, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                FlatIn / 144,
                Pairs20 = 4 # 20,
                TimeTap,
                Chunk8 / 4,
                Chunk4,
                Freq16,
                FreqPair,
                ConvIn % 16
            ]>(ti * 4)
            .to_dm_view(&mut device.tdma, p.view_mut());
        in_cg
            .tile::<m![Pairs20], 4, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                FlatIn / 144,
                Pairs20 = 4 # 20,
                TimeTap,
                Chunk8 / 4,
                Chunk4,
                Freq16,
                FreqPair,
                ConvIn % 16
            ]>(ti * 4 + 1)
            .tile::<m![TimeTap], 1, m![
                { CG8<C> } = 1 # ({ CG8<C> }),
                FlatIn / 144,
                Pairs20 = 4 # 20,
                TimeTap = 1 # 2,
                Chunk8 / 4,
                Chunk4,
                Freq16,
                FreqPair,
                ConvIn % 16
            ]>(0)
            .to_dm_view(&mut device.tdma, t.view_mut());
    };

    let build_col = |device: &mut Device,
                     pair_raw: &PairDm,
                     third_raw: &ThirdDm,
                     col_dm: &mut ColDm| {
        let pair_tap2: DmTensorView<
            '_,
            bf16,
            Chip,
            C2Cl,
            C3Sl,
            m![TimeTap, Chunk4, Freq16, Tap9 = 2, ConvIn % 16],
        > = unsafe { pair_raw.view().reshape() };
        for kt in 0..2 {
            device
                .main
                .begin(pair_tap2.tile::<m![TimeTap], 1, m![
                    TimeTap = 1 # 2,
                    Chunk4,
                    Freq16,
                    Tap9 = 2,
                    ConvIn % 16
                ]>(kt))
                .fetch::<m![Chunk4, Freq16, Tap9 = 2], m![ConvIn % 16]>()
                .collect::<m![Chunk4, Freq16, Tap9 = 2], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    col_dm
                        .view_mut()
                        .tile::<m![Tap9], 2, m![Chunk4, Freq16, Tap9 = 2 #{!} 9, ConvIn % 16]>(
                            kt * 3 + 1,
                        ),
                );

            let odd = pair_raw
                .view()
                .tile::<m![TimeTap], 1, m![TimeTap = 1 # 2, Chunk4, Freq16, FreqPair, ConvIn % 16]>(kt)
                .tile::<m![FreqPair], 1, m![TimeTap = 1 # 2, Chunk4, Freq16, FreqPair = 1 # 2, ConvIn % 16]>(1);
            // Freq16 = 0 of Tap9 = kt * 3 stays zero from initial `col0`/`col1` memset!
            device
                .main
                .begin(odd.tile::<m![Freq16], 15, m![TimeTap = 1 # 2, Chunk4, Freq16 = 15 # 16, FreqPair = 1 # 2, ConvIn % 16]>(0))
                .fetch::<m![Chunk4, Freq16 = 15], m![ConvIn % 16]>()
                .collect::<m![Chunk4, Freq16 = 15], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    col_dm
                        .view_mut()
                        .tile::<m![Tap9], 1, m![Chunk4, Freq16, Tap9 = 1 #{!} 9, ConvIn % 16]>(kt * 3)
                        .tile::<m![Freq16], 15, m![Chunk4, Freq16 = 15 #{!} 16, Tap9 = 1 #{!} 9, ConvIn % 16]>(1),
                );
        }
        {
            let third_tap2: DmTensorView<
                '_,
                bf16,
                Chip,
                C2Cl,
                C3Sl,
                m![Chunk4, Freq16, Tap9 = 2, ConvIn % 16],
            > = unsafe { third_raw.view().reshape() };
            device
                .main
                .begin(third_tap2)
                .fetch::<m![Chunk4, Freq16, Tap9 = 2], m![ConvIn % 16]>()
                .collect::<m![Chunk4, Freq16, Tap9 = 2], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    col_dm
                        .view_mut()
                        .tile::<m![Tap9], 2, m![Chunk4, Freq16, Tap9 = 2 #{!} 9, ConvIn % 16]>(7),
                );
            let odd = third_raw
                .view()
                .tile::<m![FreqPair], 1, m![TimeTap = 1, Chunk4, Freq16, FreqPair = 1 # 2, ConvIn % 16]>(1);
            device
                .main
                .begin(odd.tile::<m![Freq16], 15, m![TimeTap = 1, Chunk4, Freq16 = 15 # 16, FreqPair = 1 # 2, ConvIn % 16]>(0))
                .fetch::<m![Chunk4, Freq16 = 15], m![ConvIn % 16]>()
                .collect::<m![Chunk4, Freq16 = 15], m![ConvIn % 16]>()
                .commit_trim::<m![ConvIn % 16]>()
                .commit_view(
                    col_dm
                        .view_mut()
                        .tile::<m![Tap9], 1, m![Chunk4, Freq16, Tap9 = 1 #{!} 9, ConvIn % 16]>(6)
                        .tile::<m![Freq16], 15, m![Chunk4, Freq16 = 15 #{!} 16, Tap9 = 1 #{!} 9, ConvIn % 16]>(1),
                );
        }
    };

    let fill_trf = |device: &mut Device, col_dm: &ColDm| -> C3Reg {
        let col_flat: DmTensorView<'_, bf16, Chip, C2Cl, C3Sl, m![Row64, FlatIn % 144]> =
            unsafe { col_dm.view().reshape() };
        device
            .sub
            .begin(col_flat)
            .fetch::<m![Row64 % 8, FlatIn % 144 / 4, Row64 / 32], m![Row64 % 32 / 8, FlatIn % 4]>()
            .collect::<m![Row64 % 8, FlatIn % 144 / 4, Row64 / 32], m![Row64 % 32 / 8, FlatIn % 4]>(
            )
            .to_trf()
    };

    let contract_gelu = |device: &mut Device, reg: &C3Reg, out_dm: &mut OutDm| {
        let sums = Contraction::<FlatIn, ConvCh>::packets::<
            m![ConvCh % 256 / 8],
            m![FlatIn % 144 / 4],
            m![ConvCh % 8],
            m![Row64 / 8],
            C3Folded,
            m![Row64 % 8],
            4,
            _,
            _,
            _,
            _,
            _,
            _,
        >(device, &slab, reg)
        .vector_init()
        .vector_inter_slice_reduce::<C3Kept, m![ConvCh % 64 / 8, ConvCh % 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &offsets)
        .vector_final();
        let mut proj_dm: OutDm = DmTensor::new();
        Rounded::tail::<
            _,
            _,
            _,
            _,
            m![Row64 % 8],
            m![ConvCh % 64 / 4, Row64 % 8],
            m![ConvCh % 4],
            _,
            _,
        >(sums, proj_dm.view_mut());
        device
            .main
            .begin(proj_dm.view())
            .fetch::<m![Row64 % 8, ConvCh % 64 / 16], m![ConvCh % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Row64 % 8, ConvCh % 64 / 8], m![ConvCh % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Row64 % 8, ConvCh % 64 / 4], m![ConvCh % 4]>()
            .vector_stash()
            .vector_fp_binary(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                core::f32::consts::FRAC_1_SQRT_2,
            )
            .vector_fp_unary(FpUnaryOp::Erf)
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul1),
                BinaryArgMode::Mode10,
                Stash,
            )
            .vector_widen_concat::<m![Row64 % 8, ConvCh % 64 / 8], m![ConvCh % 8]>()
            .vector_final()
            .cast::<bf16, m![ConvCh % 8 # 16]>()
            .commit_trim::<m![ConvCh % 8]>()
            .commit_view(out_dm.view_mut());
    };

    let store_tile = |device: &mut Device,
                      out_dm: &OutDm,
                      out_hbm: &mut HbmTensor<
        bf16,
        Chip,
        m![{ CG8<C> }, Chunk8 / 4, Chunk4, T16, ConvCh / 64, Freq16, ConvCh % 64],
    >,
                      k: usize| {
        let cg = k / 4;
        let ti = k % 4;
        let ov: DmTensorView<'_, bf16, Chip, C2Cl, OutKept, m![Freq16 % 8, ConvCh % 64]> =
            unsafe { out_dm.view().reshape() };
        ov.to_hbm_view(
            &mut device.tdma,
            out_hbm
                .view_mut()
                .tile::<CG8<C>, 1, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    Chunk8 / 4,
                    Chunk4,
                    T16,
                    ConvCh / 64,
                    Freq16,
                    ConvCh % 64
                ]>(cg)
                .tile::<m![T16], 4, m![
                    { CG8<C> } = 1 #{!} ({ CG8<C> }),
                    Chunk8 / 4,
                    Chunk4,
                    T16 = 4 #{!} 16,
                    ConvCh / 64,
                    Freq16,
                    ConvCh % 64
                ]>(ti * 4),
        );
    };

    let mut pair0: PairDm = DmTensor::new();
    let mut third0: ThirdDm = DmTensor::new();
    let mut pair1: PairDm = DmTensor::new();
    let mut third1: ThirdDm = DmTensor::new();
    let mut col0: ColDm = DmTensor::new();
    let mut col1: ColDm = DmTensor::new();
    let mut out0: OutDm = DmTensor::new();
    let mut out1: OutDm = DmTensor::new();

    let n_tiles = ChunkGroups8::<C>::SIZE * 4;
    let n_pairs = n_tiles / 2;
    load_tile(device, 0, &mut pair0, &mut third0);
    load_tile(device, 1, &mut pair1, &mut third1);
    // Overlap `col0`/`col1` zeroing (`sub`, 9.5k) 100% with `load_tile(0/1)` DMA!
    col0.view_mut()
        .memset(const { bf16::from_bits(0) }, &mut device.sub);
    col1.view_mut()
        .memset(const { bf16::from_bits(0) }, &mut device.sub);
    build_col(device, &pair0, &third0, &mut col0);
    let mut r_even = fill_trf(device, &col0);
    build_col(device, &pair1, &third1, &mut col1);
    load_tile(device, 2, &mut pair0, &mut third0);

    for pair in 0..n_pairs - 1 {
        let k0 = 2 * pair;
        let k1 = k0 + 1;

        contract_gelu(device, &r_even, &mut out0);
        drop(r_even);
        let r_odd = fill_trf(device, &col1);
        if k0 + 2 < n_tiles {
            build_col(device, &pair0, &third0, &mut col0);
        }
        store_tile(device, &out0, &mut out_hbm, k0);
        if k0 + 3 < n_tiles {
            load_tile(device, k0 + 3, &mut pair1, &mut third1);
        }

        contract_gelu(device, &r_odd, &mut out1);
        drop(r_odd);
        r_even = fill_trf(device, &col0);
        if k1 + 2 < n_tiles {
            build_col(device, &pair1, &third1, &mut col1);
        }
        store_tile(device, &out1, &mut out_hbm, k1);
        if k1 + 3 < n_tiles {
            load_tile(device, k1 + 3, &mut pair0, &mut third0);
        }
    }
    // Last pair (`n_tiles - 2`, `n_tiles - 1`): no more `load_tile` -> overlap `conv_out` weight
    // prefetch (`28k`) with the final two `contract_gelu` tiles (`40k`)!
    drop(pair0);
    drop(third0);
    drop(pair1);
    drop(third1);
    drop(col0);
    let k_last0 = n_tiles - 2;
    let k_last1 = n_tiles - 1;
    let next = prefetch(device);
    contract_gelu(device, &r_even, &mut out0);
    drop(r_even);
    let r_odd = fill_trf(device, &col1);
    store_tile(device, &out0, &mut out_hbm, k_last0);

    contract_gelu(device, &r_odd, &mut out1);
    drop(r_odd);
    store_tile(device, &out1, &mut out_hbm, k_last1);
    drop(col1);
    drop(slab);

    // SAFETY: `CG8<C> * (Chunk8/4) * Chunk4 == C`, `(ConvCh/64)*Freq16*(ConvCh%64) == Flat`.
    (unsafe { out_hbm.reshape() }, next)
}

/// Fused chunk compaction (`ci*16..ci*16+13 -> ci*13..ci*13+13`) + sinusoidal position addition
/// + zeroing of trailing rows `104..128` directly in `Hidden32<W>` (eliminates `Gather`!).
fn compact_and_add_positions_hidden32<W: WindowSpan>(
    device: &mut Device,
    projected: &Hidden32<W>,
    positions: &HbmTensor<bf16, Chip, m![Phases16, Width]>,
) -> Hidden32<W> {
    type PosCl = m![Width / 512];
    type PosSl<W> = m![[Width % 512 / 32, { Symbol<<W as WindowSpan>::Wins> }] # 256];
    type ChunkDm<W> = DmTensor<bf16, Chip, PosCl, PosSl<W>, m![WinKeys = 13, Width % 32]>;

    let pos_dm: DmTensor<bf16, Chip, PosCl, PosSl<W>, m![Phases16, Width % 32]> =
        positions.to_dm(&mut device.tdma);
    let pos_vrf: VrfTensor<f32, Chip, PosCl, PosSl<W>, m![Phases16 = 13, Width % 32]> = device
        .sub
        .begin(
            pos_dm
                .view()
                .tile::<m![Phases16], 13, m![Phases16 = 13 # 16, Width % 32]>(0),
        )
        .fetch::<m![Phases16 = 13, Width % 32 / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Phases16 = 13, Width % 32 / 8], m![Width % 8]>()
        .to_vrf();
    drop(pos_dm);

    let mut tail_zero: DmTensor<bf16, Chip, PosCl, PosSl<W>, m![WinKeys = 24, Width % 32]> =
        DmTensor::new();
    tail_zero
        .view_mut()
        .memset(const { bf16::from_bits(0) }, &mut device.sub);

    let mut out: Hidden32<W> = HbmTensor::new();

    let load_ci = |device: &mut Device, ci: usize, dst: &mut ChunkDm<W>| {
        projected
            .view()
            .tile::<m![WinKeys], 13, m![
                { Symbol<W::Wins> },
                Width / 32,
                WinKeys = 13 # 128,
                Width % 32
            ]>(ci * T16::SIZE)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let add_one = |device: &mut Device, x_dm: &ChunkDm<W>, y_dm: &mut ChunkDm<W>| {
        let x_p: DmTensorView<'_, bf16, Chip, PosCl, PosSl<W>, m![Phases16 = 13, Width % 32]> =
            unsafe { x_dm.view().reshape() };
        let y_p: DmTensorViewMut<'_, bf16, Chip, PosCl, PosSl<W>, m![Phases16 = 13, Width % 32]> =
            unsafe { y_dm.view_mut().reshape() };
        device
            .main
            .begin(x_p)
            .fetch::<m![Phases16 = 13, Width % 32 / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Phases16 = 13, Width % 32 / 8], m![Width % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &pos_vrf)
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<m![Width % 8]>()
            .commit_view(y_p);
    };
    let store_ci = |device: &mut Device, y_dm: &ChunkDm<W>, out: &mut Hidden32<W>, ci: usize| {
        y_dm.view().to_hbm_view(
            &mut device.tdma,
            out.view_mut().tile::<m![WinKeys], 13, m![
                { Symbol<W::Wins> },
                Width / 32,
                WinKeys = 13 #{!} 128,
                Width % 32
            ]>(ci * CHUNK_OUT_ROWS),
        );
    };

    let mut x0: ChunkDm<W> = DmTensor::new();
    let mut x1: ChunkDm<W> = DmTensor::new();
    let mut y0: ChunkDm<W> = DmTensor::new();
    let mut y1: ChunkDm<W> = DmTensor::new();

    load_ci(device, 0, &mut x0);
    load_ci(device, 1, &mut x1);
    for pair in 0..WINDOW_CHUNKS / 2 {
        let ci = 2 * pair;
        add_one(device, &x0, &mut y0);
        store_ci(device, &y0, &mut out, ci);
        if ci + 2 < WINDOW_CHUNKS {
            load_ci(device, ci + 2, &mut x0);
        }
        add_one(device, &x1, &mut y1);
        store_ci(device, &y1, &mut out, ci + 1);
        if ci + 3 < WINDOW_CHUNKS {
            load_ci(device, ci + 3, &mut x1);
        }
    }

    tail_zero.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![WinKeys], 24, m![
            { Symbol<W::Wins> },
            Width / 32,
            WinKeys = 24 #{!} 128,
            Width % 32
        ]>(104),
    );
    drop(pos_vrf);
    drop(tail_zero);
    out
}
