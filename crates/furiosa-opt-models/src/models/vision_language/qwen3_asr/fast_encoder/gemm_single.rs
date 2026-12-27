//! `PackedLinear`, hoisted bias loaders, `fc1` partial staging, and single-pass plain / `Gelu2x` GEMMs.

use furiosa_opt_std::prelude::*;

use super::span::{Win1, Win2};
use super::types::{
    ConvOut1WeightDm, Fc11BiasLayersDm, Fc11WeightDm, Ffn32, Flat, Head64, Hidden32, Intermediate,
    Layers24, Linear11WeightDm, Linear12WeightDm, Linear21WeightDm, Linear22WeightDm, Proj32,
    Projected, Qkv1BiasLayersDm, Qkv1WeightDm, Qkv3Hbm, Qkv3072, Rows128, Rows256, Text, Width,
    WinKeys, WinPair2, Wins1,
};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::convolution::asr_conv::{commit_gelu2x_bf16, contract_tail, fill_packet_trf};
use crate::tensor::parallel::Chip;

/// O-cluster-split packed linear weights (`[O/NS, I/KS, NS, KS]`) and undivided FP32 bias.
#[derive(DeviceSend)]
pub struct PackedLinear<I: AxisName, O: AxisName, const NS: usize, const KS: usize> {
    pub weight: HbmTensor<bf16, Chip, m![O / { NS }, I / { KS }, O % { NS }, I % { KS }]>,
    pub bias: HbmTensor<f32, Chip, m![O]>,
}

impl<I: AxisName, O: AxisName, const NS: usize, const KS: usize> PackedLinear<I, O, NS, KS> {
    pub(super) fn pack(
        cx: &mut Context<'_>,
        coeff: impl Fn(usize, usize) -> f32,
        bias_fn: impl Fn(usize) -> f32,
    ) -> Result<Self, LoadError> {
        let mut packed = Vec::with_capacity(O::SIZE * I::SIZE);
        for og in 0..O::SIZE / NS {
            for kp in 0..I::SIZE / KS {
                for ow in 0..NS {
                    let o = og * NS + ow;
                    for kw in 0..KS {
                        packed.push(bf16::from_f32(coeff(o, kp * KS + kw)));
                    }
                }
            }
        }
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

    pub(super) fn load_scaled(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        scale: f32,
    ) -> Result<Self, LoadError> {
        let w = cx.field("weight", "weight", |cx| {
            cx.floats(from, &[O::SIZE, I::SIZE])
        })?;
        let b = cx.field("bias", "bias", |cx| cx.floats(from, &[O::SIZE]))?;
        Self::pack(cx, |o, i| w[o * I::SIZE + i] * scale, |o| b[o])
    }
}

macro_rules! def_stage_fc1_w1_slice {
    ($fn_name:ident, $div:literal, $parts:literal) => {
        pub(super) fn $fn_name(
            device: &mut Device,
            proj: &PackedLinear<Width, Intermediate, 512, 32>,
            dst: &mut Fc11WeightDm,
            idx: usize,
        ) {
            let w_v: HbmTensorView<
                '_,
                bf16,
                Chip,
                m![
                    Intermediate / 512,
                    Width / 32,
                    Intermediate % 512 / 256,
                    Intermediate % 256 / $div,
                    Intermediate % $div,
                    Width % 32
                ],
            > = unsafe { proj.weight.view().reshape() };
            let dst_v: DmTensorViewMut<
                '_,
                bf16,
                Chip,
                m![Intermediate / 2048],
                m![Intermediate % 2048 / 512, Intermediate % 512 / 256, Width / 32],
                m![Intermediate % 256 / $div, Intermediate % $div, Width % 32],
            > = unsafe { dst.view_mut().reshape() };
            w_v.tile::<
                m![Intermediate % 256 / $div],
                1,
                m![
                    Intermediate / 512,
                    Width / 32,
                    Intermediate % 512 / 256,
                    Intermediate % 256 / $div = 1 # $parts,
                    Intermediate % $div,
                    Width % 32
                ],
            >(idx)
            .to_dm_view(
                &mut device.tdma,
                dst_v.tile::<
                    m![Intermediate % 256 / $div],
                    1,
                    m![Intermediate % 256 / $div = 1 #{!} $parts, Intermediate % $div, Width % 32],
                >(idx),
            );
        }
    };
}

/// Unified single-pass GEMM with optional `Gelu2x` epilogue, optional bias, and optional prefetch.
macro_rules! def_single_gemm {
    (
        fn_name = $fn_name:ident,
        dev = $dev:ident,
        slab = ($slab:ident : $slab_ty:ty),
        extra = ($($p_name:ident : $p_ty:ty),* $(,)?),
        input = ($input:ident : $input_ty:ty),
        ret = $ret:ty,
        in_ax = $in_ax:ident,
        out_ax = $out_ax:ident,
        ns = $ns:literal,
        ks = $ks:literal,
        nr = $nr:literal,
        cl = $cl:ty,
        sl = $sl:ty,
        kept = $kept:ty,
        folded = $folded:ty,
        out_dm = $out_dm:ty,
        load_in = $load_in_expr:expr,
        $(load_bias = $load_bias_expr:expr,)?
        epilogue = $epi_mode:ident $(($gelu_fetch:ty, $gelu_collect:ty, $gelu_narrow:ty $(,)?))?,
        out_hbm = $out_hbm:ty,
        prefetch = $pf_mode:ident $(,)?
    ) => {
        def_single_gemm!(@fn $pf_mode, $fn_name, $dev, ($($p_name : $p_ty),*), $slab : $slab_ty, $input : $input_ty, $ret, prefetch, {
            type Cl = $cl;
            type Sl = $sl;
            type Kept = $kept;
            type Folded = $folded;
            type InDm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, $in_ax % $ks]>;
            type OutDm = $out_dm;

            let in_dm: InDm = $load_in_expr;
            $(let offsets = $load_bias_expr;)?
            let _next = def_single_gemm!(@do_pf $pf_mode, $dev, prefetch);
            let reg: TrfTensor<
                bf16, Chip, Cl, Sl, m![WinKeys % 8],
                m![$in_ax % $ks / 4, WinKeys / 32, WinKeys % 32 / 8, $in_ax % 4],
            > = fill_packet_trf!($dev, in_dm.view(), WinKeys, $in_ax, $ks);
            drop(in_dm);

            let mut proj_dm: OutDm = DmTensor::new();
            def_single_gemm!(
                @contract ($($load_bias_expr)?),
                $dev, $slab, reg, proj_dm, $in_ax, $out_ax, $ns, $ks, $nr, Folded, Kept
                $(, { let _ = stringify!($load_bias_expr); &offsets })?
            );
            drop(reg);
            drop($slab);

            let out_dm = def_single_gemm!(@epi $epi_mode $($gelu_fetch, $gelu_collect, $gelu_narrow)?, $dev, proj_dm, OutDm, $out_ax);
            let mut out: HbmTensor<bf16, Chip, $out_hbm> = HbmTensor::new();
            out_dm.view().to_hbm_view(&mut $dev.tdma, out.view_mut());
            def_single_gemm!(@ret $pf_mode, unsafe { out.reshape() }, _next)
        });
    };
    (@fn yes, $fn_name:ident, $dev:ident, ($($p_name:ident : $p_ty:ty),*), $slab:ident : $slab_ty:ty, $input:ident : $input_ty:ty, $ret:ty, $pf:ident, $body:block) => {
        pub(super) fn $fn_name<N>(
            $dev: &mut Device,
            $($p_name: $p_ty,)*
            $slab: $slab_ty,
            $input: $input_ty,
            $pf: impl FnOnce(&mut Device) -> N,
        ) -> ($ret, N) $body
    };
    (@fn no, $fn_name:ident, $dev:ident, ($($p_name:ident : $p_ty:ty),*), $slab:ident : $slab_ty:ty, $input:ident : $input_ty:ty, $ret:ty, $_pf:ident, $body:block) => {
        pub(super) fn $fn_name(
            $dev: &mut Device,
            $($p_name: $p_ty,)*
            $slab: $slab_ty,
            $input: $input_ty,
        ) -> $ret $body
    };
    (@do_pf yes, $dev:ident, $pf:ident) => { $pf($dev) };
    (@do_pf no, $_dev:ident, $_pf:ident) => { () };
    (@contract ($_unused:expr), $dev:ident, $slab:ident, $reg:ident, $proj:ident, $in_ax:ident, $out_ax:ident, $ns:literal, $ks:literal, $nr:literal, $folded:ty, $kept:ty, $offsets:expr) => {
        contract_tail!(
            $dev, &$slab, &$reg, $proj.view_mut(),
            in_ax = $in_ax, out_ax = $out_ax, row = WinKeys,
            ns = $ns, ks = $ks, nr = $nr, folded = $folded, kept = $kept, bias = $offsets,
        );
    };
    (@contract (), $dev:ident, $slab:ident, $reg:ident, $proj:ident, $in_ax:ident, $out_ax:ident, $ns:literal, $ks:literal, $nr:literal, $folded:ty, $kept:ty) => {
        contract_tail!(
            $dev, &$slab, &$reg, $proj.view_mut(),
            in_ax = $in_ax, out_ax = $out_ax, row = WinKeys,
            ns = $ns, ks = $ks, nr = $nr, folded = $folded, kept = $kept,
        );
    };
    (@epi plain, $_dev:ident, $proj:ident, $_OutDm:ident, $_ax:ident) => { $proj };
    (@epi gelu $f:ty, $c:ty, $n:ty, $dev:ident, $proj:ident, $OutDm:ident, $ax:ident) => {{
        let mut out_dm: $OutDm = DmTensor::new();
        commit_gelu2x_bf16!($dev, $proj.view(), out_dm.view_mut(), fetch = $f, collect = $c, narrow = $n, ax = $ax);
        drop($proj);
        out_dm
    }};
    (@ret yes, $val:expr, $next:ident) => { ($val, $next) };
    (@ret no, $val:expr, $_next:ident) => { $val };
}

pub(super) fn load_kept_bias<O: AxisName, Cl: M, Kept: M, const NR: usize>(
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

pub(super) fn load_kept_bias_layer<O: AxisName, Cl: M, Kept: M, const NR: usize>(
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

pub(super) fn load_kept_bias_layer_blk<
    O: AxisName,
    Cl: M,
    Kept: M,
    const NR: usize,
    const BLK: usize,
>(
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

def_stage_fc1_w1_slice!(stage_fc1_w1_half, 128, 2);
def_stage_fc1_w1_slice!(stage_fc1_w1_quarter, 64, 4);

def_single_gemm!(
    fn_name = run_qkv_w1, dev = dev,
    slab = (slab: Qkv1WeightDm), extra = (bias_dm: &Qkv1BiasLayersDm, layer_idx: usize),
    input = (input: &Hidden32<Win1>), ret = Qkv3Hbm<Win1>,
    in_ax = Width, out_ax = Qkv3072, ns = 192, ks = 32, nr = 192,
    cl = m![Qkv3072 / 1536],
    sl = m![Qkv3072 % 1536 / 384, Qkv3072 % 384 / 192, Width / 32],
    kept = m![Qkv3072 % 1536 / 384, Qkv3072 % 384 / 192, 1 # 2, WinKeys / 8],
    folded = m![Qkv3072 % 192 / 8, WinKeys / 8, Qkv3072 % 8],
    out_dm = DmTensor<bf16, Chip, Cl, Kept, m![Qkv3072 % 192 / Head64, WinKeys % 8, Qkv3072 % Head64]>,
    load_in = input.view().to_dm(&mut dev.tdma),
    load_bias = load_kept_bias_layer::<Qkv3072, Cl, Kept, 192>(dev, bias_dm, layer_idx),
    epilogue = plain,
    out_hbm = m![Qkv3072 / Head64, Wins1, WinKeys, Qkv3072 % Head64],
    prefetch = yes,
);

def_single_gemm!(
    fn_name = run_fc1_gelu_w1, dev = dev,
    slab = (slab: Fc11WeightDm), extra = (bias_dm: &Fc11BiasLayersDm, layer_idx: usize),
    input = (input: &Hidden32<Win1>), ret = Ffn32<Win1>,
    in_ax = Width, out_ax = Intermediate, ns = 256, ks = 32, nr = 128,
    cl = m![Intermediate / 2048],
    sl = m![Intermediate % 2048 / 512, Intermediate % 512 / 256, Width / 32],
    kept = m![Intermediate % 2048 / 512, Intermediate % 512 / 256, Intermediate % 256 / 128, WinKeys / 8],
    folded = m![Intermediate % 256 / 128, Intermediate % 128 / 8, WinKeys / 8, Intermediate % 8],
    out_dm = DmTensor<bf16, Chip, Cl, Kept, m![Intermediate % 128 / 32, WinKeys % 8, Intermediate % 32]>,
    load_in = input.view().to_dm(&mut dev.tdma),
    load_bias = load_kept_bias_layer::<Intermediate, Cl, Kept, 128>(dev, bias_dm, layer_idx),
    epilogue = gelu(
        m![Intermediate % 128 / 32, WinKeys % 8, Intermediate % 32 / 16],
        m![Intermediate % 128 / 32, WinKeys % 8, Intermediate % 32 / 8],
        m![Intermediate % 128 / 32, WinKeys % 8, Intermediate % 32 / 4],
    ),
    out_hbm = m![Wins1, Intermediate / 128, Intermediate % 128 / 32, WinKeys, Intermediate % 32],
    prefetch = yes,
);

def_single_gemm!(
    fn_name = run_linear1_gelu_w1, dev = dev,
    slab = (slab: Linear11WeightDm), extra = (proj: &PackedLinear<Width, Projected, 256, 32>),
    input = (input: &Hidden32<Win1>), ret = Proj32<Win1>,
    in_ax = Width, out_ax = Projected, ns = 64, ks = 32, nr = 32,
    cl = m![Projected / 512],
    sl = m![Projected % 512 / 256, Projected % 256 / 64, Width / 32],
    kept = m![Projected % 512 / 256, Projected % 256 / 64, Projected % 64 / 32, WinKeys / 8],
    folded = m![Projected % 64 / 32, Projected % 32 / 8, WinKeys / 8, Projected % 8],
    out_dm = DmTensor<bf16, Chip, Cl, Kept, m![WinKeys % 8, Projected % 32]>,
    load_in = input.view().to_dm(&mut dev.tdma),
    load_bias = load_kept_bias::<Projected, Cl, Kept, 32>(dev, &proj.bias),
    epilogue = gelu(
        m![WinKeys % 8, Projected % 32 / 16],
        m![WinKeys % 8, Projected % 32 / 8],
        m![WinKeys % 8, Projected % 32 / 4],
    ),
    out_hbm = m![Wins1, Projected / 32, WinKeys, Projected % 32],
    prefetch = yes,
);

def_single_gemm!(
    fn_name = run_linear1_gelu_w2, dev = dev,
    slab = (slab: Linear12WeightDm), extra = (proj: &PackedLinear<Width, Projected, 256, 32>),
    input = (input: &Hidden32<Win2>), ret = Proj32<Win2>,
    in_ax = Width, out_ax = Projected, ns = 128, ks = 32, nr = 64,
    cl = m![Projected / 512],
    sl = m![WinPair2, Projected % 512 / 256, Projected % 256 / 128, Width / 32],
    kept = m![WinPair2, Projected % 512 / 256, Projected % 256 / 128, Projected % 128 / 64, WinKeys / 8],
    folded = m![Projected % 128 / 64, Projected % 64 / 8, WinKeys / 8, Projected % 8],
    out_dm = DmTensor<bf16, Chip, Cl, Kept, m![Projected % 64 / 32, WinKeys % 8, Projected % 32]>,
    load_in = {
        let in_v: HbmTensorView<'_, bf16, Chip, m![WinPair2, Width / 32, WinKeys, Width % 32]> =
            unsafe { input.view().reshape() };
        in_v.to_dm(&mut dev.tdma)
    },
    load_bias = load_kept_bias::<Projected, Cl, Kept, 64>(dev, &proj.bias),
    epilogue = gelu(
        m![Projected % 64 / 32, WinKeys % 8, Projected % 32 / 16],
        m![Projected % 64 / 32, WinKeys % 8, Projected % 32 / 8],
        m![Projected % 64 / 32, WinKeys % 8, Projected % 32 / 4],
    ),
    out_hbm = m![WinPair2, Projected / 64, Projected % 64 / 32, WinKeys, Projected % 32],
    prefetch = yes,
);

def_single_gemm!(
    fn_name = run_linear2_out_w1, dev = dev,
    slab = (slab: Linear21WeightDm), extra = (proj: &PackedLinear<Projected, Text, 512, 32>),
    input = (input: &Proj32<Win1>), ret = HbmTensor<bf16, Chip, m![Rows128, Text]>,
    in_ax = Projected, out_ax = Text, ns = 256, ks = 32, nr = 128,
    cl = m![Text / 1024],
    sl = m![1 # 2, Text % 1024 / 512, Text % 512 / 256, Projected / 32],
    kept = m![1 # 2, Text % 1024 / 512, Text % 512 / 256, Text % 256 / 128, WinKeys / 8],
    folded = m![Text % 256 / 128, Text % 128 / 8, WinKeys / 8, Text % 8],
    out_dm = DmTensor<bf16, Chip, Cl, Kept, m![WinKeys % 8, Text % 128]>,
    load_in = {
        let in_v: HbmTensorView<'_, bf16, Chip, m![Wins1, Projected / 32, WinKeys, Projected % 32]> =
            unsafe { input.view().reshape() };
        in_v.to_dm(&mut dev.tdma)
    },
    load_bias = load_kept_bias::<Text, Cl, Kept, 128>(dev, &proj.bias),
    epilogue = plain,
    out_hbm = m![WinKeys, Text],
    prefetch = no,
);

def_single_gemm!(
    fn_name = run_linear2_out_w2, dev = dev,
    slab = (slab: Linear22WeightDm), extra = (proj: &PackedLinear<Projected, Text, 512, 32>),
    input = (input: &Proj32<Win2>), ret = HbmTensor<bf16, Chip, m![Rows256, Text]>,
    in_ax = Projected, out_ax = Text, ns = 256, ks = 32, nr = 128,
    cl = m![Text / 1024],
    sl = m![WinPair2, Text % 1024 / 512, Text % 512 / 256, Projected / 32],
    kept = m![WinPair2, Text % 1024 / 512, Text % 512 / 256, Text % 256 / 128, WinKeys / 8],
    folded = m![Text % 256 / 128, Text % 128 / 8, WinKeys / 8, Text % 8],
    out_dm = DmTensor<bf16, Chip, Cl, Kept, m![WinKeys % 8, Text % 128]>,
    load_in = {
        let in_v: HbmTensorView<'_, bf16, Chip, m![WinPair2, Projected / 32, WinKeys, Projected % 32]> =
            unsafe { input.view().reshape() };
        in_v.to_dm(&mut dev.tdma)
    },
    load_bias = load_kept_bias::<Text, Cl, Kept, 128>(dev, &proj.bias),
    epilogue = plain,
    out_hbm = m![WinPair2, WinKeys, Text],
    prefetch = no,
);

def_single_gemm!(
    fn_name = run_conv_out_w1, dev = dev,
    slab = (slab: ConvOut1WeightDm), extra = (),
    input = (input: &HbmTensor<bf16, Chip, m![Rows128, Flat]>), ret = Hidden32<Win1>,
    in_ax = Flat, out_ax = Width, ns = 256, ks = 64, nr = 32,
    cl = m![Width / 512],
    sl = m![Width % 512 / 256, Flat / 64],
    kept = m![Width % 512 / 256, Width % 256 / 32, WinKeys / 8],
    folded = m![Width % 256 / 32, Width % 32 / 8, WinKeys / 8, Width % 8],
    out_dm = DmTensor<bf16, Chip, Cl, Kept, m![WinKeys % 8, Width % 32]>,
    load_in = {
        let in_v: HbmTensorView<'_, bf16, Chip, m![WinKeys, Flat]> =
            unsafe { input.view().reshape() };
        in_v.to_dm(&mut dev.tdma)
    },
    epilogue = plain,
    out_hbm = m![Wins1, Width / 32, WinKeys, Width % 32],
    prefetch = no,
);
