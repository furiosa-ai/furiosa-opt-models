//! Single-pass residual-fused O-cluster-split GEMMs (`out_proj + res` for `W=1..8`, `fc2 + res` `W=1`).

use furiosa_opt_std::prelude::*;

use super::gemm_single::{load_kept_bias_layer, load_kept_bias_layer_blk};
use super::span::{Win1, Win2, Win8, WindowSpan};
use super::types::{
    Fc21BiasLayersDm, Fc21WeightDm, Ffn32, HeadMajor32, Hidden32, Inner, Intermediate,
    Out1BiasLayersDm, Out2BiasLayersDm, Out4BiasLayersDm, Out8BiasLayersDm, OutProj1ResDm,
    OutProj1WeightDm, OutProj2ResDm, OutProj4ResDm, OutProj4WeightDm, OutProj8ResDm,
    OutProj8WeightDm, Tile64, Width, WinHalves, WinKeys, WinPair2, WinQuad4, Wins8,
};
use crate::ops::convolution::asr_conv::{
    add_vrf_bf16, contract_tail, fetch_vrf_f32, fill_packet_trf,
};
use crate::tensor::parallel::Chip;

macro_rules! def_out_proj_res_tile64 {
    (
        fn_name = $fn_name:ident,
        win = $win:ty,
        slab_ty = $slab_ty:ty,
        bias_ty = $bias_ty:ty,
        res_dm = $res_dm:ty,
        sl = $sl:ty,
        kept = $kept:ty,
        folded = $folded:ty,
        ns = $ns:literal,
        nr = $nr:literal,
        in_hbm = $in_hbm:ty,
        out_hbm = $out_hbm:ty,
        vrf_ty = $vrf_ty:ty,
        vrf_fetch = $vrf_fetch:ty,
        vrf_collect = $vrf_collect:ty,
        slab_prepare = ($slab_param:ident => $slab_expr:expr),
        load_bias = ($b_dev:ident, $b_dm:ident, $b_l:ident => $load_bias_expr:expr) $(,)?
    ) => {
        pub(super) fn $fn_name<N>(
            $b_dev: &mut Device,
            $slab_param: $slab_ty,
            $b_dm: &$bias_ty,
            $b_l: usize,
            input: &HeadMajor32<$win, Inner>,
            res_dm: $res_dm,
            prefetch: impl FnOnce(&mut Device) -> N,
        ) -> (Hidden32<$win>, N) {
            type Cl = m![Width / 512];
            type Sl = $sl;
            type Kept = $kept;
            type Folded = $folded;
            type InDm = DmTensor<bf16, Chip, Cl, Sl, m![Tile64, Inner % 32]>;
            type ResDm = $res_dm;

            let slab: DmTensor<bf16, Chip, Cl, Sl, m![Width % $ns, Inner % 32]> = $slab_expr;
            let in_v: HbmTensorView<'_, bf16, Chip, $in_hbm> = unsafe { input.view().reshape() };
            let in_dm: InDm = in_v.to_dm(&mut $b_dev.tdma);
            let offsets = $load_bias_expr;
            let next = prefetch($b_dev);
            let reg: TrfTensor<
                bf16,
                Chip,
                Cl,
                Sl,
                m![Tile64 % 8],
                m![Inner % 32 / 4, Tile64 / 32, Tile64 % 32 / 8, Inner % 4],
            > = fill_packet_trf!($b_dev, in_dm.view(), Tile64, Inner, 32);
            drop(in_dm);

            let mut proj_dm: ResDm = DmTensor::new();
            contract_tail!(
                $b_dev,
                &slab,
                &reg,
                proj_dm.view_mut(),
                in_ax = Inner,
                out_ax = Width,
                row = Tile64,
                ns = $ns,
                ks = 32,
                nr = $nr,
                folded = Folded,
                kept = Kept,
                bias = &offsets,
            );
            drop(reg);
            drop(slab);

            let res_vrf: $vrf_ty = fetch_vrf_f32!(
                $b_dev,
                res_dm.view(),
                fetch = $vrf_fetch,
                collect = $vrf_collect,
                ax = Width,
            );
            drop(res_dm);

            let mut out_dm: ResDm = DmTensor::new();
            add_vrf_bf16!(
                $b_dev,
                proj_dm.view(),
                &res_vrf,
                out_dm.view_mut(),
                fetch = $vrf_fetch,
                collect = $vrf_collect,
                ax = Width,
            );
            drop(proj_dm);
            drop(res_vrf);

            let mut out: HbmTensor<bf16, Chip, $out_hbm> = HbmTensor::new();
            out_dm.view().to_hbm_view(&mut $b_dev.tdma, out.view_mut());
            (unsafe { out.reshape() }, next)
        }
    };
}

/// Shared body for single-pass residual GEMMs that load `res_vrf` before `contract_tail!`.
macro_rules! run_eager_res_body {
    (
        device = $dev:expr, slab = $slab:expr, offsets = $offsets:expr,
        in_dm = $in_dm:ident, res_dm = $res_dm:ident,
        in_ax = $in_ax:ident, ns = $ns:literal, nr = $nr:literal,
        sl = $sl:ty, kept = $kept:ty, folded = $folded:ty, res_ty = $res_ty:ty,
        vrf_ty = $vrf_ty:ty, vrf_fetch = $vf:ty, vrf_collect = $vc:ty,
        out_dm = $out_dm:ident $(,)?
    ) => {
        let reg: TrfTensor<
            bf16,
            Chip,
            Cl,
            $sl,
            m![WinKeys % 8],
            m![$in_ax % 32 / 4, WinKeys / 32, WinKeys % 32 / 8, $in_ax % 4],
        > = fill_packet_trf!($dev, $in_dm.view(), WinKeys, $in_ax, 32);
        drop($in_dm);
        let rv: $vrf_ty =
            fetch_vrf_f32!($dev, $res_dm.view(), fetch = $vf, collect = $vc, ax = Width);
        drop($res_dm);
        let mut proj_dm: $res_ty = DmTensor::new();
        contract_tail!(
            $dev,
            &$slab,
            &reg,
            proj_dm.view_mut(),
            in_ax = $in_ax,
            out_ax = Width,
            row = WinKeys,
            ns = $ns,
            ks = 32,
            nr = $nr,
            folded = $folded,
            kept = $kept,
            bias = &$offsets,
        );
        drop(reg);
        let mut $out_dm: $res_ty = DmTensor::new();
        add_vrf_bf16!(
            $dev,
            proj_dm.view(),
            &rv,
            $out_dm.view_mut(),
            fetch = $vf,
            collect = $vc,
            ax = Width
        );
        drop(proj_dm);
        drop(rv);
    };
}

def_out_proj_res_tile64!(
    fn_name = run_out_proj_res_w1, win = Win1, slab_ty = OutProj1WeightDm, bias_ty = Out1BiasLayersDm,
    res_dm = OutProj1ResDm,
    sl = m![WinHalves, Width % 512 / 256, Width % 256 / 128, Inner / 32],
    kept = m![WinHalves, Width % 512 / 256, Width % 256 / 128, Width % 128 / 32, Tile64 / 8],
    folded = m![Width % 128 / 32, Width % 32 / 8, Tile64 / 8, Width % 8],
    ns = 128, nr = 32,
    in_hbm = m![Inner / 32, WinHalves, Tile64, Inner % 32],
    out_hbm = m![Width / 32, WinHalves, Tile64, Width % 32],
    vrf_ty = VrfTensor<f32, Chip, Cl, Kept, m![Tile64 % 8, Width % 32]>,
    vrf_fetch = m![Tile64 % 8, Width % 32 / 16], vrf_collect = m![Tile64 % 8, Width % 32 / 8],
    slab_prepare = (slab => slab),
    load_bias = (dev, bias_dm, layer_idx => load_kept_bias_layer::<Width, Cl, Kept, 32>(dev, bias_dm, layer_idx)),
);

def_out_proj_res_tile64!(
    fn_name = run_out_proj_res_w2, win = Win2, slab_ty = OutProj4WeightDm, bias_ty = Out2BiasLayersDm,
    res_dm = OutProj2ResDm,
    sl = m![WinPair2, WinHalves, Width % 512 / 256, Inner / 32],
    kept = m![WinPair2, WinHalves, Width % 512 / 256, Width % 256 / 64, Tile64 / 8],
    folded = m![Width % 256 / 64, Width % 64 / 8, Tile64 / 8, Width % 8],
    ns = 256, nr = 64,
    in_hbm = m![Inner / 32, WinPair2, WinHalves, Tile64, Inner % 32],
    out_hbm = m![WinPair2, Width / 64, Width % 64 / 32, WinHalves, Tile64, Width % 32],
    vrf_ty = VrfTensor<f32, Chip, Cl, Kept, m![Width % 64 / 32, Tile64 % 8, Width % 32]>,
    vrf_fetch = m![Width % 64 / 32, Tile64 % 8, Width % 32 / 16],
    vrf_collect = m![Width % 64 / 32, Tile64 % 8, Width % 32 / 8],
    slab_prepare = (slab_raw => unsafe { slab_raw.reshape() }),
    load_bias = (dev, bias_dm, layer_idx => load_kept_bias_layer_blk::<Width, Cl, Kept, 64, 32>(dev, bias_dm, layer_idx)),
);

/// 2c) `out_proj + res` for `W=4`: `Sl = [WinQuad4(4), Width%512/256(2), Inner/32(32)]` (1 pass).
pub(super) fn run_out_proj_res_quads<W: WindowSpan, Quads: AxisName, N>(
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
    let mut in0: InDm = DmTensor::new();
    in_q.tile::<m![Quads], 1, m![Inner / 32, Quads = 1 # Quads, WinQuad4, WinKeys, Inner % 32]>(0)
        .to_dm_view(&mut device.tdma, in0.view_mut());
    let offsets = load_kept_bias_layer_blk::<Width, Cl, Kept, 128, 32>(device, bias_dm, layer_idx);
    let next = prefetch(device);

    run_eager_res_body!(
        device = device,
        slab = slab,
        offsets = offsets,
        in_dm = in0,
        res_dm = res0,
        in_ax = Inner,
        ns = 256,
        nr = 128,
        sl = Sl,
        kept = Kept,
        folded = Folded,
        res_ty = OutProj4ResDm,
        vrf_ty = ResVrf,
        vrf_fetch = m![Width % 128 / 32, WinKeys % 8, Width % 32 / 16],
        vrf_collect = m![Width % 128 / 32, WinKeys % 8, Width % 32 / 8],
        out_dm = out0,
    );
    out0.view().to_hbm_view(
        &mut device.tdma,
        out_q.view_mut().tile::<m![Quads], 1, m![
            Quads = 1 #{!} Quads, WinQuad4, Width / 128, Width % 128 / 32, WinKeys, Width % 32
        ]>(0),
    );
    drop(slab);
    (unsafe { out_q.reshape() }, next)
}

/// 2d) `out_proj + res` for `W=8`: `Sl = [Wins8(8), Inner/32(32)]` -> all 8 windows in 1 pass.
pub(super) fn run_out_proj_res_w8<N>(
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
    > = fill_packet_trf!(device, in_dm.view(), WinKeys, Inner, 32);
    drop(in_dm);

    let mut proj_dm: ResDm = DmTensor::new();
    contract_tail!(
        device,
        &slab,
        &reg,
        proj_dm.view_mut(),
        in_ax = Inner,
        out_ax = Width,
        row = WinKeys,
        ns = 512,
        ks = 32,
        nr = 256,
        folded = Folded,
        kept = Kept,
        bias = &offsets,
    );
    drop(reg);
    drop(slab);
    drop(offsets);

    let mut out_dm: ResDm = DmTensor::new();
    for h in 0..2 {
        type HalfR = m![Width % 256 / 32 = 4 # 8, WinKeys % 8, Width % 32];
        type HalfW = m![Width % 256 / 32 = 4 #{!} 8, WinKeys % 8, Width % 32];
        let res_vrf: VrfTensor<
            f32,
            Chip,
            Cl,
            Kept,
            m![Width % 256 / 32 = 4, WinKeys % 8, Width % 32],
        > = fetch_vrf_f32!(
            device,
            res_dm.view().tile::<m![Width % 256 / 32], 4, HalfR>(h * 4),
            fetch = m![Width % 256 / 32 = 4, WinKeys % 8, Width % 32 / 16],
            collect = m![Width % 256 / 32 = 4, WinKeys % 8, Width % 32 / 8],
            ax = Width,
        );
        add_vrf_bf16!(
            device,
            proj_dm.view().tile::<m![Width % 256 / 32], 4, HalfR>(h * 4),
            &res_vrf,
            out_dm
                .view_mut()
                .tile::<m![Width % 256 / 32], 4, HalfW>(h * 4),
            fetch = m![Width % 256 / 32 = 4, WinKeys % 8, Width % 32 / 16],
            collect = m![Width % 256 / 32 = 4, WinKeys % 8, Width % 32 / 8],
            ax = Width,
        );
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

/// 4a) `fc2 + res` for `W=1`: 256/256 active slices (`Sl = [2, 128]`), 128-way reduce.
pub(super) fn run_fc2_res_w1<N>(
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

    run_eager_res_body!(
        device = device,
        slab = slab,
        offsets = offsets,
        in_dm = in_dm,
        res_dm = res_dm,
        in_ax = Intermediate,
        ns = 256,
        nr = 32,
        sl = Sl,
        kept = Kept,
        folded = Folded,
        res_ty = ResDm,
        vrf_ty = ResVrf,
        vrf_fetch = m![WinKeys % 8, Width % 32 / 16],
        vrf_collect = m![WinKeys % 8, Width % 32 / 8],
        out_dm = out_dm,
    );
    drop(slab);

    let mut out: Hidden32<Win1> = HbmTensor::new();
    out_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    (out, next)
}
