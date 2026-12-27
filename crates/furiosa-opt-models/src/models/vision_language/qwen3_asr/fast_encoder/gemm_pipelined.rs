//! Multi-group (`WinPair2`) double-buffered pipelined tower GEMMs (`qkv`, `fc1+Gelu2x`, `fc2+res`).

use furiosa_opt_std::prelude::*;

use super::gemm_single::{load_kept_bias_layer, load_kept_bias_layer_blk};
use super::span::WindowSpan;
use super::types::{
    Fc12BiasLayersDm, Fc12InDm, Fc12WeightDm, Fc22BiasLayersDm, Fc22WeightDm, Ffn32, Head64,
    Hidden32, Intermediate, Qkv2BiasLayersDm, Qkv2InDm, Qkv2WeightDm, Qkv3Hbm, Qkv3072, Width,
    WinKeys, WinPair2,
};
use crate::ops::convolution::asr_conv::{
    add_vrf_bf16, commit_gelu2x_bf16, contract_tail, fetch_vrf_f32, fill_packet_trf,
};
use crate::tensor::parallel::Chip;

/// Declare the typed `InDm`/`Reg`/`OutDm` aliases and `load_in`/`fill`/`contract`/`store` closures
/// shared by every multi-group (`Pairs`/`Quads`) pipelined GEMM.
macro_rules! pipe_gemm_setup {
    (
        group = $grp:ident,
        in_ax = $in_ax:ident,
        out_ax = $out_ax:ident,
        ns = $ns:literal,
        ks = $ks:literal,
        nr = $nr:literal,
        cl = $cl:ty,
        sl = $sl:ty,
        kept = $kept:ty,
        folded = $folded:ty,
        in_dm = $in_dm_ty:ty,
        out_dm = $out_dm_ty:ty,
        in_hbm = $in_hbm:ty,
        in_tile = $in_tile:ty,
        out_hbm = $out_hbm:ty,
        out_tile = $out_tile:ty,
        input = $input:expr,
        slab = $slab:expr,
        $(bias = $offsets:expr,)?
        ids = ($InDm:ident, $Reg:ident, $OutDm:ident, $out_g:ident, $load_in:ident, $fill:ident, $contract:ident, $store:ident) $(,)?
    ) => {
        type Cl = $cl;
        type Sl = $sl;
        type Kept = $kept;
        type Folded = $folded;
        type $InDm = $in_dm_ty;
        type $Reg = TrfTensor<
            bf16, Chip, Cl, Sl, m![WinKeys % 8],
            m![$in_ax % $ks / 4, WinKeys / 32, WinKeys % 32 / 8, $in_ax % 4],
        >;
        type $OutDm = $out_dm_ty;

        let in_g: HbmTensorView<'_, bf16, Chip, $in_hbm> = unsafe { $input.view().reshape() };
        let mut $out_g: HbmTensor<bf16, Chip, $out_hbm> = HbmTensor::new();

        let $load_in = |device: &mut Device, g: usize, dst: &mut $InDm| {
            in_g.tile::<m![$grp], 1, $in_tile>(g)
                .to_dm_view(&mut device.tdma, dst.view_mut());
        };
        let $fill = |device: &mut Device, in_dm: &$InDm| -> $Reg {
            fill_packet_trf!(device, in_dm.view(), WinKeys, $in_ax, $ks)
        };
        let $contract = |device: &mut Device, reg: &$Reg, dst: &mut $OutDm| {
            contract_tail!(
                device, &$slab, reg, dst.view_mut(),
                in_ax = $in_ax, out_ax = $out_ax, row = WinKeys,
                ns = $ns, ks = $ks, nr = $nr, folded = Folded, kept = Kept
                $(, bias = $offsets)?,
            );
        };
        let $store = |device: &mut Device,
                      kept: &$OutDm,
                      out_g: &mut HbmTensor<bf16, Chip, $out_hbm>,
                      g: usize| {
            kept.view()
                .to_hbm_view(&mut device.tdma, out_g.view_mut().tile::<m![$grp], 1, $out_tile>(g));
        };
    };
}

/// Shared 1-pass or 2-pass double-buffered pipeline with optional `Gelu2x` epilogue and prefetch.
macro_rules! pipe_run_1_or_2 {
    (
        count = $count:expr, device = $dev:expr, in0 = $in0:expr, out_hbm = $out_hbm:expr,
        in_dm = $InDm:ty, out_dm = $OutDm:ty,
        load_in = $load_in:expr, fill = $fill:expr, contract = $contract:expr, store = $store:expr,
        gelu = $gelu:expr, prefetch = $prefetch:expr $(,)?
    ) => {{
        let mut proj_tmp: $OutDm = DmTensor::new();
        let mut out0: $OutDm = DmTensor::new();
        if const { $count == 1 } {
            let next = $prefetch($dev);
            let r0 = $fill($dev, &$in0);
            $contract($dev, &r0, &mut proj_tmp);
            drop(r0);
            $gelu($dev, &proj_tmp, &mut out0);
            $store($dev, &out0, &mut $out_hbm, 0);
            next
        } else {
            let mut in1: $InDm = DmTensor::new();
            let mut out1: $OutDm = DmTensor::new();
            let r0 = $fill($dev, &$in0);
            $load_in($dev, 1, &mut in1);
            let next = $prefetch($dev);
            $contract($dev, &r0, &mut proj_tmp);
            let r1 = $fill($dev, &in1);
            drop(r0);
            $gelu($dev, &proj_tmp, &mut out0);
            $store($dev, &out0, &mut $out_hbm, 0);
            $contract($dev, &r1, &mut proj_tmp);
            drop(r1);
            $gelu($dev, &proj_tmp, &mut out1);
            $store($dev, &out1, &mut $out_hbm, 1);
            next
        }
    }};
    (
        count = $count:expr, device = $dev:expr, in0 = $in0:expr, out_hbm = $out_hbm:expr,
        in_dm = $InDm:ty, out_dm = $OutDm:ty,
        load_in = $load_in:expr, fill = $fill:expr, contract = $contract:expr, store = $store:expr
        $(, prefetch = $prefetch:expr)? $(,)?
    ) => {{
        let mut out0: $OutDm = DmTensor::new();
        if const { $count == 1 } {
            $(let next = $prefetch($dev);)?
            let r0 = $fill($dev, &$in0);
            $contract($dev, &r0, &mut out0);
            drop(r0);
            $store($dev, &out0, &mut $out_hbm, 0);
            $(let _ = stringify!($prefetch); next)?
        } else {
            let mut in1: $InDm = DmTensor::new();
            let mut out1: $OutDm = DmTensor::new();
            let r0 = $fill($dev, &$in0);
            $load_in($dev, 1, &mut in1);
            $contract($dev, &r0, &mut out0);
            let r1 = $fill($dev, &in1);
            $(let next = $prefetch($dev);)?
            drop(r0);
            $store($dev, &out0, &mut $out_hbm, 0);
            $contract($dev, &r1, &mut out1);
            drop(r1);
            $store($dev, &out1, &mut $out_hbm, 1);
            $(let _ = stringify!($prefetch); next)?
        }
    }};
}

macro_rules! fc2_pair_step {
    ($dev:expr, $reg:ident, $res:expr, $proj:expr, $out:expr, $out_p:expr, $idx:literal,
     $contract:expr, $load_res_vrf:expr, $add_res_main:expr, $store:expr
     $(, next_fill = ($next_r:ident, $fill:expr, $next_in:expr))?
     $(, next_load_in = ($load_in:expr, $li_idx:literal, $li_dst:expr))?
     $(, next_load_res = ($load_res:expr, $lr_idx:literal, $lr_dst:expr))? $(,)?) => {
        $contract($dev, &$reg, &mut $proj);
        let rv = $load_res_vrf($dev, &$res);
        $(let $next_r = $fill($dev, &$next_in);)?
        $($load_in($dev, $li_idx, &mut $li_dst);)?
        drop($reg);
        $add_res_main($dev, &$proj, &rv, &mut $out);
        drop(rv);
        $store($dev, &$out, &mut $out_p, $idx);
        $($load_res($dev, $lr_idx, &mut $lr_dst);)?
    };
}

/// 1b) Exact `qkv` for `W=2, 4, 8`: `WinPair2` + optional `pre_in0` from `ln1(g=1)` on `Win8`.
pub(super) fn run_qkv_pairs<W: WindowSpan, Pairs: AxisName, N>(
    device: &mut Device,
    slab: Qkv2WeightDm,
    bias_dm: &Qkv2BiasLayersDm,
    layer_idx: usize,
    input: &Hidden32<W>,
    pre_in0: Option<Qkv2InDm>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Qkv3Hbm<W>, N) {
    type QkvCl = m![Qkv3072 / 1536];
    type QkvKept = m![
        WinPair2,
        Qkv3072 % 1536 / 384,
        Qkv3072 % 384 / 192,
        WinKeys / 8
    ];
    let offsets = load_kept_bias_layer::<Qkv3072, QkvCl, QkvKept, 192>(device, bias_dm, layer_idx);

    pipe_gemm_setup!(
        group = Pairs, in_ax = Width, out_ax = Qkv3072, ns = 384, ks = 32, nr = 192,
        cl = QkvCl, sl = m![WinPair2, Qkv3072 % 1536 / 384, Width / 32],
        kept = QkvKept,
        folded = m![Qkv3072 % 384 / 192, Qkv3072 % 192 / 8, WinKeys / 8, Qkv3072 % 8],
        in_dm = Qkv2InDm,
        out_dm = DmTensor<bf16, Chip, Cl, Kept, m![Qkv3072 % 192 / Head64, WinKeys % 8, Qkv3072 % Head64]>,
        in_hbm = m![Pairs, WinPair2, Width / 32, WinKeys, Width % 32],
        in_tile = m![Pairs = 1 # Pairs, WinPair2, Width / 32, WinKeys, Width % 32],
        out_hbm = m![Qkv3072 / Head64, Pairs, WinPair2, WinKeys, Qkv3072 % Head64],
        out_tile = m![Qkv3072 / Head64, Pairs = 1 #{!} Pairs, WinPair2, WinKeys, Qkv3072 % Head64],
        input = input, slab = slab, bias = &offsets,
        ids = (InDm, PairReg, OutDm, out_p, load_in, fill, contract, store),
    );

    let mut in0: InDm = match pre_in0 {
        Some(pre) => pre,
        None => {
            let mut buf: InDm = DmTensor::new();
            load_in(device, 0, &mut buf);
            buf
        }
    };

    let next = if const { Pairs::SIZE <= 2 } {
        pipe_run_1_or_2!(
            count = Pairs::SIZE,
            device = device,
            in0 = in0,
            out_hbm = out_p,
            in_dm = InDm,
            out_dm = OutDm,
            load_in = load_in,
            fill = fill,
            contract = contract,
            store = store,
            prefetch = prefetch,
        )
    } else {
        let mut out0: OutDm = DmTensor::new();
        let mut in1: InDm = DmTensor::new();
        let mut out1: OutDm = DmTensor::new();
        let mut out2: OutDm = DmTensor::new();
        let mut r0 = fill(device, &in0);
        load_in(device, 1, &mut in1);
        contract(device, &r0, &mut out0);
        let r1 = fill(device, &in1);
        load_in(device, 2, &mut in0);
        drop(r0);
        store(device, &out0, &mut out_p, 0);

        contract(device, &r1, &mut out1);
        r0 = fill(device, &in0);
        load_in(device, 3, &mut in1);
        drop(r1);

        let next = prefetch(device);

        contract(device, &r0, &mut out0);
        let r3 = fill(device, &in1);
        drop(r0);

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

/// 3b) `fc1 + Gelu2x` for `W=2, 4, 8`: `WinPair2` + optional `pre_in0` from `ln2(g=1)` on `Win8`.
pub(super) fn run_fc1_gelu_pairs<W: WindowSpan, Pairs: AxisName, N>(
    device: &mut Device,
    slab: Fc12WeightDm,
    bias_dm: &Fc12BiasLayersDm,
    layer_idx: usize,
    input: &Hidden32<W>,
    pre_in0: Option<Fc12InDm>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Ffn32<W>, N) {
    type Fc1Cl = m![Intermediate / 2048];
    type Fc1Kept = m![
        WinPair2,
        Intermediate % 2048 / 512,
        Intermediate % 512 / 256,
        WinKeys / 8
    ];
    let offsets = load_kept_bias_layer_blk::<Intermediate, Fc1Cl, Fc1Kept, 256, 128>(
        device, bias_dm, layer_idx,
    );

    pipe_gemm_setup!(
        group = Pairs, in_ax = Width, out_ax = Intermediate, ns = 512, ks = 32, nr = 256,
        cl = Fc1Cl, sl = m![WinPair2, Intermediate % 2048 / 512, Width / 32],
        kept = Fc1Kept,
        folded = m![Intermediate % 512 / 256, Intermediate % 256 / 8, WinKeys / 8, Intermediate % 8],
        in_dm = Fc12InDm,
        out_dm = DmTensor<bf16, Chip, Cl, Kept, m![Intermediate % 256 / 32, WinKeys % 8, Intermediate % 32]>,
        in_hbm = m![Pairs, WinPair2, Width / 32, WinKeys, Width % 32],
        in_tile = m![Pairs = 1 # Pairs, WinPair2, Width / 32, WinKeys, Width % 32],
        out_hbm = m![Pairs, WinPair2, Intermediate / 256, Intermediate % 256 / 32, WinKeys, Intermediate % 32],
        out_tile = m![Pairs = 1 #{!} Pairs, WinPair2, Intermediate / 256, Intermediate % 256 / 32, WinKeys, Intermediate % 32],
        input = input, slab = slab, bias = &offsets,
        ids = (InDm, PairReg, OutDm, out_p, load_in, fill, contract, store),
    );

    let mut in0: InDm = match pre_in0 {
        Some(pre) => pre,
        None => {
            let mut buf: InDm = DmTensor::new();
            load_in(device, 0, &mut buf);
            buf
        }
    };
    let gelu = |device: &mut Device, proj_dm: &OutDm, dst: &mut OutDm| {
        commit_gelu2x_bf16!(
            device,
            proj_dm.view(),
            dst.view_mut(),
            fetch = m![Intermediate % 256 / 32, WinKeys % 8, Intermediate % 32 / 16],
            collect = m![Intermediate % 256 / 32, WinKeys % 8, Intermediate % 32 / 8],
            narrow = m![Intermediate % 256 / 32, WinKeys % 8, Intermediate % 32 / 4],
            ax = Intermediate,
        );
    };

    let next = if const { Pairs::SIZE <= 2 } {
        pipe_run_1_or_2!(
            count = Pairs::SIZE,
            device = device,
            in0 = in0,
            out_hbm = out_p,
            in_dm = InDm,
            out_dm = OutDm,
            load_in = load_in,
            fill = fill,
            contract = contract,
            store = store,
            gelu = gelu,
            prefetch = prefetch,
        )
    } else {
        let mut proj_tmp: OutDm = DmTensor::new();
        let mut out0: OutDm = DmTensor::new();
        let mut in1: InDm = DmTensor::new();
        let mut out1: OutDm = DmTensor::new();
        let mut r0 = fill(device, &in0);
        load_in(device, 1, &mut in1);
        contract(device, &r0, &mut proj_tmp);
        let r1 = fill(device, &in1);
        load_in(device, 2, &mut in0);
        drop(r0);
        gelu(device, &proj_tmp, &mut out0);
        store(device, &out0, &mut out_p, 0);

        contract(device, &r1, &mut proj_tmp);
        r0 = fill(device, &in0);
        load_in(device, 3, &mut in1);
        drop(r1);
        gelu(device, &proj_tmp, &mut out1);
        store(device, &out1, &mut out_p, 1);

        contract(device, &r0, &mut proj_tmp);
        let r3 = fill(device, &in1);
        let next = prefetch(device);
        drop(r0);
        gelu(device, &proj_tmp, &mut out0);
        store(device, &out0, &mut out_p, 2);

        contract(device, &r3, &mut proj_tmp);
        drop(r3);
        gelu(device, &proj_tmp, &mut out1);
        store(device, &out1, &mut out_p, 3);
        next
    };
    drop(slab);
    (unsafe { out_p.reshape() }, next)
}

/// 4b) `fc2 + res` for `W=2, 4, 8`: `WinPair2`, 128-way reduce, unrolled `Pairs == 4`.
pub(super) fn run_fc2_res_pairs<W: WindowSpan, Pairs: AxisName, N>(
    device: &mut Device,
    slab: Fc22WeightDm,
    bias_dm: &Fc22BiasLayersDm,
    layer_idx: usize,
    input: &Ffn32<W>,
    residual: &Hidden32<W>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Hidden32<W>, N) {
    type Fc2Cl = m![Width / 512];
    type Fc2Kept = m![WinPair2, Width % 512 / 64, WinKeys / 8];
    type ResVrf =
        VrfTensor<f32, Chip, Fc2Cl, Fc2Kept, m![Width % 64 / 32, WinKeys % 8, Width % 32]>;

    let offsets =
        load_kept_bias_layer_blk::<Width, Fc2Cl, Fc2Kept, 64, 32>(device, bias_dm, layer_idx);
    pipe_gemm_setup!(
        group = Pairs, in_ax = Intermediate, out_ax = Width, ns = 512, ks = 32, nr = 64,
        cl = Fc2Cl, sl = m![WinPair2, Intermediate / 32], kept = Fc2Kept,
        folded = m![Width % 512 / 64, Width % 64 / 8, WinKeys / 8, Width % 8],
        in_dm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Intermediate % 32]>,
        out_dm = DmTensor<bf16, Chip, Cl, Kept, m![Width % 64 / 32, WinKeys % 8, Width % 32]>,
        in_hbm = m![Pairs, WinPair2, Intermediate / 32, WinKeys, Intermediate % 32],
        in_tile = m![Pairs = 1 # Pairs, WinPair2, Intermediate / 32, WinKeys, Intermediate % 32],
        out_hbm = m![Pairs, WinPair2, Width / 64, Width % 64 / 32, WinKeys, Width % 32],
        out_tile = m![Pairs = 1 #{!} Pairs, WinPair2, Width / 64, Width % 64 / 32, WinKeys, Width % 32],
        input = input, slab = slab, bias = &offsets,
        ids = (InDm, PairReg, ResDm, out_p, load_in, fill, contract, store),
    );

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
    let load_res = |device: &mut Device, p: usize, dst: &mut ResDm| {
        res_p
            .tile::<m![Pairs], 1, m![Pairs = 1 # Pairs, WinPair2, Width / 64, Width % 64 / 32, WinKeys, Width % 32]>(p)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };
    let load_res_vrf = |device: &mut Device, res_dm: &ResDm| -> ResVrf {
        fetch_vrf_f32!(
            device,
            res_dm.view(),
            fetch = m![Width % 64 / 32, WinKeys % 8, Width % 32 / 16],
            collect = m![Width % 64 / 32, WinKeys % 8, Width % 32 / 8],
            ax = Width,
        )
    };
    let add_res_main = |device: &mut Device, proj_dm: &ResDm, res_vrf: &ResVrf, dst: &mut ResDm| {
        add_vrf_bf16!(
            device,
            proj_dm.view(),
            res_vrf,
            dst.view_mut(),
            fetch = m![Width % 64 / 32, WinKeys % 8, Width % 32 / 16],
            collect = m![Width % 64 / 32, WinKeys % 8, Width % 32 / 8],
            ax = Width,
        );
    };

    let mut in0: InDm = DmTensor::new();
    let mut res0: ResDm = DmTensor::new();
    let mut proj_tmp: ResDm = DmTensor::new();
    let mut out0: ResDm = DmTensor::new();
    load_in(device, 0, &mut in0);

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

        fc2_pair_step!(
            device,
            r0,
            res0,
            proj_tmp,
            out0,
            out_p,
            0,
            contract,
            load_res_vrf,
            add_res_main,
            store,
            next_fill = (r1, fill, in1),
        );
        fc2_pair_step!(
            device,
            r1,
            res1,
            proj_tmp,
            out1,
            out_p,
            1,
            contract,
            load_res_vrf,
            add_res_main,
            store,
        );
        next
    } else {
        let mut in1: InDm = DmTensor::new();
        let mut res1: ResDm = DmTensor::new();
        let mut out1: ResDm = DmTensor::new();

        let r0 = fill(device, &in0);
        load_res(device, 0, &mut res0);
        load_in(device, 1, &mut in1);
        load_res(device, 1, &mut res1);

        fc2_pair_step!(
            device,
            r0,
            res0,
            proj_tmp,
            out0,
            out_p,
            0,
            contract,
            load_res_vrf,
            add_res_main,
            store,
            next_fill = (r1, fill, in1),
            next_load_in = (load_in, 2, in0),
            next_load_res = (load_res, 2, res0),
        );
        fc2_pair_step!(
            device,
            r1,
            res1,
            proj_tmp,
            out1,
            out_p,
            1,
            contract,
            load_res_vrf,
            add_res_main,
            store,
            next_fill = (r2, fill, in0),
            next_load_in = (load_in, 3, in1),
            next_load_res = (load_res, 3, res1),
        );

        let next = prefetch(device);

        fc2_pair_step!(
            device,
            r2,
            res0,
            proj_tmp,
            out0,
            out_p,
            2,
            contract,
            load_res_vrf,
            add_res_main,
            store,
            next_fill = (r3, fill, in1),
        );
        fc2_pair_step!(
            device,
            r3,
            res1,
            proj_tmp,
            out1,
            out_p,
            3,
            contract,
            load_res_vrf,
            add_res_main,
            store,
        );
        next
    };
    drop(slab);
    (unsafe { out_p.reshape() }, next)
}
