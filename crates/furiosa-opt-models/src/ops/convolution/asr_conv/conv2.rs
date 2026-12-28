//! Stage 2 of the 8-PE fused ASR audio frontend: 4-time-parallel (`T4 x O2 x K32`) `conv2d2`
//! with `Row64` systolic tiles, `Gelu2x`, and flattened `CG8 * 7` pipeline.

use furiosa_opt_std::prelude::*;

use super::{
    C2Cl, C2HalfBiasVrf, C2HalfFolded, C2HalfKept, C2HalfReg, C2Sl, C2WeightDm, CG8, Chunk4,
    Chunk8, ChunkGroups8, ConvCh, ConvIn, FlatIn, Freq32, Freq64, FreqPair, PackedConv2dT4, Pair2,
    Pairs32, Row64, T40, T64, Tap9, TimeTap, commit_gelu2x_bf16, contract_tail, fill_packet_trf,
};
use crate::tensor::parallel::Chip;

macro_rules! conv2d2_pair_step {
    (
        $device:expr,
        $k0:expr,
        $k1:expr,
        $r_next0:expr,
        $pair0:expr,
        $third0:expr,
        $pair1:expr,
        $third1:expr,
        $col0:expr,
        $col1:expr,
        $out0:expr,
        $out1:expr,
        $out_hbm:expr,
        $contract_gelu:expr,
        $fill_trf_half:expr,
        $build_col:expr,
        $store_half:expr,
        $load_tile:expr,
        guarded = $guarded:tt,
        n_tiles = $n_tiles:expr $(,)?
    ) => {{
        $contract_gelu($device, &$r_next0, &mut $out0);
        drop($r_next0);
        let r_k0_h1 = $fill_trf_half($device, &$col0, 1);
        $build_col($device, &$pair1, &$third1, &mut $col1);
        $store_half($device, &$out0, &mut $out_hbm, $k0, 0);
        conv2d2_pair_step!(@maybe_guard $guarded, $k0 + 2 < $n_tiles, {
            $load_tile($device, $k0 + 2, &mut $pair0, &mut $third0);
        });

        $contract_gelu($device, &r_k0_h1, &mut $out1);
        drop(r_k0_h1);
        let r_k1_h0 = $fill_trf_half($device, &$col1, 0);
        $store_half($device, &$out1, &mut $out_hbm, $k0, 1);

        $contract_gelu($device, &r_k1_h0, &mut $out0);
        drop(r_k1_h0);
        let r_k1_h1 = $fill_trf_half($device, &$col1, 1);
        conv2d2_pair_step!(@maybe_guard $guarded, $k1 + 1 < $n_tiles, {
            $build_col($device, &$pair0, &$third0, &mut $col0);
        });
        $store_half($device, &$out0, &mut $out_hbm, $k1, 0);
        conv2d2_pair_step!(@maybe_guard $guarded, $k1 + 2 < $n_tiles, {
            $load_tile($device, $k1 + 2, &mut $pair1, &mut $third1);
        });

        $contract_gelu($device, &r_k1_h1, &mut $out1);
        drop(r_k1_h1);
        $r_next0 = $fill_trf_half($device, &$col0, 0);
        $store_half($device, &$out1, &mut $out_hbm, $k1, 1);
    }};
    (@maybe_guard true, $cond:expr, $body:block) => {
        if $cond $body
    };
    (@maybe_guard false, $_cond:expr, $body:block) => {
        $body
    };
}

type Conv2Out<C> = HbmTensor<
    bf16,
    Chip,
    m![{ CG8<C> }, ConvCh / 64, ConvCh % 64 / 16, T40, Chunk8 / 4, Chunk4, Freq32, ConvCh % 16],
>;

macro_rules! tile_c2_out {
    ($out_hbm:expr, $cg:expr, $t_len:literal, $t_pos:expr) => {
        $out_hbm
            .view_mut()
            .tile::<CG8<C>, 1, m![
                { CG8<C> } = 1 #{!} ({ CG8<C> }),
                ConvCh / 64, ConvCh % 64 / 16, T40, Chunk8 / 4, Chunk4, Freq32, ConvCh % 16
            ]>($cg)
            .tile::<m![T40], $t_len, m![
                { CG8<C> } = 1 #{!} ({ CG8<C> }),
                ConvCh / 64, ConvCh % 64 / 16, T40 = $t_len #{!} 40, Chunk8 / 4, Chunk4, Freq32, ConvCh % 16
            ]>($t_pos)
    };
}

/// Stage 2: 4-time-parallel (`T4 x O2 x K32`) `conv2d2` with `Row64`, `VeOrder::InterFirst` bias,
/// `build_col` overlapped with `fill_trf_half`, and flattened `CG8 * 7` pipeline.
pub fn run_conv2d2_v6<C: AxisName, N>(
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
    let mut out_hbm: Conv2Out<C> = HbmTensor::new();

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
        load_conv_t4_tile!(
            device,
            in_view,
            k,
            p,
            t,
            tiles_per_cg = 7,
            pairs_ax = Pairs32,
            pairs_total = 32,
            freq_ax = Freq32,
        );
    };
    let build_col =
        |device: &mut Device, pair_raw: &PairDm, third_raw: &ThirdDm, col_dm: &mut ColDm| {
            build_conv_t4_col!(
                device,
                pair_raw,
                third_raw,
                col_dm,
                sl = C2Sl,
                freq_ax = Freq32,
                freq_total = 32,
                freq_m1 = 31,
            );
        };
    let fill_trf_half = |device: &mut Device, col_dm: &ColDm, half: usize| -> C2HalfReg {
        let col_2h: DmTensorView<'_, bf16, Chip, C2Cl, C2Sl, m![Pair2, Row64, FlatIn % 144]> =
            unsafe { col_dm.view().reshape() };
        fill_packet_trf!(
            device,
            col_2h.tile::<m![Pair2], 1, m![Pair2 = 1 # 2, Row64, FlatIn % 144]>(half),
            Row64,
            FlatIn,
            144
        )
    };
    let contract_gelu = |device: &mut Device, reg: &C2HalfReg, out_dm: &mut OutHalfDm| {
        let mut proj_dm: OutHalfDm = DmTensor::new();
        contract_tail!(
            device,
            &slab,
            reg,
            proj_dm.view_mut(),
            in_ax = FlatIn,
            out_ax = ConvCh,
            row = Row64,
            ns = 256,
            ks = 144,
            nr = 64,
            folded = C2HalfFolded,
            kept = C2HalfKept,
            bias = &offsets,
        );
        commit_gelu2x_bf16!(
            device,
            proj_dm.view(),
            out_dm.view_mut(),
            fetch = m![ConvCh % 64 / 16, Row64 % 8],
            collect = m![ConvCh % 64 / 16, Row64 % 8, ConvCh % 16 / 8],
            narrow = m![ConvCh % 64 / 16, Row64 % 8, ConvCh % 16 / 4],
            ax = ConvCh,
        );
    };
    let store_half = |device: &mut Device,
                      out_dm: &OutHalfDm,
                      out_hbm: &mut Conv2Out<C>,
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
            tile_c2_out!(out_hbm, cg, 4, 1 + ti * 4).tile::<m![Chunk4], 2, m![
                { CG8<C> } = 1 #{!} ({ CG8<C> }),
                ConvCh / 64, ConvCh % 64 / 16, T40 = 4 #{!} 40, Chunk8 / 4,
                Chunk4 = 2 #{!} 4, Freq32, ConvCh % 16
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
            conv2d2_pair_step!(
                device,
                k0,
                k1,
                r_next0,
                pair0,
                third0,
                pair1,
                third1,
                col0,
                col1,
                out0,
                out1,
                out_hbm,
                contract_gelu,
                fill_trf_half,
                build_col,
                store_half,
                load_tile,
                guarded = true,
                n_tiles = n_tiles,
            );
        }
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
            conv2d2_pair_step!(
                device,
                k0,
                k1,
                r_next0,
                pair0,
                third0,
                pair1,
                third1,
                col0,
                col1,
                out0,
                out1,
                out_hbm,
                contract_gelu,
                fill_trf_half,
                build_col,
                store_half,
                load_tile,
                guarded = false,
                n_tiles = n_tiles,
            );
        }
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
        z_zero
            .view()
            .to_hbm_view(&mut device.tdma, tile_c2_out!(out_hbm, cg, 1, 0));
        z_zero
            .view()
            .to_hbm_view(&mut device.tdma, tile_c2_out!(out_hbm, cg, 1, 26));
    }

    // SAFETY: `(ConvCh/64)*(ConvCh%64/16) == ConvCh/16`.
    (unsafe { out_hbm.reshape() }, next)
}
