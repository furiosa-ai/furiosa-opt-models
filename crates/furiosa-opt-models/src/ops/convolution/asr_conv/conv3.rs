//! Stage 3 of the 8-PE fused ASR audio frontend: 4-time-parallel (`T4 x O2 x K32`) `conv2d3`
//! with double-buffered `18 KB` TRF, fused `Gelu2x`, and flattened `CG8 * 4` pipeline.

use furiosa_opt_std::prelude::*;

use super::{
    C2Cl, C3BiasVrf, C3Folded, C3Kept, C3Reg, C3Sl, C3WeightDm, CG8, Chunk4, Chunk8, ChunkGroups8,
    ConvCh, ConvIn, Flat, FlatIn, Freq16, Freq32, FreqPair, PackedConv2dT4, Pairs20, Row64, T16,
    T40, Tap9, TimeTap, commit_gelu2x_bf16, contract_tail, fill_packet_trf,
};
use crate::tensor::parallel::Chip;

/// Stage 3: 4-time-parallel (`T4 x O2 x K32`) `conv2d3` with double-buffered `18 KB` TRF,
/// fused `Gelu2x`, `device.sub`-overlapped `build_col` + `fill_trf`, and `CG8 * 4` pipeline.
pub fn run_conv2d3_v6<C: AxisName, N>(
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
        load_conv_t4_tile!(
            device,
            in_view,
            k,
            p,
            t,
            tiles_per_cg = 4,
            pairs_ax = Pairs20,
            pairs_total = 20,
            freq_ax = Freq16,
        );
    };
    let build_col =
        |device: &mut Device, pair_raw: &PairDm, third_raw: &ThirdDm, col_dm: &mut ColDm| {
            build_conv_t4_col!(
                device,
                pair_raw,
                third_raw,
                col_dm,
                sl = C3Sl,
                freq_ax = Freq16,
                freq_total = 16,
                freq_m1 = 15,
            );
        };
    let fill_trf = |device: &mut Device, col_dm: &ColDm| -> C3Reg {
        let col_flat: DmTensorView<'_, bf16, Chip, C2Cl, C3Sl, m![Row64, FlatIn % 144]> =
            unsafe { col_dm.view().reshape() };
        fill_packet_trf!(device, col_flat, Row64, FlatIn, 144)
    };
    let contract_gelu = |device: &mut Device, reg: &C3Reg, out_dm: &mut OutDm| {
        let mut proj_dm: OutDm = DmTensor::new();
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
            folded = C3Folded,
            kept = C3Kept,
            bias = &offsets,
        );
        commit_gelu2x_bf16!(
            device,
            proj_dm.view(),
            out_dm.view_mut(),
            fetch = m![Row64 % 8, ConvCh % 64 / 16],
            collect = m![Row64 % 8, ConvCh % 64 / 8],
            narrow = m![Row64 % 8, ConvCh % 64 / 4],
            ax = ConvCh,
        );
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
