//! Multi-group pipelined projector (`linear_1`, `linear_2`) and `conv_out` GEMMs.

use furiosa_opt_std::prelude::*;

use super::gemm_single::{PackedLinear, load_kept_bias};
use super::span::WindowSpan;
use super::types::{
    ConvOut2WeightDm, Flat, Hidden32, Linear14WeightDm, Linear24WeightDm, Proj32, Projected, Text,
    Width, WinKeys, WinPair2, WinQuad4,
};
use crate::ops::convolution::asr_conv::{commit_gelu2x_bf16, contract_tail, fill_packet_trf};
use crate::tensor::parallel::Chip;

/// 5c) `linear_1 + Gelu2x` for `W=4, 8`: `WinQuad4`, 1 pass (`W=4`) or 2 passes (`W=8`).
pub(super) fn run_linear1_gelu_quads<W: WindowSpan, Quads: AxisName, N>(
    device: &mut Device,
    proj: &PackedLinear<Width, Projected, 256, 32>,
    slab: Linear14WeightDm,
    input: &Hidden32<W>,
    prefetch: impl FnOnce(&mut Device) -> N,
) -> (Proj32<W>, N) {
    type L1Cl = m![Projected / 512];
    type L1Kept = m![
        WinQuad4,
        Projected % 512 / 256,
        Projected % 256 / 128,
        WinKeys / 8
    ];
    let offsets = load_kept_bias::<Projected, L1Cl, L1Kept, 128>(device, &proj.bias);

    pipe_gemm_setup!(
        group = Quads, in_ax = Width, out_ax = Projected, ns = 256, ks = 32, nr = 128,
        cl = L1Cl, sl = m![WinQuad4, Projected % 512 / 256, Width / 32],
        kept = L1Kept,
        folded = m![Projected % 256 / 128, Projected % 128 / 8, WinKeys / 8, Projected % 8],
        in_dm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Width % 32]>,
        out_dm = DmTensor<bf16, Chip, Cl, Kept, m![Projected % 128 / 32, WinKeys % 8, Projected % 32]>,
        in_hbm = m![Quads, WinQuad4, Width / 32, WinKeys, Width % 32],
        in_tile = m![Quads = 1 # Quads, WinQuad4, Width / 32, WinKeys, Width % 32],
        out_hbm = m![Quads, WinQuad4, Projected / 128, Projected % 128 / 32, WinKeys, Projected % 32],
        out_tile = m![Quads = 1 #{!} Quads, WinQuad4, Projected / 128, Projected % 128 / 32, WinKeys, Projected % 32],
        input = input, slab = slab, bias = &offsets,
        ids = (InDm, QuadReg, OutDm, out_q, load_in, fill, contract, store),
    );
    let gelu = |device: &mut Device, proj_dm: &OutDm, dst: &mut OutDm| {
        commit_gelu2x_bf16!(
            device,
            proj_dm.view(),
            dst.view_mut(),
            fetch = m![Projected % 128 / 32, WinKeys % 8, Projected % 32 / 16],
            collect = m![Projected % 128 / 32, WinKeys % 8, Projected % 32 / 8],
            narrow = m![Projected % 128 / 32, WinKeys % 8, Projected % 32 / 4],
            ax = Projected,
        );
    };

    let mut in0: InDm = DmTensor::new();
    load_in(device, 0, &mut in0);
    let next = pipe_run_1_or_2!(
        count = Quads::SIZE,
        device = device,
        in0 = in0,
        out_hbm = out_q,
        in_dm = InDm,
        out_dm = OutDm,
        load_in = load_in,
        fill = fill,
        contract = contract,
        store = store,
        gelu = gelu,
        prefetch = prefetch,
    );
    drop(slab);
    (unsafe { out_q.reshape() }, next)
}

/// 6c) `linear_2` for `W=4, 8`: `WinQuad4`, `NR = 256` (`512 B` row bursts).
pub(super) fn run_linear2_out_quads<W: WindowSpan, Quads: AxisName>(
    device: &mut Device,
    proj: &PackedLinear<Projected, Text, 512, 32>,
    slab: Linear24WeightDm,
    input: &Proj32<W>,
) -> HbmTensor<bf16, Chip, m![{ Symbol<W::Rows> }, Text]> {
    type L2Cl = m![Text / 1024];
    type L2Kept = m![WinQuad4, Text % 1024 / 512, Text % 512 / 256, WinKeys / 8];
    let offsets = load_kept_bias::<Text, L2Cl, L2Kept, 256>(device, &proj.bias);

    pipe_gemm_setup!(
        group = Quads, in_ax = Projected, out_ax = Text, ns = 512, ks = 32, nr = 256,
        cl = L2Cl, sl = m![WinQuad4, Text % 1024 / 512, Projected / 32],
        kept = L2Kept,
        folded = m![Text % 512 / 256, Text % 256 / 8, WinKeys / 8, Text % 8],
        in_dm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Projected % 32]>,
        out_dm = DmTensor<bf16, Chip, Cl, Kept, m![WinKeys % 8, Text % 256]>,
        in_hbm = m![Quads, WinQuad4, Projected / 32, WinKeys, Projected % 32],
        in_tile = m![Quads = 1 # Quads, WinQuad4, Projected / 32, WinKeys, Projected % 32],
        out_hbm = m![Quads, WinQuad4, WinKeys, Text],
        out_tile = m![Quads = 1 #{!} Quads, WinQuad4, WinKeys, Text],
        input = input, slab = slab, bias = &offsets,
        ids = (InDm, QuadReg, OutDm, out_q, load_in, fill, contract, store),
    );

    let mut in0: InDm = DmTensor::new();
    load_in(device, 0, &mut in0);
    pipe_run_1_or_2!(
        count = Quads::SIZE,
        device = device,
        in0 = in0,
        out_hbm = out_q,
        in_dm = InDm,
        out_dm = OutDm,
        load_in = load_in,
        fill = fill,
        contract = contract,
        store = store,
    );
    drop(slab);
    unsafe { out_q.reshape() }
}

/// 7b) `conv_out` for `W=2, 4, 8`: `[W::Rows, Flat]` -> `Hidden32<W>` with `WinPair2` on slices.
pub(super) fn run_conv_out_pairs<W: WindowSpan, Pairs: AxisName>(
    device: &mut Device,
    slab: ConvOut2WeightDm,
    input: &HbmTensor<bf16, Chip, m![{ Symbol<W::Rows> }, Flat]>,
) -> Hidden32<W> {
    pipe_gemm_setup!(
        group = Pairs, in_ax = Flat, out_ax = Width, ns = 512, ks = 64, nr = 64,
        cl = m![Width / 512], sl = m![WinPair2, Flat / 64],
        kept = m![WinPair2, Width % 512 / 64, WinKeys / 8],
        folded = m![Width % 512 / 64, Width % 64 / 8, WinKeys / 8, Width % 8],
        in_dm = DmTensor<bf16, Chip, Cl, Sl, m![WinKeys, Flat % 64]>,
        out_dm = DmTensor<bf16, Chip, Cl, Kept, m![Width % 64 / 32, WinKeys % 8, Width % 32]>,
        in_hbm = m![Pairs, WinPair2, WinKeys, Flat],
        in_tile = m![Pairs = 1 # Pairs, WinPair2, WinKeys, Flat],
        out_hbm = m![Pairs, WinPair2, Width / 64, Width % 64 / 32, WinKeys, Width % 32],
        out_tile = m![Pairs = 1 #{!} Pairs, WinPair2, Width / 64, Width % 64 / 32, WinKeys, Width % 32],
        input = input, slab = slab,
        ids = (InDm, PairReg, OutDm, out_p, load_in, fill, contract, store),
    );

    let mut in0: InDm = DmTensor::new();
    load_in(device, 0, &mut in0);
    if const { Pairs::SIZE <= 2 } {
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
        );
    } else {
        let mut out0: OutDm = DmTensor::new();
        let mut in1: InDm = DmTensor::new();
        let mut out1: OutDm = DmTensor::new();
        let mut r0 = fill(device, &in0);
        load_in(device, 1, &mut in1);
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
