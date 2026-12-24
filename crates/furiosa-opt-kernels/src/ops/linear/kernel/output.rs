//! Reuse reduced contraction results without HBM round trips.

use crate::ops::linear::kernel;
use furiosa_opt_std::prelude::*;

/// The gate and up projections have the same reduced DM layout. Multiply
/// their BF16 outputs with FP32 lanes and round once before the down projection.
pub(crate) fn product<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    gate: &kernel::Result<I, O, R, Chips>,
    up: &kernel::Result<I, O, R, Chips>,
) -> kernel::Result<I, O, R, Chips> {
    type Pack<I, O, R> = m![
        O / (O / ({ kernel::Passes<I, O> })),
        R, O % ({ kernel::Block<I, O> }) / 4
    ];
    let up = device
        .sub
        .begin(up.view())
        .fetch::<Pack<I, O, R>, m![O % 4]>()
        .fetch_cast::<f32>()
        .collect::<Pack<I, O, R>, m![O % 4 # 8]>()
        .to_vrf::<m![{ Pack<I, O, R> }, O % 4 # 8]>();
    device
        .main
        .begin(gate.view())
        .fetch::<Pack<I, O, R>, m![O % 4]>()
        .fetch_cast::<f32>()
        .collect::<Pack<I, O, R>, m![O % 4 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![O % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &up)
        .vector_widen_pad::<m![O % 4 # 8]>()
        .vector_final()
        .cast::<bf16, m![O % 4 # 16]>()
        .commit_trim::<m![O % 4]>()
        .commit()
}

/// Group complete runs of output columns on each cluster before writing HBM.
/// Single-row products otherwise store only four BF16 values per source slice.
pub(crate) fn write<I: AxisName, O: AxisName, R: AxisName, Chips: M, const WIDTH: usize>(
    device: &mut Device,
    values: &kernel::Result<I, O, R, Chips>,
) -> HbmTensor<bf16, Chips, m![R, O]> {
    let contiguous: DmTensor<
        bf16,
        Chips,
        kernel::Cluster<I, O>,
        m![O % (O / 2) / {WIDTH} # 256],
        m![R, O % { WIDTH }],
    > = values.to_dm(&mut device.tdma);
    contiguous.to_hbm(&mut device.tdma)
}

/// Coalesce contiguous output columns in DM before writing rows to HBM. Each chip
/// retains the original split of output features between its two clusters.
pub(crate) fn write_switched<
    I: AxisName,
    O: AxisName,
    R: AxisName,
    Chips: M,
    const WIDTH: usize,
>(
    device: &mut Device,
    values: &kernel::Result<I, O, R, Chips>,
) -> HbmTensor<bf16, Chips, m![R, O]> {
    coalesced::<I, O, R, Chips, WIDTH>(device, values).to_hbm(&mut device.tdma)
}

pub(crate) fn coalesced<I: AxisName, O: AxisName, R: AxisName, Chips: M, const WIDTH: usize>(
    device: &mut Device,
    values: &kernel::Result<I, O, R, Chips>,
) -> DmTensor<
    bf16,
    Chips,
    kernel::Cluster<I, O>,
    m![O % (O / 2) / {WIDTH},1 # (256 / (O / 2 / {WIDTH}))],
    m![R, O % { WIDTH }],
> {
    device
        .main
        .begin(values.view())
        .fetch::<m![R], m![O%({kernel::Block<I,O>})]>()
        .switch::<m![O % (O / 2) / {WIDTH},1 # (256 / (O / 2 / {WIDTH}))], m![R, O%{WIDTH}/({kernel::Block<I,O>})]>(
            SwitchConfig::CustomBroadcast { ring_size: 256 / (O::SIZE / 2 / WIDTH) },
        )
        .collect::<m![R, O % { WIDTH } / ({kernel::Block<I,O>})], m![O % ({kernel::Block<I,O>}) # 16]>()
        .commit_trim::<m![O % ({kernel::Block<I,O>})]>()
        .commit()
}
