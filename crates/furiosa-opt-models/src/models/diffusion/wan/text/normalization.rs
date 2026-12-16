//! Post-RMS BF16 gain and the prompt's exact zero-padding boundary.

use super::{
    Chips, Cluster, Hidden, MaskPacket, OutputMask, PromptRows, Read, Rows, Slices, Tile, Tiles,
    Write,
};
use crate::tensor::scalar::register;
use furiosa_opt_std::prelude::*;

type Registers<R> = VrfTensor<f32, Chips, Cluster<R>, Slices<R>, m![Hidden % 128]>;
type Lanes = m![Hidden % 8];
type Packets = m![Hidden % 128 / 8];

/// Apply the learned gain after the unit normalization's BF16 rounding. Keep the gain in
/// registers and stream the rows through it, without making a row-sized image of the gain.
pub(super) fn apply_gain<R: AxisName>(
    device: &mut Device,
    normalized: &Rows<R, Hidden>,
    weight: &HbmTensor<bf16, Chips, m![Hidden]>,
) -> Rows<R, Hidden> {
    const { assert!(R::SIZE.is_multiple_of(16) && Hidden::SIZE == 4096) };
    let weight: Tile<R> = weight.to_dm(&mut device.tdma);
    let gain: Registers<R> = device
        .sub
        .begin(weight.view())
        .fetch::<m![Hidden % 128 / 16], m![Hidden % 16]>()
        .fetch_cast::<f32>()
        .collect::<Packets, Lanes>()
        .to_vrf();
    let mut output = Rows::<R, Hidden>::new();
    for at in 0..R::SIZE / 16 {
        let tile: Tile<R> = normalized
            .view()
            .tile::<Tiles<R>, 1, Read<R>>(at)
            .to_dm(&mut device.tdma);
        let scaled: Tile<R> = device
            .main
            .begin(tile.view())
            .fetch::<m![Hidden % 128 / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<Packets, Lanes>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Hidden % 128 / 4], m![Hidden % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
            .vector_widen_concat::<Packets, Lanes>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<Lanes>()
            .commit();
        scaled.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<Tiles<R>, 1, Write<R>>(at),
        );
    }
    output
}

/// Clear padded outputs with a bit mask so even a negative or nonfinite input yields +0.
pub(super) fn clear_padding(
    device: &mut Device,
    rows: &mut Rows<PromptRows, Hidden>,
    keep: &OutputMask,
) {
    type R = PromptRows;
    type MaskTile = DmTensor<f32, Chips, Cluster<R>, Slices<R>, m![MaskPacket]>;
    const { assert!(R::SIZE.is_multiple_of(16)) };
    for at in 0..R::SIZE / 16 {
        let mask: MaskTile = keep
            .view()
            .tile::<Tiles<R>, 1, Read<R, MaskPacket>>(at)
            .to_dm(&mut device.tdma);
        // SAFETY: a row's mask packet contains eight copies of the same bits.
        let mask = unsafe { mask.reshape::<Chips, Cluster<R>, Slices<R>, m![1 # 8]>() };
        let mask = register(device, &mask);
        let tile: Tile<R> = rows
            .view()
            .tile::<Tiles<R>, 1, Read<R>>(at)
            .to_dm(&mut device.tdma);
        let kept: Tile<R> = device
            .main
            .begin(tile.view())
            .fetch::<m![Hidden % 128 / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<Packets, Lanes>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpF32::BitAnd, &mask)
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<Lanes>()
            .commit();
        kept.view().to_hbm_view(
            &mut device.tdma,
            rows.view_mut().tile::<Tiles<R>, 1, Write<R>>(at),
        );
    }
}
