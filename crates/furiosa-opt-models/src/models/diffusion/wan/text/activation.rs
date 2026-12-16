//! The UMT5 gate, with the BF16 intermediate rounding of the checkpoint's `gelu_new`.

use super::Chips;
use crate::Op;
use crate::load::Load;
use crate::ops::pointwise::Flat;
use furiosa_opt_std::prelude::*;
use std::marker::ConstParamTy;

/// Multiply the rounded BF16 GELU gate by the up projection in the same SRAM tile.
#[derive(DeviceSend, Load)]
pub(super) struct GatedGelu;

type X<S> = Symbol<Flat<S>>;
type Cluster<S> = m![{ X<S> } % 65536 / 32768];
type Slices<S> = m![{ X<S> } % 32768 / 128];
type Cells<S> = m![{ X<S> } % 128];
type Tile<S> = DmTensor<bf16, Chips, Cluster<S>, Slices<S>, Cells<S>>;
type Registers<S> = VrfTensor<f32, Chips, Cluster<S>, Slices<S>, Cells<S>>;

#[derive(Clone, Copy, ConstParamTy, PartialEq, Eq)]
enum Step {
    Multiply,
    Add,
    Scale,
    Tanh,
    Shift,
}

type Rows<S> = HbmTensor<bf16, Chips, S>;

impl<S: M + 'static> Op<(&Rows<S>, &Rows<S>)> for GatedGelu {
    type Output = Rows<S>;

    fn forward(&self, device: &mut Device, (gate, up): (&Rows<S>, &Rows<S>)) -> Self::Output {
        const { assert!(S::SIZE.is_multiple_of(65536)) };
        // SAFETY: gate and up retain their contiguous element order within each chip.
        let gate = unsafe { gate.view().reshape::<Chips, m![{ X<S> }]>() };
        let up = unsafe { up.view().reshape::<Chips, m![{ X<S> }]>() };
        type Windows<S> = m![{ X<S> } / 65536];
        type Read<S> = m![{ X<S> } / 65536 = 1 # ({ X<S> } / 65536), { X<S> } % 65536];
        type Write<S> = m![{ X<S> } / 65536 = 1 #{!} ({ X<S> } / 65536), { X<S> } % 65536];
        let mut output = HbmTensor::<bf16, Chips, m![{ X<S> }]>::new();
        for tile in 0..S::SIZE / 65536 {
            let x: Tile<S> = gate
                .tile::<Windows<S>, 1, Read<S>>(tile)
                .to_dm(&mut device.tdma);
            let up: Tile<S> = up
                .tile::<Windows<S>, 1, Read<S>>(tile)
                .to_dm(&mut device.tdma);
            let original = registers::<S>(&mut *device, &x);
            let square = apply::<S, { Step::Multiply }>(&mut *device, &x, &original, 0.0);
            let cube = apply::<S, { Step::Multiply }>(&mut *device, &square, &original, 0.0);
            let cubic = apply::<S, { Step::Scale }>(&mut *device, &cube, &original, 0.044715);
            let sum = apply::<S, { Step::Add }>(&mut *device, &cubic, &original, 0.0);
            let scaled = apply::<S, { Step::Scale }>(&mut *device, &sum, &original, 0.797_884_6);
            let tanh = apply::<S, { Step::Tanh }>(&mut *device, &scaled, &original, 0.0);
            let shifted = apply::<S, { Step::Shift }>(&mut *device, &tanh, &original, 1.0);
            let half = apply::<S, { Step::Scale }>(&mut *device, &x, &original, 0.5);
            let half = registers::<S>(&mut *device, &half);
            let activated = apply::<S, { Step::Multiply }>(&mut *device, &shifted, &half, 0.0);
            let up = registers::<S>(&mut *device, &up);
            let gated = apply::<S, { Step::Multiply }>(&mut *device, &activated, &up, 0.0);
            gated.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<Windows<S>, 1, Write<S>>(tile),
            );
        }
        // SAFETY: none of the elementwise steps change the input's physical order.
        unsafe { output.reshape() }
    }
}

fn registers<S: M + 'static>(device: &mut Device, input: &Tile<S>) -> Registers<S> {
    device
        .sub
        .begin(input.view())
        .fetch::<m![{ X<S> } % 128 / 16], m![{ X<S> } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ X<S> } % 128 / 8], m![{ X<S> } % 8]>()
        .to_vrf()
}

fn apply<S: M + 'static, const OP: Step>(
    device: &mut Device,
    input: &Tile<S>,
    other: &Registers<S>,
    scalar: f32,
) -> Tile<S> {
    let values = device
        .main
        .begin(input.view())
        .fetch::<m![{ X<S> } % 128 / 16], m![{ X<S> } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ X<S> } % 128 / 8], m![{ X<S> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ X<S> } % 128 / 4], m![{ X<S> } % 4]>();
    let values = if const { matches!(OP, Step::Multiply) } {
        values.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), other)
    } else if const { matches!(OP, Step::Add) } {
        values.vector_fp_binary(FpBinaryOp::AddF, other)
    } else if const { matches!(OP, Step::Scale) } {
        values.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scalar)
    } else if const { matches!(OP, Step::Tanh) } {
        values.vector_fp_unary(FpUnaryOp::Tanh)
    } else {
        values.vector_fp_binary(FpBinaryOp::AddF, scalar)
    };
    values
        .vector_widen_concat::<m![{ X<S> } % 128 / 8], m![{ X<S> } % 8]>()
        .vector_final()
        .cast::<bf16, m![{ X<S> } % 8 # 16]>()
        .commit_trim::<m![{ X<S> } % 8]>()
        .commit()
}
