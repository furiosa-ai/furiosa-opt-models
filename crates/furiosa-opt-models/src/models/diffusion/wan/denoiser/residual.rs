//! Wan residuals operate on the whole 256- or 512-row blocks produced by the video grid.

use super::attention::Rows as TokenRows;
use super::normalization;
use super::{Chips, Hidden};
use crate::Op;
use crate::load::Load;
use crate::ops::normalization::adaptive::blocks::{Block, Blocks, Halves, Lanes, Part};
use crate::ops::pointwise::add::{Add, Term};
use crate::specialize::diffusion::Run;
use crate::tensor::memory::{Hbm, Memory, residency::Residency};
use furiosa_opt_std::prelude::*;

/// Affine-free layer normalization with a timestep-dependent shift and scale.
#[derive(DeviceSend)]
pub(super) struct AdaptiveNorm;

/// Gate the self-attention residual and apply the learned cross-attention norm
/// to the same rounded rows in SRAM. Both results feed the next branch.
#[derive(DeviceSend, Load, Residency)]
#[residency(memory(X))]
pub(super) struct GatedNorm<X: Memory = Hbm> {
    weight: X::Tensor<bf16, Chips, m![Hidden]>,
    bias: X::Tensor<bf16, Chips, m![Hidden]>,
}

/// The two normalized branches and their output gates, in checkpoint order.
#[derive(DeviceSend)]
pub(super) struct Shifts {
    pub(super) self_norm: ShiftScale,
    pub(super) self_gate: Feature,
    pub(super) ffn_norm: ShiftScale,
    pub(super) ffn_gate: Feature,
}

/// The scale is an offset from one.
#[derive(DeviceSend)]
pub(super) struct ShiftScale {
    pub(super) shift: Feature,
    pub(super) scale: Feature,
}

type Feature = HbmTensor<bf16, Chips, m![Hidden]>;

type Tile<R> = Part<bf16, R, Hidden, Chips>;
type Terms<R> = (Tile<R>, Tile<R>);
type B<R> = Symbol<Block<R>>;
type Half<R> = Symbol<Halves<R>>;
type Rows<R> = Symbol<Lanes<R>>;
type Chunk = Symbol<Run<Hidden>>;
type Clusters<R> = m![{ B<R> } / ({ Half<R> })];
type Slices<R> = m![{ B<R> } % ({ Half<R> }) / ({ Rows<R> }), Hidden / ({ Chunk }) # 8];
type Features = m![Hidden % ({ Chunk })];
type FeatureTile<R> = DmTensor<bf16, Chips, Clusters<R>, Slices<R>, Features>;
type NormOperand<R> = VrfTensor<f32, Chips, Clusters<R>, Slices<R>, Features>;
type Packets<R> = normalization::RowPackets<m![{ B<R> } % ({ Rows<R> })], Run<Hidden>>;

impl<R: AxisName> Op<(&TokenRows<R>, &ShiftScale)> for AdaptiveNorm {
    type Output = TokenRows<R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, modulation): (&TokenRows<R>, &ShiftScale),
    ) -> Self::Output {
        let block = Block::<R>::new();
        let (shift, gain) = norm_operands::<R>(device, modulation);
        map_blocks::<R, Tile<R>>(
            device,
            tiles(),
            |device, at, tile| block.forward(device, (input, at, tile)),
            |device, _, tile, normalized| {
                normalization::apply(device, tile, &shift, &gain, normalized)
            },
        )
    }
}

impl<R: AxisName> Op<(&TokenRows<R>, &TokenRows<R>, &Feature)> for GatedNorm {
    type Output = (TokenRows<R>, TokenRows<R>);

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, gate): (&TokenRows<R>, &TokenRows<R>, &Feature),
    ) -> Self::Output {
        let block = Block::<R>::new();
        let shift = block.forward(&mut *device, self.bias.view());
        let gate: FeatureTile<R> = gate.view().to_dm(&mut device.tdma);
        let scale: FeatureTile<R> = self.weight.view().to_dm(&mut device.tdma);
        // Keep both in SRAM. Release the gate register before loading the learned gain.
        let mut hidden = HbmTensor::new();
        let output = map_blocks::<R, Terms<R>>(
            device,
            (tiles(), tiles()),
            |device, at, terms| block.forward(device, ((input, branch), at, terms)),
            |device, at, terms, normalized| {
                let mut sum: Tile<R> = DmTensor::new();
                let gate = normalization::register(device, &gate);
                block.forward(device, ((&terms.0, &terms.1), &gate, &mut sum));
                drop(gate);
                block.forward(device, (&sum, &mut hidden, at));
                let gain = normalization::register(device, &scale);
                normalization::apply(device, &sum, &shift, &gain, normalized);
            },
        );
        (hidden, output)
    }
}

/// Return the rounded cross-attention residual and its adaptive normalization.
/// Both consumers use the same BF16 sum, and the normalization reads it in DM.
pub(super) fn residual_and_norm<R: AxisName>(
    device: &mut Device,
    input: &TokenRows<R>,
    branch: &TokenRows<R>,
    modulation: &ShiftScale,
) -> (TokenRows<R>, TokenRows<R>) {
    let block = Block::<R>::new();
    let (shift, gain) = norm_operands::<R>(device, modulation);
    let mut hidden = HbmTensor::new();
    let output = map_blocks::<R, Terms<R>>(
        device,
        (tiles(), tiles()),
        |device, at, terms| block.forward(device, ((input, branch), at, terms)),
        |device, at, terms, normalized| {
            let mut sum: Tile<R> = DmTensor::new();
            Add::of::<Packets<R>, m![1], m![Hidden % 8], Term, _, _, _, _>(
                device,
                (&terms.0, &terms.1),
            )
            .commit_view(sum.view_mut());
            block.forward(device, (&sum, &mut hidden, at));
            normalization::apply(device, &sum, &shift, &gain, normalized);
        },
    );
    (hidden, output)
}

fn norm_operands<R: AxisName>(
    device: &mut Device,
    ShiftScale { shift, scale }: &ShiftScale,
) -> (NormOperand<R>, NormOperand<R>) {
    let shift = Block::<R>::new().forward(&mut *device, shift.view());
    let scale: FeatureTile<R> = scale.view().to_dm(&mut device.tdma);
    (shift, normalization::gain(device, &scale))
}

/// Compute `input + gate * branch` in FP32 and round to BF16. Each chip must hold a
/// positive multiple of 256 rows, with the same row layout for both inputs.
pub(super) fn gated_residual<R: AxisName>(
    device: &mut Device,
    input: &TokenRows<R>,
    branch: &TokenRows<R>,
    gate: &Feature,
) -> TokenRows<R> {
    let block = Block::<R>::new();
    let gate = block.forward(&mut *device, gate.view());
    map_blocks::<R, Terms<R>>(
        device,
        (tiles(), tiles()),
        |device, at, terms| block.forward(device, ((input, branch), at, terms)),
        |device, _, terms, sum| block.forward(device, ((&terms.0, &terms.1), &gate, sum)),
    )
}

fn tiles<R: AxisName>() -> (Tile<R>, Tile<R>) {
    (DmTensor::new(), DmTensor::new())
}

/// Alternate two input slots and two output slots. Refill an input after its last reader.
fn map_blocks<R: AxisName, T>(
    device: &mut Device,
    (mut first, mut second): (T, T),
    load: impl Fn(&mut Device, usize, &mut T),
    mut apply: impl FnMut(&mut Device, usize, &T, &mut Tile<R>),
) -> TokenRows<R> {
    let count = const {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(Block::<R>::SIZE));
        assert!(Run::<Hidden>::SIZE * 8 == Hidden::SIZE);
        Blocks::<R>::SIZE
    };
    let block = Block::<R>::new();
    let mut output = HbmTensor::new();
    let (mut kept, mut held) = tiles::<R>();
    load(device, 0, &mut first);
    if const { Blocks::<R>::SIZE > 1 } {
        load(device, 1, &mut second);
    }
    for pair in 0..(count - 1) / 2 {
        let at = 2 * pair;
        apply(device, at, &first, &mut kept);
        load(device, at + 2, &mut first);
        block.forward(device, (&kept, &mut output, at));
        apply(device, at + 1, &second, &mut held);
        load(device, (at + 3).min(count - 1), &mut second);
        block.forward(device, (&held, &mut output, at + 1));
    }
    let at = (count - 1) / 2 * 2;
    apply(device, at, &first, &mut kept);
    block.forward(device, (&kept, &mut output, at));
    if const { Blocks::<R>::SIZE.is_multiple_of(2) } {
        apply(device, at + 1, &second, &mut held);
        block.forward(device, (&held, &mut output, at + 1));
    }
    output
}
