//! UMT5 projection, activation and gain/zero-padding kernels used by its encoder blocks.

pub(super) mod activation {
    //! The UMT5 gate, with the BF16 intermediate rounding of the checkpoint's `gelu_new`.

    use super::super::Chips;
    use crate::Op;
    use crate::load::Load;
    use crate::ops::pointwise::Flat;
    use furiosa_opt_std::prelude::*;
    use std::marker::ConstParamTy;

    /// Multiply the rounded BF16 GELU gate by the up projection in the same SRAM tile.
    #[derive(DeviceSend, Load)]
    pub(in crate::models::diffusion::wan::text) struct GatedGelu;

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
                let scaled =
                    apply::<S, { Step::Scale }>(&mut *device, &sum, &original, 0.797_884_6);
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
}

pub(super) mod normalization {
    //! Post-RMS BF16 gain and the prompt's exact zero-padding boundary.

    use super::super::{
        Chips, Cluster, Hidden, MaskPacket, OutputMask, PromptRows, Read, Rows, Slices, Tile,
        Tiles, Write,
    };
    use crate::tensor::scalar::register;
    use furiosa_opt_std::prelude::*;

    type Registers<R> = VrfTensor<f32, Chips, Cluster<R>, Slices<R>, m![Hidden % 128]>;
    type Lanes = m![Hidden % 8];
    type Packets = m![Hidden % 128 / 8];

    /// Apply the learned gain after the unit normalization's BF16 rounding. Keep the gain in
    /// registers and stream the rows through it, without making a row-sized image of the gain.
    pub(in crate::models::diffusion::wan::text) fn apply_gain<R: AxisName>(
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
    pub(in crate::models::diffusion::wan::text) fn clear_padding(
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
}

pub(super) mod projection {
    //! Checkpoint column and row sharding for the text tower's four-chip projections.

    use super::super::{Chips, Hidden, Part, Read, Rows, Tile, Tiles, Write};
    use crate::Op;
    use crate::load::Load;
    use crate::ops::collective::AllReduce;
    use crate::ops::linear::rows::grouped::{Output, Packed};
    use crate::ops::linear::{Linear, LiveProjection};
    use crate::ops::pointwise::cast::convert;
    use crate::tensor::form::{grouped::Grouped, sharded::Sharded};
    use crate::tensor::parallel::Parallel;
    use furiosa_opt_std::prelude::*;

    /// Each chip computes its share of the output channels with a grouped linear layer.
    #[derive(DeviceSend, Load)]
    pub(in crate::models::diffusion::wan::text) struct Column<O: AxisName> {
        #[load(rename = "weight")]
        projection: Sharded<Hidden, Part<O, 4>, Hidden, O, Chips, GroupedLinear<Part<O, 4>>>,
    }

    type GroupedLinear<O> = Linear<Hidden, O, Chips, Grouped<Hidden, O, Chips>>;

    impl<O: AxisName, R: AxisName> Op<&Rows<R, Hidden>> for Column<O> {
        type Output = Rows<R, Part<O, 4>>;

        fn forward(&self, device: &mut Device, input: &Rows<R, Hidden>) -> Self::Output {
            self.projection.local().forward(device, input)
        }
    }

    /// Each chip holds the coefficients for its share of the input channels.
    #[derive(DeviceSend, Load)]
    pub(in crate::models::diffusion::wan::text) struct Row<I: AxisName> {
        weight: Sharded<Part<I, 4>, Hidden, I, Hidden, Chips, Grouped<Part<I, 4>, Hidden, Chips>>,
    }

    /// Sum the FP32 partials of a row-parallel projection before rounding to BF16.
    impl<I: AxisName, R: AxisName> Op<&Rows<R, Part<I, 4>>> for Row<I> {
        type Output = Rows<R, Hidden>;

        fn forward(&self, device: &mut Device, input: &Rows<R, Part<I, 4>>) -> Self::Output {
            let weight = Packed(self.weight.local().tensor());
            let mut partial = Rows::<R, Hidden, f32>::new();
            LiveProjection::<Part<I, 4>, Hidden, R, Chips, (), f32, _>::new(&weight, &())
                .forward(&mut *device, (input, &mut Output(&mut partial)));
            let sum = AllReduce::<Parallel<4>>::default().forward(&mut *device, partial);
            round(device, &sum)
        }
    }

    fn round<R: AxisName>(device: &mut Device, input: &Rows<R, Hidden, f32>) -> Rows<R, Hidden> {
        const { assert!(R::SIZE.is_multiple_of(16) && Hidden::SIZE == 4096) };
        let mut output = Rows::<R, Hidden>::new();
        for tile in 0..R::SIZE / 16 {
            let source: Tile<R, Hidden, f32> = input
                .view()
                .tile::<Tiles<R>, 1, Read<R>>(tile)
                .to_dm(&mut device.tdma);
            let rounded = convert::<_, bf16, _, _, _, _>(device, source);
            rounded.view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<Tiles<R>, 1, Write<R>>(tile),
            );
        }
        output
    }
}
