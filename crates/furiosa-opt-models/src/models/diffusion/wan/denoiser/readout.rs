//! Readout from the denoiser's chip-local hidden rows to compact velocity patches.

use super::attention::Rows;
use super::residual::modulation::{FeaturePart, Table};
use super::residual::normalization;
use super::stages::load_projection;
use super::{CHANNELS, Chips, Hidden, PATCH};
use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::{Biased, rows::Projection};
use crate::ops::normalization::adaptive::rows::Lines;
use furiosa_opt_std::prelude::*;

axes![HeadTerms = 2, FeatureChunk = 160];

const PATCH_VALUES: usize = CHANNELS * PATCH[0] * PATCH[1] * PATCH[2];

/// The velocity values of a single video patch in Wan's latent space.
#[derive(Clone, Debug)]
pub struct PatchValues;

impl AxisName for PatchValues {
    const NAME: Ident = Ident::new("PatchValues");
    const SIZE: usize = PATCH_VALUES;
}

#[derive(Clone, Debug)]
struct OutputPitch;

impl AxisName for OutputPitch {
    const NAME: Ident = Ident::new("OutputPitch");
    const SIZE: usize = 2 * PatchValues::SIZE;
}

/// One compact velocity patch per token, in patch frame, height, width, channel order.
pub type HeadRows<R> = HbmTensor<bf16, Chips, m![R, PatchValues]>;

/// The transformer's learned `scale_shift_table` and biased `proj_out`.
/// The final LayerNorm has no learned affine parameters.
#[derive(DeviceSend, Load)]
pub struct OutputHead {
    scale_shift_table: Table<HeadTerms>,
    proj_out: HeadProjection,
}

#[derive(DeviceSend, Load)]
#[load(tree)]
struct HeadProjection(Biased<Hidden, OutputPitch, Chips>);

impl Load<&Checkpoint> for HeadProjection {
    fn load(context: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        load_projection(context, source, PATCH_VALUES, |cx| {
            let mut values = cx.floats(source, &[PATCH_VALUES, Hidden::SIZE])?;
            values.resize(OutputPitch::SIZE * Hidden::SIZE, 0.0);
            let host = HostTensor::<bf16, m![OutputPitch, Hidden]>::from_vec(
                values.into_iter().map(bf16::from_f32),
            );
            HbmTensor::load(cx, host)
        })
        .map(Self)
    }
}

type Feature = HbmTensor<f32, Chips, m![Hidden]>;

impl<R: AxisName> Op<(HbmTensorView<'_, bf16, Chips, m![Hidden]>, &Rows<R>)> for OutputHead {
    type Output = HeadRows<R>;

    fn forward(
        &self,
        device: &mut Device,
        (time, hidden): (HbmTensorView<'_, bf16, Chips, m![Hidden]>, &Rows<R>),
    ) -> Self::Output {
        let embedding: FeaturePart<bf16> = time.to_dm(&mut device.tdma);
        self.predict(device, &embedding, hidden)
    }
}

impl OutputHead {
    fn predict<R: AxisName>(
        &self,
        device: &mut Device,
        embedding: &FeaturePart<bf16>,
        hidden: &Rows<R>,
    ) -> HeadRows<R> {
        let normalized = self.normalize(device, embedding, hidden);
        let affine = &self.proj_out.0;
        let projection =
            Projection::<Hidden, OutputPitch, R, Chips, _>::new(&affine.weight, &affine.bias);
        projection.compact(device, &normalized)
    }

    fn normalize<R: AxisName>(
        &self,
        device: &mut Device,
        embedding: &FeaturePart<bf16>,
        hidden: &Rows<R>,
    ) -> Rows<R> {
        let shift: Feature = self
            .scale_shift_table
            .sum(device, 0, embedding)
            .to_hbm(&mut device.tdma);
        let scale: Feature = self
            .scale_shift_table
            .sum(device, 1, embedding)
            .to_hbm(&mut device.tdma);
        modulate(device, hidden, &shift, &scale)
    }
}

type Strip = Lines<FeatureChunk, 8, 32>;
type Clusters = m![{ Symbol<Strip> } / 8];
type Slices = m![{ Symbol<Strip> } % 8, Hidden / FeatureChunk # 32];
type Features = m![Hidden % FeatureChunk];
type Part<D> = DmTensor<D, Chips, Clusters, Slices, Features>;

/// Affine-free LayerNorm followed by FP32 timestep modulation, with a single
/// BF16 rounding at the head projection's input.
fn modulate<R: AxisName>(
    device: &mut Device,
    input: &Rows<R>,
    shift: &Feature,
    scale: &Feature,
) -> Rows<R> {
    let strips = const {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(Strip::SIZE));
        R::SIZE / Strip::SIZE
    };
    let strip = Strip::new();
    let shift: Part<f32> = shift.view().to_dm(&mut device.tdma);
    let shift = normalization::register(device, &shift);
    let scale: Part<f32> = scale.view().to_dm(&mut device.tdma);
    let gain = normalization::gain(device, &scale);
    let mut input_tile: Part<bf16> = DmTensor::new();
    let mut output_tile: Part<bf16> = DmTensor::new();
    let mut output = HbmTensor::new();
    for at in 0..strips {
        strip.forward(device, (input, at, &mut input_tile));
        normalization::apply(device, &input_tile, &shift, &gain, &mut output_tile);
        strip.forward(device, (&output_tile, &mut output, at));
    }
    output
}
