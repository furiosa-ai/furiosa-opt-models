//! Borrowed numerical compositions for the separately launched H3 denoising stages.

use super::super::request;
use crate::Module;
use crate::models::diffusion::minimax_h3::{
    denoiser,
    embeddings::{self, Chips, Condition as Encoded, Latent, Patch, Width},
    joint, transformer,
};
use crate::modules::{attention, language::Pooler};
use crate::ops::{
    attention::flash,
    index::{
        gather::{Gather, RowStorage},
        packed::{Join, RowInputs, RowPlan, Timestep, Trim},
    },
};
use crate::tensor::live::Rows;
use crate::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use std::fmt;

/// Joined text/audio/video hidden rows on the pipeline's four chips.
pub type Hidden<R> = HbmTensor<bf16, Chips, m![R, Width]>;
/// FP32 video patches or velocities.
pub type Video<R> = HbmTensor<f32, Chips, m![R, Patch]>;
/// FP32 audio latents or velocities.
pub type Audio<R> = HbmTensor<f32, Chips, m![R, Latent]>;
/// FP32 `[64, 8]` timesteps, with video and audio in column zero of rows zero and one.
pub type Times = HbmTensor<f32, Chips, m![{ Symbol<Rows<64>> }, 1 # 8]>;

/// Source offsets select actual encoder rows and a separately initialized zero row for padding.
/// Every gathered row is initialized before the existing condition projection reads it.
#[derive(DeviceSend)]
pub struct Condition<'a, 'w: 'a> {
    /// Borrowed text projection weights.
    pub model: &'a embeddings::Text<Encoded, Width, Chips, &'w Dram>,
}

impl fmt::Debug for Condition<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Condition").finish_non_exhaustive()
    }
}

/// Encoder row storage and checked gather offsets, including a zero-padding row.
pub type EncoderRows<'a, R> = (
    &'a RowStorage<Encoded, bf16, Chips>,
    &'a HbmTensor<i32, Chips, m![R]>,
);

impl<'i, R: AxisName> Module<EncoderRows<'i, R>> for Condition<'_, '_> {
    type Output = Hidden<R>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(&self, device: &mut Device, source: EncoderRows<'i, R>) -> Self::Output {
        let encoded = Gather.forward(&mut *device, source);
        self.model.forward(device, &encoded)
    }
}

/// An independently launched text-refiner layer with all attention heads on each chip.
#[derive(DeviceSend)]
pub struct RefinerLayer<'a, 'w: 'a> {
    /// Borrowed weights for one text-refiner layer.
    pub model: &'a transformer::RefinerLayer<
        Width,
        transformer::Attended,
        transformer::Expanded,
        &'w Dram,
    >,
}

impl fmt::Debug for RefinerLayer<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RefinerLayer").finish_non_exhaustive()
    }
}

impl<'e, const N: usize, K: AxisName>
    Module<(
        Hidden<crate::ops::index::packed::Span<N, N>>,
        (&'e flash::Visible<K, Chips>, &'e flash::KeyCount<K, Chips>),
    )> for RefinerLayer<'_, '_>
{
    type Output = Hidden<crate::ops::index::packed::Span<N, N>>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        (input, (mask, bound)): (
            Hidden<crate::ops::index::packed::Span<N, N>>,
            (&'e flash::Visible<K, Chips>, &'e flash::KeyCount<K, Chips>),
        ),
    ) -> Self::Output {
        let context = attention::Context {
            positions: (),
            write: (),
            read: (mask, bound),
        };
        self.model.forward(device, (input, &context))
    }
}

/// Final normalization of the separately launched text refiner.
#[derive(DeviceSend)]
pub struct RefinerNorm<'a, 'w: 'a> {
    /// Borrowed final normalization weights.
    pub model: &'a transformer::Norm<Width, &'w Dram>,
}

impl fmt::Debug for RefinerNorm<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RefinerNorm").finish_non_exhaustive()
    }
}

impl<'i, const N: usize> Module<&'i Hidden<crate::ops::index::packed::Span<N, N>>>
    for RefinerNorm<'_, '_>
{
    type Output = Hidden<crate::ops::index::packed::Span<N, N>>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        input: &'i Hidden<crate::ops::index::packed::Span<N, N>>,
    ) -> Self::Output {
        self.model.forward(device, input)
    }
}

/// The two embedded timesteps retained beside the block loop.
pub type EmbeddedTime = HbmTensor<f32, Chips, m![Timestep, { Symbol<embeddings::Time> }]>;
/// Timesteps, input media and the request's conditioned text rows.
pub type StepInput<'a, T, A, V> = (&'a Times, (&'a Video<V>, &'a Audio<A>), &'a Hidden<T>);

/// Project media and timesteps, then join media with the request's conditioned text.
#[derive(DeviceSend)]
pub struct Embed<'a, 'w: 'a> {
    /// Borrowed media and timestep projections.
    pub model: &'a denoiser::Embeddings<&'w Dram>,
}

impl fmt::Debug for Embed<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Embed").finish_non_exhaustive()
    }
}

impl<'i, 'e, R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(StepInput<'i, T, A, V>, &'e request::Inputs<R, K, T, A, V>)> for Embed<'_, '_>
{
    type Output = (Hidden<R>, EmbeddedTime);

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        ((times, (video, audio), text), inputs): (
            StepInput<'i, T, A, V>,
            &'e request::Inputs<R, K, T, A, V>,
        ),
    ) -> Self::Output {
        let embedded = self.model.time.forward(&mut *device, times);
        let time = Trim.forward(&mut *device, &embedded);
        let video = self.model.video.forward(&mut *device, video);
        let audio = self.model.audio.forward(&mut *device, audio);
        let hidden = JoinLiveRows(&inputs.rows).forward(device, (&(&video, &audio), text));
        (hidden, time)
    }
}

/// Read the request's row plan and pack the projections with the conditioned text.
struct JoinLiveRows<'a, R: AxisName, T: AxisName, A: AxisName, V: AxisName>(
    &'a RowInputs<R, T, A, V, Chips>,
);

impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(&(&Hidden<V>, &Hidden<A>), &Hidden<T>)> for JoinLiveRows<'_, R, T, A, V>
{
    type Output = Hidden<R>;

    fn forward(
        &self,
        device: &mut Device,
        ((video, audio), text): (&(&Hidden<V>, &Hidden<A>), &Hidden<T>),
    ) -> Self::Output {
        Join.forward(device, ((text, *audio, *video), &self.0.read()))
            .into_value()
    }
}

/// One launch per transformer block. The request owns transport; the model owns only this layer.
#[derive(DeviceSend)]
pub struct Block<'a, 'w: 'a> {
    /// Borrowed transformer block weights.
    pub model: &'a denoiser::Block<&'w Dram>,
}

impl fmt::Debug for Block<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Block").finish_non_exhaustive()
    }
}

impl<'i, 'e, R: AxisName, K: AxisName, T, A, V>
    Module<(
        (Hidden<R>, &'i EmbeddedTime),
        &'e request::Inputs<R, K, T, A, V>,
    )> for Block<'_, '_>
{
    type Output = Hidden<R>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        ((hidden, time), inputs): (
            (Hidden<R>, &'i EmbeddedTime),
            &'e request::Inputs<R, K, T, A, V>,
        ),
    ) -> Self::Output {
        let call = inputs.blocks.read();
        let context = joint::Context::new(&call, &inputs.rotation, &inputs.visible);
        self.model
            .forward(
                device,
                (
                    call.prefix().interval().with(hidden),
                    (time, (call.spans(), context.environment())),
                ),
            )
            .into_value()
    }
}

/// Split the final joint rows and project video and audio velocities.
#[derive(DeviceSend)]
pub struct Heads<'a, 'w: 'a> {
    /// Borrowed video and audio readout weights.
    pub model: &'a denoiser::Readout<&'w Dram>,
}

impl fmt::Debug for Heads<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Heads").finish_non_exhaustive()
    }
}

impl<'i, 'e, R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(
        (&'i Hidden<R>, &'i EmbeddedTime),
        &'e request::Inputs<R, K, T, A, V>,
    )> for Heads<'_, '_>
{
    type Output = (Video<V>, Audio<A>);

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        ((hidden, time), inputs): (
            (&'i Hidden<R>, &'i EmbeddedTime),
            &'e request::Inputs<R, K, T, A, V>,
        ),
    ) -> Self::Output {
        let rows = inputs.rows.read();
        Pooler {
            body: SplitMedia,
            head: self.model,
        }
        .forward(device, ((hidden, &rows), time))
    }
}

/// Recover video and audio from the corresponding slots in the H3 packing.
struct SplitMedia;

impl<R: AxisName, T: AxisName, A: AxisName, V: AxisName> Module<(&Hidden<R>, &RowPlan<R, T, A, V>)>
    for SplitMedia
{
    type Output = (Hidden<V>, Hidden<A>);

    fn forward(
        &self,
        device: &mut Device,
        (input, plan): (&Hidden<R>, &RowPlan<R, T, A, V>),
    ) -> Self::Output {
        let (mut video, mut audio) = (HbmTensor::new(), HbmTensor::new());
        plan.extract_into::<2, V, _, _>(device, input, &mut video);
        plan.extract_into::<1, A, _, _>(device, input, &mut audio);
        (video, audio)
    }
}
