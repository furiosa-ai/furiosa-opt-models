//! The denoiser's single checkpoint-named owner, with separately callable execution stages.
//!
//! Condition projection and the two-layer refiner run once per request. Media/timestep
//! projections, the 50 joint blocks and final heads run each denoising step. Mutable request
//! metadata, refined text and scratch remain outside this tree. The parent pipeline supplies
//! the transformer's physical checkpoint prefix; this owner consumes its whole weight subtree.

use super::{
    embeddings::{self, Chips, Condition as Encoded, Latent, Patch, Width},
    joint, request, transformer,
};
use crate::Module;
use crate::modules::{attention, language::Pooler};
use crate::ops::{
    attention::flash,
    index::{
        gather::{Gather, RowStorage},
        packed::{Join, RowInputs, RowPlan, Span, Timestep, Trim},
    },
};
use crate::tensor::live::Rows;
use crate::tensor::memory::{Dram, Transfer};
use furiosa_opt_std::prelude::*;

pub use spans::WithSpans;

mod spans;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
/// The default four-chip weight tree, retaining each joint block as its own parameter owner.
pub type Denoiser<X = Dram> = Model<
    Embeddings<X>,
    transformer::Refiner<embeddings::Width, transformer::Attended, transformer::Expanded, X>,
    [Block<X>; DEPTH],
    Heads<X>,
>;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
/// The same checkpoint-owned projections, also lent to a separately launched embedding stage.
pub type Embeddings<X = Dram> = embeddings::Embeddings<
    embeddings::Text<embeddings::Condition, embeddings::Width, embeddings::Chips, X>,
    embeddings::Input<embeddings::Patch, embeddings::Width, embeddings::Chips, X>,
    embeddings::Input<embeddings::Latent, embeddings::Width, embeddings::Chips, X>,
    embeddings::Timesteps<embeddings::Width, embeddings::Time, embeddings::Chips, X>,
>;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
/// One ordinary adaptive block; host sequencing borrows each layer from the retained stack.
pub type Block<X = Dram> = WithSpans<
    transformer::Block<
        embeddings::Width,
        transformer::Attended,
        transformer::Expanded,
        embeddings::Time,
        X,
    >,
>;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
/// Final heads sharing the modulation and norm parameters from the checkpoint.
pub type Heads<X = Dram> = TiedHeads<Readout<X>>;

pub(super) type Readout<X> = PairedHead<
    embeddings::VideoHead<
        embeddings::Width,
        embeddings::Time,
        embeddings::Patch,
        embeddings::Chips,
        X,
    >,
    embeddings::AudioHead<
        embeddings::Width,
        embeddings::Time,
        embeddings::Latent,
        embeddings::Chips,
        X,
    >,
>;

/// Applies independent video and audio heads using the same condition.
#[derive(DeviceSend, Transfer)]
pub struct PairedHead<Video, Audio> {
    pub video: Video,
    pub audio: Audio,
}

impl<X, Y, E, V, A, Video, Audio> Module<(&(X, Y), &E)> for PairedHead<Video, Audio>
where
    Video: for<'a, 'b> Module<(&'a X, &'b E), Output = V>,
    Audio: for<'a, 'b> Module<(&'a Y, &'b E), Output = A>,
{
    type Output = (V, A);

    fn forward(
        &self,
        device: &mut Device,
        ((video, audio), condition): (&(X, Y), &E),
    ) -> Self::Output {
        let video = self.video.forward(&mut *device, (video, condition));
        let audio = self.audio.forward(device, (audio, condition));
        (video, audio)
    }
}

/// Loads the paired head's common weights once while preserving its execution types.
#[derive(Debug, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct TiedHeads<T>(pub T);

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
/// Owning composition of the stages; all weight names stay relative to the transformer root.
/// Callers borrow the children for separately launched embeddings, blocks and heads from this one
/// weight tree.
#[derive(Debug, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Model<Embeddings, Refiner, Blocks, Heads> {
    #[transfer(flatten)]
    pub embeddings: Embeddings,
    pub refiner: Refiner,
    pub blocks: Blocks,
    #[transfer(flatten)]
    pub heads: Heads,
}

/// Unit child slot of one Live adaptive block; request tensors and metadata live separately.
pub type BlockState = ();

pub const DEPTH: usize = 50;

/// Joined text/audio/video hidden rows on the pipeline's four chips.
pub type Hidden<R> = HbmTensor<bf16, Chips, m![R, Width]>;
/// FP32 video patches or velocities.
pub type Video<R> = HbmTensor<f32, Chips, m![R, Patch]>;
/// FP32 audio latents or velocities.
pub type Audio<R> = HbmTensor<f32, Chips, m![R, Latent]>;
/// FP32 `[64, 8]` timesteps, with video and audio in column zero of rows zero and one.
pub type Times = HbmTensor<f32, Chips, m![{ Symbol<Rows<64>> }, 1 # 8]>;

/// Encoder row storage and checked gather offsets, including a zero-padding row.
pub type EncoderRows<'a, R> = (
    &'a RowStorage<Encoded, bf16, Chips>,
    &'a HbmTensor<i32, Chips, m![R]>,
);

impl<'i, R: AxisName> Module<EncoderRows<'i, R>>
    for embeddings::Text<Encoded, Width, Chips, &Dram>
{
    type Output = Hidden<R>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(&self, device: &mut Device, source: EncoderRows<'i, R>) -> Self::Output {
        let encoded = Gather.forward(&mut *device, source);
        self.forward(device, &encoded)
    }
}

impl<'e, const N: usize, K: AxisName>
    Module<(
        Hidden<Span<N, N>>,
        &'e flash::Visible<K, Chips>,
        &'e flash::KeyCount<K, Chips>,
    )> for transformer::RefinerLayer<Width, transformer::Attended, transformer::Expanded, &Dram>
{
    type Output = Hidden<Span<N, N>>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        (input, mask, bound): (
            Hidden<Span<N, N>>,
            &'e flash::Visible<K, Chips>,
            &'e flash::KeyCount<K, Chips>,
        ),
    ) -> Self::Output {
        let context = attention::Context {
            positions: (),
            write: (),
            read: (mask, bound),
        };
        self.forward(device, (input, &context))
    }
}

/// The two embedded timesteps retained beside the block loop.
pub type EmbeddedTime = HbmTensor<f32, Chips, m![Timestep, { Symbol<embeddings::Time> }]>;
/// Timesteps, input media and the request's conditioned text rows.
pub type StepInput<'a, T, A, V> = (&'a Times, (&'a Video<V>, &'a Audio<A>), &'a Hidden<T>);

impl<'i, 'e, R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(StepInput<'i, T, A, V>, &'e request::Inputs<R, K, T, A, V>)> for Embeddings<&Dram>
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
        let embedded = self.time.forward(&mut *device, times);
        let time = Trim.forward(&mut *device, &embedded);
        let video = self.video.forward(&mut *device, video);
        let audio = self.audio.forward(&mut *device, audio);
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

impl<'i, 'e, R: AxisName, K: AxisName, T, A, V>
    Module<(
        (Hidden<R>, &'i EmbeddedTime),
        &'e request::Inputs<R, K, T, A, V>,
    )> for Block<&Dram>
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
        self.forward(
            device,
            (
                call.prefix().interval().with(hidden),
                (time, (call.spans(), context.environment())),
            ),
        )
        .into_value()
    }
}

impl<'i, 'e, R: AxisName, K: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(
        (&'i Hidden<R>, &'i EmbeddedTime),
        &'e request::Inputs<R, K, T, A, V>,
    )> for Heads<&Dram>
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
            head: &self.0,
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
