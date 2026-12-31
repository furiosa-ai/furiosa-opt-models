//! The denoiser's single checkpoint-named owner, with separately callable execution stages.
//!
//! Condition projection and the two-layer refiner run once per request. Media/timestep
//! projections, the 50 joint blocks and final heads run each denoising step. Mutable request
//! metadata, refined text and scratch remain outside this tree. The parent pipeline supplies
//! the transformer's physical checkpoint prefix; this owner consumes its whole weight subtree.
//!
//! - The refiner replicates all heads on four chips, keeps checkpoint feature order and uses a finite
//!   text envelope. Request state supplies visibility and runtime lengths separately from its weights.
//! - The split-projection loaders retain FP32 weights as BF16 high/low images. Text and media
//!   projections round their results to BF16; timestep projections and final velocity heads return
//!   FP32 results.

use crate::Module;
use crate::functional::activation::silu;
use crate::functional::activation::swiglu::GateUp;
pub use crate::functional::attention::flash::{Head, KeyCount, Span, Visible};
use crate::functional::attention::{Flash, Strategy, flash, full, geometry};
use crate::functional::collective::ChipMap;
pub use crate::functional::embedding::gather::RowStorage;
use crate::functional::linear::kernel::Result as Projected;
use crate::functional::linear::linear;
use crate::functional::normalization::{Shift, rms_norm};
use crate::functional::shape::packed::{Modality, RowInputs, Timestep};
use crate::functional::shape::{cat, packed, reshape};
use crate::modules::activation::SwiGlu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::Add;
use crate::modules::identity::{First, Identity};
use crate::modules::indexing::Gather;
use crate::modules::linear::Linear;
use crate::modules::normalization::{RmsNorm, head};
use crate::modules::{attention, diffusion, feedforward};
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::prelude::*;
use crate::tensor::scalar::F32;
use crate::tensor::{Parameter, Weight, hbm, live};
use block::BlockWeights;
pub use schedule::split;
use schedule::split::{Sides, Stacked};
use std::borrow::Borrow;
use std::marker::PhantomData;

mod schedule;

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
/// The default four-chip weight tree. Each joint block owns its parameters once, in the layouts its
/// launches read, and lends the first block's to a step cache's probe.
pub type Denoiser<X = Dram> = Model<
    Embeddings<X>,
    Refiner<Width, Attended, Expanded, X>,
    [BlockWeights<X>; DEPTH],
    VelocityHeads<X>,
>;

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
/// The same checkpoint-owned projections, also lent to a separately launched embedding stage.
pub type Embeddings<X = Dram> = InputProjections<
    Text<Condition, Width, Chips, X>,
    Input<Patch, Width, Chips, X>,
    Input<Latent, Width, Chips, X>,
    Timesteps<Width, Time, Chips, X>,
>;

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
/// Final heads sharing the modulation and norm parameters from the checkpoint.
pub type VelocityHeads<X = Dram> = TiedHeads<Readout<X>>;

type Readout<X> =
    PairedHead<VideoHead<Width, Time, Patch, Chips, X>, AudioHead<Width, Time, Latent, Chips, X>>;

/// Loads the paired head's common weights once while preserving its execution types.
#[derive(Debug, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct TiedHeads<T>(pub T);

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
/// Owning composition of the stages; all weight names stay relative to the transformer root.
/// Callers borrow the children for separately launched embeddings, blocks and heads from this one
/// weight tree.
#[derive(Debug, DeviceSend, Transfer)]
pub struct Model<Embeddings, Refiner, Blocks, Heads> {
    #[transfer(flatten)]
    pub embeddings: Embeddings,
    pub token_refiner: Refiner,
    pub blocks: Blocks,
    #[transfer(flatten)]
    pub heads: Heads,
}

pub const DEPTH: usize = 50;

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

// # Launches

/// Joined text/audio/video hidden rows on the pipeline's four chips.
pub type Hidden<R> = HbmTensor<bf16, Chips, m![R, Width]>;
/// FP32 video patches or velocities.
pub type Video<R> = HbmTensor<f32, Chips, m![R, Patch]>;
/// FP32 audio latents or velocities.
pub type Audio<R> = HbmTensor<f32, Chips, m![R, Latent]>;
/// FP32 `[64, 8]` timesteps, with video and audio in column zero of rows zero and one.
pub type Times = HbmTensor<f32, Chips, m![{ Symbol<live::Rows<64>> }, 1 # 8]>;

/// Encoder row storage and checked gather offsets, including a zero-padding row.
pub type EncoderRows<'a, R> = (
    &'a RowStorage<Condition, bf16, Chips>,
    &'a HbmTensor<i32, Chips, m![R]>,
);

impl<'i, R: AxisName> Module<EncoderRows<'i, R>> for Text<Condition, Width, Chips, &Dram> {
    type Output = Hidden<R>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(&self, device: &mut Device, source: EncoderRows<'i, R>) -> Self::Output {
        let encoded = Gather.forward(device, source);
        self.forward(device, &encoded)
    }
}

impl<'e, const N: usize, K: AxisName>
    Module<(
        Hidden<packed::Span<N, N>>,
        &'e flash::Visible<K, Chips>,
        &'e flash::KeyCount<K, Chips>,
    )> for RefinerLayer<Width, Attended, Expanded, &Dram>
{
    type Output = Hidden<packed::Span<N, N>>;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        (input, mask, bound): (
            Hidden<packed::Span<N, N>>,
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
pub type EmbeddedTime = HbmTensor<f32, Chips, m![Timestep, { Symbol<Time> }]>;
/// Timesteps, input media and the request's conditioned text rows.
pub type StepInput<'a, T, A, V> = (&'a Times, (&'a Video<V>, &'a Audio<A>), &'a Hidden<T>);

impl<'i, 'e, R: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(StepInput<'i, T, A, V>, &'e RowInputs<R, T, A, V, Chips>)> for Embeddings<&Dram>
{
    type Output = (Hidden<R>, EmbeddedTime);

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        ((times, (video, audio), text), rows): (
            StepInput<'i, T, A, V>,
            &'e RowInputs<R, T, A, V, Chips>,
        ),
    ) -> Self::Output {
        let embedded = self.time_embedder.forward(device, times);
        let time = reshape(
            device,
            Live::all().subrange(0, Timestep::SIZE).with(&embedded),
        );
        let video = self.video_patch_proj.forward(device, video);
        let audio = self.audio_patch_proj.forward(device, audio);
        let hidden = cat(device, ((text, &audio, &video), &rows.read())).into_value();
        (hidden, time)
    }
}

impl<'i, 'e, R: AxisName, T: AxisName, A: AxisName, V: AxisName>
    Module<(
        (&'i Hidden<R>, &'i EmbeddedTime),
        &'e RowInputs<R, T, A, V, Chips>,
    )> for VelocityHeads<&Dram>
{
    type Output = (Video<V>, Audio<A>);

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(
        &self,
        device: &mut Device,
        ((hidden, time), rows): (
            (&'i Hidden<R>, &'i EmbeddedTime),
            &'e RowInputs<R, T, A, V, Chips>,
        ),
    ) -> Self::Output {
        let layout = rows.read();
        let (mut video, mut audio) = (hbm(), hbm());
        layout.extract_into::<2, V, _, _>(device, hidden, &mut video);
        layout.extract_into::<1, A, _, _>(device, hidden, &mut audio);
        let heads = &self.0;
        let video = heads.video.forward(device, (&video, time));
        let audio = heads.audio.forward(device, (&audio, time));
        (video, audio)
    }
}

// # Text refiner

/// Refiner layer stack followed by its final normalization.
#[derive(Debug, DeviceSend, Transfer)]
pub struct RefinerStack<Blocks, FinalNorm> {
    pub blocks: Blocks,
    pub final_norm: FinalNorm,
}

/// Pre-norm attention and feed-forward residuals with `norm1`/`attn`/`norm2`/`mlp` weights.
#[derive(Debug, DeviceSend, Transfer)]
pub struct RefinerBlock<Attention, FeedForward, Norm, Add> {
    pub norm1: Norm,
    pub attn: Attention,
    #[transfer(flatten)]
    pub attention_add: Add,
    pub norm2: Norm,
    pub mlp: FeedForward,
    #[transfer(flatten)]
    pub mlp_add: Add,
}

impl<X, N1, A, H, N2, F, O, Attention, FeedForward, Norm, Add, Ctx> Module<(X, Ctx)>
    for RefinerBlock<Attention, FeedForward, Norm, Add>
where
    Norm: for<'x> Module<&'x X, Output = N1> + for<'h> Module<&'h H, Output = N2>,
    Attention: for<'y> Module<(&'y N1, Ctx), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Add: for<'x, 'a> Module<(&'x X, &'a A), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f F), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let normalized = self.norm1.forward(&mut *device, &input);
        let branch = self.attn.forward(&mut *device, (&normalized, ctx));
        let hidden = self.attention_add.forward(&mut *device, (&input, &branch));
        let normalized = self.norm2.forward(&mut *device, &hidden);
        let branch = self.mlp.forward(&mut *device, &normalized);
        self.mlp_add.forward(device, (&hidden, &branch))
    }
}

/// Two checkpoint-named pre-norm text layers, followed by the final RMS norm.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type Refiner<W = Width, A = Attended, F = Expanded, X = Dram> =
    RefinerStack<[RefinerLayer<W, A, F, X>; REFINER_DEPTH], RefinerNorm<W, X>>;

/// Refiner layers use H3's `norm1`/`attn`/`norm2`/`mlp` names and no modulation or rotary.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type RefinerLayer<W = Width, A = Attended, F = Expanded, X = Dram> =
    RefinerBlock<RefinerAttention<W, A, X>, RefinerFeedForward<W, F, X>, RefinerNorm<W, X>, Add>;

/// Every chip refines the same text with all heads; no inter-chip gather or exchange is needed.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type RefinerAttention<W = Width, A = Attended, X = Dram> = attention::Attention<
    attention::Positioned<
        attention::NormalizedQkv<
            Linear<
                full::JointWeight<
                    Weight<
                        W,
                        full::Joint<A>,
                        Chips,
                        <X as Memory>::Tensor<bf16, Chips, m![{ Symbol<full::Joint<A>> }, W]>,
                    >,
                    Head,
                    Unrotated,
                >,
            >,
            HeadNorm<Unrotated, X>,
            HeadNorm<Unrotated, X>,
        >,
        First,
    >,
    Identity,
    DotProduct<PhantomData<Heads<A>>, F32<SCALE>, { Strategy::Items }, { Flash::SinglePass }>,
    Dense<A, W, X>,
    "out_proj",
>;

/// Replicated ordinary dense matrices for the text-only refiner.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type RefinerFeedForward<W = Width, F = Expanded, X = Dram> =
    feedforward::Mlp<Dense<W, GateUp<F>, X>, SwiGlu, Dense<F, W, X>>;

/// The gain is FP32, reordered with Q/K, and epsilon is generated on every chip during loading.
pub type HeadNorm<R = Rotated, X = Dram> = head::HeadNorm<
    Head,
    Chips,
    <X as Memory>::Tensor<f32, Chips, m![{ Symbol<Head> }]>,
    <X as Memory>::Tensor<f32, Chips, m![1]>,
    EPSILON,
    R,
>;

pub type RefinerNorm<W = Width, X = Dram> = RmsNorm<
    W,
    F32<EPSILON>,
    Chips,
    Parameter<m![W], Chips, <X as Memory>::Tensor<bf16, Chips, m![W]>>,
>;

pub type Dense<I, O, X = Dram> =
    Linear<Weight<I, O, Chips, <X as Memory>::Tensor<bf16, Chips, m![O, I]>>>;

/// Score multiplier fixed by the 128-feature heads.
pub const SCALE: usize = geometry::scale(Head::SIZE);
const REFINER_DEPTH: usize = 2;

axes![
    Attended = 7168,
    Expanded = 14336,
    Rotated = 96,
    Unrotated = 0
];

/// Number of 128-feature heads represented by an attended feature width.
#[derive(Clone, Debug)]
pub struct Heads<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Heads<W> {
    const NAME: Ident = Ident::new("Heads");
    const SIZE: usize = {
        assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(Head::SIZE));
        W::SIZE / Head::SIZE
    };
}

// # Projections and heads

/// The transformer's input weights, with generic children so each tree can retain prepared host
/// storage and lend the same HBM weights for execution. Children remain individually callable.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
#[derive(Debug, DeviceSend, Transfer)]
pub struct InputProjections<
    Text = self::Text,
    Video = Input<Patch>,
    Audio = Input<Latent>,
    Time = Timesteps,
> {
    pub condition_proj: Text,
    pub video_patch_proj: Video,
    pub audio_patch_proj: Audio,
    pub time_embedder: Time,
}

/// BF16 prompt rows times a BF16 matrix, with the FP32 bias added before the BF16 rounding.
pub type Text<In = Condition, Out = Width, C = Chips, X = Dram> = split::Biased<
    In,
    Out,
    C,
    Linear<Weight<In, Out, C, <X as Memory>::Tensor<bf16, C, m![Out, In]>>>,
    <X as Memory>::Tensor<f32, C, m![Out]>,
>;

/// FP32 input and coefficient values split into BF16 parts; the result rounds once to BF16.
/// Its stored matrix is `[Out, In]`; its prepared image is `[2*Out, 2*In]`.
pub type Input<In, Out = Width, C = Chips, X = Dram> = split::Resident<
    split::Embedding<
        In,
        Out,
        C,
        Linear<
            Weight<
                Sides<In>,
                Stacked<Out>,
                C,
                <X as Memory>::Tensor<bf16, C, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>,
            >,
        >,
        <X as Memory>::Tensor<f32, C, m![Out]>,
    >,
>;

/// Cosines then sines, an FP32 projection, FP32 SiLU, and an FP32 projection. The two projections
/// use the ordinary split loader, under the checkpoint's actual `proj_in` and `proj_out` names.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type Timesteps<Hidden = Width, Out = Time, C = Chips, X = Dram> = split::TimeEmbedding<
    Hidden,
    Out,
    C,
    TimestepProjection<split::Sinusoid, Hidden, C, X>,
    TimestepProjection<Hidden, Out, C, X>,
    <X as Memory>::Tensor<f32, C, m![{ Symbol<split::Frequency> }]>,
>;

/// Timestep projections write and combine stacked FP32 sums before the next activation.
type TimestepProjection<In, Out, C, X> = split::Embedding<
    In,
    Out,
    C,
    Linear<
        Weight<
            Sides<In>,
            Stacked<Out>,
            C,
            <X as Memory>::Tensor<bf16, C, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>,
        >,
    >,
    <X as Memory>::Tensor<f32, C, m![Out]>,
>;

/// Video uses timestep 0 and projects to a 2×2 patch of the 24-channel latent.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type VideoHead<W = Width, T = Time, O = Patch, C = Chips, X = Dram> =
    diffusion::Head<Modulation<0, T, W, C, X>, Norm<W, C, X>, Output<O, W, C, X>>;

/// Audio uses timestep 1 and projects to the stereo decoder's 32-channel latent.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
pub type AudioHead<W = Width, T = Time, O = Latent, C = Chips, X = Dram> =
    diffusion::Head<Modulation<1, T, W, C, X>, Norm<W, C, X>, Output<O, W, C, X>>;

/// RMS normalization rounds to BF16 before shift/scale modulation, which rounds again.
pub type Norm<W = Width, C = Chips, X = Dram> =
    FinalNorm<W, EPSILON, C, <X as Memory>::Tensor<bf16, C, m![W]>>;

/// BF16 hidden rows times the FP32 matrix's BF16 high/low images, summed with FP32 bias into
/// FP32 velocities. Its prepared coefficient image is `[2*Out, In]`.
pub type Output<Out, In = Width, C = Chips, X = Dram> = split::Precise<
    In,
    Out,
    C,
    Linear<
        Weight<
            In,
            Stacked<Out>,
            C,
            <X as Memory>::Tensor<bf16, C, m![{ Symbol<Stacked<Out>> }, In]>,
        >,
    >,
    <X as Memory>::Tensor<f32, C, m![Out]>,
>;

axes![
    Condition = 5120,
    Width = 5376,
    Time = 2688,
    Patch = 96,
    Latent = 32
];

/// Four live chips, with a replicated copy of each projection's coefficients on every chip.
pub type Chips = ChipMap<4>;

/// FP32 bits of the final RMS norm's stabilizer, fixed by the H3 family configuration.
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;

// # Final norm

/// One modality's final norm: RMS normalization rounded to BF16, then `bf16(n * (1 + scale) +
/// shift)` of its timestep row, `EPSILON` epsilon's FP32 bits and the gain `weight` held as `T`.
#[derive(DeviceSend, Transfer)]
pub struct FinalNorm<
    Width: AxisName,
    const EPSILON: usize,
    X: M = m![1],
    T = HbmTensor<bf16, X, m![Width]>,
> {
    pub weight: Parameter<m![Width], X, T>,
}

impl<'x, 's, R: AxisName, Width: AxisName, const EPSILON: usize, X: M, T>
    Module<(&'x packed::Rows<R, Width, X>, &'s Shift<Width, X>)> for FinalNorm<Width, EPSILON, X, T>
where
    T: Borrow<HbmTensor<bf16, X, m![Width]>>,
{
    type Output = packed::Rows<R, Width, X>;

    fn forward(
        &self,
        device: &mut Device,
        (input, shift): (&'x packed::Rows<R, Width, X>, &'s Shift<Width, X>),
    ) -> Self::Output {
        rms_norm(device, (input, shift, self.weight.tensor(), F32::<EPSILON>))
    }
}

// # Modulation

/// One timestep's final shift and scale: FP32 SiLU, BF16 rounding, then a projection with an FP32
/// bias rounded once, the shift features first.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
#[derive(DeviceSend, Transfer)]
pub struct Modulation<const TIMESTEP: usize, In: AxisName, W: AxisName, C: M + 'static, X: Memory> {
    #[transfer(flatten)]
    pub linear: Linear<
        X::Tensor<bf16, C, m![{ Symbol<ShiftScale<W>> }, In]>,
        X::Tensor<f32, C, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>,
    >,
}

impl<'x, const TIMESTEP: usize, In: AxisName, W: AxisName, C: M + 'static, X: Memory>
    Module<&'x HbmTensor<f32, C, m![Timestep, In]>> for Modulation<TIMESTEP, In, W, C, X>
where
    X::Tensor<bf16, C, m![{ Symbol<ShiftScale<W>> }, In]>:
        Borrow<HbmTensor<bf16, C, m![{ Symbol<ShiftScale<W>> }, In]>>,
    X::Tensor<f32, C, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>:
        Borrow<HbmTensor<f32, C, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>>,
{
    type Output = Shift<W, C>;

    fn forward(
        &self,
        device: &mut Device,
        time: &'x HbmTensor<f32, C, m![Timestep, In]>,
    ) -> Self::Output {
        let activated = silu(&mut *device, time.view());
        let activated = Live::<(), Timestep>::all().with(activated.view());
        let Linear { weight, bias } = &self.linear;
        let projected: Projected<In, ShiftScale<W>, Timestep, C> =
            linear(&mut *device, (activated, weight.borrow(), bias.borrow()));
        let mut packed: HbmTensor<bf16, C, m![Timestep, { Symbol<ShiftScale<W>> }]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view(), packed.view_mut()));
        let packed = packed.view().relabel::<C, m![Timestep, Part, W]>();
        let part = |device: &mut Device, part: usize| -> HbmTensor<bf16, C, m![W]> {
            let mut vector = hbm();
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    packed
                        .tile::<m![Timestep], 1, m![Timestep = 1 # 2, Part, W]>(TIMESTEP)
                        .tile::<m![Part], 1, m![Timestep = 1 # 2, Part = 1 # 2, W]>(part),
                    vector.view_mut(),
                ),
            );
            vector
        };
        (part(device, 0), part(device, 1))
    }
}

/// A shift, then a scale, of each feature.
#[derive(Clone, Debug)]
pub struct ShiftScale<W>(PhantomData<W>);

impl<W: AxisName> AxisName for ShiftScale<W> {
    const NAME: Ident = Ident::new("ShiftScale");
    const SIZE: usize = 2 * W::SIZE;
}

/// Six modulation chunks of each modality: one projection output per timestep.
#[derive(Clone, Debug)]
pub struct Modulations<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Modulations<W> {
    const NAME: Ident = Ident::new("Modulations");
    const SIZE: usize = Modality::SIZE * Chunks::SIZE * W::SIZE;
}

axes![Chunks = 6, Part = 2];

// # Rows of a request

pub const DEFAULT_MAX_TEXT: usize = 2048;
/// The rows of the longest prompt, all of them work.
pub type PromptRows = Symbol<packed::Span<DEFAULT_MAX_TEXT, DEFAULT_MAX_TEXT>>;
pub const PARTS: usize = Chips::SIZE;
pub const AUDIO_ROWS: usize = 112;
pub const VIDEO_ROWS: usize = 9_328;

pub mod block {
    //! The four-chip joint block: its weights, what a request fixes for every block, and the stages
    //! that lead rows into the blocks and back out.
    //!
    //! - Hidden rows lie in HBM as groups of 16 rows by parts of 168 features, so a slice's run of a
    //!   tile is 21 whole 256-byte bursts. `local_rows` is a multiple of 256.
    //! - Queries, keys and values are compact over the live rows of all chips; hidden and attended
    //!   rows keep each chip's capacity.
    //! - A chip's rows are text, audio, then video, each a whole number of 16-row groups, and every
    //!   group takes the modulation of its modality. A padding row is cleared before the projection of
    //!   its heads, so its key scores zero and its value adds nothing.
    //! - `Copies` hold the same values in every slice of a broadcast factor, before the slices are named;
    //!   a `Register` is what a pass reads.

    use super::{AUDIO_ROWS, DEFAULT_MAX_TEXT, PARTS};
    use crate::primitives::zip_with::Interleave;
    use crate::tensor::memory;
    use crate::tensor::memory::{Memory, Transfer};
    use crate::tensor::prelude::*;
    use std::marker::PhantomData;

    /// Bytes of a chip's hidden rows.
    pub const HIDDEN_BYTES: usize = LocalCap::SIZE * Width::SIZE * size_of::<bf16>();

    /// The hidden rows of every chip as an array in the order of [`HiddenLayout`].
    pub const HIDDEN_SHAPE: [usize; 5] = [
        ChipAxis::SIZE,
        LocalGroups::SIZE,
        Width::SIZE / 168,
        Row::SIZE,
        168,
    ];

    /// What one request fixes for all its blocks and steps.
    #[derive(DeviceSend)]
    pub struct Request {
        pub cos: Rotation,
        pub sin: Rotation,
        pub visible: Visible,
        pub keep: Keep,
        /// Time features of no timestep, with the column that carries the bias.
        pub time: TimeTable,
        /// Row groups of text that lead every chip's rows; the audio's follow.
        pub text_groups: RowCount,
        pub local_rows: RowCount,
        pub joined_rows: RowCount,
    }

    /// What brings a step's packed rows and time to the blocks: the rows regrouped, and the activated
    /// time features of its two timesteps.
    #[derive(Clone, Copy, Debug, DeviceSend)]
    pub struct Enter;

    /// What returns the last block's rows to the layout of the stages around the blocks.
    #[derive(Clone, Copy, Debug, DeviceSend)]
    pub struct Leave;

    /// Weights of one four-chip joint block in the layouts its projections read, held in memory `X`.
    #[derive(DeviceSend, Transfer)]
    #[transfer(manual)]
    pub struct BlockWeights<X: Memory = memory::Dram> {
        pub adaln: X::Tensor<bf16, Chip, AdalnLayout>,
        pub norm1: X::Tensor<bf16, Chip, NormLayout>,
        pub qkv_proj: X::Tensor<bf16, Chip, QkvLayout>,
        pub qk_norm: X::Tensor<bf16, Chip, HeadNormLayout>,
        pub out_proj: X::Tensor<bf16, Chip, OutLayout>,
        pub norm2: X::Tensor<bf16, Chip, NormLayout>,
        pub gate_proj: [X::Tensor<bf16, Chip, UpLayout>; 2],
        pub up_proj: [X::Tensor<bf16, Chip, UpLayout>; 2],
        pub down_proj: [X::Tensor<bf16, Chip, DownLayout>; 2],
        /// Whether the head gains [bound the scores](bounds_scores), 1 or 0.
        pub bounded: X::Tensor<i32, Chip, m![1]>,
    }

    // # The block's axes and tensors

    axes![
        ChipAxis = 4,
        Source = 4,
        LocalCap = 10240,
        LocalGroups = 640,
        PackedCap = 10496,
        JoinedCap = 40960,
        JoinedGroups = 2560,
        RowTile = 256,
        Row = 16,
        Width = 5376,
        Time = 3072,
        TimeStep = 2,
        TimeFeatures = 2688,
        ModRows = 8,
        LocalMod = 24192,
        FullMod = 96768,
        Modality = 3,
        JointLanes = 5376,
        QueryKey = 2,
        Head = 128,
        Channel = 136,
        Ones = 8,
        LocalAttended = 1792,
        InterHalf = 7168,
        KeySpans = 17,
        KeySpan = 2560,
        KeyShare = 32,
        KeyBlock = 80,
        KeyGroups = 2720,
        GroupTile = 16,
        GroupBlock = 8,
        GroupRun = 4,
        GroupOne = 1,
        WindowGroups = 64,
        ModChunks = 6,
        SpanTile = 4,
        HeadPad = 16,
        HeadSlot = 8,
        Kept = 168,
        ValueHalf = 2,
        ValueLanes = 1024,
        ValuePair = 2,
        SplitLanes = 640,
        ClusterHeads = 7,
        Band = 8,
        QueryTile = 4096,
        QueryTail = 1024,
        HeadOne = 1,
        HeadQuad = 4,
        QueryGroup = 8,
        QueryShare = 32,
        QueryRow = 16,
    ];

    pub type Chip = m![ChipAxis];
    /// `Lane` by `Groups` rows of `In % Chunk` inputs, input quads outermost.
    pub(crate) type RowRegister<X, C, S, Lane, Groups, In, Chunk> = TrfTensor<
        bf16,
        X,
        C,
        S,
        Lane,
        m![In % ({ Chunk }) / 4, { Groups } / 4, { Groups } % 4, In % 4],
    >;

    pub(crate) type Dram<E> = HbmTensor<bf16, Chip, E>;
    pub(crate) type ModCluster = m![LocalMod % 2688 / 1344];

    pub type RowCount = HbmTensor<i32, Chip, m![1]>;
    /// A chip's hidden rows between the blocks.
    pub type HiddenLayout = m![LocalGroups, Width / 168, Row, Width % 168];
    pub type Hidden = Dram<HiddenLayout>;
    /// Four copies of the video's time features, then four of the audio's, with a one in column
    /// 2688, where the modulation weights hold their bias.
    pub type TimeTable = Dram<m![ModRows, Time]>;
    /// The embedded video and audio timesteps, before their activation.
    pub type EmbeddedTime = HbmTensor<f32, Chip, m![TimeStep, TimeFeatures]>;
    /// Hidden rows a row at a time, as the stages around the blocks hold them.
    pub type Packed = Dram<m![PackedCap, Width]>;
    /// One for a row that holds a token and zero for a padding row, in every lane.
    pub type Keep = Dram<m![LocalGroups, Row, Ones]>;
    pub type Rotation = Dram<m![JoinedGroups, Row, Head % 64]>;
    /// One per visible key and zero per padding key, for every query's softmax mass.
    pub type Visible = Dram<m![KeySpans, KeyShare, Ones, KeyBlock]>;

    pub type AdalnLayout = m![
        LocalMod / 2688,
        { ModCluster },
        LocalMod % 1344 / 168,
        Time / 96,
        LocalMod % 168,
        Time % 96
    ];
    pub type NormLayout = m![Width];
    /// The gains of the queries' and of the keys' norm.
    pub type HeadNormLayout = m![QueryKey, Head];
    pub type QkvLayout = m![JointLanes / 672, Width / 168, JointLanes % 672, Width % 168];
    pub type OutLayout = m![
        Width / 672,
        Source,
        LocalAttended / 224,
        Width % 672,
        LocalAttended % 224
    ];
    pub type UpLayout = m![InterHalf / 448, Width / 168, InterHalf % 448, Width % 168];
    pub type DownLayout = m![Width / 672, InterHalf / 224, Width % 672, InterHalf % 224];

    /// Row groups of audio on every chip, and the most of text.
    pub(crate) const AUDIO_GROUPS: usize = AUDIO_ROWS / Row::SIZE;
    pub(crate) const MAX_TEXT_GROUPS: usize = DEFAULT_MAX_TEXT / (PARTS * Row::SIZE);

    const _: () = assert!(
        MAX_TEXT_GROUPS + AUDIO_GROUPS <= (SpanTile::SIZE - 1) * GroupTile::SIZE,
        "text and audio lie in the leading tiles of a modulation"
    );

    /// Row groups of a head in a query tile that holds `Slots` head slots.
    #[derive(Clone, Debug)]
    pub(crate) struct TileGroups<Slots>(PhantomData<Slots>);

    impl<Slots: AxisName> AxisName for TileGroups<Slots> {
        const NAME: Ident = Ident::new("TileGroups");
        const SIZE: usize = QueryTile::SIZE / (Slots::SIZE * Row::SIZE);
    }
    pub(crate) type Dm<C, S, E, D = bf16> = DmTensor<D, Chip, C, S, E>;
    pub(crate) type Vrf<C, S, E> = VrfTensor<f32, Chip, C, S, E>;
    pub(crate) type Trf<C, S, L, E> = TrfTensor<bf16, Chip, C, S, L, E>;

    pub(crate) type EachCluster = m![2];
    pub(crate) type HeadCluster = m![HeadPad / 8];
    /// The half of a tile's, or a block's, row groups a cluster owns.
    pub(crate) type TileCluster = m![GroupTile / 8];
    pub(crate) type BlockCluster = m![GroupBlock / 4];
    /// `Groups` of 16 rows by 32 parts of the features.
    pub(crate) type RowGroups<Groups> = Dram<m![Groups, Width / 168, Row, Width % 168]>;
    /// One row tile of every chip, in the chips' order.
    pub(crate) type WindowRows = RowGroups<WindowGroups>;
    /// One row tile of every chip.
    pub(crate) type Window = Dram<m![ChipAxis, GroupTile, Width / 168, Row, Width % 168]>;
    pub(crate) type TimeRowMut = m![ModRows = 1 #{!} 8, Time / 96 = 28 #{!} 32, Time % 96];
    pub(crate) type PackedTileMut = m![PackedCap / 256 = 1 #{!} 41, GroupTile, Row, Width];
    pub(crate) type LocalModulation = Dram<m![ModRows, LocalMod]>;
    pub(crate) type LocalModTile = m![ModRows, LocalMod / 2688 = 1 #{!} 9, LocalMod % 2688];
    pub(crate) type FullModulation = Dram<m![ModRows, FullMod]>;
    /// The modulation chunks of every row group of the leading row tiles, and of one all-video tile.
    pub(crate) type ModulationTiles = Dram<m![SpanTile, ModChunks, GroupTile, Width]>;
    /// Those tiles and the first all-video one, which stands for every later tile.
    pub(crate) type Modulation = (ModulationTiles, usize);
    /// Heads 7 and 15 are padding: cluster `c` attends head `8 * c + s` in its slot `s`.
    pub(crate) type Heads<Groups> = Dram<m![HeadPad, Groups, Row, Head]>;
    /// The heads by blocks of eight row groups, and one block to write.
    pub(crate) type HeadBlocks<Groups> = m![HeadPad, Groups / 8, GroupBlock, Row, Head];
    pub(crate) type HeadBlock<Groups> =
        m![HeadPad, Groups / 8 = 1 #{!} (Groups / 8), GroupBlock, Row, Head];

    /// Rows of a cluster's eight value slots in turned squares of eight rows by eight features.
    pub(crate) type ValueHeads = Dram<
        m![
            ValueHalf,
            KeyGroups,
            Row / 8,
            ValueLanes / 8,
            Row % 8,
            ValueLanes % 8
        ],
    >;

    /// Slot 7 is padding, so a row's attended features are its leading 1792.
    pub(crate) type JoinedHeads = Dram<
        m![
            JoinedGroups,
            HeadSlot,
            { HeadCluster },
            Head / 32,
            Row,
            Head % 32
        ],
    >;

    /// One row tile of attended rows.
    pub(crate) type AttendedTile = m![GroupTile, LocalAttended / 32, Row, LocalAttended % 32];
    pub(crate) type OwnedTile = Dram<m![Source, { AttendedTile }]>;
    /// One row tile of this chip from every source chip.
    pub(crate) type ExchangedTile = HbmTensor<bf16, m![Source], m![ChipAxis, { AttendedTile }]>;
    pub(crate) type GatheredTile = Dram<m![Source, { AttendedTile }]>;
    pub(crate) type Intermediate = Dram<m![LocalGroups, InterHalf / 112, Row, InterHalf % 112]>;

    pub(crate) type AdalnSlice = m![LocalMod % 1344 / 168, Time / 96];
    pub(crate) type TimeParts = Dm<EachCluster, m![8, Time / 96], m![ModRows, Time % 96]>;
    pub(crate) type TimeRegister =
        Trf<ModCluster, AdalnSlice, m![ModRows], Pair<m![1], m![Time % 96]>>;
    pub(crate) type AdalnPanel = Dm<ModCluster, AdalnSlice, m![LocalMod % 168, Time % 96]>;
    pub(crate) type ModulationPart =
        Dm<ModCluster, m![LocalMod % 1344 / 168, 32], m![ModRows, LocalMod % 168]>;

    /// A row tile with its feature parts innermost, as a row's statistics reduce.
    pub(crate) type Rows = Dm<TileCluster, m![GroupTile % 8, Width / 168], m![Row, Width % 168]>;
    /// A row tile with its row groups innermost, as a projection leaves it.
    pub(crate) type Parts = Dm<TileCluster, m![Width / 168, GroupTile % 8], m![Row, Width % 168]>;
    pub(crate) type ParamCopies = Dm<EachCluster, m![8, Width / 168], m![Width % 168]>;
    pub(crate) type RowsParam = Dm<TileCluster, m![GroupTile % 8, Width / 168], m![Width % 168]>;
    pub(crate) type RowsMean = Dm<TileCluster, m![GroupTile % 8, Width / 168], m![Row], f32>;
    pub(crate) type RowsRoot = Vrf<TileCluster, m![GroupTile % 8, Width / 168], m![Row]>;
    pub(crate) type KeepTile = Dm<TileCluster, m![GroupTile % 8, 32], m![Row, Ones]>;
    pub(crate) type KeepCopies = Vrf<TileCluster, m![GroupTile % 8, 32], m![Row, Ones]>;
    pub(crate) type KeepRegister = Vrf<TileCluster, m![GroupTile % 8, Width / 168], m![Row, 1 # 8]>;
    pub(crate) type ParamRegister =
        Vrf<TileCluster, m![GroupTile % 8, Width / 168], m![Width % 168]>;
    pub(crate) type PartsParam = Dm<TileCluster, m![Width / 168, GroupTile % 8], m![Width % 168]>;
    pub(crate) type PartsParamRegister =
        Vrf<TileCluster, m![Width / 168, GroupTile % 8], m![Width % 168]>;

    /// One half of every group's rows in `Parts`, where a projection writes.
    pub(crate) type PartsHalf = m![Row / 8 = 1 #{!} 2, Row % 8, Width % 168];
    /// The turns of `rows * gate + base`: every seven packets, as each waits for the vector engine,
    /// whose 32-line register cache holds the gate's 21 lines and a run beside them.
    pub(crate) type GateRuns = Interleave<m![Row, Width % 168 / 56], m![Width % 56 / 8]>;

    /// Row groups of a block, eight rows each.
    pub(crate) type BlockGroups = m![GroupBlock % 4, Row / 8];
    pub(crate) type QkvSlice = m![JointLanes / 672, Width / 168];
    pub(crate) type QkvRowsCopies =
        Dm<BlockCluster, m![8, Width / 168], m![GroupBlock % 4, Row, Width % 168]>;
    pub(crate) type QkvRows = Dm<BlockCluster, QkvSlice, m![GroupBlock % 4, Row, Width % 168]>;
    pub(crate) type QkvRegister =
        RowRegister<Chip, BlockCluster, QkvSlice, m![Row % 8], BlockGroups, Width, Broadcast<168>>;
    pub(crate) type QkvPanelCopies = Dm<EachCluster, QkvSlice, m![JointLanes % 672, Width % 168]>;
    pub(crate) type QkvPanel = Dm<BlockCluster, QkvSlice, m![JointLanes % 672, Width % 168]>;
    /// A block's queries, keys and values, eight rows a slice: 32 parts of one whole head and 40
    /// features of the split value heads.
    pub(crate) type Lanes =
        Dm<BlockCluster, m![JointLanes / 168, { BlockGroups }], m![Row % 8, JointLanes % 168]>;
    pub(crate) type PartSlice = m![QueryKey, HeadPad, { BlockGroups }];
    pub(crate) type StripSlice = m![HeadPad, GroupTile % 8, Row / 8];
    pub(crate) type ValueTile = Dm<
        m![ValueHalf],
        m![GroupTile, Row / 8, ValueLanes / 128],
        m![ValueLanes % 128 / 8, Row % 8, ValueLanes % 8],
    >;

    /// Whole heads of a row tile over all slices.
    pub(crate) type Strip = Dm<TileCluster, StripSlice, m![Row % 8, Head]>;
    pub(crate) type HeadGainCopies = Dm<EachCluster, m![QueryKey, 128], m![Head]>;
    pub(crate) type HeadGain = Dm<BlockCluster, PartSlice, m![Head]>;
    /// A block's lanes in turned squares of eight rows by eight features.
    pub(crate) type TurnedLanes = Dm<BlockCluster, PartSlice, m![Kept / 8, Row % 8, Kept % 8]>;
    /// A block's whole heads, eight rows a slice.
    pub(crate) type PartHeads = Dm<BlockCluster, PartSlice, m![Row % 8, Head]>;
    /// The slices of a block's queries, or of its keys.
    pub(crate) type HeadsOf = m![QueryKey = 1 # 2, HeadPad, { BlockGroups }];
    pub(crate) type HeadMean = Dm<BlockCluster, PartSlice, m![Row % 8], f32>;
    pub(crate) type HeadRoot = Vrf<BlockCluster, PartSlice, m![Row % 8]>;
    pub(crate) type HeadGainRegister = Vrf<BlockCluster, PartSlice, m![Head]>;
    pub(crate) type HalfHead = m![Row % 8, Head / 64 = 1 # 2, Head % 64];
    pub(crate) type HalfHeadMut = m![Row % 8, Head / 64 = 1 #{!} 2, Head % 64];
    pub(crate) type HalfHeads = Dm<BlockCluster, PartSlice, m![Row % 8, Head % 64]>;
    pub(crate) type AngleCopies = Dm<BlockCluster, m![32, { BlockGroups }], m![Row % 8, Head % 64]>;
    pub(crate) type Angles = Dm<BlockCluster, PartSlice, m![Row % 8, Head % 64]>;
    pub(crate) type AngleRegister = Vrf<BlockCluster, PartSlice, m![Row % 8, Head % 64]>;
    /// The queries, keys and values of the joined rows.
    pub(crate) type HeadStore = (Heads<JoinedGroups>, Heads<KeyGroups>, ValueHeads);
    /// Eight row groups of a cluster's value `Lanes`, in turned squares.
    pub(crate) type ValueBlock<Lanes> = m![
        ValueHalf,
        KeyGroups / 8 = 1 #{!} 340,
        KeyGroups % 8,
        Row / 8,
        { Lanes },
        Row % 8,
        ValueLanes % 8
    ];
    /// The slices that hold a cluster's first five value heads, and its two after them.
    pub(crate) type SplitSlice = m![ValueHalf, SplitLanes / 40, { BlockGroups }];
    pub(crate) type PairSlice = m![ValueHalf, ValuePair, 1 # 8, { BlockGroups }];
    /// Where those heads lie among a cluster's value lanes.
    pub(crate) type SplitHeads = m![ValueLanes / 8 = 80 #{!} 128];
    pub(crate) type PairHeads = m![ValueLanes / 8 = 32 #{!} 128];

    /// What a block's norm and rotation read from registers, filled while a projection holds them up.
    pub(crate) struct Turns {
        pub(crate) cos: AngleRegister,
        pub(crate) sin: AngleRegister,
        pub(crate) gain: HeadGainRegister,
    }

    /// A block under projection, and the one before it with what its rotation takes.
    pub(crate) struct Step {
        pub(crate) register: QkvRegister,
        pub(crate) projected: Lanes,
        pub(crate) heads: PartHeads,
        pub(crate) turns: Turns,
    }

    /// Row groups of eight in one half of every group's 16 rows.
    pub(crate) type HalfGroups = m![GroupTile % 8];
    pub(crate) type OutSlice = m![Width / 672, Source, LocalAttended / 224];
    pub(crate) type OutRowsCopies =
        Dm<TileCluster, m![8, Source, LocalAttended / 224], OutElements>;
    pub(crate) type OutElements = m![
        GroupTile % 8,
        LocalAttended % 224 / 32,
        Row,
        LocalAttended % 32
    ];
    pub(crate) type OutRows = Dm<TileCluster, OutSlice, OutElements>;
    pub(crate) type OutHalf = m![
        GroupTile % 8,
        LocalAttended % 224 / 32,
        Row / 8 = 1 # 2,
        Row % 8,
        LocalAttended % 32
    ];
    pub(crate) type OutRegister = RowRegister<
        Chip,
        TileCluster,
        OutSlice,
        m![Row % 8],
        HalfGroups,
        LocalAttended,
        Broadcast<224>,
    >;
    pub(crate) type OutPanelCopies =
        Dm<EachCluster, OutSlice, m![Width % 672, LocalAttended % 224]>;
    pub(crate) type OutPanel = Dm<TileCluster, OutSlice, m![Width % 672, LocalAttended % 224]>;

    pub(crate) type UpSlice = m![InterHalf % 3584 / 448, Width / 168];
    /// The clusters project the same row band into a half of the pass's features each, so a pass
    /// loads every weight once.
    pub(crate) type UpRowsCopies = Dm<EachCluster, m![8, Width / 168], m![Band, Row, Width % 168]>;
    pub(crate) type UpRows = Dm<m![InterHalf / 3584], UpSlice, m![Band, Row, Width % 168]>;
    pub(crate) type UpHalf = m![Band, Row / 8 = 1 # 2, Row % 8, Width % 168];
    pub(crate) type UpRegister = RowRegister<
        Chip,
        m![InterHalf / 3584],
        UpSlice,
        m![Row % 8],
        m![Band],
        Width,
        Broadcast<168>,
    >;
    pub(crate) type UpPanel = Dm<m![InterHalf / 3584], UpSlice, m![InterHalf % 448, Width % 168]>;
    pub(crate) type InterSlice = m![InterHalf % 3584 / 112, Band];
    pub(crate) type InterRows = Dm<m![InterHalf / 3584], InterSlice, m![Row, InterHalf % 112]>;
    pub(crate) type InterHalfRows =
        Dm<m![InterHalf / 3584], InterSlice, m![Row % 8, InterHalf % 112]>;
    /// One half of every group's rows in `InterRows`, to read and to write.
    pub(crate) type InterHalfRow = m![Row / 8 = 1 # 2, Row % 8, InterHalf % 112];
    pub(crate) type InterHalfMut = m![Row / 8 = 1 #{!} 2, Row % 8, InterHalf % 112];
    pub(crate) type InterRegister =
        Vrf<m![InterHalf / 3584], InterSlice, m![Row % 8, InterHalf % 112]>;

    pub(crate) type DownSlice = m![Width / 672, InterHalf / 224];
    pub(crate) type DownRowsCopies = Dm<
        TileCluster,
        m![8, InterHalf / 224],
        m![GroupTile % 8, InterHalf % 224 / 112, Row, InterHalf % 112],
    >;
    pub(crate) type DownRows =
        Dm<TileCluster, DownSlice, m![GroupTile % 8, InterHalf % 224 / 112, Row, InterHalf % 112]>;
    pub(crate) type DownHalf = m![
        GroupTile % 8,
        InterHalf % 224 / 112,
        Row / 8 = 1 # 2,
        Row % 8,
        InterHalf % 112
    ];
    pub(crate) type DownRegister = RowRegister<
        Chip,
        TileCluster,
        DownSlice,
        m![Row % 8],
        HalfGroups,
        InterHalf,
        Broadcast<224>,
    >;
    pub(crate) type DownPanelCopies = Dm<EachCluster, DownSlice, m![Width % 672, InterHalf % 224]>;
    pub(crate) type DownPanel = Dm<TileCluster, DownSlice, m![Width % 672, InterHalf % 224]>;

    pub(crate) type QuerySlices = Pair<m![QueryGroup], m![QueryShare]>;
    pub(crate) type QueryRows = Dm<HeadCluster, QuerySlices, m![QueryRow, Head]>;
    pub(crate) type KeySlices = Pair<m![QueryGroup], m![KeyShare]>;
    pub(crate) type KeyRows = Dm<HeadCluster, KeySlices, m![KeyBlock, Head]>;
    pub(crate) type KeyRegister = Trf<
        HeadCluster,
        KeySlices,
        m![KeyBlock % 8],
        m![KeyBlock / 16, Head / 16, KeyBlock % 16 / 8, Head % 16],
    >;
    pub(crate) type ValueSquares =
        Dm<HeadCluster, KeySlices, m![KeyBlock / 8, Head / 8, KeyBlock % 8, Head % 8]>;
    pub(crate) type Values = Dm<HeadCluster, KeySlices, m![Channel, KeyBlock]>;
    pub(crate) type HeadPlace = m![Channel = 128 #{!} Channel, KeyBlock];
    pub(crate) type HeadValues =
        Pair<Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Bottom }>, Symbol<KeyBlock>>;
    pub(crate) type PaddedValues = Dm<HeadCluster, KeySlices, HeadValues>;
    pub(crate) type OnesValues =
        Pair<Padding<Symbol<Ones>, Symbol<Channel>, { PaddingKind::Bottom }>, Symbol<KeyBlock>>;
    pub(crate) type ValueRegister =
        Trf<HeadCluster, KeySlices, m![Channel % 8], m![KeyBlock / 16, Channel / 8, KeyBlock % 16]>;
    pub(crate) type Scores = Dm<HeadCluster, KeySlices, m![QueryShare, QueryRow, KeyBlock], f32>;
    pub(crate) type Weights = Dm<HeadCluster, KeySlices, m![QueryShare, QueryRow, KeyBlock]>;
    /// A value a query row, in the slices that own the rows.
    pub(crate) type Peaks = Dm<HeadCluster, QuerySlices, m![QueryRow], f32>;
    pub(crate) type PeakRegister = Vrf<HeadCluster, QuerySlices, m![QueryRow]>;
    /// A value a query row, a copy in every key slice.
    pub(crate) type PeakCopies =
        Vrf<HeadCluster, Pair<m![QueryGroup], m![32]>, m![QueryShare, QueryRow]>;
    pub(crate) type PeakSpread = Vrf<HeadCluster, KeySlices, m![QueryShare, QueryRow]>;
    /// The turns between the sums and what a span adds: a run of rows, which the engine's register cache
    /// holds beside their decay.
    pub(crate) type SumRuns = Interleave<m![Channel / 8], m![QueryRow]>;
    pub(crate) type Sums = Dm<HeadCluster, QuerySlices, m![QueryRow, Channel], f32>;
    pub(crate) type MassRegister = Vrf<HeadCluster, QuerySlices, m![QueryRow, 1 # 8]>;
    /// A row's softmax mass and its weighted values, among the channels of its sums.
    pub(crate) type MassPlace = m![QueryRow, [1 # 8] # Channel];
    pub(crate) type MeanPlace =
        Pair<Symbol<QueryRow>, Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Top }>>;
    pub(crate) type Means = Dm<HeadCluster, QuerySlices, m![QueryRow, Head]>;
    /// The slices of a tile's rows, by head slot and row group.
    pub(crate) type TileSlice<Slots> =
        m![HeadSlot % ({ Symbol<Slots> }), JoinedGroups % ({ Symbol<TileGroups<Slots>> })];

    /// A query tile, and a key span and its values in every copy of it, as they land by head slot.
    pub(crate) type TileHeads<Slots> = Dm<
        HeadCluster,
        m![HeadPad % ({ Symbol<Slots> }), JoinedGroups % ({ Symbol<TileGroups<Slots>> })],
        m![Row, Head],
    >;
    pub(crate) type SpanHeads<Slots, Copies> = Dm<
        HeadCluster,
        m![HeadPad % ({ Symbol<Slots> }), { Copies }, KeyGroups % 160 / 5],
        m![KeyGroups % 5, Row, Head],
    >;
    pub(crate) type SpanValues<Slots, Copies> = Dm<
        m![ValueHalf],
        m![ValueLanes / 128 % ({ Symbol<Slots> }), { Copies }, KeyGroups % 160 / 5],
        m![
            KeyGroups % 5,
            Row / 8,
            ValueLanes % 128 / 8,
            Row % 8,
            ValueLanes % 8
        ],
    >;
    pub(crate) type ValueSquare<Slots> = m![
        ValueLanes / 128 % ({ Symbol<Slots> }),
        ValueLanes % 128 / 8,
        Row % 8,
        ValueLanes % 8
    ];
    pub(crate) type VisibleSpan = m![KeySpans = 1 # KeySpans, KeyShare, Ones, KeyBlock];
    /// The channels behind a value head's, one a visible key.
    pub(crate) type OnesPlace = m![Channel = 8 #{!} Channel, KeyBlock];
    /// The attended heads of a tile's slots, as a store takes them.
    pub(crate) type AttendedHeads<Slots> =
        m![HeadSlot % ({ Symbol<Slots> }), { HeadCluster }, Head / 32, Row, Head % 32];

    /// A scored key span, and what the next one starts from.
    pub(crate) struct Scored {
        pub(crate) scores: Scores,
        pub(crate) values: ValueRegister,
        /// The row maximum before this span, in registers, and with it.
        pub(crate) previous: PeakRegister,
        pub(crate) peak: Peaks,
        /// The value sums before this span.
        pub(crate) sums: Sums,
        /// The register of the next span's keys.
        pub(crate) key: KeyRegister,
    }

    /// Whether a block with these gains of the query and the key norm takes `exp(score)` for its
    /// attention weights, without a row maximum.
    ///
    /// A normed head is at most `sqrt(Head)` long and rotation keeps its length, so no scaled score
    /// passes `sqrt(Head)` times the largest gains. Up to 68, `exp` times 2^16 rows of values below
    /// 2^13 is finite in FP32, and a row whose every score is -68 keeps weights 2^-26 below its largest.
    pub fn bounds_scores(query: &[bf16], key: &[bf16]) -> bool {
        let largest = |gains: &[bf16]| {
            gains
                .iter()
                .map(|gain| gain.to_f32().abs())
                .fold(0.0, f32::max)
        };
        (Head::SIZE as f32).sqrt() * largest(query) * largest(key) <= 68.0
    }

    /// Where block `at - 2` of the window of row tile `tile` lies among the joined rows. The two before
    /// its first are the last of the window before; before the first window they are blocks this pass
    /// has yet to write.
    pub(crate) fn window_block((row_tiles, tile): (usize, usize), at: usize) -> usize {
        const { assert!(ChipAxis::SIZE == 4) };
        let peer = if at < 2 { 3 } else { at / 2 - 1 };
        let into = 2 * (peer * row_tiles + tile) + at % 2;
        if at < 2 { into - 2 } else { into }
    }

    /// Key spans that hold `rows` keys: an odd number, and at least the three a tile's steps take.
    pub(crate) fn key_spans(rows: usize) -> usize {
        (rows.div_ceil(KeySpan::SIZE) / 2).max(1) * 2 + 1
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The sign of a gain does not matter, one outlier does, and a gain that is not finite bounds
        /// nothing.
        #[test]
        fn large_gains_do_not_bound_scores() {
            let gains = |outlier: f32| {
                let mut gains = vec![bf16::from_f32(1.0); Head::SIZE];
                gains[5] = bf16::from_f32(outlier);
                gains
            };
            assert!(bounds_scores(&gains(6.0), &gains(1.0)));
            assert!(!bounds_scores(&gains(6.0), &gains(1.5)));
            assert!(!bounds_scores(&gains(-6.5), &gains(1.0)));
            assert!(!bounds_scores(&gains(f32::INFINITY), &gains(1.0)));
        }
    }
}
