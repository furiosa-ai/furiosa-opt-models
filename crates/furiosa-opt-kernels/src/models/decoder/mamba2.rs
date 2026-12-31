//! Mamba2: a decoder whose layers scan a state space in heads.
//!
//! - The mixer is twice as wide as its rows, in heads of 64 features scanned over one group's
//!   128-feature state, after a 4-tap causal convolution; no time step is clamped.
//! - The head reads the embedding's table, and the residual rows stay in FP32.

use super::mamba::{Body, CastEmbedding, Head, ResidualBranch};
use crate::Module;
use crate::functional::elementwise::clamp;
use crate::modules::activation::Softplus;
use crate::modules::elementwise::Add;
use crate::modules::linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::recurrent::{CausalConvolution, SelectiveScan};
use crate::modules::{language, recurrent, residual};
use crate::tensor::memory::Transfer;
use crate::tensor::scalar::F32;
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub type Model<
    Vocabulary,
    Width,
    Intermediate,
    Kernel,
    Recurrence,
    Groups,
    Heads,
    const LAYERS: usize,
    const BIAS: usize = 0,
    const CONVOLUTION_BIAS: usize = 1,
    const NORM_FIRST: bool = false,
    const LOWER: usize = { TIME_STEP_LIMIT[0].to_bits() as usize },
    const UPPER: usize = { TIME_STEP_LIMIT[1].to_bits() as usize },
> = language::Readout<
    Decoder<
        Vocabulary,
        Width,
        Intermediate,
        Kernel,
        Recurrence,
        Groups,
        Heads,
        LAYERS,
        BIAS,
        CONVOLUTION_BIAS,
        NORM_FIRST,
        LOWER,
        UPPER,
    >,
    Head<Width, Vocabulary>,
>;

/// HF's default `time_step_limit`, which clamps no time step.
pub const TIME_STEP_LIMIT: [f32; 2] = [0.0, f32::INFINITY];

#[derive(DeviceSend)]
pub struct ClampedTimeStep<Projection, const LOWER: usize, const UPPER: usize> {
    pub projection: Projection,
}

impl<I, A, B, O, Projection, const LOWER: usize, const UPPER: usize> Module<I>
    for ClampedTimeStep<Projection, LOWER, UPPER>
where
    Projection: Module<I, Output = A>,
    Softplus: for<'a> Module<&'a A, Output = B>,
    Clamp<F32<LOWER>, F32<UPPER>>: for<'b> Module<&'b B, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let projected = self.projection.forward(&mut *device, input);
        let activated = Softplus.forward(&mut *device, &projected);
        Clamp::<F32<LOWER>, F32<UPPER>>::default().forward(device, &activated)
    }
}

pub type Decoder<
    Vocabulary,
    Width,
    Intermediate,
    Kernel,
    Recurrence,
    Groups,
    Heads,
    const LAYERS: usize,
    const BIAS: usize = 0,
    const CONVOLUTION_BIAS: usize = 1,
    const NORM_FIRST: bool = false,
    const LOWER: usize = { TIME_STEP_LIMIT[0].to_bits() as usize },
    const UPPER: usize = { TIME_STEP_LIMIT[1].to_bits() as usize },
> = Body<
    CastEmbedding<
        language::Embedding<
            Vocabulary,
            Width,
            m![1],
            HbmTensor<bf16, m![1], m![Vocabulary, Width]>,
        >,
    >,
    [Layer<
        Width,
        Intermediate,
        Kernel,
        Recurrence,
        Groups,
        Heads,
        BIAS,
        CONVOLUTION_BIAS,
        NORM_FIRST,
        LOWER,
        UPPER,
    >; LAYERS],
    Norm<Width>,
>;

/// The cast and norm of the residual rows lead the branch, as a Mamba layer's do.
type Layer<
    Width,
    Intermediate,
    Kernel,
    State,
    Groups,
    Heads,
    const BIAS: usize,
    const CONVOLUTION_BIAS: usize,
    const NORM_FIRST: bool,
    const LOWER: usize,
    const UPPER: usize,
> = residual::Residual<
    (),
    ResidualBranch<
        Norm<Width>,
        Mixer<
            Width,
            Intermediate,
            Kernel,
            State,
            Groups,
            Heads,
            BIAS,
            CONVOLUTION_BIAS,
            NORM_FIRST,
            LOWER,
            UPPER,
        >,
    >,
    Add,
>;

type Norm<Width> = RmsNorm<Width, Scalar<f32>, m![1], HbmTensor<bf16, m![1], m![Width]>>;

/// The time steps are `clamp(softplus(dt + dt_bias), LOWER, UPPER)` of the `dt` rows of `in_proj`,
/// the bounds [`F32`] bits.
pub type Mixer<
    Width,
    Intermediate,
    Kernel,
    State,
    Groups,
    Heads,
    const BIAS: usize,
    const CONVOLUTION_BIAS: usize,
    const NORM_FIRST: bool,
    const LOWER: usize,
    const UPPER: usize,
> = recurrent::Mamba2<
    linear::Linear<
        HbmTensor<bf16, m![1], m![{ Symbol<Projected<Intermediate, Groups, State>> }, Width]>,
        [HbmTensor<bf16, m![1], m![{ Symbol<Projected<Intermediate, Groups, State>> }]>; BIAS],
    >,
    ClampedTimeStep<Linear<Width, Heads, 1>, LOWER, UPPER>,
    CausalConvolution<
        HbmTensor<bf16, m![1], m![{ Symbol<Channels<Intermediate, Groups, State>> }, 1, Kernel]>,
        [HbmTensor<bf16, m![1], m![{ Symbol<Channels<Intermediate, Groups, State>> }]>;
            CONVOLUTION_BIAS],
    >,
    SelectiveScan<HbmTensor<f32, m![1], m![Heads]>, HbmTensor<f32, m![1], m![Heads]>>,
    RmsNormGated<HbmTensor<bf16, m![1], m![Intermediate]>, Scalar<f32>, NORM_FIRST>,
    Linear<Intermediate, Width, BIAS>,
>;

pub type Linear<In, Out, const BIAS: usize = 0> =
    linear::Linear<HbmTensor<bf16, m![1], m![Out, In]>, [HbmTensor<bf16, m![1], m![Out]>; BIAS]>;

pub type State<Intermediate, Kernel, Recurrence, Groups, Heads, Head> = recurrent::Ssm<
    HbmTensor<
        f32,
        m![1],
        m![{ Symbol<ConvolutionWindow<Kernel>> }, { Symbol<Channels<Intermediate, Groups, Recurrence>> }],
    >,
    HbmTensor<f32, m![1], m![Heads, Head, Recurrence]>,
>;

/// The mixer's axes over rows of 768 features.
pub mod axis {
    use furiosa_opt_std::prelude::*;

    axes![
        Intermediate = 1536,
        Heads = 24,
        Head = 64,
        Groups = 1,
        State = 128,
        Kernel = 4,
        Vocabulary = 50288
    ];
}

/// `min(max(x, Lower), Upper)` with [`F32`] bounds, preserving any input chip mapping.
#[derive(DeviceSend, Transfer)]
pub struct Clamp<Lower, Upper>(pub PhantomData<(Lower, Upper)>);

impl<Lower, Upper> Clone for Clamp<Lower, Upper> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Lower, Upper> Copy for Clamp<Lower, Upper> {}

impl<Lower, Upper> Default for Clamp<Lower, Upper> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    S: M + 'static,
    Chips: M,
    const LOWER: usize,
    const UPPER: usize,
> Module<&HbmTensor<D, Chips, S>> for Clamp<F32<LOWER>, F32<UPPER>>
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        clamp(device, (input, F32::<LOWER>, F32::<UPPER>))
    }
}

/// Packed [gate, x, B, C] projection width.
#[derive(Clone, Debug)]
pub struct Projected<Intermediate, Groups, State>(PhantomData<(Intermediate, Groups, State)>);

impl<Intermediate: AxisName, Groups: AxisName, State: AxisName> AxisName
    for Projected<Intermediate, Groups, State>
{
    const NAME: Ident = Ident::new("Projected");
    const SIZE: usize = 2 * Intermediate::SIZE + 2 * Groups::SIZE * State::SIZE;
}

/// Packed x features followed by the grouped B and C state coefficients, which one causal
/// convolution convolves.
#[derive(Clone, Debug)]
pub struct Channels<Intermediate, Groups, State>(PhantomData<(Intermediate, Groups, State)>);

impl<Intermediate: AxisName, Groups: AxisName, State: AxisName> AxisName
    for Channels<Intermediate, Groups, State>
{
    const NAME: Ident = Ident::new("Channels");
    const SIZE: usize = Intermediate::SIZE + 2 * Groups::SIZE * State::SIZE;
}

/// Oldest-to-newest K-1 rows retained by a K-tap causal convolution.
#[derive(Clone, Debug)]
pub struct ConvolutionWindow<Kernel>(PhantomData<Kernel>);

impl<Kernel: AxisName> AxisName for ConvolutionWindow<Kernel> {
    const NAME: Ident = Ident::new("ConvolutionWindow");
    const SIZE: usize = Kernel::SIZE - 1;
}

/// SiLU gating and weighted RMS normalization, rounded once to BF16: HF's `MambaRMSNormGated`.
/// `NORM_FIRST` is a checkpoint's `norm_before_gate`.
#[derive(DeviceSend)]
pub struct RmsNormGated<Weight, Epsilon, const NORM_FIRST: bool> {
    /// Per-feature normalization multiplier.
    pub weight: Weight,
    /// FP32 scalar added to the mean square before taking its square root.
    pub epsilon: Epsilon,
}
