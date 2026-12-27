//! Mamba, by published size: a size's [`Geometry`] declares its dimensions and catalog
//! composition.
//!
//! - Every size's mixer is twice as wide as its rows, with a 16-feature state, a 4-tap causal
//!   convolution, and time steps projected through `ceil(hidden_size / 16)` features.
//! - Every size's head reads its embedding's table, and its residual rows stay in FP32.
//! - [`Model`] is the catalog's composition, over the [`MambaForCausalLM`] template.

use crate::Module;
pub use crate::models::Ids;
use crate::models::ScalarTensor;
use crate::modules::generic::{Layers, Unrolled};
use crate::modules::recurrent::Gate;
use crate::modules::recurrent::SelectiveScan;
use crate::modules::recurrent::{Convolution, Projection};
use crate::modules::{language, recurrent, residual};
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::cast::Convert as Cast;
use crate::ops::functional::activation::softplus::Softplus;
use crate::ops::functional::attention::geometry;
use crate::ops::functional::embedding::Lookup;
use crate::ops::functional::linear::Affine;
use crate::ops::functional::normalization::Rms;
use crate::ops::functional::normalization::RmsNorm;
use crate::tensor::Weight;
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// A published size of a recurrent decoder: its axes and the config values its type fixes.
pub trait Geometry {
    /// Features of a row: `hidden_size`.
    type Hidden: AxisName;
    /// Rows of the embedding and of the head as compiled: `vocab_size` tokens at most.
    type Vocabulary: AxisName;
    /// `num_hidden_layers` layers of `L`.
    type Layers<L>;
    /// A norm of `W` features of memory `X` with the size's `layer_norm_epsilon`.
    type Norm<W: AxisName, X: Memory>;

    /// The hub spelling of the size, as `"130m"`.
    const SIZE: &'static str;
    /// The model type whose classes the size is of, as `"mamba"`.
    const MODEL_TYPE: &'static str;
    /// `num_hidden_layers`.
    const LAYERS: usize;
    /// `layer_norm_epsilon`, as the bits of the FP32 nearest to it.
    const EPSILON: usize;
    /// `tie_word_embeddings`: the head reads the embedding's table.
    const TIED_EMBEDDINGS: bool;
}

/// A causal language model of size `G`: the backbone, then the head that reads its rows.
#[derive(DeviceSend)]
pub struct ForCausalLM<G: Geometry, Backbone, Head> {
    pub size: PhantomData<G>,
    pub backbone: Backbone,
    pub lm_head: Head,
}

pub type Model<
    Vocabulary,
    Width,
    Intermediate,
    Kernel,
    State,
    Rank,
    const LAYERS: usize,
    const BIAS: usize = 0,
    const CONVOLUTION_BIAS: usize = 1,
> = language::Readout<
    Decoder<Vocabulary, Width, Intermediate, Kernel, State, Rank, LAYERS, BIAS, CONVOLUTION_BIAS>,
    Head<Width, Vocabulary>,
>;

#[derive(DeviceSend)]
pub struct CastEmbedding<Embedding, Scalar = f32> {
    pub lookup: Embedding,
    pub scalar: PhantomData<Scalar>,
}

impl<I, Y, Z, Embedding, Scalar> Module<I> for CastEmbedding<Embedding, Scalar>
where
    Embedding: Module<I, Output = Y>,
    Cast<Scalar>: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, input: I) -> Z {
        let embedded = self.lookup.forward(&mut *device, input);
        Cast::<Scalar>::default().forward(device, &embedded)
    }
}

#[derive(DeviceSend)]
pub struct ResidualBranch<Norm, Mixer> {
    pub norm: Norm,
    pub mixer: Mixer,
}

impl<I, A, B, C, O, Norm, Mixer, Env, S> Module<(I, Env, S)> for ResidualBranch<Norm, Mixer>
where
    Cast<bf16>: Module<I, Output = A>,
    Norm: for<'a> Module<&'a A, Output = B>,
    Mixer: for<'b> Module<(&'b B, Env, S), Output = C>,
    Cast<f32>: for<'c> Module<&'c C, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, state): (I, Env, S)) -> O {
        let hidden = Cast::<bf16>::default().forward(&mut *device, input);
        let hidden = self.norm.forward(&mut *device, &hidden);
        let hidden = self.mixer.forward(&mut *device, (&hidden, env, state));
        Cast::<f32>::default().forward(device, &hidden)
    }
}

#[derive(DeviceSend)]
pub struct Selection<Rank, B, C> {
    pub rank: Rank,
    pub b: B,
    pub c: C,
}

impl<'x, X, Rank, B, C> Module<&'x X> for Selection<Rank, B, C>
where
    Rank: Module<&'x X>,
    B: Module<&'x X>,
    C: Module<&'x X>,
{
    type Output = (Rank::Output, B::Output, C::Output);

    fn forward(&self, device: &mut Device, input: &'x X) -> Self::Output {
        let rank = self.rank.forward(&mut *device, input);
        let b = self.b.forward(&mut *device, input);
        let c = self.c.forward(device, input);
        (rank, b, c)
    }
}

#[derive(DeviceSend)]
pub struct TimeStep<Projection> {
    pub projection: Projection,
}

impl<I, Y, Z, Projection> Module<I> for TimeStep<Projection>
where
    Projection: Module<I, Output = Y>,
    Softplus: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, input: I) -> Z {
        let projected = self.projection.forward(&mut *device, input);
        Softplus.forward(device, &projected)
    }
}

#[derive(DeviceSend)]
pub struct CastHead<Projection> {
    pub projection: Projection,
}

impl<I, A, B, O, Projection> Module<I> for CastHead<Projection>
where
    Cast<bf16>: Module<I, Output = A>,
    Projection: for<'a> Module<&'a A, Output = B>,
    Cast<f32>: for<'b> Module<&'b B, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = Cast::<bf16>::default().forward(&mut *device, input);
        let logits = self.projection.forward(&mut *device, &hidden);
        Cast::<f32>::default().forward(device, &logits)
    }
}

pub type Decoder<
    Vocabulary,
    Width,
    Intermediate,
    Kernel,
    State,
    Rank,
    const LAYERS: usize,
    const BIAS: usize = 0,
    const CONVOLUTION_BIAS: usize = 1,
> = Body<
    CastEmbedding<Lookup<HbmTensor<bf16, m![1], m![Vocabulary, Width]>>>,
    [Layer<Width, Intermediate, Kernel, State, Rank, BIAS, CONVOLUTION_BIAS>; LAYERS],
    Norm<Width>,
>;

/// Embeds the tokens, runs the layers unrolled, each with its own state, and normalizes.
pub type Body<Embedding, Collection, Norm> =
    language::Normalized<language::Backbone<Embedding, Layers<Collection, Unrolled>>, Norm>;

/// The cast and norm of the residual rows are composite, so they lead the branch: a residual's norm
/// place holds one norm.
type Layer<
    Width,
    Intermediate,
    Kernel,
    State,
    Rank,
    const BIAS: usize,
    const CONVOLUTION_BIAS: usize,
> = residual::Residual<
    (),
    ResidualBranch<
        Norm<Width>,
        Mixer<Width, Intermediate, Kernel, State, Rank, BIAS, CONVOLUTION_BIAS>,
    >,
    Add,
>;

pub type Norm<Width> = Rms<HbmTensor<bf16, m![1], m![Width]>, ScalarTensor>;

/// The time steps are `softplus(dt_proj(x_proj(x)))`, as HF's slow path computes them.
pub type Mixer<
    Width,
    Intermediate,
    Kernel,
    State,
    Rank,
    const BIAS: usize,
    const CONVOLUTION_BIAS: usize,
> = recurrent::Mamba<
    Projection<
        HbmTensor<bf16, m![1], m![2, Intermediate, Width]>,
        [HbmTensor<bf16, m![1], m![2, Intermediate]>; BIAS],
    >,
    Convolution<
        HbmTensor<bf16, m![1], m![Intermediate, 1, Kernel]>,
        [HbmTensor<bf16, m![1], m![Intermediate]>; CONVOLUTION_BIAS],
    >,
    Selection<Linear<Intermediate, Rank>, Linear<Intermediate, State>, Linear<Intermediate, State>>,
    TimeStep<Linear<Rank, Intermediate, 1>>,
    SelectiveScan<
        HbmTensor<f32, m![1], m![Intermediate, State]>,
        HbmTensor<f32, m![1], m![Intermediate]>,
    >,
    Gate,
    Linear<Intermediate, Width, BIAS>,
>;

pub type Linear<In, Out, const BIAS: usize = 0, D = bf16> =
    Affine<HbmTensor<D, m![1], m![Out, In]>, [HbmTensor<D, m![1], m![Out]>; BIAS]>;

pub type Head<Width, Vocabulary> = CastHead<Linear<Width, Vocabulary>>;

pub type Rows<Width, Count, D = bf16> = HbmTensor<D, m![1], m![Count, Width]>;

pub type State<Width, Kernel, Recurrence> = recurrent::Ssm<
    HbmTensor<f32, m![1], m![Width, Kernel]>,
    HbmTensor<f32, m![1], m![Width, Recurrence]>,
>;

/// A published Mamba checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// The axes every Mamba size shares, and those its rows' width fixes.
pub mod axis {
    use furiosa_opt_std::prelude::*;
    use std::marker::PhantomData;

    axes![State = 16, Kernel = 4, Vocabulary = 50280];

    /// Features of the mixer of rows of `H` features: `expand * hidden_size`, `expand` 2.
    #[derive(Clone, Debug)]
    pub struct Intermediate<H>(PhantomData<H>);

    impl<H: AxisName> AxisName for Intermediate<H> {
        const NAME: Ident = Ident::new("Intermediate");
        const SIZE: usize = 2 * H::SIZE;
    }

    /// Features the time steps of rows of `H` features are projected through: `time_step_rank`,
    /// Transformers' `auto`.
    #[derive(Clone, Debug)]
    pub struct Rank<H>(PhantomData<H>);

    impl<H: AxisName> AxisName for Rank<H> {
        const NAME: Ident = Ident::new("Rank");
        const SIZE: usize = H::SIZE.div_ceil(16);
    }
}

/// The norm of every Mamba size: `layer_norm_epsilon` 1e-5.
type MambaNorm<W, X> =
    RmsNorm<W, EPSILON, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;

const EPSILON: usize = 1e-5_f32.to_bits() as usize;

impl Geometry for Size<"130m"> {
    const SIZE: &'static str = "130m";
    const MODEL_TYPE: &'static str = "mamba";
    type Hidden = geometry::Hidden<768>;
    type Vocabulary = axis::Vocabulary;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = MambaNorm<W, X>;

    const LAYERS: usize = 24;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = true;
}

impl Geometry for Size<"370m"> {
    const SIZE: &'static str = "370m";
    const MODEL_TYPE: &'static str = "mamba";
    type Hidden = geometry::Hidden<1024>;
    type Vocabulary = axis::Vocabulary;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = MambaNorm<W, X>;

    const LAYERS: usize = 48;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = true;
}

impl Geometry for Size<"790m"> {
    const SIZE: &'static str = "790m";
    const MODEL_TYPE: &'static str = "mamba";
    type Hidden = geometry::Hidden<1536>;
    type Vocabulary = axis::Vocabulary;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = MambaNorm<W, X>;

    const LAYERS: usize = 48;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = true;
}

impl Geometry for Size<"1.4b"> {
    const SIZE: &'static str = "1.4b";
    const MODEL_TYPE: &'static str = "mamba";
    type Hidden = geometry::Hidden<2048>;
    type Vocabulary = axis::Vocabulary;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = MambaNorm<W, X>;

    const LAYERS: usize = 48;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = true;
}

impl Geometry for Size<"2.8b"> {
    const SIZE: &'static str = "2.8b";
    const MODEL_TYPE: &'static str = "mamba";
    type Hidden = geometry::Hidden<2560>;
    type Vocabulary = axis::Vocabulary;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = MambaNorm<W, X>;

    const LAYERS: usize = 64;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = true;
}

/// Source: vLLM `vllm/model_executor/models/mamba.py`.
pub type MambaForCausalLM<
    Embedding,
    Norm,
    InputProjection,
    Convolution,
    Selection,
    Time,
    Recurrence,
    OutputGate,
    OutputProjection,
    Add,
    Head,
    const DEPTH: usize,
> = language::Decoder<
    Embedding,
    [residual::Residual<
        Norm,
        recurrent::Mamba<
            InputProjection,
            Convolution,
            Selection,
            Time,
            Recurrence,
            OutputGate,
            OutputProjection,
        >,
        Add,
    >; DEPTH],
    Norm,
    Head,
>;
