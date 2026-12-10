//! Mamba, by published size: a size's [`Geometry`] is what its checkpoints declare, and its
//! [`Family`] refuses a value the size does not hold or a feature Mamba does not serve.
//!
//! - Every size's mixer is twice as wide as its rows, with a 16-feature state, a 4-tap causal
//!   convolution, and time steps projected through `ceil(hidden_size / 16)` features.
//! - Every size's head reads its embedding's table, and its residual rows stay in FP32.
//! - [`Model`] is the catalog's composition, over the [`MambaForCausalLM`] template.

pub use crate::models::Ids;
use crate::models::decoder::recurrent::{Config, Geometry};
use crate::models::{
    Family, Scalar,
    config::{self, Auto},
};
use crate::modules::recurrent::Gate;
use crate::modules::recurrent::{Convolution, Projection};
use crate::modules::{language, recurrent, residual};
use crate::ops::attention::geometry;
use crate::ops::normalization::RmsNorm;
use crate::ops::{
    embedding::Lookup,
    linear::Affine,
    normalization::Rms,
    pointwise::{add::Add, cast::Convert as Cast, softplus::Softplus},
    recurrent::SelectiveScan,
};
pub use crate::schedule::decoder::recurrent::MambaScheduledBlock as Block;
use crate::tensor::form::Weight;
use crate::tensor::memory::Memory;
use crate::{Fork, Layers, Then, Unrolled};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::io;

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
    Then<Lookup<HbmTensor<bf16, m![1], m![Vocabulary, Width]>>, Cast<f32>>,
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
    Then<
        Then<Cast<bf16>, Norm<Width>>,
        Then<Mixer<Width, Intermediate, Kernel, State, Rank, BIAS, CONVOLUTION_BIAS>, Cast<f32>>,
    >,
    Add,
>;

pub type Norm<Width> = Rms<HbmTensor<bf16, m![1], m![Width]>, Scalar>;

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
    Fork<(
        Linear<Intermediate, Rank>,
        Linear<Intermediate, State>,
        Linear<Intermediate, State>,
    )>,
    Then<Linear<Rank, Intermediate, 1>, Softplus>,
    SelectiveScan<
        HbmTensor<f32, m![1], m![Intermediate, State]>,
        HbmTensor<f32, m![1], m![Intermediate]>,
    >,
    Gate,
    Linear<Intermediate, Width, BIAS>,
>;

pub type Linear<In, Out, const BIAS: usize = 0, D = bf16> =
    Affine<HbmTensor<D, m![1], m![Out, In]>, [HbmTensor<D, m![1], m![Out]>; BIAS]>;

pub type Head<Width, Vocabulary> = Then<Cast<bf16>, Then<Linear<Width, Vocabulary>, Cast<f32>>>;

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

macro_rules! sizes {
    ($($size:literal: $hidden:literal x $layers:literal;)+) => {$(
        impl Geometry for Size<$size> {
            const SIZE: &'static str = $size;
            const FAMILY: &'static str = "mamba";
            type Hidden = geometry::Hidden<$hidden>;
            type Vocabulary = axis::Vocabulary;
            type Layers<L> = [L; $layers];
            type Norm<W: AxisName, X: Memory> = MambaNorm<W, X>;

            const LAYERS: usize = $layers;
            const EPSILON: usize = EPSILON;
            const TIED_EMBEDDINGS: bool = true;
        }
    )+};
}

sizes! {
    "130m": 768 x 24;
    "370m": 1024 x 48;
    "790m": 1536 x 48;
    "1.4b": 2048 x 48;
    "2.8b": 2560 x 64;
}

/// Family-specific fields of a Mamba checkpoint.
#[derive(Deserialize)]
#[serde(bound = "G: Geometry")]
pub struct Extra<G: Geometry> {
    #[serde(default)]
    state_size: config::Size<axis::State>,
    #[serde(default)]
    time_step_rank: Auto<axis::Rank<G::Hidden>>,
}

impl<const N: &'static str> TryFrom<Config<Self, Extra<Self>>> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(hf: Config<Self, Extra<Self>>) -> io::Result<Self> {
        hf.check(true)?;
        let Extra {
            state_size: config::Size { .. },
            time_step_rank: Auto { .. },
        } = hf.extra;
        Ok(Size)
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Config<Self, Extra<Self>>;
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
