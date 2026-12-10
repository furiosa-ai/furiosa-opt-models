//! Mamba2, by published size: a size's [`Geometry`] is what its checkpoints declare, and its
//! [`Family`] refuses a value the size does not hold or a feature Mamba2 does not serve.
//!
//! - Every size's mixer is twice as wide as its rows, in heads of 64 features scanned over one
//!   group's 128-feature state, after a 4-tap causal convolution; no time step is clamped.
//! - The published size's head reads its embedding's table, and its residual rows stay in FP32.
//! - [`Model`] is the catalog's composition, over the [`Mamba2ForCausalLM`] template.

use super::mamba::{Body, Head};
use crate::Then;
use crate::models::decoder::recurrent::{Config, Geometry};
use crate::models::{
    Family, Scalar,
    config::{self, Enabled},
};
use crate::modules::recurrent::{Channels, Convolution, History, Projected, Projection};
use crate::modules::recurrent::{GateFirst, RmsNormGated};
use crate::modules::{language, recurrent, residual};
use crate::ops::attention::geometry;
use crate::ops::normalization::RmsNorm;
use crate::ops::{
    embedding::Lookup,
    linear::Affine,
    normalization::Rms,
    pointwise::{add::Add, cast::Convert as Cast, clamp::Clamp, softplus::Softplus},
    recurrent::SelectiveScan,
};
pub use crate::schedule::decoder::recurrent::MambaScheduledBlock as Block;
use crate::tensor::form::Weight;
use crate::tensor::memory::Memory;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::io;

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
    Order = GateFirst,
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
        Order,
        LOWER,
        UPPER,
    >,
    Head<Width, Vocabulary>,
>;

/// HF's default `time_step_limit`, which clamps no time step.
pub const TIME_STEP_LIMIT: [f32; 2] = [0.0, f32::INFINITY];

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
    Order = GateFirst,
    const LOWER: usize = { TIME_STEP_LIMIT[0].to_bits() as usize },
    const UPPER: usize = { TIME_STEP_LIMIT[1].to_bits() as usize },
> = Body<
    Then<Lookup<HbmTensor<bf16, m![1], m![Vocabulary, Width]>>, Cast<f32>>,
    [Layer<
        Width,
        Intermediate,
        Kernel,
        Recurrence,
        Groups,
        Heads,
        BIAS,
        CONVOLUTION_BIAS,
        Order,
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
    Order,
    const LOWER: usize,
    const UPPER: usize,
> = residual::Residual<
    (),
    Then<
        Then<Cast<bf16>, Norm<Width>>,
        Then<
            Mixer<
                Width,
                Intermediate,
                Kernel,
                State,
                Groups,
                Heads,
                BIAS,
                CONVOLUTION_BIAS,
                Order,
                LOWER,
                UPPER,
            >,
            Cast<f32>,
        >,
    >,
    Add,
>;

type Norm<Width> = Rms<HbmTensor<bf16, m![1], m![Width]>, Scalar>;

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
    Order,
    const LOWER: usize,
    const UPPER: usize,
> = recurrent::Mamba2<
    Projection<
        HbmTensor<bf16, m![1], m![{ Symbol<Projected<Intermediate, Groups, State>> }, Width]>,
        [HbmTensor<bf16, m![1], m![{ Symbol<Projected<Intermediate, Groups, State>> }]>; BIAS],
    >,
    Then<Linear<Width, Heads, 1>, Then<Softplus, Clamp<F32<LOWER>, F32<UPPER>>>>,
    Convolution<
        HbmTensor<bf16, m![1], m![{ Symbol<Channels<Intermediate, Groups, State>> }, 1, Kernel]>,
        [HbmTensor<bf16, m![1], m![{ Symbol<Channels<Intermediate, Groups, State>> }]>;
            CONVOLUTION_BIAS],
    >,
    SelectiveScan<HbmTensor<f32, m![1], m![Heads]>, HbmTensor<f32, m![1], m![Heads]>>,
    RmsNormGated<HbmTensor<bf16, m![1], m![Intermediate]>, Scalar, Order>,
    Linear<Intermediate, Width, BIAS>,
>;

pub type Linear<In, Out, const BIAS: usize = 0> =
    Affine<HbmTensor<bf16, m![1], m![Out, In]>, [HbmTensor<bf16, m![1], m![Out]>; BIAS]>;

pub type State<Intermediate, Kernel, Recurrence, Groups, Heads, Head> = recurrent::Ssm<
    HbmTensor<
        f32,
        m![1],
        m![{ Symbol<History<Kernel>> }, { Symbol<Channels<Intermediate, Groups, Recurrence>> }],
    >,
    HbmTensor<f32, m![1], m![Heads, Head, Recurrence]>,
>;

/// A published Mamba2 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// The mixer axes of the published size.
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

/// `layer_norm_epsilon` 1e-5, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-5_f32.to_bits() as usize;

impl Geometry for Size<"130m"> {
    const SIZE: &'static str = "130m";
    const FAMILY: &'static str = "mamba2";
    type Hidden = geometry::Hidden<768>;
    type Vocabulary = axis::Vocabulary;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> =
        RmsNorm<W, EPSILON, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;

    const LAYERS: usize = 24;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = true;
}

/// Family-specific fields of a Mamba2 checkpoint.
#[derive(Deserialize)]
pub struct Extra {
    num_heads: config::Size<axis::Heads>,
    #[serde(default)]
    head_dim: config::Size<axis::Head>,
    #[serde(default)]
    n_groups: Option<usize>,
    #[serde(default)]
    state_size: config::Size<axis::State>,
    #[serde(default)]
    rms_norm: Enabled,
    #[serde(default)]
    time_step_limit: Option<[serde_json::Number; 2]>,
}

impl<const N: &'static str> TryFrom<Config<Self, Extra>> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(hf: Config<Self, Extra>) -> io::Result<Self> {
        hf.check(false)?;
        let Extra {
            num_heads: config::Size { .. },
            head_dim: config::Size { .. },
            n_groups,
            state_size: config::Size { .. },
            rms_norm: Enabled,
            time_step_limit,
        } = hf.extra;
        config::compiled("n_groups", n_groups.unwrap_or(8), axis::Groups::SIZE)?;
        if let Some(bounds) = time_step_limit {
            let limit = bounds
                .each_ref()
                .map(|bound| bound.to_string().parse::<f32>().ok());
            config::compiled("time_step_limit", limit, TIME_STEP_LIMIT.map(Some))?;
        }
        Ok(Size)
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Config<Self, Extra>;
}

/// Source: vLLM `vllm/model_executor/models/mamba2.py`.
pub type Mamba2ForCausalLM<
    Embedding,
    Norm,
    InputProjection,
    Time,
    Convolution,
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
        recurrent::Mamba2<
            InputProjection,
            Time,
            Convolution,
            Recurrence,
            OutputGate,
            OutputProjection,
        >,
        Add,
    >; DEPTH],
    Norm,
    Head,
>;
