//! Mixtral, by published size: a size's [`Geometry`] is what its checkpoints declare, and its
//! [`Config`] refuses a value the size does not hold or a feature Mixtral does not serve.
//!
//! - Every size routes each row to 2 of 8 SwiGLU experts, the row's top two router probabilities
//!   renormalized.
//! - [`Model`] is the catalog's composition, over the [`DbrxForCausalLM`] template.

use crate::Module;
use crate::load::Load;
use crate::models::decoder::ProjectedHeads;
use crate::models::decoder::attention::{Chunks, Geometry, Qwen2ForCausalLM};
use crate::models::{Family, config};
use crate::modules::feedforward::moe::Normalize;
use crate::modules::feedforward::moe::Reduce;
use crate::modules::feedforward::moe::TopK;
use crate::modules::{attention, feedforward};
use crate::ops::attention::Attention;
use crate::ops::embedding;
use crate::ops::index::scatter::Scatter;
use crate::ops::pointwise::activation::Silu;
use crate::ops::pointwise::add;
use crate::ops::pointwise::multiply::Multiply;
use crate::ops::rotary::Rotary;
use crate::ops::swiglu;
use crate::ops::{
    attention::{geometry, gqa::Cache},
    linear::{Affine, Experts},
    normalization::RmsNorm,
};
use crate::specialize::attention::Strategy;
use crate::tensor::form::Weight;
use crate::tensor::mapping::Reshape;
use crate::tensor::memory::Memory;
use crate::tensor::{axis::Single, scalar::F32};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::{io, marker::PhantomData};

pub type Model = DbrxForCausalLM<
    embedding::Embedding<Vocabulary, Hidden>,
    Qkv,
    Rotary<Head>,
    Scatter,
    (),
    Attend,
    Linear<QueryWidth, Hidden>,
    Router,
    ExpertMlp,
    Reduce,
    Norm,
    add::Add,
    Linear<Hidden, Vocabulary>,
    LAYERS,
>;

pub type Body = Model::Body;

type Qkv = attention::Projection<
    Projection<QueryWidth, Queries>,
    Projection<KvWidth, Heads>,
    Projection<KvWidth, Heads>,
>;

#[derive(DeviceSend, Load)]
pub struct TopKRouter<Hidden, Gate, Select> {
    #[load(rename = "")]
    pub gate: Gate,
    #[load(rename = "")]
    pub select: Select,
    hidden: PhantomData<Hidden>,
}

impl<'s, I, Row, Logits, O, ReshapeState, GateState, SelectState, Hidden, Gate, Select, Env: Copy>
    Module<I, Env, &'s mut ((ReshapeState, GateState), SelectState)>
    for TopKRouter<Hidden, Gate, Select>
where
    Hidden: AxisName,
    Reshape<m![Single, Hidden]>: Module<I, Env, &'s mut ReshapeState, Output = Row>,
    Gate: for<'r> Module<&'r Row, Env, &'s mut GateState, Output = Logits>,
    Select: for<'l> Module<&'l Logits, Env, &'s mut SelectState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((reshape, gate), select): &'s mut ((ReshapeState, GateState), SelectState),
        input: I,
    ) -> O {
        let row =
            Reshape::<m![Single, Hidden]>::default().forward(&mut *device, env, reshape, input);
        let logits = self.gate.forward(&mut *device, env, gate, &row);
        self.select.forward(device, env, select, &logits)
    }
}

#[derive(DeviceSend, Load)]
pub struct NormalizedRouter<Hidden, Gate, Select> {
    #[load(rename = "")]
    pub gate: Gate,
    #[load(rename = "")]
    pub select: Select,
    hidden: PhantomData<Hidden>,
}

impl<
    's,
    I,
    Row,
    Logits,
    Indices,
    Weights,
    Normalized,
    ReshapeState,
    GateState,
    SelectState,
    NormalizeState,
    Hidden,
    Gate,
    Select,
    Env: Copy,
>
    Module<
        I,
        Env,
        &'s mut (
            ((ReshapeState, GateState), SelectState),
            ((), NormalizeState),
        ),
    > for NormalizedRouter<Hidden, Gate, Select>
where
    Hidden: AxisName,
    Reshape<m![Single, Hidden]>: Module<I, Env, &'s mut ReshapeState, Output = Row>,
    Gate: for<'r> Module<&'r Row, Env, &'s mut GateState, Output = Logits>,
    Select: for<'l> Module<&'l Logits, Env, &'s mut SelectState, Output = (Indices, Weights)>,
    Normalize: Module<Weights, Env, &'s mut NormalizeState, Output = Normalized>,
{
    type Output = (Indices, Normalized);

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (((reshape, gate), select), ((), normalize)): &'s mut (
            ((ReshapeState, GateState), SelectState),
            ((), NormalizeState),
        ),
        input: I,
    ) -> (Indices, Normalized) {
        let row =
            Reshape::<m![Single, Hidden]>::default().forward(&mut *device, env, reshape, input);
        let logits = self.gate.forward(&mut *device, env, gate, &row);
        let (indices, weights) = self.select.forward(&mut *device, env, select, &logits);
        let weights = Normalize.forward(device, env, normalize, weights);
        (indices, weights)
    }
}

#[derive(DeviceSend, Load)]
pub struct RowHead<Hidden, Vocabulary, Matrix> {
    #[load(rename = "")]
    pub matrix: Matrix,
    axes: PhantomData<(Hidden, Vocabulary)>,
}

impl<
    's,
    I,
    Row,
    Logits,
    O,
    ReshapeInState,
    MatrixState,
    ReshapeOutState,
    Hidden,
    Vocabulary,
    Matrix,
    Env: Copy,
> Module<I, Env, &'s mut ((ReshapeInState, MatrixState), ReshapeOutState)>
    for RowHead<Hidden, Vocabulary, Matrix>
where
    Hidden: AxisName,
    Vocabulary: AxisName,
    Reshape<m![Single, Hidden]>: Module<I, Env, &'s mut ReshapeInState, Output = Row>,
    Matrix: for<'r> Module<&'r Row, Env, &'s mut MatrixState, Output = Logits>,
    Reshape<m![Vocabulary]>: Module<Logits, Env, &'s mut ReshapeOutState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((reshape_in, matrix), reshape_out): &'s mut (
            (ReshapeInState, MatrixState),
            ReshapeOutState,
        ),
        input: I,
    ) -> O {
        let row =
            Reshape::<m![Single, Hidden]>::default().forward(&mut *device, env, reshape_in, input);
        let logits = self.matrix.forward(&mut *device, env, matrix, &row);
        Reshape::<m![Vocabulary]>::default().forward(device, env, reshape_out, logits)
    }
}

type Projection<Width, Count> = ProjectedHeads<Linear<Hidden, Width>, m![Count, Head]>;

type Linear<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, ()>;

type Attend = Attention<
    PhantomData<(Heads, Groups, Head)>,
    F32<{ geometry::scale(Head::SIZE) }>,
    { Strategy::Windows },
>;

type Router = NormalizedRouter<Hidden, Gate, TopK<ExpertCount, Selected>>;

type Gate = Affine<
    HbmTensor<bf16, m![1], m![ExpertCount, Hidden]>,
    [HbmTensor<bf16, m![1], m![ExpertCount]>; 0],
>;

type ExpertMlp = feedforward::ExpertMlp<
    Experts<Hidden, Intermediate, EXPERTS>,
    Silu,
    Experts<Hidden, Intermediate, EXPERTS>,
    Multiply,
    Experts<Intermediate, Hidden, EXPERTS>,
>;

type Norm = RmsNorm<Hidden, EPSILON>;

pub const LAYERS: usize = 32;
pub const EXPERTS: usize = 8;

pub type Hidden = geometry::Hidden<4096>;
pub type Intermediate = swiglu::Intermediate<14336>;
pub type QueryWidth = geometry::QueryWidth<4096>;
axes![KvWidth = 1024, Head = 128, KvHeads = 8];
pub type Heads = KvHeads;
pub type Groups = geometry::QueryGroups<4>;

axes![Queries = 32, Vocabulary = 32000];

#[derive(Clone, Debug)]
pub struct ExpertCount;

impl AxisName for ExpertCount {
    const NAME: Ident = Ident::new("ExpertCount");
    const SIZE: usize = EXPERTS;
}

axes![Selected = 2];

/// A published Mixtral checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-5_f32.to_bits() as usize;

impl Geometry for Size<"8x7B"> {
    const SIZE: &'static str = "8x7B";
    const MODEL_TYPE: &'static str = "mixtral";
    type Queries = QueryWidth;
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = Groups;
    type Head = Head;
    type Layers<L> = [L; LAYERS];
    type Norm<W: AxisName, X: Memory> =
        RmsNorm<W, EPSILON, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;

    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

/// What a Mixtral checkpoint's config declares that its size fixes, and the features Mixtral does
/// not serve.
#[derive(Deserialize)]
pub struct Config {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    num_local_experts: usize,
    num_experts_per_tok: usize,
    vocab_size: usize,
    rms_norm_eps: f64,
    max_position_embeddings: usize,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(flatten, deserialize_with = "config::flattened")]
    _rotary: config::decoder::Rotary,
}

/// A config is of a size when it declares the size's values, at most its compiled vocabulary rows
/// and context, and none of the features Mixtral does not serve.
impl<const N: &'static str> TryFrom<Config> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(config: Config) -> io::Result<Self> {
        let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
        let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
        let heads = <Self as Geometry>::KvHeads::SIZE;
        let head = <Self as Geometry>::Head::SIZE;
        let fixed = [
            (
                "hidden_size",
                config.hidden_size,
                <Self as Geometry>::Hidden::SIZE,
            ),
            (
                "intermediate_size",
                config.intermediate_size,
                <Self as Geometry>::Intermediate::SIZE,
            ),
            ("num_hidden_layers", config.num_hidden_layers, Self::LAYERS),
            ("num_key_value_heads", config.num_key_value_heads, heads),
            (
                "num_attention_heads",
                config.num_attention_heads,
                heads * <Self as Geometry>::Groups::SIZE,
            ),
            ("head_dim", config.head_dim.unwrap_or(head), head),
            (
                "num_local_experts",
                config.num_local_experts,
                ExpertCount::SIZE,
            ),
            (
                "num_experts_per_tok",
                config.num_experts_per_tok,
                Selected::SIZE,
            ),
        ];
        if let Some((key, declared, held)) = fixed
            .into_iter()
            .find(|(_, declared, held)| declared != held)
        {
            return Err(invalid(format!(
                "{key}: {declared}, the size {N} holds {held}"
            )));
        }
        let rows = <Self as Geometry>::Vocabulary::SIZE;
        if !(1..=rows).contains(&config.vocab_size) {
            return Err(invalid(format!(
                "vocab_size: {}, the size compiles {rows} rows",
                config.vocab_size
            )));
        }
        if (config.rms_norm_eps as f32).to_bits() as usize != Self::EPSILON {
            return Err(invalid(format!(
                "rms_norm_eps: {}, another than the size's",
                config.rms_norm_eps
            )));
        }
        if config.tie_word_embeddings != Self::TIED_EMBEDDINGS {
            return Err(invalid(format!(
                "tie_word_embeddings: {}, the size ties: {}",
                config.tie_word_embeddings,
                Self::TIED_EMBEDDINGS
            )));
        }
        let context = Chunks::SIZE * Cache::SIZE;
        if config.max_position_embeddings > context {
            return Err(unsupported(&format!(
                "max_position_embeddings: past the compiled context of {context}"
            )));
        }
        match (
            config.hidden_act.as_deref().unwrap_or("silu"),
            config.sliding_window,
        ) {
            ("silu", None) => Ok(Size),
            ("silu", Some(_)) => Err(unsupported(
                "sliding_window: Mixtral attends the whole history",
            )),
            (_, _) => Err(unsupported("hidden_act: Mixtral's experts gate with SiLU")),
        }
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Config;
}

/// Source: vLLM `vllm/model_executor/models/dbrx.py`.
pub type DbrxForCausalLM<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Router,
    Experts,
    Weighting,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = Qwen2ForCausalLM<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    feedforward::Routed<Router, Experts, Weighting>,
    Norm,
    Add,
    Head,
    DEPTH,
>;
