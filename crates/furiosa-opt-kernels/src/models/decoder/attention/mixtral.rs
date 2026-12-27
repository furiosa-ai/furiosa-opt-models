//! Mixtral, by published size: a size's [`Geometry`] declares its dimensions and catalog
//! composition.
//!
//! - Every size routes each row to 2 of 8 SwiGLU experts, the row's top two router probabilities
//!   renormalized.
//! - [`Model`] is the catalog's composition, over the [`DbrxForCausalLM`] template.

use crate::Module;
use crate::models::decoder::ProjectedHeads;
use crate::models::decoder::attention::{Geometry, Qwen2ForCausalLM};
use crate::modules::feedforward::moe::Normalize;
use crate::modules::feedforward::moe::Reduce;
use crate::modules::feedforward::moe::TopK;
use crate::modules::{attention, feedforward};
use crate::ops::functional::attention::Attention;
use crate::ops::functional::embedding;
use crate::ops::functional::index::scatter::Scatter;
use crate::ops::functional::pointwise::activation::Silu;
use crate::ops::functional::pointwise::add;
use crate::ops::functional::pointwise::multiply::Multiply;
use crate::ops::functional::rotary::Rotary;
use crate::ops::functional::swiglu;
use crate::ops::functional::{
    attention::geometry,
    linear::{Affine, Experts},
    normalization::RmsNorm,
};
use crate::specialize::attention::Strategy;
use crate::tensor::form::Weight;
use crate::tensor::mapping::Reshape;
use crate::tensor::memory::Memory;
use crate::tensor::{axis::Single, scalar::F32};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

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

#[derive(DeviceSend)]
pub struct TopKRouter<Hidden, Gate, Select> {
    pub gate: Gate,
    pub select: Select,
    pub hidden: PhantomData<Hidden>,
}

impl<I, Row, Logits, O, Hidden, Gate, Select> Module<I> for TopKRouter<Hidden, Gate, Select>
where
    Hidden: AxisName,
    Reshape<m![Single, Hidden]>: Module<I, Output = Row>,
    Gate: for<'r> Module<&'r Row, Output = Logits>,
    Select: for<'l> Module<&'l Logits, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let row = Reshape::<m![Single, Hidden]>::default().forward(&mut *device, input);
        let logits = self.gate.forward(&mut *device, &row);
        self.select.forward(device, &logits)
    }
}

#[derive(DeviceSend)]
pub struct NormalizedRouter<Hidden, Gate, Select> {
    pub gate: Gate,
    pub select: Select,
    pub hidden: PhantomData<Hidden>,
}

impl<I, Row, Logits, Indices, Weights, Normalized, Hidden, Gate, Select> Module<I>
    for NormalizedRouter<Hidden, Gate, Select>
where
    Hidden: AxisName,
    Reshape<m![Single, Hidden]>: Module<I, Output = Row>,
    Gate: for<'r> Module<&'r Row, Output = Logits>,
    Select: for<'l> Module<&'l Logits, Output = (Indices, Weights)>,
    Normalize: Module<Weights, Output = Normalized>,
{
    type Output = (Indices, Normalized);

    fn forward(&self, device: &mut Device, input: I) -> (Indices, Normalized) {
        let row = Reshape::<m![Single, Hidden]>::default().forward(&mut *device, input);
        let logits = self.gate.forward(&mut *device, &row);
        let (indices, weights) = self.select.forward(&mut *device, &logits);
        let weights = Normalize.forward(device, weights);
        (indices, weights)
    }
}

#[derive(DeviceSend)]
pub struct RowHead<Hidden, Vocabulary, Matrix> {
    pub matrix: Matrix,
    pub axes: PhantomData<(Hidden, Vocabulary)>,
}

impl<I, Row, Logits, O, Hidden, Vocabulary, Matrix> Module<I>
    for RowHead<Hidden, Vocabulary, Matrix>
where
    Hidden: AxisName,
    Vocabulary: AxisName,
    Reshape<m![Single, Hidden]>: Module<I, Output = Row>,
    Matrix: for<'r> Module<&'r Row, Output = Logits>,
    Reshape<m![Vocabulary]>: Module<Logits, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let row = Reshape::<m![Single, Hidden]>::default().forward(&mut *device, input);
        let logits = self.matrix.forward(&mut *device, &row);
        Reshape::<m![Vocabulary]>::default().forward(device, logits)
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
