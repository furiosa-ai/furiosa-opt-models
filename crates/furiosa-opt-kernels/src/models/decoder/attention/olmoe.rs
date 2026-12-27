//! OLMoE, by published size: a size's [`Geometry`] declares its dimensions and catalog
//! composition.
//!
//! - Every size normalizes its queries and keys over their whole projection width, and routes each
//!   row to 8 of 64 SwiGLU experts, weighed by their router probabilities as they are.
//! - [`Model`] is the catalog's composition, over the [`DbrxForCausalLM`] template.

use crate::Module;
use crate::models::decoder::ProjectedHeads;
use crate::models::decoder::attention::{
    Geometry,
    mixtral::{DbrxForCausalLM, RowHead, TopKRouter},
};
use crate::modules::feedforward::moe::Reduce;
use crate::modules::feedforward::moe::TopK;
use crate::modules::{attention, feedforward};
use crate::ops::functional::attention::Attention;
use crate::ops::functional::embedding::Embedding;
use crate::ops::functional::index::scatter::Scatter;
use crate::ops::functional::pointwise::activation::Silu;
use crate::ops::functional::pointwise::add::Add;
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
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub type Model = DbrxForCausalLM<
    Embedding<Vocabulary, Hidden>,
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
    Add,
    HeadProjection,
    LAYERS,
>;

pub type Body = Model::Body;

type Qkv = attention::Projection<
    NormalizedProjection<QueryWidth, Queries>,
    NormalizedProjection<KvWidth, Heads>,
    Projection<KvWidth, Heads>,
>;

#[derive(DeviceSend)]
pub struct NormalizedHeads<Linear, Norm, View> {
    pub linear: Linear,
    pub norm: Norm,
    pub view: PhantomData<View>,
}

impl<I, Projected, Normalized, O, Linear, Norm, View> Module<I>
    for NormalizedHeads<Linear, Norm, View>
where
    Linear: Module<I, Output = Projected>,
    Norm: for<'p> Module<&'p Projected, Output = Normalized>,
    Reshape<View>: Module<Normalized, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let projected = self.linear.forward(&mut *device, input);
        let normalized = self.norm.forward(&mut *device, &projected);
        Reshape::<View>::default().forward(device, normalized)
    }
}

type NormalizedProjection<Width, Count> =
    NormalizedHeads<Linear<Hidden, Width>, RmsNorm<Width, EPSILON>, m![Count, Head]>;

type Linear<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, ()>;

type Projection<Width, Count> = ProjectedHeads<Linear<Hidden, Width>, m![Count, Head]>;

type Attend = Attention<
    PhantomData<(Heads, Groups, Head)>,
    F32<{ geometry::scale(Head::SIZE) }>,
    { Strategy::Windows },
>;

type Router = TopKRouter<Hidden, Gate, TopK<ExpertCount, Selected>>;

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

type HeadProjection = RowHead<Hidden, Vocabulary, HeadMatrix>;

type HeadMatrix = Affine<
    HbmTensor<bf16, m![1], m![Vocabulary, Hidden]>,
    [HbmTensor<bf16, m![1], m![Vocabulary]>; 0],
>;

pub const LAYERS: usize = 16;
pub const EXPERTS: usize = 64;

pub type Hidden = geometry::Hidden<2048>;
pub type Intermediate = swiglu::Intermediate<1024>;
pub type QueryWidth = geometry::QueryWidth<2048>;

axes![KvWidth = 2048, Head = 128];

#[derive(Clone, Debug)]
pub struct Heads;

impl AxisName for Heads {
    const NAME: Ident = Ident::new("KvHeads");
    const SIZE: usize = 16;
}

pub type Groups = geometry::QueryGroups<1>;

axes![Queries = 16, Vocabulary = 50304];

#[derive(Clone, Debug)]
pub struct ExpertCount;

impl AxisName for ExpertCount {
    const NAME: Ident = Ident::new("ExpertCount");
    const SIZE: usize = EXPERTS;
}

axes![Selected = 8];

/// A published OLMoE checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-5_f32.to_bits() as usize;

impl Geometry for Size<"1B-7B"> {
    const SIZE: &'static str = "1B-7B";
    const MODEL_TYPE: &'static str = "olmoe";
    type Queries = QueryWidth;
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = Heads;
    type Groups = Groups;
    type Head = Head;
    type Layers<L> = [L; LAYERS];
    type Norm<W: AxisName, X: Memory> =
        RmsNorm<W, EPSILON, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;

    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}
