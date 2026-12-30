//! OLMoE: a decoder whose feed-forward routes each row to experts.
//!
//! - Queries and keys are normalized over their whole projection width, and each row goes to 8 of
//!   64 SwiGLU experts, weighed by their router probabilities as they are.

use crate::Module;
use crate::functional::F32;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::activation::elementwise::multiply::Multiply;
use crate::functional::activation::{Silu, swiglu};
use crate::functional::attention::{Attention, Strategy, geometry};
use crate::functional::embedding::Embedding;
use crate::functional::embedding::scatter::Scatter;
use crate::functional::normalization::RmsNorm;
use crate::functional::rotary::Rotary;
use crate::functional::shape::Reshape;
use crate::models::decoder::ProjectedHeads;
use crate::models::decoder::mixtral::{RowHead, TopKRouter};
use crate::modules::feedforward::experts::Experts;
use crate::modules::feedforward::moe::{Reduce, TopK};
use crate::modules::linear::Affine;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, feedforward, language};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub type OlmoeForCausalLM = language::Decoder<
    Embedding<Vocabulary, Hidden>,
    [PreNorm<
        attention::Cached<Qkv, Rotary<Head>, Scatter, (), Attend, Linear<QueryWidth, Hidden>>,
        feedforward::Routed<Router, ExpertMlp, Reduce>,
        Norm,
        Add,
    >; LAYERS],
    Norm,
    HeadProjection,
>;

pub type Body = OlmoeForCausalLM::Body;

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

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-5_f32.to_bits() as usize;
