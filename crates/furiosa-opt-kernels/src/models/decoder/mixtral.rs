//! Mixtral: a decoder whose feed-forward routes each row to experts.
//!
//! - Each row goes to 2 of 8 SwiGLU experts, its top two router probabilities renormalized.

use crate::Module;
use crate::functional::F32;
use crate::functional::activation::elementwise::add;
use crate::functional::activation::elementwise::multiply::Multiply;
use crate::functional::activation::{Silu, swiglu};
use crate::functional::attention::{Attention, Strategy, geometry};
use crate::functional::embedding::scatter::Scatter;
use crate::functional::shape::Reshape;
use crate::models::decoder::ProjectedHeads;
use crate::modules::feedforward::experts::Experts;
use crate::modules::feedforward::moe::{Normalize, Reduce, TopK};
use crate::modules::language::Embedding;
use crate::modules::linear::Affine;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, feedforward, language};
use crate::primitives::hardware::layout::Single;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub type MixtralForCausalLM = language::Decoder<
    Embedding<Vocabulary, Hidden>,
    [PreNorm<
        attention::Cached<Qkv, Rotary<Head>, Scatter, (), Attend, Linear<QueryWidth, Hidden>>,
        feedforward::Routed<Router, ExpertMlp, Reduce>,
        Norm,
        add::Add,
    >; LAYERS],
    Norm,
    Linear<Hidden, Vocabulary>,
>;

pub type Body = MixtralForCausalLM::Body;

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

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-5_f32.to_bits() as usize;
