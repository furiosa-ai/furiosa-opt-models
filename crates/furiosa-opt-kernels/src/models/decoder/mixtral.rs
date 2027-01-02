//! Mixtral: a decoder whose feed-forward routes each row to experts.
//!
//! - Each row goes to 2 of 8 SwiGLU experts, its top two router probabilities renormalized.

use crate::Module;
use crate::functional::activation::swiglu;
use crate::functional::attention::geometry;
use crate::functional::routing;
use crate::functional::routing::Probabilities;
use crate::functional::shape;
use crate::models::decoder::ProjectedHeads;
use crate::modules::activation::Silu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::{Add, Multiply};
use crate::modules::feedforward::experts::Experts;
use crate::modules::feedforward::moe::TopK;
use crate::modules::language::Embedding;
use crate::modules::linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, feedforward, language};
use crate::tensor::{layout::Single, memory::Transfer, prelude::*, scalar::F32};
use std::marker::PhantomData;

pub type MixtralForCausalLM = language::Decoder<
    Embedding<Vocabulary, Hidden>,
    [PreNorm<
        attention::Attention<Qkv, Attend, Linear<QueryWidth, Hidden>, "o_proj", Rotary<Head>>,
        ExpertMlp,
        Norm,
        Add,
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

impl<D: MaterializableScalar, Chips: M, Input: Cells, Logits, O, Hidden, Gate, Select>
    Module<&HbmTensor<D, Chips, Input>> for TopKRouter<Hidden, Gate, Select>
where
    Hidden: AxisName,
    Gate: for<'r> Module<&'r HbmTensor<D, Chips, m![Single, Hidden]>, Output = Logits>,
    Select: for<'l> Module<&'l Logits, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, Input>) -> O {
        let row: HbmTensor<D, Chips, m![Single, Hidden]> = shape::reshape(&mut *device, input);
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

impl<
    D: MaterializableScalar,
    Chips: M,
    Input: Cells,
    Logits,
    Indices,
    Weights,
    Normalized,
    Hidden,
    Gate,
    Select,
> Module<&HbmTensor<D, Chips, Input>> for NormalizedRouter<Hidden, Gate, Select>
where
    Hidden: AxisName,
    Gate: for<'r> Module<&'r HbmTensor<D, Chips, m![Single, Hidden]>, Output = Logits>,
    Select: for<'l> Module<&'l Logits, Output = (Indices, Weights)>,
    Renormalize: Module<Weights, Output = Normalized>,
{
    type Output = (Indices, Normalized);

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, Chips, Input>,
    ) -> (Indices, Normalized) {
        let row: HbmTensor<D, Chips, m![Single, Hidden]> = shape::reshape(&mut *device, input);
        let logits = self.gate.forward(&mut *device, &row);
        let (indices, weights) = self.select.forward(&mut *device, &logits);
        let weights = Renormalize.forward(device, weights);
        (indices, weights)
    }
}

#[derive(DeviceSend)]
pub struct RowHead<Hidden, Vocabulary, Matrix> {
    pub matrix: Matrix,
    pub axes: PhantomData<(Hidden, Vocabulary)>,
}

impl<
    D: MaterializableScalar,
    OutD: Scalar,
    Chips: M,
    Input: Cells,
    OutLayout: Cells,
    Hidden,
    Vocabulary,
    Matrix,
> Module<&HbmTensor<D, Chips, Input>> for RowHead<Hidden, Vocabulary, Matrix>
where
    Hidden: AxisName,
    Vocabulary: AxisName,
    Matrix: for<'r> Module<
            &'r HbmTensor<D, Chips, m![Single, Hidden]>,
            Output = HbmTensor<OutD, Chips, OutLayout>,
        >,
{
    type Output = HbmTensor<OutD, Chips, m![Vocabulary]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, Input>) -> Self::Output {
        let row: HbmTensor<D, Chips, m![Single, Hidden]> = shape::reshape(&mut *device, input);
        let logits = self.matrix.forward(&mut *device, &row);
        shape::reshape(device, logits)
    }
}

type Projection<Width, Count> = ProjectedHeads<Linear<Hidden, Width>, m![Count, Head]>;

type Linear<I, O> = linear::Linear<HbmTensor<bf16, m![1], m![O, I]>, ()>;

type Attend = DotProduct<PhantomData<(Heads, Groups, Head)>, F32<{ geometry::scale(Head::SIZE) }>>;

type Router = NormalizedRouter<Hidden, Gate, TopK<ExpertCount, Selected>>;

type Gate = linear::Linear<
    HbmTensor<bf16, m![1], m![ExpertCount, Hidden]>,
    [HbmTensor<bf16, m![1], m![ExpertCount]>; 0],
>;

type ExpertMlp = feedforward::ExpertMlp<
    Experts<Hidden, Intermediate, EXPERTS>,
    Silu,
    Experts<Hidden, Intermediate, EXPERTS>,
    Multiply,
    Experts<Intermediate, Hidden, EXPERTS>,
    Router,
>;

type Norm = RmsNorm<Hidden, F32<EPSILON>>;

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

/// Divide each row's selected probabilities by their FP32 sum.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct Renormalize;

impl<R: AxisName, K: AxisName, C: M> Module<Probabilities<R, K, C>> for Renormalize {
    type Output = Probabilities<R, K, C>;

    fn forward(&self, device: &mut Device, probabilities: Probabilities<R, K, C>) -> Self::Output {
        routing::normalize(device, probabilities)
    }
}
