//! The CLIP text encoder with caller-owned visibility, intermediate features and a pooling readout.

use super::QuickGelu;
use crate::Module;
use crate::functional::attention::table::Offset;
use crate::functional::embedding::embedding;
use crate::functional::embedding::gather::RowStorage;
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::models::encoder::{NormalizedEncoder, TappedStack};
use crate::modules::attention::dot_product;
use crate::modules::elementwise::Add;
use crate::modules::normalization::LayerNorm;
use crate::modules::{attention, feedforward, language, linear, transformer};
use crate::tensor::layout::Single;
use crate::tensor::memory::{Ids, Rows};
use crate::tensor::prelude::*;
use crate::tensor::scalar::Scalar;
use std::marker::PhantomData;

/// Text encoder with caller-selected row pooling and an optional projection.
pub type Encoder<Body, Project> = language::Pooler<Body, Pool<Project>>;

/// Token and absolute-position embedding followed by normalized text encoder layers.
pub type Text<
    Vocabulary,
    Positions,
    Width,
    Intermediate,
    Heads,
    const LAYERS: usize,
    A = QuickGelu,
> = Body<
    Embeddings<Vocabulary, Positions, Width>,
    [Layer<Width, Intermediate, Heads, A>; LAYERS],
    FinalNorm<Width>,
>;

/// Final layer normalization consuming owned text feature rows.
#[derive(DeviceSend)]
pub struct FinalNorm<Width: AxisName>(pub Norm<Width>);

impl<Width: AxisName, Count: AxisName> Module<Rows<f32, Count, Width>> for FinalNorm<Width>
where
    Norm<Width>: for<'x> Module<&'x Rows<f32, Count, Width>, Output = Rows<f32, Count, Width>>,
{
    type Output = Rows<f32, Count, Width>;

    fn forward(&self, device: &mut Device, input: Rows<f32, Count, Width>) -> Self::Output {
        self.0.forward(device, &input)
    }
}

/// Embedding, encoder layers and final normalization with caller-owned feature captures.
pub type Body<Embedding, Layers, Norm> = TappedStack<Embedding, Layers, Norm>;

/// The layers' attention reads the operands' bias in its context.
impl<'b, Embedding, Layer, Norm, Width: AxisName, Count: AxisName, const LAYERS: usize>
    Module<&'b mut Operands<Width, Count, LAYERS>> for Body<Embedding, [Layer; LAYERS], Norm>
where
    Embedding: for<'x> Module<(&'x Ids<Count>, &'x Ids<Count>), Output = Rows<f32, Count, Width>>,
    Layer: for<'c> Module<
            (
                Rows<f32, Count, Width>,
                &'c (&'static (), (), &'b Bias<Count>),
            ),
            Output = Rows<f32, Count, Width>,
        >,
    Norm: Module<Rows<f32, Count, Width>, Output = Rows<f32, Count, Width>>,
{
    type Output = Rows<f32, Count, Width>;

    fn forward(
        &self,
        device: &mut Device,
        operands: &'b mut Operands<Width, Count, LAYERS>,
    ) -> Self::Output {
        let Operands {
            tokens,
            positions,
            bias,
            features,
            last,
        } = operands;
        let context = (&(), (), &*bias);
        self.forward(
            device,
            (
                ((&*tokens, &*positions), &mut *features, &mut *last),
                &context,
            ),
        )
    }
}

/// Token and absolute-position lookup added elementwise.
#[derive(DeviceSend)]
pub struct Embeddings<Vocabulary: AxisName, Positions: AxisName, Width: AxisName> {
    pub tokens:
        language::Embedding<Vocabulary, Width, m![1], HbmTensor<f32, m![1], m![Vocabulary, Width]>>,
    pub positions:
        language::Embedding<Positions, Width, m![1], HbmTensor<f32, m![1], m![Positions, Width]>>,
    pub add: Add,
}

impl<Vocabulary: AxisName, Positions: AxisName, Width: AxisName, Count: AxisName>
    Module<(&Ids<Count>, &Ids<Count>)> for Embeddings<Vocabulary, Positions, Width>
{
    type Output = Rows<f32, Count, Width>;

    fn forward(
        &self,
        device: &mut Device,
        (tokens, positions): (&Ids<Count>, &Ids<Count>),
    ) -> Self::Output {
        let hidden = self.tokens.forward(&mut *device, tokens);
        let position = self.positions.forward(&mut *device, positions);
        self.add.forward(device, (&hidden, &position))
    }
}

pub type Layer<Width, Intermediate, Heads, Activation> = transformer::PreNorm<
    attention::Attention<
        attention::Projection<Linear<Width, Width>>,
        dot_product::DotProduct<PhantomData<Heads>, Scalar<f32>>,
        Linear<Width, Width>,
        "out_proj",
    >,
    feedforward::Mlp<Linear<Width, Intermediate>, Activation, Linear<Intermediate, Width>>,
    Norm<Width>,
    Add,
>;

pub type Linear<In, Out, const BIAS: usize = 1> = linear::Linear<
    HbmTensor<f32, m![1], m![{ Symbol<Outputs<Out>> }, { Symbol<Inputs<In>> }]>,
    [HbmTensor<f32, m![1], m![{ Symbol<Outputs<Out>> }]>; BIAS],
>;

pub type Norm<Width> = LayerNorm<Vector<Width>, Scalar<f32>>;

type Vector<Width> = HbmTensor<f32, m![1], m![Width]>;

/// Additive attention visibility indexed by query and key row.
pub type Bias<Count> = HbmTensor<f32, m![1], m![Count, Count]>;

/// Text indices, additive visibility and writable intermediate feature captures.
#[derive(DeviceSend)]
pub struct Operands<Width: AxisName, Count: AxisName, const LAYERS: usize> {
    /// Token indices per row.
    pub tokens: Ids<Count>,
    /// Absolute position indices per row.
    pub positions: Ids<Count>,
    /// Additive attention mask indexed by query and key row.
    pub bias: Bias<Count>,
    /// The input of every encoder layer, beginning with the combined embedding.
    pub features: [Rows<f32, Count, Width>; LAYERS],
    /// The final encoder output before normalization.
    pub last: Rows<f32, Count, Width>,
}

/// Source: Transformers `src/transformers/models/clip/modeling_clip.py`.
/// Token features and EOS pooling remain separately callable through body and head.
pub type CLIPTextModel<Embedding, Qkv, Attend, Project, Mlp, Norm, Add, Pool, const DEPTH: usize> =
    language::Pooler<
        NormalizedEncoder<Embedding, Qkv, Attend, Project, Mlp, Norm, Add, DEPTH>,
        Pool,
    >;

// # Pooling

/// Select a caller-specified row, then apply the text projection.
#[derive(DeviceSend)]
pub struct Pool<Project> {
    /// Projection of the selected row, or identity for unprojected features.
    pub project: Project,
}

impl<Project> Pool<Project> {
    /// Pair the supplied projection with row selection by byte offset.
    pub fn new(project: Project) -> Self {
        Self { project }
    }
}

impl<Width: AxisName, Output: AxisName, Project> Module<&Context<Width>> for Pool<Project>
where
    Project: Module<Rows<f32, Single, Width>, Output = Rows<f32, Single, Output>>,
{
    type Output = Rows<f32, Single, Output>;

    fn forward(&self, device: &mut Device, context: &Context<Width>) -> Self::Output {
        let selected = embedding(&mut *device, (&context.hidden, &context.offset));
        self.project.forward(device, selected)
    }
}

impl<Width: AxisName, Size: AxisName, Count: AxisName, Project>
    Module<(&Rows<f32, Count, Width>, &Offset)> for Pool<Project>
where
    Project: Module<Rows<f32, Single, Width>, Output = Rows<f32, Single, Size>>,
{
    type Output = Rows<f32, Single, Size>;

    fn forward(
        &self,
        device: &mut Device,
        input: (&Rows<f32, Count, Width>, &Offset),
    ) -> Self::Output {
        let selected = embedding(&mut *device, input);
        self.project.forward(device, selected)
    }
}

/// Opaque row storage for the device entry; compositions may pass sized rows and an offset.
#[derive(DeviceSend)]
pub struct Context<Width: AxisName> {
    /// Contiguous feature rows whose count is determined by the caller.
    pub hidden: RowStorage<Width>,
    /// Byte offset of the selected row from the start of `hidden`.
    pub offset: Offset,
}
