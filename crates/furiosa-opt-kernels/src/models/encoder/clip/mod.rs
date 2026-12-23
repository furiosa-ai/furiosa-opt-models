//! Text encoding with caller-owned visibility, intermediate features and a pooling readout.
use super::{NormalizedEncoder, Unpositioned};
use crate::Module;
pub use crate::models::{Ids, Scalar};
use crate::modules::{attention, feedforward, language, transformer};
use crate::ops::attention::Attention;
use crate::ops::{
    embedding::Lookup,
    linear::Coefficients,
    normalization::LayerNorm,
    pointwise::{
        activation::{Activation, QuickGelu},
        add::Add,
    },
};
use crate::tensor::axis::Single;
use furiosa_opt_std::prelude::*;
pub use pool::Pool;
use std::{io, marker::PhantomData, num::NonZeroUsize};

/// Pooled text features, with or without a learned output projection.
pub enum Model<Body, Project> {
    /// Selected hidden row without projection.
    Encoder(Encoder<Body, Unprojected>),
    /// Selected hidden row projected into the shared embedding space.
    Projection(Encoder<Body, Project>),
}

/// Leaves pooled text features unprojected.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Unprojected;

impl<Width: AxisName> Module<Rows<Width, Single>> for Unprojected {
    type Output = Rows<Width, Single>;

    fn forward(&self, _: &mut Device, input: Rows<Width, Single>) -> Self::Output {
        input
    }
}

/// Both pooling variants at one text checkpoint geometry.
pub type Configured<
    Vocabulary,
    Positions,
    Width,
    Intermediate,
    Heads,
    Projection,
    const LAYERS: usize,
> = Model<
    Text<Vocabulary, Positions, Width, Intermediate, Heads, LAYERS>,
    Linear<Width, Projection, 0>,
>;

/// Text encoder with caller-selected row pooling and an optional projection.
pub type Encoder<Body, Project> = language::Pooler<Body, Pool<Project>>;

pub mod pool;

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

impl<Width: AxisName, Count: AxisName> Module<Rows<Width, Count>> for FinalNorm<Width>
where
    Norm<Width>: for<'x> Module<&'x Rows<Width, Count>, Output = Rows<Width, Count>>,
{
    type Output = Rows<Width, Count>;

    fn forward(&self, device: &mut Device, input: Rows<Width, Count>) -> Self::Output {
        self.0.forward(device, &input)
    }
}

/// Embedding, encoder layers and final normalization with caller-owned feature captures.
pub type Body<Embedding, Layers, Norm> = transformer::Encoder<Embedding, Layers, Norm>;

/// The layers' attention reads the operands' bias in its context.
impl<
    's,
    'b,
    Embedding,
    Layer,
    Norm,
    LayerState,
    Width: AxisName,
    Count: AxisName,
    const LAYERS: usize,
>
    Module<(
        &'b mut Operands<Width, Count, LAYERS>,
        (),
        &'s mut [LayerState; LAYERS],
    )> for Body<Embedding, [Layer; LAYERS], Norm>
where
    Embedding: for<'x> Module<(&'x Ids<Count>, &'x Ids<Count>), Output = Rows<Width, Count>>,
    Layer: for<'t, 'c> Module<
            (
                Rows<Width, Count>,
                &'c attention::Context<&'static (), (), &'b Bias<Count>>,
                &'t mut LayerState,
            ),
            Output = Rows<Width, Count>,
        >,
    Norm: Module<Rows<Width, Count>, Output = Rows<Width, Count>>,
{
    type Output = Rows<Width, Count>;

    fn forward(
        &self,
        device: &mut Device,
        (operands, (), state): (
            &'b mut Operands<Width, Count, LAYERS>,
            (),
            &'s mut [LayerState; LAYERS],
        ),
    ) -> Self::Output {
        let Operands {
            tokens,
            positions,
            bias,
            features,
            last,
        } = operands;
        let context = attention::Context {
            positions: &(),
            write: (),
            read: &*bias,
        };
        self.forward(
            device,
            (
                ((&*tokens, &*positions), &mut *features, &mut *last),
                &context,
                state,
            ),
        )
    }
}

impl<'b, Embedding, Layer, Norm, Width: AxisName, Count: AxisName, const LAYERS: usize>
    Module<&'b mut Operands<Width, Count, LAYERS>> for Body<Embedding, [Layer; LAYERS], Norm>
where
    Self: for<'s> Module<
            (
                &'b mut Operands<Width, Count, LAYERS>,
                (),
                &'s mut [(); LAYERS],
            ),
            Output = Rows<Width, Count>,
        >,
{
    type Output = Rows<Width, Count>;

    fn forward(
        &self,
        device: &mut Device,
        operands: &'b mut Operands<Width, Count, LAYERS>,
    ) -> Self::Output {
        self.forward(device, (operands, (), &mut [(); LAYERS]))
    }
}

pub type Embeddings<Vocabulary, Positions, Width> = language::ConditionedEmbedding<
    Lookup<HbmTensor<f32, m![1], m![Vocabulary, Width]>>,
    Lookup<HbmTensor<f32, m![1], m![Positions, Width]>>,
    Add,
>;

pub type Layer<Width, Intermediate, Heads, Activation> = transformer::PreNorm<
    attention::Full<
        attention::Positioned<attention::Projection<Linear<Width, Width>>, Unpositioned>,
        Attention<PhantomData<Heads>, Scalar>,
        Linear<Width, Width>,
    >,
    feedforward::Mlp<Linear<Width, Intermediate>, Activation, Linear<Intermediate, Width>>,
    Norm<Width>,
    Add,
>;

pub type Linear<In, Out, const BIAS: usize = 1> = Coefficients<f32, In, Out, BIAS>;

pub type Norm<Width> = LayerNorm<Vector<Width>, Scalar>;

type Vector<Width> = HbmTensor<f32, m![1], m![Width]>;

/// Row-major F32 text features.
pub type Rows<Width, Count> = HbmTensor<f32, m![1], m![Count, Width]>;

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
    pub features: [Rows<Width, Count>; LAYERS],
    /// The final encoder output before normalization.
    pub last: Rows<Width, Count>,
}

/// Source: Transformers `src/transformers/models/clip/modeling_clip.py`.
/// Token features and EOS pooling remain separately callable through body and head.
pub type CLIPTextModel<Embedding, Qkv, Attend, Project, Mlp, Norm, Add, Pool, const DEPTH: usize> =
    language::Pooler<
        NormalizedEncoder<Embedding, Qkv, Attend, Project, Mlp, Norm, Add, DEPTH>,
        Pool,
    >;

/// Source: Transformers `src/transformers/models/clip/modeling_clip.py`.
pub type CLIPTextModelWithProjection<
    Embedding,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    Projection,
    const DEPTH: usize,
> = CLIPTextModel<
    Embedding,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    language::SequenceHead<Pool, Projection>,
    DEPTH,
>;
