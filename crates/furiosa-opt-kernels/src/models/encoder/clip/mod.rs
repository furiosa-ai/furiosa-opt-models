//! CLIP: text encoding with caller-owned visibility, intermediate features and a pooling readout,
//! the image encoder, and their pairwise logits.
use super::NormalizedEncoder;
use crate::Module;
use crate::functional::activation;
use crate::functional::attention::table::Offset;
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::modules::attention::dot_product;
use crate::modules::elementwise::Add;
use crate::modules::identity::{First, Identity};
use crate::modules::language::{self, FeatureHead, Readout};
use crate::modules::linear::Affine;
use crate::modules::normalization::{LayerNorm, Normalize};
use crate::modules::{attention, feedforward, transformer};
use crate::tensor::memory::Transfer;
use crate::tensor::memory::{Ids, Rows};
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::*;
pub use pool::Pool;
use std::marker::PhantomData;

/// Text encoder with caller-selected row pooling and an optional projection.
pub type Encoder<Body, Project> = language::Pooler<Body, Pool<Project>>;

pub mod pool;
pub mod vision;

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
pub type Body<Embedding, Layers, Norm> = transformer::TappedStack<Embedding, Layers, Norm>;

/// The layers' attention reads the operands' bias in its context.
impl<'b, Embedding, Layer, Norm, Width: AxisName, Count: AxisName, const LAYERS: usize>
    Module<&'b mut Operands<Width, Count, LAYERS>> for Body<Embedding, [Layer; LAYERS], Norm>
where
    Embedding: for<'x> Module<(&'x Ids<Count>, &'x Ids<Count>), Output = Rows<f32, Count, Width>>,
    Layer: for<'c> Module<
            (
                Rows<f32, Count, Width>,
                &'c attention::Context<&'static (), (), &'b Bias<Count>>,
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
            ),
        )
    }
}

pub type Embeddings<Vocabulary, Positions, Width> = language::ConditionedEmbedding<
    language::Embedding<Vocabulary, Width, m![1], HbmTensor<f32, m![1], m![Vocabulary, Width]>>,
    language::Embedding<Positions, Width, m![1], HbmTensor<f32, m![1], m![Positions, Width]>>,
    Add,
>;

pub type Layer<Width, Intermediate, Heads, Activation> = transformer::PreNorm<
    attention::Attention<
        attention::Positioned<attention::Projection<Linear<Width, Width>>, First>,
        Identity,
        dot_product::DotProduct<PhantomData<Heads>, Scalar<f32>>,
        Linear<Width, Width>,
        "out_proj",
    >,
    feedforward::Mlp<Linear<Width, Intermediate>, Activation, Linear<Intermediate, Width>>,
    Norm<Width>,
    Add,
>;

pub type Linear<In, Out, const BIAS: usize = 1> = Affine<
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

/// Independent text and image encoders followed by pairwise scaled logits plus `Bias`.
pub type Contrastive<Text, Image, Bias> = FeatureHead<Towers<Text, Image>, DotProduct<Bias>>;

/// The parameter is a logarithm: scores are exp(log_scale) * text @ image.T + bias.
#[derive(DeviceSend)]
pub struct DotProduct<Bias> {
    /// Logarithm of the multiplier applied to each dot product.
    pub log_scale: Scalar<f32>,
    /// The scalar added to each score, or `()` for none.
    pub bias: Bias,
}

/// Independent text and image towers applied to each input in their batches.
#[derive(Clone, DeviceSend)]
pub struct Towers<Text, Image> {
    pub text: Text,
    pub image: Image,
}

impl<TInput, IInput, TOut, IOut, Text, Image, const T: usize, const I: usize>
    Module<([TInput; T], [IInput; I])> for Towers<Text, Image>
where
    Text: Module<TInput, Output = TOut>,
    Image: Module<IInput, Output = IOut>,
{
    type Output = ([TOut; T], [IOut; I]);

    fn forward(
        &self,
        device: &mut Device,
        (texts, images): ([TInput; T], [IInput; I]),
    ) -> Self::Output {
        let texts = texts.map(|input| self.text.forward(&mut *device, input));
        let images = images.map(|input| self.image.forward(&mut *device, input));
        (texts, images)
    }
}

impl<
    's,
    TInput,
    IInput,
    TOut,
    IOut,
    TState,
    IState,
    Text,
    Image,
    const T: usize,
    const I: usize,
    Env: Copy,
>
    Module<(
        ([TInput; T], [IInput; I]),
        Env,
        &'s mut ([TState; T], [IState; I]),
    )> for Towers<Text, Image>
where
    Text: Module<(TInput, Env, &'s mut TState), Output = TOut>,
    Image: Module<(IInput, Env, &'s mut IState), Output = IOut>,
{
    type Output = ([TOut; T], [IOut; I]);

    fn forward(
        &self,
        device: &mut Device,
        ((texts, images), env, (text_states, image_states)): (
            ([TInput; T], [IInput; I]),
            Env,
            &'s mut ([TState; T], [IState; I]),
        ),
    ) -> Self::Output {
        let mut text_slots = text_states.iter_mut();
        let texts = texts.map(|input| {
            let slot = text_slots.next().expect("one slot for each text input");
            self.text.forward(&mut *device, (input, env, slot))
        });
        let mut image_slots = image_states.iter_mut();
        let images = images.map(|input| {
            let slot = image_slots.next().expect("one slot for each image input");
            self.image.forward(&mut *device, (input, env, slot))
        });
        (texts, images)
    }
}

/// Source: vLLM `vllm/model_executor/models/clip.py`.
pub type CLIPModel<
    V,
    P,
    W,
    I,
    H,
    C,
    Y,
    X,
    K,
    D,
    J,
    A,
    O,
    const TEXT_LAYERS: usize,
    const IMAGE_LAYERS: usize,
> = Contrastive<
    ClipText<V, P, W, I, H, O, TEXT_LAYERS>,
    ClipImage<C, Y, X, K, D, J, A, O, IMAGE_LAYERS>,
    (),
>;

/// Pooled, projected CLIP text features normalized per input.
pub type ClipText<V, P, W, I, H, O, const N: usize> =
    Readout<Encoder<Text<V, P, W, I, H, N>, Linear<W, O, 0>>, Normalize>;

/// CLIP class-token features projected and normalized per image.
pub type ClipImage<C, H, W, P, D, I, A, O, const N: usize> = Readout<
    Readout<vision::ClipBody<C, H, W, P, D, I, A, N>, vision::ProjectedHead<D, O>>,
    Normalize,
>;

/// CLIP text operands and the byte offset of the caller-selected pooling row.
pub type ClipInput<W, P, const N: usize> = (Operands<W, P, N>, Offset);

/// x * sigmoid(1.702 * x) on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct QuickGelu;

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for QuickGelu
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        activation::quick_gelu(device, input)
    }
}
