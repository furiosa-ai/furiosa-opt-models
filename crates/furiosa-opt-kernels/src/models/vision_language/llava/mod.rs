//! LLaVA: a causal decoder whose placeholder embeddings are replaced with selected image features.
//!
//! - Checkpoint scopes follow the published model.safetensors.index.json: the image
//!   tower at `vision_tower`, the projector at `multi_modal_projector`, the causal language model
//!   at `language_model`.
//! - Features are the tower's penultimate layer's patch rows, projected by a biased GELU pair.

use crate::Module;
use crate::functional::attention::table::{Offset, Read};
use crate::functional::embedding::embedding;
use crate::functional::shape;
use crate::modules::language;
use crate::modules::rotary::Rotation;
use crate::tensor::cache::{Block, Blocks};
use crate::tensor::layout::Single;
use crate::tensor::prelude::*;
use crate::tensor::scalar::Index;
pub use language_model::{Head, Heads, Hidden, LAYERS, Vocabulary};

pub mod language_model;
pub mod vision_tower;

/// Image-conditioned causal decoder with a vocabulary projection.
pub type Model = language::Decoder<
    Embedding,
    [language_model::Layer; LAYERS],
    language_model::Norm,
    language_model::HeadProjection,
>;

impl<const N: usize> Module<&mut Context<'_, [(vision_tower::Projected, Offset); N]>> for Model {
    type Output = HbmTensor<bf16, m![1], m![Vocabulary]>;

    fn forward(
        &self,
        device: &mut Device,
        context: &mut Context<'_, [(vision_tower::Projected, Offset); N]>,
    ) -> Self::Output {
        let (caches, attention) = &mut context.states;
        let mut layers = caches.each_mut();
        self.forward(
            device,
            ((&context.token, &context.images), &*attention, &mut layers),
        )
    }
}

/// Token embeddings with selected image features replacing image placeholders.
pub type Embedding = InputEmbedding<Tokens, vision_tower::Encoder, vision_tower::Projector, Merge>;

type Tokens = language::Embedding<Vocabulary, Hidden>;

type Merge = Replace<Selection>;

/// Selects an image row by offset and reshapes it to a single hidden vector.
#[derive(DeviceSend)]
pub struct Selection;

impl<N: AxisName, D: MaterializableScalar> Module<(&HbmTensor<D, m![1], m![N, Hidden]>, &Offset)>
    for Selection
{
    type Output = HbmTensor<D, m![1], m![Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, offset): (&HbmTensor<D, m![1], m![N, Hidden]>, &Offset),
    ) -> Self::Output {
        let selected: HbmTensor<D, m![1], m![Single, Hidden]> =
            embedding(&mut *device, (rows, offset));
        shape::reshape(device, &selected)
    }
}

/// Language head projection returning one vocabulary row.
pub type Projection = language_model::HeadProjection;

/// Each layer's writable KV cache, and the rotary, write and paged-read inputs every layer reads.
pub type States<'a> = (
    &'a mut [Blocks<Heads, Head, Block, bf16, m![1]>; LAYERS],
    (Rotation<Head>, HbmTensor<i32, m![1], m![1]>, Read<'a>),
);

/// One decoder row and the image feature replacements selected for that row.
#[derive(DeviceSend)]
pub struct Context<'a, Images> {
    /// The token's ID.
    pub token: Index<m![1]>,
    /// Image inputs or encoded feature rows paired with replacement offsets.
    pub images: Images,
    /// Writable language-layer caches and their attention operands.
    pub states: States<'a>,
}

// # Media embeddings merged into token embeddings

/// Encodes and projects media, then merges its selected features into token embeddings.
#[derive(Clone, DeviceSend)]
pub struct InputEmbedding<Tokens, Encoder, Project, Merge> {
    pub tokens: Tokens,
    pub encoder: Encoder,
    pub projector: Project,
    pub merge: Merge,
}

/// Encodes and projects each image with a stateless encoder, then merges into token embeddings.
impl<K, I, S, X, F, Y, Tokens, Encoder, Project, Merge, const N: usize>
    Module<(K, &mut [(I, S); N])> for InputEmbedding<Tokens, Encoder, Project, Merge>
where
    Tokens: Module<K, Output = X>,
    Encoder: for<'i> Module<&'i mut I, Output = F>,
    Project: for<'x> Module<&'x F, Output = Y>,
    Merge: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (tokens, images): (K, &mut [(I, S); N])) -> X {
        let mut hidden = self.tokens.forward(&mut *device, tokens);
        if N > 0 {
            #[expect(
                clippy::needless_range_loop,
                reason = "device unrolling requires indexed loops"
            )]
            #[unroll]
            for index in 0..N {
                let (image, selection) = &mut images[index];
                let features = self.encoder.forward(&mut *device, image);
                let features = self.projector.forward(&mut *device, &features);
                hidden = self
                    .merge
                    .forward(&mut *device, (&hidden, &features, &*selection));
            }
        }
        hidden
    }
}

/// Encoded features skip the encoder and the projector.
impl<K, Y, S, X, Tokens, Encoder, Project, Merge, const N: usize> Module<(K, &[(Y, S); N])>
    for InputEmbedding<Tokens, Encoder, Project, Merge>
where
    Tokens: Module<K, Output = X>,
    Merge: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (tokens, features): (K, &[(Y, S); N])) -> X {
        let mut hidden = self.tokens.forward(&mut *device, tokens);
        if N > 0 {
            #[unroll]
            for index in 0..N {
                let (features, selection) = &features[index];
                hidden = self
                    .merge
                    .forward(&mut *device, (&hidden, features, selection));
            }
        }
        hidden
    }
}

/// The encoder is a tower of its own, with an empty env; the state holds the encoder's slot,
/// which every image's pass reuses.
impl<'s, K, I, S, X, F, Y, EncoderState, Tokens, Encoder, Project, Merge, const N: usize, Env>
    Module<((K, &mut [(I, S); N]), Env, &'s mut EncoderState)>
    for InputEmbedding<Tokens, Encoder, Project, Merge>
where
    Tokens: Module<K, Output = X>,
    Encoder: for<'i, 't> Module<(&'i mut I, (), &'t mut EncoderState), Output = F>,
    Project: for<'x> Module<&'x F, Output = Y>,
    Merge: for<'x, 'y, 'b> Module<(&'x X, &'y Y, &'b S), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        ((tokens, images), _, encoder): ((K, &mut [(I, S); N]), Env, &'s mut EncoderState),
    ) -> X {
        let mut hidden = self.tokens.forward(&mut *device, tokens);
        if N > 0 {
            #[expect(
                clippy::needless_range_loop,
                reason = "device unrolling requires indexed loops"
            )]
            #[unroll]
            for index in 0..N {
                let (image, selection) = &mut images[index];
                let features = self
                    .encoder
                    .forward(&mut *device, (image, (), &mut *encoder));
                let features = self.projector.forward(&mut *device, &features);
                hidden = self
                    .merge
                    .forward(&mut *device, (&hidden, &features, &*selection));
            }
        }
        hidden
    }
}

/// Replaces the input with the item a selection picks from another input.
#[derive(DeviceSend)]
pub struct Replace<Selection>(pub Selection);

impl<X, Y, S, Selection> Module<(&X, &Y, &S)> for Replace<Selection>
where
    Selection: for<'y, 's> Module<(&'y Y, &'s S), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (_, source, selection): (&X, &Y, &S)) -> X {
        self.0.forward(device, (source, selection))
    }
}
