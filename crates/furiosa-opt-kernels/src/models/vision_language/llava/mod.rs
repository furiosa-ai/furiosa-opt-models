//! LLaVA, by published size: a [`Size`] fixes what its checkpoint declares, and the catalog
//! composition below it replaces placeholder embeddings with selected image features before its
//! causal decoder.
//!
//! - Checkpoint scopes follow llava-hf/llava-1.5-7b-hf's model.safetensors.index.json: the image
//!   tower at `vision_tower`, the projector at `multi_modal_projector`, the causal language model
//!   at `language_model`.
//! - The size's language model is an attention decoder: the size is its [`Geometry`].
//! - Features are the tower's penultimate layer's patch rows, projected by a biased GELU pair.

use crate::Module;
use crate::modules::attention;
use crate::modules::{language as text, multimodal};
use crate::ops::attention::gqa::Read;
use crate::ops::embedding;
use crate::ops::index::{gather::Gather, table::Offset};
use crate::ops::rotary::Rotation;
use crate::tensor::mapping::Reshape;
use furiosa_opt_std::prelude::*;
use std::io;

use crate::models::decoder::attention::Geometry;
use crate::ops::attention::geometry::QueryGroups;
use crate::ops::normalization::RmsNorm;
use crate::tensor::cache::Blocks;
use crate::tensor::form::Weight;
use crate::tensor::memory::Memory;
pub use language::{Head, Heads, Hidden, LAYERS, Vocabulary, Windows};

pub mod language;
pub mod vision;

/// Image-conditioned causal decoder with a vocabulary projection.
pub type Model = text::CausalLm<
    Embedding,
    crate::modules::generic::Layers<[language::Layer; LAYERS]>,
    language::Norm,
    language::HeadProjection,
>;

impl<const N: usize> Module<&mut Context<'_, [(vision::Context, Offset); N]>> for Model {
    type Output = HbmTensor<bf16, m![1], m![Vocabulary]>;

    fn forward(
        &self,
        device: &mut Device,
        context: &mut Context<'_, [(vision::Context, Offset); N]>,
    ) -> Self::Output {
        let (caches, attention) = &mut context.states;
        let mut layers = caches.each_mut();
        self.forward(
            device,
            (
                (&context.token, &mut context.images),
                &*attention,
                &mut [(); vision::SELECTED],
                &mut layers,
            ),
        )
    }
}

impl<const N: usize> Module<&mut Context<'_, [(vision::Rows, Offset); N]>> for Model {
    type Output = HbmTensor<bf16, m![1], m![Vocabulary]>;

    fn forward(
        &self,
        device: &mut Device,
        context: &mut Context<'_, [(vision::Rows, Offset); N]>,
    ) -> Self::Output {
        let (caches, attention) = &mut context.states;
        let mut layers = caches.each_mut();
        self.forward(
            device,
            (
                (&context.token, &context.images),
                &*attention,
                &mut (),
                &mut layers,
            ),
        )
    }
}

/// Token embeddings with selected image features replacing image placeholders.
pub type Embedding = multimodal::InputEmbedding<Tokens, vision::Encoder, vision::Projector, Merge>;

type Tokens = embedding::Embedding<Vocabulary, Hidden>;

type Merge = multimodal::Replace<Selection>;

/// Selects an image row by offset and reshapes it to a single hidden vector.
#[derive(DeviceSend)]
pub struct Selection;

impl<I, Selected, Out> Module<I> for Selection
where
    Gather: Module<I, Output = Selected>,
    Reshape<m![Hidden]>: for<'x> Module<&'x Selected, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let selected = Gather.forward(&mut *device, input);
        Reshape::<m![Hidden]>::default().forward(device, &selected)
    }
}

/// Language head projection returning one vocabulary row.
pub type Projection = language::HeadProjection;

/// Each layer's writable KV cache, and the rotary, write and paged-read inputs every layer reads.
pub type States<'a> = (
    &'a mut [Blocks<Heads, Head, bf16, m![1]>; LAYERS],
    attention::Context<Rotation<Head>, HbmTensor<i32, m![1], m![1]>, Read<Windows>>,
);

/// One decoder row and the image feature replacements selected for that row.
#[derive(DeviceSend)]
pub struct Context<'a, Images> {
    /// Byte offset of the token embedding row.
    pub token: Offset,
    /// Image inputs or encoded feature rows paired with replacement offsets.
    pub images: Images,
    /// Writable language-layer caches and their attention operands.
    pub states: States<'a>,
}

/// A published LLaVA checkpoint size, by its hub spelling: `"1.5-7b"` is
/// llava-hf/llava-1.5-7b-hf.
pub struct Size<const N: &'static str>;

impl Geometry for Size<"1.5-7b"> {
    type Hidden = Hidden;
    type Intermediate = language::Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = Heads;
    type Groups = QueryGroups<1>;
    type Head = Head;
    type Queries = language::QueryWidth;
    type Layers<L> = [L; LAYERS];
    type Norm<W: AxisName, X: Memory> = RmsNorm<
        W,
        { language::EPSILON.to_bits() as usize },
        m![1],
        Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>,
    >;

    const SIZE: &'static str = "1.5-7b";
    const MODEL_TYPE: &'static str = "llava";
    const LAYERS: usize = LAYERS;
    const EPSILON: usize = language::EPSILON.to_bits() as usize;
    const TIED_EMBEDDINGS: bool = false;
}

/// The image placeholder's token, `image_token_index`.
const IMAGE_TOKEN: i64 = 32000;

/// The tower layer whose rows the projector reads, `vision_feature_layer`: the penultimate.
const FEATURE_LAYER: i64 = -2;
