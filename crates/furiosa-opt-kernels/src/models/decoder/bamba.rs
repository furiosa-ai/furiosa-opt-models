//! Bamba: a decoder of attention layers and Mamba2 mixers.
//!
//! - Layers are attention at [`ATTENTION_LAYERS`] and Mamba2 mixers at every other; the attention
//!   rotates the first half of each head's features.
//! - [`Input`] holds a call's attention histories and recurrent states.

use crate::Module;
use crate::functional::attention::table::KeyValue;
use crate::functional::embedding::gather::RowStorage;
use crate::models::decoder::{mamba, mamba2};
use crate::modules::activation::Silu;
use crate::modules::attention::dot_product;
use crate::modules::elementwise::{Add, Multiply};
use crate::modules::feedforward::glu::Glu;
use crate::modules::indexing::{Gather, Scatter};
use crate::modules::linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::{attention, language, transformer};
use crate::tensor::memory::Transfer;
use crate::tensor::memory::{Ids, Rows};
use crate::tensor::scalar::Index;
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub type Model = language::Readout<Body<Backbone>, mamba::Head<Width, Vocabulary>>;

/// Each array holds the state of its kind of layers, in checkpoint order.
#[derive(DeviceSend)]
pub struct Input<Queries: AxisName, Keys: AxisName, Storage = Cache> {
    pub tokens: Ids<Queries>,
    pub step: Step<Queries, Keys>,
    pub attention: [History<Queries, Keys, Storage>; 3],
    pub recurrent: [Ssm; 29],
}

/// The positions, attended length and mask every layer of one call reads.
#[derive(DeviceSend)]
pub struct Step<Queries: AxisName, Keys: AxisName> {
    pub positions: Ids<Queries>,
    pub length: Index<m![1]>,
    pub mask: Mask<Queries, Keys>,
}

/// One attention layer's cache, and the rows each query writes and each key is read from.
#[derive(DeviceSend)]
pub struct History<Queries: AxisName, Keys: AxisName, Storage = Cache> {
    pub cache: Storage,
    pub write: Offsets<Queries>,
    pub read: Offsets<Keys>,
}

#[derive(DeviceSend)]
pub struct Body<B>(pub B);

pub type Block<M> = transformer::PreNorm<M, Mlp, Norm, Add>;

pub type Attention = attention::Attention<
    attention::Positioned<
        attention::Projection<Linear<Width, Width>, Linear<Width, KvWidth>>,
        PrefixRotary<AttentionHead, Rotated>,
    >,
    attention::KeyValue<Scatter, Gather>,
    dot_product::DotProduct<PhantomData<AttentionHeads>, Scalar<f32>>,
    Linear<Width, Width>,
>;

/// Rotate pairs `j` and `j + Rotated/2` in each head prefix, preserving the suffix.
/// Each pair's angle is `position * theta^(-2j/Rotated)`.
#[derive(DeviceSend)]
pub struct PrefixRotary<Head, Rotated> {
    /// Base of the rotary frequency progression.
    pub theta: HbmTensor<f32, m![1], m![1]>,
    /// Full head width and the even-width prefix to rotate.
    pub dimensions: PhantomData<(Head, Rotated)>,
}

impl<Head: AxisName, Rotated: AxisName, Width: AxisName, KvWidth: AxisName, Count: AxisName>
    Module<(
        (Rows<bf16, Count, Width>, Rows<bf16, Count, KvWidth>),
        &HbmTensor<i32, m![1], m![Count]>,
    )> for PrefixRotary<Head, Rotated>
{
    type Output = (Rows<bf16, Count, Width>, Rows<bf16, Count, KvWidth>);

    fn forward(
        &self,
        _: &mut Device,
        _: (
            (Rows<bf16, Count, Width>, Rows<bf16, Count, KvWidth>),
            &HbmTensor<i32, m![1], m![Count]>,
        ),
    ) -> Self::Output {
        const {
            assert!(Head::SIZE > 0 && Rotated::SIZE > 0);
            assert!(Rotated::SIZE <= Head::SIZE && Rotated::SIZE % 2 == 0);
            assert!(Width::SIZE % Head::SIZE == 0 && KvWidth::SIZE % Head::SIZE == 0);
        }
        todo!(
            "NPU per-row NeoX RoPE: pair j with j+Rotated/2 within each head prefix, angle=position*theta^(-2j/Rotated), preserve head suffix"
        )
    }
}

pub type Mixer = mamba2::Mixer<
    Width,
    Intermediate,
    Kernel,
    State,
    Groups,
    Heads,
    0,
    1,
    false,
    { mamba2::TIME_STEP_LIMIT[0].to_bits() as usize },
    { mamba2::TIME_STEP_LIMIT[1].to_bits() as usize },
>;

pub type Ssm = mamba2::State<Intermediate, Kernel, State, Groups, Heads, Head>;
pub type Cache = KeyValue<RowStorage<KvWidth, bf16>>;
pub type Offsets<Count> = KeyValue<Ids<Count>>;
pub type Mask<Queries, Keys> = HbmTensor<f32, m![1], m![Queries, Keys]>;

pub const ATTENTION_LAYERS: [usize; 3] = [9, 18, 27];

/// `num_hidden_layers`.
pub const LAYERS: usize = 32;

axes![
    Vocabulary = 128256,
    Width = 4096,
    KvWidth = 1024,
    FeedForward = 14336,
    Intermediate = 8192,
    Kernel = 4,
    State = 128,
    Groups = 1,
    Heads = 128,
    Head = 64,
    AttentionHeads = 32,
    AttentionHead = 128,
    KvHeads = 8,
    Rotated = 64
];

type Backbone = language::Normalized<
    language::Backbone<
        language::Embedding<
            Vocabulary,
            Width,
            m![1],
            HbmTensor<bf16, m![1], m![Vocabulary, Width]>,
        >,
        Layers,
    >,
    Norm,
>;

type Layers = HybridLayers<[Block<Attention>; 3], [Block<Mixer>; 29]>;

type Mlp = Glu<
    Linear<Width, FeedForward>,
    Silu,
    Linear<Width, FeedForward>,
    Multiply,
    Linear<FeedForward, Width>,
>;

type Linear<In, Out> =
    linear::Linear<HbmTensor<bf16, m![1], m![Out, In]>, [HbmTensor<bf16, m![1], m![Out]>; 0]>;

type Norm = RmsNorm<Width, Scalar<f32>, m![1], HbmTensor<bf16, m![1], m![Width]>>;

/// The attention and recurrent layers of a hybrid decoder, each kind in checkpoint order; the
/// model's `forward` runs them in the order its checkpoint interleaves them.
#[derive(DeviceSend, Transfer)]
pub struct HybridLayers<Attention, Recurrent> {
    pub attention: Attention,
    pub recurrent: Recurrent,
}
