//! Bamba: a decoder of attention layers and Mamba2 mixers.
//!
//! - Layers are attention at [`ATTENTION_LAYERS`] and Mamba2 mixers at every other; the attention
//!   rotates the first half of each head's features.
//! - [`Input`] holds a call's attention histories and recurrent states.

use crate::functional;
use crate::functional::activation::Silu;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::activation::elementwise::multiply::Multiply;
use crate::functional::attention::table::KeyValue;
use crate::functional::embedding::Lookup;
use crate::functional::embedding::gather::{Gather, RowStorage};
use crate::functional::embedding::scatter::Scatter;
use crate::functional::linear::Affine;
use crate::functional::normalization::Rms;
use crate::functional::rotary::prefix;
use crate::models::decoder::{mamba, mamba2};
use crate::modules::feedforward::glu::Glu;
use crate::modules::recurrent::Length;
use crate::modules::{attention, language, transformer};
use crate::tensor::memory::Ids;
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
    pub length: Length,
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

pub type Attention = attention::Cached<
    attention::Projection<Linear<Width, Width>, Linear<Width, KvWidth>>,
    prefix::Rotary<AttentionHead, Rotated>,
    Scatter,
    Gather,
    functional::attention::Attention<PhantomData<AttentionHeads>, Scalar<f32>>,
    Linear<Width, Width>,
>;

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
    language::Backbone<Lookup<HbmTensor<bf16, m![1], m![Vocabulary, Width]>>, Layers>,
    Norm,
>;

type Layers = language::HybridLayers<[Block<Attention>; 3], [Block<Mixer>; 29]>;

type Mlp = Glu<
    Linear<Width, FeedForward>,
    Silu,
    Linear<Width, FeedForward>,
    Multiply,
    Linear<FeedForward, Width>,
>;

type Linear<In, Out> =
    Affine<HbmTensor<bf16, m![1], m![Out, In]>, [HbmTensor<bf16, m![1], m![Out]>; 0]>;

type Norm = Rms<HbmTensor<bf16, m![1], m![Width]>, Scalar<f32>>;
