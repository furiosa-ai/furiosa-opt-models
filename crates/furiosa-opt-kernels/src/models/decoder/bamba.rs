//! Bamba, by published size: a size's [`Geometry`] declares its dimensions.
//!
//! - Every size's layers are attention at [`ATTENTION_LAYERS`] and Mamba2 mixers at every other;
//!   its attention rotates the first half of each head's features.
//! - [`Model`] runs a call's attention and recurrent state as its input.

use crate::models::ScalarTensor;
use crate::models::decoder::Geometry;
use crate::models::decoder::mamba::{self, Ids, Rows};
use crate::models::decoder::mamba2;
use crate::modules::feedforward::glu::Glu;
use crate::modules::recurrent::GateFirst;
use crate::modules::recurrent::Length;
use crate::modules::{attention, language, transformer};
use crate::ops::functional::activation::Silu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::multiply::Multiply;
use crate::ops::functional::attention::geometry::{QueryGroups, QueryWidth};
use crate::ops::functional::attention::table::KeyValue;
use crate::ops::functional::embedding::Lookup;
use crate::ops::functional::embedding::gather::{Gather, RowStorage};
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::Affine;
use crate::ops::functional::normalization::{Rms, RmsNorm};
use crate::ops::functional::rotary::prefix;
use crate::tensor::Weight;
use crate::tensor::memory::Memory;
use crate::{Module, ops};
use furiosa_opt_std::prelude::*;
use std::borrow::BorrowMut;
use std::marker::PhantomData;

pub type Model = language::Readout<Body<Backbone>, mamba::Head<Width, Vocabulary>>;

#[derive(DeviceSend)]
pub struct Body<B>(pub B);

/// Attention layers read the step's positions and mask, recurrent layers its attended length; a
/// layer's slot holds its history or recurrent state.
impl<Queries: AxisName, Keys: AxisName, Storage: BorrowMut<Cache>>
    Module<&mut Input<Queries, Keys, Storage>> for Body<Backbone>
{
    type Output = Rows<Width, Queries>;

    fn forward(
        &self,
        device: &mut Device,
        input: &mut Input<Queries, Keys, Storage>,
    ) -> Self::Output {
        let Input {
            tokens,
            step,
            attention,
            recurrent,
        } = input;
        let mut histories = attention.each_mut().map(|history| {
            let History { cache, write, read } = history;
            (cache.borrow_mut(), (&*write, &step.length), &*read)
        });
        let mut attention = histories
            .each_mut()
            .map(|(cache, write, read)| (&mut **cache, &*write, *read));
        let mut recurrent = recurrent.each_mut();
        let language::Normalized { body, norm } = &self.0;
        let layers = &body.body;
        let mut hidden = body.embedding.forward(&mut *device, &*tokens);
        let (mut a, mut r) = (0, 0);
        #[unroll]
        for layer in 0..LAYERS {
            if a < ATTENTION_LAYERS.len() && ATTENTION_LAYERS[a] == layer {
                let env = (&step.positions, &step.mask);
                hidden =
                    layers.attention[a].forward(&mut *device, (hidden, env, &mut attention[a]));
                a += 1;
            } else {
                hidden = layers.recurrent[r]
                    .forward(&mut *device, (hidden, &step.length, &mut recurrent[r]));
                r += 1;
            }
        }
        norm.forward(device, &hidden)
    }
}

type Backbone = language::Normalized<
    language::Backbone<Lookup<HbmTensor<bf16, m![1], m![Vocabulary, Width]>>, Layers>,
    Norm,
>;

type Layers = language::HybridLayers<[Block<Attention>; 3], [Block<Mixer>; 29]>;

pub type Block<M> = transformer::PreNorm<M, Mlp, Norm, Add>;

type Mlp = Glu<
    Linear<Width, FeedForward>,
    Silu,
    Linear<Width, FeedForward>,
    Multiply,
    Linear<FeedForward, Width>,
>;

type Linear<In, Out> =
    Affine<HbmTensor<bf16, m![1], m![Out, In]>, [HbmTensor<bf16, m![1], m![Out]>; 0]>;

type Norm = Rms<HbmTensor<bf16, m![1], m![Width]>, ScalarTensor>;

pub type Attention = attention::Cached<
    attention::Projection<Linear<Width, Width>, Linear<Width, KvWidth>>,
    prefix::Rotary<AttentionHead, Rotated>,
    Scatter,
    Gather,
    ops::functional::attention::Attention<PhantomData<AttentionHeads>, ScalarTensor>,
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
    GateFirst,
    { mamba2::TIME_STEP_LIMIT[0].to_bits() as usize },
    { mamba2::TIME_STEP_LIMIT[1].to_bits() as usize },
>;

pub type Ssm = mamba2::State<Intermediate, Kernel, State, Groups, Heads, Head>;
pub type Cache = KeyValue<RowStorage<KvWidth, bf16>>;
pub type Offsets<Count> = KeyValue<Ids<Count>>;
pub type Mask<Queries, Keys> = HbmTensor<f32, m![1], m![Queries, Keys]>;

#[derive(DeviceSend)]
pub struct History<Queries: AxisName, Keys: AxisName, Storage = Cache> {
    pub cache: Storage,
    pub write: Offsets<Queries>,
    pub read: Offsets<Keys>,
}

/// The positions, attended length and mask every layer of one call reads.
#[derive(DeviceSend)]
pub struct Step<Queries: AxisName, Keys: AxisName> {
    pub positions: Ids<Queries>,
    pub length: Length,
    pub mask: Mask<Queries, Keys>,
}

/// Each array holds the state of its kind of layers, in checkpoint order.
#[derive(DeviceSend)]
pub struct Input<Queries: AxisName, Keys: AxisName, Storage = Cache> {
    pub tokens: Ids<Queries>,
    pub step: Step<Queries, Keys>,
    pub attention: [History<Queries, Keys, Storage>; 3],
    pub recurrent: [Ssm; 29],
}

pub const ATTENTION_LAYERS: [usize; 3] = [9, 18, 27];

/// `num_hidden_layers`.
const LAYERS: usize = 32;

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

/// A published Bamba checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// The attention layers' geometry, which the size's attention decoder template holds.
impl Geometry for Size<"9B"> {
    const SIZE: &'static str = "9B";
    const MODEL_TYPE: &'static str = "bamba";
    type Queries = QueryWidth<{ AttentionHeads::SIZE * AttentionHead::SIZE }>;
    type Hidden = Width;
    type Intermediate = FeedForward;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<{ AttentionHeads::SIZE / KvHeads::SIZE }>;
    type Head = AttentionHead;
    type Layers<L> = [L; LAYERS];
    type Norm<W: AxisName, Space: Memory> = RmsNorm<
        W,
        EPSILON,
        m![1],
        Weight<m![W], m![1], <Space as Memory>::Tensor<bf16, m![1], m![W]>>,
    >;

    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}
