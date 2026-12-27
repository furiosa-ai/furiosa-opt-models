//! Bamba, by published size: a size's [`Geometry`] declares its dimensions and catalog
//! composition.
//!
//! - Every size interleaves attention layers at [`ATTENTION_LAYERS`] with Mamba2 mixer layers in
//!   checkpoint order ([`ORDER`]); its attention rotates the first half of each head's features.
//! - [`Model`] is the catalog's composition, a call's attention and recurrent state as its input.

use crate::models::ScalarTensor;
use crate::models::decoder::catalog::Geometry;
use crate::models::decoder::mamba::{self, Ids, Rows};
use crate::models::decoder::mamba2;
use crate::modules::feedforward::glu::Glu;
use crate::modules::generic::{Branch, Interleave};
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
use nine_billion::{Kernel, *};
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
        let attention = histories
            .each_mut()
            .map(|(cache, write, read)| (&mut **cache, &*write, *read));
        let recurrent = recurrent.each_mut();
        self.0.forward(
            device,
            (
                &*tokens,
                ((&step.positions, &step.mask), &step.length),
                &mut (attention, recurrent),
            ),
        )
    }
}

type Backbone = language::Normalized<
    language::Backbone<Lookup<HbmTensor<bf16, m![1], m![Vocabulary, Width]>>, Layers>,
    Norm,
>;

type Layers = Interleave<([Block<Attention>; 3], [Block<Mixer>; 29]), ORDER>;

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

/// Both cache arrays follow their compact layer order; their positions correspond to ORDER.
#[derive(DeviceSend)]
pub struct Input<Queries: AxisName, Keys: AxisName, Storage = Cache> {
    pub tokens: Ids<Queries>,
    pub step: Step<Queries, Keys>,
    pub attention: [History<Queries, Keys, Storage>; 3],
    pub recurrent: [Ssm; 29],
}

pub mod nine_billion {
    use furiosa_opt_std::prelude::*;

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
}

pub const ATTENTION_LAYERS: [usize; 3] = [9, 18, 27];

pub const ORDER: &[Branch] = &{
    let mut order = [Branch::Second; 32];
    let mut at = 0;
    while at < ATTENTION_LAYERS.len() {
        order[ATTENTION_LAYERS[at]] = Branch::First;
        at += 1;
    }
    order
};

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
    type Layers<L> = [L; ORDER.len()];
    type Norm<W: AxisName, X: Memory> =
        RmsNorm<W, EPSILON, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;

    const LAYERS: usize = ORDER.len();
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}
