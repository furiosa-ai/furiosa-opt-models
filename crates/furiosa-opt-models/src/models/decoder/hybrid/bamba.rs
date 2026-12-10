//! Bamba, by published size: a size's [`Geometry`] is what its checkpoints declare, and its
//! [`Family`] refuses a value the size does not hold or a feature Bamba does not serve.
//!
//! - Every size interleaves attention layers at [`ATTENTION_LAYERS`] with Mamba2 mixer layers in
//!   checkpoint order ([`ORDER`]); its attention rotates the first half of each head's features.
//! - [`Model`] is the catalog's composition, a call's attention and recurrent state as its input.

use crate::models::decoder::attention::{Chunks, Config, Geometry};
use crate::models::decoder::recurrent::mamba::{self, Ids, Rows};
use crate::models::decoder::recurrent::mamba2;
use crate::models::{
    Family, Scalar,
    config::{self, Absent, Auto, Constant, Disabled, Enabled, Literal},
};
use crate::modules::attention;
use crate::modules::recurrent::GateFirst;
use crate::modules::{feedforward::glu::Glu, language, transformer};
use crate::ops::{
    self,
    attention::{
        geometry::{QueryGroups, QueryWidth},
        gqa,
    },
    embedding::Lookup,
    index::{
        gather::{Gather, RowStorage},
        scatter::Scatter,
        table::KeyValue,
    },
    linear::Affine,
    normalization::{Rms, RmsNorm},
    pointwise::{activation::Silu, add::Add, multiply::Multiply},
    recurrent::Length,
    rotary::prefix,
};
pub use crate::schedule::decoder::recurrent::BambaScheduledBlock as ScheduledBlock;
use crate::tensor::form::Weight;
use crate::tensor::memory::Memory;
use crate::{Branch, Interleave, Module};
use furiosa_opt_std::prelude::*;
use nine_billion::Kernel;
use nine_billion::*;
use serde::Deserialize;
use std::{borrow::BorrowMut, io, marker::PhantomData};

pub type Model = language::Readout<Body<Function>, mamba::Head<Width, Vocabulary>>;

#[derive(DeviceSend)]
pub struct Body<Function>(pub Function);

/// Attention layers read the step's positions and mask, recurrent layers its attended length; a
/// layer's slot holds its history or recurrent state beside its feed-forward's.
impl<Queries: AxisName, Keys: AxisName, Storage: BorrowMut<Cache>>
    Module<&mut Input<Queries, Keys, Storage>, (), &mut ()> for Body<Function>
{
    type Output = Rows<Width, Queries>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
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
        let attention = histories.each_mut().map(|(cache, write, read)| {
            let cache = (&mut **cache, &*write, *read);
            let attention = (Default::default(), cache, Default::default());
            (attention, Default::default())
        });
        let recurrent = recurrent
            .each_mut()
            .map(|state| ((Default::default(), state), Default::default()));
        self.0.forward(
            device,
            ((&step.positions, &step.mask), &step.length),
            &mut (((), (attention, recurrent)), ()),
            &*tokens,
        )
    }
}

type Function = language::Normalized<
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

type Norm = Rms<HbmTensor<bf16, m![1], m![Width]>, Scalar>;

pub type Attention = attention::Cached<
    attention::Projection<Linear<Width, Width>, Linear<Width, KvWidth>>,
    prefix::Rotary<AttentionHead, Rotated>,
    Scatter,
    Gather,
    ops::attention::Attention<PhantomData<AttentionHeads>, Scalar>,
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
    const FAMILY: &'static str = "bamba";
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

/// Family-specific fields of a Bamba checkpoint.
#[derive(Deserialize)]
pub struct Extra {
    attn_layer_indices: Vec<usize>,
    mamba_n_heads: config::Size<Heads>,
    #[serde(default)]
    mamba_d_head: Auto<Head>,
    #[serde(default)]
    mamba_n_groups: config::Size<Groups>,
    #[serde(default)]
    mamba_d_state: Option<usize>,
    #[serde(default)]
    mamba_d_conv: config::Size<Kernel>,
    #[serde(default)]
    mamba_expand: Constant<2>,
    #[serde(default)]
    attn_rotary_emb: config::Size<Rotated>,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    hidden_act: Literal<"silu">,
    #[serde(default)]
    mamba_proj_bias: Disabled,
    #[serde(default)]
    mamba_conv_bias: Enabled,
    #[serde(default)]
    rope_scaling: Absent,
}

impl<const N: &'static str> TryFrom<Config<Self, Extra>> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(hf: Config<Self, Extra>) -> io::Result<Self> {
        hf.check()?;
        let Extra {
            attn_layer_indices,
            mamba_n_heads: config::Size { .. },
            mamba_d_head: Auto { .. },
            mamba_n_groups: config::Size { .. },
            mamba_d_state,
            mamba_d_conv: config::Size { .. },
            mamba_expand: Constant,
            attn_rotary_emb: config::Size { .. },
            max_position_embeddings,
            hidden_act: Literal,
            mamba_proj_bias: Disabled,
            mamba_conv_bias: Enabled,
            rope_scaling: Absent,
        } = hf.extra;
        config::compiled("mamba_d_state", mamba_d_state.unwrap_or(256), State::SIZE)?;
        config::compiled(
            "attn_layer_indices",
            attn_layer_indices.as_slice(),
            &ATTENTION_LAYERS,
        )?;
        config::maximum(
            "max_position_embeddings",
            max_position_embeddings.unwrap_or(262144),
            Chunks::SIZE * gqa::Cache::SIZE,
        )?;
        Ok(Size)
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Config<Self, Extra>;
}
