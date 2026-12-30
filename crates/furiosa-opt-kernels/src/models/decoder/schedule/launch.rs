//! One launch of a decoder's step: the causal model it runs, the input, operands and
//! state a launch passes it, and the context its rotary table prepares from them once.
//!
//! - The model's rotary table prepares a launch's [`Context`] from its [`Operands`] once (the
//!   work's counts read, the rows' rotation gathered); the body and head then run over spans of
//!   the live rows, each layer on its range of the launch's cache, and the head reads the selected
//!   rows' tokens out tile by tile.
//! - Every launch is compiled for one envelope of rows; its rotary table, prompt chunks and work
//!   items cover the context of its model's windows, [`Positions`].

use crate::functional::activation::swiglu::GateUp;
use crate::functional::attention::full::paged;
use crate::functional::attention::gqa::Cache;
use crate::functional::linear::affine::Columns;
use crate::functional::linear::lora;
use crate::functional::linear::lora::Rank;
use crate::functional::linear::query::matrix::Width;
use crate::functional::normalization::Blocked;
use crate::functional::rotary::group::TableIn;
use crate::functional::rotary::{SplitHalf, group};
use crate::functional::{embedding, rotary};
use crate::models::decoder::qwen3::{CatalogBody, LmHead, tiles};
use crate::models::decoder::{
    BaseModel, Chunks, Config, ForCausalLM, ForSequenceClassification, Groups, Head, Hidden,
    Intermediate, KvHeads, QueryHeads, QueryWidth, Windows,
};
use crate::modules::attention::key_value;
use crate::modules::language::Selected;
use crate::modules::lora::Layer as Projections;
use crate::modules::{attention, language};
use crate::tensor::cache::Blocks;
use crate::tensor::memory::{Dram, Memory};
use crate::tensor::{Chip, live};
use furiosa_opt_std::prelude::*;

/// The rotary tiles of a launch's rows: the keys', then the queries' where they are
/// [`tempered`](Config::tempered).
pub struct Slots<const C: Config>;

impl<const C: Config> AxisName for Slots<C> {
    const NAME: Ident = Ident::new("Slots");
    const SIZE: usize = 8 * (1 + C.tempered as usize);
}

/// The rows of a launch; a runtime count of them is live.
pub type Capacity = live::Rows<1024>;

/// The rows attention reads and writes: a chunk's last query tile reaches up to one tile past the
/// launch's rows.
pub type Reach = live::Rows<2048>;

/// The prompt chunks of a launch.
pub type Sequences = live::Rows<8>;

/// The positions a launch over dimensions `C` covers: the context they are compiled for, the keys of
/// its windows.
pub struct Positions<const C: Config>;

impl<const C: Config> AxisName for Positions<C> {
    const NAME: Ident = Ident::new("Positions");
    const SIZE: usize = Windows::<C>::SIZE * Cache::SIZE;
}

/// The rows of a rotation table over dimensions `C`: every position's, then where the queries are
/// tempered every position's again, times its temperature.
pub struct Rotations<const C: Config>;

impl<const C: Config> AxisName for Rotations<C> {
    const NAME: Ident = Ident::new("Rotations");
    const SIZE: usize = Positions::<C>::SIZE * (1 + C.tempered as usize);
}

/// The wide waves of a launch over dimensions `C`: those its rows take when each attends the whole
/// context under either tiling.
pub struct Waves<const C: Config>;

impl<const C: Config> AxisName for Waves<C> {
    const NAME: Ident = Ident::new("Waves");
    const SIZE: usize = tiles::<C>();
}

/// A launch's attention work: what the host packs and stages for its rows.
pub type Work<const C: Config> =
    paged::Work<Sequences, KvHeads, Groups<C>, Head, Waves<C>, Windows<C>>;

/// A launch's token IDs, one for each of its rows.
pub type Ids = embedding::Ids<Capacity>;

/// A launch's next tokens, one I32 for each selected row in order; rows past them are unspecified.
pub type Tokens = HbmTensor<i32, Chip, m![{ Symbol<Capacity> }]>;

/// A launch's hidden values, a row for each selected row in order; rows past them are unspecified.
pub type Values<const C: Config> =
    HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, { Symbol<Hidden<C>> }]>;

/// A launch's scores, label columns first, a row for each selected row in order; rows past them
/// are unspecified.
pub type Scores = HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, { Symbol<Columns> }]>;

/// A launch's input: its token IDs, live count and the operands its preparation reads.
pub type Input<'a, const C: Config> = language::Input<Capacity, Ids, &'a Operands<C>>;

/// A launch's operands beside its token IDs and live count: its rows, its attention work and the
/// rows it returns; its rows' rotation is gathered in [`Slots`] tiles.
pub type Operands<const C: Config> = key_value::Operands<
    Capacity,
    Reach,
    Sequences,
    Slots<C>,
    KvHeads,
    Groups<C>,
    Head,
    Waves<C>,
    Windows<C>,
>;

/// The rotation of a launch's rows, gathered from the positions' table it loads from the config.
pub(crate) type Position<const C: Config> =
    SplitHalf<Head, TableIn<Rotations<C>, rotary::Row<Head>>>;

/// The base model over the body `B` of `N` layers `L`, with the rotary table its launches gather their
/// rows' rotation from.
pub type Over<const C: Config, B, L, const N: usize> = BaseModel<C, B, Position<C>, N, L>;

/// The base model of dimensions `C` and `N` layers `L`, its rows normed by an RMS norm of epsilon `E`.
pub type Base<const C: Config, L, const N: usize, const E: usize> =
    Over<C, CatalogBody<C, L, N, E>, L, N>;

/// The causal model over a [`Base`] and the greedy head, tied to the embedding when `TIED`.
pub type Model<const C: Config, L, const N: usize, const E: usize, const TIED: bool = false> =
    ForCausalLM<C, Base<C, L, N, E>, LmHead<C>, TIED>;

/// The sequence classifier over a [`Base`] and its score head.
pub type Classifier<const C: Config, L, const N: usize, const E: usize> =
    ForSequenceClassification<C, Base<C, L, N, E>, language::Classifier<Hidden<C>>>;

/// The slots of an attention's front: its projections', then its norms'; none holds anything.
type Front = (((), (), ()), (), ());

/// A layer's state slot: its attention's (its front's, its cache stage's, which writes and reads
/// the layer's range of the [`Stack`]'s cache, and its output projection's), then what its
/// projections run with in the call, `A`: their adapters, none by default.
pub type Layer<A = ()> = ((Front, (), ()), A);

/// The state of a launch's layers: the cache, whose blocks hold each layer's as an equal range in
/// layer order, so a layer selects its range by an entry, then the layers' slots `L`.
pub type Stack<'b, L> = (&'b mut Blocks<KvHeads, Head>, L);

/// A launch's body's state: the hidden rows the embedding writes and the layers' state `L`, a
/// [`Stack`], then the final norm's, which holds none.
pub type Body<'s, const C: Config, L> =
    &'s mut ((HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>, L), ());

/// A launch's state: its body's, then the place `O` its head writes the selected rows' outputs in,
/// their tokens by default.
pub type State<'s, const C: Config, L, O = Tokens> = &'s mut (
    ((HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>, L), ()),
    O,
);

/// A LoRA adapter of dimensions `C` over memory `X`: each layer's [`Terms`].
pub type Adapter<const C: Config, const LAYERS: usize, X> = [Terms<C, X>; LAYERS];

/// One layer's terms of an [`Adapter`]: the updates of its query, key, value and output projections
/// and of its feed-forward's packed gate/up and down projections.
pub type Terms<const C: Config, X> = Projections<
    Factors<Rank<1>, Hidden<C>, Width<QueryHeads<C>, Head>, X>,
    Factors<Rank<1>, Hidden<C>, Width<KvHeads, Head>, X>,
    Factors<Rank<1>, Hidden<C>, Width<KvHeads, Head>, X>,
    Factors<Rank<1>, QueryWidth<C>, Hidden<C>, X>,
    lora::GateUp<Factors<Rank<2>, Hidden<C>, GateUp<Intermediate<C>>, X>>,
    Factors<Rank<1>, Intermediate<C>, Hidden<C>, X>,
>;

/// An update's `[K, In]` and `[Out, K]` factors in memory `X`.
type Factors<K, In, Out, X> = lora::Term<
    <X as Memory>::Tensor<bf16, Chip, m![K, In]>,
    <X as Memory>::Tensor<bf16, Chip, m![Out, K]>,
>;

/// A selection of a launch's rows over `K` rank columns: one on the rows that run with its
/// adapter, zero on every other.
pub type Selection<K> = HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, K]>;

/// The selections of a call's `N` adapters, over one term's rank columns, then over the packed
/// gate/up term's.
pub type Selections<const N: usize> = ([Selection<Rank<1>>; N], [Selection<Rank<2>>; N]);

/// What each layer's projections run with in a call of `N` adapters of dimensions `C`: each
/// adapter's term of the projection, and its selection of the launch's rows.
pub type Adapted<'t, const C: Config, const N: usize> = Projections<
    Projected<'t, Width<QueryHeads<C>, Head>, Hidden<C>, Rank<1>, N>,
    Projected<'t, Width<KvHeads, Head>, Hidden<C>, Rank<1>, N>,
    Projected<'t, Width<KvHeads, Head>, Hidden<C>, Rank<1>, N>,
    Projected<'t, Hidden<C>, QueryWidth<C>, Rank<1>, N>,
    Projected<'t, GateUp<Intermediate<C>>, Hidden<C>, Rank<2>, N>,
    Projected<'t, Hidden<C>, Intermediate<C>, Rank<1>, N>,
>;

/// A projection's adapters from `In` to `Out` features over `K` rank columns.
type Projected<'t, Out, In, K, const N: usize> =
    lora::Adapters<'t, Factors<K, In, Out, Dram>, Selection<K>, N>;

/// What a launch's leaves read beside its token IDs, prepared once before its first layer runs:
/// its rows' rotation and cache slots, its attention work and the rows it returns.
pub type Context<'a, Capacity, Reach, Sequences, Slots, Groups, Waves, W> = (
    attention::Context<
        SplitHalf<Head, group::Rotation<Slots, rotary::Row<Head>>>,
        &'a HbmTensor<i32, Chip, m![Reach]>,
        paged::Context<'a, Sequences, KvHeads, Groups, Head, Waves, W, Capacity>,
    >,
    &'a Selected<Capacity>,
);

/// Layer `layer`'s adapters of `held`, a call's adapters, with their `selections`.
pub fn adapted<'t, const C: Config, const LAYERS: usize, const N: usize>(
    held: [&'t Adapter<C, LAYERS, Dram>; N],
    layer: usize,
    (one, two): &'t Selections<N>,
) -> Adapted<'t, C, N> {
    let terms = held.map(|adapter| &adapter[layer]);
    Projections {
        query: lora::Adapters {
            terms: terms.map(|t| &t.query),
            selections: one,
        },
        key: lora::Adapters {
            terms: terms.map(|t| &t.key),
            selections: one,
        },
        value: lora::Adapters {
            terms: terms.map(|t| &t.value),
            selections: one,
        },
        output: lora::Adapters {
            terms: terms.map(|t| &t.output),
            selections: one,
        },
        gate_up: lora::Adapters {
            terms: terms.map(|t| t.gate_up.term()),
            selections: two,
        },
        down: lora::Adapters {
            terms: terms.map(|t| &t.down),
            selections: one,
        },
    }
}

/// The rows a call runs at most when each attends all of its `W` windows as a work item: the
/// compiled items hold 64 rows of the shared context and 16 of a longer one.
pub const fn rows<W: AxisName>() -> usize {
    if W::SIZE <= Chunks::SIZE { 64 } else { 16 }
}
