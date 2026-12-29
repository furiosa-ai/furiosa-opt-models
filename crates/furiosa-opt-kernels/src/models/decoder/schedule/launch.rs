//! One launch of a decoder's step: the causal model it runs in form `P`, the input, operands and
//! state a launch passes it, and the context its rotary table prepares from them once.
//!
//! - The model's rotary table prepares a launch's [`Context`] from its [`Operands`] once (the
//!   work's counts read, the rows' rotation gathered); the body and head then run over spans of
//!   the live rows, each layer on its range of the launch's cache, and the head reads the selected
//!   rows' tokens out tile by tile.
//! - Every launch is compiled for one envelope of rows; its rotary table, prompt chunks and work
//!   items cover the context of its model's windows, [`Positions`].

use crate::models::decoder::qwen3::{CatalogBody, LmHead, QueryHeads, tiles};
use crate::models::decoder::{
    Attention, BaseModel, Chunks, ForCausalLM, ForSequenceClassification, Head, KvHeads, Shape,
};
use crate::modules::attention::{self, key_value};
use crate::modules::language::{self, Selected};
use crate::modules::lora::Layer as Projections;
use crate::ops::attention::full::paged;
use crate::ops::attention::gqa::Cache;
use crate::ops::embedding;
use crate::ops::linear::affine::Columns;
use crate::ops::linear::lora::{self, Rank};
use crate::ops::linear::query::matrix::Width;
use crate::ops::normalization::Blocked;
use crate::ops::rotary::{
    self, SplitHalf,
    group::{self, TableIn},
};
use crate::ops::swiglu::GateUp;
use crate::tensor::cache::Blocks;
use crate::tensor::live;
use crate::tensor::memory::{Dram, Memory};
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

// The rotary tiles of a launch's rows.
axes![Slots = 8];

/// The rows of a launch; a runtime count of them is live.
pub type Capacity = live::Rows<1024>;

/// The rows attention reads and writes: a chunk's last query tile reaches up to one tile past the
/// launch's rows.
pub type Reach = live::Rows<2048>;

/// The prompt chunks of a launch.
pub type Sequences = live::Rows<8>;

/// The positions a launch over axes `S` covers: the context they are compiled for, the keys of
/// its windows.
pub struct Positions<S>(PhantomData<fn() -> S>);

impl<S: Shape> AxisName for Positions<S> {
    const NAME: Ident = Ident::new("Positions");
    const SIZE: usize = <<S as Shape>::First as Attention>::Windows::SIZE * Cache::SIZE;
}

/// The wide waves of a launch over axes `S`: those its rows take when each attends the whole
/// context under either tiling.
pub struct Waves<S>(PhantomData<fn() -> S>);

impl<S: Shape> AxisName for Waves<S> {
    const NAME: Ident = Ident::new("Waves");
    const SIZE: usize = tiles::<S>();
}

/// A launch's attention work: what the host packs and stages for its rows.
pub type Work<S> = paged::Work<
    Sequences,
    KvHeads,
    Groups<S>,
    Head,
    Waves<S>,
    <<S as Shape>::First as Attention>::Windows,
>;

/// A launch's token IDs, one for each of its rows.
pub type Ids = embedding::Ids<Capacity>;

/// A launch's next tokens, one I32 for each selected row in order; rows past them are unspecified.
pub type Tokens = HbmTensor<i32, Chip, m![{ Symbol<Capacity> }]>;

/// A launch's hidden values, a row for each selected row in order; rows past them are unspecified.
pub type Values<S> = HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, { Symbol<Hidden<S>> }]>;

/// A launch's scores, label columns first, a row for each selected row in order; rows past them
/// are unspecified.
pub type Scores = HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, { Symbol<Columns> }]>;

/// A launch's input: its token IDs, live count and the operands its preparation reads.
pub type Input<'a, S> = language::Input<Capacity, Ids, &'a Operands<S>>;

/// A launch's operands beside its token IDs and live count: its rows, its attention work and the
/// rows it returns; its rows' rotation is gathered in [`Slots`] tiles.
pub type Operands<S> = key_value::Operands<
    Capacity,
    Reach,
    Sequences,
    Slots,
    KvHeads,
    Groups<S>,
    Head,
    Waves<S>,
    <<S as Shape>::First as Attention>::Windows,
>;

/// The rotation of a launch's rows, gathered from the positions' table it loads from the config.
type Position<S, X = Dram> = SplitHalf<Head, TableIn<Positions<S>, rotary::Row<Head>, X>>;

/// The base model over the body `B`, with the rotary table its launches gather their rows'
/// rotation from.
pub type Over<S, B, P, H, const N: usize, X = Dram> = BaseModel<S, B, Position<S, X>, N, P, H>;

/// The base model of axes `S` and `N` layers in form `P`, its query and key heads normed by `H` and
/// its rows by an RMS norm of epsilon `E`.
pub type Base<S, P, H, const N: usize, const E: usize> =
    Over<S, CatalogBody<S, P, bf16, H, N, E, Dram>, P, H, N>;

/// The causal model over a [`Base`] and the greedy head, tied to the embedding when `TIED`.
pub type Model<S, P, H, const N: usize, const E: usize, const TIED: bool = false> =
    ForCausalLM<S, Base<S, P, H, N, E>, LmHead<S, Dram>, P, TIED>;

/// The sequence classifier over a [`Base`] and its score head.
pub type Classifier<S, P, H, const N: usize, const E: usize> =
    ForSequenceClassification<S, Base<S, P, H, N, E>, language::Classifier<Hidden<S>>, P>;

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
pub type Body<'s, S, L> = &'s mut ((HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity>>, L), ());

/// A launch's state: its body's, then the place `O` its head writes the selected rows' outputs in,
/// their tokens by default.
pub type State<'s, S, L, O = Tokens> = &'s mut (
    ((HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity>>, L), ()),
    O,
);

/// A LoRA adapter of axes `S` over memory `X`: each layer's [`Terms`].
pub type Adapter<S, const LAYERS: usize, X> = [Terms<S, X>; LAYERS];

/// One layer's terms of an [`Adapter`]: the updates of its query, key, value and output projections
/// and of its feed-forward's packed gate/up and down projections.
pub type Terms<S, X> = Projections<
    Factors<Rank<1>, Hidden<S>, Width<QueryHeads<S>, Head>, X>,
    Factors<Rank<1>, Hidden<S>, Width<KvHeads, Head>, X>,
    Factors<Rank<1>, Hidden<S>, Width<KvHeads, Head>, X>,
    Factors<Rank<1>, <<S as Shape>::First as Attention>::QueryWidth, Hidden<S>, X>,
    lora::GateUp<Factors<Rank<2>, Hidden<S>, GateUp<Intermediate<S>>, X>>,
    Factors<Rank<1>, Intermediate<S>, Hidden<S>, X>,
>;

/// An update's `[K, In]` and `[Out, K]` factors in memory `X`.
type Factors<K, In, Out, X> = lora::Term<
    <X as Memory>::Tensor<bf16, Chip, m![K, In]>,
    <X as Memory>::Tensor<bf16, Chip, m![Out, K]>,
>;

type Intermediate<S> = <S as Shape>::Intermediate;
type Hidden<S> = <S as Shape>::Hidden;
type Groups<S> = <<S as Shape>::First as Attention>::Groups;

/// A selection of a launch's rows over `K` rank columns: one on the rows that run with its
/// adapter, zero on every other.
pub type Selection<K> = HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, K]>;

/// The selections of a call's `N` adapters, over one term's rank columns, then over the packed
/// gate/up term's.
pub type Selections<const N: usize> = ([Selection<Rank<1>>; N], [Selection<Rank<2>>; N]);

/// What each layer's projections run with in a call of `N` adapters of axes `S`: each
/// adapter's term of the projection, and its selection of the launch's rows.
pub type Adapted<'t, S, const N: usize> = Projections<
    Projected<'t, Width<QueryHeads<S>, Head>, Hidden<S>, Rank<1>, N>,
    Projected<'t, Width<KvHeads, Head>, Hidden<S>, Rank<1>, N>,
    Projected<'t, Width<KvHeads, Head>, Hidden<S>, Rank<1>, N>,
    Projected<'t, Hidden<S>, <<S as Shape>::First as Attention>::QueryWidth, Rank<1>, N>,
    Projected<'t, GateUp<Intermediate<S>>, Hidden<S>, Rank<2>, N>,
    Projected<'t, Hidden<S>, Intermediate<S>, Rank<1>, N>,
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
pub fn adapted<'t, S: Shape, const LAYERS: usize, const N: usize>(
    held: [&'t Adapter<S, LAYERS, Dram>; N],
    layer: usize,
    (one, two): &'t Selections<N>,
) -> Adapted<'t, S, N> {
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
