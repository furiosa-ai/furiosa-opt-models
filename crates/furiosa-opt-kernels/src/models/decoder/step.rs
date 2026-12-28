//! One launch of a size's step: the causal model it runs in form `P`, the input, operands and
//! state a launch passes it, and the context its rotary table prepares from them once.
//!
//! - The model's rotary table prepares a launch's [`Context`] from its [`Operands`] once (the
//!   work's counts read, the rows' rotation gathered); the body and head then run over spans of
//!   the live rows, each layer on its range of the launch's cache, and the head reads the selected
//!   rows' tokens out tile by tile.
//! - The envelope a launch is compiled for is the size's [`Decode`]: its rows, and the context its
//!   rotary table, prompt chunks and work items cover, its windows' [`Positions`].

use super::Decode;
use crate::models::decoder::catalog::{
    self, ForCausalLM, ForSequenceClassification, Geometry, Head, KvHeads,
};
use crate::models::decoder::qwen3::{CatalogBody, LmHead, QueryHeads, tiles};
use crate::modules::attention::{self, key_value};
use crate::modules::generic::Named;
use crate::modules::language::{self, Selected};
use crate::modules::lora::{self, Rank};
use crate::ops::functional::activation::swiglu::GateUp;
use crate::ops::functional::attention::full::paged;
use crate::ops::functional::attention::gqa::Cache;
use crate::ops::functional::embedding;
use crate::ops::functional::linear::affine::Columns;
use crate::ops::functional::linear::query::matrix::Width;
use crate::ops::functional::normalization::Blocked;
use crate::ops::functional::rotary::group::{self, TableIn};
use crate::ops::functional::rotary::{self, SplitHalf};
use crate::tensor::cache::Blocks;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// The rows of a launch of size `S`; a runtime count of them is live.
pub type Capacity<S> = <S as Decode>::Capacity;

/// The positions a launch of size `S` covers: the context its size is compiled for, the keys of
/// its windows.
pub struct Positions<S>(PhantomData<fn() -> S>);

marker!([S] Positions<S>);

impl<S: Decode + 'static> AxisName for Positions<S> {
    const NAME: Ident = Ident::new("Positions");
    const SIZE: usize = <S as Decode>::Windows::SIZE * Cache::SIZE;
}

/// The rows of a size's rotation table: every position's, then where its queries are tempered every
/// position's again, times its temperature.
pub struct Rotations<S>(PhantomData<fn() -> S>);

marker!([S] Rotations<S>);

impl<S: Decode + 'static> AxisName for Rotations<S> {
    const NAME: Ident = Ident::new("Rotations");
    const SIZE: usize = Positions::<S>::SIZE * (1 + S::TEMPERED as usize);
}

/// The wide waves of a launch of size `S`: those its size's rows take when each attends the whole
/// context under either tiling.
pub struct Waves<S>(PhantomData<fn() -> S>);

marker!([S] Waves<S>);

impl<S: Geometry + Decode + 'static> AxisName for Waves<S> {
    const NAME: Ident = Ident::new("Waves");
    const SIZE: usize = tiles::<S>();
}

/// A launch's attention work: what the host plans and stages for its rows.
pub type Work<S> = paged::Work<
    <S as Decode>::Sequences,
    KvHeads,
    Groups<S>,
    Head,
    Waves<S>,
    <S as Decode>::Windows,
>;

/// A launch's token IDs, one for each of its rows.
pub type Ids<S> = embedding::Ids<Capacity<S>>;

/// A launch's next tokens, one I32 for each selected row in order; rows past them are unspecified.
pub type Tokens<S> = HbmTensor<i32, Chip, m![{ Symbol<Capacity<S>> }]>;

/// A launch's hidden values, a row for each selected row in order; rows past them are unspecified.
pub type Values<S> = HbmTensor<bf16, Chip, m![{ Symbol<Capacity<S>> }, { Symbol<Hidden<S>> }]>;

/// A launch's scores, label columns first, a row for each selected row in order; rows past them
/// are unspecified.
pub type Scores<S> = HbmTensor<f32, Chip, m![{ Symbol<Capacity<S>> }, { Symbol<Columns> }]>;

/// A launch's input: its token IDs, live count and the operands its preparation reads.
pub type Input<'a, S> = language::Input<Capacity<S>, Ids<S>, &'a Operands<S>>;

/// A launch's operands beside its token IDs and live count: its rows, its attention work and the
/// rows it returns; its rows' rotation is gathered in tiles of the size's `Slots`.
pub type Operands<S> = key_value::Operands<
    Capacity<S>,
    <S as Decode>::Reach,
    <S as Decode>::Sequences,
    <S as Decode>::Slots,
    KvHeads,
    Groups<S>,
    Head,
    Waves<S>,
    <S as Decode>::Windows,
>;

/// The rotation of a launch's rows, gathered from the positions' table it loads from the config.
type Position<S, X = Hbm> = SplitHalf<Head, TableIn<Rotations<S>, rotary::Row<Head>, X>>;

/// The base model over the body `B`, with the rotary table its launches gather their rows'
/// rotation from.
pub type Over<S, B, P, X = Hbm> = catalog::Model<S, B, Position<S, X>, P>;

/// The catalog's base model of size `S` in form `P`.
pub type Base<S, P, X = Hbm> = Over<S, CatalogBody<S, P, bf16, X>, P, X>;

/// The catalog's causal model of size `S` in form `P`: the base model and the greedy head.
pub type Model<S, P, X = Hbm> = ForCausalLM<S, Base<S, P, X>, LmHead<S, X>, P>;

/// The catalog's causal model whose launches without adapters run over the schedule its size
/// compiles for the projections' form, and those with adapters over the family's loop.
#[derive(DeviceSend)]
pub struct Scheduled<Model> {
    pub model: Model,
}

/// The catalog's sequence classifier of size `S` in form `P`: the base model and its score head.
pub type Classifier<S, P, X = Hbm> =
    ForSequenceClassification<S, Base<S, P, X>, language::Classifier<Hidden<S>, X>, P>;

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
pub type Body<'s, S, L> = &'s mut (
    (HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity<S>>>, L),
    (),
);

/// A launch's state: its body's, then the place `O` its head writes the selected rows' outputs in,
/// their tokens by default.
pub type State<'s, S, L, O = Tokens<S>> = &'s mut (
    (
        (HbmTensor<bf16, Chip, Blocked<Hidden<S>, Capacity<S>>>, L),
        (),
    ),
    O,
);

/// A LoRA adapter of the catalog's size `S` as PEFT saves it, over memory `X`: each layer's
/// updates of its query, key, value and output projections and of its feed-forward's packed
/// gate/up and down projections.
pub type Adapter<S, X> = Named<
    "base_model",
    Named<"model", Named<"model", Named<"layers", <S as Geometry>::Layers<Terms<S, X>>>>>,
>;

/// One layer's terms of an [`Adapter`].
pub type Terms<S, X> = (
    Named<
        "self_attn",
        (
            (
                Named<"q_proj", Factors<Rank<1>, Hidden<S>, Width<QueryHeads<S>, Head>, X>>,
                Named<"k_proj", Factors<Rank<1>, Hidden<S>, Width<KvHeads, Head>, X>>,
                Named<"v_proj", Factors<Rank<1>, Hidden<S>, Width<KvHeads, Head>, X>>,
            ),
            Named<"o_proj", Factors<Rank<1>, <S as Geometry>::Queries, Hidden<S>, X>>,
        ),
    >,
    Named<
        "mlp",
        (
            lora::GateUp<Factors<Rank<2>, Hidden<S>, GateUp<Intermediate<S>>, X>>,
            Named<"down_proj", Factors<Rank<1>, Intermediate<S>, Hidden<S>, X>>,
        ),
    >,
);

/// An update's `[K, In]` and `[Out, K]` factors in memory `X`.
type Factors<K, In, Out, X> = lora::Term<
    <X as Memory>::Tensor<bf16, Chip, m![K, In]>,
    <X as Memory>::Tensor<bf16, Chip, m![Out, K]>,
>;

type Intermediate<S> = <S as Geometry>::Intermediate;
type Hidden<S> = <S as Geometry>::Hidden;
type Groups<S> = <S as Geometry>::Groups;

/// A selection of a launch's rows over `K` rank columns: one on the rows that run with its
/// adapter, zero on every other.
pub type Selection<S, K> = HbmTensor<bf16, Chip, m![{ Symbol<Capacity<S>> }, K]>;

/// The selections of a call's `N` adapters, over one term's rank columns, then over the packed
/// gate/up term's.
pub type Selections<S, const N: usize> = ([Selection<S, Rank<1>>; N], [Selection<S, Rank<2>>; N]);

/// What each layer's projections run with in a call of `N` adapters of the size `S`: each
/// adapter's term of the projection, and its selection of the launch's rows.
pub type Adapted<'t, S, const N: usize> = lora::Layer<
    Projected<'t, S, Width<QueryHeads<S>, Head>, Hidden<S>, Rank<1>, N>,
    Projected<'t, S, Width<KvHeads, Head>, Hidden<S>, Rank<1>, N>,
    Projected<'t, S, Width<KvHeads, Head>, Hidden<S>, Rank<1>, N>,
    Projected<'t, S, Hidden<S>, <S as Geometry>::Queries, Rank<1>, N>,
    Projected<'t, S, GateUp<Intermediate<S>>, Hidden<S>, Rank<2>, N>,
    Projected<'t, S, Hidden<S>, Intermediate<S>, Rank<1>, N>,
>;

/// A projection's adapters from `In` to `Out` features over `K` rank columns.
type Projected<'t, S, Out, In, K, const N: usize> =
    lora::Adapters<'t, Factors<K, In, Out, Hbm>, Selection<S, K>, N>;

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
pub fn adapted<'t, S: Geometry + Decode + 'static, const N: usize>(
    held: [&'t Adapter<S, Hbm>; N],
    layer: usize,
    (one, two): &'t Selections<S, N>,
) -> Adapted<'t, S, N>
where
    <S as Geometry>::Layers<Terms<S, Hbm>>: AsRef<[Terms<S, Hbm>]>,
{
    let terms = held.map(|adapter| &adapter.0.0.0.0.as_ref()[layer]);
    let (attention, mlp) = (terms.map(|t| &t.0.0), terms.map(|t| &t.1.0));
    lora::Layer {
        query: lora::Adapters {
            terms: attention.map(|t| &t.0.0.0),
            selections: one,
        },
        key: lora::Adapters {
            terms: attention.map(|t| &t.0.1.0),
            selections: one,
        },
        value: lora::Adapters {
            terms: attention.map(|t| &t.0.2.0),
            selections: one,
        },
        output: lora::Adapters {
            terms: attention.map(|t| &t.1.0),
            selections: one,
        },
        gate_up: lora::Adapters {
            terms: mlp.map(|t| t.0.term()),
            selections: two,
        },
        down: lora::Adapters {
            terms: mlp.map(|t| &t.1.0),
            selections: one,
        },
    }
}
