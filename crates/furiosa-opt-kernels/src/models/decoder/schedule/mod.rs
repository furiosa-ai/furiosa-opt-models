//! A decoder run by its family's loops over its layers and its row tiles.
//!
//! - Attention is a decoder's only step that reads other tokens' rows: a layer attends once every
//!   row tile of the launch stored its queries, keys and values. Every other op reads only its own
//!   token, so the work from one attention to the next runs tile by tile in one pass.
//! - That work is a [`Tokenwise`] of the end of one part and the start of the next. It takes a
//!   tile of the part's attention output and of the part's input rows, the residual's other term,
//!   and stores the tile of the next part's input rows with its queries, keys and values for the
//!   next attention, its state. A part is a layer after its attention, or the embedding; the next
//!   part a layer up to its attention's store, or the head.
//! - The cut of a layer at its attention is private to the impls here, written once for the
//!   pre-norm layer of Qwen3, Llama and Mistral at every size and in every projection form. It is
//!   generic in the layer's leaves, each of which takes the cut's steps its own way: the
//!   block-scaled output projection projects a tile over three steps, the dense one in the last
//!   of them; Llama's and Mistral's head norms, `()`, leave the heads as projected.
//! - [`Decoder`] runs the loops: the first layer's stores over the embedded tiles, then for each
//!   layer its attention and, tile by tile, the work up to the next store or the head.
//! - The DMA engine serves transfers in issue order, so weights issue one part ahead of their use
//!   and behind the small transfers of the work they overlap: the first gate/up pair behind the
//!   output projection's rows, the second down panel behind the last gate/up pair, the third
//!   behind the down's inputs, the next layer's value and key projections and its query
//!   projection's first half behind it, the second half behind the exchange that ends the down
//!   projection, and the next layer's output projection behind its last period's rows, while the
//!   period's passes run. An attention's
//!   working set fills most of data memory, so only the first down panel lands during one, once
//!   its last history is in flight. A form whose leaves land nothing ahead takes the same steps,
//!   doing nothing in them.

use crate::Module;
use crate::models::decoder::form::BlockScaled;
use crate::models::decoder::qwen3::{self, LmHead, QueryHeads, fp8};
use crate::models::decoder::{
    self, ForCausalLM, ForSequenceClassification, Form, Geometry, Head, HeadMajorForm, KvHeads,
};
use crate::modules::attention::{self, Attention, NormalizedQkv, Positioned, Projection};
use crate::modules::language::{self, Backbone, Call, Classifier, Selected};
use crate::modules::lora::States;
use crate::modules::transformer::PreNorm;
use crate::ops::Begin;
use crate::ops::attention::full::paged::Retained;
use crate::ops::embedding;
use crate::ops::index::{gather::Gather, scatter::Scatter};
use crate::ops::linear::query::group::{Group, TilePair, Tiles};
use crate::ops::linear::query::launch::{Launch, Next, Normalized};
use crate::ops::linear::query::{self, Tile};
use crate::ops::normalization::span::{Owned, Span, Stage, Tiled};
use crate::ops::normalization::{Blocked, RmsNorm};
use crate::ops::pointwise::{SwiGlu, add::Add};
use crate::ops::rotary::group::{self, ToDm};
use crate::ops::rotary::{Rotary, Row, SplitHalf};
use crate::ops::swiglu::{self, Mlp};
use crate::tensor::cache::{self, Blocks};
use crate::tensor::live::{self, Fill, Live, Spill};
use crate::tensor::memory::{Depth, Dram, SliceLayer, Transfer};
use crate::tensor::parallel::Chip;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

mod channel;
pub(crate) mod launch;
pub(crate) mod nvfp4;
mod rows;

/// The work between two attentions on one row tile: the end of `A`, then the start of `B`.
struct Tokenwise<A, B>(A, B);

/// A decoder run by its family's loops over its layers and its row tiles.
struct Decoder<M>(M);

/// The family's layer of the size `Z` whose projections hold form `P` and whose heads `N` norms: a
/// [`Layer`] of the form's leaves.
type SizedLayer<P, Z, N, const E: usize> = qwen3::Layer<Z, P, bf16, N, E, Dram>;
/// A pre-norm layer of the size `Z` over the leaves its form chooses: the query, key and value
/// projections `Q`, `K`, `V`, their head norms `QN`, `KN`, the attention `A`, the output projection
/// `O` and the MLP's gate/up and down projections `G`, `D`; the family's layer in every form.
type Layer<Z, Q, K, V, QN, KN, A, O, G, D, const E: usize> = PreNorm<
    attention::Cached<
        NormalizedQkv<Projection<Q, K, V>, QN, KN>,
        Rotary<Head>,
        Scatter,
        Gather,
        A,
        O,
    >,
    Mlp<Width<Z>, Intermediate<Z>, G, D>,
    Norm<Z, E>,
    Add,
>;
/// The layer's output projection in form `P`.
type OutputProjection<P, Z> =
    <P as HeadMajorForm>::Output<<Z as Geometry>::Queries, Width<Z>, Dram>;
/// The layer's down projection in form `P`.
type DownProjection<P, Z> = <P as HeadMajorForm>::Down<Width<Z>, Intermediate<Z>, Dram>;
type Capacity = decoder::Capacity;
type Reach = decoder::Reach;
type Width<Z> = <Z as Geometry>::Hidden;
type Intermediate<Z> = <Z as Geometry>::Intermediate;
type Groups<Z> = <Z as Geometry>::Groups;
/// A launch's rows of the hidden width in HBM: the embedded rows, a layer's input, the head's rows.
type Rows<Z> = HbmTensor<bf16, Chip, Blocked<Width<Z>, Capacity>>;
/// A launch's rows of each KV head and query group: its queries, or what its attention gives.
type QueryRows<Z> =
    HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<Z>> }, Head]>;
/// A launch's rows of each KV head: its keys or its values.
type KeyRows = HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>;
type Norm<Z, const E: usize> = RmsNorm<Width<Z>, E, Chip>;
/// The final norm, where the head starts.
type FinalNorm<Z, const E: usize> = Norm<Z, E>;
/// A norm's gain staged for a tile's rows.
type Gain<Z, const E: usize> = <Stage as Module<&'static Norm<Z, E>>>::Output;
/// A launch's call as its layers read it: the context its rotary table prepares and its token IDs.
type Launched<'c, 'a, Z> = Call<
    'c,
    decoder::Context<
        'a,
        Capacity,
        Reach,
        launch::Sequences,
        launch::Slots,
        Groups<Z>,
        decoder::Waves<Z>,
        <Z as Geometry>::Windows,
    >,
    decoder::Ids,
>;
/// A row tile of a launch, as the work between two attentions passes it on.
type RowTile<Z> = Live<Owned<Width<Z>, Span>, Capacity>;
/// A launch's period of group `G`, a pair of tiles or its last single tile, as the value
/// projection's form stages it in `F`.
type Period<'n, G, Z, F> = Next<'n, G, Width<Z>, F, Capacity>;
/// A period's queries of `G` tiles, as every form's head norm leaves them for the rotation.
type Queries<G, Z> = query::Queries<G, QueryHeads<Z>, Head>;
/// A period's keys of `G` tiles, as their head norm leaves them, or its values, as projected.
type Pairs<G> = query::Pairs<G, KvHeads, Head>;
/// A launch's rotation: each slot's coefficients.
type Rotation = SplitHalf<Head, group::Rotation<launch::Slots, Row<Head>>>;
/// A period's rotation coefficients landed in the slices of its queries, for periods of `G` tiles.
type Coefficients<G, Z> = <ToDm<G, QueryHeads<Z>> as Module<(&'static Rotation, usize)>>::Output;
/// A span tile of the attended rows as the output projection's steps take it, with what its form
/// landed.
type Projecting<'o, 'r, Z, L> = (&'o mut L, Live<&'r QueryRows<Z>, Capacity>);

/// What a layer's start stores of a launch's tiles: their rows, which its end reads after the
/// attention, and their queries, keys and values, which the attention reads.
struct Stored<Z: Geometry> {
    rows: Rows<Z>,
    queries: QueryRows<Z>,
    retained: (KeyRows, KeyRows),
}

/// The rows a layer's attention attends of a launch.
struct Attended<Z: Geometry>(QueryRows<Z>);

/// A tile of a layer's attention output: the attended rows and the output projection over them,
/// `L` as its form lands it.
type Output<'p, Z, L> = (Live<&'p Attended<Z>, Capacity>, &'p mut L);

/// One layer's places of a launch: what its start stores and what its attention attends.
struct Places<Z: Geometry> {
    stored: Stored<Z>,
    attended: Attended<Z>,
}

impl<Z: Geometry> Places<Z> {
    fn new() -> Self {
        Self {
            stored: Stored {
                rows: HbmTensor::new(),
                queries: HbmTensor::new(),
                retained: (HbmTensor::new(), HbmTensor::new()),
            },
            attended: Attended(HbmTensor::new()),
        }
    }
}

// # The cut of a pre-norm layer at its attention

/// A layer of the size `Z` cut at its attention: the steps of the work between two attentions
/// that run its leaves, each over one row tile. The work's order is [`Tokenwise`]'s; a layer shape
/// gives the steps.
trait Cut<Z: Geometry + 'static, A: States> {
    /// Its front begun for a tile's rows.
    type Begun;
    /// Its front landed for a tile's rows.
    type Front;
    /// Its output projection as its form lands it, in the place every layer's lands in.
    type Landed;
    /// Its down projection's first weight panel as its form lands it at its attention's boundary.
    type First;
    /// A tile between its MLP's two steps.
    type Staged;
    /// A tile whose down projection exchanges its row halves.
    type Exchanging;

    /// Its front begun for the rows of `tile`: all of it but what lands behind the exchange that
    /// ends the previous layer's down projection.
    fn front(&self, device: &mut Device, tile: Live<(), Capacity>) -> Self::Begun;

    /// Its `front`, begun, landed for the rows of `tile`.
    fn land(
        &self,
        device: &mut Device,
        tile: Live<(), Capacity>,
        front: Self::Begun,
    ) -> Self::Front;

    /// A tile's input `rows` through it up to its attention's store, its `front` landed: the input
    /// norm, then every period's queries, keys and values, head-normed, rotated and stored in
    /// `stored`, and the rows stored there for the residual. A launch's `last` tile also lands its
    /// output projection in `landed`, which the layer before has read by then.
    fn start(
        &self,
        device: &mut Device,
        call: Launched<'_, '_, Z>,
        front: Self::Front,
        rows: RowTile<Z>,
        state: (&mut Stored<Z>, &mut A),
        ahead: (&mut Self::Landed, usize),
    );

    /// A tile through it from its attention to its MLP's second step, given a tile `output` of its
    /// attention output and `input` of its input rows in HBM: the output projection, the attention
    /// residual and the MLP's first step on its norm.
    fn end(
        &self,
        device: &mut Device,
        output: Output<'_, Z, Self::Landed>,
        input: Live<&Rows<Z>, Capacity>,
        adapters: &mut A,
    ) -> Self::Staged;

    /// A `staged` tile through its MLP's second step, the down projection with its `first` panel,
    /// up to the exchange of its row halves.
    fn exchange(
        &self,
        device: &mut Device,
        staged: Self::Staged,
        first: &Self::First,
    ) -> Self::Exchanging;

    /// An `exchanging` tile's row halves summed, and the MLP residual; the rows.
    fn update(
        &self,
        device: &mut Device,
        exchanging: Self::Exchanging,
        adapters: &mut A,
    ) -> RowTile<Z>;
}

/// The forms a layer's input norm, projections and head norms take for a tile's rows: the norm's
/// gain, the value and key forms, the query form, begun or landed, and the two head norms' forms.
struct Front<G, V, K, Q, QN, KN> {
    gain: G,
    value: V,
    key: K,
    query: Q,
    query_norm: QN,
    key_norm: KN,
}

/// A tile between steps of its MLP: the down projection's state `R`, and the rows of the attention
/// residual, which the MLP residual adds to.
struct Staged<R, Z: Geometry> {
    ready: R,
    attended: RowTile<Z>,
}

/// The pre-norm layer, in every form whose leaves take each step. The value projection's form
/// `VB`, begun, begins the launch whose periods it stages in `F` and gives as `PP` (pairs of tiles)
/// and `PS` (single tiles); the key and query forms `KB`, `QB` give a period's heads `KHP`, `QHP`
/// (`KHS`, `QHS`), which the head norms' forms `KNB`, `QNB` leave as the rotation reads them; the
/// query form lands as `QS` first. The output projection lands as `OL`; the MLP's gate/up form
/// `GB` begins as `GS` and gives `GO` and its gating `SO`, whose down projection lands a weight
/// panel as `DP` and its first one in a place `DF`, stages the product as `DS`, lands its inputs
/// as `DL` and, with its last panel, as `DR`, and exchanges its row halves as `DX`.
impl<
    Z,
    H,
    const E: usize,
    const C: usize,
    const L: usize,
    Q,
    K,
    V,
    QN,
    KN,
    A,
    O,
    G,
    D,
    VB,
    F,
    KB,
    QS,
    QB,
    QNB,
    KNB,
    PP,
    PS,
    QHP,
    QHS,
    KHP,
    KHS,
    OL,
    GB,
    GS,
    GO,
    SO,
    DP,
    DF,
    DS,
    DL,
    DR,
    DX,
    T,
> Cut<Z, T> for Layer<Z, Q, K, V, QN, KN, A, O, G, D, E>
where
    T: States,
    Z: Geometry<KvHeads = KvHeads, Head = Head, Hidden = H> + 'static,
    H: Tiled<Capacity = live::Rows<C>, Last = live::Rows<L>>,
    swiglu::Down<Intermediate<Z>>: AxisName,
    V: Module<(Begin<()>, Live<(), Capacity>), Output = VB>,
    VB: Module<(Begin<()>, Live<(), Capacity>), Output = Launch<Width<Z>, F, Capacity>>
        + for<'n> Module<(Begin<Period<'n, TilePair, Z, F>>, Live<(), Capacity>), Output = ()>
        + for<'n> Module<(Period<'n, TilePair, Z, F>, Live<(), Capacity>), Output = PP>
        + for<'n> Module<(Period<'n, Tiles<1>, Z, F>, Live<(), Capacity>), Output = PS>
        + for<'r, 'x> Module<(&'r PP, Live<(), Capacity>, &'x mut T::Value), Output = Pairs<TilePair>>
        + for<'r, 'x> Module<(&'r PS, Live<(), Capacity>, &'x mut T::Value), Output = Pairs<Tiles<1>>>,
    K: Module<(Begin<()>, Live<(), Capacity>), Output = KB>,
    KB: for<'r, 'x> Module<(&'r PP, Live<(), Capacity>, &'x mut T::Key), Output = KHP>
        + for<'r, 'x> Module<(&'r PS, Live<(), Capacity>, &'x mut T::Key), Output = KHS>,
    Q: Module<(Begin<Begin<()>>, Live<(), Capacity>), Output = Begin<QS>>
        + Module<(Begin<QS>, Live<(), Capacity>), Output = QB>,
    QB: for<'r, 'x> Module<(&'r PP, Live<(), Capacity>, &'x mut T::Query), Output = QHP>
        + for<'r, 'x> Module<(&'r PS, Live<(), Capacity>, &'x mut T::Query), Output = QHS>,
    QN: Module<(Begin<()>, Live<(), Capacity>), Output = QNB>,
    QNB: Module<(QHP, Live<(), Capacity>), Output = Queries<TilePair, Z>>
        + Module<(QHS, Live<(), Capacity>), Output = Queries<Tiles<1>, Z>>,
    KN: Module<(Begin<()>, Live<(), Capacity>), Output = KNB>,
    KNB: Module<(KHP, Live<(), Capacity>), Output = Pairs<TilePair>>
        + Module<(KHS, Live<(), Capacity>), Output = Pairs<Tiles<1>>>,
    O: Module<Begin<()>, Output = OL>
        + for<'g> Module<&'g mut OL, Output = ()>
        + for<'o, 'r> Module<
            Begin<Begin<Projecting<'o, 'r, Z, OL>>>,
            Output = Begin<Projecting<'o, 'r, Z, OL>>,
        > + for<'o, 'r> Module<Begin<Projecting<'o, 'r, Z, OL>>, Output = Projecting<'o, 'r, Z, OL>>
        + for<'o, 'r, 'x> Module<
            (Projecting<'o, 'r, Z, OL>, &'x mut T::Output),
            Output = Owned<Width<Z>, Span>,
        >,
    G: Module<Begin<()>, Output = GB>
        + for<'r> Module<Begin<(GB, Live<&'r Owned<Width<Z>, Span>, Capacity>)>, Output = GS>
        + for<'r, 'x> Module<
            (
                (GS, Live<&'r Owned<Width<Z>, Span>, Capacity>),
                &'x mut T::GateUp,
            ),
            Output = GO,
        >,
    SwiGlu: Module<Live<GO, Capacity>, Output = SO>,
    D: Module<Begin<usize>, Output = DP>
        + Module<Begin<Begin<()>>, Output = DF>
        + Module<Begin<(Live<SO, Capacity>, ())>, Output = DS>
        + Module<Live<(DS, DP), Capacity>, Output = DL>
        + Module<(DL, DP), Output = DR>
        + for<'f> Module<Begin<Live<(DR, &'f DF), Capacity>>, Output = DX>
        + for<'x> Module<(Live<DX, Capacity>, &'x mut T::Down), Output = Owned<Width<Z>, Span>>,
{
    type Begun = Front<Gain<Z, E>, VB, KB, Begin<QS>, QNB, KNB>;
    type Front = Front<Gain<Z, E>, VB, KB, QB, QNB, KNB>;
    type Landed = OL;
    type First = DF;
    type Staged = Staged<DR, Z>;
    type Exchanging = Staged<DX, Z>;

    fn front(&self, device: &mut Device, tile: Live<(), Capacity>) -> Self::Begun {
        let PreNorm {
            input_layernorm: norm,
            self_attn: attention,
            ..
        } = self;
        let Attention {
            qkv:
                Positioned {
                    projection:
                        NormalizedQkv {
                            projection: Projection { query, key, value },
                            query_norm,
                            key_norm,
                        },
                    ..
                },
            ..
        } = attention;
        let value = value.forward(&mut *device, (Begin(()), tile));
        let gain = Module::forward(&Stage, &mut *device, norm);
        let key = key.forward(&mut *device, (Begin(()), tile));
        let query = query.forward(&mut *device, (Begin(Begin(())), tile));
        let query_norm = query_norm.forward(&mut *device, (Begin(()), tile));
        let key_norm = key_norm.forward(&mut *device, (Begin(()), tile));
        Front {
            gain,
            value,
            key,
            query,
            query_norm,
            key_norm,
        }
    }

    fn land(
        &self,
        device: &mut Device,
        tile: Live<(), Capacity>,
        front: Self::Begun,
    ) -> Self::Front {
        let PreNorm {
            self_attn: attention,
            ..
        } = self;
        let Attention {
            qkv:
                Positioned {
                    projection:
                        NormalizedQkv {
                            projection: Projection { query, .. },
                            ..
                        },
                    ..
                },
            ..
        } = attention;
        let Front {
            gain,
            value,
            key,
            query: begun,
            query_norm,
            key_norm,
        } = front;
        Front {
            gain,
            value,
            key,
            query: query.forward(device, (begun, tile)),
            query_norm,
            key_norm,
        }
    }

    fn start(
        &self,
        device: &mut Device,
        call: Launched<'_, '_, Z>,
        front: Self::Front,
        rows: RowTile<Z>,
        (stored, adapters): (&mut Stored<Z>, &mut T),
        (projecting, last): (&mut OL, usize),
    ) {
        let PreNorm {
            self_attn: attention,
            ..
        } = self;
        let Attention {
            qkv: Positioned { positions, .. },
            output,
            ..
        } = attention;
        let Front {
            gain,
            value,
            key,
            query,
            query_norm,
            key_norm,
        } = front;
        let tile = rows.with(());
        let mut launch = value.forward(&mut *device, (Begin(()), tile));
        let normalized = gain.forward(&mut *device, &rows);
        // The rows the periods read lie apart from the launch, which the period loops carry.
        let mut home = Normalized::new();
        home.spill(&mut *device, normalized.value(), (tile, tile.rows()));
        let rotation = &call.context.0.positions;
        type Pair = <TilePair as Group>::Period;
        let pairs = tile.count::<Tile>() / 2;
        let single = tile.count::<Tile>() % 2;
        let most = Capacity::SIZE / Pair::SIZE;
        for _ in 0..(pairs + most - 1) / most {
            let begin = Begin(launch.period::<TilePair>(&home, 0));
            value.forward(&mut *device, (begin, tile));
        }
        for at in 0..pairs {
            let start = tile.tile::<Pair>(at).start();
            let next = launch.period::<TilePair>(&home, at);
            let landed = value.forward(&mut *device, (next, tile));
            // A period's coefficients land behind its rows and ahead of its projection: commands
            // issue in order, and the projection holds back the ones behind it until it ends.
            let landing = ToDm::<TilePair, QueryHeads<Z>>(PhantomData);
            let landed = (
                Module::forward(&landing, &mut *device, (rotation, start / Pair::SIZE)),
                landed,
            );
            // The launch's last period lands the output projection while its passes run: only the
            // next layer's attention waits for the stores queued behind it.
            for _ in 0..last * (1 - single) * (1 - (pairs - 1 - at).min(1)) {
                output.forward(&mut *device, &mut *projecting);
            }
            period(
                device,
                positions,
                ((&query, &key, &value), (&query_norm, &key_norm)),
                tile,
                landed,
                start,
                (stored, adapters),
            );
        }
        // A tile's rows store under its last period's chain, where the DMA queue idles: behind the
        // period's rows and coefficients when it is a single tile, else after the pairs.
        for _ in 0..1 - single {
            stored.rows.spill(&mut *device, rows.value(), tile);
        }
        for _ in 0..single {
            let start = tile.tile::<Tile>(2 * pairs).start();
            let next = launch.period::<Tiles<1>>(&home, pairs);
            let landed = value.forward(&mut *device, (next, tile));
            let landing = ToDm::<Tiles<1>, QueryHeads<Z>>(PhantomData);
            let landed = (
                Module::forward(&landing, &mut *device, (rotation, start / Tile::SIZE)),
                landed,
            );
            stored.rows.spill(&mut *device, rows.value(), tile);
            for _ in 0..last {
                output.forward(&mut *device, &mut *projecting);
            }
            period(
                device,
                positions,
                ((&query, &key, &value), (&query_norm, &key_norm)),
                tile,
                landed,
                start,
                (stored, adapters),
            );
        }
    }

    fn end(
        &self,
        device: &mut Device,
        (attended, landed): Output<'_, Z, OL>,
        input: Live<&Rows<Z>, Capacity>,
        adapters: &mut T,
    ) -> Self::Staged {
        let PreNorm {
            self_attn: attention,
            attention_add: sum,
            post_attention_layernorm: norm,
            mlp,
            ..
        } = self;
        let Attention { output, .. } = attention;
        let (gate_up, down) = mlp.parts();
        let tile = input.with(());
        let gain = Module::forward(&Stage, &mut *device, norm);
        let rows = attended.with(&attended.value().0);
        let begun = output.forward(&mut *device, Begin(Begin((&mut *landed, rows))));
        // The input rows land behind the output projection's rows: the residual reads them only
        // after the projection, and the cross-cluster sync of their store then waits here.
        let input = tile.with(input.value().fill(&mut *device, tile));
        // The first gate/up pair lands behind both, under the projection's passes: the down's
        // first panel landed at the attention's boundary, the projection's weights before it.
        let ahead = gate_up.forward(&mut *device, Begin(()));
        let begun = output.forward(&mut *device, begun);
        let projected = tile.with(output.forward(&mut *device, (begun, adapters.output())));
        let attended = sum.forward(&mut *device, (&input, &projected));
        let normalized = gain.forward(&mut *device, &attended);
        let rows = tile.with(normalized.value());
        let begun = gate_up.forward(&mut *device, Begin((ahead, rows)));
        // The second down panel lands under the last gate/up pair's contractions, the third under
        // the first two projections: behind the down's inputs, so the product's store is not.
        let second = down.forward(&mut *device, Begin(1usize));
        let projected = gate_up.forward(&mut *device, ((begun, rows), adapters.gate_up()));
        let product = SwiGlu.forward(&mut *device, tile.with(projected));
        let product = tile.with(product);
        let staged = down.forward(&mut *device, Begin((product, ())));
        let landing = down.forward(&mut *device, tile.with((staged, second)));
        let third = down.forward(&mut *device, Begin(2usize));
        let ready = down.forward(&mut *device, (landing, third));
        Staged { ready, attended }
    }

    fn exchange(&self, device: &mut Device, staged: Self::Staged, first: &DF) -> Self::Exchanging {
        let PreNorm { mlp, .. } = self;
        let (_, down) = mlp.parts();
        let Staged { ready, attended } = staged;
        let tile = attended.with(());
        let ready = down.forward(device, Begin(tile.with((ready, first))));
        Staged { ready, attended }
    }

    fn update(
        &self,
        device: &mut Device,
        exchanging: Self::Exchanging,
        adapters: &mut T,
    ) -> RowTile<Z> {
        let PreNorm {
            mlp, mlp_add: sum, ..
        } = self;
        let (_, down) = mlp.parts();
        let Staged { ready, attended } = exchanging;
        let tile = attended.with(());
        let fed = tile.with(down.forward(&mut *device, (tile.with(ready), adapters.down())));
        sum.forward(device, (&attended, &fed))
    }
}

/// A tile of the embedded rows through the first layer up to its attention's store, its
/// projections running with `adapters`, the tile's rows stored as the first layer's input; a
/// launch's last tile lands the layer's output projection `ahead`.
impl<'l, 'c, 'a, 's, Z: Geometry + 'static, T: States, X: Cut<Z, T, Landed = L>, L>
    Module<(
        Live<(), Capacity>,
        Launched<'c, 'a, Z>,
        (&'s mut Stored<Z>, &'s mut T, (&'s mut L, usize)),
    )> for Tokenwise<&'l Rows<Z>, &'l X>
where
    Rows<Z>: Fill<Device, Live<(), Capacity>, Rows = Owned<Width<Z>, Span>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (tile, call, (stored, adapters, ahead)): (
            Live<(), Capacity>,
            Launched<'c, 'a, Z>,
            (&'s mut Stored<Z>, &'s mut T, (&'s mut L, usize)),
        ),
    ) -> Self::Output {
        let Self(embedded, layer) = *self;
        let begun = layer.front(device, tile);
        let front = layer.land(device, tile, begun);
        let rows = tile.with(embedded.fill(&mut *device, tile));
        layer.start(device, call, front, rows, (stored, adapters), ahead)
    }
}

/// A tile through a layer from its attention, its input rows read where they are stored, and the
/// next layer up to its attention's store, each layer's projections running with its adapters, the
/// next layer's input rows stored in their place. The next layer's front lands while this one's
/// MLP projects, all of it but what would delay the exchange that ends the down projection, which
/// lands behind it; the down projection reads the `first` panel its attention landed, and a
/// launch's `last` tile lands the next layer's output projection where this one's was read.
impl<
    'l,
    'c,
    'a,
    'p,
    's,
    'f,
    Z: Geometry + 'static,
    T: States,
    X: Cut<Z, T, Landed = L, First = F>,
    L,
    F,
>
    Module<(
        Output<'p, Z, L>,
        Launched<'c, 'a, Z>,
        (&'s mut Stored<Z>, (&'s mut T, &'s mut T), (&'f F, usize)),
    )> for Tokenwise<&'l X, &'l X>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((attended, landed), call, (stored, (adapters, following), (first, last))): (
            Output<'p, Z, L>,
            Launched<'c, 'a, Z>,
            (&'s mut Stored<Z>, (&'s mut T, &'s mut T), (&'f F, usize)),
        ),
    ) -> Self::Output {
        let Self(layer, next) = *self;
        let tile = attended.with(());
        let output = (attended, &mut *landed);
        let staged = layer.end(device, output, tile.with(&stored.rows), adapters);
        let begun = next.front(device, tile);
        let exchanging = layer.exchange(device, staged, first);
        let front = next.land(device, tile, begun);
        let rows = layer.update(device, exchanging, adapters);
        next.start(
            device,
            call,
            front,
            rows,
            (stored, following),
            (landed, last),
        )
    }
}

/// A tile through the last layer from its attention, its input rows read where they are stored, its
/// projections running with `adapters` and its down projection with the `first` panel its
/// attention landed, and the final norm; the head's rows.
impl<
    'l,
    'c,
    'a,
    'p,
    'i,
    's,
    'f,
    Z: Geometry + 'static,
    T: States,
    X: Cut<Z, T, Landed = L, First = F>,
    L,
    F,
    const E: usize,
>
    Module<(
        (Output<'p, Z, L>, Live<&'i Rows<Z>, Capacity>),
        Launched<'c, 'a, Z>,
        (&'s mut T, &'f F),
    )> for Tokenwise<&'l X, &'l FinalNorm<Z, E>>
where
    FinalNorm<Z, E>: for<'r> Module<&'r RowTile<Z>, Output = RowTile<Z>>,
{
    type Output = RowTile<Z>;

    fn forward(
        &self,
        device: &mut Device,
        ((output, input), _, (adapters, first)): (
            (Output<'p, Z, L>, Live<&'i Rows<Z>, Capacity>),
            Launched<'c, 'a, Z>,
            (&'s mut T, &'f F),
        ),
    ) -> Self::Output {
        let Self(layer, norm) = *self;
        let staged = layer.end(device, output, input, adapters);
        let exchanging = layer.exchange(device, staged, first);
        let rows = layer.update(device, exchanging, adapters);
        norm.forward(device, &rows)
    }
}

/// A launch's rows through the base model's leaves in the family's order, at any size and
/// in any projection form whose leaves run the cut: embedded, the first layer's stores over every
/// tile, then each layer attended and, tile by tile, its work up to the next layer's store or the
/// head; the head's rows and the rows the launch selects among them. Each layer's projections run
/// with the adapters `T` its slot holds.
// rustdoc checks this impl with the old trait solver, which cannot prove its bounds, and panics on
// the next one (rust-lang/rust#149019), so the Rust reference leaves it out.
#[cfg(not(doc))]
impl<
    'm,
    'i,
    'a,
    's,
    'b,
    Z,
    P,
    N,
    T,
    const DEPTH: usize,
    H,
    const E: usize,
    const C: usize,
    const L: usize,
    OL,
    DF,
>
    Module<(
        &'i mut decoder::Input<'a, Z>,
        decoder::Body<'s, Z, decoder::Stack<'b, [decoder::Layer<T>; DEPTH]>>,
    )> for Decoder<&'m decoder::Base<Z, P, N, DEPTH, E>>
where
    Z: Geometry<KvHeads = KvHeads, Head = Head, Hidden = H> + 'static,
    N: Transfer,
    H: Tiled<Capacity = live::Rows<C>, Last = live::Rows<L>>,
    P: HeadMajorForm,
    T: States,
    swiglu::Down<Intermediate<Z>>: AxisName,
    SizedLayer<P, Z, N, E>: Cut<Z, T, Landed = OL, First = DF>
        + Transfer<
            In<Dram> = SizedLayer<P, Z, N, E>,
            In<(Depth<DEPTH>, Dram)> = qwen3::Layer<Z, P, bf16, N, E, (Depth<DEPTH>, Dram)>,
        >,
    OutputProjection<P, Z>: Module<Begin<()>, Output = OL>,
    DownProjection<P, Z>:
        Module<Begin<Begin<()>>, Output = DF> + for<'g> Module<&'g mut DF, Output = ()>,
{
    type Output = (Rows<Z>, &'a Selected<Capacity>);

    fn forward(
        &self,
        device: &mut Device,
        (input, body): (
            &'i mut decoder::Input<'a, Z>,
            decoder::Body<'s, Z, decoder::Stack<'b, [decoder::Layer<T>; DEPTH]>>,
        ),
    ) -> Self::Output {
        let model = self.0;
        let live = Live::<(), Capacity>::read(&input.count);
        let context = (model.rotary_emb).forward(&mut *device, (live, &mut input.cache));
        let call = Call {
            context: &context,
            tokens: &input.tokens,
        };
        let ((embedded, (blocks, slots)), ()) = body;
        let range = blocks.tokens.len() / DEPTH;
        let language::Normalized {
            body: Backbone { embedding, body },
            norm,
        } = &model.body;
        let launch = embedding::Launch {
            ids: call.tokens,
            count: live,
            output: &mut *embedded,
        };
        Module::forward(embedding, &mut *device, launch);
        let (layers, spans) = (body, live.count::<Span>());
        // A layer's attention once every tile stored its rows: the rows attended as items written
        // to its range of the cache before, the deferred rows after.
        let attend = |device: &mut Device,
                      layer: &SizedLayer<P, Z, N, E>,
                      mut pool: cache::Layer<&mut Blocks<KvHeads, Head>>,
                      places: &mut Places<Z>| {
            let PreNorm {
                self_attn: attention,
                mlp,
                ..
            } = layer;
            let Attention {
                cache: stage,
                attend,
                ..
            } = attention;
            let (_, down) = mlp.parts();
            let context = &call.context.0;
            let operands = (&context.write, &context.read);
            let deferred = stage.forward(
                &mut *device,
                ((&places.stored.retained, operands, live), &mut pool),
            );
            let history = Retained {
                pool: pool.read(),
                key: &places.stored.retained.0,
                value: &places.stored.retained.1,
                read: &stage.read,
            };
            let rows = (&places.stored.queries, &history, &context.read);
            // The down projection's first panel lands while the attention's last history is in
            // flight; the output projection's weights landed in the layer before's last period.
            let mut panel = down.forward(&mut *device, Begin(Begin(())));
            let boundary = (down, &mut panel);
            let rows = (rows.0, rows.1, rows.2, boundary, &mut places.attended.0);
            attend.forward(&mut *device, rows);
            let rows = (deferred, &places.stored.retained, &context.write);
            stage.forward(device, (rows, &mut pool));
            panel
        };
        let slice = |index| {
            let Ok(layer) = <SizedLayer<P, Z, N, E> as Transfer>::map::<
                (Depth<DEPTH>, Dram),
                Dram,
                _,
            >(layers, &mut SliceLayer(index));
            layer
        };
        let mut places = Places::new();
        let first = slice(0);
        let mut adapters = slots[0].1;
        // Every layer's output projection lands in one place, during the last tile's last period
        // of the layer before, once that layer's own has been read there.
        let PreNorm {
            self_attn: attention,
            ..
        } = &first;
        let mut projecting = attention.output.forward(&mut *device, Begin(()));
        // Of the launch's tiles, the last lands what each layer's attention reads once all stored.
        let last = |span: usize| 1 - (spans - 1 - span).min(1);
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let tokenwise = Tokenwise(&*embedded, &first);
            let state = (
                &mut places.stored,
                &mut adapters,
                (&mut projecting, last(span)),
            );
            tokenwise.forward(&mut *device, (tile, call, state));
        }
        for index in 0..DEPTH - 1 {
            let (layer, next) = (slice(index), slice(index + 1));
            let pool = cache::Layer {
                blocks: &mut **blocks,
                entry: index * range,
            };
            let panel = attend(&mut *device, &layer, pool, &mut places);
            let (mut adapters, mut following) = (slots[index].1, slots[index + 1].1);
            // In place, so the loop carries one state: a tile overwrites only its own rows, read
            // just before, and the attention has read every store.
            for span in 0..spans {
                let tile = live.tile::<Span>(span);
                let tokenwise = Tokenwise(&layer, &next);
                let output = (tile.with(&places.attended), &mut projecting);
                let ahead = (&panel, last(span));
                let state = (&mut places.stored, (&mut adapters, &mut following), ahead);
                tokenwise.forward(&mut *device, (output, call, state));
            }
        }
        let final_layer = slice(DEPTH - 1);
        let pool = cache::Layer {
            blocks: &mut **blocks,
            entry: (DEPTH - 1) * range,
        };
        let panel = attend(&mut *device, &final_layer, pool, &mut places);
        let mut adapters = slots[DEPTH - 1].1;
        let mut head: Rows<Z> = HbmTensor::new();
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let input = tile.with(&places.stored.rows);
            let output = (tile.with(&places.attended), &mut projecting);
            let tokenwise = Tokenwise(&final_layer, norm);
            let state = (&mut adapters, &panel);
            let rows = tokenwise.forward(&mut *device, ((output, input), call, state));
            head.spill(&mut *device, rows.value(), tile);
        }
        (head, call.context.1)
    }
}

/// The base model's loops over a launch of size `Z`: the head's rows and the rows it selects.
type Loops<'a, Z> = (Rows<Z>, &'a Selected<Capacity>);

/// A launch of a causal model: its base model's loops, then the selected rows' greedy
/// tokens.
impl<'i, 'a, 's, Z: Geometry + 'static, B, P: Form, L, const N: usize, const TIED: bool>
    Module<(&'i mut decoder::Input<'a, Z>, decoder::State<'s, Z, L>)>
    for ForCausalLM<Z, decoder::Over<Z, B, P, N>, LmHead<Z, Dram>, P, TIED>
where
    for<'m> Decoder<&'m decoder::Over<Z, B, P, N>>:
        Module<(&'i mut decoder::Input<'a, Z>, decoder::Body<'s, Z, L>), Output = Loops<'a, Z>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (&'i mut decoder::Input<'a, Z>, decoder::State<'s, Z, L>),
    ) {
        let (body, tokens) = state;
        let (head, selected) = Decoder(&self.model).forward(&mut *device, (input, body));
        self.lm_head.read(device, &head, selected, tokens);
    }
}

/// A launch of a base model: its loops, then the selected rows' hidden values.
impl<'i, 'a, 's, Z: Geometry + 'static, B, P: Form, L, const N: usize>
    Module<(
        &'i mut decoder::Input<'a, Z>,
        decoder::State<'s, Z, L, decoder::Values<Z>>,
    )> for decoder::Over<Z, B, P, N>
where
    for<'m> Decoder<&'m Self>:
        Module<(&'i mut decoder::Input<'a, Z>, decoder::Body<'s, Z, L>), Output = Loops<'a, Z>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut decoder::Input<'a, Z>,
            decoder::State<'s, Z, L, decoder::Values<Z>>,
        ),
    ) {
        let (body, rows) = state;
        let (head, selected) = Decoder(self).forward(&mut *device, (input, body));
        selected.hidden(device, &head, rows);
    }
}

/// A launch of a sequence classifier: its base model's loops, then the selected rows'
/// scores.
impl<'i, 'a, 's, Z: Geometry + 'static, B, P: Form, L, const N: usize>
    Module<(
        &'i mut decoder::Input<'a, Z>,
        decoder::State<'s, Z, L, decoder::Scores>,
    )> for ForSequenceClassification<Z, decoder::Over<Z, B, P, N>, Classifier<Width<Z>>, P>
where
    for<'m> Decoder<&'m decoder::Over<Z, B, P, N>>:
        Module<(&'i mut decoder::Input<'a, Z>, decoder::Body<'s, Z, L>), Output = Loops<'a, Z>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut decoder::Input<'a, Z>,
            decoder::State<'s, Z, L, decoder::Scores>,
        ),
    ) {
        let (body, scores) = state;
        let (head, selected) = Decoder(&self.model).forward(&mut *device, (input, body));
        self.score.read(device, &head, selected, scores);
    }
}

/// Block-scaled FP8 Qwen3-8B's launch runs its model.
impl<'i, 'a, 's, L>
    Module<(
        &'i mut decoder::Input<'a, qwen3::Size<"8B">>,
        decoder::State<'s, qwen3::Size<"8B">, L>,
    )> for fp8::ForCausalLM
where
    qwen3::Qwen3ForCausalLM<qwen3::Size<"8B">, BlockScaled, { fp8::DEPTH }, false>: Module<
            (
                &'i mut decoder::Input<'a, qwen3::Size<"8B">>,
                decoder::State<'s, qwen3::Size<"8B">, L>,
            ),
            Output = (),
        >,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut decoder::Input<'a, qwen3::Size<"8B">>,
            decoder::State<'s, qwen3::Size<"8B">, L>,
        ),
    ) {
        self.model.forward(device, args)
    }
}

/// A period of `G` tiles of a tile's rows through a layer's projections and head norms, their
/// forms landed and the projections running with `adapters`, stored at row `start` of `stored`, its
/// rotation's `coefficients` and its rows landed: the queries projected, normalized, rotated and
/// stored while the keys and values project, then the keys normalized, rotated and stored with the
/// values.
fn period<Z, G, P, V, K, Q, QN, KN, QH, KH, T: States>(
    device: &mut Device,
    positions: &Rotary<Head>,
    ((query, key, value), (query_norm, key_norm)): ((&Q, &K, &V), (&QN, &KN)),
    tile: Live<(), Capacity>,
    (coefficients, rows): (Coefficients<G, Z>, P),
    start: usize,
    (stored, adapters): (&mut Stored<Z>, &mut T),
) where
    Z: Geometry<KvHeads = KvHeads, Head = Head> + 'static,
    G: Group,
    V: for<'r, 'x> Module<(&'r P, Live<(), Capacity>, &'x mut T::Value), Output = Pairs<G>>,
    K: for<'r, 'x> Module<(&'r P, Live<(), Capacity>, &'x mut T::Key), Output = KH>,
    Q: for<'r, 'x> Module<(&'r P, Live<(), Capacity>, &'x mut T::Query), Output = QH>,
    QN: Module<(QH, Live<(), Capacity>), Output = Queries<G, Z>>,
    KN: Module<(KH, Live<(), Capacity>), Output = Pairs<G>>,
{
    let Stored {
        queries, retained, ..
    } = stored;
    let projected = query.forward(&mut *device, (&rows, tile, adapters.query()));
    let normalized = query_norm.forward(&mut *device, (projected, tile));
    let rotation = Module::forward(&group::Stage, &mut *device, &coefficients);
    let rotated = positions.forward(&mut *device, (&normalized, &rotation));
    let projected = key.forward(&mut *device, (&rows, tile, adapters.key()));
    queries.spill(&mut *device, &rotated, start);
    let values = value.forward(&mut *device, (&rows, tile, adapters.value()));
    let normalized = key_norm.forward(&mut *device, (projected, tile));
    let heads = (&coefficients, PhantomData::<KvHeads>);
    let rotation = Module::forward(&group::Stage, &mut *device, heads);
    let rotated = positions.forward(&mut *device, (&normalized, &rotation));
    retained.spill(&mut *device, (&rotated, &values), start);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::decoder::form::{Affine, ChannelScaled};
    use crate::models::decoder::llama;

    /// Each root, of every size and projection form a registry row serves, runs by the
    /// decoder family's one loop on its launch's input and the state ending in the place its head
    /// writes: the causal model's tokens, the base model's hidden values, the classifier's scores.
    #[test]
    fn every_root_runs_by_the_loop() {
        fn runs<R, Z: Geometry, O, const N: usize>()
        where
            for<'i, 'a, 's, 'b> R: Module<(
                &'i mut decoder::Input<'a, Z>,
                decoder::State<'s, Z, decoder::Stack<'b, [decoder::Layer; N]>, O>,
            )>,
        {
        }
        type Q<const N: &'static str> = qwen3::Size<N>;
        runs::<qwen3::Qwen3ForCausalLM<Q<"0.6B">, Affine, 28, true>, Q<"0.6B">, decoder::Tokens, 28>(
        );
        runs::<qwen3::Qwen3Model<Q<"0.6B">, Affine, 28>, Q<"0.6B">, decoder::Values<Q<"0.6B">>, 28>(
        );
        runs::<
            qwen3::Qwen3ForSequenceClassification<Q<"0.6B">, Affine, 28>,
            Q<"0.6B">,
            decoder::Scores,
            28,
        >();
        runs::<qwen3::Qwen3ForCausalLM<Q<"1.7B">, Affine, 28, true>, Q<"1.7B">, decoder::Tokens, 28>(
        );
        runs::<qwen3::Qwen3Model<Q<"1.7B">, Affine, 28>, Q<"1.7B">, decoder::Values<Q<"1.7B">>, 28>(
        );
        runs::<
            qwen3::Qwen3ForSequenceClassification<Q<"1.7B">, Affine, 28>,
            Q<"1.7B">,
            decoder::Scores,
            28,
        >();
        runs::<qwen3::Qwen3ForCausalLM<Q<"4B">, Affine, 36, true>, Q<"4B">, decoder::Tokens, 36>();
        runs::<qwen3::Qwen3Model<Q<"4B">, Affine, 36>, Q<"4B">, decoder::Values<Q<"4B">>, 36>();
        runs::<
            qwen3::Qwen3ForSequenceClassification<Q<"4B">, Affine, 36>,
            Q<"4B">,
            decoder::Scores,
            36,
        >();
        runs::<qwen3::Qwen3ForCausalLM<Q<"8B">, Affine, 36, false>, Q<"8B">, decoder::Tokens, 36>();
        runs::<qwen3::Qwen3Model<Q<"8B">, Affine, 36>, Q<"8B">, decoder::Values<Q<"8B">>, 36>();
        runs::<
            qwen3::Qwen3ForSequenceClassification<Q<"8B">, Affine, 36>,
            Q<"8B">,
            decoder::Scores,
            36,
        >();
        runs::<
            qwen3::Qwen3ForCausalLM<Q<"0.6B">, ChannelScaled, 28, true>,
            Q<"0.6B">,
            decoder::Tokens,
            28,
        >();
        runs::<
            qwen3::Qwen3ForCausalLM<Q<"1.7B">, ChannelScaled, 28, true>,
            Q<"1.7B">,
            decoder::Tokens,
            28,
        >();
        runs::<
            qwen3::Qwen3ForCausalLM<Q<"4B">, ChannelScaled, 36, true>,
            Q<"4B">,
            decoder::Tokens,
            36,
        >();
        runs::<fp8::ForCausalLM, Q<"8B">, decoder::Tokens, { fp8::DEPTH }>();
        type Llama = llama::Size<"8B">;
        runs::<llama::LlamaForCausalLM<Llama, Affine, 32>, Llama, decoder::Tokens, 32>();
        type Mistral = llama::Size<"Mistral-7B">;
        runs::<llama::LlamaForCausalLM<Mistral, Affine, 32>, Mistral, decoder::Tokens, 32>();
    }
}
