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

use super::launch::Slots;
use crate::Module;
use crate::functional::activation::SwiGlu;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::attention::full::paged::Retained;
use crate::functional::embedding::gather::Gather;
use crate::functional::embedding::scatter::Scatter;
use crate::functional::linear::query;
use crate::functional::linear::query::Tile;
use crate::functional::linear::query::group::{Group, TilePair, Tiles};
use crate::functional::linear::query::launch::Normalized;
use crate::functional::normalization::Blocked;
use crate::functional::normalization::span::{Fill, Owned, Scale, Span, Spill};
use crate::functional::rotary::{Row, group};
use crate::functional::{Begin, embedding};
use crate::models::decoder;
use crate::models::decoder::qwen3::LmHead;
use crate::models::decoder::{
    Capacity, Config, ForCausalLM, ForSequenceClassification, Groups, Head, Hidden as Width,
    KvHeads, QueryHeads, Reach, Sequences, qwen3,
};
use crate::modules::attention::{Attention, NormalizedQkv, Positioned, Projection};
use crate::modules::feedforward::Mlp;
use crate::modules::language::{Backbone, Call, Classifier, Selected};
use crate::modules::linear::query::{Launch, Next};
use crate::modules::lora::States;
use crate::modules::normalization::{RmsNorm, stage_gain};
use crate::modules::rotary::group::{land_rotation, load_key_rotation, load_rotation};
use crate::modules::rotary::{Rotary, SplitHalf};
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language};
use crate::tensor::cache::Blocks;
use crate::tensor::live::Live;
use crate::tensor::memory::{Depth, Dram, SliceLayer, Transfer};
use crate::tensor::{Chip, cache};
use furiosa_opt_std::prelude::*;

/// The work between two attentions on one row tile: the end of `A`, then the start of `B`.
struct Tokenwise<A, B>(A, B);

/// A decoder run by its family's loops over its layers and its row tiles.
struct Decoder<M>(M);

/// A pre-norm layer of dimensions `C` over the leaves its form chooses: the query, key and value
/// projections `Q`, `K`, `V`, their head norms `QN`, `KN`, the attention `A`, the output projection
/// `O` and the MLP's gate/up and down projections `G`, `D`; the family's layer in every form.
type Layer<const C: Config, Q, K, V, QN, KN, A, O, G, D, const E: usize> = PreNorm<
    attention::Cached<
        NormalizedQkv<Projection<Q, K, V>, QN, KN>,
        Rotary<Head>,
        Scatter,
        Gather,
        A,
        O,
    >,
    Mlp<G, SwiGlu, D>,
    Norm<C, E>,
    Add,
>;

/// A launch's rows of the hidden width in HBM: the embedded rows, a layer's input, the head's rows.
type Rows<const C: Config> = HbmTensor<bf16, Chip, Blocked<Width<C>, Capacity>>;
/// A launch's rows of each KV head and query group: its queries, or what its attention gives.
type QueryRows<const C: Config> =
    HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, { Symbol<Groups<C>> }, Head]>;
/// A launch's rows of each KV head: its keys or its values.
type KeyRows = HbmTensor<bf16, Chip, m![{ Symbol<Reach> }, KvHeads, Head]>;
type Norm<const C: Config, const E: usize> = RmsNorm<Width<C>, E, Chip>;
/// The final norm, where the head starts.
type FinalNorm<const C: Config, const E: usize> = Norm<C, E>;
/// A norm's gain staged for a tile's rows.
type Gain<const C: Config, const E: usize> = RmsNorm<Width<C>, E, Chip, Scale<Width<C>, Span>>;
/// A launch's call as its layers read it: the context its rotary table prepares and its token IDs.
type Launched<'c, 'a, const C: Config> = Call<
    'c,
    decoder::Context<
        'a,
        Capacity,
        Reach,
        Sequences,
        Slots<C>,
        Groups<C>,
        decoder::Waves<C>,
        decoder::Windows<C>,
    >,
    decoder::Ids,
>;
/// A row tile of a launch, as the work between two attentions passes it on.
type RowTile<const C: Config> = Live<Owned<Width<C>, Span>, Capacity>;
/// A launch's period of group `G`, a pair of tiles or its last single tile, as the value
/// projection's form reads it.
type Period<'n, G, const C: Config> = Next<'n, G, Width<C>, Capacity>;
/// A period's queries of `G` tiles, as every form's head norm leaves them for the rotation.
type Queries<G, const C: Config> = query::Queries<G, QueryHeads<C>, Head>;
/// A period's keys of `G` tiles, as their head norm leaves them, or its values, as projected.
type Pairs<G> = query::Pairs<G, KvHeads, Head>;
/// A period's rotation coefficients landed in the slices of its queries, for periods of `G` tiles.
type Coefficients<G, const C: Config> = SplitHalf<
    Head,
    group::Coefficients<
        query::Cluster<QueryHeads<C>>,
        query::QuerySlices<G, QueryHeads<C>>,
        Row<Head>,
    >,
>;
/// A span tile of the attended rows as the output projection's steps take it, with what its form
/// landed.
type Projecting<'o, 'r, const C: Config, L> = (&'o mut L, Live<&'r QueryRows<C>, Capacity>);

/// What a layer's start stores of a launch's tiles: their rows, which its end reads after the
/// attention, and their queries, keys and values, which the attention reads.
struct Stored<const C: Config> {
    rows: Rows<C>,
    queries: QueryRows<C>,
    retained: (KeyRows, KeyRows),
}

/// The rows a layer's attention attends of a launch.
struct Attended<const C: Config>(QueryRows<C>);

/// A tile of a layer's attention output: the attended rows and the output projection over them,
/// `L` as its form lands it.
type Output<'p, const C: Config, L> = (Live<&'p Attended<C>, Capacity>, &'p mut L);

/// One layer's places of a launch: what its start stores and what its attention attends.
struct Places<const C: Config> {
    stored: Stored<C>,
    attended: Attended<C>,
}

impl<const C: Config> Places<C> {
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

/// A layer of dimensions `C` cut at its attention: the steps of the work between two attentions
/// that run its leaves, each over one row tile. The work's order is [`Tokenwise`]'s; a layer shape
/// gives the steps.
trait Cut<const C: Config, A: States> {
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
        call: Launched<'_, '_, C>,
        front: Self::Front,
        rows: RowTile<C>,
        state: (&mut Stored<C>, &mut A),
        ahead: (&mut Self::Landed, usize),
    );

    /// A tile through it from its attention to its MLP's second step, given a tile `output` of its
    /// attention output and `input` of its input rows in HBM: the output projection, the attention
    /// residual and the MLP's first step on its norm.
    fn end(
        &self,
        device: &mut Device,
        output: Output<'_, C, Self::Landed>,
        input: Live<&Rows<C>, Capacity>,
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
    ) -> RowTile<C>;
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
struct Staged<R, const C: Config> {
    ready: R,
    attended: RowTile<C>,
}

/// The pre-norm layer, in every form whose leaves take each step. The value projection's form
/// `VB`, begun, begins the launch whose periods it gives as `PP` (pairs of tiles)
/// and `PS` (single tiles); the key and query forms `KB`, `QB` give a period's heads `KHP`, `QHP`
/// (`KHS`, `QHS`), which the head norms' forms `KNB`, `QNB` leave as the rotation reads them; the
/// query form lands as `QS` first. The output projection lands as `OL`; the MLP's gate/up form
/// `GB` begins as `GS` and gives `GO` and its gating `SO`, whose down projection lands a weight
/// panel as `DP` and its first one in a place `DF`, stages the product as `DS`, lands its inputs
/// as `DL` and, with its last panel, as `DR`, and exchanges its row halves as `DX`.
impl<
    const C: Config,
    const E: usize,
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
> Cut<C, T> for Layer<C, Q, K, V, QN, KN, A, O, G, D, E>
where
    T: States,
    V: Module<(Begin<()>, Live<(), Capacity>), Output = VB>,
    VB: Module<(Begin<()>, Live<(), Capacity>), Output = Launch<Width<C>, Capacity>>
        + for<'n> Module<(Begin<Period<'n, TilePair, C>>, Live<(), Capacity>), Output = ()>
        + for<'n> Module<(Period<'n, TilePair, C>, Live<(), Capacity>), Output = PP>
        + for<'n> Module<(Period<'n, Tiles<1>, C>, Live<(), Capacity>), Output = PS>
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
    QNB: Module<(QHP, Live<(), Capacity>), Output = Queries<TilePair, C>>
        + Module<(QHS, Live<(), Capacity>), Output = Queries<Tiles<1>, C>>,
    KN: Module<(Begin<()>, Live<(), Capacity>), Output = KNB>,
    KNB: Module<(KHP, Live<(), Capacity>), Output = Pairs<TilePair>>
        + Module<(KHS, Live<(), Capacity>), Output = Pairs<Tiles<1>>>,
    O: Module<Begin<()>, Output = OL>
        + for<'g> Module<&'g mut OL, Output = ()>
        + for<'o, 'r> Module<
            Begin<Begin<Projecting<'o, 'r, C, OL>>>,
            Output = Begin<Projecting<'o, 'r, C, OL>>,
        > + for<'o, 'r> Module<Begin<Projecting<'o, 'r, C, OL>>, Output = Projecting<'o, 'r, C, OL>>
        + for<'o, 'r, 'x> Module<
            (Projecting<'o, 'r, C, OL>, &'x mut T::Output),
            Output = Owned<Width<C>, Span>,
        >,
    G: Module<Begin<()>, Output = GB>
        + for<'r> Module<Begin<(GB, Live<&'r Owned<Width<C>, Span>, Capacity>)>, Output = GS>
        + for<'r, 'x> Module<
            (
                (GS, Live<&'r Owned<Width<C>, Span>, Capacity>),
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
        + for<'x> Module<(Live<DX, Capacity>, &'x mut T::Down), Output = Owned<Width<C>, Span>>,
{
    type Begun = Front<Gain<C, E>, VB, KB, Begin<QS>, QNB, KNB>;
    type Front = Front<Gain<C, E>, VB, KB, QB, QNB, KNB>;
    type Landed = OL;
    type First = DF;
    type Staged = Staged<DR, C>;
    type Exchanging = Staged<DX, C>;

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
        let gain = stage_gain(device, norm);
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
        call: Launched<'_, '_, C>,
        front: Self::Front,
        rows: RowTile<C>,
        (stored, adapters): (&mut Stored<C>, &mut T),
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
        let launch = value.forward(&mut *device, (Begin(()), tile));
        let normalized = gain.forward(&mut *device, &rows);
        // The rows the periods read lie apart from the launch, which the period loops carry.
        let mut home = Normalized::new();
        Spill.forward(
            &mut *device,
            (&mut home, normalized.value(), (tile, tile.rows())),
        );
        let rotation = &call.context.0.positions;
        type Pair = <TilePair as Group>::Period;
        let pairs = tile.count::<Tile>() / 2;
        let single = tile.count::<Tile>() % 2;
        let most = <Capacity>::SIZE / Pair::SIZE;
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

            let landed = (
                land_rotation::<TilePair, QueryHeads<C>, _, _, _>(
                    device,
                    rotation,
                    start / Pair::SIZE,
                ),
                match const { C.tempered } {
                    true => Some(land_rotation::<TilePair, QueryHeads<C>, _, _, _>(
                        device,
                        rotation,
                        (Capacity::SIZE + start) / Pair::SIZE,
                    )),
                    false => None,
                },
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
            Spill.forward(&mut *device, (&mut stored.rows, rows.value(), tile));
        }
        for _ in 0..single {
            let start = tile.tile::<Tile>(2 * pairs).start();
            let next = launch.period::<Tiles<1>>(&home, pairs);
            let landed = value.forward(&mut *device, (next, tile));

            let landed = (
                land_rotation::<Tiles<1>, QueryHeads<C>, _, _, _>(
                    device,
                    rotation,
                    start / Tile::SIZE,
                ),
                match const { C.tempered } {
                    true => Some(land_rotation::<Tiles<1>, QueryHeads<C>, _, _, _>(
                        device,
                        rotation,
                        (Capacity::SIZE + start) / Tile::SIZE,
                    )),
                    false => None,
                },
                landed,
            );
            Spill.forward(&mut *device, (&mut stored.rows, rows.value(), tile));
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
        (attended, landed): Output<'_, C, OL>,
        input: Live<&Rows<C>, Capacity>,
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
        let Mlp {
            up: gate_up, down, ..
        } = mlp;
        let tile = input.with(());
        let gain = stage_gain(device, norm);
        let rows = attended.with(&attended.value().0);
        let begun = output.forward(&mut *device, Begin(Begin((&mut *landed, rows))));
        // The input rows land behind the output projection's rows: the residual reads them only
        // after the projection, and the cross-cluster sync of their store then waits here.
        let input = tile.with(Fill.forward(&mut *device, (*input.value(), tile)));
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
        let Mlp { down, .. } = mlp;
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
    ) -> RowTile<C> {
        let PreNorm {
            mlp, mlp_add: sum, ..
        } = self;
        let Mlp { down, .. } = mlp;
        let Staged { ready, attended } = exchanging;
        let tile = attended.with(());
        let fed = tile.with(down.forward(&mut *device, (tile.with(ready), adapters.down())));
        sum.forward(device, (&attended, &fed))
    }
}

/// A tile of the embedded rows through the first layer up to its attention's store, its
/// projections running with `adapters`, the tile's rows stored as the first layer's input; a
/// launch's last tile lands the layer's output projection `ahead`.
impl<'l, 'c, 'a, 's, const C: Config, T: States, X: Cut<C, T, Landed = L>, L>
    Module<(
        Live<(), Capacity>,
        Launched<'c, 'a, C>,
        (&'s mut Stored<C>, &'s mut T, (&'s mut L, usize)),
    )> for Tokenwise<&'l Rows<C>, &'l X>
where
    Fill: for<'p> Module<(&'p Rows<C>, Live<(), Capacity>), Output = Owned<Width<C>, Span>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (tile, call, (stored, adapters, ahead)): (
            Live<(), Capacity>,
            Launched<'c, 'a, C>,
            (&'s mut Stored<C>, &'s mut T, (&'s mut L, usize)),
        ),
    ) -> Self::Output {
        let Self(embedded, layer) = *self;
        let begun = layer.front(device, tile);
        let front = layer.land(device, tile, begun);
        let rows = tile.with(Fill.forward(&mut *device, (embedded, tile)));
        layer.start(device, call, front, rows, (stored, adapters), ahead)
    }
}

/// A tile through a layer from its attention, its input rows read where they are stored, and the
/// next layer up to its attention's store, each layer's projections running with its adapters, the
/// next layer's input rows stored in their place. The next layer's front lands while this one's
/// MLP projects, all of it but what would delay the exchange that ends the down projection, which
/// lands behind it; the down projection reads the `first` panel its attention landed, and a
/// launch's `last` tile lands the next layer's output projection where this one's was read.
impl<'l, 'c, 'a, 'p, 's, 'f, const C: Config, T: States, X: Cut<C, T, Landed = L, First = F>, L, F>
    Module<(
        Output<'p, C, L>,
        Launched<'c, 'a, C>,
        (&'s mut Stored<C>, (&'s mut T, &'s mut T), (&'f F, usize)),
    )> for Tokenwise<&'l X, &'l X>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        ((attended, landed), call, (stored, (adapters, following), (first, last))): (
            Output<'p, C, L>,
            Launched<'c, 'a, C>,
            (&'s mut Stored<C>, (&'s mut T, &'s mut T), (&'f F, usize)),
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
    const C: Config,
    T: States,
    X: Cut<C, T, Landed = L, First = F>,
    L,
    F,
    const E: usize,
>
    Module<(
        (Output<'p, C, L>, Live<&'i Rows<C>, Capacity>),
        Launched<'c, 'a, C>,
        (&'s mut T, &'f F),
    )> for Tokenwise<&'l X, &'l FinalNorm<C, E>>
where
    FinalNorm<C, E>: for<'r> Module<&'r RowTile<C>, Output = RowTile<C>>,
{
    type Output = RowTile<C>;

    fn forward(
        &self,
        device: &mut Device,
        ((output, input), _, (adapters, first)): (
            (Output<'p, C, L>, Live<&'i Rows<C>, Capacity>),
            Launched<'c, 'a, C>,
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
    const C: Config,
    const E: usize,
    const DEPTH: usize,
    Q,
    K,
    V,
    H,
    O,
    G,
    D,
    T,
    OL,
    DF,
>
    Module<(
        &'i mut decoder::Input<'a, C>,
        decoder::Body<'s, C, decoder::Stack<'b, [decoder::Layer<T>; DEPTH]>>,
    )> for Decoder<&'m decoder::Base<C, qwen3::Layer<C, Q, K, V, O, G, D, H, E>, DEPTH, E>>
where
    T: States,
    qwen3::Layer<C, Q, K, V, O, G, D, H, E>: Cut<C, T, Landed = OL, First = DF>
        + Transfer<In<Dram> = qwen3::Layer<C, Q, K, V, O, G, D, H, E>>,
    O: Module<Begin<()>, Output = OL>,
    D: Module<Begin<Begin<()>>, Output = DF> + for<'g> Module<&'g mut DF, Output = ()>,
{
    type Output = (Rows<C>, &'a Selected<Capacity>);

    fn forward(
        &self,
        device: &mut Device,
        (input, body): (
            &'i mut decoder::Input<'a, C>,
            decoder::Body<'s, C, decoder::Stack<'b, [decoder::Layer<T>; DEPTH]>>,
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
                      layer: &qwen3::Layer<C, Q, K, V, O, G, D, H, E>,
                      mut pool: cache::Layer<&mut Blocks<KvHeads, Head>>,
                      places: &mut Places<C>| {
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
            let Mlp { down, .. } = mlp;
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
            let Ok(layer) = <qwen3::Layer<C, Q, K, V, O, G, D, H, E> as Transfer>::map::<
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
        let mut head: Rows<C> = HbmTensor::new();
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let input = tile.with(&places.stored.rows);
            let output = (tile.with(&places.attended), &mut projecting);
            let tokenwise = Tokenwise(&final_layer, norm);
            let state = (&mut adapters, &panel);
            let rows = tokenwise.forward(&mut *device, ((output, input), call, state));
            Spill.forward(&mut *device, (&mut head, rows.value(), tile));
        }
        (head, call.context.1)
    }
}

/// The base model's loops over a launch of dimensions `C`: the head's rows and the rows it selects.
type Loops<'a, const C: Config> = (Rows<C>, &'a Selected<Capacity>);

/// A launch of a causal model: its base model's loops, then the selected rows' greedy
/// tokens.
impl<'i, 'a, 's, const C: Config, B, D, L, const N: usize, const TIED: bool>
    Module<(&'i mut decoder::Input<'a, C>, decoder::State<'s, C, L>)>
    for ForCausalLM<C, decoder::Over<C, B, D, N>, LmHead<C>, TIED>
where
    for<'m> Decoder<&'m decoder::Over<C, B, D, N>>:
        Module<(&'i mut decoder::Input<'a, C>, decoder::Body<'s, C, L>), Output = Loops<'a, C>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (&'i mut decoder::Input<'a, C>, decoder::State<'s, C, L>),
    ) {
        let (body, tokens) = state;
        let (head, selected) = Decoder(&self.model).forward(&mut *device, (input, body));
        self.lm_head.read(device, &head, selected, tokens);
    }
}

/// A launch of a base model: its loops, then the selected rows' hidden values.
impl<'i, 'a, 's, const C: Config, B, D, L, const N: usize>
    Module<(
        &'i mut decoder::Input<'a, C>,
        decoder::State<'s, C, L, decoder::Values<C>>,
    )> for decoder::Over<C, B, D, N>
where
    for<'m> Decoder<&'m Self>:
        Module<(&'i mut decoder::Input<'a, C>, decoder::Body<'s, C, L>), Output = Loops<'a, C>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut decoder::Input<'a, C>,
            decoder::State<'s, C, L, decoder::Values<C>>,
        ),
    ) {
        let (body, rows) = state;
        let (head, selected) = Decoder(self).forward(&mut *device, (input, body));
        selected.hidden(device, &head, rows);
    }
}

/// A launch of a sequence classifier: its base model's loops, then the selected rows'
/// scores.
impl<'i, 'a, 's, const C: Config, B, D, L, const N: usize>
    Module<(
        &'i mut decoder::Input<'a, C>,
        decoder::State<'s, C, L, decoder::Scores>,
    )> for ForSequenceClassification<C, decoder::Over<C, B, D, N>, Classifier<Width<C>>>
where
    for<'m> Decoder<&'m decoder::Over<C, B, D, N>>:
        Module<(&'i mut decoder::Input<'a, C>, decoder::Body<'s, C, L>), Output = Loops<'a, C>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut decoder::Input<'a, C>,
            decoder::State<'s, C, L, decoder::Scores>,
        ),
    ) {
        let (body, scores) = state;
        let (head, selected) = Decoder(&self.model).forward(&mut *device, (input, body));
        self.score.read(device, &head, selected, scores);
    }
}

/// A period of `G` tiles of a tile's rows through a layer's projections and head norms, their
/// forms landed and the projections running with `adapters`, stored at row `start` of `stored`, its
/// rotation's `coefficients`, its queries' own where they are `tempered`, and its rows landed: the
/// queries projected, normalized, rotated and stored while the keys and values project, then the
/// keys normalized, rotated and stored with the values.
fn period<const C: Config, G, P, V, K, Q, QN, KN, QH, KH, T: States>(
    device: &mut Device,
    positions: &Rotary<Head>,
    ((query, key, value), (query_norm, key_norm)): ((&Q, &K, &V), (&QN, &KN)),
    tile: Live<(), Capacity>,
    (coefficients, tempered, rows): (Coefficients<G, C>, Option<Coefficients<G, C>>, P),
    start: usize,
    (stored, adapters): (&mut Stored<C>, &mut T),
) where
    G: Group,
    V: for<'r, 'x> Module<(&'r P, Live<(), Capacity>, &'x mut T::Value), Output = Pairs<G>>,
    K: for<'r, 'x> Module<(&'r P, Live<(), Capacity>, &'x mut T::Key), Output = KH>,
    Q: for<'r, 'x> Module<(&'r P, Live<(), Capacity>, &'x mut T::Query), Output = QH>,
    QN: Module<(QH, Live<(), Capacity>), Output = Queries<G, C>>,
    KN: Module<(KH, Live<(), Capacity>), Output = Pairs<G>>,
{
    let Stored {
        queries, retained, ..
    } = stored;
    let projected = query.forward(&mut *device, (&rows, tile, adapters.query()));
    let normalized = query_norm.forward(&mut *device, (projected, tile));
    let rotation = match &tempered {
        Some(tempered) => load_rotation(device, tempered),
        None => load_rotation(device, &coefficients),
    };
    let rotated = positions.forward(&mut *device, (&normalized, &rotation));
    let projected = key.forward(&mut *device, (&rows, tile, adapters.key()));
    Spill.forward(&mut *device, (&mut *queries, &rotated, start));
    let values = value.forward(&mut *device, (&rows, tile, adapters.value()));
    let normalized = key_norm.forward(&mut *device, (projected, tile));
    let rotation = load_key_rotation::<KvHeads, _, _, _, _>(device, &coefficients);
    let rotated = positions.forward(&mut *device, (&normalized, &rotation));
    Spill.forward(&mut *device, (&mut *retained, (&rotated, &values), start));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::decoder::qwen3::{
        ChannelScaled, Dense, QWEN3_0_6B, QWEN3_1_7B, QWEN3_4B, QWEN3_8B, Qwen3ForCausalLM,
        Qwen3ForSequenceClassification, Qwen3Model,
    };
    use crate::models::decoder::{llama, mistral};

    /// Each root, of every size and projection form a registry row serves, runs by the
    /// decoder family's one loop on its launch's input and the state ending in the place its head
    /// writes: the causal model's tokens, the base model's hidden values, the classifier's scores.
    #[test]
    fn every_root_runs_by_the_loop() {
        fn runs<R, const C: Config, O, const N: usize>()
        where
            for<'i, 'a, 's, 'b> R: Module<(
                &'i mut decoder::Input<'a, C>,
                decoder::State<'s, C, decoder::Stack<'b, [decoder::Layer; N]>, O>,
            )>,
        {
        }
        runs::<
            Qwen3ForCausalLM<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28, true>,
            QWEN3_0_6B,
            decoder::Tokens,
            28,
        >();
        runs::<
            Qwen3Model<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28>,
            QWEN3_0_6B,
            decoder::Values<QWEN3_0_6B>,
            28,
        >();
        runs::<
            Qwen3ForSequenceClassification<QWEN3_0_6B, Dense<QWEN3_0_6B>, 28>,
            QWEN3_0_6B,
            decoder::Scores,
            28,
        >();
        runs::<
            Qwen3ForCausalLM<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28, true>,
            QWEN3_1_7B,
            decoder::Tokens,
            28,
        >();
        runs::<
            Qwen3Model<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28>,
            QWEN3_1_7B,
            decoder::Values<QWEN3_1_7B>,
            28,
        >();
        runs::<
            Qwen3ForSequenceClassification<QWEN3_1_7B, Dense<QWEN3_1_7B>, 28>,
            QWEN3_1_7B,
            decoder::Scores,
            28,
        >();
        runs::<Qwen3ForCausalLM<QWEN3_4B, Dense<QWEN3_4B>, 36, true>, QWEN3_4B, decoder::Tokens, 36>(
        );
        runs::<Qwen3Model<QWEN3_4B, Dense<QWEN3_4B>, 36>, QWEN3_4B, decoder::Values<QWEN3_4B>, 36>(
        );
        runs::<
            Qwen3ForSequenceClassification<QWEN3_4B, Dense<QWEN3_4B>, 36>,
            QWEN3_4B,
            decoder::Scores,
            36,
        >();
        runs::<Qwen3ForCausalLM<QWEN3_8B, Dense<QWEN3_8B>, 36, false>, QWEN3_8B, decoder::Tokens, 36>(
        );
        runs::<Qwen3Model<QWEN3_8B, Dense<QWEN3_8B>, 36>, QWEN3_8B, decoder::Values<QWEN3_8B>, 36>(
        );
        runs::<
            Qwen3ForSequenceClassification<QWEN3_8B, Dense<QWEN3_8B>, 36>,
            QWEN3_8B,
            decoder::Scores,
            36,
        >();
        runs::<
            Qwen3ForCausalLM<QWEN3_0_6B, ChannelScaled<QWEN3_0_6B>, 28, true>,
            QWEN3_0_6B,
            decoder::Tokens,
            28,
        >();
        runs::<
            Qwen3ForCausalLM<QWEN3_1_7B, ChannelScaled<QWEN3_1_7B>, 28, true>,
            QWEN3_1_7B,
            decoder::Tokens,
            28,
        >();
        runs::<
            Qwen3ForCausalLM<QWEN3_4B, ChannelScaled<QWEN3_4B>, 36, true>,
            QWEN3_4B,
            decoder::Tokens,
            36,
        >();
        const LLAMA: Config = llama::CONFIG;
        runs::<llama::LlamaForCausalLM<LLAMA, llama::Dense<LLAMA>, 32>, LLAMA, decoder::Tokens, 32>(
        );
        const MISTRAL: Config = mistral::paged::CONFIG;
        runs::<
            mistral::paged::MistralForCausalLM<MISTRAL, llama::Dense<MISTRAL>, 32>,
            MISTRAL,
            decoder::Tokens,
            32,
        >();
    }
}
