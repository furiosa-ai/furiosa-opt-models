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

use crate::Begin;
use crate::Module;
use crate::models::decoder::attention::qwen3::{self, LmHead, QueryHeads, fp8};
use crate::models::decoder::attention::{
    ForCausalLM, ForSequenceClassification, Geometry, Head, KvHeads, Qwen2Layer,
};
use crate::models::decoder::form::BlockScaled;
use crate::models::decoder::launch;
use crate::models::decoder::{Form, SliceForm};
use crate::modules::attention::{Attention, NormalizedQkv, Positioned, Projection};
use crate::modules::language::{self, Backbone, Call, Classifier, Selected};
use crate::modules::lora::States;
use crate::modules::transformer::PreNorm;
use crate::ops::attention::full::paged::Retained;
use crate::ops::describe::{ComputeUnit, Describe, MethodSpec, OpDesc, Param};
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
use crate::schedule::{self, Eval, Handle, Quote, Range, ScheduleIr, Sequencer};
use crate::specialize::attention::Decode;
use crate::tensor::axis;
use crate::tensor::cache::{self, Blocks};
use crate::tensor::describe::{Alloc, SingleTensor, TensorDesc, ValueType};
use crate::tensor::form::Weight;
use crate::tensor::live::{Fill, Live, Spill};
use crate::tensor::memory::{Hbm, Layered, StackedTensor};
use crate::tensor::parallel::Chip;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

mod channel;
pub(crate) mod nvfp4;
mod rows;

/// The work between two attentions on one row tile: the end of `A`, then the start of `B`.
pub struct Tokenwise<A, B>(pub A, pub B);

/// A decoder run by its family's loops over its layers and its row tiles.
pub struct Decoder<M>(pub M);

/// The catalog's layer of the size `Z` whose projections hold form `P`: a [`Layer`] of the
/// form's leaves.
type Catalog<P, Z> = qwen3::Layer<Z, P, bf16, Hbm>;
/// A pre-norm layer of the size `Z` over the leaves its form chooses: the query, key and value
/// projections `Q`, `K`, `V`, their head norms `QN`, `KN`, the attention `A`, the output projection
/// `O` and the MLP's gate/up and down projections `G`, `D`; the catalog's layer in every form.
type Layer<Z, Q, K, V, QN, KN, A, O, G, D> = Qwen2Layer<
    NormalizedQkv<Projection<Q, K, V>, QN, KN>,
    Rotary<Head>,
    Scatter,
    Gather,
    A,
    O,
    Mlp<Width<Z>, Intermediate<Z>, G, D>,
    Norm<Z>,
    Add,
>;
/// The catalog layer's output projection in form `P`.
type OutputProjection<P, Z> = <P as Form>::Output<<Z as Geometry>::Queries, Width<Z>, Hbm>;
/// The catalog layer's down projection in form `P`.
type DownProjection<P, Z> = <P as Form>::Down<Width<Z>, Intermediate<Z>, Hbm>;
type Capacity<Z> = launch::Capacity<Z>;
type Reach<Z> = <Z as Decode>::Reach;
type Width<Z> = <Z as Geometry>::Hidden;
type Intermediate<Z> = <Z as Geometry>::Intermediate;
type Groups<Z> = <Z as Geometry>::Groups;
/// A launch's rows of the hidden width in HBM: the embedded rows, a layer's input, the head's rows.
type Rows<Z> = HbmTensor<bf16, Chip, Blocked<Width<Z>, Capacity<Z>>>;
/// A launch's rows of each KV head and query group: its queries, or what its attention gives.
type QueryRows<Z> =
    HbmTensor<bf16, Chip, m![{ Symbol<Reach<Z>> }, KvHeads, { Symbol<Groups<Z>> }, Head]>;
/// A launch's rows of each KV head: its keys or its values.
type KeyRows<Z> = HbmTensor<bf16, Chip, m![{ Symbol<Reach<Z>> }, KvHeads, Head]>;
type Norm<Z> = <Z as Geometry>::Norm<Width<Z>, Hbm>;
/// The final norm, where the head starts.
type FinalNorm<Z> = Norm<Z>;
/// A norm's gain staged for a tile's rows.
type Gain<Z> = <Stage as Module<&'static Norm<Z>>>::Output;
/// A launch's call as its layers read it: the context its rotary table prepares and its token IDs.
type Launched<'c, 'a, Z> = Call<
    'c,
    launch::Context<
        'a,
        Capacity<Z>,
        Reach<Z>,
        <Z as Decode>::Sequences,
        <Z as Decode>::Slots,
        Groups<Z>,
        launch::Waves<Z>,
        <Z as Decode>::Windows,
    >,
    launch::Ids<Z>,
>;
/// A row tile of a launch, as the work between two attentions passes it on.
type RowTile<Z> = Live<Owned<Width<Z>, Span>, Capacity<Z>>;
/// A launch's period of group `G`, a pair of tiles or its last single tile, as the value
/// projection's form stages it in `F`.
type Period<'n, G, Z, F> = Next<'n, G, Width<Z>, F, Capacity<Z>>;
/// A period's queries of `G` tiles, as every form's head norm leaves them for the rotation.
type Queries<G, Z> = query::Queries<G, QueryHeads<Z>, Head>;
/// A period's keys of `G` tiles, as their head norm leaves them, or its values, as projected.
type Pairs<G> = query::Pairs<G, KvHeads, Head>;
/// A launch's rotation: each slot's coefficients.
type Rotation<Z> = SplitHalf<Head, group::Rotation<<Z as Decode>::Slots, Row<Head>>>;
/// A period's rotation coefficients landed in the slices of its queries, for periods of `G` tiles.
type Coefficients<G, Z> = <ToDm<G, QueryHeads<Z>> as Module<(&'static Rotation<Z>, usize)>>::Output;
/// A span tile of the attended rows as the output projection's steps take it, with what its form
/// landed.
type Projecting<'o, 'r, Z, L> = (&'o mut L, Live<&'r QueryRows<Z>, Capacity<Z>>);

/// What a layer's start stores of a launch's tiles: their rows, which its end reads after the
/// attention, and their queries, keys and values, which the attention reads.
pub struct Stored<Z: Geometry + Decode> {
    rows: Rows<Z>,
    queries: QueryRows<Z>,
    retained: (KeyRows<Z>, KeyRows<Z>),
}

/// The rows a layer's attention attends of a launch.
pub struct Attended<Z: Geometry + Decode>(QueryRows<Z>);

/// A tile of a layer's attention output: the attended rows and the output projection over them,
/// `L` as its form lands it.
type Output<'p, Z, L> = (Live<&'p Attended<Z>, Capacity<Z>>, &'p mut L);

impl<Z: Geometry + Decode> TensorDesc for Stored<Z> {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: format!("Stored<{}>", Z::SIZE),
        }
    }
}

impl<Z: Geometry + Decode> SingleTensor for Stored<Z> {}

impl<Z: Geometry + Decode> Alloc for Stored<Z> {
    fn alloc() -> Self {
        Self {
            rows: HbmTensor::new(),
            queries: HbmTensor::new(),
            retained: (HbmTensor::new(), HbmTensor::new()),
        }
    }
}

impl<Z: Geometry + Decode> TensorDesc for Attended<Z> {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: format!("Attended<{}>", Z::SIZE),
        }
    }
}

impl<Z: Geometry + Decode> SingleTensor for Attended<Z> {}

impl<Z: Geometry + Decode> Alloc for Attended<Z> {
    fn alloc() -> Self {
        Self(HbmTensor::new())
    }
}

#[repr(transparent)]
struct Landing<T>(T);

impl<T> TensorDesc for Landing<T> {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: "OutputLanding".to_owned(),
        }
    }
}

impl<T> SingleTensor for Landing<T> {}

#[repr(transparent)]
struct Panel<T>(T);

impl<T> TensorDesc for Panel<T> {
    fn describe() -> ValueType {
        ValueType::Opaque {
            rust_type: "DownPanel".to_owned(),
        }
    }
}

impl<T> SingleTensor for Panel<T> {}

#[repr(transparent)]
struct TileRows<Z: Geometry + Decode>(RowTile<Z>);

impl<Z: Geometry + Decode + 'static> TensorDesc for TileRows<Z> {
    fn describe() -> ValueType {
        Owned::<Width<Z>, Span>::describe()
    }
}

impl<Z: Geometry + Decode + 'static> SingleTensor for TileRows<Z> {}

// # The cut of a pre-norm layer at its attention

/// A layer of the size `Z` cut at its attention: the steps of the work between two attentions
/// that run its leaves, each over one row tile. The work's order is [`Tokenwise`]'s; a layer shape
/// gives the steps.
trait Cut<Z: Geometry + Decode + 'static, A: States> {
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
    fn front(&self, device: &mut Device, tile: Live<(), Capacity<Z>>) -> Self::Begun;

    /// Its `front`, begun, landed for the rows of `tile`.
    fn land(
        &self,
        device: &mut Device,
        tile: Live<(), Capacity<Z>>,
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
        input: Live<&Rows<Z>, Capacity<Z>>,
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
struct Staged<R, Z: Geometry + Decode> {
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
> Cut<Z, T> for Layer<Z, Q, K, V, QN, KN, A, O, G, D>
where
    T: States,
    Z: Geometry<KvHeads = KvHeads, Head = Head, Hidden = H, Norm<H, Hbm> = RmsNorm<H, E, Chip>>
        + Decode
        + 'static,
    H: Tiled<Capacity = axis::Rows<C>, Last = axis::Rows<L>>,
    swiglu::Down<Intermediate<Z>>: AxisName,
    V: Module<(Begin<()>, Live<(), Capacity<Z>>), Output = VB>,
    VB: Module<(Begin<()>, Live<(), Capacity<Z>>), Output = Launch<Width<Z>, F, Capacity<Z>>>
        + for<'n> Module<(Begin<Period<'n, TilePair, Z, F>>, Live<(), Capacity<Z>>), Output = ()>
        + for<'n> Module<(Period<'n, TilePair, Z, F>, Live<(), Capacity<Z>>), Output = PP>
        + for<'n> Module<(Period<'n, Tiles<1>, Z, F>, Live<(), Capacity<Z>>), Output = PS>
        + for<'r, 'x> Module<
            (&'r PP, Live<(), Capacity<Z>>, &'x mut T::Value),
            Output = Pairs<TilePair>,
        > + for<'r, 'x> Module<
            (&'r PS, Live<(), Capacity<Z>>, &'x mut T::Value),
            Output = Pairs<Tiles<1>>,
        >,
    K: Module<(Begin<()>, Live<(), Capacity<Z>>), Output = KB>,
    KB: for<'r, 'x> Module<(&'r PP, Live<(), Capacity<Z>>, &'x mut T::Key), Output = KHP>
        + for<'r, 'x> Module<(&'r PS, Live<(), Capacity<Z>>, &'x mut T::Key), Output = KHS>,
    Q: Module<(Begin<Begin<()>>, Live<(), Capacity<Z>>), Output = Begin<QS>>
        + Module<(Begin<QS>, Live<(), Capacity<Z>>), Output = QB>,
    QB: for<'r, 'x> Module<(&'r PP, Live<(), Capacity<Z>>, &'x mut T::Query), Output = QHP>
        + for<'r, 'x> Module<(&'r PS, Live<(), Capacity<Z>>, &'x mut T::Query), Output = QHS>,
    QN: Module<(Begin<()>, Live<(), Capacity<Z>>), Output = QNB>,
    QNB: Module<(QHP, Live<(), Capacity<Z>>), Output = Queries<TilePair, Z>>
        + Module<(QHS, Live<(), Capacity<Z>>), Output = Queries<Tiles<1>, Z>>,
    KN: Module<(Begin<()>, Live<(), Capacity<Z>>), Output = KNB>,
    KNB: Module<(KHP, Live<(), Capacity<Z>>), Output = Pairs<TilePair>>
        + Module<(KHS, Live<(), Capacity<Z>>), Output = Pairs<Tiles<1>>>,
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
        + for<'r> Module<Begin<(GB, Live<&'r Owned<Width<Z>, Span>, Capacity<Z>>)>, Output = GS>
        + for<'r, 'x> Module<
            (
                (GS, Live<&'r Owned<Width<Z>, Span>, Capacity<Z>>),
                &'x mut T::GateUp,
            ),
            Output = GO,
        >,
    SwiGlu: Module<Live<GO, Capacity<Z>>, Output = SO>,
    D: Module<Begin<usize>, Output = DP>
        + Module<Begin<Begin<()>>, Output = DF>
        + Module<Begin<(Live<SO, Capacity<Z>>, ())>, Output = DS>
        + Module<Live<(DS, DP), Capacity<Z>>, Output = DL>
        + Module<(DL, DP), Output = DR>
        + for<'f> Module<Begin<Live<(DR, &'f DF), Capacity<Z>>>, Output = DX>
        + for<'x> Module<(Live<DX, Capacity<Z>>, &'x mut T::Down), Output = Owned<Width<Z>, Span>>,
{
    type Begun = Front<Gain<Z>, VB, KB, Begin<QS>, QNB, KNB>;
    type Front = Front<Gain<Z>, VB, KB, QB, QNB, KNB>;
    type Landed = OL;
    type First = DF;
    type Staged = Staged<DR, Z>;
    type Exchanging = Staged<DX, Z>;

    fn front(&self, device: &mut Device, tile: Live<(), Capacity<Z>>) -> Self::Begun {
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
        tile: Live<(), Capacity<Z>>,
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
        let most = <Capacity<Z>>::SIZE / Pair::SIZE;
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
        input: Live<&Rows<Z>, Capacity<Z>>,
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

/// A period of `G` tiles of a tile's rows through a layer's projections and head norms, their
/// forms landed and the projections running with `adapters`, stored at row `start` of `stored`, its
/// rotation's `coefficients` and its rows landed: the queries projected, normalized, rotated and
/// stored while the keys and values project, then the keys normalized, rotated and stored with the
/// values.
fn period<Z, G, P, V, K, Q, QN, KN, QH, KH, T: States>(
    device: &mut Device,
    positions: &Rotary<Head>,
    ((query, key, value), (query_norm, key_norm)): ((&Q, &K, &V), (&QN, &KN)),
    tile: Live<(), Capacity<Z>>,
    (coefficients, rows): (Coefficients<G, Z>, P),
    start: usize,
    (stored, adapters): (&mut Stored<Z>, &mut T),
) where
    Z: Geometry<KvHeads = KvHeads, Head = Head> + Decode + 'static,
    G: Group,
    V: for<'r, 'x> Module<(&'r P, Live<(), Capacity<Z>>, &'x mut T::Value), Output = Pairs<G>>,
    K: for<'r, 'x> Module<(&'r P, Live<(), Capacity<Z>>, &'x mut T::Key), Output = KH>,
    Q: for<'r, 'x> Module<(&'r P, Live<(), Capacity<Z>>, &'x mut T::Query), Output = QH>,
    QN: Module<(QH, Live<(), Capacity<Z>>), Output = Queries<G, Z>>,
    KN: Module<(KH, Live<(), Capacity<Z>>), Output = Pairs<G>>,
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

/// A tile of the embedded rows through the first layer up to its attention's store, its
/// projections running with `adapters`, the tile's rows stored as the first layer's input; a
/// launch's last tile lands the layer's output projection `ahead`.
impl<'l, 'c, 'a, 's, Z: Geometry + Decode + 'static, T: States, X: Cut<Z, T, Landed = L>, L>
    Module<(
        Live<(), Capacity<Z>>,
        Launched<'c, 'a, Z>,
        (&'s mut Stored<Z>, &'s mut T, (&'s mut L, usize)),
    )> for Tokenwise<&'l Rows<Z>, &'l X>
where
    Rows<Z>: Fill<Device, Live<(), Capacity<Z>>, Rows = Owned<Width<Z>, Span>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (tile, call, (stored, adapters, ahead)): (
            Live<(), Capacity<Z>>,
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
    Z: Geometry + Decode + 'static,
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
    Z: Geometry + Decode + 'static,
    T: States,
    X: Cut<Z, T, Landed = L, First = F>,
    L,
    F,
>
    Module<(
        (Output<'p, Z, L>, Live<&'i Rows<Z>, Capacity<Z>>),
        Launched<'c, 'a, Z>,
        (&'s mut T, &'f F),
    )> for Tokenwise<&'l X, &'l FinalNorm<Z>>
where
    FinalNorm<Z>: for<'r> Module<&'r RowTile<Z>, Output = RowTile<Z>>,
{
    type Output = RowTile<Z>;

    fn forward(
        &self,
        device: &mut Device,
        ((output, input), _, (adapters, first)): (
            (Output<'p, Z, L>, Live<&'i Rows<Z>, Capacity<Z>>),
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

trait Steps {
    type Size: Geometry + Decode + 'static;
    type Landing;
    type Panel;
    type Single;
    type Pair;

    fn embed(&self, device: &mut Device, embedded: &mut Rows<Self::Size>);
    fn prepare(&self, device: &mut Device, first: &Self::Single) -> Self::Landing;
    fn first_layer(&self) -> Self::Single;
    fn layer_pair(&self, layer: usize) -> Self::Pair;
    fn final_layer(&self) -> Self::Single;
    fn first(
        &self,
        device: &mut Device,
        layer: &Self::Single,
        span: usize,
        embedded: &Rows<Self::Size>,
        stored: &mut Stored<Self::Size>,
        projecting: &mut Self::Landing,
    );
    fn attend(
        &self,
        device: &mut Device,
        layer: usize,
        blocks: &mut Blocks<KvHeads, Head>,
        stored: &Stored<Self::Size>,
        attended: &mut Attended<Self::Size>,
    ) -> Self::Panel;
    fn transition(
        &self,
        device: &mut Device,
        pair: &Self::Pair,
        span: usize,
        attended: &Attended<Self::Size>,
        panel: &Self::Panel,
        stored: &mut Stored<Self::Size>,
        projecting: &mut Self::Landing,
    );
    fn finish(
        &self,
        device: &mut Device,
        layer: &Self::Single,
        span: usize,
        attended: &Attended<Self::Size>,
        panel: &Self::Panel,
        stored: &Stored<Self::Size>,
        projecting: &mut Self::Landing,
    ) -> RowTile<Self::Size>;
    fn spill(
        &self,
        device: &mut Device,
        span: usize,
        rows: &RowTile<Self::Size>,
        head: &mut Rows<Self::Size>,
    );
}

struct Embed<'a, B>(&'a B);

impl<'e, B: Steps> Module<&mut &'e mut Rows<B::Size>> for Embed<'_, B> {
    type Output = ();

    fn forward(&self, device: &mut Device, embedded: &mut &'e mut Rows<B::Size>) {
        self.0.embed(device, embedded);
    }
}

impl<B: Steps> Describe<&mut &mut Rows<B::Size>> for Embed<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Embedding",
            params: vec![
                Param::axis::<Width<B::Size>>(),
                Param::axis::<Capacity<B::Size>>(),
            ],
            method: MethodSpec::Tdma,
        }
    }
}

struct Prepare<'a, B: Steps>(&'a B, &'a B::Single);

impl<B: Steps> Module<()> for Prepare<'_, B> {
    type Output = Landing<B::Landing>;

    fn forward(&self, device: &mut Device, (): ()) -> Self::Output {
        Landing(self.0.prepare(device, self.1))
    }
}

impl<B: Steps> Describe<()> for Prepare<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "PrepareOutput",
            params: vec![Param::axis::<Width<B::Size>>()],
            method: MethodSpec::Tdma,
        }
    }
}

struct First<'a, B: Steps>(&'a B, &'a B::Single);

impl<'e, B: Steps>
    Module<(
        usize,
        &&'e mut Rows<B::Size>,
        &mut Stored<B::Size>,
        &mut Landing<B::Landing>,
    )> for First<'_, B>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (span, embedded, stored, projecting): (
            usize,
            &&'e mut Rows<B::Size>,
            &mut Stored<B::Size>,
            &mut Landing<B::Landing>,
        ),
    ) {
        self.0
            .first(device, self.1, span, embedded, stored, &mut projecting.0);
    }
}

impl<B: Steps>
    Describe<(
        usize,
        &&mut Rows<B::Size>,
        &mut Stored<B::Size>,
        &mut Landing<B::Landing>,
    )> for First<'_, B>
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "TokenwiseFirst",
            params: vec![Param::axis::<Width<B::Size>>(), Param::axis::<Span>()],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct Attend<'a, B>(&'a B);

impl<'b, B: Steps>
    Module<(
        usize,
        &mut &'b mut Blocks<KvHeads, Head>,
        &Stored<B::Size>,
        &mut Attended<B::Size>,
    )> for Attend<'_, B>
{
    type Output = Panel<B::Panel>;

    fn forward(
        &self,
        device: &mut Device,
        (layer, blocks, stored, attended): (
            usize,
            &mut &'b mut Blocks<KvHeads, Head>,
            &Stored<B::Size>,
            &mut Attended<B::Size>,
        ),
    ) -> Self::Output {
        Panel(self.0.attend(device, layer, blocks, stored, attended))
    }
}

impl<B: Steps>
    Describe<(
        usize,
        &mut &mut Blocks<KvHeads, Head>,
        &Stored<B::Size>,
        &mut Attended<B::Size>,
    )> for Attend<'_, B>
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "PagedAttend",
            params: vec![
                Param::axis::<KvHeads>(),
                Param::axis::<Groups<B::Size>>(),
                Param::axis::<Head>(),
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct Transition<'a, B: Steps>(&'a B, &'a B::Pair);

impl<B: Steps>
    Module<(
        usize,
        (&Attended<B::Size>, &Panel<B::Panel>),
        &mut Stored<B::Size>,
        &mut Landing<B::Landing>,
    )> for Transition<'_, B>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (span, (attended, panel), stored, projecting): (
            usize,
            (&Attended<B::Size>, &Panel<B::Panel>),
            &mut Stored<B::Size>,
            &mut Landing<B::Landing>,
        ),
    ) {
        self.0.transition(
            device,
            self.1,
            span,
            attended,
            &panel.0,
            stored,
            &mut projecting.0,
        );
    }
}

impl<B: Steps>
    Describe<(
        usize,
        (&Attended<B::Size>, &Panel<B::Panel>),
        &mut Stored<B::Size>,
        &mut Landing<B::Landing>,
    )> for Transition<'_, B>
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "TokenwiseLayer",
            params: vec![
                Param::axis::<Width<B::Size>>(),
                Param::axis::<Intermediate<B::Size>>(),
                Param::axis::<Span>(),
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct Finish<'a, B: Steps>(&'a B, &'a B::Single);

impl<B: Steps>
    Module<(
        usize,
        (&Attended<B::Size>, &Panel<B::Panel>),
        &Stored<B::Size>,
        &mut Landing<B::Landing>,
    )> for Finish<'_, B>
{
    type Output = TileRows<B::Size>;

    fn forward(
        &self,
        device: &mut Device,
        (span, (attended, panel), stored, projecting): (
            usize,
            (&Attended<B::Size>, &Panel<B::Panel>),
            &Stored<B::Size>,
            &mut Landing<B::Landing>,
        ),
    ) -> Self::Output {
        TileRows(self.0.finish(
            device,
            self.1,
            span,
            attended,
            &panel.0,
            stored,
            &mut projecting.0,
        ))
    }
}

impl<B: Steps>
    Describe<(
        usize,
        (&Attended<B::Size>, &Panel<B::Panel>),
        &Stored<B::Size>,
        &mut Landing<B::Landing>,
    )> for Finish<'_, B>
{
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "TokenwiseFinal",
            params: vec![
                Param::axis::<Width<B::Size>>(),
                Param::axis::<Intermediate<B::Size>>(),
                Param::axis::<Span>(),
            ],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

struct SpillHead<'a, B>(&'a B);

impl<B: Steps> Module<(usize, &TileRows<B::Size>, &mut Rows<B::Size>)> for SpillHead<'_, B> {
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (span, rows, head): (usize, &TileRows<B::Size>, &mut Rows<B::Size>),
    ) {
        self.0.spill(device, span, &rows.0, head);
    }
}

impl<B: Steps> Describe<(usize, &TileRows<B::Size>, &mut Rows<B::Size>)> for SpillHead<'_, B> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Transfer",
            params: vec![Param::Tensor {
                tensor: Rows::<B::Size>::describe(),
            }],
            method: MethodSpec::Tdma,
        }
    }
}

fn schedule<S, B>(
    s: &mut S,
    steps: &B,
    layers: Range<schedule::Layer>,
    spans: Range<schedule::Row>,
    mut embedded: Handle<S, &mut Rows<B::Size>>,
    blocks: Handle<S, &mut Blocks<KvHeads, Head>>,
) -> Handle<S, Rows<B::Size>>
where
    S: Sequencer,
    B: Steps,
{
    s.step(&Embed(steps), &mut embedded);
    let stored = s.empty::<Stored<B::Size>>();
    let attended = s.empty::<Attended<B::Size>>();
    let first_layer = steps.first_layer();
    let projecting = s.step(&Prepare(steps, &first_layer), ());
    let (stored, projecting) = s.fold(
        spans,
        (stored, projecting),
        |s, span, (mut stored, mut projecting)| {
            s.step(
                &First(steps, &first_layer),
                (span, &embedded, &mut stored, &mut projecting),
            );
            (stored, projecting)
        },
    );
    let prefix = Range {
        start: layers.start,
        end: layers.end - 1,
    };
    let (mut blocks, stored, mut attended, projecting) = s.fold(
        prefix,
        (blocks, stored, attended, projecting),
        |s, layer, (mut blocks, stored, mut attended, projecting)| {
            let panel = s.step(&Attend(steps), (layer, &mut blocks, &stored, &mut attended));
            let pair = steps.layer_pair(layer.value());
            let (stored, projecting) = s.fold(
                spans,
                (stored, projecting),
                |s, span, (mut stored, mut projecting)| {
                    s.step(
                        &Transition(steps, &pair),
                        (span, (&attended, &panel), &mut stored, &mut projecting),
                    );
                    (stored, projecting)
                },
            );
            (blocks, stored, attended, projecting)
        },
    );
    let panel = s.step(
        &Attend(steps),
        (layers.end - 1, &mut blocks, &stored, &mut attended),
    );
    let final_layer = steps.final_layer();
    let head = s.empty::<Rows<B::Size>>();
    let (head, _) = s.fold(
        spans,
        (head, projecting),
        |s, span, (mut head, mut projecting)| {
            let rows = s.step(
                &Finish(steps, &final_layer),
                (span, (&attended, &panel), &stored, &mut projecting),
            );
            s.step(&SpillHead(steps), (span, &rows, &mut head));
            (head, projecting)
        },
    );
    head
}

struct QuoteSteps<Z>(PhantomData<fn() -> Z>);

impl<Z: Geometry + Decode + 'static> Steps for QuoteSteps<Z> {
    type Size = Z;
    type Landing = ();
    type Panel = ();
    type Single = ();
    type Pair = ();

    fn embed(&self, _: &mut Device, _: &mut Rows<Z>) {
        unreachable!("quote never executes device modules")
    }

    fn prepare(&self, _: &mut Device, _: &()) {
        unreachable!("quote never executes device modules")
    }

    fn first_layer(&self) {}

    fn layer_pair(&self, _: usize) {}

    fn final_layer(&self) {}

    fn first(&self, _: &mut Device, _: &(), _: usize, _: &Rows<Z>, _: &mut Stored<Z>, _: &mut ()) {
        unreachable!("quote never executes device modules")
    }

    fn attend(
        &self,
        _: &mut Device,
        _: usize,
        _: &mut Blocks<KvHeads, Head>,
        _: &Stored<Z>,
        _: &mut Attended<Z>,
    ) {
        unreachable!("quote never executes device modules")
    }

    fn transition(
        &self,
        _: &mut Device,
        _: &(),
        _: usize,
        _: &Attended<Z>,
        _: &(),
        _: &mut Stored<Z>,
        _: &mut (),
    ) {
        unreachable!("quote never executes device modules")
    }

    fn finish(
        &self,
        _: &mut Device,
        _: &(),
        _: usize,
        _: &Attended<Z>,
        _: &(),
        _: &Stored<Z>,
        _: &mut (),
    ) -> RowTile<Z> {
        unreachable!("quote never executes device modules")
    }

    fn spill(&self, _: &mut Device, _: usize, _: &RowTile<Z>, _: &mut Rows<Z>) {
        unreachable!("quote never executes device modules")
    }
}

impl<Z: Geometry + Decode + 'static, B, P: Form> Decoder<launch::Over<Z, B, P>> {
    /// Extracts canonical v1 `ScheduleIr` from the decoder family's shared `Sequencer` schedule.
    pub fn quote(family: impl Into<String>) -> ScheduleIr {
        let mut quote = Quote::new(family, 1);
        let embedded = quote.input::<&mut Rows<Z>>();
        let blocks = quote.input::<&mut Blocks<KvHeads, Head>>();
        let head = schedule(
            &mut quote,
            &QuoteSteps::<Z>(PhantomData),
            Range::<schedule::Layer>::new(<Z as Geometry>::LAYERS),
            Range::<schedule::Row>::symbolic(),
            embedded,
            blocks,
        );
        quote.finish(head)
    }
}

#[cfg(not(doc))]
struct BaseSteps<'m, 'c, 'a, 'b, Z, P, T, const DEPTH: usize, OL, DF>
where
    Z: Geometry<Layers<()> = [(); DEPTH]> + Decode + qwen3::Front + 'static,
    P: SliceForm,
    swiglu::Down<Intermediate<Z>>: AxisName,
{
    model: &'m launch::Base<Z, P>,
    call: Launched<'c, 'a, Z>,
    live: Live<(), Capacity<Z>>,
    spans: usize,
    slots: &'b [launch::Layer<T>; DEPTH],
    range: usize,
    marker: PhantomData<fn() -> (OL, DF)>,
}

#[cfg(not(doc))]
impl<Z, P, T, const DEPTH: usize, H, const E: usize, const C: usize, const L: usize, OL, DF>
    BaseSteps<'_, '_, '_, '_, Z, P, T, DEPTH, OL, DF>
where
    Z: Geometry<
            KvHeads = KvHeads,
            Head = Head,
            Hidden = H,
            Norm<H, Hbm> = RmsNorm<H, E, Chip>,
            Norm<H, Layered<DEPTH, Hbm>> = RmsNorm<
                H,
                E,
                Chip,
                Weight<m![H], Chip, StackedTensor<bf16, Chip, m![H], DEPTH>>,
            >,
            Layers<()> = [(); DEPTH],
        > + Decode
        + qwen3::Front
        + 'static,
    H: Tiled<Capacity = axis::Rows<C>, Last = axis::Rows<L>>,
    P: SliceForm,
    T: States,
    swiglu::Down<Intermediate<Z>>: AxisName,
    Catalog<P, Z>: Cut<Z, T, Landed = OL, First = DF>,
    OutputProjection<P, Z>: Module<Begin<()>, Output = OL>,
    DownProjection<P, Z>:
        Module<Begin<Begin<()>>, Output = DF> + for<'g> Module<&'g mut DF, Output = ()>,
{
    fn slice(&self, index: usize) -> Catalog<P, Z> {
        qwen3::layer::<Z, P, bf16, Hbm, H, E, DEPTH>(&self.model.body.body.body.layers, index)
    }

    fn last(&self, span: usize) -> usize {
        1 - (self.spans - 1 - span).min(1)
    }
}

#[cfg(not(doc))]
impl<Z, P, T, const DEPTH: usize, H, const E: usize, const C: usize, const L: usize, OL, DF> Steps
    for BaseSteps<'_, '_, '_, '_, Z, P, T, DEPTH, OL, DF>
where
    Z: Geometry<
            KvHeads = KvHeads,
            Head = Head,
            Hidden = H,
            Norm<H, Hbm> = RmsNorm<H, E, Chip>,
            Norm<H, Layered<DEPTH, Hbm>> = RmsNorm<
                H,
                E,
                Chip,
                Weight<m![H], Chip, StackedTensor<bf16, Chip, m![H], DEPTH>>,
            >,
            Layers<()> = [(); DEPTH],
        > + Decode
        + qwen3::Front
        + 'static,
    H: Tiled<Capacity = axis::Rows<C>, Last = axis::Rows<L>>,
    P: SliceForm,
    T: States,
    swiglu::Down<Intermediate<Z>>: AxisName,
    Catalog<P, Z>: Cut<Z, T, Landed = OL, First = DF>,
    OutputProjection<P, Z>: Module<Begin<()>, Output = OL>,
    DownProjection<P, Z>:
        Module<Begin<Begin<()>>, Output = DF> + for<'g> Module<&'g mut DF, Output = ()>,
{
    type Size = Z;
    type Landing = OL;
    type Panel = DF;
    type Single = (Catalog<P, Z>, T);
    type Pair = (Catalog<P, Z>, Catalog<P, Z>, T, T);

    fn embed(&self, device: &mut Device, embedded: &mut Rows<Z>) {
        let language::Normalized {
            body: Backbone { embedding, .. },
            ..
        } = &self.model.body;
        let launch = embedding::Launch {
            ids: self.call.tokens,
            count: self.live,
            output: embedded,
        };
        Module::forward(&embedding.0, device, launch);
    }

    fn first_layer(&self) -> Self::Single {
        (self.slice(0), self.slots[0].1)
    }

    fn layer_pair(&self, index: usize) -> Self::Pair {
        (
            self.slice(index),
            self.slice(index + 1),
            self.slots[index].1,
            self.slots[index + 1].1,
        )
    }

    fn final_layer(&self) -> Self::Single {
        (self.slice(DEPTH - 1), self.slots[DEPTH - 1].1)
    }

    fn prepare(&self, device: &mut Device, (first, _): &Self::Single) -> OL {
        let PreNorm {
            self_attn: attention,
            ..
        } = first;
        attention.output.forward(device, Begin(()))
    }

    fn first(
        &self,
        device: &mut Device,
        (first, adapters): &Self::Single,
        span: usize,
        embedded: &Rows<Z>,
        stored: &mut Stored<Z>,
        projecting: &mut OL,
    ) {
        let mut adapters = *adapters;
        let tile = self.live.tile::<Span>(span);
        let tokenwise = Tokenwise(embedded, first);
        let state = (stored, &mut adapters, (projecting, self.last(span)));
        tokenwise.forward(device, (tile, self.call, state));
    }

    fn attend(
        &self,
        device: &mut Device,
        index: usize,
        blocks: &mut Blocks<KvHeads, Head>,
        stored: &Stored<Z>,
        attended: &mut Attended<Z>,
    ) -> DF {
        let layer = self.slice(index);
        let mut pool = cache::Layer {
            blocks,
            entry: index * self.range,
        };
        let PreNorm {
            self_attn: attention,
            mlp,
            ..
        } = &layer;
        let Attention {
            cache: stage,
            attend,
            ..
        } = attention;
        let (_, down) = mlp.parts();
        let context = &self.call.context.0;
        let operands = (&context.write, &context.read);
        let deferred = stage.forward(
            &mut *device,
            ((&stored.retained, operands, self.live), &mut pool),
        );
        let history = Retained {
            pool: pool.read(),
            key: &stored.retained.0,
            value: &stored.retained.1,
            read: &stage.read,
        };
        let rows = (&stored.queries, &history, &context.read);
        // The down projection's first panel lands while the attention's last history is in
        // flight; the output projection's weights landed in the layer before's last period.
        let mut panel = down.forward(&mut *device, Begin(Begin(())));
        let boundary = (down, &mut panel);
        let rows = (rows.0, rows.1, rows.2, boundary, &mut attended.0);
        attend.forward(&mut *device, rows);
        let rows = (deferred, &stored.retained, &context.write);
        stage.forward(device, (rows, &mut pool));
        panel
    }

    fn transition(
        &self,
        device: &mut Device,
        (layer, next, adapters, following): &Self::Pair,
        span: usize,
        attended: &Attended<Z>,
        panel: &DF,
        stored: &mut Stored<Z>,
        projecting: &mut OL,
    ) {
        let (mut adapters, mut following) = (*adapters, *following);
        let tile = self.live.tile::<Span>(span);
        let tokenwise = Tokenwise(layer, next);
        let output = (tile.with(attended), projecting);
        let ahead = (panel, self.last(span));
        let state = (stored, (&mut adapters, &mut following), ahead);
        tokenwise.forward(device, (output, self.call, state));
    }

    fn finish(
        &self,
        device: &mut Device,
        (final_layer, adapters): &Self::Single,
        span: usize,
        attended: &Attended<Z>,
        panel: &DF,
        stored: &Stored<Z>,
        projecting: &mut OL,
    ) -> RowTile<Z> {
        let mut adapters = *adapters;
        let tile = self.live.tile::<Span>(span);
        let input = tile.with(&stored.rows);
        let output = (tile.with(attended), projecting);
        let tokenwise = Tokenwise(final_layer, &self.model.body.norm);
        let state = (&mut adapters, panel);
        tokenwise.forward(device, ((output, input), self.call, state))
    }

    fn spill(&self, device: &mut Device, span: usize, rows: &RowTile<Z>, head: &mut Rows<Z>) {
        let tile = self.live.tile::<Span>(span);
        head.spill(device, rows.value(), tile);
    }
}

/// A launch's rows through the catalog base model's leaves in the family's order, at any size and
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
        &'i mut launch::Input<'a, Z>,
        launch::Body<'s, Z, launch::Stack<'b, [launch::Layer<T>; DEPTH]>>,
    )> for Decoder<&'m launch::Base<Z, P>>
where
    Z: Geometry<
            KvHeads = KvHeads,
            Head = Head,
            Hidden = H,
            Norm<H, Hbm> = RmsNorm<H, E, Chip>,
            Norm<H, Layered<DEPTH, Hbm>> = RmsNorm<
                H,
                E,
                Chip,
                Weight<m![H], Chip, StackedTensor<bf16, Chip, m![H], DEPTH>>,
            >,
            Layers<()> = [(); DEPTH],
        > + Decode
        + qwen3::Front
        + 'static,
    H: Tiled<Capacity = axis::Rows<C>, Last = axis::Rows<L>>,
    P: SliceForm,
    T: States,
    swiglu::Down<Intermediate<Z>>: AxisName,
    Catalog<P, Z>: Cut<Z, T, Landed = OL, First = DF>,
    OutputProjection<P, Z>: Module<Begin<()>, Output = OL>,
    DownProjection<P, Z>:
        Module<Begin<Begin<()>>, Output = DF> + for<'g> Module<&'g mut DF, Output = ()>,
{
    type Output = (Rows<Z>, &'a Selected<Capacity<Z>>);

    fn forward(
        &self,
        device: &mut Device,
        (input, body): (
            &'i mut launch::Input<'a, Z>,
            launch::Body<'s, Z, launch::Stack<'b, [launch::Layer<T>; DEPTH]>>,
        ),
    ) -> Self::Output {
        let model = self.0;
        let live = Live::<(), Capacity<Z>>::read(&input.count);
        let context = (model.rotary_emb).forward(&mut *device, (live, &mut input.cache));
        let call = Call {
            context: &context,
            tokens: &input.tokens,
        };
        let ((embedded, (blocks, slots)), ()) = body;
        let range = blocks.tokens.len() / DEPTH;
        let spans = live.count::<Span>();
        let steps = BaseSteps::<Z, P, T, DEPTH, OL, DF> {
            model,
            call,
            live,
            spans,
            slots,
            range,
            marker: PhantomData,
        };
        let mut eval = Eval::new(device);
        let head = schedule(
            &mut eval,
            &steps,
            Range::<schedule::Layer>::new(DEPTH),
            Range::<schedule::Row>::new(spans),
            Eval::wrap(embedded),
            Eval::wrap(&mut **blocks),
        );
        (Eval::unwrap(head), call.context.1)
    }
}

/// The base model's loops over a launch of size `Z`: the head's rows and the rows it selects.
type Loops<'a, Z> = (Rows<Z>, &'a Selected<Capacity<Z>>);

/// A launch of the catalog's causal model: its base model's loops, then the selected rows' greedy
/// tokens.
impl<'i, 'a, 's, Z: Geometry + Decode + 'static, B, P: Form, L>
    Module<(&'i mut launch::Input<'a, Z>, launch::State<'s, Z, L>)>
    for ForCausalLM<Z, launch::Over<Z, B, P>, LmHead<Z, Hbm>, P>
where
    for<'m> Decoder<&'m launch::Over<Z, B, P>>:
        Module<(&'i mut launch::Input<'a, Z>, launch::Body<'s, Z, L>), Output = Loops<'a, Z>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (&'i mut launch::Input<'a, Z>, launch::State<'s, Z, L>),
    ) {
        let (body, tokens) = state;
        let (head, selected) = Decoder(&self.model).forward(&mut *device, (input, body));
        self.lm_head.read(device, &head, selected, tokens);
    }
}

/// A launch of the catalog's base model: its loops, then the selected rows' hidden values.
impl<'i, 'a, 's, Z: Geometry + Decode + 'static, B, P: Form, L>
    Module<(
        &'i mut launch::Input<'a, Z>,
        launch::State<'s, Z, L, launch::Values<Z>>,
    )> for launch::Over<Z, B, P>
where
    for<'m> Decoder<&'m Self>:
        Module<(&'i mut launch::Input<'a, Z>, launch::Body<'s, Z, L>), Output = Loops<'a, Z>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut launch::Input<'a, Z>,
            launch::State<'s, Z, L, launch::Values<Z>>,
        ),
    ) {
        let (body, rows) = state;
        let (head, selected) = Decoder(self).forward(&mut *device, (input, body));
        selected.hidden(device, &head, rows);
    }
}

/// A launch of the catalog's sequence classifier: its base model's loops, then the selected rows'
/// scores.
impl<'i, 'a, 's, Z: Geometry + Decode + 'static, B, P: Form, L>
    Module<(
        &'i mut launch::Input<'a, Z>,
        launch::State<'s, Z, L, launch::Scores<Z>>,
    )> for ForSequenceClassification<Z, launch::Over<Z, B, P>, Classifier<Width<Z>>, P>
where
    for<'m> Decoder<&'m launch::Over<Z, B, P>>:
        Module<(&'i mut launch::Input<'a, Z>, launch::Body<'s, Z, L>), Output = Loops<'a, Z>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, state): (
            &'i mut launch::Input<'a, Z>,
            launch::State<'s, Z, L, launch::Scores<Z>>,
        ),
    ) {
        let (body, scores) = state;
        let (head, selected) = Decoder(&self.model).forward(&mut *device, (input, body));
        self.score.read(device, &head, selected, scores);
    }
}

/// Block-scaled FP8 Qwen3-8B's launch runs its catalog model.
impl<'i, 'a, 's, L>
    Module<(
        &'i mut launch::Input<'a, qwen3::Size<"8B">>,
        launch::State<'s, qwen3::Size<"8B">, L>,
    )> for fp8::ForCausalLM
where
    launch::Model<qwen3::Size<"8B">, BlockScaled>: Module<
            (
                &'i mut launch::Input<'a, qwen3::Size<"8B">>,
                launch::State<'s, qwen3::Size<"8B">, L>,
            ),
            Output = (),
        >,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'i mut launch::Input<'a, qwen3::Size<"8B">>,
            launch::State<'s, qwen3::Size<"8B">, L>,
        ),
    ) {
        self.model.forward(device, args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::decoder::attention::llama;
    use crate::models::decoder::form::{Affine, ChannelScaled};
    use crate::schedule::Stmt;

    fn count_stmts(stmts: &[Stmt]) -> (usize, usize, usize) {
        stmts
            .iter()
            .fold((0, 0, 0), |(ops, layers, rows), stmt| match stmt {
                Stmt::Op { .. } => (ops + 1, layers, rows),
                Stmt::Fold { axis, body, .. } => {
                    let (bo, bl, br) = count_stmts(body);
                    (
                        ops + bo,
                        layers + bl + usize::from(axis == "Layer"),
                        rows + br + usize::from(axis == "Row"),
                    )
                }
                Stmt::Branch {
                    then_body,
                    else_body,
                    ..
                }
                | Stmt::BranchIdx {
                    then_body,
                    else_body,
                    ..
                } => {
                    let (to, tl, tr) = count_stmts(then_body);
                    let (eo, el, er) = count_stmts(else_body);
                    (ops + to + eo, layers + tl + el, rows + tr + er)
                }
                Stmt::Empty { .. } => (ops, layers, rows),
            })
    }

    fn verify_ir(ir: &ScheduleIr, family: &str) {
        assert_eq!(ir.schema_version, 1);
        assert_eq!(ir.family, family);
        assert_eq!(ir.chips, 1);
        assert!(!ir.inputs.is_empty());
        assert!(!ir.outputs.is_empty());
        assert!(!ir.values.is_empty());
        let (ops, layers, rows) = count_stmts(&ir.body);
        assert!(ops >= 7);
        assert_eq!(layers, 1);
        assert_eq!(rows, 3);
        let json = serde_json::to_string(ir).expect("serialize ScheduleIr");
        let parsed: ScheduleIr = serde_json::from_str(&json).expect("deserialize ScheduleIr");
        assert_eq!(&parsed, ir);
    }

    /// Each catalog root, of every size and projection form a registry row serves, runs by the
    /// decoder family's one loop on its launch's input and the state ending in the place its head
    /// writes: the causal model's tokens, the base model's hidden values, the classifier's scores.
    #[test]
    fn every_root_runs_by_the_loop() {
        fn runs<R, Z: Geometry + Decode, O>()
        where
            for<'i, 'a, 's, 'b> R: Module<(
                &'i mut launch::Input<'a, Z>,
                launch::State<'s, Z, launch::Stack<'b, <Z as Geometry>::Layers<launch::Layer>>, O>,
            )>,
        {
        }
        type Q<const N: &'static str> = qwen3::Size<N>;
        runs::<launch::Model<Q<"0.6B">, Affine>, Q<"0.6B">, launch::Tokens<Q<"0.6B">>>();
        runs::<launch::Base<Q<"0.6B">, Affine>, Q<"0.6B">, launch::Values<Q<"0.6B">>>();
        runs::<launch::Classifier<Q<"0.6B">, Affine>, Q<"0.6B">, launch::Scores<Q<"0.6B">>>();
        runs::<launch::Model<Q<"1.7B">, Affine>, Q<"1.7B">, launch::Tokens<Q<"1.7B">>>();
        runs::<launch::Base<Q<"1.7B">, Affine>, Q<"1.7B">, launch::Values<Q<"1.7B">>>();
        runs::<launch::Classifier<Q<"1.7B">, Affine>, Q<"1.7B">, launch::Scores<Q<"1.7B">>>();
        runs::<launch::Model<Q<"4B">, Affine>, Q<"4B">, launch::Tokens<Q<"4B">>>();
        runs::<launch::Base<Q<"4B">, Affine>, Q<"4B">, launch::Values<Q<"4B">>>();
        runs::<launch::Classifier<Q<"4B">, Affine>, Q<"4B">, launch::Scores<Q<"4B">>>();
        runs::<launch::Model<Q<"8B">, Affine>, Q<"8B">, launch::Tokens<Q<"8B">>>();
        runs::<launch::Base<Q<"8B">, Affine>, Q<"8B">, launch::Values<Q<"8B">>>();
        runs::<launch::Classifier<Q<"8B">, Affine>, Q<"8B">, launch::Scores<Q<"8B">>>();
        runs::<launch::Model<Q<"0.6B">, ChannelScaled>, Q<"0.6B">, launch::Tokens<Q<"0.6B">>>();
        runs::<launch::Model<Q<"1.7B">, ChannelScaled>, Q<"1.7B">, launch::Tokens<Q<"1.7B">>>();
        runs::<launch::Model<Q<"4B">, ChannelScaled>, Q<"4B">, launch::Tokens<Q<"4B">>>();
        runs::<fp8::ForCausalLM, Q<"8B">, launch::Tokens<Q<"8B">>>();
        type Llama = llama::Size<"8B">;
        runs::<launch::Model<Llama, Affine>, Llama, launch::Tokens<Llama>>();
        runs::<llama::fp8::ForCausalLM, llama::fp8::Size, launch::Tokens<llama::fp8::Size>>();
        runs::<
            llama::nvfp4::ForCausalLM<llama::nvfp4::Adaptive>,
            llama::nvfp4::Size,
            launch::Tokens<llama::nvfp4::Size>,
        >();
        runs::<
            llama::nvfp4::ForCausalLM<llama::nvfp4::Invariant>,
            llama::nvfp4::Size,
            launch::Tokens<llama::nvfp4::Size>,
        >();
        type Mistral = llama::Size<"Mistral-7B">;
        runs::<launch::Model<Mistral, Affine>, Mistral, launch::Tokens<Mistral>>();
    }

    /// Quoting the shared decoder schedule produces valid roundtripping v1 `ScheduleIr` for every
    /// Qwen3, Llama, and Mistral catalog size and projection form.
    #[test]
    fn quotes_decoder_schedule() {
        type Q<const N: &'static str> = qwen3::Size<N>;
        verify_ir(
            &Decoder::<launch::Base<Q<"0.6B">, Affine>>::quote("qwen3::0.6B::bf16"),
            "qwen3::0.6B::bf16",
        );
        verify_ir(
            &Decoder::<launch::Base<Q<"1.7B">, Affine>>::quote("qwen3::1.7B::bf16"),
            "qwen3::1.7B::bf16",
        );
        verify_ir(
            &Decoder::<launch::Base<Q<"4B">, Affine>>::quote("qwen3::4B::bf16"),
            "qwen3::4B::bf16",
        );
        verify_ir(
            &Decoder::<launch::Base<Q<"8B">, Affine>>::quote("qwen3::8B::bf16"),
            "qwen3::8B::bf16",
        );
        verify_ir(
            &Decoder::<launch::Base<Q<"0.6B">, ChannelScaled>>::quote("qwen3::0.6B::fp8"),
            "qwen3::0.6B::fp8",
        );
        verify_ir(
            &Decoder::<launch::Base<Q<"1.7B">, ChannelScaled>>::quote("qwen3::1.7B::fp8"),
            "qwen3::1.7B::fp8",
        );
        verify_ir(
            &Decoder::<launch::Base<Q<"4B">, ChannelScaled>>::quote("qwen3::4B::fp8"),
            "qwen3::4B::fp8",
        );
        verify_ir(
            &Decoder::<launch::Base<Q<"8B">, BlockScaled>>::quote("qwen3::8B::fp8"),
            "qwen3::8B::fp8",
        );
        verify_ir(
            &Decoder::<launch::Base<llama::Size<"8B">, Affine>>::quote("llama::8B::bf16"),
            "llama::8B::bf16",
        );
        verify_ir(
            &Decoder::<launch::Base<llama::Size<"Mistral-7B">, Affine>>::quote("mistral::7B::bf16"),
            "mistral::7B::bf16",
        );
    }
}
