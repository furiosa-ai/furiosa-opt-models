//! Attention-to-attention schedules for dense, FP8, and NVFP4 decoder models.
//!
//! - Attention is a decoder's only step that reads other tokens' rows: a layer attends once every
//!   row tile stored its queries, keys, and values, then each tile runs up to the next attention.
//! - All decoders share `prepare` and `with_cache`; dense and channel-scaled FP8 also share
//!   `store_period`.

use crate::Begin;
use crate::Module;
use crate::models::decoder::Form;
use crate::models::decoder::attention::qwen3::{self, LmHead, QueryHeads, fp8};
use crate::models::decoder::attention::{
    ForCausalLM, ForSequenceClassification, Geometry, Head, KvHeads, Qwen2Layer,
};
use crate::models::decoder::form::BlockScaled;
use crate::models::decoder::launch;
use crate::modules::attention::{
    Attention, KeyValue as CacheStage, NormalizedQkv, Positioned, Projection,
};
use crate::modules::generic::collection::View;
use crate::modules::language::{Backbone, Classifier, Selected};
use crate::modules::lora::States;
use crate::modules::residual::Residual;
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
use crate::specialize::attention::Decode;
use crate::tensor::axis;
use crate::tensor::cache::{self, Blocks};
use crate::tensor::live::{Fill, Live, Spill};
use crate::tensor::memory::Hbm;
use crate::tensor::parallel::Chip;
use crate::{Sequential, Then};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

pub mod block;
mod channel;
pub mod fp8_block;
pub mod moe;
pub(crate) mod nvfp4;
pub mod recurrent;
mod rows;

type Catalog<P, Z> = qwen3::Layer<Z, P, bf16, Hbm>;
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
type OutputProjection<P, Z> = <P as Form>::Output<<Z as Geometry>::Queries, Width<Z>, Hbm>;
type DownProjection<P, Z> = <P as Form>::Down<Width<Z>, Intermediate<Z>, Hbm>;
type Capacity<Z> = launch::Capacity<Z>;
type Reach<Z> = <Z as Decode>::Reach;
type Width<Z> = <Z as Geometry>::Hidden;
type Intermediate<Z> = <Z as Geometry>::Intermediate;
type Groups<Z> = <Z as Geometry>::Groups;
type Rows<Z> = HbmTensor<bf16, Chip, Blocked<Width<Z>, Capacity<Z>>>;
type QueryRows<Z> =
    HbmTensor<bf16, Chip, m![{ Symbol<Reach<Z>> }, KvHeads, { Symbol<Groups<Z>> }, Head]>;
type KeyRows<Z> = HbmTensor<bf16, Chip, m![{ Symbol<Reach<Z>> }, KvHeads, Head]>;
type KeyValue<Z> = (KeyRows<Z>, KeyRows<Z>);
type Norm<Z> = <Z as Geometry>::Norm<Width<Z>, Hbm>;
type Gain<Z> = <Stage as crate::Op<&'static Norm<Z>>>::Output;
type Context<'a, Z> = launch::Context<
    'a,
    Capacity<Z>,
    Reach<Z>,
    <Z as Decode>::Sequences,
    <Z as Decode>::Slots,
    Groups<Z>,
    launch::Waves<Z>,
    <Z as Decode>::Windows,
>;
type RowTile<Z> = Live<Owned<Width<Z>, Span>, Capacity<Z>>;
type Period<'n, G, Z, F> = Next<'n, G, Width<Z>, F, Capacity<Z>>;
type Queries<G, Z> = query::Queries<G, QueryHeads<Z>, Head>;
type Pairs<G> = query::Pairs<G, KvHeads, Head>;
type Rotation<Z> = SplitHalf<Head, group::Rotation<<Z as Decode>::Slots, Row<Head>>>;
type Coefficients<G, Z> =
    <ToDm<G, QueryHeads<Z>> as crate::Op<(&'static Rotation<Z>, usize)>>::Output;
type Projecting<'o, 'r, Z, L> = (&'o mut L, Live<&'r QueryRows<Z>, Capacity<Z>>);
type Loops<'a, Z> = (Rows<Z>, &'a Selected<Capacity<Z>>);

/// Reads the live row count, builds rotary/paging context, and embeds the launch's token IDs.
fn prepare<'a, Z, R, E>(
    device: &mut Device,
    rotary: &R,
    embedding: &E,
    embedded: &mut Rows<Z>,
    input: &mut launch::Input<'a, Z>,
) -> (Live<(), Capacity<Z>>, Context<'a, Z>)
where
    Z: Geometry<KvHeads = KvHeads, Head = Head> + Decode + 'static,
    R: for<'i> crate::Op<
            (Live<(), Capacity<Z>>, &'i mut &'a launch::Operands<Z>),
            Output = Context<'a, Z>,
        >,
    E: for<'i> crate::Op<embedding::Launch<'i, Width<Z>, Capacity<Z>, Chip>, Output = ()>,
{
    let live = Live::<(), Capacity<Z>>::read(&input.count);
    let context = crate::Op::forward(rotary, &mut *device, (live, &mut input.cache));
    crate::Op::forward(
        embedding,
        device,
        embedding::Launch {
            ids: &input.tokens,
            count: live,
            output: embedded,
        },
    );
    (live, context)
}

/// Writes item rows to a layer's cache before running `body` over retained history, then flushes
/// deferred prefill rows.
fn with_cache<Z, R>(
    device: &mut Device,
    stage: &CacheStage<Scatter, Gather>,
    (blocks, entry): (&mut Blocks<KvHeads, Head>, usize),
    retained: &KeyValue<Z>,
    context: &Context<'_, Z>,
    live: Live<(), Capacity<Z>>,
    body: impl FnOnce(&mut Device, &Retained<'_, Reach<Z>, KvHeads, Head>) -> R,
) -> R
where
    Z: Geometry<KvHeads = KvHeads, Head = Head> + Decode + 'static,
{
    let mut pool = cache::Layer { blocks, entry };
    let deferred = stage.forward(
        &mut *device,
        (),
        &mut pool,
        (retained, (&context.0.write, &context.0.read), live),
    );
    let history = Retained {
        pool: pool.read(),
        key: &retained.0,
        value: &retained.1,
        read: &stage.read,
    };
    let output = body(&mut *device, &history);
    stage.forward(
        device,
        (),
        &mut pool,
        (deferred, retained, &context.0.write),
    );
    output
}

/// Rotates queries and spills them while keys and values project, then normalizes, rotates, and
/// spills keys with values.
fn store_period<Z, G, S, KeyProjected>(
    device: &mut Device,
    (positions, coefficients): (&Rotary<Head>, &Coefficients<G, Z>),
    (queries, retained, state): (&mut QueryRows<Z>, &mut KeyValue<Z>, &mut S),
    start: usize,
    projected: Queries<G, Z>,
    (project_key, project_value, normalize_key): (
        impl FnOnce(&mut Device, &mut S) -> KeyProjected,
        impl FnOnce(&mut Device, &mut S) -> Pairs<G>,
        impl FnOnce(&mut Device, KeyProjected) -> Pairs<G>,
    ),
) where
    Z: Geometry<KvHeads = KvHeads, Head = Head> + Decode + 'static,
    G: Group,
{
    let query_rotation = crate::Op::forward(&group::Stage, device, coefficients);
    let rotated_queries = crate::Op::forward(positions, device, (&projected, &query_rotation));
    let keys = project_key(device, state);
    queries.spill(device, &rotated_queries, start);
    let values = project_value(device, state);
    let keys = normalize_key(device, keys);
    let key_rotation = crate::Op::forward(
        &group::Stage,
        device,
        (coefficients, PhantomData::<KvHeads>),
    );
    let rotated_keys = crate::Op::forward(positions, device, (&keys, &key_rotation));
    retained.spill(device, (&rotated_keys, &values), start);
}

// # The cut of a pre-norm layer at its attention

/// A pre-norm layer cut at its attention so one schedule runs every projection form without
/// repeating leaf bounds at the decoder loop.
trait Cut<Z: Geometry + Decode + 'static, A: States> {
    type Begun;
    type Front;
    type Landed;
    type First;

    fn front(&self, device: &mut Device, tile: Live<(), Capacity<Z>>) -> Self::Begun;

    fn land(
        &self,
        device: &mut Device,
        tile: Live<(), Capacity<Z>>,
        front: Self::Begun,
    ) -> Self::Front;

    fn start(
        &self,
        device: &mut Device,
        context: &Context<'_, Z>,
        front: Self::Front,
        rows: RowTile<Z>,
        state: (&mut Rows<Z>, &mut QueryRows<Z>, &mut KeyValue<Z>, &mut A),
        ahead: (&mut Self::Landed, usize),
    );

    fn finish<Begun, NextFront>(
        &self,
        device: &mut Device,
        output: (Live<&QueryRows<Z>, Capacity<Z>>, &mut Self::Landed),
        input: Live<&Rows<Z>, Capacity<Z>>,
        state: (&mut A, &Self::First),
        next: (
            impl FnOnce(&mut Device) -> Begun,
            impl FnOnce(&mut Device, Begun) -> NextFront,
        ),
    ) -> (RowTile<Z>, NextFront);
}

struct Front<Gain, Value, Key, Query, QueryNorm, KeyNorm> {
    gain: Gain,
    value: Value,
    key: Key,
    query: Query,
    query_norm: QueryNorm,
    key_norm: KeyNorm,
}

impl<
    Z,
    Hidden,
    const EPSILON: usize,
    const CAPACITY: usize,
    const LAST: usize,
    Query,
    Key,
    Value,
    QueryNorm,
    KeyNorm,
    Attend,
    Output,
    GateUp,
    Down,
    Values,
    Storage,
    Keys,
    Half,
    ReadyQuery,
    NormQuery,
    NormKey,
    Pair,
    Unit,
    PairQueries,
    UnitQueries,
    PairKeys,
    UnitKeys,
    Landed,
    Gate,
    GateStaged,
    Gated,
    Product,
    Panel,
    First,
    Staged,
    Loaded,
    Ready,
    Exchanged,
    Adapters,
> Cut<Z, Adapters> for Layer<Z, Query, Key, Value, QueryNorm, KeyNorm, Attend, Output, GateUp, Down>
where
    Adapters: States,
    Z: Geometry<
            KvHeads = KvHeads,
            Head = Head,
            Hidden = Hidden,
            Norm<Hidden, Hbm> = RmsNorm<Hidden, EPSILON, Chip>,
        > + Decode
        + 'static,
    Hidden: Tiled<Capacity = axis::Rows<CAPACITY>, Last = axis::Rows<LAST>>,
    swiglu::Down<Intermediate<Z>>: AxisName,
    Value: for<'x> Module<Begin<()>, Live<(), Capacity<Z>>, &'x mut (), Output = Values>,
    Values: for<'x> Module<
            Begin<()>,
            Live<(), Capacity<Z>>,
            &'x mut (),
            Output = Launch<Width<Z>, Storage, Capacity<Z>>,
        > + for<'n, 'x> Module<
            Begin<Period<'n, TilePair, Z, Storage>>,
            Live<(), Capacity<Z>>,
            &'x mut (),
            Output = (),
        > + for<'n, 'x> Module<
            Period<'n, TilePair, Z, Storage>,
            Live<(), Capacity<Z>>,
            &'x mut (),
            Output = Pair,
        > + for<'n, 'x> Module<
            Period<'n, Tiles<1>, Z, Storage>,
            Live<(), Capacity<Z>>,
            &'x mut (),
            Output = Unit,
        > + for<'r, 'x> Module<
            &'r Pair,
            Live<(), Capacity<Z>>,
            &'x mut Adapters::Value,
            Output = Pairs<TilePair>,
        > + for<'r, 'x> Module<
            &'r Unit,
            Live<(), Capacity<Z>>,
            &'x mut Adapters::Value,
            Output = Pairs<Tiles<1>>,
        >,
    Key: for<'x> Module<Begin<()>, Live<(), Capacity<Z>>, &'x mut (), Output = Keys>,
    Keys: for<'r, 'x> Module<
            &'r Pair,
            Live<(), Capacity<Z>>,
            &'x mut Adapters::Key,
            Output = PairKeys,
        > + for<'r, 'x> Module<
            &'r Unit,
            Live<(), Capacity<Z>>,
            &'x mut Adapters::Key,
            Output = UnitKeys,
        >,
    Query: for<'x> Module<Begin<Begin<()>>, Live<(), Capacity<Z>>, &'x mut (), Output = Begin<Half>>
        + for<'x> Module<Begin<Half>, Live<(), Capacity<Z>>, &'x mut (), Output = ReadyQuery>,
    ReadyQuery: for<'r, 'x> Module<
            &'r Pair,
            Live<(), Capacity<Z>>,
            &'x mut Adapters::Query,
            Output = PairQueries,
        > + for<'r, 'x> Module<
            &'r Unit,
            Live<(), Capacity<Z>>,
            &'x mut Adapters::Query,
            Output = UnitQueries,
        >,
    QueryNorm: for<'x> Module<Begin<()>, Live<(), Capacity<Z>>, &'x mut (), Output = NormQuery>,
    NormQuery: for<'x> Module<
            PairQueries,
            Live<(), Capacity<Z>>,
            &'x mut (),
            Output = Queries<TilePair, Z>,
        > + for<'x> Module<
            UnitQueries,
            Live<(), Capacity<Z>>,
            &'x mut (),
            Output = Queries<Tiles<1>, Z>,
        >,
    KeyNorm: for<'x> Module<Begin<()>, Live<(), Capacity<Z>>, &'x mut (), Output = NormKey>,
    NormKey: for<'x> Module<PairKeys, Live<(), Capacity<Z>>, &'x mut (), Output = Pairs<TilePair>>
        + for<'x> Module<UnitKeys, Live<(), Capacity<Z>>, &'x mut (), Output = Pairs<Tiles<1>>>,
    Output: for<'x> Module<Begin<()>, (), &'x mut (), Output = Landed>
        + for<'g, 'x> Module<&'g mut Landed, (), &'x mut (), Output = ()>
        + for<'o, 'r, 'x> Module<
            Begin<Begin<Projecting<'o, 'r, Z, Landed>>>,
            (),
            &'x mut (),
            Output = Begin<Projecting<'o, 'r, Z, Landed>>,
        > + for<'o, 'r, 'x> Module<
            Begin<Projecting<'o, 'r, Z, Landed>>,
            (),
            &'x mut (),
            Output = Projecting<'o, 'r, Z, Landed>,
        > + for<'o, 'r, 'x> Module<
            Projecting<'o, 'r, Z, Landed>,
            (),
            &'x mut Adapters::Output,
            Output = Owned<Width<Z>, Span>,
        >,
    GateUp: for<'x> Module<Begin<()>, (), &'x mut (), Output = Gate>
        + for<'r, 'x> Module<
            Begin<(Gate, Live<&'r Owned<Width<Z>, Span>, Capacity<Z>>)>,
            (),
            &'x mut (),
            Output = GateStaged,
        > + for<'r, 'x> Module<
            (GateStaged, Live<&'r Owned<Width<Z>, Span>, Capacity<Z>>),
            (),
            &'x mut Adapters::GateUp,
            Output = Gated,
        >,
    SwiGlu: for<'x> Module<Live<Gated, Capacity<Z>>, (), &'x mut (), Output = Product>,
    Down: for<'x> Module<Begin<usize>, (), &'x mut (), Output = Panel>
        + for<'x> Module<Begin<Begin<()>>, (), &'x mut (), Output = First>
        + for<'x> Module<Begin<(Live<Product, Capacity<Z>>, ())>, (), &'x mut (), Output = Staged>
        + for<'x> Module<Live<(Staged, Panel), Capacity<Z>>, (), &'x mut (), Output = Loaded>
        + for<'x> Module<(Loaded, Panel), (), &'x mut (), Output = Ready>
        + for<'f, 'x> Module<
            Begin<Live<(Ready, &'f First), Capacity<Z>>>,
            (),
            &'x mut (),
            Output = Exchanged,
        > + for<'x> Module<
            Live<Exchanged, Capacity<Z>>,
            (),
            &'x mut Adapters::Down,
            Output = Owned<Width<Z>, Span>,
        >,
{
    type Begun = Front<Gain<Z>, Values, Keys, Begin<Half>, NormQuery, NormKey>;
    type Front = Front<Gain<Z>, Values, Keys, ReadyQuery, NormQuery, NormKey>;
    type Landed = Landed;
    type First = First;

    fn front(&self, device: &mut Device, tile: Live<(), Capacity<Z>>) -> Self::Begun {
        let Sequential(Residual(norm, attention, _), _) = self;
        let NormalizedQkv {
            projection: Projection { query, key, value },
            query_norm,
            key_norm,
        } = &attention.0.qkv.projection;
        let value = value.forward(&mut *device, tile, &mut (), Begin(()));
        let gain = crate::Op::forward(&Stage, &mut *device, &norm.0);
        let key = key.forward(&mut *device, tile, &mut (), Begin(()));
        let query = query.forward(&mut *device, tile, &mut (), Begin(Begin(())));
        let query_norm = query_norm.forward(&mut *device, tile, &mut (), Begin(()));
        let key_norm = key_norm.forward(&mut *device, tile, &mut (), Begin(()));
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
        let Sequential(Residual(_, attention, _), _) = self;
        let query = &attention.0.qkv.projection.projection.query;
        Front {
            gain: front.gain,
            value: front.value,
            key: front.key,
            query: query.forward(device, tile, &mut (), front.query),
            query_norm: front.query_norm,
            key_norm: front.key_norm,
        }
    }

    fn start(
        &self,
        device: &mut Device,
        context: &Context<'_, Z>,
        front: Self::Front,
        rows: RowTile<Z>,
        (residual, queries, retained, adapters): (
            &mut Rows<Z>,
            &mut QueryRows<Z>,
            &mut KeyValue<Z>,
            &mut Adapters,
        ),
        (projecting, last): (&mut Landed, usize),
    ) {
        let Sequential(Residual(_, attention, _), _) = self;
        let Attention {
            qkv: Positioned { positions, .. },
            output,
            ..
        } = &attention.0;
        let Front {
            gain,
            value,
            key,
            query,
            query_norm,
            key_norm,
        } = front;
        let tile = rows.with(());
        let mut launch = value.forward(&mut *device, tile, &mut (), Begin(()));
        let normalized = gain.forward(&mut *device, (), &mut (), &rows);
        // The rows the periods read lie apart from the launch, which the period loops carry.
        let mut home = Normalized::new();
        home.spill(&mut *device, normalized.value(), (tile, tile.rows()));
        let rotation = &context.0.positions;
        type PairPeriod = <TilePair as Group>::Period;
        let pairs = tile.count::<Tile>() / 2;
        let single = tile.count::<Tile>() % 2;
        let most = <Capacity<Z>>::SIZE / PairPeriod::SIZE;
        for _ in 0..(pairs + most - 1) / most {
            value.forward(
                &mut *device,
                tile,
                &mut (),
                Begin(launch.period::<TilePair>(&home, 0)),
            );
        }
        for at in 0..pairs {
            let start = tile.tile::<PairPeriod>(at).start();
            let next = launch.period::<TilePair>(&home, at);
            let landed = value.forward(&mut *device, tile, &mut (), next);
            // Coefficients land after rows and before projection because commands issue in order.
            let coefficients = crate::Op::forward(
                &ToDm::<TilePair, QueryHeads<Z>>(PhantomData),
                &mut *device,
                (rotation, start / PairPeriod::SIZE),
            );
            // The launch's last period lands output weights while its passes run.
            for _ in 0..last * (1 - single) * (1 - (pairs - 1 - at).min(1)) {
                output.forward(&mut *device, (), &mut (), &mut *projecting);
            }
            let projected = query.forward(&mut *device, tile, adapters.query(), &landed);
            let normalized = query_norm.forward(&mut *device, tile, &mut (), projected);
            store_period::<Z, TilePair, _, _>(
                device,
                (positions, &coefficients),
                (queries, retained, adapters),
                start,
                normalized,
                (
                    |device, adapters| key.forward(device, tile, adapters.key(), &landed),
                    |device, adapters| value.forward(device, tile, adapters.value(), &landed),
                    |device, keys| key_norm.forward(device, tile, &mut (), keys),
                ),
            );
        }
        // Residual rows store where DMA idles: behind the single period or after pairs.
        for _ in 0..1 - single {
            residual.spill(&mut *device, rows.value(), tile);
        }
        for _ in 0..single {
            let start = tile.tile::<Tile>(2 * pairs).start();
            let next = launch.period::<Tiles<1>>(&home, pairs);
            let landed = value.forward(&mut *device, tile, &mut (), next);
            let coefficients = crate::Op::forward(
                &ToDm::<Tiles<1>, QueryHeads<Z>>(PhantomData),
                &mut *device,
                (rotation, start / Tile::SIZE),
            );
            residual.spill(&mut *device, rows.value(), tile);
            for _ in 0..last {
                output.forward(&mut *device, (), &mut (), &mut *projecting);
            }
            let projected = query.forward(&mut *device, tile, adapters.query(), &landed);
            let normalized = query_norm.forward(&mut *device, tile, &mut (), projected);
            store_period::<Z, Tiles<1>, _, _>(
                device,
                (positions, &coefficients),
                (queries, retained, adapters),
                start,
                normalized,
                (
                    |device, adapters| key.forward(device, tile, adapters.key(), &landed),
                    |device, adapters| value.forward(device, tile, adapters.value(), &landed),
                    |device, keys| key_norm.forward(device, tile, &mut (), keys),
                ),
            );
        }
    }

    fn finish<Begun, NextFront>(
        &self,
        device: &mut Device,
        (attended, landed): (Live<&QueryRows<Z>, Capacity<Z>>, &mut Landed),
        input: Live<&Rows<Z>, Capacity<Z>>,
        (adapters, first): (&mut Adapters, &First),
        (before_exchange, after_exchange): (
            impl FnOnce(&mut Device) -> Begun,
            impl FnOnce(&mut Device, Begun) -> NextFront,
        ),
    ) -> (RowTile<Z>, NextFront) {
        let Sequential(Residual(_, attention, attention_sum), Residual(norm, mlp, mlp_sum)) = self;
        let Attention { output, .. } = &attention.0;
        let (gate_up, down) = mlp.0.parts();
        let tile = input.with(());
        let gain = crate::Op::forward(&Stage, &mut *device, &norm.0);
        let begun = output.forward(
            &mut *device,
            (),
            &mut (),
            Begin(Begin((&mut *landed, attended))),
        );
        // Residual rows land behind output rows so the cross-cluster sync hides under projection.
        let input = tile.with(input.value().fill(&mut *device, tile));
        // The first gate/up pair lands under output projection passes.
        let ahead = gate_up.forward(&mut *device, (), &mut (), Begin(()));
        let begun = output.forward(&mut *device, (), &mut (), begun);
        let projected = tile.with(output.forward(&mut *device, (), adapters.output(), begun));
        let attended = attention_sum.forward(&mut *device, (), &mut (), (&input, &projected));
        let normalized = gain.forward(&mut *device, (), &mut (), &attended);
        let rows = tile.with(normalized.value());
        let begun = gate_up.forward(&mut *device, (), &mut (), Begin((ahead, rows)));
        // The second down panel lands under gate/up contractions, the third under down's inputs.
        let second = down.forward(&mut *device, (), &mut (), Begin(1usize));
        let projected = gate_up.forward(&mut *device, (), adapters.gate_up(), (begun, rows));
        let product = SwiGlu.forward(&mut *device, (), &mut (), tile.with(projected));
        let staged = down.forward(&mut *device, (), &mut (), Begin((tile.with(product), ())));
        let landing = down.forward(&mut *device, (), &mut (), tile.with((staged, second)));
        let third = down.forward(&mut *device, (), &mut (), Begin(2usize));
        let ready = down.forward(&mut *device, (), &mut (), (landing, third));
        let begun_front = before_exchange(device);
        let exchanging = down.forward(device, (), &mut (), Begin(tile.with((ready, first))));
        let next_front = after_exchange(device, begun_front);
        let fed = tile.with(down.forward(&mut *device, (), adapters.down(), tile.with(exchanging)));
        (
            mlp_sum.forward(device, (), &mut (), (&attended, &fed)),
            next_front,
        )
    }
}

// rustdoc uses the old trait solver, which cannot prove these bounds and panics on the next impl.
#[cfg(not(doc))]
trait Body<I, S> {
    type Output;

    fn run(&self, device: &mut Device, state: S, input: I) -> Self::Output;
}

impl<
    'i,
    'a,
    's,
    'b,
    Z,
    P,
    T,
    const DEPTH: usize,
    Hidden,
    const EPSILON: usize,
    const CAPACITY: usize,
    const LAST: usize,
    Landed,
    First,
>
    Body<
        &'i mut launch::Input<'a, Z>,
        launch::Body<'s, Z, launch::Stack<'b, [launch::Layer<T>; DEPTH]>>,
    > for launch::Base<Z, P>
where
    Z: Geometry<
            KvHeads = KvHeads,
            Head = Head,
            Hidden = Hidden,
            Norm<Hidden, Hbm> = RmsNorm<Hidden, EPSILON, Chip>,
            Layers<()> = [(); DEPTH],
        > + Decode
        + qwen3::Front
        + 'static,
    Hidden: Tiled<Capacity = axis::Rows<CAPACITY>, Last = axis::Rows<LAST>>,
    P: Form,
    T: States,
    swiglu::Down<Intermediate<Z>>: AxisName,
    Catalog<P, Z>: View<DEPTH, Layer = Catalog<P, Z>> + Cut<Z, T, Landed = Landed, First = First>,
    OutputProjection<P, Z>: for<'x> Module<Begin<()>, (), &'x mut (), Output = Landed>,
    DownProjection<P, Z>: for<'x> Module<Begin<Begin<()>>, (), &'x mut (), Output = First>
        + for<'d, 'g> Module<&'g mut First, (), &'d mut (), Output = ()>,
{
    type Output = Loops<'a, Z>;

    fn run(
        &self,
        device: &mut Device,
        body: launch::Body<'s, Z, launch::Stack<'b, [launch::Layer<T>; DEPTH]>>,
        input: &'i mut launch::Input<'a, Z>,
    ) -> Self::Output {
        let ((embedded, (blocks, slots)), ()) = body;
        let range = blocks.tokens.len() / DEPTH;
        let Then(Backbone { embedding, body }, norm) = &self.body;
        let (live, context) =
            prepare::<Z, _, _>(device, &self.rotary_emb, &embedding.0, embedded, input);
        let layers = &body.layers.0;
        let spans = live.count::<Span>();
        let mut residual = Rows::<Z>::new();
        let mut queries = QueryRows::<Z>::new();
        let mut retained: KeyValue<Z> = (KeyRows::<Z>::new(), KeyRows::<Z>::new());
        let mut attended = QueryRows::<Z>::new();
        let attend = |device: &mut Device,
                      blocks: &mut Blocks<KvHeads, Head>,
                      layer: &Catalog<P, Z>,
                      index: usize,
                      queries: &QueryRows<Z>,
                      retained: &KeyValue<Z>,
                      attended: &mut QueryRows<Z>| {
            let Sequential(Residual(_, attention, _), Residual(_, mlp, _)) = layer;
            let (_, down) = mlp.0.parts();
            let Attention {
                cache: stage,
                attend,
                ..
            } = &attention.0;
            with_cache::<Z, _>(
                device,
                stage,
                (blocks, index * range),
                retained,
                &context,
                live,
                |device, history| {
                    // First down panel lands while attention's last history transfers.
                    let mut panel = down.forward(&mut *device, (), &mut (), Begin(Begin(())));
                    attend.forward(
                        &mut *device,
                        (),
                        &mut (),
                        (
                            queries,
                            history,
                            &context.0.read,
                            (down, &mut panel),
                            attended,
                        ),
                    );
                    panel
                },
            )
        };
        let first = layers.layer(0);
        let mut adapters = slots[0].1;
        // Output weights share one slot, landed during the previous layer's final tile.
        let Sequential(Residual(_, first_attention, _), _) = &first;
        let mut projecting = first_attention
            .0
            .output
            .forward(&mut *device, (), &mut (), Begin(()));
        // Branchless 0/1 trip count so the last tile lands the next layer's output weights.
        let last_tile = |span: usize| 1 - (spans - 1 - span).min(1);
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let begun = first.front(device, tile);
            let front = first.land(device, tile, begun);
            let rows = tile.with(embedded.fill(&mut *device, tile));
            first.start(
                device,
                &context,
                front,
                rows,
                (&mut residual, &mut queries, &mut retained, &mut adapters),
                (&mut projecting, last_tile(span)),
            );
        }
        for index in 0..DEPTH - 1 {
            let (layer, next) = (layers.layer(index), layers.layer(index + 1));
            let panel = attend(
                device,
                blocks,
                &layer,
                index,
                &queries,
                &retained,
                &mut attended,
            );
            let (mut adapters, mut following) = (slots[index].1, slots[index + 1].1);
            for span in 0..spans {
                let tile = live.tile::<Span>(span);
                let (rows, front) = layer.finish(
                    device,
                    (tile.with(&attended), &mut projecting),
                    tile.with(&residual),
                    (&mut adapters, &panel),
                    (
                        |device| next.front(device, tile),
                        |device, begun| next.land(device, tile, begun),
                    ),
                );
                next.start(
                    device,
                    &context,
                    front,
                    rows,
                    (&mut residual, &mut queries, &mut retained, &mut following),
                    (&mut projecting, last_tile(span)),
                );
            }
        }
        let final_layer = layers.layer(DEPTH - 1);
        let panel = attend(
            device,
            blocks,
            &final_layer,
            DEPTH - 1,
            &queries,
            &retained,
            &mut attended,
        );
        let mut adapters = slots[DEPTH - 1].1;
        let mut head = Rows::<Z>::new();
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let (rows, ()) = final_layer.finish(
                device,
                (tile.with(&attended), &mut projecting),
                tile.with(&residual),
                (&mut adapters, &panel),
                (|_| (), |_, ()| ()),
            );
            let rows = norm.forward(device, (), &mut (), &rows);
            head.spill(&mut *device, rows.value(), tile);
        }
        (head, context.1)
    }
}

/// A launch of the catalog's causal model: its scheduled base, then the selected rows' greedy
/// tokens.
impl<'i, 'a, 's, Z: Geometry + Decode + 'static, B, P: Form, L, Env>
    Module<&'i mut launch::Input<'a, Z>, Env, launch::State<'s, Z, L>>
    for ForCausalLM<Z, launch::Over<Z, B, P>, LmHead<Z, Hbm>, P>
where
    launch::Over<Z, B, P>:
        Body<&'i mut launch::Input<'a, Z>, launch::Body<'s, Z, L>, Output = Loops<'a, Z>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        (body, tokens): launch::State<'s, Z, L>,
        input: &'i mut launch::Input<'a, Z>,
    ) {
        let (head, selected) = self.model.run(&mut *device, body, input);
        self.lm_head.read(device, &head, selected, tokens);
    }
}

/// A launch of the catalog's base model: its scheduled body, then the selected rows' hidden values.
impl<'i, 'a, 's, Z: Geometry + Decode + 'static, B, P: Form, L, Env>
    Module<&'i mut launch::Input<'a, Z>, Env, launch::State<'s, Z, L, launch::Values<Z>>>
    for launch::Over<Z, B, P>
where
    Self: Body<&'i mut launch::Input<'a, Z>, launch::Body<'s, Z, L>, Output = Loops<'a, Z>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        (body, rows): launch::State<'s, Z, L, launch::Values<Z>>,
        input: &'i mut launch::Input<'a, Z>,
    ) {
        let (head, selected) = self.run(&mut *device, body, input);
        selected.hidden(device, &head, rows);
    }
}

/// A launch of the catalog's sequence classifier: its scheduled base, then the selected rows'
/// scores.
impl<'i, 'a, 's, Z: Geometry + Decode + 'static, B, P: Form, L, Env>
    Module<&'i mut launch::Input<'a, Z>, Env, launch::State<'s, Z, L, launch::Scores<Z>>>
    for ForSequenceClassification<Z, launch::Over<Z, B, P>, Classifier<Width<Z>>, P>
where
    launch::Over<Z, B, P>:
        Body<&'i mut launch::Input<'a, Z>, launch::Body<'s, Z, L>, Output = Loops<'a, Z>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        (body, scores): launch::State<'s, Z, L, launch::Scores<Z>>,
        input: &'i mut launch::Input<'a, Z>,
    ) {
        let (head, selected) = self.model.run(&mut *device, body, input);
        self.score.read(device, &head, selected, scores);
    }
}

/// Block-scaled FP8 Qwen3-8B's launch runs its catalog model.
impl<'i, 'a, 's, L, Env>
    Module<
        &'i mut launch::Input<'a, qwen3::Size<"8B">>,
        Env,
        launch::State<'s, qwen3::Size<"8B">, L>,
    > for fp8::ForCausalLM
where
    launch::Model<qwen3::Size<"8B">, BlockScaled>: Module<
            &'i mut launch::Input<'a, qwen3::Size<"8B">>,
            Env,
            launch::State<'s, qwen3::Size<"8B">, L>,
            Output = (),
        >,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        state: launch::State<'s, qwen3::Size<"8B">, L>,
        input: &'i mut launch::Input<'a, qwen3::Size<"8B">>,
    ) {
        self.model.forward(device, env, state, input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::decoder::attention::llama;
    use crate::models::decoder::form::{Affine, ChannelScaled};

    /// Every served catalog root implements `Module` for its launch state and readout.
    #[test]
    fn accepts_catalog_roots() {
        fn runs<R, Z: Geometry + Decode, O>()
        where
            for<'i, 'a, 's, 'b> R: Module<
                    &'i mut launch::Input<'a, Z>,
                    (),
                    launch::State<
                        's,
                        Z,
                        launch::Stack<'b, <Z as Geometry>::Layers<launch::Layer>>,
                        O,
                    >,
                >,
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
        type Mistral = llama::Size<"Mistral-7B">;
        runs::<launch::Model<Mistral, Affine>, Mistral, launch::Tokens<Mistral>>();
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
    }
}
