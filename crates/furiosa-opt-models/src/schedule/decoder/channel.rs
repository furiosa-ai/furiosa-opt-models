//! The channel-scaled Llama front and MLP in the decoder's attention-to-attention schedule.
//! QKV consumes one shared activation operand; native down panels retain the 32-feature tail.

use super::{Decoder, Tokenwise};
use crate::Begin;
use crate::models::decoder::attention::{
    Geometry, Head, KvHeads,
    llama::fp8,
    qwen3::{self, QueryHeads},
};
use crate::models::decoder::form::TokenScaled;
use crate::models::decoder::launch;
use crate::modules::attention::{Attention, Positioned, Projection};
use crate::modules::language::{Backbone, Call, ReadoutInto};
use crate::modules::residual::Residual;
use crate::ops::attention::full::paged::Retained;
use crate::ops::embedding;
use crate::ops::linear::query::{
    self, Tile,
    fp8::channel as qkv,
    group::{Group, TilePair, Tiles},
    launch::Normalized,
};
use crate::ops::normalization::span::{Owned, Span, Stage};
use crate::ops::rotary::{self, group};
use crate::ops::swiglu::spans::fp8::channel as mlp;
use crate::tensor::cache::{self, Blocks};
use crate::tensor::live::Live;
use crate::tensor::live::{Fill, Spill};
use crate::tensor::memory::Hbm;
use crate::{Module, Sequential, Then};
use core::{marker::PhantomData, task::Poll};
use furiosa_opt_std::prelude::*;

type S = fp8::Size;
type Width = super::Width<S>;
type Queries = <S as Geometry>::Queries;
type Intermediate = <S as Geometry>::Intermediate;
type Capacity = super::Capacity<S>;
type Layer = super::Catalog<TokenScaled, S>;
type Rows = super::Rows<S>;
struct Stored {
    queries: super::QueryRows<S>,
    retained: (super::KeyRows<S>, super::KeyRows<S>),
}
struct Places {
    stored: Stored,
    attended: super::Attended<S>,
}
type FinalNorm = super::FinalNorm<S>;
#[derive(Clone, Copy)]
struct Launched<'c, 'a> {
    call: super::Launched<'c, 'a, S>,
    live: Live<(), Capacity>,
}
impl<'c, 'a> core::ops::Deref for Launched<'c, 'a> {
    type Target = super::Launched<'c, 'a, S>;
    fn deref(&self) -> &Self::Target {
        &self.call
    }
}
type Projecting = crate::ops::linear::output::fp8::Landed<Width, Queries, Span, f32, bf16>;
type FullPanel = mlp::FullPanel<Width>;
type RawRow = crate::ops::attention::full::paged::SingleRow<Queries>;
type AttentionReady = (FullPanel, RawRow);
type Output<'p> = super::Output<'p, S, Projecting>;

struct Front {
    gain: <Stage as crate::Op<&'static <S as Geometry>::Norm<Width, crate::tensor::memory::Hbm>>>::Output,
    value: qkv::Prepared<Width, KvHeads, Head>,
    key: qkv::Prepared<Width, KvHeads, Head>,
    query: qkv::Prepared<Width, QueryHeads<S>, Head>,
}
struct Staged {
    product: mlp::Staging<Intermediate, Span>,
    second: FullPanel,
    attended: Live<Owned<Width, Span>, Capacity>,
}

fn front<const SPLIT_QUERY: bool>(device: &mut Device, layer: &Layer) -> Front {
    let Sequential(Residual(norm, attention, _), _) = layer;
    let Projection { query, key, value } = &attention.0.qkv.projection.projection;
    let value = qkv::prepare(device, &value.0.weight);
    let key = qkv::prepare(device, &key.0.weight);
    let query = qkv::prepare_weight::<_, _, _, SPLIT_QUERY>(device, &query.0.weight);
    let gain = crate::Op::forward(&Stage, device, &norm.0);
    Front {
        gain,
        value,
        key,
        query,
    }
}

fn short_decode(call: Launched<'_, '_>) -> bool {
    call.live.rows() <= 8 && call.context.0.read.items().rows() == call.live.rows()
}

/// Rotate Q immediately, spill it between K and V, then rotate and spill K with V.
fn store_period<G: Group>(
    device: &mut Device,
    positions: &rotary::Rotary<Head>,
    coefficients: &rotary::SplitHalf<
        Head,
        group::Coefficients<
            query::Cluster<QueryHeads<S>>,
            query::QuerySlices<G, QueryHeads<S>>,
            rotary::Row<Head>,
        >,
    >,
    stored: &mut Stored,
    start: usize,
    q: query::Queries<G, QueryHeads<S>, Head>,
    project_key: impl FnOnce(&mut Device) -> query::Pairs<G, KvHeads, Head>,
    project_value: impl FnOnce(&mut Device) -> query::Pairs<G, KvHeads, Head>,
) {
    let qr = crate::Op::forward(&group::Stage, device, coefficients);
    let q = crate::Op::forward(positions, device, (&q, &qr));
    let k = project_key(device);
    stored.queries.spill(device, &q, start);
    let v = project_value(device);
    let kr = crate::Op::forward(
        &group::Stage,
        device,
        (coefficients, PhantomData::<KvHeads>),
    );
    let k = crate::Op::forward(positions, device, (&k, &kr));
    stored.retained.spill(device, (&k, &v), start);
}

fn start(
    device: &mut Device,
    call: Launched<'_, '_>,
    layer: &Layer,
    front: Front,
    rows: Live<Owned<Width, Span>, Capacity>,
    (stored, residual): (&mut Stored, &mut Rows),
    projecting: &mut Projecting,
) {
    let Sequential(Residual(_, attention, _), _) = layer;
    let Attention {
        qkv: Positioned { positions, .. },
        output,
        ..
    } = &attention.0;
    let tile = rows.with(());
    let normalized = front.gain.normalize_span(device, &rows, short_decode(call));
    let mut home = Normalized::<Width, Capacity>::new();
    if tile.rows() > 8 && tile.rows() <= 64 {
        query::launch::spill_half_wave(device, &mut home, normalized.value(), tile.start());
    } else {
        home.spill(device, normalized.value(), (tile, tile.rows()));
    }
    let rotation = &call.context.0.positions;
    let last_span = tile.start() + tile.rows() == call.live.rows();
    let single = tile.count::<Tile>() % 2 != 0;
    let pairs = tile.count::<Tile>() / 2;
    if pairs > 0 {
        let staged = qkv::Staged::new(device, &home, tile.start() + tile.rows());
        let first = tile.start() / 256;
        let mut project_pair = |device: &mut Device,
                                pair: usize,
                                current: &qkv::Period<Width, TilePair>,
                                prepared: Option<(_, _)>| {
            let at = tile.tile::<<TilePair as Group>::Period>(pair);
            let coefficients = crate::Op::forward(
                &group::ToDm::<TilePair, QueryHeads<S>>(PhantomData),
                device,
                (rotation, first + pair),
            );
            if !single && pair + 1 == pairs {
                super::rows::store::<S>(device, rows.value(), residual, tile);
            }
            let (operand, row) = match prepared {
                Some((operand, row)) => (operand, Some(row)),
                None => (current.fill(device), None),
            };
            let channels = current.channels(device, &front.query);
            if last_span && !single && pair + 1 == pairs {
                output.forward(device, (), &mut (), &mut *projecting);
            }
            let q: query::Queries<TilePair, QueryHeads<S>, Head> =
                current.project_ready_with_row(device, &front.query, &operand, channels, row);
            store_period::<TilePair>(
                device,
                positions,
                &coefficients,
                stored,
                at.start(),
                q,
                |device| current.project(device, &front.key, &operand),
                |device| current.project(device, &front.value, &operand),
            );
        };
        let current = staged.pair(device, first);
        // A span contains at most two 256-row pairs.
        if pairs == 2 {
            let next = staged.pair(device, first + 1);
            project_pair(device, 0, &current, None);
            let prepared = (next.fill(device), next.token_scale(device));
            project_pair(device, 1, &next, Some(prepared));
        } else {
            project_pair(device, 0, &current, None);
        }
    }
    if single {
        let at = tile.tile::<Tile>(2 * pairs);
        let groups = at.rows().div_ceil(8);
        let input = crate::Op::forward(
            &query::fp8::ToDm::<Tiles<1>>(PhantomData),
            device,
            (&home, (at.start(), Tile::SIZE), groups),
        );
        let coefficients = crate::Op::forward(
            &group::ToDm::<Tiles<1>, QueryHeads<S>>(PhantomData),
            device,
            (rotation, at.start() / Tile::SIZE),
        );
        super::rows::store::<S>(device, rows.value(), residual, tile);
        let period = qkv::Period::quantize(device, &input, groups);
        let operand = period.fill(device);
        let early = last_span && short_decode(call);
        let mut key_channels = DmTensor::new();
        let q: query::Queries<Tiles<1>, QueryHeads<S>, Head> =
            period.project_with_prefetch(device, &front.query, &operand, |device| {
                if last_span {
                    if early {
                        key_channels = period.channels(device, &front.key);
                    }
                    output.forward(device, (), &mut (), &mut *projecting);
                }
            });
        store_period::<Tiles<1>>(
            device,
            positions,
            &coefficients,
            stored,
            at.start(),
            q,
            |device| {
                if !early {
                    key_channels = period.channels(device, &front.key);
                }
                period.project_ready(device, &front.key, &operand, key_channels)
            },
            |device| period.project(device, &front.value, &operand),
        );
    }
}

/// A tile through `layer` from its attention to its MLP's second step, given a tile of its
/// attention output, the `attended` rows and the `landed` output projection, and `input` of its
/// input rows: the output projection, the attention residual and the MLP's first step on its norm.
fn end(
    device: &mut Device,
    call: Launched<'_, '_>,
    layer: &Layer,
    (attended, landed): Output<'_>,
    residual: &Rows,
    resident: &RawRow,
) -> Staged {
    let Sequential(Residual(_, attention, sum), Residual(norm, mlp, _)) = layer;
    let Attention { output, .. } = &attention.0;
    let (gate_up, down) = mlp.0.parts();
    let tile = attended.with(());
    let gain = crate::Op::forward(&Stage, &mut *device, &norm.0);
    let decode = call.context.0.read.items().rows() == call.live.rows();
    let (input, ahead, projected) = if decode {
        output.0.decode_span(
            device,
            landed,
            &attended.value().0,
            tile,
            resident,
            call.live.rows() == 1 && call.context.0.read.single_wide(),
            |device| tile.with(super::rows::load::<S>(device, residual, tile)),
            |device| gate_up.forward(device, (), &mut (), Begin(())),
        )
    } else {
        let input = output
            .0
            .begin_span(device, landed, &attended.value().0, tile, |device| {
                tile.with(super::rows::load::<S>(device, residual, tile))
            });
        let mut step = |device: &mut Device| {
            output.forward(
                device,
                (),
                &mut (),
                (&mut *landed, &attended.value().0, tile),
            )
        };
        let ahead = gate_up.forward(&mut *device, (), &mut (), Begin(()));
        let _ = step(&mut *device);
        let projected = match step(&mut *device) {
            Poll::Ready(rows) => rows,
            Poll::Pending => Owned::new(),
        };
        (input, ahead, projected)
    };
    let projected = tile.with(projected);
    let attended = sum.forward(&mut *device, (), &mut (), (&input, &projected));
    let normalized = gain.normalize_span(device, &attended, short_decode(call));
    let rows = tile.with(normalized.value());
    let (projected, second) = mlp::gate_up(device, gate_up, ahead, rows, |device| {
        mlp::down::<_, _, 64>(device, down, 1)
    });
    // Pure item launches retain product scales in DM at any span size. The MLP also
    // retains them for spans of at most 256 rows, including prompt and mixed launches.
    let staged = down.forward(
        &mut *device,
        (),
        &mut (),
        Begin((tile.with(projected), decode)),
    );
    Staged {
        product: staged,
        second,
        attended,
    }
}

/// A `staged` tile through the second step of `layer`'s MLP, the down projection, and the MLP
/// residual; the rows.
fn update<F>(
    device: &mut Device,
    layer: &Layer,
    staged: Staged,
    first: &FullPanel,
    front: (
        impl FnOnce(&mut Device) -> F,
        impl FnOnce(&mut Device, &mut F),
    ),
) -> (Live<Owned<Width, Span>, Capacity>, F) {
    let Sequential(_, Residual(_, mlp, sum)) = layer;
    let (_, down) = mlp.0.parts();
    let Staged {
        product,
        second,
        attended,
    } = staged;
    let tile = attended.with(());
    let (fed, front) = mlp::project_down(device, down, (tile.with(product), first, second), front);
    (
        sum.forward(device, (), &mut (), (&attended, &tile.with(fed))),
        front,
    )
}

/// A tile of the embedded rows through the first layer up to its attention's store; the tile's
/// rows, the first layer's input.
impl<'l, 'c, 'a, 's>
    Module<Live<(), Capacity>, Launched<'c, 'a>, (&'s mut Stored, &'s mut Rows, &'s mut Projecting)>
    for Tokenwise<&'l Rows, &'l Layer>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        call: Launched<'c, 'a>,
        (stored, residual, projecting): (&'s mut Stored, &'s mut Rows, &'s mut Projecting),
        tile: Live<(), Capacity>,
    ) -> Self::Output {
        let Self(embedded, layer) = *self;
        let front = front::<false>(device, layer);
        let rows = tile.with(embedded.fill(&mut *device, tile));
        start(
            device,
            call,
            layer,
            front,
            rows,
            (stored, residual),
            projecting,
        )
    }
}

/// A tile through a layer from its attention and the next layer up to its attention's store; the
/// next layer's input rows. The next layer's front lands while this one's MLP projects.
impl<'l, 'c, 'a, 'p, 's>
    Module<(Output<'p>, &'s mut Rows), Launched<'c, 'a>, (&'s mut Stored, &'s AttentionReady)>
    for Tokenwise<&'l Layer, &'l Layer>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        call: Launched<'c, 'a>,
        (stored, first): (&'s mut Stored, &'s AttentionReady),
        (attended, input): (Output<'p>, &'s mut Rows),
    ) -> Self::Output {
        let Self(layer, next) = *self;
        let (attended, projecting) = attended;
        let staged = end(
            device,
            call,
            layer,
            (attended, &mut *projecting),
            input,
            &first.1,
        );
        let Sequential(Residual(_, attention, _), _) = next;
        let query = &attention.0.qkv.projection.projection.query.0.weight;
        let (rows, front) = update(
            device,
            layer,
            staged,
            &first.0,
            (
                |device| front::<true>(device, next),
                |device, front| qkv::finish_query(device, query, &mut front.query),
            ),
        );
        start(device, call, next, front, rows, (stored, input), projecting)
    }
}

/// A tile through the last layer from its attention and the final norm; the head's rows.
impl<'l, 'c, 'a, 'p, 's> Module<(Output<'p>, &'s Rows), Launched<'c, 'a>, &'s AttentionReady>
    for Tokenwise<&'l Layer, &'l FinalNorm>
{
    type Output = Live<Owned<Width, Span>, Capacity>;

    fn forward(
        &self,
        device: &mut Device,
        call: Launched<'c, 'a>,
        first: &'s AttentionReady,
        (attended, input): (Output<'p>, &'s Rows),
    ) -> Self::Output {
        let Self(layer, norm) = *self;
        let staged = end(device, call, layer, attended, input, &first.1);
        let (rows, ()) = update(device, layer, staged, &first.0, (|_| (), |_, _| ()));
        norm.forward(device, (), &mut (), &rows)
    }
}

/// A launch's rows through the catalog tree's leaves in the family's order: embedded, the first
/// layer's stores over every tile, then each layer attended and, tile by tile, its work up to the
/// next layer's store or the head, from whose rows the selected rows' outputs are read. Generic in
/// its env and output so only the launches and readout paths that use it compile it.
impl<'m, 'i, 'a, 's, 'b, Env, O: DeviceSend>
    Module<
        &'i mut launch::Input<'a, S>,
        Env,
        launch::State<'s, S, launch::Stack<'b, [launch::Layer; fp8::DEPTH]>, O>,
    > for Decoder<&'m launch::Model<S, TokenScaled>>
where
    qwen3::LmHead<S, Hbm>: ReadoutInto<Width, <S as Geometry>::Vocabulary, Capacity, O, ()>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: launch::State<'s, S, launch::Stack<'b, [launch::Layer; fp8::DEPTH]>, O>,
        input: &'i mut launch::Input<'a, S>,
    ) {
        const LAYERS: usize = <S as Geometry>::LAYERS;
        let causal = self.0;
        let live = Live::<(), Capacity>::read(&input.count);
        let context =
            crate::Op::forward(&causal.model.rotary_emb, device, (live, &mut input.cache));
        let call = Launched {
            call: Call {
                context: &context,
                tokens: &input.tokens,
            },
            live,
        };
        let (((embedded, (blocks, _)), ()), output) = state;
        let range = blocks.tokens.len() / LAYERS;
        let Then(Backbone { embedding, body }, norm) = &causal.model.body;
        let launch = embedding::Launch {
            ids: call.tokens,
            count: live,
            output: &mut *embedded,
        };
        crate::Op::forward(&embedding.0, &mut *device, launch);
        let layers = &body.layers.0;
        // A layer's attention once every tile stored its rows: the rows attended as items written
        // to the cache before, the deferred rows after.
        let attend = |device: &mut Device,
                      layer: &Layer,
                      mut pool: cache::Layer<&mut Blocks<KvHeads, Head>>,
                      places: &mut Places| {
            let Sequential(Residual(_, attention, _), Residual(_, mlp, _)) = layer;
            let (_, down) = mlp.0.parts();
            let Attention {
                cache: stage,
                attend,
                ..
            } = &attention.0;
            let context = &call.context.0;
            let operands = (&context.write, &context.read);
            let deferred = stage.forward(
                &mut *device,
                (),
                &mut pool,
                (&places.stored.retained, operands, live),
            );
            let history = Retained {
                pool: pool.read(),
                key: &places.stored.retained.0,
                value: &places.stored.retained.1,
                read: &stage.read,
            };
            let rows = (&places.stored.queries, &history, &context.read);
            let mut panel = FullPanel::new();
            let boundary = (down, &mut panel);
            let rows = (rows.0, rows.1, rows.2, boundary, &mut places.attended.0);
            let output = if live.rows() == 1 && context.read.single_wide() {
                context.read.capture::<Queries, _, _, _, _, _>(
                    device,
                    (),
                    attend,
                    rows.0,
                    rows.1,
                    rows.3,
                    rows.4,
                )
            } else {
                attend.forward(&mut *device, (), &mut (), rows);
                RawRow::new()
            };
            let rows = (deferred, &places.stored.retained, &context.write);
            stage.forward(&mut *device, (), &mut pool, rows);
            (panel, output)
        };
        let Sequential(Residual(_, attention, _), _) = layers.layer(0);
        let empty = crate::ops::linear::output::fp8::channel::Stored::<Width, Queries>::empty();
        let mut projecting = attention
            .0
            .output
            .forward(device, (), &mut (), Begin(empty));
        run(
            device,
            live,
            LAYERS,
            &mut projecting,
            (
                |device, tile, stored, residual, projecting| {
                    let first = layers.layer(0);
                    Tokenwise(&*embedded, &first).forward(
                        device,
                        call,
                        (stored, residual, projecting),
                        tile,
                    )
                },
                |device, index, places| {
                    let layer = layers.layer(index);
                    attend(
                        device,
                        &layer,
                        cache::Layer {
                            blocks: &mut **blocks,
                            entry: (index) * range,
                        },
                        places,
                    )
                },
                |device, index, (attended, panel), input, stored, projecting| {
                    let (layer, next) = (layers.layer(index), layers.layer(index + 1));
                    Tokenwise(&layer, &next).forward(
                        device,
                        call,
                        (stored, &*panel),
                        ((attended, projecting), input),
                    )
                },
                |device, (attended, panel), input, projecting| {
                    let last = layers.layer(LAYERS - 1);
                    Tokenwise(&last, norm).forward(
                        device,
                        call,
                        &*panel,
                        ((attended, projecting), input),
                    )
                },
                |device, head| {
                    causal
                        .lm_head
                        .read_into(device, head, call.context.1, output, ())
                },
            ),
        );
    }
}

/// Native channel-scaled FP8 Llama 3.1's launch runs its catalog model by the decoder family's loops.
impl<'i, 'a, 's, 'b, Env, O: DeviceSend>
    Module<
        &'i mut launch::Input<'a, S>,
        Env,
        launch::State<'s, S, launch::Stack<'b, [launch::Layer; fp8::DEPTH]>, O>,
    > for fp8::ForCausalLM
where
    qwen3::LmHead<S, Hbm>: ReadoutInto<Width, <S as Geometry>::Vocabulary, Capacity, O, ()>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        state: launch::State<'s, S, launch::Stack<'b, [launch::Layer; fp8::DEPTH]>, O>,
        input: &'i mut launch::Input<'a, S>,
    ) {
        Decoder(&self.model).forward(device, env, state, input)
    }
}

fn run<P, A>(
    device: &mut Device,
    live: Live<(), Capacity>,
    layers: usize,
    ahead: &mut A,
    (mut first, mut attend, mut step, mut last, read): (
        impl FnMut(&mut Device, Live<(), Capacity>, &mut Stored, &mut Rows, &mut A),
        impl FnMut(&mut Device, usize, &mut Places) -> P,
        impl FnMut(&mut Device, usize, super::Output<'_, S, P>, &mut Rows, &mut Stored, &mut A),
        impl FnMut(&mut Device, super::Output<'_, S, P>, &Rows, &mut A) -> super::RowTile<S>,
        impl FnOnce(&mut Device, &Rows),
    ),
) {
    let spans = live.count::<Span>();
    let mut places = Places {
        stored: Stored {
            queries: HbmTensor::new(),
            retained: (HbmTensor::new(), HbmTensor::new()),
        },
        attended: super::Attended(HbmTensor::new()),
    };
    let mut input = Rows::new();
    for span in 0..spans {
        let tile = live.tile::<Span>(span);
        first(device, tile, &mut places.stored, &mut input, ahead);
    }
    for index in 0..layers - 1 {
        let mut projecting = attend(device, index, &mut places);
        // Attention has consumed the stored Q/K/V. Each span reads its residual before
        // overwriting the same rows for the next layer.
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let output = (tile.with(&places.attended), &mut projecting);
            step(device, index, output, &mut input, &mut places.stored, ahead);
        }
    }
    let mut projecting = attend(device, layers - 1, &mut places);
    let mut head = Rows::new();
    for span in 0..spans {
        let tile = live.tile::<Span>(span);
        let output = (tile.with(&places.attended), &mut projecting);
        let rows = last(device, output, &input, ahead);
        head.spill(device, rows.value(), tile);
    }
    read(device, &head);
}
