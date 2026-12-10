//! The channel-scaled Llama front and MLP in the decoder's attention-to-attention schedule.
//!
//! - QKV consumes one shared activation operand; native down panels retain the 32-feature tail.

use super::{Context, Gain, KeyRows, KeyValue, QueryRows, prepare, store_period, with_cache};
use crate::Begin;
use crate::models::decoder::attention::{Geometry, Head, KvHeads, llama::fp8, qwen3::QueryHeads};
use crate::models::decoder::form::TokenScaled;
use crate::models::decoder::launch;
use crate::modules::attention::{Attention, Positioned, Projection};
use crate::modules::language::Backbone;
use crate::modules::residual::Residual;
use crate::ops::linear::query::{
    self, Tile,
    fp8::channel as qkv,
    group::{Group, TilePair, Tiles},
    launch::Normalized,
};
use crate::ops::normalization::span::{Owned, Span, Stage};
use crate::ops::rotary::group;
use crate::ops::swiglu::spans::fp8::channel as mlp;
use crate::tensor::cache::Blocks;
use crate::tensor::live::{Fill, Live, Spill};
use crate::{Module, Sequential, Then};
use core::{marker::PhantomData, task::Poll};
use furiosa_opt_std::prelude::*;

type Size = fp8::Size;
type Width = super::Width<Size>;
type Queries = <Size as Geometry>::Queries;
type Capacity = super::Capacity<Size>;
type Layer = super::Catalog<TokenScaled, Size>;
type Rows = super::Rows<Size>;
type Projecting = crate::ops::linear::output::fp8::Landed<Width, Queries, Span, f32, bf16>;
type FullPanel = mlp::FullPanel<Width>;
type RawRow = crate::ops::attention::full::paged::SingleRow<Queries>;
type AttentionReady = (FullPanel, RawRow);

struct Front {
    gain: Gain<Size>,
    value: qkv::Prepared<Width, KvHeads, Head>,
    key: qkv::Prepared<Width, KvHeads, Head>,
    query: qkv::Prepared<Width, QueryHeads<Size>, Head>,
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

fn short_decode(context: &Context<'_, Size>, live: Live<(), Capacity>) -> bool {
    live.rows() <= 8 && context.0.read.items().rows() == live.rows()
}

fn start(
    device: &mut Device,
    (context, live): (&Context<'_, Size>, Live<(), Capacity>),
    layer: &Layer,
    front: Front,
    rows: Live<Owned<Width, Span>, Capacity>,
    (queries, retained, residual, projecting): (
        &mut QueryRows<Size>,
        &mut KeyValue<Size>,
        &mut Rows,
        &mut Projecting,
    ),
) {
    let Sequential(Residual(_, attention, _), _) = layer;
    let Attention {
        qkv: Positioned { positions, .. },
        output,
        ..
    } = &attention.0;
    let tile = rows.with(());
    let normalized = front
        .gain
        .normalize_span(device, &rows, short_decode(context, live));
    let mut home = Normalized::<Width, Capacity>::new();
    if tile.rows() > 8 && tile.rows() <= 64 {
        query::launch::spill_half_wave(device, &mut home, normalized.value(), tile.start());
    } else {
        home.spill(device, normalized.value(), (tile, tile.rows()));
    }
    let rotation = &context.0.positions;
    let last_span = tile.start() + tile.rows() == live.rows();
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
                &group::ToDm::<TilePair, QueryHeads<Size>>(PhantomData),
                device,
                (rotation, first + pair),
            );
            if !single && pair + 1 == pairs {
                super::rows::store::<Size>(device, rows.value(), residual, tile);
            }
            let (operand, row) = match prepared {
                Some((operand, row)) => (operand, Some(row)),
                None => (current.fill(device), None),
            };
            let channels = current.channels(device, &front.query);
            if last_span && !single && pair + 1 == pairs {
                output.forward(device, (), &mut (), &mut *projecting);
            }
            let projected: query::Queries<TilePair, QueryHeads<Size>, Head> =
                current.project_ready_with_row(device, &front.query, &operand, channels, row);
            store_period::<Size, TilePair, _, _>(
                device,
                (positions, &coefficients),
                (queries, retained, &mut ()),
                at.start(),
                projected,
                (
                    |device, _| current.project(device, &front.key, &operand),
                    |device, _| current.project(device, &front.value, &operand),
                    |_, keys| keys,
                ),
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
            &group::ToDm::<Tiles<1>, QueryHeads<Size>>(PhantomData),
            device,
            (rotation, at.start() / Tile::SIZE),
        );
        super::rows::store::<Size>(device, rows.value(), residual, tile);
        let period = qkv::Period::quantize(device, &input, groups);
        let operand = period.fill(device);
        let early = last_span && short_decode(context, live);
        let mut key_channels = DmTensor::new();
        let projected: query::Queries<Tiles<1>, QueryHeads<Size>, Head> = period
            .project_with_prefetch(device, &front.query, &operand, |device| {
                if last_span {
                    if early {
                        key_channels = period.channels(device, &front.key);
                    }
                    output.forward(device, (), &mut (), &mut *projecting);
                }
            });
        store_period::<Size, Tiles<1>, _, _>(
            device,
            (positions, &coefficients),
            (queries, retained, &mut ()),
            at.start(),
            projected,
            (
                |device, _| {
                    if !early {
                        key_channels = period.channels(device, &front.key);
                    }
                    period.project_ready(device, &front.key, &operand, key_channels)
                },
                |device, _| period.project(device, &front.value, &operand),
                |_, keys| keys,
            ),
        );
    }
}

fn finish<F>(
    device: &mut Device,
    (context, live): (&Context<'_, Size>, Live<(), Capacity>),
    layer: &Layer,
    (attended, landed): (Live<&QueryRows<Size>, Capacity>, &mut Projecting),
    (residual, (first, resident)): (&Rows, &AttentionReady),
    front: (
        impl FnOnce(&mut Device) -> F,
        impl FnOnce(&mut Device, &mut F),
    ),
) -> (Live<Owned<Width, Span>, Capacity>, F) {
    let Sequential(Residual(_, attention, attention_sum), Residual(norm, mlp, mlp_sum)) = layer;
    let Attention { output, .. } = &attention.0;
    let (gate_up, down) = mlp.0.parts();
    let tile = attended.with(());
    let gain = crate::Op::forward(&Stage, &mut *device, &norm.0);
    let decode = context.0.read.items().rows() == live.rows();
    let (input, ahead, projected) = if decode {
        output.0.decode_span(
            device,
            landed,
            *attended.value(),
            tile,
            resident,
            live.rows() == 1 && context.0.read.single_wide(),
            |device| tile.with(super::rows::load::<Size>(device, residual, tile)),
            |device| gate_up.forward(device, (), &mut (), Begin(())),
        )
    } else {
        let input = output
            .0
            .begin_span(device, landed, *attended.value(), tile, |device| {
                tile.with(super::rows::load::<Size>(device, residual, tile))
            });
        let mut step = |device: &mut Device| {
            output.forward(device, (), &mut (), (&mut *landed, *attended.value(), tile))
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
    let attended = attention_sum.forward(&mut *device, (), &mut (), (&input, &projected));
    let normalized = gain.normalize_span(device, &attended, short_decode(context, live));
    let rows = tile.with(normalized.value());
    let (projected, second) = mlp::gate_up(device, gate_up, ahead, rows, |device| {
        mlp::down::<_, _, 64>(device, down, 1)
    });
    // Pure item launches retain product scales in DM; prompt and mixed retain up to 256 rows.
    let staged = down.forward(
        &mut *device,
        (),
        &mut (),
        Begin((tile.with(projected), decode)),
    );
    let (fed, front) = mlp::project_down(device, down, (tile.with(staged), first, second), front);
    (
        mlp_sum.forward(device, (), &mut (), (&attended, &tile.with(fed))),
        front,
    )
}

impl<'i, 'a, 's, 'b, Env>
    Module<
        &'i mut launch::Input<'a, Size>,
        Env,
        launch::State<'s, Size, launch::Stack<'b, [launch::Layer; fp8::DEPTH]>>,
    > for fp8::ForCausalLM
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: launch::State<'s, Size, launch::Stack<'b, [launch::Layer; fp8::DEPTH]>>,
        input: &'i mut launch::Input<'a, Size>,
    ) {
        const LAYERS: usize = <Size as Geometry>::LAYERS;
        let causal = &self.model;
        let (((embedded, (blocks, _)), ()), tokens) = state;
        let range = blocks.tokens.len() / LAYERS;
        let Then(Backbone { embedding, body }, norm) = &causal.model.body;
        let (live, context) = prepare::<Size, _, _>(
            device,
            &causal.model.rotary_emb,
            &embedding.0,
            embedded,
            input,
        );
        let layers = &body.layers.0;
        let spans = live.count::<Span>();
        let mut queries = QueryRows::<Size>::new();
        let mut retained: KeyValue<Size> = (KeyRows::<Size>::new(), KeyRows::<Size>::new());
        let mut attended = QueryRows::<Size>::new();
        let mut residual = Rows::new();
        let attend = |device: &mut Device,
                      blocks: &mut Blocks<KvHeads, Head>,
                      layer: &Layer,
                      index: usize,
                      queries: &QueryRows<Size>,
                      retained: &KeyValue<Size>,
                      attended: &mut QueryRows<Size>| {
            let Sequential(Residual(_, attention, _), Residual(_, mlp, _)) = layer;
            let (_, down) = mlp.0.parts();
            let Attention {
                cache: stage,
                attend,
                ..
            } = &attention.0;
            with_cache::<Size, _>(
                device,
                stage,
                (blocks, index * range),
                retained,
                &context,
                live,
                |device, history| {
                    let mut panel = FullPanel::new();
                    let boundary = (down, &mut panel);
                    let output = if live.rows() == 1 && context.0.read.single_wide() {
                        context.0.read.capture::<Queries, _, _, _, _, _>(
                            device,
                            (),
                            attend,
                            queries,
                            history,
                            boundary,
                            attended,
                        )
                    } else {
                        attend.forward(
                            &mut *device,
                            (),
                            &mut (),
                            (queries, history, &context.0.read, boundary, attended),
                        );
                        RawRow::new()
                    };
                    (panel, output)
                },
            )
        };
        let first = layers.layer(0);
        let Sequential(Residual(_, first_attention, _), _) = &first;
        let mut projecting = first_attention.0.output.forward(
            device,
            (),
            &mut (),
            Begin(crate::ops::linear::output::fp8::channel::Stored::<
                Width,
                Queries,
            >::empty()),
        );
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let front = front::<false>(device, &first);
            let rows = tile.with(embedded.fill(&mut *device, tile));
            start(
                device,
                (&context, live),
                &first,
                front,
                rows,
                (&mut queries, &mut retained, &mut residual, &mut projecting),
            );
        }
        for index in 0..LAYERS - 1 {
            let (layer, next) = (layers.layer(index), layers.layer(index + 1));
            let ready = attend(
                device,
                blocks,
                &layer,
                index,
                &queries,
                &retained,
                &mut attended,
            );
            let Sequential(Residual(_, next_attention, _), _) = &next;
            let query = &next_attention.0.qkv.projection.projection.query.0.weight;
            for span in 0..spans {
                let tile = live.tile::<Span>(span);
                let (rows, front) = finish(
                    device,
                    (&context, live),
                    &layer,
                    (tile.with(&attended), &mut projecting),
                    (&residual, &ready),
                    (
                        |device| front::<true>(device, &next),
                        |device, front| qkv::finish_query(device, query, &mut front.query),
                    ),
                );
                start(
                    device,
                    (&context, live),
                    &next,
                    front,
                    rows,
                    (&mut queries, &mut retained, &mut residual, &mut projecting),
                );
            }
        }
        let last = layers.layer(LAYERS - 1);
        let ready = attend(
            device,
            blocks,
            &last,
            LAYERS - 1,
            &queries,
            &retained,
            &mut attended,
        );
        let mut head = Rows::new();
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let (rows, ()) = finish(
                device,
                (&context, live),
                &last,
                (tile.with(&attended), &mut projecting),
                (&residual, &ready),
                (|_| (), |_, _| ()),
            );
            let rows = norm.forward(device, (), &mut (), &rows);
            head.spill(device, rows.value(), tile);
        }
        causal
            .lm_head
            .read_gathered(device, &head, context.1, tokens);
    }
}
