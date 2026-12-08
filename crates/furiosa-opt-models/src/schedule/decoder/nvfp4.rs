//! Llama's NVFP4 catalog tree in the tiled decode schedule.
//!
//! - QKV restoration overlaps the preceding MLP, O weights overlap attention's last history
//!   transfer, and the first MLP operands overlap O.

use super::{Gain, KeyRows, KeyValue, QueryRows, Rotation, prepare, with_cache};
use crate::load::Named;
use crate::models::decoder::attention::{Head, KvHeads, llama::nvfp4::*};
use crate::models::decoder::launch;
use crate::modules::attention::Attention;
use crate::modules::language::Backbone;
use crate::modules::residual::Residual;
use crate::ops::linear::nvfp4::tiled::prefetch::{Issued, Points};
use crate::ops::linear::nvfp4::tiled::{heads, mlp, output, qkv};
use crate::ops::normalization::span::{self, Span, Stage};
use crate::ops::pointwise::add::Add;
use crate::tensor::cache::Blocks;
use crate::tensor::live::{Fill, Live, Spill};
use crate::tensor::parallel::Chip;
use crate::{Module, Op, Sequential, Then};
use furiosa_opt_std::prelude::*;

type Capacity = super::Capacity<Size>;
type Reach = super::Reach<Size>;
type Slots = <Size as crate::specialize::attention::Decode>::Slots;
type FlatQueries = HbmTensor<bf16, Chip, m![Reach, QWidth]>;

struct Projection {
    query: qkv::Weight<Hidden, QWidth>,
    key: qkv::Weight<Hidden, KvWidth>,
    value: qkv::Weight<Hidden, KvWidth>,
}

struct Prefetch<'a, const INVARIANT: bool> {
    norm: &'a Norm,
    qkv: &'a Qkv,
    rows: usize,
}

struct Prefetched<'a, const INVARIANT: bool> {
    qkv: &'a Qkv,
    rows: usize,
    norm: Gain<Size>,
    value: qkv::Weight<Hidden, KvWidth>,
}

impl<'a, const INVARIANT: bool> Points<Device> for Prefetch<'a, INVARIANT> {
    type Next = Prefetched<'a, INVARIANT>;
    type Output = (Gain<Size>, Projection);

    fn at(self, device: &mut Device) -> Self::Next {
        let value = qkv::prepare::<_, _, INVARIANT>(device, &self.qkv.value.0, self.rows);
        let norm = Op::forward(&Stage, device, self.norm);
        Prefetched {
            qkv: self.qkv,
            rows: self.rows,
            norm,
            value,
        }
    }

    fn finish(self, device: &mut Device) -> Self::Output {
        self.at(device).finish(device)
    }
}

impl<const INVARIANT: bool> Points<Device> for Prefetched<'_, INVARIANT> {
    type Next = Issued<(Gain<Size>, Projection)>;
    type Output = (Gain<Size>, Projection);

    fn at(self, device: &mut Device) -> Self::Next {
        // Queue both packed operands at this boundary rather than spanning all down panels.
        let key = qkv::stage(device, &self.qkv.key.0);
        let query = qkv::stage(device, &self.qkv.query.0);
        let key = qkv::prepared::<_, _, INVARIANT>(device, key, self.rows);
        let query = qkv::prepared::<_, _, INVARIANT>(device, query, self.rows);
        Issued((
            self.norm,
            Projection {
                query,
                key,
                value: self.value,
            },
        ))
    }

    fn finish(self, device: &mut Device) -> Self::Output {
        self.at(device).finish(device)
    }
}

fn project<const INVARIANT: bool>(
    device: &mut Device,
    (qkv, gain, prepared): (&Qkv, &Gain<Size>, &Projection),
    (rows, positions): (&Live<span::Owned<Hidden, Span>, Capacity>, &Rotation<Size>),
    (query, retained): (&mut FlatQueries, &mut KeyValue<Size>),
) {
    let normalized = Op::forward(gain, &mut *device, rows);
    heads::project::<Hidden, QWidth, KvWidth, Head, KvHeads, QueryHeads, Reach, Slots, INVARIANT>(
        device,
        (&qkv.query.0, &qkv.key.0, &qkv.value.0),
        (&prepared.query, &prepared.key, &prepared.value),
        normalized.value(),
        positions,
        query,
        &mut retained.0,
        &mut retained.1,
        rows.start(),
        rows.rows(),
    );
}

fn finish_span<const INVARIANT: bool, G: Points<Device>>(
    device: &mut Device,
    (output, norm, mlp): (
        &output::Output<QWidth, Hidden>,
        &Norm,
        &mlp::Mlp<Hidden, Intermediate>,
    ),
    (weight, attended): (&output::Staged<QWidth, Hidden>, &FlatQueries),
    hidden: &mut super::Rows<Size>,
    tile: Live<(), Capacity>,
    guest: G,
) -> (Live<span::Owned<Hidden, Span>, Capacity>, G::Output) {
    let gain = Op::forward(&Stage, &mut *device, norm);
    let entry = mlp::stage(device, &mlp.gate_proj, &mlp.up_proj, &mlp.down_proj);
    let (projected, entry) = output.prepared_window_with_next::<_, _, _, INVARIANT>(
        device,
        Live::<(), Span>::all().subrange(0, tile.rows()),
        attended,
        tile.start(),
        weight,
        entry,
    );
    let residual = tile.with(hidden.fill(&mut *device, tile));
    let residual = Op::forward(&Add, &mut *device, (&residual, &tile.with(projected)));
    let normalized = Op::forward(&gain, &mut *device, &residual);
    let (projected, prefetched) = mlp::forward_prepared::<_, _, _, _, INVARIANT>(
        device,
        &mlp.gate_proj,
        &mlp.up_proj,
        &mlp.down_proj,
        normalized.value(),
        tile.rows(),
        entry,
        guest,
    );
    let output = Op::forward(&Add, &mut *device, (&residual, &tile.with(projected)));
    hidden.spill(&mut *device, output.value(), tile);
    (output, prefetched)
}

impl<'i, 'a, 's, 'b, M: Mode, Env>
    Module<
        &'i mut launch::Input<'a, Size>,
        Env,
        launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
    > for ForCausalLM<M>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        state: launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
        input: &'i mut launch::Input<'a, Size>,
    ) {
        if const { M::INVARIANT } {
            self.execute::<true>(device, state, input);
        } else {
            self.execute::<false>(device, state, input);
        }
    }
}

impl<M: Mode> ForCausalLM<M> {
    fn execute<'i, 'a, 's, 'b, const INVARIANT: bool>(
        &self,
        device: &mut Device,
        state: launch::State<'s, Size, launch::Stack<'b, [launch::Layer; DEPTH]>>,
        input: &'i mut launch::Input<'a, Size>,
    ) {
        let causal = &self.model;
        let (((hidden, (blocks, _)), ()), tokens) = state;
        let range = blocks.tokens.len() / DEPTH;
        let Then(Backbone { embedding, body }, norm) = &causal.model.body;
        let (live, context) = prepare::<Size, _, _>(
            device,
            &causal.model.rotary_emb,
            &embedding.0,
            hidden,
            input,
        );
        let layers = &body.layers.0;
        let spans = live.count::<Span>();
        let mut query = FlatQueries::new();
        let mut retained: KeyValue<Size> = (KeyRows::<Size>::new(), KeyRows::<Size>::new());
        let attend = |device: &mut Device,
                      blocks: &mut Blocks<KvHeads, Head>,
                      index: usize,
                      attention: &Attention<_, _, _, Named<_, _>>,
                      query: &FlatQueries,
                      retained: &KeyValue<Size>| {
            let (output_weight, attended) = with_cache::<Size, _>(
                device,
                &attention.cache,
                (blocks, index * range),
                retained,
                &context,
                live,
                |device, history| {
                    // SAFETY: QWidth equals KvHeads * Groups * Head; contiguous axes split.
                    let queries = unsafe {
                        query
                            .view()
                            .alias::<Chip, m![Reach, KvHeads, Groups, Head]>()
                    };
                    let mut weight = (DmTensor::new(), DmTensor::new());
                    let mut attended = QueryRows::<Size>::new();
                    Module::forward(
                        &attention.attend,
                        device,
                        (),
                        &mut (),
                        (
                            &queries,
                            history,
                            &context.0.read,
                            (&attention.output.0, &mut weight),
                            &mut attended,
                        ),
                    );
                    (weight, attended)
                },
            );
            // SAFETY: collapse the same head and group coordinates back into QWidth.
            let attended = unsafe { attended.reshape::<Chip, m![Reach, QWidth]>() };
            (output_weight, attended)
        };
        let first = layers.layer(0);
        let Sequential(Residual(first_norm, first_attention, _), _) = &first;
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let rows = tile.with(hidden.fill(&mut *device, tile));
            let qkv = &first_attention.0.qkv.projection;
            let (gain, prepared) = Prefetch::<INVARIANT> {
                norm: &first_norm.0,
                qkv,
                rows: tile.rows(),
            }
            .finish(device);
            project::<INVARIANT>(
                device,
                (qkv, &gain, &prepared),
                (&rows, &context.0.positions),
                (&mut query, &mut retained),
            );
        }
        for index in 0..DEPTH - 1 {
            let (layer, next) = (layers.layer(index), layers.layer(index + 1));
            let Sequential(Residual(_, attention, _), Residual(mlp_norm, feedforward, _)) = &layer;
            let (weight, attended) = attend(device, blocks, index, &attention.0, &query, &retained);
            let Sequential(Residual(next_norm, next_attention, _), _) = &next;
            let next_qkv = &next_attention.0.qkv.projection;
            for span in 0..spans {
                let tile = live.tile::<Span>(span);
                let (output, (gain, prepared)) = finish_span::<INVARIANT, _>(
                    device,
                    (&attention.0.output.0, &mlp_norm.0, &feedforward.0),
                    (&weight, &attended),
                    hidden,
                    tile,
                    Prefetch::<INVARIANT> {
                        norm: &next_norm.0,
                        qkv: next_qkv,
                        rows: tile.rows(),
                    },
                );
                project::<INVARIANT>(
                    device,
                    (next_qkv, &gain, &prepared),
                    (&output, &context.0.positions),
                    (&mut query, &mut retained),
                );
            }
        }
        let last = layers.layer(DEPTH - 1);
        let Sequential(Residual(_, attention, _), Residual(mlp_norm, feedforward, _)) = &last;
        let (weight, attended) = attend(device, blocks, DEPTH - 1, &attention.0, &query, &retained);
        for span in 0..spans {
            let tile = live.tile::<Span>(span);
            let _ = finish_span::<INVARIANT, _>(
                device,
                (&attention.0.output.0, &mlp_norm.0, &feedforward.0),
                (&weight, &attended),
                hidden,
                tile,
                (),
            );
        }
        causal
            .lm_head
            .read_normalized(device, hidden, context.1, tokens, &norm.0);
    }
}

/// Exercise the production MLP-to-next-layer prefetch before normalizing and projecting.
#[cfg(test)]
pub(crate) fn inspect_transition(
    device: &mut Device,
    mlp: &mlp::Mlp<Hidden, Intermediate>,
    norm: &Norm,
    qkv: &Qkv,
    input: &span::Owned<Hidden, Span>,
    rows: usize,
) -> (
    qkv::Output<QWidth, Span>,
    qkv::Output<KvWidth, Span>,
    qkv::Output<KvWidth, Span>,
) {
    let (output, (gain, prepared)) = mlp::forward_with_next::<_, _, _, _, false>(
        device,
        &mlp.gate_proj,
        &mlp.up_proj,
        &mlp.down_proj,
        input,
        rows,
        Prefetch::<false> { norm, qkv, rows },
    );
    let live = Live::<(), Span>::all().subrange(0, rows);
    let normalized = Op::forward(&gain, &mut *device, &live.with(output));
    let (mut query, mut key, mut value) = (HbmTensor::new(), HbmTensor::new(), HbmTensor::new());
    qkv::consume::<_, _, _, _, _, false>(
        device,
        (&qkv.query.0, &qkv.key.0, &qkv.value.0),
        (&prepared.query, &prepared.key, &prepared.value),
        normalized.value(),
        rows,
        |device, queries, keys, values, wave| {
            qkv::store_wave(device, &queries, &mut query, wave);
            qkv::store_wave(device, &keys, &mut key, wave);
            qkv::store_wave(device, &values, &mut value, wave);
        },
    );
    (query, key, value)
}
