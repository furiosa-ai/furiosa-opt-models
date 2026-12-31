//! Muse Glimmer's schedule: every weight streams once for all the rows of a launch.
//!
//! - The residual rows and each branch stay in the feature slices of DM; rows that a projection or
//!   attention reads in other slices pass through HBM, as a copy between slices costs more.
//! - The queries, keys, values and the gate multiply one quantization of their rows, and so do the
//!   two factors of the feed-forward, whose product stays in the slices that projected it.
//! - Weights land while the work before them runs: the output projection's under the head norms, the
//!   feed-forward's first slabs under the first attention window and the norm after the branch, and
//!   the next layer's heads under the end of the feed-forward, inside a period of layers.
//! - Sixteen rows attend in a pass. Every live row's key and value is stored before any row attends,
//!   so the rows of one prompt read each other.

use super::{
    ActivatedGate, Batch, Caches, FULL, ForCausalLM, GatedAttention, Head, Hidden, Intermediate,
    KvHeads, KvWidth, Layer, Layers, Linear, NormalizedEmbedding, Operands, PERIOD, Queries,
    SLIDING, Scalar, ScaledQueryNorm, Tokens,
};
use crate::functional::activation::swiglu;
use crate::functional::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::functional::attention::gqa::tile::{self, History};
use crate::functional::attention::scaled_dot_product_attention;
use crate::functional::linear::fp8::rows::{self as projection, Landed, Projected, Quantized};
use crate::functional::linear::linear;
use crate::functional::normalization::{self, Centered, rms_norm};
use crate::functional::rotary::{Rotation, rotate};
use crate::models::decoder::Input;
use crate::models::decoder::rows::{Reads, Together};
use crate::modules::attention::Projection;
use crate::modules::indexing::{ByteOffset, Gather, Scatter, Store};
use crate::modules::language::{Backbone, Normalized, Readout};
use crate::modules::normalization::RmsNorm;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::reduce::Along;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Map, Reduce, Transport, ZipWith, contramap, map, reduce, zip_with};
use crate::tensor::Chip;
use crate::tensor::cache::{Blocks, KeyValue};
use crate::tensor::layout::{Eight, Sixteen as Pass};
use crate::tensor::live::Live;
use crate::tensor::scalar::F32;
use crate::{Module, Scheduled};
use furiosa_opt_std::prelude::*;

/// A launch's rows of `Width` features in DM, a slice a part of the features.
type Spread<Width> = normalization::Spread<Width, Batch>;

/// A launch's rows of `Width` features.
type Rows<Width> = HbmTensor<bf16, Chip, m![Batch, Width]>;

type Groups = QueryGroups<16>;
type Width = QueryWidth<4096>;

/// Eight rows of one head a slice.
type HeadCluster = m![Batch / 32];
type HeadSlices<Count> = m![Batch % 32 / 8, Count # 64];
type Heads<Count> = DmTensor<bf16, Chip, HeadCluster, HeadSlices<Count>, m![Batch % 8, 1, Head]>;

/// Each layer's norm of the rows of a branch.
type BranchNorm = RmsNorm<Hidden, Scalar, Chip, Centered<HbmTensor<bf16, Chip, m![Hidden]>>>;

impl<'i, 'c> Module<(&'i Input<Operands, Batch>, Caches<'c>)> for Scheduled<ForCausalLM> {
    type Output = Tokens;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (sliding, full)): (&'i Input<Operands, Batch>, Caches<'c>),
    ) -> Tokens {
        const RUN: usize = PERIOD - 1;
        const { assert!(SLIDING == RUN * FULL) };
        let Operands {
            rows,
            longest: [own, global],
        } = &input.attention;
        let live = Live::<(), Batch>::read(&input.live);
        let ForCausalLM(Readout(
            Normalized {
                body:
                    Backbone {
                        embed_tokens: NormalizedEmbedding(Together(table), first),
                        layers,
                    },
                norm: last,
            },
            Together(head),
        )) = &self.0;
        let Layers {
            sliding: sliding_layers,
            full: full_layers,
        } = layers;
        let own = (&rows.sliding, history(&rows.sliding, own));
        let global = (&rows.full, history(&rows.full, global));

        let offsets = ByteOffset::<bf16, m![Hidden], m![Batch]>::default()
            .forward(&mut *device, &input.tokens);
        let embedded = Gather.forward(&mut *device, (&table.weight.tensor, &offsets));
        let embedded = spread(device, live, &embedded);
        let RmsNorm {
            weight, epsilon, ..
        } = first;
        let mut hidden = rms_norm(&mut *device, (&embedded, weight, epsilon));
        for period in 0..FULL {
            let first = period * RUN;
            let mut heads = land_heads(device, &sliding_layers[first]);
            #[unroll]
            for offset in 0..RUN {
                let (this, cache) = (
                    &sliding_layers[first + offset],
                    &mut sliding[first + offset],
                );
                let turns = Some(&rows.rotation);
                let (rows, branch) = layer(device, live, (this, heads), hidden, turns, &own, cache);
                heads = if offset + 1 < RUN {
                    land_heads(device, &sliding_layers[first + offset + 1])
                } else {
                    land_heads(device, &full_layers[period])
                };
                hidden = close(device, live, this, rows, &branch);
            }
            let (this, cache) = (&full_layers[period], &mut full[period]);
            let (rows, branch) = layer(device, live, (this, heads), hidden, None, &global, cache);
            hidden = close(device, live, this, rows, &branch);
        }
        let normed = last.forward(&mut *device, &hidden);
        let tokens = head.stage(&mut *device).forward(&mut *device, &normed);
        Store.forward(device, &tokens)
    }
}

/// The weights that multiply a layer's first rows, as they land.
struct HeadWeights {
    keys: Landed<Hidden, KvWidth>,
    values: Landed<Hidden, KvWidth>,
    queries: Landed<Hidden, Width>,
    gate: Landed<Hidden, Width>,
}

/// What the passes of a group's layers read of their caches.
fn history<'i, Windows: AxisName>(
    reads: &'i Reads<Windows, Batch>,
    longest: &'i HbmTensor<i32, Chip, m![Batch / Pass]>,
) -> History<'i, Batch, Pass, Windows> {
    History {
        blocks: &reads.blocks,
        lengths: &reads.lengths,
        bias: &reads.bias,
        longest,
    }
}

#[inline]
fn land_heads<Position>(device: &mut Device, layer: &Layer<Position>) -> HeadWeights {
    let GatedAttention {
        attention,
        gate_proj: gate,
        ..
    } = &layer.self_attn;
    let Projection {
        q_proj: query,
        k_proj: key,
        v_proj: value,
    } = &attention.qkv.projection.projection;
    HeadWeights {
        keys: Landed::of(device, &key.projection.0),
        values: Landed::of(device, &value.projection.0),
        queries: Landed::of(device, &query.projection.0),
        gate: Landed::of(device, &gate.0.0),
    }
}

/// A layer up to its last projection, whose heads turn by `rotation` where it has one: the rows
/// after the attention's branch, and the feed-forward's branch that [`close`] adds to them.
#[inline]
fn layer<Position, Windows: AxisName>(
    device: &mut Device,
    live: Live<(), Batch>,
    (layer, heads): (&Layer<Position>, HeadWeights),
    hidden: Spread<Hidden>,
    rotation: Option<&Rotation<Head, Chip, Batch>>,
    (reads, history): &(&Reads<Windows, Batch>, History<'_, Batch, Pass, Windows>),
    cache: &mut Blocks<KvHeads, Head>,
) -> (Spread<Hidden>, Projected<Intermediate, Hidden, Batch>) {
    let GatedAttention {
        attention,
        gate_proj: ActivatedGate(gate, _),
        o_proj: output,
        ..
    } = &layer.self_attn;
    let qkv = &attention.qkv.projection;
    let Projection {
        q_proj: query,
        k_proj: key,
        v_proj: value,
    } = &qkv.projection;

    let rows = normed(device, live, &layer.input_layernorm, &hidden);
    let rows = Quantized::new(&mut *device, live, &rows);
    let keys = through(device, live, (&key.projection, heads.keys), &rows);
    let values = through(device, live, (&value.projection, heads.values), &rows);
    let queries = through(device, live, (&query.projection, heads.queries), &rows);
    let gate = through(device, live, (gate, heads.gate), &rows);
    let landed = Landed::of(device, &output.0);

    let keys = whole::<KvHeads, KvWidth>(device, &keys);
    let keys = normalize(device, &keys, &qkv.k_norm.epsilon, None);
    let queries = whole::<Queries, Width>(device, &queries);
    let ScaledQueryNorm(norm, scale) = &qkv.q_norm;
    let queries = normalize(device, &queries, &norm.epsilon, Some(&scale.0));
    let (queries, keys) = match rotation {
        Some(rotation) => (
            rotate(device, (&queries, rotation)),
            rotate(device, (&keys, rotation)),
        ),
        None => (queries, keys),
    };
    write(device, live, cache, &reads.slots, &keys, &values);
    let queries = stored(device, &queries);

    let mut gated: Rows<Width> = HbmTensor::new();
    let factors = (&layer.mlp.gate_proj.0, &layer.mlp.up_proj.0);
    let first = history.land(device, 0, &queries, cache);
    let slabs = (Landed::of(device, factors.0), Landed::of(device, factors.1));
    let mut attend = |device: &mut Device, pass: usize, landed| {
        let attended = scaled_dot_product_attention(
            device,
            (
                pass,
                landed,
                &*cache,
                history,
                F32::<{ geometry::scale(Head::SIZE) }>,
            ),
        );
        gate_heads(device, pass, &attended, &gate, &mut gated);
    };
    attend(device, 0, first);
    // The passes after the first: a launch holds a live row.
    for rest in 0..(live.rows() + const { Batch::SIZE - 1 }) % Batch::SIZE / Pass::SIZE {
        let landed = history.land(device, rest + 1, &queries, cache);
        attend(device, rest + 1, landed);
    }
    let rows = Quantized::new(&mut *device, live, &gated);
    let branch = through(device, live, (output, landed), &rows);
    let branch = spread(device, live, &branch);
    let norm = &layer.post_attention_layernorm;
    let branch = rms_norm(&mut *device, (&branch, &norm.weight, &norm.epsilon));
    let hidden = add(device, &hidden, &branch);

    let rows = normed(device, live, &layer.pre_feedforward_layernorm, &hidden);
    let rows = Quantized::new(&mut *device, live, &rows);
    let product = swiglu(device, (live, factors, slabs, &rows));
    let product: Rows<Intermediate> = projection::Slab::store(device, live, &product);
    let down = &layer.mlp.down_proj;
    let landed = Landed::of(device, &down.0);
    let rows = Quantized::new(&mut *device, live, &product);
    let branch = linear(device, (live.with(&rows), (&down.0, landed), &()));
    (hidden, branch)
}

/// The rows after a layer whose feed-forward projected `branch`.
#[inline]
fn close<Position>(
    device: &mut Device,
    live: Live<(), Batch>,
    layer: &Layer<Position>,
    hidden: Spread<Hidden>,
    branch: &Projected<Intermediate, Hidden, Batch>,
) -> Spread<Hidden> {
    let branch: Rows<Hidden> = projection::Slab::store(device, live, branch);
    let branch = spread(device, live, &branch);
    let norm = &layer.post_feedforward_layernorm;
    let branch = rms_norm(&mut *device, (&branch, &norm.weight, &norm.epsilon));
    add(device, &hidden, &branch)
}

/// The rows through `norm`, stored for the projections that read them in panels.
#[inline]
fn normed(
    device: &mut Device,
    live: Live<(), Batch>,
    norm: &BranchNorm,
    rows: &Spread<Hidden>,
) -> Rows<Hidden> {
    let normed = rms_norm(&mut *device, (rows, &norm.weight, &norm.epsilon));
    Store.forward(device, (&normed, live))
}

/// The live rows through a projection.
#[inline]
fn through<I: AxisName, O: AxisName>(
    device: &mut Device,
    live: Live<(), Batch>,
    (projection, landed): (&Linear<I, O>, Landed<I, O>),
    rows: &Quantized<I, Batch>,
) -> Rows<O> {
    let projected = linear(
        &mut *device,
        (live.with(rows), (&projection.0, landed), &()),
    );
    projection::Slab::store(device, live, &projected)
}

/// A branch added to its residual, both streamed: 64 rows of a slice's features fill its registers.
#[inline]
fn add(device: &mut Device, rows: &Spread<Hidden>, branch: &Spread<Hidden>) -> Spread<Hidden> {
    type Eights = m![Hidden % ({ Symbol<normalization::Chunk<Hidden>> }) / 8];
    zip_with(
        device,
        ZipWith::<Spread<Hidden>, Interleave<m![Batch], Eights>>::on(|pair| pair.zip_add()),
        (rows.view(), branch.view()),
    )
}

/// The live rows in the feature slices, eight a transfer.
#[inline]
fn spread<W: AxisName>(device: &mut Device, live: Live<(), Batch>, rows: &Rows<W>) -> Spread<W> {
    type Chunk<W> = Symbol<normalization::Chunk<W>>;
    let mut spread = Spread::<W>::new();
    for tile in 0..live.count::<Eight>() {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                rows.view()
                    .tile::<m![Batch / 8], 1, m![Batch / 8 = 1 # (Batch / 8), Batch % 8, W]>(tile),
                spread.view_mut().tile::<m![Batch / 8], 1, m![
                    Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, W % ({ Chunk<W> })
                ]>(tile),
            ),
        );
    }
    spread
}

/// Projected rows as heads, each whole in one slice.
#[inline]
fn whole<Count: AxisName, W: AxisName>(device: &mut Device, rows: &Rows<W>) -> Heads<Count> {
    const { assert!(Count::SIZE * Head::SIZE == W::SIZE) };
    let rows = rows.view().relabel::<Chip, m![Batch, Count, Head]>();
    contramap::<Heads<Count>, { Transport::Tdma }, (), _>(device, rows)
}

/// Heads as the rows of a launch.
#[inline]
fn stored(
    device: &mut Device,
    heads: &Heads<Queries>,
) -> HbmTensor<bf16, Chip, m![Batch, KvHeads, Groups, Head]> {
    let mut rows: HbmTensor<bf16, Chip, m![Batch, Queries, Head]> = HbmTensor::new();
    contramap::<_, { Transport::Tdma }, (), _>(device, (heads.view(), rows.view_mut()));
    rows.relabel()
}

/// Heads over their root mean square, each rounded, then times `scale` where the norm has one.
#[inline]
fn normalize<Count: AxisName>(
    device: &mut Device,
    heads: &Heads<Count>,
    epsilon: &Scalar,
    scale: Option<&Scalar>,
) -> Heads<Count> {
    axes![Chunks = 8];
    type Channels = Symbol<normalization::Chunk<Head>>;
    type Values<Count, Rows> =
        DmTensor<f32, Chip, HeadCluster, HeadSlices<Count>, m![{ Rows }, 1 # 8]>;
    type Register<Count, E> = VrfTensor<f32, Chip, HeadCluster, HeadSlices<Count>, E>;
    type Eights = Packets<m![Batch % 8, 1, Head / 8], m![Head % 8]>;
    type One<Count> = DmTensor<f32, Chip, HeadCluster, HeadSlices<Count>, m![1 # 8]>;
    let epsilon = contramap::<One<Count>, { Transport::Tdma }, (), _>(device, epsilon);
    let epsilon =
        contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            epsilon.view(),
        );
    // An FP32 sum depends on its order: this one adds chunk by chunk, as a norm whose slices split a
    // head does.
    let parts = heads
        .view()
        .relabel::<Chip, HeadCluster, HeadSlices<Count>, m![Batch % 8, 1, Chunks, { Channels }]>();
    let chunks = reduce(
        &mut *device,
        Reduce::<
            { ReduceOp::Sum },
            Values<Count, m![Batch % 8, 1, Chunks]>,
            Along<
                normalization::Chunk<Head>,
                Packets<m![Batch % 8, 1, Chunks, { Channels } / 8], m![{ Channels } % 8]>,
                m![Batch % 8, 1, Chunks],
            >,
        >::on(
            |x| x.narrow().square(),
            |sum| sum.div(const { Head::SIZE as f32 }).pad(),
        ),
        parts,
    );
    let squares = reduce(
        &mut *device,
        Reduce::<
            { ReduceOp::Sum },
            Values<Count, m![Batch % 8, 1]>,
            Along<Chunks, Packets<m![Batch % 8, 1, Chunks], m![1 # 8]>, m![Batch % 8, 1]>,
        >::on(|x| x.first(), |sum| sum.pad()),
        chunks.view(),
    );
    let inverse = map(
        &mut *device,
        Map::<
            Register<Count, m![Batch % 8, 1, 1 # 8]>,
            Packets<m![Batch % 8, 1], m![1 # 8]>,
            { Tu::Sub },
        >::on(|square| square.first().add(&epsilon).rsqrt().pad()),
        squares.view(),
    );
    let normed = map(
        &mut *device,
        Map::<Heads<Count>, Eights>::on(|x| x.narrow().mul(&inverse).widen()),
        heads.view(),
    );
    let Some(scale) = scale else {
        return normed;
    };
    let scale = contramap::<One<Count>, { Transport::Tdma }, (), _>(device, scale);
    let scale =
        contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            scale.view(),
        );
    map(
        device,
        Map::<Heads<Count>, Eights>::on(|x| x.narrow().mul(&scale).widen()),
        normed.view(),
    )
}

/// Every live row's key and value in its slot of the cache.
#[inline]
fn write(
    device: &mut Device,
    live: Live<(), Batch>,
    cache: &mut Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![Batch]>,
    keys: &Heads<KvHeads>,
    values: &Rows<KvWidth>,
) {
    type Written<E> = DmTensor<bf16, Chip, m![1 # 2], m![KvHeads, 1 # 128], E>;
    let mut tokens = Written::<m![Batch, KeyValue, Head]>::new();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            keys.view(),
            tokens
                .view_mut()
                .tile::<m![KeyValue], 1, m![Batch, KeyValue = 1 #{!} 2, Head]>(0),
        ),
    );
    let values = values.view().relabel::<Chip, m![Batch, KvHeads, Head]>();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            values,
            tokens
                .view_mut()
                .tile::<m![KeyValue], 1, m![Batch, KeyValue = 1 #{!} 2, Head]>(1),
        ),
    );
    Scatter.forward(device, (cache, (slots, live), &tokens));
}

/// The heads of a pass times the sigmoid of their gate, as rows for the output projection.
#[inline]
fn gate_heads(
    device: &mut Device,
    pass: usize,
    heads: &tile::Heads<Batch, Pass, KvHeads, Groups, Head>,
    gate: &Rows<Width>,
    gated: &mut Rows<Width>,
) {
    type Attended = tile::Heads<Batch, Pass, KvHeads, Groups, Head>;
    let gate = gate
        .view()
        .relabel::<Chip, m![Batch, KvHeads, Groups, Head]>();
    let gate = contramap::<Attended, { Transport::Tdma }, (), _>(
        device,
        gate.tile::<m![Batch / 16], 1, m![
            Batch / 16 = 1 # (Batch / 16), Batch % 16, KvHeads, Groups, Head
        ]>(pass),
    );
    let gate = map(
        &mut *device,
        Map::<Attended>::on(|x| x.sigmoid()),
        gate.view(),
    );
    let product: Attended = zip_with(
        &mut *device,
        ZipWith::<Attended, Interleave<m![1, Groups], m![Head / 8]>>::on(|pair| pair.zip_mul()),
        (heads.view(), gate.view()),
    );
    let gated = gated
        .view_mut()
        .relabel::<Chip, m![Batch, KvHeads, Groups, Head]>();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            product.view(),
            gated.tile::<m![Batch / 16], 1, m![
                Batch / 16 = 1 #{!} (Batch / 16), Batch % 16, KvHeads, Groups, Head
            ]>(pass),
        ),
    );
}
