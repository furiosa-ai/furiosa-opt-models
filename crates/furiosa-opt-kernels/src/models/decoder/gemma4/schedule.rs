//! Gemma 4's schedule: a launch's rows through the layers in checkpoint order.
//!
//! - The residual rows and each branch stay in the feature slices of DM; the heads that attention
//!   pages against its history, and the rows a projection moves between slices, pass through HBM.
//! - A projection lands its rows from HBM, which reads a row once for every slice that takes it; a
//!   copy between slices would move each of them its own.
//! - Every row's heads rotate together in the slices that norm them.
//! - A full layer projects its key weight once for its keys and its values, which differ in the norm.
//! - The value heads' norm has no gain, so nothing is loaded for it.
//! - A branch is added to its residual and the sum scaled by the layer's scalar in one pass, which
//!   rounds once where the tree's walk rounds twice.

use super::{
    ByKey, Caches, FULL, FullLayer, Gemma4ForCausalLM, Hidden, Input, Intermediate, Layer, Layers,
    Project, Quantized, Queries, Rotations, SLIDING, ScaledLayer, SlidingLayer, Tokens, full,
    sliding,
};
use crate::functional::normalization;
use crate::functional::normalization::EPSILON;
use crate::functional::rotary::Rotation;
use crate::models::decoder::rows::{Capacity, Context, Each, HeadRows, Reads, Rows};
use crate::modules::attention::Projection;
use crate::modules::elementwise::{Add, Multiply, Scale};
use crate::modules::language::{Backbone, Normalized, Readout};
use crate::modules::normalization::{PerRow, RmsNorm};
use crate::primitives::hardware::ve::Packets;
use crate::primitives::reduce::Along;
use crate::primitives::zip_with::Unzip;
use crate::primitives::{Map, Reduce, Transport, ZipWith, contramap, map, reduce, zip_with};
use crate::tensor::Chip;
use crate::tensor::cache::Blocks;
use crate::tensor::live::Live;
use crate::{Module, Scheduled};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// A launch's rows of `Width` features in DM, a slice a part of the features.
type Spread<Width> = normalization::Spread<Width, Capacity>;

type LiveRows<Width> = Live<Spread<Width>, Capacity>;

/// A launch's heads in DM, one whole head a slice.
type Heads<Count, Head> =
    DmTensor<bf16, Chip, m![Capacity / 4], m![Capacity % 4, Count # 64], m![1, Head]>;

/// A launch's heads in HBM, row by row.
type Stored<Count, Head> = HbmTensor<bf16, Chip, m![Capacity, Count, Head]>;

axes![Half = 2, Turned = 2];

/// A launch's rotations in DM, a copy of a row's in each slice that holds a head of it.
type Turns<Rotated> = DmTensor<
    bf16,
    Chip,
    m![Capacity / 4],
    m![Capacity % 4, 64],
    m![Turned, Half, Rotated % (Rotated / 2)],
>;

/// One value for each of [`Heads`].
type HeadValues<Count> =
    DmTensor<f32, Chip, m![Capacity / 4], m![Capacity % 4, Count # 64], m![1, 1 # 8]>;

impl<'i, 'c> Module<(&'i Input, Caches<'c>)> for Scheduled<Gemma4ForCausalLM> {
    type Output = Tokens;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (sliding, full)): (&'i Input, Caches<'c>),
    ) -> Tokens {
        const RUN: usize = SLIDING / FULL;
        let live = Live::<(), Capacity>::read(&input.live);
        let Rotations {
            sliding: own,
            full: global,
        } = &input.rotation;
        let (own, global) = (turns(device, own), turns(device, global));
        let (own, global) = (
            input.sliding.context(&own, live),
            input.full.context(&global, live),
        );
        let Gemma4ForCausalLM(Readout(
            Normalized {
                body:
                    Backbone {
                        embedding,
                        body: layers,
                    },
                norm,
            },
            head,
        )) = &self.0;
        let Layers {
            sliding: sliding_layers,
            full: full_layers,
        } = layers;

        let hidden = embedding.forward(&mut *device, &input.tokens);
        let mut hidden = live.with(spread(device, &hidden));
        for period in 0..FULL {
            #[unroll]
            for offset in 0..RUN {
                let at = period * RUN + offset;
                hidden = sliding_layer(device, &sliding_layers[at], hidden, &own, &mut sliding[at]);
            }
            hidden = full_layer(
                device,
                &full_layers[period],
                hidden,
                &global,
                &mut full[period],
            );
        }
        let rows = norm.0.forward(&mut *device, hidden.value());
        let rows = contramap::<Rows<Hidden>, { Transport::Tdma }, (), _>(device, &rows);
        head.forward(device, &rows)
    }
}

/// Rows of `Width` features in the registers of the feature slices.
type Register<Width> = VrfTensor<
    f32,
    Chip,
    normalization::Cluster,
    normalization::FeatureSlices<Width>,
    normalization::Element<Width, Capacity>,
>;

/// A sliding layer, whose keys and values have a projection each.
#[inline]
fn sliding_layer(
    device: &mut Device,
    layer: &SlidingLayer,
    hidden: LiveRows<Hidden>,
    context: &Context<'_, &Turns<sliding::Head>, sliding::Windows>,
    cache: &mut Blocks<sliding::Heads, sliding::Head>,
) -> LiveRows<Hidden> {
    let Projection { query, key, value } = &layer.layer.self_attn.qkv.projection;
    let rows = normed(device, &layer.layer.input_layernorm, &hidden);
    let rows = spill(device, &rows);
    let heads = project(device, &query.heads.projection, &rows);
    let queries = normalize(device, &heads, &query.norm);
    let queries = turn(device, queries, context.positions.0);
    let queries = store::<Queries, _>(device, &queries);
    let heads = project(device, &key.heads.projection, &rows);
    let keys = normalize(device, &heads, &key.norm);
    let keys = turn(device, keys, context.positions.0);
    let keys = store::<sliding::Heads, _>(device, &keys);
    let heads = project(device, &value.heads.projection, &rows);
    let values = normalize_unit::<sliding::Heads, _>(device, &heads);
    attend_and_feed(
        device,
        layer,
        hidden,
        (queries, keys, values),
        context,
        cache,
    )
}

/// A full layer, whose keys and values are the rows of one projection.
#[inline]
fn full_layer(
    device: &mut Device,
    layer: &FullLayer,
    hidden: LiveRows<Hidden>,
    context: &Context<'_, &Turns<full::Rotated>, full::Windows>,
    cache: &mut Blocks<full::Heads, full::Head>,
) -> LiveRows<Hidden> {
    let Projection {
        query,
        key,
        value: ByKey(_),
    } = &layer.layer.self_attn.qkv.projection;
    let rows = normed(device, &layer.layer.input_layernorm, &hidden);
    let rows = spill(device, &rows);
    let heads = project(device, &query.heads.projection, &rows);
    let queries = normalize(device, &heads, &query.norm);
    let queries = turn(device, queries, context.positions.0);
    let queries = store::<Queries, _>(device, &queries);
    let heads = project(device, &key.heads.projection, &rows);
    let keys = normalize(device, &heads, &key.norm.0);
    let keys = turn(device, keys, context.positions.0);
    let keys = store::<full::Heads, _>(device, &keys);
    let values = normalize_unit::<full::Heads, _>(device, &heads);
    attend_and_feed(
        device,
        layer,
        hidden,
        (queries, keys, values),
        context,
        cache,
    )
}

/// The rows of a layer from its heads on: every live row's key and value stored before any row
/// attends, then the two branches added to their residuals.
#[inline]
fn attend_and_feed<Qkv, Position, Attend, Width, KvHeads, Head, P, Windows>(
    device: &mut Device,
    layer: &Layer<Qkv, Position, Attend, Project<Width, Hidden>>,
    hidden: LiveRows<Hidden>,
    (queries, keys, values): (
        Stored<Queries, Head>,
        Stored<KvHeads, Head>,
        Stored<KvHeads, Head>,
    ),
    context: &Context<'_, P, Windows>,
    cache: &mut Blocks<KvHeads, Head>,
) -> LiveRows<Hidden>
where
    Width: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Attend: for<'x, 'r> Module<
            (
                &'x HeadRows<Queries, Head>,
                &'x Blocks<KvHeads, Head>,
                &'x (&'r Reads<Windows>, Live<(), Capacity>),
            ),
            Output = HeadRows<Queries, Head>,
        >,
{
    let ScaledLayer { layer, scale } = layer;
    let attention = &layer.self_attn;
    let (slots, live) = context.write;
    let Each(scatter) = &attention.cache.write;
    scatter.forward(
        &mut *device,
        (&mut *cache, slots, live.rows(), (&keys, &values)),
    );
    // SAFETY: a launch's heads are its rows' heads in order.
    let queries: HeadRows<Queries, Head> = unsafe { queries.reshape() };
    let attended = (attention.attend).forward(&mut *device, (&queries, &*cache, &context.read));

    const { assert!(Queries::SIZE * Head::SIZE == Width::SIZE) };
    // SAFETY: a row's heads are its features in order.
    let attended: Rows<Width> = unsafe { attended.reshape() };
    let attended = spread(device, &attended);
    let branch = attention.output.0.forward(&mut *device, &attended);
    let branch = contramap::<Spread<Hidden>, { Transport::Tdma }, (), _>(device, &branch);
    let branch = hidden.with(branch);
    let branch = normed(device, &layer.post_attention_layernorm, &branch);
    let residual = Add.forward(&mut *device, (&hidden, &branch));

    let rows = normed(device, &layer.pre_feedforward_layernorm, &residual);
    let rows = residual.with(spill(device, &rows));
    let gate = feed(device, &layer.mlp.gate_proj, &rows);
    let gate = gelu(device, &gate);
    let up = feed(device, &layer.mlp.up_proj, &rows);
    let product = Multiply.forward(&mut *device, (&gate, &up));
    let product = product.with(spill(device, &product));
    let branch = feed(device, &layer.mlp.down_proj, &product);
    let branch = normed(device, &layer.post_feedforward_layernorm, &branch);
    add_scaled(device, &residual, &branch, scale)
}

/// Rows of a launch in the feature slices.
#[inline]
fn spread<Width: AxisName>(device: &mut Device, rows: &Rows<Width>) -> Spread<Width> {
    contramap::<Spread<Width>, { Transport::Tdma }, (), _>(device, rows)
}

/// The live rows of a launch in HBM.
#[inline]
fn spill<Width: AxisName>(device: &mut Device, rows: &LiveRows<Width>) -> Rows<Width> {
    contramap::<Rows<Width>, { Transport::Tdma }, (), _>(device, rows.value())
}

#[inline]
fn normed(
    device: &mut Device,
    norm: &PerRow<RmsNorm<Hidden>>,
    rows: &LiveRows<Hidden>,
) -> LiveRows<Hidden> {
    rows.with(norm.0.forward(device, rows.value()))
}

/// The rows through a feed-forward projection by way of HBM, as a copy between slices that hold
/// different features costs more than a store and a load.
#[inline]
fn feed<I: AxisName, O: AxisName>(
    device: &mut Device,
    projection: &Quantized<I, O>,
    rows: &Live<Rows<I>, Capacity>,
) -> LiveRows<O> {
    let projected = projection
        .0
        .forward(&mut *device, (rows.with(()), rows.value()));
    rows.with(spread(device, &projected))
}

/// The rows projected into heads, through HBM into the slices that hold a head whole.
#[inline]
fn project<Count: AxisName, Width: AxisName, Head: AxisName>(
    device: &mut Device,
    projection: &Project<Hidden, Width>,
    rows: &Rows<Hidden>,
) -> Heads<Count, Head> {
    const { assert!(Count::SIZE * Head::SIZE == Width::SIZE) };
    let input = Live::<(), Capacity>::all().with(PhantomData);
    let projected =
        (projection.0.affine).forward(&mut *device, (input, rows.view(), |_| rows.view()));
    let projected = contramap::<Rows<Width>, { Transport::Tdma }, (), _>(device, &projected);
    // SAFETY: a row's features are its heads' in order.
    let heads = unsafe {
        projected
            .view()
            .reshape::<Chip, m![Capacity, Count, Head]>()
    };
    contramap::<Heads<Count, Head>, { Transport::Tdma }, (), _>(device, heads)
}

/// The heads normed by the learned gain of `norm`, as attention reads them.
#[inline]
fn normalize<Count: AxisName, Head: AxisName>(
    device: &mut Device,
    heads: &Heads<Count, Head>,
    norm: &RmsNorm<Head>,
) -> Heads<Count, Head> {
    type Gain<Count, Head> =
        DmTensor<bf16, Chip, m![Capacity / 4], m![Capacity % 4, Count # 64], m![Head]>;
    let gain = &norm.weight.tensor;
    let gain = contramap::<Gain<Count, Head>, { Transport::Tdma }, (), _>(device, gain);
    RmsNorm::<Head, EPSILON, Chip, ()>::new(()).forward(device, (heads, &gain))
}

/// The heads normed without a gain.
#[inline]
fn normalize_unit<Count: AxisName, Head: AxisName>(
    device: &mut Device,
    heads: &Heads<Count, Head>,
) -> Stored<Count, Head> {
    type Eights<Head> = Packets<m![1, Head / 8], m![Head % 8]>;
    let squares = reduce(
        device,
        Reduce::<{ ReduceOp::Sum }, HeadValues<Count>, Along<Head, Eights<Head>, m![1]>>::on(
            |x| x.narrow().square(),
            |sum| {
                sum.div(const { Head::SIZE as f32 })
                    .pad()
                    .plus(const { f32::from_bits(EPSILON as u32) })
            },
        ),
        heads.view(),
    );
    let inverse = map(
        device,
        Map::<
            VrfTensor<f32, Chip, m![Capacity / 4], m![Capacity % 4, Count # 64], m![1, 1 # 8]>,
            Packets<m![1], m![1 # 8]>,
            { Tu::Sub },
        >::on(|square| square.first().rsqrt().pad()),
        squares.view(),
    );
    let normed = map(
        device,
        Map::<Heads<Count, Head>, Eights<Head>>::on(|x| x.narrow().mul(&inverse).widen()),
        heads.view(),
    );
    store(device, &normed)
}

/// Heads as the rows of a launch in HBM.
#[inline]
fn store<Count: AxisName, Head: AxisName>(
    device: &mut Device,
    heads: &Heads<Count, Head>,
) -> Stored<Count, Head> {
    let mut rows = Stored::new();
    contramap::<_, { Transport::Tdma }, (), _>(device, (heads.view(), rows.view_mut()));
    rows
}

/// A launch's rotations beside every head: of each output half, what each input half gives.
#[inline]
fn turns<Rotated: AxisName>(
    device: &mut Device,
    rotation: &Rotation<Rotated, Chip, Capacity>,
) -> Turns<Rotated> {
    let mut turns = Turns::new();
    let mut land = |device: &mut Device, rows: &Rows<Rotated>, half| {
        // SAFETY: a coefficient row is its two output halves in order.
        let rows = unsafe {
            rows.view()
                .reshape::<Chip, m![Capacity, Turned, Rotated % (Rotated / 2)]>()
        };
        let into = (turns.view_mut())
            .tile::<m![Half], 1, m![Turned, Half = 1 #{!} 2, Rotated % (Rotated / 2)]>(half);
        contramap::<_, { Transport::Tdma }, (), _>(device, (rows, into));
    };
    land(device, &rotation.low, 0);
    land(device, &rotation.high, 1);
    turns
}

/// The heads with the first pairs of their halves rotated. Each product rounds to BF16 before the
/// sum, as the checkpoint's reference computes it.
#[inline]
fn turn<Count: AxisName, Head: AxisName, Rotated: AxisName>(
    device: &mut Device,
    mut heads: Heads<Count, Head>,
    turns: &Turns<Rotated>,
) -> Heads<Count, Head> {
    type Order<Rotated> = Packets<
        m![Turned, Half, { Angle<Rotated> } / 8],
        m![Rotated % 8],
        m![Rotated % 8],
        m![Turned, Half, { Angle<Rotated> } / 16],
        m![Rotated % 16],
    >;
    type Angle<Rotated> = m![Rotated % (Rotated / 2)];
    type Pairs<Rotated> = m![Turned, Half, { Angle<Rotated> }];
    type Part<Head, Rotated> = m![Head % (Head / 2) / (Rotated / 2)];
    type Clusters = m![Capacity / 4];
    type Slices<Count> = m![Capacity % 4, Count # 64];
    type Halves<Side, Head, Rotated> = m![Side, { Part<Head, Rotated> }, { Angle<Rotated> }];
    type First<Head, Rotated> =
        m![Turned, { Part<Head, Rotated> } = 1 #{!} (Head / Rotated), { Angle<Rotated> }];
    // SAFETY: every slice of a row holds the row's rotation, so any partition names it.
    let turns = unsafe {
        turns
            .view()
            .reshape::<Chip, Clusters, Slices<Count>, Pairs<Rotated>>()
    };
    let turns = contramap::<
        VrfTensor<f32, Chip, Clusters, Slices<Count>, Pairs<Rotated>>,
        { Transport::Direct(Tu::Sub) },
        Order<Rotated>,
        _,
    >(device, turns);
    // SAFETY: a head is its two halves in order, each its rotated pairs and the rest.
    let halves = unsafe {
        heads
            .view()
            .reshape::<Chip, Clusters, Slices<Count>, Halves<Half, Head, Rotated>>()
    };
    let products = map(
        device,
        Map::<DmTensor<bf16, Chip, Clusters, Slices<Count>, Pairs<Rotated>>, Order<Rotated>>::on(
            |x| x.narrow().mul(&turns).widen(),
        ),
        halves.tile::<Part<Head, Rotated>, 1, m![
            Half, { Part<Head, Rotated> } = 1 # (Head / Rotated), { Angle<Rotated> }
        ]>(0),
    );
    // SAFETY: as the view above.
    let turned = unsafe {
        heads
            .view_mut()
            .reshape::<Chip, Clusters, Slices<Count>, Halves<Turned, Head, Rotated>>()
    };
    zip_with(
        device,
        ZipWith::<
            DmTensor<bf16, Chip, Clusters, Slices<Count>, First<Head, Rotated>>,
            Unzip<Half, m![Turned], m![{ Angle<Rotated> } / 16], 16>,
        >::eights(|halves, ()| halves.narrow().zip_add().widen()),
        (
            products.view(),
            turned.tile::<Part<Head, Rotated>, 1, First<Head, Rotated>>(0),
        ),
    );
    heads
}

/// The tanh approximation of GELU, `x / 2 * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`: the
/// polynomial and its tanh in one pass, whose stash holds `x`.
#[inline]
fn gelu(device: &mut Device, rows: &LiveRows<Intermediate>) -> LiveRows<Intermediate> {
    const SLOPE: f32 = 0.797_884_6;
    type Values = DmTensor<
        f32,
        Chip,
        normalization::Cluster,
        normalization::FeatureSlices<Intermediate>,
        normalization::Element<Intermediate, Capacity>,
    >;
    let x = rows.value();
    let held = contramap::<Register<Intermediate>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        x.view(),
    );
    let tanh = map(
        device,
        Map::<Values>::on(|x| {
            x.stash()
                .mul(Stash)
                .mul_add(const { 0.044_715 * SLOPE }, SLOPE)
                .mul1(&held)
                .tanh()
        }),
        x.view(),
    );
    rows.with(map(
        device,
        Map::<Spread<Intermediate>>::on(|tanh| tanh.add(1.0_f32).mul(&held).mul1(0.5_f32)),
        tanh.view(),
    ))
}

/// `(rows + branch) * scale`, rounded once.
#[inline]
fn add_scaled(
    device: &mut Device,
    rows: &LiveRows<Hidden>,
    branch: &LiveRows<Hidden>,
    scale: &Scale<HbmTensor<f32, Chip, m![1 # 8]>>,
) -> LiveRows<Hidden> {
    type Factor = DmTensor<
        f32,
        Chip,
        normalization::Cluster,
        normalization::FeatureSlices<Hidden>,
        m![1 # 8],
    >;
    let factor = contramap::<Factor, { Transport::Tdma }, (), _>(device, &scale.0);
    let factor =
        contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
            device, &factor,
        );
    let held = contramap::<Register<Hidden>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        rows.value().view(),
    );
    rows.with(map(
        device,
        Map::<Spread<Hidden>>::on(|branch| branch.add(&held).mul(&factor)),
        branch.value().view(),
    ))
}
