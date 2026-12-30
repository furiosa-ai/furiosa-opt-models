//! Gemma 4's schedule: a launch's rows through the layers in checkpoint order.
//!
//! - The residual rows and each branch stay in the feature slices of DM; the heads that attention
//!   pages against its history, and the rows a projection moves between slices, pass through HBM.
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
use crate::models::decoder::rows::{Capacity, Context, HeadRows, Reads, Rows};
use crate::modules::attention::Projection;
use crate::modules::elementwise::{Add, Multiply, Scale};
use crate::modules::language::{Backbone, Normalized, Readout};
use crate::modules::normalization::{PerRow, RmsNorm};
use crate::primitives::hardware::ve::Packets;
use crate::primitives::reduce::Along;
use crate::primitives::{Map, Reduce, Transport, contramap, map, reduce};
use crate::tensor::Chip;
use crate::tensor::cache::Blocks;
use crate::tensor::live::Live;
use crate::{Module, Scheduled};
use furiosa_opt_std::prelude::*;

/// A launch's rows of `Width` features in DM, a slice a part of the features.
type Spread<Width> = normalization::Spread<Width, Capacity>;

type LiveRows<Width> = Live<Spread<Width>, Capacity>;

/// A launch's heads in DM, one whole head a slice.
type Heads<Count, Head> =
    DmTensor<bf16, Chip, m![Capacity / 4], m![Capacity % 4, Count # 64], m![1, Head]>;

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
        let (own, global) = (
            input.sliding.context(own, live),
            input.full.context(global, live),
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
    context: &Context<'_, &Rotation<sliding::Head, Chip, Capacity>, sliding::Windows>,
    cache: &mut Blocks<sliding::Heads, sliding::Head>,
) -> LiveRows<Hidden> {
    let Projection { query, key, value } = &layer.layer.self_attn.qkv.projection;
    let rows = normed(device, &layer.layer.input_layernorm, &hidden);
    let heads = project(device, &query.heads.projection, &rows);
    let queries = normalize::<Queries, _>(device, &heads, &query.norm);
    let heads = project(device, &key.heads.projection, &rows);
    let keys = normalize::<sliding::Heads, _>(device, &heads, &key.norm);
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
    context: &Context<'_, &Rotation<full::Rotated, Chip, Capacity>, full::Windows>,
    cache: &mut Blocks<full::Heads, full::Head>,
) -> LiveRows<Hidden> {
    let Projection {
        query,
        key,
        value: ByKey(_),
    } = &layer.layer.self_attn.qkv.projection;
    let rows = normed(device, &layer.layer.input_layernorm, &hidden);
    let heads = project(device, &query.heads.projection, &rows);
    let queries = normalize::<Queries, _>(device, &heads, &query.norm);
    let heads = project(device, &key.heads.projection, &rows);
    let keys = normalize::<full::Heads, _>(device, &heads, &key.norm.0);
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
        HeadRows<Queries, Head>,
        HeadRows<KvHeads, Head>,
        HeadRows<KvHeads, Head>,
    ),
    context: &Context<'_, P, Windows>,
    cache: &mut Blocks<KvHeads, Head>,
) -> LiveRows<Hidden>
where
    Width: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Position: for<'x> Module<
            (
                (HeadRows<Queries, Head>, HeadRows<KvHeads, Head>),
                &'x (P, Live<(), Capacity>),
            ),
            Output = (HeadRows<Queries, Head>, HeadRows<KvHeads, Head>),
        >,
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
    let (queries, keys) =
        (attention.qkv.positions).forward(&mut *device, ((queries, keys), &context.positions));
    (attention.cache.write).forward(
        &mut *device,
        (&mut *cache, &context.write, (&keys, &values)),
    );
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
    let gate = feed(device, &layer.mlp.gate_proj, &rows);
    let gate = gelu(device, &gate);
    let up = feed(device, &layer.mlp.up_proj, &rows);
    let product = Multiply.forward(&mut *device, (&gate, &up));
    let branch = feed(device, &layer.mlp.down_proj, &product);
    let branch = normed(device, &layer.post_feedforward_layernorm, &branch);
    add_scaled(device, &residual, &branch, scale)
}

/// Rows of a launch in the feature slices.
#[inline]
fn spread<Width: AxisName>(device: &mut Device, rows: &Rows<Width>) -> Spread<Width> {
    contramap::<Spread<Width>, { Transport::Tdma }, (), _>(device, rows)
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
    rows: &LiveRows<I>,
) -> LiveRows<O> {
    let stored = contramap::<Rows<I>, { Transport::Tdma }, (), _>(device, rows.value());
    let projected = projection.0.forward(&mut *device, (rows.with(()), &stored));
    rows.with(spread(device, &projected))
}

/// The rows projected into heads, through HBM into the slices that hold a head whole.
#[inline]
fn project<Count: AxisName, Width: AxisName, Head: AxisName>(
    device: &mut Device,
    projection: &Project<Hidden, Width>,
    rows: &LiveRows<Hidden>,
) -> Heads<Count, Head> {
    const { assert!(Count::SIZE * Head::SIZE == Width::SIZE) };
    let projected = projection.0.forward(&mut *device, rows.value());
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
) -> HeadRows<Count, Head> {
    type Gain<Count, Head> =
        DmTensor<bf16, Chip, m![Capacity / 4], m![Capacity % 4, Count # 64], m![Head]>;
    let gain = &norm.weight.tensor;
    let gain = contramap::<Gain<Count, Head>, { Transport::Tdma }, (), _>(device, gain);
    let normed = RmsNorm::<Head, EPSILON, Chip, ()>::new(()).forward(device, (heads, &gain));
    store(device, &normed)
}

/// The heads normed without a gain.
#[inline]
fn normalize_unit<Count: AxisName, Head: AxisName>(
    device: &mut Device,
    heads: &Heads<Count, Head>,
) -> HeadRows<Count, Head> {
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
) -> HeadRows<Count, Head> {
    let mut rows: HbmTensor<bf16, Chip, m![Capacity, Count, Head]> = HbmTensor::new();
    contramap::<_, { Transport::Tdma }, (), _>(device, (heads.view(), rows.view_mut()));
    // SAFETY: a launch's heads are its rows' heads in order.
    unsafe { rows.reshape() }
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
