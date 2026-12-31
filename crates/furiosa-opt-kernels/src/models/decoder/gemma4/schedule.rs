//! Gemma 4's schedule: every weight streams once for all the rows of a launch.
//!
//! - The residual rows and each branch stay in the feature slices of DM; rows that a projection or
//!   attention reads in other slices pass through HBM, which reads a row once for every slice that
//!   takes it, where a copy between slices would move each of them its own.
//! - The queries, keys and values multiply one staging of their rows, and so do the gate and its
//!   factor, whose product stays in the slices that projected it. A feed-forward projection's rows
//!   quantize before their copies spread; the load refuses a gate and a factor of unequal scales.
//! - Heads are normed and rotated sixteen rows at a time, a head a slice. A full layer projects its
//!   key weight once for its keys and its values, which differ in the norm; the values' has no gain.
//! - Rows attend as many a pass as their KV heads fill the slices. Every live row's key and value is
//!   stored before any row attends, so the rows of one prompt read each other.
//! - A weight tile issues before the work of the one before it, so it arrives meanwhile.
//! - A branch is added to its residual and the sum scaled by the layer's scalar in one pass, which
//!   rounds once where the tree's walk rounds twice.

use super::{
    Batch, ByKey, Caches, FULL, FullLayer, FullPass, Gemma4ForCausalLM, Hidden, Intermediate,
    Layer, Layers, Operands, Project, Queries, SLIDING, ScaledEmbedding, ScaledLayer, SlidingLayer,
    SlidingPass, Tokens, UNSCALED, full, sliding,
};
use crate::functional::attention::gqa::tile::History;
use crate::functional::attention::scaled_dot_product_attention;
use crate::functional::linear::kernel::{self as dense, Staged};
use crate::functional::linear::linear;
use crate::functional::linear::nvfp4::panels::{self as coded, Projected};
use crate::functional::normalization::{self, EPSILON};
use crate::functional::quantization::quantize;
use crate::functional::rotary::Rotation;
use crate::models::decoder::Input;
use crate::models::decoder::rows::{Reads, Together};
use crate::modules::attention::Projection;
use crate::modules::indexing::{ByteOffset, Gather, Scatter, Store};
use crate::modules::language::{Backbone, Normalized, Readout};
use crate::modules::linear::Linear;
use crate::modules::normalization::RmsNorm;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::order::Lanes as _;
use crate::primitives::reduce::Along;
use crate::primitives::stage::Stash;
use crate::primitives::zip_with::{Interleave, Unzip};
use crate::primitives::{Map, Reduce, Transport, ZipWith, contramap, map, reduce, zip_with};
use crate::tensor::cache::{Blocks, KeyValue};
use crate::tensor::layout::{Eight, Sixteen};
use crate::tensor::live::{self, Live};
use crate::tensor::{Chip, Weight, alloc, dm, prelude::*, scalar::F32};
use crate::{Module, Scheduled};
use core::marker::PhantomData;

/// A launch's rows of `Width` features in DM, a slice a part of the features.
type Spread<Width> = normalization::Spread<Width, Batch>;

/// A launch's rows of `Width` features.
type Rows<Width> = HbmTensor<bf16, Chip, m![Batch, Width]>;

/// The rows whose features fit the tensor registers of the head's slices.
type HeadRows = live::Rows<32>;

/// Sixteen rows' heads in DM, one whole head a slice.
type HeadCluster = m![Batch % 16 / 8];
type HeadSlices<Count> = m![Batch % 8, Count # 32];
type Heads<Count, Head> = DmTensor<bf16, Chip, HeadCluster, HeadSlices<Count>, m![1, Head]>;

/// A launch's heads in HBM, row by row.
type Stored<Count, Head> = HbmTensor<bf16, Chip, m![Batch, Count, Head]>;

axes![Half = 2, Turned = 2];

/// A launch's rotations in DM, a copy of a row's in each slice that holds a head of it.
type Turns<Rotated> = DmTensor<
    bf16,
    Chip,
    HeadCluster,
    m![Batch % 8, 32],
    m![Batch / 16, Turned, Half, Rotated % (Rotated / 2)],
>;

/// One value for each of [`Heads`].
type HeadValues<Count> = DmTensor<f32, Chip, HeadCluster, HeadSlices<Count>, m![1, 1 # 8]>;

impl<'i, 'c> Module<(&'i Input<Operands, Batch>, Caches<'c>)> for Scheduled<Gemma4ForCausalLM> {
    type Output = Tokens;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (sliding, full)): (&'i Input<Operands, Batch>, Caches<'c>),
    ) -> Tokens {
        const RUN: usize = SLIDING / FULL;
        let Operands { rows, longest } = &input.attention;
        let live = Live::<(), Batch>::read(&input.live);
        let own = Context {
            turns: turns(device, &rows.rotation.sliding),
            slots: &rows.sliding.slots,
            history: history(&rows.sliding, &longest.0),
        };
        let global = Context {
            turns: turns(device, &rows.rotation.full),
            slots: &rows.full.slots,
            history: history(&rows.full, &longest.1),
        };
        let Gemma4ForCausalLM(Readout(
            Normalized {
                body:
                    Backbone {
                        embed_tokens:
                            ScaledEmbedding {
                                table: Together(table),
                                scale,
                            },
                        layers,
                    },
                norm,
            },
            Together(head),
        )) = &self.0;
        let Layers {
            sliding: sliding_layers,
            full: full_layers,
        } = layers;

        let offsets = ByteOffset::<bf16, m![Hidden], m![Batch]>::default()
            .forward(&mut *device, &input.tokens);
        let embedded = Gather.forward(&mut *device, (&table.weight.tensor, &offsets));
        let embedded = scale.forward(&mut *device, &embedded);
        let mut hidden = spread(device, live, &embedded);
        for period in 0..FULL {
            #[unroll]
            for offset in 0..RUN {
                let at = period * RUN + offset;
                hidden = sliding_layers[at].run(device, live, hidden, &own, &mut sliding[at]);
            }
            hidden = full_layers[period].run(device, live, hidden, &global, &mut full[period]);
        }
        let normed = normed(device, live, norm, &hidden);
        let head = head.stage(&mut *device);
        let mut tokens = alloc::<Tokens>();
        for tile in 0..live.count::<HeadRows>() {
            let rows = contramap::<
                normalization::Spread<Hidden, HeadRows>,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                normed
                        .view()
                        .tile::<m![Batch / 32], 1, m![Batch / 32 = 1 # (Batch / 32), Batch % 32, Hidden]>(tile)
                        .relabel::<Chip, m![1 # (Batch / 32), HeadRows, Hidden]>(),
            );
            let chosen = head.forward(&mut *device, &rows);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    chosen
                            .view()
                            .relabel::<Chip, m![1 # 2], m![1 # 256], m![Batch % 32]>(),
                    tokens
                        .view_mut()
                        .tile::<m![Batch / 32], 1, m![Batch / 32 = 1 #{!} (Batch / 32), Batch % 32]>(tile),
                ),
            );
        }
        tokens
    }
}

/// What a group's layers read of a launch: each row's rotation, the slot it writes and the blocks
/// that each pass of `P` rows attends.
struct Context<'i, P: AxisName, Rotated: AxisName, Windows: AxisName> {
    turns: Turns<Rotated>,
    slots: &'i HbmTensor<i32, Chip, m![Batch]>,
    history: History<'i, Batch, P, Windows>,
}

impl<P: AxisName, Rotated: AxisName, Windows: AxisName> Context<'_, P, Rotated, Windows> {
    /// Every live row's key and value in its slot of the cache.
    #[inline]
    fn store<KvHeads: AxisName, Head: AxisName>(
        &self,
        device: &mut Device,
        live: Live<(), Batch>,
        cache: &mut Blocks<KvHeads, Head>,
        (keys, values): (&Stored<KvHeads, Head>, &Stored<KvHeads, Head>),
    ) {
        let mut tokens: DmTensor<
            bf16,
            Chip,
            m![1 # 2],
            m![KvHeads, 1 # (256 / KvHeads)],
            m![Batch, KeyValue, Head],
        > = dm();
        let mut land = |device: &mut Device, rows: &Stored<KvHeads, Head>, part: usize| {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows.view(),
                    tokens
                        .view_mut()
                        .tile::<m![KeyValue], 1, m![Batch, KeyValue = 1 #{!} 2, Head]>(part),
                ),
            );
        };
        land(device, keys, 0);
        land(device, values, 1);
        Scatter.forward(device, (cache, (self.slots, live), &tokens));
    }
}

type Chunk<W> = Symbol<normalization::Chunk<W>>;

/// The outputs of a slice whose FP32 values for eight rows fit the registers.
#[derive(Clone, Debug)]
struct Held;

impl AxisName for Held {
    const NAME: Ident = Ident::new("Held");
    const SIZE: usize = {
        let owned = coded::Owned::<Hidden, Intermediate>::SIZE;
        let mut size = owned;
        while 8 * size * 4 > 7168 || !owned.is_multiple_of(size) {
            size -= 8;
        }
        size
    };
}

impl Held {
    /// The tanh approximation of GELU, `x / 2 * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`: the
    /// polynomial and its tanh in one pass, whose stash holds `x`. Eight rows a pass, whose registers
    /// hold a part of their outputs.
    #[inline]
    fn gelu(device: &mut Device, live: Live<(), Batch>, rows: &Factor) -> Factor {
        const SLOPE: f32 = 0.797_884_6;
        type Parts = m![{ Outputs } / Held];
        type Own = m![Intermediate % Held];
        type Values = m![Batch % 8, Intermediate % Held];
        type Place = m![
            Batch / 8 = 1 #{!} (Batch / 8),
            Batch % 8,
            { Parts } = 1 #{!} ({ Parts }),
            { Own }
        ];
        let mut activated = alloc::<Factor>();
        for at in 0..live.count::<Eight>() {
            #[unroll]
            for part in 0..<Parts as M>::SIZE {
                let x = rows
                .view()
                .tile::<m![Batch / 8], 1, m![Batch / 8 = 1 # (Batch / 8), Batch % 8, { Outputs }]>(
                    at,
                )
                .tile::<Parts, 1, m![
                    Batch / 8 = 1 # (Batch / 8), Batch % 8, { Parts } = 1 # ({ Parts }), { Own }
                ]>(part);
                let held = contramap::<
                    VrfTensor<f32, Chip, FactorCluster, FactorSlices, Values>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(device, x.clone());
                let tanh = map(
                    &mut *device,
                    Map::<DmTensor<f32, Chip, FactorCluster, FactorSlices, Values>>::on(|x| {
                        x.stash()
                            .mul(Stash)
                            .mul_add(const { 0.044_715 * SLOPE }, SLOPE)
                            .mul1(&held)
                            .tanh()
                    }),
                    x,
                );
                map(
                    &mut *device,
                    Map::<
                        DmTensor<bf16, Chip, FactorCluster, FactorSlices, Place>,
                        Packets<m![Batch % 8, { Own } / 8], m![{ Own } % 8]>,
                    >::fours(|tanh| tanh.add(1.0_f32).mul(&held).mul1(0.5_f32)),
                    (
                        tanh.view(),
                        activated
                            .view_mut()
                            .tile::<m![Batch / 8], 1, m![
                                Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, { Outputs }
                            ]>(at)
                            .tile::<Parts, 1, Place>(part),
                    ),
                );
            }
        }
        activated
    }
}

/// The outputs of the gate and of its factor.
type Factor = Projected<Hidden, Intermediate, Batch>;
type FactorCluster = coded::Clusters<Intermediate>;
type FactorSlices = coded::Reduced<Hidden, Intermediate>;
type Outputs = m![Intermediate % ({ Symbol<coded::Owned<Hidden, Intermediate>> })];

impl SlidingLayer {
    /// A sliding layer, whose keys and values have a projection each.
    #[inline]
    fn run(
        &self,
        device: &mut Device,
        live: Live<(), Batch>,
        hidden: Spread<Hidden>,
        context: &Context<'_, SlidingPass, sliding::Head, sliding::Windows>,
        cache: &mut Blocks<sliding::Heads, sliding::Head>,
    ) -> Spread<Hidden> {
        let Projection {
            q_proj: query,
            k_proj: key,
            v_proj: value,
        } = &self.layer.self_attn.qkv.projection;
        let (Together(q), Together(k), Together(v)) = (
            &query.heads.projection,
            &key.heads.projection,
            &value.heads.projection,
        );
        let first = dense::Contraction::land(device, &q.weight.tensor);
        let rows = normed(device, live, &self.layer.input_layernorm, &hidden);
        let staged = stage(device, live, &rows);
        let second = dense::Contraction::land(device, &k.weight.tensor);
        let queries = through(device, live, (q, first), &staged);
        let staged = staged.share();
        let third = dense::Contraction::land(device, &v.weight.tensor);
        let keys = through(device, live, (k, second), &staged);
        let staged = staged.share();
        let values = through(device, live, (v, third), &staged);
        let (mut asked, mut kept) = (
            alloc::<Stored<_, _>>(),
            (alloc::<Stored<_, _>>(), alloc::<Stored<_, _>>()),
        );
        for wave in 0..live.count::<Sixteen>() {
            let heads = whole(device, &queries, wave);
            let heads = normalize(device, &heads, &query.norm);
            let heads = turn(device, heads, &context.turns, wave);
            place::<Queries, _>(device, &heads, &mut asked, wave);
            let heads = whole(device, &keys, wave);
            let heads = normalize(device, &heads, &key.norm);
            let heads = turn(device, heads, &context.turns, wave);
            place::<sliding::Heads, _>(device, &heads, &mut kept.0, wave);
            let heads = whole(device, &values, wave);
            let heads = normalize_unit(device, &heads);
            place::<sliding::Heads, _>(device, &heads, &mut kept.1, wave);
        }
        attend_and_feed::<_, _, _, _, _, sliding::Groups, _, _, _, _>(
            device,
            live,
            self,
            hidden,
            (asked, kept),
            context,
            cache,
        )
    }
}

impl FullLayer {
    /// A full layer, whose keys and values are the rows of one projection.
    #[inline]
    fn run(
        &self,
        device: &mut Device,
        live: Live<(), Batch>,
        hidden: Spread<Hidden>,
        context: &Context<'_, FullPass, full::Rotated, full::Windows>,
        cache: &mut Blocks<full::Heads, full::Head>,
    ) -> Spread<Hidden> {
        let Projection {
            q_proj: query,
            k_proj: key,
            v_proj: ByKey(_),
        } = &self.layer.self_attn.qkv.projection;
        let (Together(q), Together(k)) = (&query.heads.projection, &key.heads.projection);
        let first = dense::Contraction::land(device, &q.weight.tensor);
        let rows = normed(device, live, &self.layer.input_layernorm, &hidden);
        let staged = stage(device, live, &rows);
        let second = dense::Contraction::land(device, &k.weight.tensor);
        let queries = through(device, live, (q, first), &staged);
        let staged = staged.share();
        let keys = through(device, live, (k, second), &staged);
        let (mut asked, mut kept) = (
            alloc::<Stored<_, _>>(),
            (alloc::<Stored<_, _>>(), alloc::<Stored<_, _>>()),
        );
        for wave in 0..live.count::<Sixteen>() {
            let heads = whole(device, &queries, wave);
            let heads = normalize(device, &heads, &query.norm);
            let heads = turn(device, heads, &context.turns, wave);
            place::<Queries, _>(device, &heads, &mut asked, wave);
            let heads = whole(device, &keys, wave);
            let turned = normalize(device, &heads, &key.norm);
            let turned = turn(device, turned, &context.turns, wave);
            place::<full::Heads, _>(device, &turned, &mut kept.0, wave);
            let heads = normalize_unit(device, &heads);
            place::<full::Heads, _>(device, &heads, &mut kept.1, wave);
        }
        attend_and_feed::<_, _, _, _, _, full::Groups, _, _, _, _>(
            device,
            live,
            self,
            hidden,
            (asked, kept),
            context,
            cache,
        )
    }
}

fn history<'i, P: AxisName, Windows: AxisName>(
    reads: &'i Reads<Windows, Batch>,
    longest: &'i HbmTensor<i32, Chip, m![Batch / P]>,
) -> History<'i, Batch, P, Windows> {
    History {
        blocks: &reads.blocks,
        lengths: &reads.lengths,
        bias: &reads.bias,
        longest,
    }
}

/// The rows of a layer from its heads on: every live row's key and value stored before any row
/// attends, then the two branches added to their residuals.
#[inline]
fn attend_and_feed<Qkv, Position, Attend, Width, KvHeads, Groups, Head, P, Rotated, Windows>(
    device: &mut Device,
    live: Live<(), Batch>,
    ScaledLayer {
        layer,
        layer_scalar: scale,
    }: &Layer<Qkv, Position, Attend, Project<Width, Hidden>>,
    hidden: Spread<Hidden>,
    (queries, (keys, values)): (
        Stored<Queries, Head>,
        (Stored<KvHeads, Head>, Stored<KvHeads, Head>),
    ),
    context: &Context<'_, P, Rotated, Windows>,
    cache: &mut Blocks<KvHeads, Head>,
) -> Spread<Hidden>
where
    Width: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    P: AxisName,
    Rotated: AxisName,
    Windows: AxisName,
{
    const {
        assert!(KvHeads::SIZE * Groups::SIZE == Queries::SIZE);
        assert!(Queries::SIZE * Head::SIZE == Width::SIZE)
    };
    let Together(output) = &layer.self_attn.o_proj;
    let landed = dense::Contraction::land(device, &output.weight.tensor);
    context.store(device, live, cache, (&keys, &values));
    let queries: HbmTensor<bf16, Chip, m![Batch, KvHeads, Groups, Head]> = queries.relabel();
    let attended = scaled_dot_product_attention(
        device,
        (live, &queries, &*cache, &context.history, F32::<UNSCALED>),
    );
    let attended: Rows<Width> = attended.relabel();
    let staged = stage(device, live, &attended);
    let branch = linear(
        device,
        (live.with(&staged), (&output.weight.tensor, landed), &()),
    );
    let branch = unstage::<Width, Hidden>(device, live, &branch);
    let rows = spread(device, live, &branch);
    let branch = layer.post_attention_layernorm.forward(&mut *device, &rows);
    // Both are streamed: 64 rows of a slice's features fill its registers.
    let hidden: Spread<Hidden> = zip_with(
        device,
        ZipWith::<Spread<Hidden>, Interleave<m![Batch], m![Hidden % ({ Chunk<Hidden> }) / 8]>>::on(
            |pair| pair.zip_add(),
        ),
        (hidden.view(), branch.view()),
    );

    let Together(gate) = &layer.mlp.gate_proj;
    let Together(up) = &layer.mlp.up_proj;
    let Together(down) = &layer.mlp.down_proj;
    let first = gate.land(device);
    let normed = (layer.pre_feedforward_layernorm).forward(&mut *device, &hidden);
    let rows = quantize(device, (live, &normed, &gate.extra.1, PhantomData::<Batch>));
    let rows: Rows<Hidden> = Store.forward(&mut *device, (&rows, live));
    let staged = coded::Part::stage(device, live, &rows);
    let gated = gate.project(device, live, first, &staged);
    let second = up.land(device);
    let gated = Held::gelu(device, live, &gated);
    let raised = up.project(device, live, second, &staged);
    let product = {
        type Eights = m![Batch / 8 = 1 # (Batch / 8), Batch % 8, { Outputs }];
        type Place = m![Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, { Outputs }];
        let mut product = alloc::<Factor>();
        for at in 0..live.count::<Eight>() {
            zip_with(
                &mut *device,
                ZipWith::<
                    DmTensor<bf16, Chip, FactorCluster, FactorSlices, Place>,
                    Interleave<m![Batch % 8, { Outputs } / 16], m![{ Outputs } % 16 / 8]>,
                >::on(|pair| pair.zip_mul()),
                (
                    gated.view().tile::<m![Batch / 8], 1, Eights>(at),
                    raised.view().tile::<m![Batch / 8], 1, Eights>(at),
                    product.view_mut().tile::<m![Batch / 8], 1, Place>(at),
                ),
            );
        }
        product
    };
    let third = down.land(device);
    let rows = quantize(
        device,
        (live, &product, &down.extra.1, PhantomData::<Eight>),
    );
    let rows = coded::Height::<Hidden, Intermediate>::store(device, live, &rows);
    let staged = coded::Part::stage(device, live, &rows);
    let branch = down.project(device, live, third, &staged);
    let branch = coded::Height::store(device, live, &branch);
    let branch = spread(device, live, &branch);
    let branch = layer
        .post_feedforward_layernorm
        .forward(&mut *device, &branch);
    // `(hidden + branch) * scale`, rounded once; the residuals of 32 rows fill half a slice's registers.
    type Cluster = normalization::Cluster;
    type Slices = normalization::FeatureSlices<Hidden>;
    type Part = m![Hidden % ({ Chunk<Hidden> })];
    type Tile = m![Batch / 32 = 1 # (Batch / 32), Batch % 32, { Part }];
    type Place = m![Batch / 32 = 1 #{!} (Batch / 32), Batch % 32, { Part }];
    let factor =
        contramap::<DmTensor<f32, Chip, Cluster, Slices, m![1 # 8]>, { Transport::Tdma }, (), _>(
            device, &scale.0,
        );
    let factor =
        contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
            device, &factor,
        );
    let mut sum = alloc::<Spread<Hidden>>();
    for at in 0..live.count::<live::Rows<32>>() {
        let held = contramap::<
            VrfTensor<f32, Chip, Cluster, Slices, m![Batch % 32, { Part }]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, hidden.view().tile::<m![Batch / 32], 1, Tile>(at));
        map(
            &mut *device,
            Map::<
                DmTensor<bf16, Chip, Cluster, Slices, Place>,
                Packets<m![Batch % 32, { Part } / 8], m![{ Part } % 8]>,
            >::fours(|branch| branch.add(&held).mul(&factor)),
            (
                branch.view().tile::<m![Batch / 32], 1, Tile>(at),
                sum.view_mut().tile::<m![Batch / 32], 1, Place>(at),
            ),
        );
    }
    sum
}

/// The live rows in the feature slices, eight a transfer.
#[inline]
fn spread<W: AxisName>(device: &mut Device, live: Live<(), Batch>, rows: &Rows<W>) -> Spread<W> {
    let mut spread = alloc::<Spread<W>>();
    for at in 0..live.count::<Eight>() {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                eight(rows, at),
                spread.view_mut().tile::<m![Batch / 8], 1, m![
                    Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, W % ({ Chunk<W> })
                ]>(at),
            ),
        );
    }
    spread
}

/// Rows `8 * at..` of a launch.
#[inline]
fn eight<W: AxisName>(
    rows: &Rows<W>,
    at: usize,
) -> HbmTensorView<'_, bf16, Chip, m![Batch / 8 = 1 # (Batch / 8), Batch % 8, W]> {
    rows.view().tile::<m![Batch / 8], 1, _>(at)
}

/// The rows through `norm`, stored for the projections that read them in parts.
#[inline]
fn normed(
    device: &mut Device,
    live: Live<(), Batch>,
    norm: &RmsNorm<Hidden>,
    rows: &Spread<Hidden>,
) -> Rows<Hidden> {
    let normed = norm.forward(&mut *device, rows);
    Store.forward(device, (&normed, live))
}

/// The live rows in every output owner's slices of a BF16 projection.
#[inline]
fn stage<I: AxisName, O: AxisName>(
    device: &mut Device,
    live: Live<(), Batch>,
    rows: &Rows<I>,
) -> Staged<I, O, Batch> {
    Staged::of(device, live, |at| eight(rows, at))
}

/// The live rows through a BF16 projection, stored.
#[inline]
fn through<I: AxisName, O: AxisName>(
    device: &mut Device,
    live: Live<(), Batch>,
    (projection, landed): (&Linear<Weight<I, O>>, dense::Landed<I, O>),
    staged: &Staged<I, O, Batch>,
) -> Rows<O> {
    let projected = linear(
        &mut *device,
        (live.with(staged), (&projection.weight.tensor, landed), &()),
    );
    unstage::<I, O>(device, live, &projected)
}

/// The live rows of a BF16 projection as a launch holds them, eight a transfer.
#[inline]
fn unstage<I: AxisName, O: AxisName>(
    device: &mut Device,
    live: Live<(), Batch>,
    projected: &dense::Result<I, O, Batch>,
) -> Rows<O> {
    let mut rows = alloc::<Rows<O>>();
    for at in 0..live.count::<Eight>() {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                dense::Contraction::group(projected, at),
                rows.view_mut()
                    .tile::<m![Batch / 8], 1, m![Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, O]>(at),
            ),
        );
    }
    rows
}

/// Rows `16 * wave..` as heads, each whole in one slice.
#[inline]
fn whole<Count: AxisName, Width: AxisName, Head: AxisName>(
    device: &mut Device,
    rows: &Rows<Width>,
    wave: usize,
) -> Heads<Count, Head> {
    const { assert!(Count::SIZE * Head::SIZE == Width::SIZE) };
    let heads = rows.view().relabel::<Chip, m![Batch, Count, Head]>();
    contramap::<Heads<Count, Head>, { Transport::Tdma }, (), _>(
        device,
        heads
            .tile::<m![Batch / 16], 1, m![Batch / 16 = 1 # (Batch / 16), Batch % 16, Count, Head]>(
                wave,
            ),
    )
}

/// Heads as rows `16 * wave..` of a launch in HBM.
#[inline]
fn place<Count: AxisName, Head: AxisName>(
    device: &mut Device,
    heads: &Heads<Count, Head>,
    rows: &mut Stored<Count, Head>,
    wave: usize,
) {
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            heads.view(),
            rows.view_mut().tile::<m![Batch / 16], 1, m![
                Batch / 16 = 1 #{!} (Batch / 16), Batch % 16, Count, Head
            ]>(wave),
        ),
    );
}

/// The heads normed by the learned gain of `norm`, as attention reads them.
#[inline]
fn normalize<Count: AxisName, Head: AxisName>(
    device: &mut Device,
    heads: &Heads<Count, Head>,
    norm: &RmsNorm<Head>,
) -> Heads<Count, Head> {
    type Gain<Count, Head> = DmTensor<bf16, Chip, HeadCluster, HeadSlices<Count>, m![Head]>;
    let gain = &norm.weight.tensor;
    let gain = contramap::<Gain<Count, Head>, { Transport::Tdma }, (), _>(device, gain);
    RmsNorm::<Head, F32<EPSILON>, Chip, ()>::new(()).forward(device, (heads, &gain))
}

/// The heads normed without a gain.
#[inline]
fn normalize_unit<Count: AxisName, Head: AxisName>(
    device: &mut Device,
    heads: &Heads<Count, Head>,
) -> Heads<Count, Head> {
    type Eights<Head> = Packets<m![1, Head / 8], m![Head % 8]>;
    let squares = reduce(
        device,
        Reduce::<{ ReduceOp::Sum }, HeadValues<Count>, Along<Head, Eights<Head>, m![1]>>::on(
            |x| x.fours().square(),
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
            VrfTensor<f32, Chip, HeadCluster, HeadSlices<Count>, m![1, 1 # 8]>,
            Packets<m![1], m![1 # 8]>,
            { Tu::Sub },
        >::on(|square| square.first().rsqrt().pad()),
        squares.view(),
    );
    map(
        device,
        Map::<Heads<Count, Head>, Eights<Head>>::fours(|x| x.mul(&inverse)),
        heads.view(),
    )
}

/// A launch's rotations beside every head: of each output half, what each input half gives.
#[inline]
fn turns<Rotated: AxisName>(
    device: &mut Device,
    rotation: &Rotation<Rotated, Chip, Batch>,
) -> Turns<Rotated> {
    let mut turns = alloc::<Turns<_>>();
    let mut land = |device: &mut Device, rows: &Rows<Rotated>, half: usize| {
        let rows = rows
            .view()
            .relabel::<Chip, m![Batch, Turned, Rotated % (Rotated / 2)]>();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                rows,
                turns.view_mut().tile::<m![Half], 1, m![
                    Batch / 16, Turned, Half = 1 #{!} 2, Rotated % (Rotated / 2)
                ]>(half),
            ),
        );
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
    wave: usize,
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
    type Clusters = HeadCluster;
    type Slices<Count> = HeadSlices<Count>;
    type Halves<Side, Head, Rotated> = m![Side, { Part<Head, Rotated> }, { Angle<Rotated> }];
    type First<Head, Rotated> =
        m![Turned, { Part<Head, Rotated> } = 1 #{!} (Head / Rotated), { Angle<Rotated> }];
    // SAFETY: every slice of a row holds the row's rotation, so any partition names it.
    let turns = unsafe {
        turns
            .view()
            .reshape::<Chip, Clusters, Slices<Count>, m![Batch / 16, { Pairs<Rotated> }]>()
    }
    .tile::<m![Batch / 16], 1, m![Batch / 16 = 1 # (Batch / 16), { Pairs<Rotated> }]>(wave);
    let turns = contramap::<
        VrfTensor<f32, Chip, Clusters, Slices<Count>, Pairs<Rotated>>,
        { Transport::Direct(Tu::Sub) },
        Order<Rotated>,
        _,
    >(device, turns);
    let halves = heads
        .view()
        .relabel::<Chip, Clusters, Slices<Count>, Halves<Half, Head, Rotated>>();
    let products = map(
        device,
        Map::<DmTensor<bf16, Chip, Clusters, Slices<Count>, Pairs<Rotated>>, Order<Rotated>>::fours(
            |x| x.mul(&turns),
        ),
        halves.tile::<Part<Head, Rotated>, 1, m![
            Half, { Part<Head, Rotated> } = 1 # (Head / Rotated), { Angle<Rotated> }
        ]>(0),
    );
    let turned = heads
        .view_mut()
        .relabel::<Chip, Clusters, Slices<Count>, Halves<Turned, Head, Rotated>>();
    zip_with(
        device,
        ZipWith::<
            DmTensor<bf16, Chip, Clusters, Slices<Count>, First<Head, Rotated>>,
            Unzip<Half, m![Turned], m![{ Angle<Rotated> } / 16], 16>,
        >::on(|halves| halves.zip_add()),
        (
            products.view(),
            turned.tile::<Part<Head, Rotated>, 1, First<Head, Rotated>>(0),
        ),
    );
    heads
}
