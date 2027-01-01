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
//! - Rows attend as many a pass as their KV heads fill the slices, a head's window split over the
//!   slices they leave it. Every live row's key and value is stored before any row attends, so the
//!   rows of one prompt read each other.
//! - A weight tile and a window issue before the work of the one before them, so they arrive
//!   meanwhile.
//! - A branch is added to its residual and the sum scaled by the layer's scalar in one pass, which
//!   rounds once where the tree's walk rounds twice.

use super::{
    Batch, ByKey, Caches, FULL, FullLayer, FullPass, Gemma4ForCausalLM, Hidden, Intermediate, Keys,
    Layer, Layers, Operands, Project, Quantized, Queries, Reads, SLIDING, ScaledEmbedding,
    ScaledLayer, SlidingLayer, SlidingPass, Tokens, full, sliding,
};
use crate::functional::attention::table::BlockIndex;
use crate::functional::normalization::{self, EPSILON};
use crate::functional::quantization::nvfp4::{Group, Layout};
use crate::functional::rotary::Rotation;
use crate::models::decoder::Input;
use crate::modules::attention::Projection;
use crate::modules::indexing::{ByteOffset, Gather, Scatter, Store};
use crate::modules::language::{Backbone, Normalized, Readout};
use crate::modules::normalization::RmsNorm;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::SwitchConfig;
use crate::primitives::hardware::engine::SLICES;
use crate::primitives::order::{self, Lanes as _, Looked, Packets};
use crate::primitives::reduce::{Along, Down};
use crate::primitives::stage::Stash;
use crate::primitives::tag::{self, Guard};
use crate::primitives::zip_with::{Interleave, Unzip};
use crate::primitives::{
    Contract, Lengths, Map, Reduce, Transport, ZipWith, contract, contramap, flat_map, map, reduce,
    zip_with,
};
use crate::tensor::cache::{Block, Blocks, KeyValue};
use crate::tensor::layout::{Eight, Sixteen};
use crate::tensor::live::{self, Live};
use crate::tensor::quantization::{InputScales, TensorScale};
use crate::tensor::{Chip, alloc, dm, hbm, prelude::*, scalar::F32, view};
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
        let live = Live::<(), Batch>::read(&input.live);
        let own = Context {
            turns: turns(device, &input.attention.rotation.sliding),
            reads: &input.attention.sliding,
        };
        let global = Context {
            turns: turns(device, &input.attention.rotation.full),
            reads: &input.attention.full,
        };
        let Gemma4ForCausalLM(Readout(
            Normalized {
                body:
                    Backbone {
                        embed_tokens: ScaledEmbedding { table, scale },
                        layers,
                    },
                norm,
            },
            head,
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

/// What the layers of one kind read of a launch: each row's rotation, and where it stands in their
/// caches.
struct Context<'i, P: AxisName, Rotated: AxisName, Windows: AxisName> {
    turns: Turns<Rotated>,
    reads: &'i Reads<Windows, P>,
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
        Scatter.forward(device, (cache, (&self.reads.slots, live), &tokens));
    }

    /// The live rows attended over their histories, a pass after another: a pass's first window issues
    /// under the last of the pass before.
    #[inline]
    fn attend<KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
        &self,
        device: &mut Device,
        live: Live<(), Batch>,
        queries: &HbmTensor<bf16, Chip, m![Batch, KvHeads, Groups, Head]>,
        cache: &Blocks<KvHeads, Head>,
    ) -> HbmTensor<bf16, Chip, m![Batch, KvHeads, Groups, Head]> {
        // The queries of a pass, a copy for each shard.
        let query = |device: &mut Device, pass: usize| {
            let query = contramap::<
                DmTensor<bf16, Chip, PassCluster<P>, Copies<P, KvHeads>, m![Groups, Head]>,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                view::tile::<
                    m![Batch / P],
                    1,
                    m![
                        { At<P> }, Batch % P, KvHeads, Groups, Head
                    ],
                    _,
                >(queries.view(), pass),
            );
            view::relabel::<Sharded<bf16, P, KvHeads, m![Groups, Head]>, _>(query)
        };
        let passes = live.count::<P>();
        let mut attended = hbm();
        let mut asked = query(device, 0);
        let mut first = self.window::<KvHeads, Groups, Head>(device, (0, 0), cache);
        for pass in 0..passes {
            let rest = {
                let mut longest: HbmTensor<i32, Chip, m![1]> = hbm();
                contramap::<_, { Transport::Tdma }, (), _>(
                    device,
                    (
                        view::tile::<m![Batch / P], 1, At<P>, _>(self.reads.longest.view(), pass),
                        longest.view_mut(),
                    ),
                );
                longest.extent::<m![Windows]>()
            };
            // After the last pass comes its own last window, which holds blocks only where the table is
            // full: a row of a later pass may name no block.
            let after = (pass + 1).min(passes - 1);
            let empty = (1 + pass - after) * const { Windows::SIZE - 1 };
            let following = |device: &mut Device, at: usize| {
                let beyond = at + 1 - (at + 1).min(rest);
                let (pass, at) = (
                    pass + beyond * (after - pass),
                    (1 - beyond) * (at + 1) + beyond * empty,
                );
                self.window::<KvHeads, Groups, Head>(device, (pass, at), cache)
            };
            let mut next = following(device, 0);
            let mut share = first.weigh(device, &asked);
            for at in 0..rest {
                let held = next;
                next = following(device, at + 1);
                let other = held.weigh(device, &asked);
                share = share.fold(device, &other);
            }
            let heads = share.merge(device);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    heads.view(),
                    view::tile::<
                        m![Batch / P],
                        1,
                        m![
                            Batch / P = 1 #{!} (Batch / P), Batch % P, KvHeads, Groups, Head
                        ],
                        _,
                    >(attended.view_mut(), pass),
                ),
            );
            asked = query(device, after);
            first = next;
        }
        attended
    }

    /// Issues window `.1` of pass `.0`. The rows of a pass read their windows together: one whose
    /// history ends before the longest gathers nothing in the later, whose mask leaves it no share.
    #[inline]
    fn window<KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
        &self,
        device: &mut Device,
        (pass, at): (usize, usize),
        cache: &Blocks<KvHeads, Head>,
    ) -> Window<P, KvHeads, Groups, Head> {
        let Reads {
            blocks,
            lengths,
            bias,
            ..
        } = self.reads;
        let mut named: HbmTensor<i32, Chip, m![Batch % P, BlockIndex]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![Windows],
                    1,
                    m![
                        { At<P> }, Batch % P, Windows = 1 # Windows, BlockIndex
                    ],
                    _,
                >(
                    view::tile::<
                        m![Batch / P],
                        1,
                        m![
                            { At<P> }, Batch % P, Windows, BlockIndex
                        ],
                        _,
                    >(blocks.view(), pass),
                    at,
                ),
                named.view_mut(),
            ),
        );
        let mut count: HbmTensor<i32, Chip, m![Batch % P]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<m![Windows], 1, m![{ At<P> }, Batch % P, Windows = 1 # Windows], _>(
                    view::tile::<m![Batch / P], 1, m![{ At<P> }, Batch % P, Windows], _>(
                        lengths.view(),
                        pass,
                    ),
                    at,
                ),
                count.view_mut(),
            ),
        );
        let tokens = flat_map::<
            DmTensor<
                bf16,
                Chip,
                PassCluster<P>,
                m![KvHeads, Batch % (P / 2), BlockIndex / ({ Symbol<ShardBlocks<P, KvHeads>> })],
                m![KeyValue, BlockIndex % ({ Symbol<ShardBlocks<P, KvHeads>> }), Block, Head],
            >,
            (),
            _,
        >(
            device,
            (
                &cache.tokens,
                &named,
                Lengths::<m![BlockIndex], _, true>::new(&count, 0),
            ),
        );
        let bias = contramap::<
            Sharded<f32, P, KvHeads, m![Groups, { Own<P, KvHeads> }]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::tile::<
                m![Windows],
                1,
                m![
                    { At<P> }, Batch % P, Windows = 1 # Windows, Keys
                ],
                _,
            >(
                view::tile::<m![Batch / P], 1, m![{ At<P> }, Batch % P, Windows, Keys], _>(
                    bias.view(),
                    pass,
                ),
                at,
            ),
        );
        Window {
            tokens: view::relabel(tokens),
            bias,
        }
    }
}

/// The keys of a window that one slice holds: the KV heads of the rows of a pass fill the slices.
#[derive(Clone, Debug)]
struct ShardKeys<P, KvHeads>(PhantomData<(P, KvHeads)>);

impl<P: AxisName, KvHeads: AxisName> AxisName for ShardKeys<P, KvHeads> {
    const NAME: Ident = Ident::new("ShardKeys");
    const SIZE: usize = Keys::SIZE / Split::<P, KvHeads>::SIZE;
}

/// The cache blocks of [`ShardKeys`].
#[derive(Clone, Debug)]
struct ShardBlocks<P, KvHeads>(PhantomData<(P, KvHeads)>);

impl<P: AxisName, KvHeads: AxisName> AxisName for ShardBlocks<P, KvHeads> {
    const NAME: Ident = Ident::new("ShardBlocks");
    const SIZE: usize = ShardKeys::<P, KvHeads>::SIZE / Block::SIZE;
}

/// The slices a KV head's window spreads over.
#[derive(Clone, Debug)]
struct Split<P, KvHeads>(PhantomData<(P, KvHeads)>);

impl<P: AxisName, KvHeads: AxisName> AxisName for Split<P, KvHeads> {
    const NAME: Ident = Ident::new("Split");
    const SIZE: usize = 2 * SLICES / (P::SIZE * KvHeads::SIZE);
}

type At<P> = m![Batch / P = 1 # (Batch / P)];
type PassCluster<P> = m![Batch % P / (P / 2)];
type Own<P, KvHeads> = m![Keys % ({ Symbol<ShardKeys<P, KvHeads>> })];
type Shards<P, KvHeads> = m![KvHeads, Batch % (P / 2), Keys / ({ Symbol<ShardKeys<P, KvHeads>> })];
type Copies<P, KvHeads> = m![KvHeads, Batch % (P / 2), { Symbol<Split<P, KvHeads>> }];
type Sharded<D, P, KvHeads, E> = DmTensor<D, Chip, PassCluster<P>, Shards<P, KvHeads>, E>;
type Operand<P, KvHeads, E> = VrfTensor<f32, Chip, PassCluster<P>, Shards<P, KvHeads>, E>;
/// A statistic of each query head of a shard in registers.
type Statistic<P, KvHeads, Groups> = Operand<P, KvHeads, m![Groups, 1 # 8]>;

/// One window of a pass: the keys and values of each row's blocks, and their mask.
struct Window<P: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName> {
    tokens: Sharded<bf16, P, KvHeads, m![KeyValue, { Own<P, KvHeads> }, Head]>,
    bias: Sharded<f32, P, KvHeads, m![Groups, { Own<P, KvHeads> }]>,
}

/// What the keys of each shard give: their part of the values, and the log-sum-exp that weighs it.
struct Share<P: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName> {
    values: Sharded<f32, P, KvHeads, m![Groups, Head]>,
    mass: Sharded<f32, P, KvHeads, m![Groups, 1 # 8]>,
}

/// The tag of a mass that is no negative infinity: a shard that holds keys.
const PRESENT: Guard = Guard::clear(0);
/// The least divisor of a softmax, which an empty shard has.
const LEAST: f32 = 1e-6;

impl<P: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Window<P, KvHeads, Groups, Head>
{
    /// The queries' softmax over the keys of each shard alone, so no score leaves its slice.
    #[inline]
    fn weigh(
        &self,
        device: &mut Device,
        query: &Sharded<bf16, P, KvHeads, m![Groups, Head]>,
    ) -> Share<P, KvHeads, Groups, Head> {
        type Pairs<P, KvHeads, Groups> = m![Groups, { Own<P, KvHeads> }];
        type Eights<P, KvHeads, Groups> =
            Packets<m![Groups, { Own<P, KvHeads> } / 8], m![{ Own<P, KvHeads> } % 8]>;
        type Scores<D, P, KvHeads, Groups> = Sharded<D, P, KvHeads, Pairs<P, KvHeads, Groups>>;
        let half = |at: usize| {
            view::tile::<m![KeyValue], 1, m![KeyValue = 1 # 2, { Own<P, KvHeads> }, Head], _>(
                self.tokens.view(),
                at,
            )
        };
        // Both reads of the window come first, so the next may land in its place under the rest.
        let keys = contramap::<
            TrfTensor<
                bf16,
                Chip,
                PassCluster<P>,
                Shards<P, KvHeads>,
                m![{ Own<P, KvHeads> } % 8],
                m![{ Own<P, KvHeads> } / 8, Head],
            >,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, half(0));
        // Four channel groups of the same keys in turn: the rows of consecutive keys start in one bank,
        // and 64 reads of one bank in a row would hold the pass behind every transfer in flight.
        let values = contramap::<
            Sharded<bf16, P, KvHeads, m![Head, { Own<P, KvHeads> }]>,
            { Transport::Te(Tu::Main) },
            Packets<
                m![Head / 32, { Own<P, KvHeads> } / 4, Head % 32 / 8, { Own<P, KvHeads> } % 4],
                m![Head % 8 # 16],
                order::Turned<
                    m![Head / 32, { Own<P, KvHeads> } / 4, Head % 32 / 8, Head % 8],
                    m![{ Own<P, KvHeads> } % 4],
                >,
            >,
            _,
        >(device, half(1));
        // Every bit of a visible key and none of a masked one, whose bias is then negative infinity.
        let mask = map(
            &mut *device,
            Map::<
                Operand<P, KvHeads, Pairs<P, KvHeads, Groups>>,
                Eights<P, KvHeads, Groups>,
            >::tagged([Cmp::Equal(0.0_f32); 4], |x| {
                x.and(0.0_f32)
                    .or(tag::imm(Guard::set(0), f32::from_bits(u32::MAX)))
            }),
            self.bias.view(),
        );
        let bias = map(
            &mut *device,
            Map::<
                Operand<P, KvHeads, Pairs<P, KvHeads, Groups>>,
                Eights<P, KvHeads, Groups>,
            >::tagged([Cmp::Equal(0.0_f32); 4], |x| {
                x.and(0.0_f32)
                    .or(tag::imm(Guard::clear(0), f32::NEG_INFINITY))
            }),
            self.bias.view(),
        );
        let scores = contract(
            &mut *device,
            Contract::<
                Scores<f32, P, KvHeads, Groups>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![Groups, Head / 16], m![Head % 16]>,
                    Packets<m![Groups, Head / 32, { Own<P, KvHeads> } / 8], m![Head % 32]>,
                    Packets<m![Groups, { Own<P, KvHeads> } / 8], m![1]>,
                    Packets<m![Groups, { Own<P, KvHeads> } / 8], m![{ Own<P, KvHeads> } % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| x.plain().and(&mask).plus(&bias)),
            (query.view(), &keys, ()),
        );
        let top: Statistic<P, KvHeads, Groups> = reduce(
            &mut *device,
            Reduce::<
                { ReduceOp::Max },
                Statistic<P, KvHeads, Groups>,
                Along<Keys, Eights<P, KvHeads, Groups>, m![Groups]>,
            >::on(|x| x.fours(), |top| top.pad()),
            scores.view(),
        );
        let weights: Scores<f32, P, KvHeads, Groups> = zip_with(
            &mut *device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .fp(|x| x.sub(tag::reg(PRESENT, top)).exp())
            }),
            (scores.view(), &top),
        );
        let sum = reduce(
            &mut *device,
            Reduce::<
                { ReduceOp::Sum },
                Sharded<f32, P, KvHeads, m![Groups, 1 # 8]>,
                Along<Keys, Eights<P, KvHeads, Groups>, m![Groups]>,
            >::on(|x| x.fours(), |sum| sum.pad().plus(LEAST)),
            weights.view(),
        );
        let total = operand(device, &sum);
        let mass = zip_with(
            &mut *device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                x.plain().first().ln().add(top).pad()
            }),
            (sum.view(), &top),
        );
        // A weight is the BF16 nearest to it and the BF16 residual of that rounding.
        let high: Scores<bf16, P, KvHeads, Groups> = map(
            &mut *device,
            Map::<DmTensor<bf16, _, _, _, _>>::cast(),
            weights.view(),
        );
        let rounded = contramap::<
            Operand<P, KvHeads, Pairs<P, KvHeads, Groups>>,
            { Transport::Direct(Tu::Sub) },
            Packets<
                m![Groups, { Own<P, KvHeads> } / 8],
                m![{ Own<P, KvHeads> } % 8],
                m![{ Own<P, KvHeads> } % 8],
                m![Groups, { Own<P, KvHeads> } / 16],
                m![{ Own<P, KvHeads> } % 16],
            >,
            _,
        >(device, high.view());
        let low: Scores<bf16, P, KvHeads, Groups> = zip_with(
            &mut *device,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, rounded| {
                x.plain().fp(|x| x.sub(rounded))
            }),
            (weights.view(), &rounded),
        );
        let values = contramap::<
            TrfTensor<
                bf16,
                Chip,
                PassCluster<P>,
                Shards<P, KvHeads>,
                m![Head % 8],
                m![Head / 8, { Own<P, KvHeads> }],
            >,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, values.view());
        let weighted = |device: &mut Device, weights: &Scores<bf16, P, KvHeads, Groups>| {
            contract(
                device,
                Contract::<
                    Sharded<f32, P, KvHeads, m![Groups, Head]>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<m![Groups, { Own<P, KvHeads> } / 16], m![{ Own<P, KvHeads> } % 16]>,
                        Packets<
                            m![Groups, { Own<P, KvHeads> } / 16, Head / 8],
                            m![{ Own<P, KvHeads> } % 16],
                        >,
                        Packets<m![Groups, Head / 8], m![1]>,
                        Packets<m![Groups, Head / 8], m![Head % 8]>,
                    >,
                >::then(LaneMode::Interleaved, |x| x.plain().fp(|x| x.div(&total))),
                (weights.view(), &values, ()),
            )
        };
        let (high, low) = (weighted(device, &high), weighted(device, &low));
        let values =
            zip_with(
                device,
                ZipWith::<
                    Sharded<f32, P, KvHeads, m![Groups, Head]>,
                    Interleave<m![Groups, Head / 8]>,
                >::on(|pair| pair.zip_add()),
                (high.view(), low.view()),
            );
        Share { values, mass }
    }
}

impl<P: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Share<P, KvHeads, Groups, Head>
{
    /// What the keys of both shares give each shard: either's values by its part of their mass.
    #[inline]
    fn fold(&self, device: &mut Device, other: &Self) -> Self {
        axes![Summand = 2];
        type Terms<P, KvHeads, Groups, Head> =
            Sharded<f32, P, KvHeads, m![Groups, Head / 8, Summand, Head % 8]>;
        type One<Groups> = Packets<m![Groups], m![1 # 8]>;
        let held = operand(device, &self.mass);
        let top: Statistic<P, KvHeads, Groups> = map(
            &mut *device,
            Map::<Statistic<P, KvHeads, Groups>, One<Groups>>::on(|x| x.first().pad().max(&held)),
            other.mass.view(),
        );
        let shifted = |device: &mut Device, share: &Self| {
            zip_with(
                device,
                ZipWith::<Sharded<f32, P, KvHeads, m![Groups, 1 # 8]>>::eights(|x, top| {
                    x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                        .first()
                        .sub(tag::reg(PRESENT, top))
                        .exp()
                        .pad()
                }),
                (share.mass.view(), &top),
            )
        };
        let (old, new) = (shifted(device, self), shifted(device, other));
        let added = operand(device, &new);
        let total = zip_with(
            &mut *device,
            ZipWith::<Sharded<f32, P, KvHeads, m![Groups, 1 # 8]>>::eights(|x, added| {
                x.plain().first().pad().plus(added).max(LEAST)
            }),
            (old.view(), &added),
        );
        let divisor = operand(device, &total);
        let mut terms = alloc::<Terms<P, KvHeads, Groups, Head>>();
        let mut scale = |device: &mut Device,
                         share: &Self,
                         mass: &Sharded<f32, P, KvHeads, m![Groups, 1 # 8]>,
                         at: usize| {
            let part: Statistic<P, KvHeads, Groups> = map(
                &mut *device,
                Map::<Statistic<P, KvHeads, Groups>, One<Groups>>::on(|x| {
                    x.first().div(&divisor).pad()
                }),
                mass.view(),
            );
            zip_with(
                device,
                ZipWith::<DmTensor<f32, _, _, _, m![Groups, Head]>>::eights(|x, part| {
                    x.plain().fp(|x| x.mul(part))
                }),
                (
                    share.values.view(),
                    &part,
                    view::tile::<
                        m![Summand],
                        1,
                        m![
                            Groups, Head / 8, Summand = 1 #{!} 2, Head % 8
                        ],
                        _,
                    >(terms.view_mut(), at),
                ),
            );
        };
        scale(device, self, &old, 0);
        scale(device, other, &new, 1);
        let values = reduce(
            &mut *device,
            Reduce::<
                { ReduceOp::Sum },
                Sharded<f32, P, KvHeads, m![Groups, Head]>,
                Down<
                    Summand,
                    Packets<m![Groups, Head / 8, Summand], m![Head % 8]>,
                    m![Groups, Head / 8],
                    m![Head % 8],
                >,
            >::on(|x| x.fours(), |sum| sum.eights()),
            terms.view(),
        );
        let mass = zip_with(
            device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                x.plain().first().ln().add(top).pad()
            }),
            (total.view(), &top),
        );
        Self { values, mass }
    }

    /// The heads over all the shards of each, a slice a row and a KV head. A shard without keys has no
    /// share, and its values may be any bits: one that is not finite is cleared before it is weighed.
    #[inline]
    fn merge(
        &self,
        device: &mut Device,
    ) -> DmTensor<
        bf16,
        Chip,
        PassCluster<P>,
        m![KvHeads, Batch % (P / 2), 1 # ({ Symbol<Split<P, KvHeads>> })],
        m![Groups, Head],
    > {
        /// A statistic of a head that all of its slices agree on.
        type Agreed<P, KvHeads, Groups> =
            VrfTensor<f32, Chip, PassCluster<P>, Copies<P, KvHeads>, m![Groups, 1 # 8]>;
        type Over<Groups> =
            Along<Keys, Packets<m![Groups], m![1 # 8]>, m![Groups], m![1 # 8], true>;
        let second = Guard::clear(1);
        let top = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Max }, Agreed<P, KvHeads, Groups>, Over<Groups>>::on(
                |x| x.first(),
                |largest| largest.pad(),
            ),
            self.mass.view(),
        );
        let top: Statistic<P, KvHeads, Groups> = view::relabel(top);
        // Each of a head's slices adds its part of the epsilon, so it is added once.
        let total = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Sum }, Agreed<P, KvHeads, Groups>, Over<Groups>>::on(
                |x| x.first().sub(tag::reg(PRESENT, &top)).exp(),
                |sum| {
                    sum.pad()
                        .plus(const { LEAST / Split::<P, KvHeads>::SIZE as f32 })
                },
            )
            .tagged([Cmp::Equal(f32::NEG_INFINITY); 4]),
            self.mass.view(),
        );
        let total: Statistic<P, KvHeads, Groups> = view::relabel(total);
        let shares: Statistic<P, KvHeads, Groups> = map(
            &mut *device,
            Map::<Statistic<P, KvHeads, Groups>, Packets<m![Groups], m![1 # 8]>>::tagged(
                [Cmp::Equal(f32::NEG_INFINITY); 4],
                |x| {
                    x.first()
                        .sub(tag::reg(PRESENT, &top))
                        .exp()
                        .div(&total)
                        .pad()
                },
            ),
            self.mass.view(),
        );
        let weighted: Sharded<f32, P, KvHeads, m![Groups, Head]> = zip_with(
            &mut *device,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, shares| {
                x.compared([
                    Cmp::Less(f32::INFINITY),
                    Cmp::Greater(f32::NEG_INFINITY),
                    Cmp::False,
                    Cmp::False,
                ])
                .and(tag::two_imm((PRESENT, 0.0_f32), (second, 0.0_f32)))
                .fp(|x| x.mul(shares))
            }),
            (self.values.view(), &shares),
        );
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<bf16, _, _, _, _>,
                Down<
                    Keys,
                    Packets<m![Groups, Head / 8], m![Head % 8]>,
                    m![Groups, Head / 8],
                    m![Head % 8],
                    true,
                >,
            >::on(|x| x.fours(), |sum| sum.eights()),
            weighted.view(),
        )
    }
}

type Chunk<W> = Symbol<normalization::Chunk<W>>;

/// The slices that hold the parts of `P` inputs of a row of `I`, padded to a power of two.
#[derive(Clone, Debug)]
struct Ring<I, P>(PhantomData<(I, P)>);

impl<I: AxisName, P: AxisName> AxisName for Ring<I, P> {
    const NAME: Ident = Ident::new("Ring");
    const SIZE: usize = (I::SIZE / P::SIZE).next_power_of_two();
}

/// The rows of a launch as projections read them: every ring of slices holds a copy, `P` inputs a slice.
type Staged<I, P> = DmTensor<
    bf16,
    Chip,
    m![2],
    m![256 / ({ Symbol<Ring<I, P>> }), I / ({ Symbol<P> }) # ({ Symbol<Ring<I, P>> })],
    m![Batch, I % ({ Symbol<P> })],
>;

/// The inputs of a BF16 projection that one slice holds: an eighth of the residual's features, and a
/// 64th of the heads', the splits that measured fastest.
#[derive(Clone, Debug)]
struct DenseInputs<I>(PhantomData<I>);

impl<I: AxisName> AxisName for DenseInputs<I> {
    const NAME: Ident = Ident::new("DenseInputs");
    const SIZE: usize = I::SIZE / if I::SIZE == Hidden::SIZE { 8 } else { 64 };
}

/// The outputs of a BF16 projection whose weights land together.
#[derive(Clone, Debug)]
struct Slab<O>(PhantomData<O>);

impl<O: AxisName> AxisName for Slab<O> {
    const NAME: Ident = Ident::new("Slab");
    const SIZE: usize = match O::SIZE {
        Hidden::SIZE => Hidden::SIZE / 3,
        0..4096 => O::SIZE,
        _ => 4096,
    };
}

/// The outputs of a slab that one slice computes.
#[derive(Clone, Debug)]
struct DenseOutputs<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for DenseOutputs<I, O> {
    const NAME: Ident = Ident::new("DenseOutputs");
    const SIZE: usize = Slab::<O>::SIZE * (I::SIZE / DenseInputs::<I>::SIZE) / (2 * SLICES);
}

type Inputs<I> = m![I % ({ Symbol<DenseInputs<I>> })];
type Slabs<O> = m![O / ({ Symbol<Slab<O>> })];
type Computed<I, O> = m![O % ({ Symbol<DenseOutputs<I, O>> })];
type DenseClusters<O> = m![O % ({ Symbol<Slab<O>> }) / (({ Symbol<Slab<O>> }) / 2)];
type DenseBlocks<I, O> = m![O % (({ Symbol<Slab<O>> }) / 2) / ({ Symbol<DenseOutputs<I, O>> })];
type DenseSlices<I, O> = m![{ DenseBlocks<I, O> }, I / ({ Symbol<DenseInputs<I>> })];

/// A BF16 weight whose first slab lands before the rows it multiplies are ready.
struct Dense<'w, I: AxisName, O: AxisName> {
    weight: &'w HbmTensor<bf16, Chip, m![O, I]>,
    slab: DmTensor<
        bf16,
        Chip,
        DenseClusters<O>,
        DenseSlices<I, O>,
        m![{ Computed<I, O> }, { Inputs<I> }],
    >,
}

impl<'w, I: AxisName, O: AxisName> Dense<'w, I, O> {
    #[inline]
    fn land(device: &mut Device, projection: &'w Project<I, O>) -> Self {
        Self::load(device, &projection.weight.tensor, 0)
    }

    /// Issues slab `at` of `weight`.
    #[inline]
    fn load(device: &mut Device, weight: &'w HbmTensor<bf16, Chip, m![O, I]>, at: usize) -> Self {
        let slab = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<Slabs<O>, 1, m![O % ({ Symbol<Slab<O>> }) # O, I], _>(weight.view(), at),
        );
        Self { weight, slab }
    }

    /// The live rows of `staged` through the weight, stored.
    #[inline]
    fn project(
        self,
        device: &mut Device,
        live: Live<(), Batch>,
        staged: &Staged<I, DenseInputs<I>>,
    ) -> Rows<O> {
        type DenseGathered<I, O> =
            m![{ DenseBlocks<I, O> }, 1 # (I / ({ Symbol<DenseInputs<I>> }))];
        type Sums<I, O> = DmTensor<
            bf16,
            Chip,
            DenseClusters<O>,
            DenseGathered<I, O>,
            m![{ Slabs<O> }, Batch, { Computed<I, O> } / 4, O % 4],
        >;
        type Lanes<I, O> =
            TrfTensor<bf16, Chip, DenseClusters<O>, DenseSlices<I, O>, m![Batch % 8], Inputs<I>>;
        let rows = view::relabel::<
            DmTensorView<_, Chip, DenseClusters<O>, DenseSlices<I, O>, m![Batch, { Inputs<I> }]>,
            _,
        >(staged.view());
        let mut sums: Sums<I, O> = dm();
        let mut multiply = |device: &mut Device, held: &Self, slab: usize| {
            for at in 0..live.count::<Eight>() {
                let lanes = contramap::<Lanes<I, O>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device,
                    view::tile::<
                        m![Batch / 8],
                        1,
                        m![
                            Batch / 8 = 1 # (Batch / 8), Batch % 8, { Inputs<I> }
                        ],
                        _,
                    >(rows.clone(), at),
                );
                contract(
                    &mut *device,
                    Contract::<
                        DmTensor<bf16, Chip, DenseClusters<O>, DenseGathered<I, O>, m![1]>,
                        { Transport::Direct(Tu::Main) },
                        Nest<
                            Packets<m![{ Computed<I, O> }, { Inputs<I> } / 16], m![I % 16]>,
                            Packets<m![{ Computed<I, O> }, { Inputs<I> } / 32], m![I % 32]>,
                            Packets<Computed<I, O>, m![1]>,
                            Packets<
                                Computed<I, O>,
                                m![Batch % 8],
                                order::Turned<m![{ Computed<I, O> } / 4, Batch % 8], m![O % 4]>,
                            >,
                        >,
                    >::then(LaneMode::Interleaved, |x| {
                        x.reduce_slices::<{ ReduceOp::Sum }, _, Computed<I, O>>()
                    }),
                    (
                        held.slab.view(),
                        &lanes,
                        view::tile::<
                            m![Batch / 8],
                            1,
                            m![
                                { Slabs<O> } = 1 #{!} ({ Slabs<O> }),
                                Batch / 8 = 1 #{!} (Batch / 8),
                                Batch % 8,
                                { Computed<I, O> } / 4,
                                O % 4
                            ],
                            _,
                        >(
                            view::tile::<
                                Slabs<O>,
                                1,
                                m![
                                    { Slabs<O> } = 1 #{!} ({ Slabs<O> }),
                                    Batch,
                                    { Computed<I, O> } / 4,
                                    O % 4
                                ],
                                _,
                            >(sums.view_mut(), slab),
                            at,
                        ),
                    ),
                );
            }
        };
        let weight = self.weight;
        let mut next = self;
        #[unroll]
        for slab in 1..<Slabs<O> as M>::SIZE {
            let held = next;
            next = Self::load(device, weight, slab);
            multiply(device, &held, slab - 1);
        }
        multiply(device, &next, const { <Slabs<O> as M>::SIZE - 1 });
        let mut projected = alloc::<Rows<O>>();
        for at in 0..live.count::<Eight>() {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<
                        m![Batch / 8],
                        1,
                        m![
                            { Slabs<O> },
                            Batch / 8 = 1 # (Batch / 8),
                            Batch % 8,
                            { Computed<I, O> } / 4,
                            O % 4
                        ],
                        _,
                    >(sums.view(), at),
                    view::tile::<
                        m![Batch / 8],
                        1,
                        m![
                            Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, O
                        ],
                        _,
                    >(projected.view_mut(), at),
                ),
            );
        }
        projected
    }
}

// The inputs of an NVFP4 projection that one slice holds, three panels.
axes![Panels = 384];

// A ring of slices computes 672 outputs of an NVFP4 projection, 84 a weight tile: the most whose
// block scales fit the vector registers.
type CodedSlices<I, O> =
    m![O % (O / 2) / 672, I / ({ Symbol<Panels> }) # ({ Symbol<Ring<I, Panels>> })];
/// The first slice of each ring, which holds its outputs.
type Gathered<I, O> = m![O % (O / 2) / 672, 1 # ({ Symbol<Ring<I, Panels>> })];
type Sliced<D, I, O, E> = DmTensor<D, Chip, m![O / (O / 2)], CodedSlices<I, O>, E>;
/// Rows through an NVFP4 projection.
type Projected<I, O> = DmTensor<bf16, Chip, m![O / (O / 2)], Gathered<I, O>, m![Batch, O % 672]>;
/// Where a tile's outputs of `Own` rows, a run of `Runs`, go among the outputs.
type Place<O, Runs, Own> =
    m![{ Runs } = 1 #{!} ({ Runs }), { Own }, O % 672 / 84 = 1 #{!} 8, O % 84];

/// An NVFP4 weight, a tile of which lands before the rows it multiplies are ready: its codes and
/// their block scales, a panel after another.
struct Coded<'w, I: AxisName, O: AxisName> {
    weight: &'w Quantized<I, O>,
    codes: Sliced<f4e2m1, I, O, m![I % 384 / 128, O % 84, I % 128]>,
    scales: Sliced<f8e4m3, I, O, m![I % 384 / 128, O % 84, I % 128 / 16]>,
}

impl<'w, I: AxisName, O: AxisName> Coded<'w, I, O> {
    #[inline]
    fn land(device: &mut Device, weight: &'w Quantized<I, O>) -> Self {
        Self::load(device, weight, 0)
    }

    /// Issues weight tile `at`.
    #[inline]
    fn load(device: &mut Device, weight: &'w Quantized<I, O>, at: usize) -> Self {
        type Tile<O> = m![O / 672, O % 672 / 84 = 1 # 8, O % 84];
        let codes = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<m![O % 672 / 84], 1, m![I / 128, { Tile<O> }, I % 128], _>(
                weight.codes.view(),
                at,
            ),
        );
        let scales = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<m![O % 672 / 84], 1, m![I / 128, { Tile<O> }, I % 128 / 16], _>(
                weight.scales.view(),
                at,
            ),
        );
        Self {
            weight,
            codes,
            scales,
        }
    }

    /// The live rows of `staged` through the weight. Eight rows or fewer multiply the codes as they
    /// stream, and a sum a block takes its scale; more share one restoration of each tile.
    // A tile takes about 7 us for eight rows streamed, and 14 us restored then 5.2 us for each 32.
    #[inline]
    fn project(
        self,
        device: &mut Device,
        live: Live<(), Batch>,
        staged: &Staged<I, Panels>,
    ) -> Projected<I, O> {
        type Lanes<I, O, Time> = TrfTensor<
            bf16,
            Chip,
            m![O / (O / 2)],
            CodedSlices<I, O>,
            m![Batch % 8],
            m![{ Time }, I % 384],
        >;
        type Register<I, O, E> = VrfTensor<f32, Chip, m![O / (O / 2)], CodedSlices<I, O>, E>;
        /// Codes read a flit at a time, output row by output row.
        type Flits<I, O, const WIDTH: usize> = Packets<
            m![O % 84, I % 384 / { WIDTH }],
            m![I % { WIDTH }],
            m![I % { WIDTH }],
            m![O % 84, I % 384 / 32],
            m![I % 32],
        >;
        let rows = view::relabel::<
            DmTensorView<_, Chip, m![O / (O / 2)], CodedSlices<I, O>, m![Batch, I % 384]>,
            _,
        >(staged.view());
        let weight = self.weight;
        let factor: Register<I, O, m![1 # 8]> = view::relabel(broadcast(device, &weight.extra.0));
        let hold = |device: &mut Device, tile: &Self| {
            contramap::<
                Register<I, O, m![O % 84, I % 384 / 16]>,
                { Transport::Direct(Tu::Sub) },
                Packets<
                    m![O % 84, I % 384 / 128],
                    m![I / 16 % 8],
                    m![I / 16 % 8],
                    m![O % 84, I % 384 / 128],
                    m![I / 16 % 8],
                >,
                _,
            >(device, tile.scales.view())
        };
        let mut projected = alloc::<Projected<I, O>>();
        let mut next = self;
        if live.rows() <= 8 {
            type Sums<I, O> = m![O % 84, I % 384 / 16];
            let lanes = contramap::<Lanes<I, O, m![1]>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                view::tile::<
                    m![Batch / 8],
                    1,
                    m![
                        Batch / 8 = 1 # (Batch / 8), Batch % 8, I % 384
                    ],
                    _,
                >(rows, 0),
            );
            let mut stream = |device: &mut Device, held: &Self, tile: usize| {
                let scales = hold(device, held);
                contract(
                    device,
                    Contract::<
                        DmTensor<bf16, Chip, m![O / (O / 2)], Gathered<I, O>, m![1]>,
                        { Transport::Direct(Tu::Main) },
                        Nest<
                            Looked<bf16, Flits<I, O, 16>>,
                            Packets<Sums<I, O>, m![I % 16]>,
                            Packets<Sums<I, O>, m![1]>,
                            Packets<
                                Sums<I, O>,
                                m![Batch % 8],
                                order::Turned<m![O % 84 / 4, Batch % 8], m![O % 84 % 4]>,
                            >,
                        >,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain()
                            .fours()
                            .mul(&scales)
                            .mul1(&factor)
                            .reduce::<{ ReduceOp::Sum }, I, m![O % 84, Batch % 8 / 4], m![Batch % 8 % 4]>()
                            .eights()
                            .reduce_slices::<{ ReduceOp::Sum }, _, m![O % 84]>()
                    }),
                    (
                        held.codes.view(),
                        &lanes,
                        Self::place::<m![Batch / 8], m![Batch % 8]>(&mut projected, (tile, 0)),
                    ),
                );
            };
            #[unroll]
            for tile in 1..8 {
                let held = next;
                next = Self::load(device, weight, tile);
                stream(device, &held, tile - 1);
            }
            stream(device, &next, 7);
            return projected;
        }
        let mut multiply = |device: &mut Device, held: &Self, tile: usize| {
            let scales = hold(device, held);
            let restored = map(
                &mut *device,
                Map::<Sliced<bf16, I, O, m![O % 84, I % 384]>, Looked<f8e4m3, Flits<I, O, 8>>>::looked(
                    |x| x.fp(|x| x.mul(&scales)),
                ),
                held.codes.view(),
            );
            for wave in 0..live.count::<live::Rows<32>>() {
                let lanes = contramap::<
                    Lanes<I, O, m![Batch % 32 / 8]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(
                    device,
                    view::tile::<
                        m![Batch / 32],
                        1,
                        m![
                            Batch / 32 = 1 # (Batch / 32), Batch % 32, I % 384
                        ],
                        _,
                    >(rows.clone(), wave),
                );
                contract(
                    &mut *device,
                    Contract::<
                        DmTensor<bf16, Chip, m![O / (O / 2)], Gathered<I, O>, m![1]>,
                        { Transport::Direct(Tu::Main) },
                        Nest<
                            Packets<m![O % 84, I % 384 / 16], m![I % 16]>,
                            Packets<m![O % 84, I % 384 / 32, Batch % 32 / 8], m![I % 32]>,
                            Packets<m![O % 84, Batch % 32 / 8], m![1]>,
                            Packets<
                                m![O % 84, Batch % 32 / 8],
                                m![Batch % 8],
                                order::Turned<m![O % 84 / 4, Batch % 32], m![O % 84 % 4]>,
                            >,
                        >,
                    >::then(LaneMode::Interleaved, |x| {
                        x.plain()
                            .fp(|x| x.mul(&factor))
                            .reduce_slices::<{ ReduceOp::Sum }, _, m![O % 84, Batch % 32 / 8]>()
                    }),
                    (
                        restored.view(),
                        &lanes,
                        Self::place::<m![Batch / 32], m![Batch % 32]>(&mut projected, (tile, wave)),
                    ),
                );
            }
        };
        #[unroll]
        for tile in 1..8 {
            let held = next;
            next = Self::load(device, weight, tile);
            multiply(device, &held, tile - 1);
        }
        multiply(device, &next, 7);
        projected
    }

    /// Where tile `.0` of rows `Own`, run `.1` of `Runs`, goes among the outputs.
    #[inline]
    fn place<'o, Runs: M + Count, Own: M>(
        projected: &'o mut Projected<I, O>,
        (tile, run): (usize, usize),
    ) -> DmTensorViewMut<'o, bf16, Chip, m![O / (O / 2)], Gathered<I, O>, Place<O, Runs, Own>> {
        view::tile::<m![O % 672 / 84], 1, _, _>(
            view::tile::<Runs, 1, m![{ Runs } = 1 #{!} ({ Runs }), { Own }, O % 672], _>(
                projected.view_mut(),
                run,
            ),
            tile,
        )
    }
}

/// The outputs of a slice whose FP32 values for eight rows fit the registers: a third, 7 KiB of them.
#[derive(Clone, Debug)]
struct Held;

impl AxisName for Held {
    const NAME: Ident = Ident::new("Held");
    const SIZE: usize = 672 / 3;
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
type Factor = Projected<Hidden, Intermediate>;
type FactorCluster = m![Intermediate / (Intermediate / 2)];
type FactorSlices = Gathered<Hidden, Intermediate>;
type Outputs = m![Intermediate % 672];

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
        let first = Dense::land(device, &query.heads.projection);
        let rows = normed(device, live, &self.layer.input_layernorm, &hidden);
        let staged = stage(device, live, &rows);
        let second = Dense::land(device, &key.heads.projection);
        let queries = first.project(device, live, &staged);
        let third = Dense::land(device, &value.heads.projection);
        let keys = second.project(device, live, &staged);
        let values = third.project(device, live, &staged);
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
        let first = Dense::land(device, &query.heads.projection);
        let rows = normed(device, live, &self.layer.input_layernorm, &hidden);
        let staged = stage(device, live, &rows);
        let second = Dense::land(device, &key.heads.projection);
        let queries = first.project(device, live, &staged);
        let keys = second.project(device, live, &staged);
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
    let output = Dense::land(device, &layer.self_attn.o_proj);
    context.store(device, live, cache, (&keys, &values));
    let queries: HbmTensor<bf16, Chip, m![Batch, KvHeads, Groups, Head]> = view::relabel(queries);
    let attended = context.attend(device, live, &queries, cache);
    let attended: Rows<Width> = view::relabel(attended);
    let staged = stage(device, live, &attended);
    let branch = output.project(device, live, &staged);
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

    let gate = Coded::land(device, &layer.mlp.gate_proj);
    let normed = (layer.pre_feedforward_layernorm).forward(&mut *device, &hidden);
    let rows = quantize::<Batch, _, _, _>(device, live, &normed, &gate.weight.extra.1);
    let rows: Rows<Hidden> = Store.forward(&mut *device, (&rows, live));
    let staged = stage(device, live, &rows);
    let gated = gate.project(device, live, &staged);
    let up = Coded::land(device, &layer.mlp.up_proj);
    let gated = Held::gelu(device, live, &gated);
    let raised = up.project(device, live, &staged);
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
    let down = Coded::land(device, &layer.mlp.down_proj);
    let rows = quantize::<Eight, _, _, _>(device, live, &product, &down.weight.extra.1);
    let rows = unstage::<Hidden, Intermediate>(device, live, &rows);
    let staged = stage(device, live, &rows);
    let branch = down.project(device, live, &staged);
    let branch = unstage::<Intermediate, Hidden>(device, live, &branch);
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

/// The live rows, `T` a pass, each element as its E2M1 code times the E4M3 scale of its row's block of
/// sixteen. A slice's `E` inputs are whole blocks, so rows quantize before or after they spread.
#[inline]
fn quantize<T: AxisName, C: M, S: Cells, E: Cells>(
    device: &mut Device,
    live: Live<(), Batch>,
    rows: &DmTensor<bf16, Chip, C, S, m![Batch, { E }]>,
    scales: &InputScales,
) -> DmTensor<bf16, Chip, C, S, m![Batch, { E }]> {
    /// A block's rows together: whole packets of eight whatever the count of blocks.
    type Units<T, E> = m![{ E } / 16, Batch % T];
    type Tiled<T, E> = Layout<
        Units<T, E>,
        m![{ Units<T, E> }, Group],
        m![{ Units<T, E> }, Group / 8],
        m![{ Units<T, E> }, Group / 4],
        m![{ E } / 16, Batch % T / 8],
        m![{ E } / 16, Batch % T / 4],
        m![Batch % T],
    >;
    type Scalar<C, S> = VrfTensor<f32, Chip, C, S, m![1 # 8]>;
    let global: Scalar<C, S> = view::relabel(broadcast(device, &scales.global));
    let restore: Scalar<C, S> = view::relabel(broadcast(device, &scales.restore));
    let rows =
        view::relabel::<DmTensorView<_, Chip, C, S, m![Batch, { E } / 16, Group]>, _>(rows.view());
    let mut quantized: DmTensor<bf16, Chip, C, S, m![Batch, { E } / 16, Group]> = dm();
    let mut round = |device: &mut Device, at: usize| {
        let (codes, scale) = Tiled::<T, E>::codes(
            device,
            || {
                view::tile::<
                    m![Batch / T],
                    1,
                    m![
                        Batch / T = 1 # (Batch / T), Batch % T, { E } / 16, Group
                    ],
                    _,
                >(rows.clone(), at)
            },
            (&global, &restore),
        );
        Tiled::<T, E>::restored::<_, _, _, _, m![1], _>(
            device,
            codes.view(),
            &scale,
            view::tile::<
                m![Batch / T],
                1,
                m![
                    Batch / T = 1 #{!} (Batch / T), Batch % T, { E } / 16, Group
                ],
                _,
            >(quantized.view_mut(), at),
        );
    };
    // One pass of the whole launch has no count to read.
    if const { T::SIZE == Batch::SIZE } {
        round(device, 0);
    } else {
        for at in 0..live.count::<T>() {
            round(device, at);
        }
    }
    view::relabel(quantized)
}

/// The live rows in every ring of slices, eight a transfer.
#[inline]
fn stage<I: AxisName, P: AxisName>(
    device: &mut Device,
    live: Live<(), Batch>,
    rows: &Rows<I>,
) -> Staged<I, P> {
    let mut staged = alloc::<Staged<I, P>>();
    for at in 0..live.count::<Eight>() {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                eight(rows, at),
                view::tile::<
                    m![Batch / 8],
                    1,
                    m![
                        Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, I % ({ Symbol<P> })
                    ],
                    _,
                >(staged.view_mut(), at),
            ),
        );
    }
    staged
}

/// The live rows of an NVFP4 projection as a launch holds them, eight a transfer.
#[inline]
fn unstage<I: AxisName, O: AxisName>(
    device: &mut Device,
    live: Live<(), Batch>,
    projected: &Projected<I, O>,
) -> Rows<O> {
    let mut rows = alloc::<Rows<O>>();
    for at in 0..live.count::<Eight>() {
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![Batch / 8],
                    1,
                    m![
                        Batch / 8 = 1 # (Batch / 8), Batch % 8, O % 672
                    ],
                    _,
                >(projected.view(), at),
                view::tile::<
                    m![Batch / 8],
                    1,
                    m![
                        Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, O
                    ],
                    _,
                >(rows.view_mut(), at),
            ),
        );
    }
    rows
}

/// A scalar in the registers of every slice: written in one slice a cluster, then copied by the
/// switch, far cheaper than a DMA into each.
#[inline]
fn broadcast(
    device: &mut Device,
    scalar: &TensorScale,
) -> VrfTensor<f32, Chip, m![2], m![256], m![1 # 8]> {
    let held = contramap::<
        DmTensor<f32, Chip, m![2], m![1 # 256], m![1 # 8]>,
        { Transport::Tdma },
        (),
        _,
    >(device, scalar);
    contramap::<
        VrfTensor<_, _, _, _, _>,
        { Transport::Switch(Tu::Sub) },
        Packets<m![1], m![1 # 8]>,
        _,
    >(
        device,
        (
            held.view(),
            SwitchConfig::CustomBroadcast { ring_size: 256 },
        ),
    )
}

/// A statistic in the registers of its slices.
#[inline]
fn operand<P: AxisName, KvHeads: AxisName, Groups: AxisName>(
    device: &mut Device,
    statistic: &Sharded<f32, P, KvHeads, m![Groups, 1 # 8]>,
) -> Statistic<P, KvHeads, Groups> {
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        statistic.view(),
    )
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
