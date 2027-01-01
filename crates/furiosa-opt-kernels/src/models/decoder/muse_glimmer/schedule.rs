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
    Batch, Caches, Centered, FULL, ForCausalLM, GatedAttention, Head, Hidden, Intermediate, Keys,
    KvHeads, KvWidth, Layer, Layers, Linear, NormalizedEmbedding, Operands, PERIOD, Pass, Queries,
    QueryWidth as Width, Reads, SLIDING, Scalar, ScaledQueryNorm, Tokens,
};
use crate::functional::attention::geometry::{self, QueryGroups};
use crate::functional::attention::table::BlockIndex;
use crate::functional::normalization::{self, FeatureSlices};
use crate::functional::rotary::{Rotation, rotate};
use crate::models::decoder::Input;
use crate::modules::attention::Projection;
use crate::modules::indexing::{ByteOffset, Gather, Scatter, Store};
use crate::modules::language::{Backbone, Normalized, Readout};
use crate::modules::normalization::RmsNorm;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::hardware::engine::{SLICES, VRF};
use crate::primitives::order::{Argument, Lanes as _, Packets, Turned};
use crate::primitives::reduce::{Along, Down};
use crate::primitives::stage::{Stash, VeTensorShape};
use crate::primitives::tag::{self, Guard};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{
    Contract, Lengths, Map, Reduce, Transport, ZipWith, contract, contramap, flat_map, map, reduce,
    zip_with,
};
use crate::tensor::cache::{Block, Blocks, KeyValue};
use crate::tensor::layout::Eight;
use crate::tensor::{
    Chip, alloc, dm, hbm, live::Live, prelude::*, scalar::F32, scalar::Finite, view,
};
use crate::{Module, Scheduled};
use core::marker::PhantomData;

/// A launch's rows of `Width` features in DM, a slice a part of the features.
type Spread<Width> = normalization::Spread<Width, Batch>;

/// A launch's rows of `Width` features.
type Rows<Width> = HbmTensor<bf16, Chip, m![Batch, Width]>;

type Groups = QueryGroups<16>;

type Chunk<W> = Symbol<normalization::Chunk<W>>;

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
            rotation,
            sliding: own,
            full: global,
        } = &input.attention;
        let live = Live::<(), Batch>::read(&input.live);
        let ForCausalLM(Readout(
            Normalized {
                body:
                    Backbone {
                        embed_tokens: NormalizedEmbedding(table, first),
                        layers,
                    },
                norm: last,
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
        let embedded = spread(device, live, &embedded);
        let mut hidden = standardize(device, &embedded, &first.epsilon, 1.0_f32);
        for period in 0..FULL {
            let first = period * RUN;
            let mut heads = land_heads(device, &sliding_layers[first]);
            #[unroll]
            for offset in 0..RUN {
                let (this, cache) = (
                    &sliding_layers[first + offset],
                    &mut sliding[first + offset],
                );
                let turns = Some(rotation);
                let (rows, branch) = layer(device, live, (this, heads), hidden, turns, own, cache);
                heads = if offset + 1 < RUN {
                    land_heads(device, &sliding_layers[first + offset + 1])
                } else {
                    land_heads(device, &full_layers[period])
                };
                hidden = close(device, live, this, rows, &branch);
            }
            let (this, cache) = (&full_layers[period], &mut full[period]);
            let (rows, branch) = layer(device, live, (this, heads), hidden, None, global, cache);
            hidden = close(device, live, this, rows, &branch);
        }
        let normed = last.forward(&mut *device, &hidden);
        let tokens = head.stage(&mut *device).forward(&mut *device, &normed);
        Store.forward(device, &tokens)
    }
}

/// The weights that multiply a layer's first rows, as they land.
struct HeadWeights<'w> {
    keys: Landed<'w, Hidden, KvWidth>,
    values: Landed<'w, Hidden, KvWidth>,
    queries: Landed<'w, Hidden, Width>,
    gate: Landed<'w, Hidden, Width>,
}

impl<Windows: AxisName> Reads<Windows> {
    /// Issues the queries and the first window of pass `pass`.
    #[inline]
    fn land(
        &self,
        device: &mut Device,
        pass: usize,
        queries: &HbmTensor<bf16, Chip, m![Batch, KvHeads, Groups, Head]>,
        cache: &Blocks<KvHeads, Head>,
    ) -> First {
        let query = contramap::<
            DmTensor<bf16, Chip, PassCluster, m![KvHeads, Batch % 8, 16], m![Groups, Head]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::tile::<
                m![Batch / 16],
                1,
                m![
                    Batch / 16 = 1 # (Batch / 16), Batch % 16, KvHeads, Groups, Head
                ],
                _,
            >(queries.view(), pass),
        );
        let mut longest: HbmTensor<i32, Chip, m![1]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<m![Batch / 16], 1, m![Batch / 16 = 1 # (Batch / 16)], _>(
                    self.longest.view(),
                    pass,
                ),
                longest.view_mut(),
            ),
        );
        First {
            query: view::relabel(query),
            rest: longest.extent::<m![Windows]>(),
            window: self.window(device, (pass, 0), cache),
        }
    }

    /// The rows of pass `pass`, whose first window has landed, over their histories.
    #[inline]
    fn attend(
        &self,
        device: &mut Device,
        pass: usize,
        First {
            query,
            rest,
            window,
        }: First,
        cache: &Blocks<KvHeads, Head>,
    ) -> Attended {
        let mut share = window.weigh(device, &query);
        for at in 0..rest {
            let window = self.window(device, (pass, at + 1), cache);
            let other = window.weigh(device, &query);
            share = share.fold(device, &other);
        }
        share.merge(device)
    }

    /// Issues window `.1` of pass `.0`. The rows of a pass read their windows together: one whose
    /// history ends before the longest gathers nothing in the later, whose mask leaves it no share.
    #[inline]
    fn window(
        &self,
        device: &mut Device,
        (pass, at): (usize, usize),
        cache: &Blocks<KvHeads, Head>,
    ) -> Window {
        type At = m![Batch / 16 = 1 # (Batch / 16)];
        let mut blocks: HbmTensor<i32, Chip, m![Batch % 16, BlockIndex]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![Windows],
                    1,
                    m![
                        { At }, Batch % 16, Windows = 1 # Windows, BlockIndex
                    ],
                    _,
                >(
                    view::tile::<m![Batch / 16], 1, m![{ At }, Batch % 16, Windows, BlockIndex], _>(
                        self.blocks.view(),
                        pass,
                    ),
                    at,
                ),
                blocks.view_mut(),
            ),
        );
        let mut lengths: HbmTensor<i32, Chip, m![Batch % 16]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<m![Windows], 1, m![{ At }, Batch % 16, Windows = 1 # Windows], _>(
                    view::tile::<m![Batch / 16], 1, m![{ At }, Batch % 16, Windows], _>(
                        self.lengths.view(),
                        pass,
                    ),
                    at,
                ),
                lengths.view_mut(),
            ),
        );
        let tokens = flat_map::<
            DmTensor<
                bf16,
                Chip,
                PassCluster,
                m![KvHeads, Batch % 8, BlockIndex / 2],
                m![KeyValue, BlockIndex % 2, Block, Head],
            >,
            (),
            _,
        >(
            device,
            (
                &cache.tokens,
                &blocks,
                Lengths::<m![BlockIndex], _, true>::new(&lengths, 0),
            ),
        );
        let bias = contramap::<Sharded<f32, m![Groups, Keys % 32]>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<m![Windows], 1, m![{ At }, Batch % 16, Windows = 1 # Windows, Keys], _>(
                view::tile::<m![Batch / 16], 1, m![{ At }, Batch % 16, Windows, Keys], _>(
                    self.bias.view(),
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

// The KV heads of the sixteen rows of a pass fill the slices of both clusters: sixteen hold a head's
// window, 32 of its keys each.
type PassCluster = m![Batch % 16 / 8];
type Shards = m![KvHeads, Batch % 8, Keys / 32];
type Sharded<D, E> = DmTensor<D, Chip, PassCluster, Shards, E>;
type Operand<E> = VrfTensor<f32, Chip, PassCluster, Shards, E>;
/// A statistic of each query head of a shard in registers.
type Statistic = Operand<m![Groups, 1 # 8]>;
/// The heads of a pass, a slice a row and a KV head.
type Attended = DmTensor<bf16, Chip, PassCluster, m![KvHeads, Batch % 8, 1 # 16], m![Groups, Head]>;

/// What a pass attends first, issued before the work that may run beside its transfers: its queries, a
/// copy for each shard, its first window, and how many more the longest of its rows attends.
struct First {
    query: Sharded<bf16, m![Groups, Head]>,
    rest: usize,
    window: Window,
}

/// One window of a pass: the keys and values of each row's blocks, and their mask.
struct Window {
    tokens: Sharded<bf16, m![KeyValue, Keys % 32, Head]>,
    bias: Sharded<f32, m![Groups, Keys % 32]>,
}

/// What the keys of each shard give: their part of the values, and the log-sum-exp that weighs it.
struct Share {
    values: Sharded<f32, m![Groups, Head]>,
    mass: Sharded<f32, m![Groups, 1 # 8]>,
}

/// The tag of a mass that is no negative infinity: a shard that holds keys.
const PRESENT: Guard = Guard::clear(0);
/// The least divisor of a softmax, which an empty shard has.
const LEAST: f32 = 1e-6;

impl Window {
    /// The queries' softmax over the keys of each shard alone, so no score leaves its slice.
    #[inline]
    fn weigh(&self, device: &mut Device, query: &Sharded<bf16, m![Groups, Head]>) -> Share {
        type Pairs = m![Groups, Keys % 32];
        type Eights = Packets<m![Groups, Keys % 32 / 8], m![Keys % 8]>;
        type Scores<D> = Sharded<D, Pairs>;
        let half = |at: usize| {
            view::tile::<m![KeyValue], 1, m![KeyValue = 1 # 2, Keys % 32, Head], _>(
                self.tokens.view(),
                at,
            )
        };
        // Both reads of the window come first, so the next may land in its place under the rest.
        let keys = contramap::<
            TrfTensor<bf16, Chip, PassCluster, Shards, m![Keys % 8], m![Keys % 32 / 8, Head]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, half(0));
        // Four channel groups of the same keys in turn: the rows of consecutive keys start in one bank,
        // and 64 reads of one bank in a row would hold the pass behind every transfer in flight.
        let values = contramap::<
            Sharded<bf16, m![Head, Keys % 32]>,
            { Transport::Te(Tu::Main) },
            Packets<
                m![Head / 32, Keys % 32 / 4, Head % 32 / 8, Keys % 4],
                m![Head % 8 # 16],
                Turned<m![Head / 32, Keys % 32 / 4, Head % 32 / 8, Head % 8], m![Keys % 4]>,
            >,
            _,
        >(device, half(1));
        // Every bit of a visible key and none of a masked one, whose bias is then negative infinity.
        let mask = map(
            &mut *device,
            Map::<Operand<Pairs>, Eights>::tagged([Cmp::Equal(0.0_f32); 4], |x| {
                x.and(0.0_f32)
                    .or(tag::imm(Guard::set(0), f32::from_bits(u32::MAX)))
            }),
            self.bias.view(),
        );
        let bias = map(
            &mut *device,
            Map::<Operand<Pairs>, Eights>::tagged([Cmp::Equal(0.0_f32); 4], |x| {
                x.and(0.0_f32)
                    .or(tag::imm(Guard::clear(0), f32::NEG_INFINITY))
            }),
            self.bias.view(),
        );
        let scores = contract(
            &mut *device,
            Contract::<
                Scores<f32>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![Groups, Head / 16], m![Head % 16]>,
                    Packets<m![Groups, Head / 32, Keys % 32 / 8], m![Head % 32]>,
                    Packets<m![Groups, Keys % 32 / 8], m![1]>,
                    Packets<m![Groups, Keys % 32 / 8], m![Keys % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                    .and(&mask)
                    .fp(|x| x.div(const { F32::<{ geometry::scale(Head::SIZE) }>::DIVISOR }))
                    .plus(&bias)
            }),
            (query.view(), &keys, ()),
        );
        let top: Statistic = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Max }, Statistic, Along<Keys, Eights, m![Groups]>>::on(
                |x| x.fours(),
                |top| top.pad(),
            ),
            scores.view(),
        );
        let weights: Scores<f32> = zip_with(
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
                Sharded<f32, m![Groups, 1 # 8]>,
                Along<Keys, Eights, m![Groups]>,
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
        let high: Scores<bf16> = map(
            &mut *device,
            Map::<DmTensor<bf16, _, _, _, _>>::cast(),
            weights.view(),
        );
        let rounded = contramap::<
            Operand<Pairs>,
            { Transport::Direct(Tu::Sub) },
            Packets<
                m![Groups, Keys % 32 / 8],
                m![Keys % 8],
                m![Keys % 8],
                m![Groups, Keys % 32 / 16],
                m![Keys % 16],
            >,
            _,
        >(device, high.view());
        let low: Scores<bf16> = zip_with(
            &mut *device,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, rounded| {
                x.plain().fp(|x| x.sub(rounded))
            }),
            (weights.view(), &rounded),
        );
        let values = contramap::<
            TrfTensor<bf16, Chip, PassCluster, Shards, m![Head % 8], m![Head / 8, Keys % 32]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, values.view());
        let weighted = |device: &mut Device, weights: &Scores<bf16>| {
            contract(
                device,
                Contract::<
                    Sharded<f32, m![Groups, Head]>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<m![Groups, Keys % 32 / 16], m![Keys % 16]>,
                        Packets<m![Groups, Keys % 32 / 16, Head / 8], m![Keys % 16]>,
                        Packets<m![Groups, Head / 8], m![1]>,
                        Packets<m![Groups, Head / 8], m![Head % 8]>,
                    >,
                >::then(LaneMode::Interleaved, |x| x.plain().fp(|x| x.div(&total))),
                (weights.view(), &values, ()),
            )
        };
        let (high, low) = (weighted(device, &high), weighted(device, &low));
        let values = zip_with(
            device,
            ZipWith::<Sharded<f32, m![Groups, Head]>, Interleave<m![Groups, Head / 8]>>::on(
                |pair| pair.zip_add(),
            ),
            (high.view(), low.view()),
        );
        Share { values, mass }
    }
}

impl Share {
    /// What the keys of both shares give each shard: either's values by its part of their mass.
    #[inline]
    fn fold(&self, device: &mut Device, other: &Self) -> Self {
        axes![Summand = 2];
        type Terms = Sharded<f32, m![Groups, Head / 8, Summand, Head % 8]>;
        type One = Packets<m![Groups], m![1 # 8]>;
        let held = operand(device, &self.mass);
        let top: Statistic = map(
            &mut *device,
            Map::<Statistic, One>::on(|x| x.first().pad().max(&held)),
            other.mass.view(),
        );
        let shifted = |device: &mut Device, share: &Self| {
            zip_with(
                device,
                ZipWith::<Sharded<f32, m![Groups, 1 # 8]>>::eights(|x, top| {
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
            ZipWith::<Sharded<f32, m![Groups, 1 # 8]>>::eights(|x, added| {
                x.plain().first().pad().plus(added).max(LEAST)
            }),
            (old.view(), &added),
        );
        let divisor = operand(device, &total);
        let mut terms = alloc::<Terms>();
        let mut scale = |device: &mut Device,
                         share: &Self,
                         mass: &Sharded<f32, m![Groups, 1 # 8]>,
                         at: usize| {
            let part: Statistic = map(
                &mut *device,
                Map::<Statistic, One>::on(|x| x.first().div(&divisor).pad()),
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
                Sharded<f32, m![Groups, Head]>,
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

    /// The heads over all the shards of each. A shard without keys has no
    /// share, and its values may be any bits: one that is not finite is cleared before it is weighed.
    #[inline]
    fn merge(&self, device: &mut Device) -> Attended {
        /// A statistic of a head that all of its slices agree on.
        type Agreed =
            VrfTensor<f32, Chip, PassCluster, m![KvHeads, Batch % 8, 16], m![Groups, 1 # 8]>;
        type Over = Along<Keys, Packets<m![Groups], m![1 # 8]>, m![Groups], m![1 # 8], true>;
        let second = Guard::clear(1);
        let top = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Max }, Agreed, Over>::on(|x| x.first(), |largest| largest.pad()),
            self.mass.view(),
        );
        let top: Statistic = view::relabel(top);
        // Each of a head's slices adds its part of the epsilon, so it is added once.
        let total = reduce(
            &mut *device,
            Reduce::<{ ReduceOp::Sum }, Agreed, Over>::on(
                |x| x.first().sub(tag::reg(PRESENT, &top)).exp(),
                |sum| sum.pad().plus(const { LEAST / 16.0 }),
            )
            .tagged([Cmp::Equal(f32::NEG_INFINITY); 4]),
            self.mass.view(),
        );
        let total: Statistic = view::relabel(total);
        let shares: Statistic = map(
            &mut *device,
            Map::<Statistic, Packets<m![Groups], m![1 # 8]>>::tagged(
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
        let weighted: Sharded<f32, m![Groups, Head]> = zip_with(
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

// The inputs that share one activation scale, apart from the group they belong to.
axes![Group = 128];

/// The inputs of a projection that one slice holds: the fewest pairs of groups whose row fits the
/// slices of a processing element, so that a row of its FP32 scales fills whole SRAM words.
#[derive(Clone, Debug)]
struct Panel<I>(PhantomData<I>);

impl<I: AxisName> AxisName for Panel<I> {
    const NAME: Ident = Ident::new("Panel");
    const SIZE: usize = {
        let mut inputs = 2 * Group::SIZE;
        while (I::SIZE / inputs).next_power_of_two() > SLICES / 4 {
            inputs *= 2;
        }
        inputs
    };
}

/// The slices that hold the panels of a row, padded to a power of two.
#[derive(Clone, Debug)]
struct Ring<I>(PhantomData<I>);

impl<I: AxisName> AxisName for Ring<I> {
    const NAME: Ident = Ident::new("Ring");
    const SIZE: usize = (I::SIZE / Panel::<I>::SIZE).next_power_of_two();
}

/// The outputs that one ring of slices computes.
#[derive(Clone, Debug)]
struct Owned<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Owned<I, O> {
    const NAME: Ident = Ident::new("Owned");
    const SIZE: usize = O::SIZE * Ring::<I>::SIZE / (2 * SLICES);
}

/// The outputs of a ring whose weights land together: the most that 64 KiB of a slice's memory and
/// its registers, beside the scales of eight rows, hold.
#[derive(Clone, Debug)]
struct Slab<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Slab<I, O> {
    const NAME: Ident = Ident::new("Slab");
    const SIZE: usize = {
        let panel = Panel::<I>::SIZE;
        let registers = VRF / 32 / (panel / Group::SIZE) - 1;
        // Four outputs share the scale of a block.
        let mut tiles = 64 * 1024 / (4 * panel);
        while tiles > registers || !(Owned::<I, O>::SIZE / 4).is_multiple_of(tiles) {
            tiles -= 1;
        }
        4 * tiles
    };
}

type Inputs<I> = m![I % ({ Symbol<Panel<I>> })];
type Scales<I> = m![I % ({ Symbol<Panel<I>> }) / 128];
type Parts<I> = m![I / ({ Symbol<Panel<I>> }) # ({ Symbol<Ring<I>> })];
type Outputs<I, O> = m![O % ({ Symbol<Owned<I, O>> })];
type Slabs<I, O> = m![O % ({ Symbol<Owned<I, O>> }) / ({ Symbol<Slab<I, O>> })];
type Carried<I, O> = m![O % ({ Symbol<Slab<I, O>> })];
type Clusters<O> = m![O / (O / 2)];
type Owners<I, O> = m![O % (O / 2) / ({ Symbol<Owned<I, O>> })];
type Slices<I, O> = m![{ Owners<I, O> }, { Parts<I> }];
/// The first slice of each ring, which holds its outputs.
type Gathered<I, O> = m![{ Owners<I, O> }, 1 # ({ Symbol<Ring<I>> })];
type Sliced<D, I, O, E> = DmTensor<D, Chip, Clusters<O>, Slices<I, O>, E>;
type Register<I, O, E> = VrfTensor<f32, Chip, Clusters<O>, Slices<I, O>, E>;
/// Every ring holds a copy of the rows.
type Copied<D, I, E> = DmTensor<D, Chip, m![2], m![256 / ({ Symbol<Ring<I>> }), { Parts<I> }], E>;
/// Rows through a projection.
type Projected<I, O> =
    DmTensor<bf16, Chip, Clusters<O>, Gathered<I, O>, m![Batch, { Outputs<I, O> }]>;
/// Where eight rows of a slab's outputs go among the outputs.
type Place<I, O> = m![
    Batch / 8 = 1 #{!} (Batch / 8),
    Batch % 8,
    { Slabs<I, O> } = 1 #{!} ({ Slabs<I, O> }),
    { Carried<I, O> }
];
/// The slab of weights that a slice multiplies, and its scales in registers.
type Held<'t, I, O> = (
    &'t Sliced<f8e4m3, I, O, m![{ Carried<I, O> }, { Inputs<I> }]>,
    &'t Register<I, O, m![{ Carried<I, O> } / 4, { Scales<I> }, 1 # 8]>,
);
/// Eight rows in the registers of the slices that multiply them, and their scales.
type Lanes<I, O> = (
    TrfTensor<f8e4m3, Chip, Clusters<O>, Slices<I, O>, m![Batch % 8], Inputs<I>>,
    Register<I, O, m![{ Scales<I> }, Batch % 8]>,
);

/// Rows of `I` features in FP8, each group of inputs by a scale of its own: every projection of the
/// features multiplies them.
struct Quantized<I: AxisName> {
    codes: Copied<f8e4m3, I, m![Batch, { Inputs<I> }]>,
    scales: Copied<f32, I, m![Batch / 8, { Scales<I> }, Batch % 8]>,
}

impl<I: AxisName> Quantized<I> {
    /// The live rows of `rows`, eight at a time.
    #[inline]
    fn of(device: &mut Device, live: Live<(), Batch>, rows: &Rows<I>) -> Self {
        /// A block's rows together, so that a fold leaves them so.
        type ByBlock<I> = Packets<
            m![{ Scales<I> }, Batch % 8, Group / 8],
            m![Group % 8],
            m![Group % 8],
            m![{ Scales<I> }, Batch % 8, Group / 16],
            m![Group % 16],
        >;
        type ByRow<I> = Packets<
            m![Batch % 8, { Scales<I> }, Group / 8],
            m![Group % 8],
            m![Group % 8],
            m![Batch % 8, { Scales<I> }, Group / 16],
            m![Group % 16],
        >;
        // The reference quantizer multiplies by the reciprocal, whose rounding differs from a division's.
        const RECIPROCAL: f32 = 1.0 / f8e4m3::LARGEST;
        // The scale of a group whose magnitudes all stay below 1e-10.
        const FLOOR: f32 = 1e-10 * RECIPROCAL;
        let (mut codes, mut scales) = (dm(), dm());
        for at in 0..live.count::<Eight>() {
            let staged = contramap::<
                Copied<bf16, I, m![Batch % 8, { Inputs<I> }]>,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                view::tile::<m![Batch / 8], 1, m![Batch / 8 = 1 # (Batch / 8), Batch % 8, I], _>(
                    rows.view(),
                    at,
                ),
            );
            let staged: Copied<bf16, I, m![Batch % 8, { Scales<I> }, Group]> =
                view::relabel(staged);
            reduce(
                &mut *device,
                Reduce::<
                    { ReduceOp::Max },
                    Copied<f32, I, m![Batch / 8 = 1 #{!} (Batch / 8), { Scales<I> }, Batch % 8]>,
                    Along<
                        Group,
                        ByBlock<I>,
                        m![{ Scales<I> }, Batch % 8],
                        Turned<m![{ Scales<I> }, Batch % 8 / 2], m![Batch % 2]>,
                    >,
                >::on(
                    |x| x.abs().fours().mul(RECIPROCAL),
                    |largest| largest.pad().max(FLOOR),
                ),
                (
                    staged.view(),
                    view::tile::<
                        m![Batch / 8],
                        1,
                        m![
                            Batch / 8 = 1 #{!} (Batch / 8), { Scales<I> }, Batch % 8
                        ],
                        _,
                    >(scales.view_mut(), at),
                ),
            );
            let divisor = contramap::<
                VrfTensor<
                    f32,
                    Chip,
                    m![2],
                    m![256 / ({ Symbol<Ring<I>> }), { Parts<I> }],
                    m![{ Scales<I> }, Batch % 8],
                >,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(
                device,
                view::tile::<
                    m![Batch / 8],
                    1,
                    m![
                        Batch / 8 = 1 # (Batch / 8), { Scales<I> }, Batch % 8
                    ],
                    _,
                >(scales.view(), at),
            );
            map(
                &mut *device,
                Map::<
                    Copied<
                        f8e4m3,
                        I,
                        m![Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, { Scales<I> }, Group],
                    >,
                    ByRow<I>,
                >::fours(|x| x.div(&divisor)),
                (
                    staged.view(),
                    view::tile::<
                        m![Batch / 8],
                        1,
                        m![
                            Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, { Scales<I> }, Group
                        ],
                        _,
                    >(codes.view_mut(), at),
                ),
            );
        }
        Self {
            codes: view::relabel::<_, Copied<f8e4m3, I, m![Batch, { Scales<I> }, Group]>>(codes),
            scales,
        }
    }

    /// Rows `8 * at..` in the registers of the slices that project them onto `O`.
    #[inline]
    fn lanes<O: AxisName>(&self, device: &mut Device, at: usize) -> Lanes<I, O> {
        let codes = view::relabel::<
            DmTensorView<_, Chip, Clusters<O>, Slices<I, O>, m![Batch, { Inputs<I> }]>,
            _,
        >(self.codes.view());
        let scales = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Clusters<O>,
                Slices<I, O>,
                m![Batch / 8, { Scales<I> }, Batch % 8],
            >,
            _,
        >(self.scales.view());
        (
            contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                view::tile::<
                    m![Batch / 8],
                    1,
                    m![
                        Batch / 8 = 1 # (Batch / 8), Batch % 8, { Inputs<I> }
                    ],
                    _,
                >(codes, at),
            ),
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                device,
                view::tile::<
                    m![Batch / 8],
                    1,
                    m![
                        Batch / 8 = 1 # (Batch / 8), { Scales<I> }, Batch % 8
                    ],
                    _,
                >(scales, at),
            ),
        )
    }
}

/// A projection whose scales and first slab land before the rows it multiplies are ready.
struct Landed<'w, I: AxisName, O: AxisName> {
    weight: &'w Linear<I, O>,
    scales: Sliced<f32, I, O, m![{ Inputs<I> } / 256, { Outputs<I, O> } / 4, I % 256 / 128]>,
    slab: Sliced<f8e4m3, I, O, m![{ Carried<I, O> }, { Inputs<I> }]>,
}

impl<'w, I: AxisName, O: AxisName> Landed<'w, I, O> {
    #[inline]
    fn of(device: &mut Device, weight: &'w Linear<I, O>) -> Self {
        let scales = contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            &weight.scales,
        );
        Self {
            weight,
            scales,
            slab: Self::load(device, weight, 0),
        }
    }

    /// Issues slab `at` of `weight`.
    #[inline]
    fn load(
        device: &mut Device,
        weight: &Linear<I, O>,
        at: usize,
    ) -> Sliced<f8e4m3, I, O, m![{ Carried<I, O> }, { Inputs<I> }]> {
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            view::tile::<
                Slabs<I, O>,
                1,
                m![
                    O / ({ Symbol<Owned<I, O>> }),
                    { Slabs<I, O> } = 1 # ({ Slabs<I, O> }),
                    { Carried<I, O> },
                    I
                ],
                _,
            >(weight.codes.view(), at),
        )
    }

    /// The live rows through the weight.
    #[inline]
    fn project(
        self,
        device: &mut Device,
        live: Live<(), Batch>,
        rows: &Quantized<I>,
    ) -> Projected<I, O> {
        let mut projected = dm();
        let (weight, scales, mut next) = (self.weight, self.scales, self.slab);
        let mut run = |device: &mut Device, slab: &Sliced<f8e4m3, I, O, _>, at: usize| {
            let held = Self::hold(device, &scales, at);
            for tile in 0..live.count::<Eight>() {
                let lanes = rows.lanes::<O>(device, tile);
                let place = Self::place(&mut projected, (tile, at));
                Self::multiply(device, (slab, &held), &lanes, place);
            }
        };
        #[unroll]
        for at in 1..<Slabs<I, O> as M>::SIZE {
            let slab = next;
            next = Self::load(device, weight, at);
            run(device, &slab, at - 1);
        }
        run(device, &next, const { <Slabs<I, O> as M>::SIZE - 1 });
        projected
    }

    /// `silu(gate) * up` of the live rows, each factor and the product rounded: a slab of both weights
    /// meets eight rows at once, so only the product is ever held for every output.
    #[inline]
    fn swiglu(
        device: &mut Device,
        live: Live<(), Batch>,
        (gate, up): (Self, Self),
        rows: &Quantized<I>,
    ) -> Projected<I, O> {
        type Part<I, O> =
            DmTensor<bf16, Chip, Clusters<O>, Gathered<I, O>, m![Batch % 8, { Carried<I, O> }]>;
        let mut product = dm();
        let weights = (gate.weight, up.weight);
        let scales = (gate.scales, up.scales);
        let mut next = (gate.slab, up.slab);
        let mut run = |device: &mut Device, slab: &(Sliced<f8e4m3, I, O, _>, _), at: usize| {
            let held = (
                Self::hold(device, &scales.0, at),
                Self::hold(device, &scales.1, at),
            );
            for tile in 0..live.count::<Eight>() {
                let lanes = rows.lanes::<O>(device, tile);
                let (mut gated, mut raised) = (alloc::<Part<I, O>>(), alloc::<Part<I, O>>());
                Self::multiply(device, (&slab.0, &held.0), &lanes, gated.view_mut());
                Self::multiply(device, (&slab.1, &held.1), &lanes, raised.view_mut());
                let gated = map(
                    &mut *device,
                    Map::<Part<I, O>>::on(|x| x.stash().sigmoid().mul(Stash)),
                    gated.view(),
                );
                zip_with(
                    &mut *device,
                    ZipWith::<
                        DmTensor<bf16, Chip, Clusters<O>, Gathered<I, O>, Place<I, O>>,
                        Interleave<m![Batch % 8], m![{ Carried<I, O> } / 8]>,
                    >::on(|pair| pair.zip_mul()),
                    (
                        gated.view(),
                        raised.view(),
                        Self::place(&mut product, (tile, at)),
                    ),
                );
            }
        };
        #[unroll]
        for at in 1..<Slabs<I, O> as M>::SIZE {
            let slab = next;
            next = (
                Self::load(device, weights.0, at),
                Self::load(device, weights.1, at),
            );
            run(device, &slab, at - 1);
        }
        run(device, &next, const { <Slabs<I, O> as M>::SIZE - 1 });
        product
    }

    /// The scales of slab `at` in registers.
    #[inline]
    fn hold(
        device: &mut Device,
        scales: &Sliced<f32, I, O, m![{ Inputs<I> } / 256, { Outputs<I, O> } / 4, I % 256 / 128]>,
        at: usize,
    ) -> Register<I, O, m![{ Carried<I, O> } / 4, { Scales<I> }, 1 # 8]> {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            view::tile::<
                Slabs<I, O>,
                1,
                m![
                    { Inputs<I> } / 256,
                    { Slabs<I, O> } = 1 # ({ Slabs<I, O> }),
                    { Carried<I, O> } / 4,
                    I % 256 / 128
                ],
                _,
            >(scales.view(), at),
        )
    }

    /// Eight rows times a slab: the sum of a block takes the rows' scales, then the block's, and the
    /// blocks of a slice add up before the slices of a ring.
    #[inline]
    fn multiply<E: M>(
        device: &mut Device,
        (slab, scales): Held<'_, I, O>,
        (lanes, activation): &Lanes<I, O>,
        into: DmTensorViewMut<'_, bf16, Chip, Clusters<O>, Gathered<I, O>, E>,
    ) {
        type Sums<I, O> = m![{ Carried<I, O> }, { Scales<I> }];
        let partials = contract(
            &mut *device,
            Contract::<
                Sliced<f32, I, O, m![{ Carried<I, O> }, Batch % 8]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![{ Carried<I, O> }, { Inputs<I> } / 32], m![I % 32]>,
                    Packets<m![{ Sums<I, O> }, I % 128 / 64], m![I % 64]>,
                    Packets<Sums<I, O>, m![1]>,
                    Packets<Sums<I, O>, m![Batch % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain()
                    .fours()
                    .mul(activation)
                    .mul1(scales)
                    .reduce::<{ ReduceOp::Sum }, I, m![{ Carried<I, O> }, Batch % 8 / 4], m![Batch % 8 % 4]>()
                    .eights()
            }),
            (slab.view(), lanes, ()),
        );
        reduce(
            device,
            Reduce::<
                { ReduceOp::Sum },
                DmTensor<bf16, Chip, Clusters<O>, Gathered<I, O>, E>,
                reduce::Slices<
                    Packets<
                        Carried<I, O>,
                        m![Batch % 8],
                        Turned<m![{ Carried<I, O> } / 4, Batch % 8], m![O % 4]>,
                    >,
                >,
            >::after(|x| x.fp(|x| x)),
            (partials.view(), into),
        );
    }

    /// Where rows `8 * .0..` of slab `.1` go among the outputs.
    #[inline]
    fn place(
        projected: &mut Projected<I, O>,
        (tile, slab): (usize, usize),
    ) -> DmTensorViewMut<'_, bf16, Chip, Clusters<O>, Gathered<I, O>, Place<I, O>> {
        view::tile::<Slabs<I, O>, 1, _, _>(
            view::tile::<
                m![Batch / 8],
                1,
                m![
                    Batch / 8 = 1 #{!} (Batch / 8), Batch % 8, { Outputs<I, O> }
                ],
                _,
            >(projected.view_mut(), tile),
            slab,
        )
    }
}

#[inline]
fn land_heads<'w, Position>(device: &mut Device, layer: &'w Layer<Position>) -> HeadWeights<'w> {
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
        keys: Landed::of(device, &key.projection),
        values: Landed::of(device, &value.projection),
        queries: Landed::of(device, &query.projection),
        gate: Landed::of(device, &gate.0),
    }
}

/// A layer up to its last projection, whose heads turn by `rotation` where it has one: the rows
/// after the attention's branch, and the feed-forward's branch that [`close`] adds to them.
#[inline]
fn layer<Position, Windows: AxisName>(
    device: &mut Device,
    live: Live<(), Batch>,
    (layer, heads): (&Layer<Position>, HeadWeights<'_>),
    hidden: Spread<Hidden>,
    rotation: Option<&Rotation<Head, Chip, Batch>>,
    reads: &Reads<Windows>,
    cache: &mut Blocks<KvHeads, Head>,
) -> (Spread<Hidden>, Projected<Intermediate, Hidden>) {
    let GatedAttention {
        attention,
        o_proj: output,
        ..
    } = &layer.self_attn;
    let qkv = &attention.qkv.projection;

    let rows = normed(device, live, &layer.input_layernorm, &hidden);
    let rows = Quantized::of(device, live, &rows);
    let keys = heads.keys.project(device, live, &rows);
    let keys = store(device, live, &keys);
    let values = heads.values.project(device, live, &rows);
    let values = store(device, live, &values);
    let queries = heads.queries.project(device, live, &rows);
    let queries = store(device, live, &queries);
    let gate = heads.gate.project(device, live, &rows);
    let gate = store(device, live, &gate);
    let output = Landed::of(device, output);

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
    // Every live row's key and value in its slot of the cache.
    {
        type Written<E> = DmTensor<bf16, Chip, m![1 # 2], m![KvHeads, 1 # 128], E>;
        let mut tokens = alloc::<Written<m![Batch, KeyValue, Head]>>();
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
        Scatter.forward(device, (&mut *cache, (&reads.slots, live), &tokens));
    }
    let queries: HbmTensor<bf16, Chip, m![Batch, KvHeads, Groups, Head]> = {
        let mut rows: HbmTensor<bf16, Chip, m![Batch, Queries, Head]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(device, (queries.view(), rows.view_mut()));
        rows.relabel()
    };

    let mut gated: Rows<Width> = hbm();
    let first = reads.land(device, 0, &queries, cache);
    let factors = (
        Landed::of(device, &layer.mlp.gate_proj),
        Landed::of(device, &layer.mlp.up_proj),
    );
    let mut attend = |device: &mut Device, pass: usize, landed: First| {
        let attended = reads.attend(device, pass, landed, cache);
        // The heads times the sigmoid of their gate, as rows for the output projection.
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
            ZipWith::<Attended, Interleave<m![Groups], m![Head / 8]>>::on(|pair| pair.zip_mul()),
            (attended.view(), gate.view()),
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
    };
    attend(device, 0, first);
    // The passes after the first: a launch holds a live row.
    for rest in 0..(live.rows() + const { Batch::SIZE - 1 }) % Batch::SIZE / Pass::SIZE {
        let landed = reads.land(device, rest + 1, &queries, cache);
        attend(device, rest + 1, landed);
    }
    let rows = Quantized::of(device, live, &gated);
    let branch = output.project(device, live, &rows);
    let branch = store(device, live, &branch);
    let branch = spread(device, live, &branch);
    let branch = centered(device, &layer.post_attention_layernorm, &branch);
    let hidden = add(device, &hidden, &branch);

    let rows = normed(device, live, &layer.pre_feedforward_layernorm, &hidden);
    let rows = Quantized::of(device, live, &rows);
    let product = Landed::swiglu(device, live, factors, &rows);
    let product: Rows<Intermediate> = store(device, live, &product);
    let down = Landed::of(device, &layer.mlp.down_proj);
    let rows = Quantized::of(device, live, &product);
    let branch = down.project(device, live, &rows);
    (hidden, branch)
}

/// The rows after a layer whose feed-forward projected `branch`.
#[inline]
fn close<Position>(
    device: &mut Device,
    live: Live<(), Batch>,
    layer: &Layer<Position>,
    hidden: Spread<Hidden>,
    branch: &Projected<Intermediate, Hidden>,
) -> Spread<Hidden> {
    let branch = store(device, live, branch);
    let branch = spread(device, live, &branch);
    let branch = centered(device, &layer.post_feedforward_layernorm, &branch);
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
    let normed = centered(device, norm, rows);
    Store.forward(device, (&normed, live))
}

/// The live rows of a projection as a launch holds them, eight a transfer.
#[inline]
fn store<I: AxisName, O: AxisName>(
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
                        Batch / 8 = 1 # (Batch / 8), Batch % 8, { Outputs<I, O> }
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

/// A statistic in the registers of its slices.
#[inline]
fn operand(device: &mut Device, statistic: &Sharded<f32, m![Groups, 1 # 8]>) -> Statistic {
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
        device,
        statistic.view(),
    )
}

/// The rows through a branch's norm, whose gain is one and its weight, summed in FP32.
#[inline]
fn centered(device: &mut Device, norm: &BranchNorm, rows: &Spread<Hidden>) -> Spread<Hidden> {
    type Features = m![Hidden % ({ Chunk<Hidden> })];
    let offset = contramap::<
        DmTensor<bf16, Chip, normalization::Cluster, FeatureSlices<Hidden>, Features>,
        { Transport::Tdma },
        (),
        _,
    >(device, &norm.weight.0);
    let gain = map(
        &mut *device,
        Map::<
            VrfTensor<f32, Chip, normalization::Cluster, FeatureSlices<Hidden>, Features>,
            (),
            { Tu::Sub },
        >::on(|x| x.add(1.0_f32)),
        offset.view(),
    );
    standardize(device, rows, &norm.epsilon, &gain)
}

/// `rows * gain / sqrt(mean(rows²) + epsilon)` a row, with FP32 statistics and one rounding.
#[inline]
fn standardize(
    device: &mut Device,
    rows: &Spread<Hidden>,
    epsilon: &Scalar,
    gain: impl Argument<
        VeTensorShape<
            Chip,
            normalization::Cluster,
            FeatureSlices<Hidden>,
            m![(Batch, Hidden % ({ Chunk<Hidden> }) / 8), Hidden % 8 / 4],
            m![Hidden % 8 % 4],
        >,
    >,
) -> Spread<Hidden> {
    type Cluster = normalization::Cluster;
    type Slices = FeatureSlices<Hidden>;
    type Eights = Packets<m![Batch, Hidden % ({ Chunk<Hidden> }) / 8], m![Hidden % 8]>;
    let epsilon =
        contramap::<DmTensor<f32, Chip, Cluster, Slices, m![1 # 8]>, { Transport::Tdma }, (), _>(
            device, epsilon,
        );
    let epsilon =
        contramap::<VrfTensor<f32, _, _, _, m![1 # 8]>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            epsilon.view(),
        );
    let squares = reduce(
        &mut *device,
        Reduce::<
            { ReduceOp::Sum },
            DmTensor<f32, Chip, Cluster, m![256], m![Batch, 1 # 8]>,
            Along<Hidden, Eights, m![Batch], m![1 # 8], true>,
        >::on(
            |x| x.fours().square(),
            |sum| sum.div(const { Hidden::SIZE as f32 }).pad(),
        ),
        rows.view(),
    );
    let squares: DmTensor<f32, Chip, Cluster, Slices, m![Batch, 1 # 8]> = view::relabel(squares);
    let inverse = map(
        &mut *device,
        Map::<
            VrfTensor<f32, Chip, Cluster, Slices, m![Batch, 1 # 8]>,
            Packets<m![Batch], m![1 # 8]>,
            { Tu::Sub },
        >::on(|square| square.first().add(&epsilon).rsqrt().pad()),
        squares.view(),
    );
    map(
        device,
        Map::<Spread<Hidden>, Eights>::fours(|x| x.mul(&inverse).mul1(gain)),
        rows.view(),
    )
}

/// A branch added to its residual, both streamed: 64 rows of a slice's features fill its registers.
#[inline]
fn add(device: &mut Device, rows: &Spread<Hidden>, branch: &Spread<Hidden>) -> Spread<Hidden> {
    type Eights = m![Hidden % ({ Chunk<Hidden> }) / 8];
    zip_with(
        device,
        ZipWith::<Spread<Hidden>, Interleave<m![Batch], Eights>>::on(|pair| pair.zip_add()),
        (rows.view(), branch.view()),
    )
}

/// The live rows in the feature slices, eight a transfer.
#[inline]
fn spread<W: AxisName>(device: &mut Device, live: Live<(), Batch>, rows: &Rows<W>) -> Spread<W> {
    let mut spread = alloc::<Spread<W>>();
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
            |x| x.fours().square(),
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
        Map::<Heads<Count>, Eights>::fours(|x| x.mul(&inverse)),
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
        Map::<Heads<Count>, Eights>::fours(|x| x.mul(&scale)),
        normed.view(),
    )
}
