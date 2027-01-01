//! Attention of `P` rows in one pass, each over its own paged history.
//!
//! - A row that attends alone leaves copies on the slices its KV heads do not fill; here those slices
//!   and the second cluster hold other rows, so a pass costs about what one row does.
//! - A KV head's window splits over the slices the rows of a pass leave it.
//! - The rows of a pass read their windows together: a row whose history ends before the longest
//!   gathers nothing in the later ones, and its mask leaves them no share.

use super::{Cache, shard};
use crate::functional::attention::ScaledDotProductAttention;
use crate::functional::attention::table::BlockIndex;
use crate::primitives::hardware::engine::SLICES;
use crate::primitives::{Lengths, Transport, contramap, flat_map};
use crate::tensor::cache::{Block, Blocks, KeyValue};
use crate::tensor::{Chip, dm, hbm, live::Live, prelude::*, scalar::F32, view};
use std::marker::PhantomData;

/// The keys of a window that one slice holds: a pass of `P` rows of `KvHeads` heads fills the slices.
#[derive(Clone, Debug)]
pub(crate) struct Held<P, KvHeads>(PhantomData<(P, KvHeads)>);

impl<P: AxisName, KvHeads: AxisName> AxisName for Held<P, KvHeads> {
    const NAME: Ident = Ident::new("Held");
    const SIZE: usize = {
        let shards = Parts::<P, KvHeads>::SIZE;
        assert!((Cache::SIZE / Block::SIZE).is_multiple_of(shards));
        Cache::SIZE / shards
    };
}

/// The cache blocks of [`Held`].
#[derive(Clone, Debug)]
pub(crate) struct HeldBlocks<P, KvHeads>(PhantomData<(P, KvHeads)>);

impl<P: AxisName, KvHeads: AxisName> AxisName for HeldBlocks<P, KvHeads> {
    const NAME: Ident = Ident::new("HeldBlocks");
    const SIZE: usize = Held::<P, KvHeads>::SIZE / Block::SIZE;
}

/// The slices a KV head's window spreads over.
#[derive(Clone, Debug)]
pub(crate) struct Parts<P, KvHeads>(PhantomData<(P, KvHeads)>);

impl<P: AxisName, KvHeads: AxisName> AxisName for Parts<P, KvHeads> {
    const NAME: Ident = Ident::new("Parts");
    const SIZE: usize = {
        let heads = P::SIZE / 2 * KvHeads::SIZE;
        assert!(P::SIZE.is_multiple_of(2) && SLICES.is_multiple_of(heads));
        SLICES / heads
    };
}

type Cluster<R, P> = m![R % P / (P / 2)];
type Own<P, KvHeads> = m![Cache % ({ Symbol<Held<P, KvHeads>> })];
type Shards<R, P, KvHeads> = m![KvHeads, R % (P / 2), Cache / ({ Symbol<Held<P, KvHeads>> })];
type Copies<R, P, KvHeads> = m![KvHeads, R % (P / 2), { Symbol<Parts<P, KvHeads>> }];
type Merged<R, P, KvHeads> = m![KvHeads, R % (P / 2), 1 # ({ Symbol<Parts<P, KvHeads>> })];

/// What a pass reads of a layer's cache: byte offsets of blocks and how many each window reads, the
/// additive mask of each token, and the most windows after its first that a row of each pass has.
pub(crate) struct History<'a, R: AxisName, P: AxisName, Windows: AxisName> {
    pub(crate) blocks: &'a HbmTensor<i32, Chip, m![R, Windows, BlockIndex]>,
    pub(crate) lengths: &'a HbmTensor<i32, Chip, m![R, Windows]>,
    pub(crate) bias: &'a HbmTensor<f32, Chip, m![R, Windows, Cache]>,
    pub(crate) longest: &'a HbmTensor<i32, Chip, m![R / P]>,
}

/// A pass's heads, a slice a row and a KV head: the query heads of each, whole.
pub(crate) type Heads<R, P, KvHeads, Groups, Head> =
    DmTensor<bf16, Chip, Cluster<R, P>, Merged<R, P, KvHeads>, m![1, Groups, Head]>;

/// The geometry of a pass, its scores multiplied by the FP32 of bits `SCALE`.
struct Shard<R, P, KvHeads, Groups, Head, const SCALE: usize>(
    PhantomData<(R, P, KvHeads, Groups, Head)>,
);

impl<
    R: AxisName,
    P: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
> shard::Partition for Shard<R, P, KvHeads, Groups, Head, SCALE>
{
    type Chip = Chip;
    type Cluster = Cluster<R, P>;
    type Slices = Shards<R, P, KvHeads>;
    type Agreed = Copies<R, P, KvHeads>;
    type Merged = Merged<R, P, KvHeads>;
    type Rows = m![1];
    type Groups = m![Groups];
    type Head = m![Head];
    type Keys = Own<P, KvHeads>;
    type Key = Cache;

    const SHARDS: usize = Parts::<P, KvHeads>::SIZE;
    const DIVISOR: f32 = F32::<SCALE>::DIVISOR;
}

/// The queries of a pass, a copy for each shard.
type Query<R, P, KvHeads, Groups, Head> =
    DmTensor<bf16, Chip, Cluster<R, P>, Shards<R, P, KvHeads>, m![1, Groups, Head]>;

/// One window of a pass: the keys and values of each row's blocks, and their mask.
struct Window<R: AxisName, P: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName> {
    tokens: DmTensor<
        bf16,
        Chip,
        Cluster<R, P>,
        Shards<R, P, KvHeads>,
        m![1, KeyValue, { Own<P, KvHeads> }, Head],
    >,
    bias: DmTensor<
        f32,
        Chip,
        Cluster<R, P>,
        Shards<R, P, KvHeads>,
        m![1, Groups, { Own<P, KvHeads> }],
    >,
}

/// What a pass attends first, issued before the work that may run beside its transfers.
pub(crate) struct Landed<
    R: AxisName,
    P: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
> {
    query: Query<R, P, KvHeads, Groups, Head>,
    rest: usize,
    first: Window<R, P, KvHeads, Groups, Head>,
}

type At<R, P> = m![R / P = 1 # (R / P)];

/// What each shard's keys give: its part of the values, and the log-sum-exp that weighs it.
type Part<R, P, KvHeads, Groups, Head, const SCALE: usize> = (
    shard::Partial<Shard<R, P, KvHeads, Groups, Head, SCALE>>,
    shard::Local<Shard<R, P, KvHeads, Groups, Head, SCALE>>,
);

impl<R: AxisName, P: AxisName, Windows: AxisName> History<'_, R, P, Windows> {
    /// Issues the queries and the first window of pass `pass`.
    #[inline(always)]
    #[expect(dead_code, reason = "no schedule calls it since each holds its own")]
    pub(crate) fn land<KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
        &self,
        device: &mut Device,
        pass: usize,
        queries: &HbmTensor<bf16, Chip, m![R, KvHeads, Groups, Head]>,
        cache: &Blocks<KvHeads, Head>,
    ) -> Landed<R, P, KvHeads, Groups, Head> {
        let query = Window::<R, P, KvHeads, Groups, Head>::queries(device, pass, queries);
        let rest = self.rest(device, pass);
        let first = Window::load(&mut *device, (pass, 0), cache, self);
        Landed { query, rest, first }
    }
}

/// The rows of pass `pass` attended over their histories, scores multiplied by the FP32 of bits
/// `SCALE`.
impl<
    R: AxisName,
    P: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    const SCALE: usize,
> ScaledDotProductAttention
    for (
        usize,
        Landed<R, P, KvHeads, Groups, Head>,
        &Blocks<KvHeads, Head>,
        &History<'_, R, P, Windows>,
        F32<SCALE>,
    )
{
    type Output = Heads<R, P, KvHeads, Groups, Head>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (pass, Landed { query, rest, first }, cache, history, _) = self;
        let first = first.weigh::<SCALE>(&mut *device, &query);
        <Shard<R, P, KvHeads, Groups, Head, SCALE> as shard::Partition>::folded(
            device,
            first,
            rest,
            |device, at| {
                let window = Window::load(&mut *device, (pass, at), cache, history);
                window.weigh::<SCALE>(device, &query)
            },
        )
    }
}

/// The live rows attended over their histories, a pass after another, scores multiplied by the FP32
/// of bits `SCALE`: each window issues before the one before it is weighed, a pass's first under the
/// last of the pass before.
impl<
    R: AxisName,
    P: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    const SCALE: usize,
> ScaledDotProductAttention
    for (
        Live<(), R>,
        &HbmTensor<bf16, Chip, m![R, KvHeads, Groups, Head]>,
        &Blocks<KvHeads, Head>,
        &History<'_, R, P, Windows>,
        F32<SCALE>,
    )
{
    type Output = HbmTensor<bf16, Chip, m![R, KvHeads, Groups, Head]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (live, queries, cache, history, _) = self;
        let mut attended = hbm();
        let passes = live.count::<P>();
        let mut query = Window::<R, P, KvHeads, Groups, Head>::queries(device, 0, queries);
        let mut first =
            Window::<R, P, KvHeads, Groups, Head>::load::<Windows>(device, (0, 0), cache, history);
        for pass in 0..passes {
            let rest = history.rest(&mut *device, pass);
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
                Window::<R, P, KvHeads, Groups, Head>::load::<Windows>(
                    device,
                    (pass, at),
                    cache,
                    history,
                )
            };
            let mut next = following(device, 0);
            let (mut carry, mut running) = first.weigh::<SCALE>(&mut *device, &query);
            for at in 0..rest {
                let held = next;
                next = following(device, at + 1);
                let (partial, lse) = held.weigh::<SCALE>(&mut *device, &query);
                (carry, running) =
                    <Shard<R, P, KvHeads, Groups, Head, SCALE> as shard::Partition>::fold(
                        device, &carry, &running, &partial, &lse,
                    );
            }
            let heads = <Shard<R, P, KvHeads, Groups, Head, SCALE> as shard::Partition>::joined(
                &mut *device,
                (carry, running),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    heads.view(),
                    view::tile::<
                        m![R / P],
                        1,
                        m![R / P = 1 #{!} (R / P), R % P, KvHeads, Groups, Head],
                        _,
                    >(attended.view_mut(), pass),
                ),
            );
            query = Window::queries(&mut *device, after, queries);
            first = next;
        }
        attended
    }
}

impl<R: AxisName, P: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Window<R, P, KvHeads, Groups, Head>
{
    #[inline(always)]
    fn load<Windows: AxisName>(
        device: &mut Device,
        (pass, at): (usize, usize),
        cache: &Blocks<KvHeads, Head>,
        history: &History<'_, R, P, Windows>,
    ) -> Window<R, P, KvHeads, Groups, Head> {
        let mut blocks: HbmTensor<i32, Chip, m![R % P, BlockIndex]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![Windows],
                    1,
                    m![ { At<R, P> }, R % P, Windows = 1 # Windows, BlockIndex ],
                    _,
                >(
                    view::tile::<m![R / P], 1, m![{ At<R, P> }, R % P, Windows, BlockIndex], _>(
                        history.blocks.view(),
                        pass,
                    ),
                    at,
                ),
                blocks.view_mut(),
            ),
        );
        let mut lengths: HbmTensor<i32, Chip, m![R % P]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<m![Windows], 1, m![{ At<R, P> }, R % P, Windows = 1 # Windows], _>(
                    view::tile::<m![R / P], 1, m![{ At<R, P> }, R % P, Windows], _>(
                        history.lengths.view(),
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
                Cluster<R, P>,
                m![KvHeads, R % (P / 2), BlockIndex / ({ Symbol<HeldBlocks<P, KvHeads>> })],
                m![1, KeyValue, BlockIndex % ({ Symbol<HeldBlocks<P, KvHeads>> }), Block, Head],
            >,
            (),
            _,
        >(
            device,
            (
                &cache.tokens,
                &blocks,
                // Every entry of a table names a readable block, and the mask hides what a row
                // reads past its own.
                Lengths::<m![BlockIndex], _, true>::new(&lengths, 0),
            ),
        );
        let tokens: DmTensor<
            bf16,
            Chip,
            Cluster<R, P>,
            Shards<R, P, KvHeads>,
            m![1, KeyValue, { Own<P, KvHeads> }, Head],
        > = view::relabel(tokens);
        let bias = contramap::<
            DmTensor<
                f32,
                Chip,
                Cluster<R, P>,
                Shards<R, P, KvHeads>,
                m![1, Groups, { Own<P, KvHeads> }],
            >,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::tile::<m![Windows], 1, m![{ At<R, P> }, R % P, Windows = 1 # Windows, Cache], _>(
                view::tile::<m![R / P], 1, m![{ At<R, P> }, R % P, Windows, Cache], _>(
                    history.bias.view(),
                    pass,
                ),
                at,
            ),
        );
        Window { tokens, bias }
    }
}

impl<R: AxisName, P: AxisName, Windows: AxisName> History<'_, R, P, Windows> {
    /// The most windows after its first that a row of pass `pass` attends.
    #[inline(always)]
    fn rest(&self, device: &mut Device, pass: usize) -> usize {
        let mut longest: HbmTensor<i32, Chip, m![1]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<m![R / P], 1, At<R, P>, _>(self.longest.view(), pass),
                longest.view_mut(),
            ),
        );
        longest.extent::<m![Windows]>()
    }
}

impl<R: AxisName, P: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Window<R, P, KvHeads, Groups, Head>
{
    /// The queries of pass `pass`, a copy for each shard.
    #[inline(always)]
    fn queries(
        device: &mut Device,
        pass: usize,
        queries: &HbmTensor<bf16, Chip, m![R, KvHeads, Groups, Head]>,
    ) -> Query<R, P, KvHeads, Groups, Head> {
        let query = contramap::<
            DmTensor<bf16, Chip, Cluster<R, P>, Copies<R, P, KvHeads>, m![1, Groups, Head]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::tile::<m![R / P], 1, m![{ At<R, P> }, R % P, KvHeads, Groups, Head], _>(
                queries.view(),
                pass,
            ),
        );
        view::relabel(query)
    }

    #[inline(always)]
    fn weigh<const SCALE: usize>(
        &self,
        device: &mut Device,
        query: &Query<R, P, KvHeads, Groups, Head>,
    ) -> Part<R, P, KvHeads, Groups, Head, SCALE> {
        let Window { tokens, bias } = self;
        let (mut partial, mut lse) = (dm(), dm());
        let half = |at: usize| {
            view::tile::<m![KeyValue], 1, m![1, KeyValue = 1 # 2, { Own<P, KvHeads> }, Head], _>(
                tokens.view(),
                at,
            )
        };
        <Shard<R, P, KvHeads, Groups, Head, SCALE> as shard::Partition>::attend_precise::<
            m![1],
            _,
            _,
            _,
            _,
            _,
        >(
            device,
            query.view(),
            half(0),
            half(1),
            bias.view(),
            partial.view_mut(),
            lse.view_mut(),
        );
        (partial, lse)
    }
}
