//! Attention of sixteen rows in one pass, each over its own paged history.
//!
//! - A row of fewer than sixteen KV heads leaves copies on most slices when it attends alone; here
//!   those slices and the second cluster hold other rows, so a pass costs what one row does.
//! - The rows of a pass read their windows together: a row whose history ends before the longest
//!   gathers nothing in the later ones, and its mask leaves them no share.

use super::partition::Geometry;
use super::{Cache, shard};
use crate::functional::attention::table::BlockIndex;
use crate::primitives::hardware::layout::Sixteen;
use crate::primitives::{Lengths, Transport, contramap, flat_map};
use crate::tensor::Chip;
use crate::tensor::cache::{Block, Blocks, KeyValue};
use furiosa_opt_std::prelude::*;

/// The rows of a pass.
pub(crate) type Pass = Sixteen;

type Cluster<R> = m![R % 16 / 8];
type Shards<R, Heads> = m![Heads, R % 8, Cache / 32];
type Merged<R, Heads> = m![Heads, R % 8, 1 # 16];

/// What a pass reads of a layer's cache: byte offsets of blocks and how many each window reads, the
/// additive mask of each token, and the most windows after its first that a row of each pass has.
pub(crate) struct History<'a, R: AxisName, Windows: AxisName> {
    pub(crate) blocks: &'a HbmTensor<i32, Chip, m![R, Windows, BlockIndex]>,
    pub(crate) lengths: &'a HbmTensor<i32, Chip, m![R, Windows]>,
    pub(crate) bias: &'a HbmTensor<f32, Chip, m![R, Windows, Cache]>,
    pub(crate) longest: &'a HbmTensor<i32, Chip, m![R / 16]>,
}

/// A pass's heads, a slice a row and a KV head: the query heads of each, whole.
pub(crate) type Heads<R, KvHeads, Groups, Head> =
    DmTensor<bf16, Chip, Cluster<R>, Merged<R, KvHeads>, m![1, Groups, Head]>;

type Shard<R, KvHeads, Groups, Head, const SCALE: usize> = Geometry<
    Chip,
    Cluster<R>,
    Shards<R, KvHeads>,
    m![KvHeads, R % 8, 16],
    Merged<R, KvHeads>,
    m![1],
    m![Groups],
    m![Head],
    m![Cache % 32],
    Cache,
    16,
    SCALE,
>;

/// The queries of a pass, a copy for each shard.
type Query<R, KvHeads, Groups, Head> =
    DmTensor<bf16, Chip, Cluster<R>, Shards<R, KvHeads>, m![1, Groups, Head]>;

/// One window of a pass: the keys and values of each row's blocks, and their mask.
struct Window<R: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName> {
    tokens: DmTensor<bf16, Chip, Cluster<R>, Shards<R, KvHeads>, m![1, KeyValue, Cache % 32, Head]>,
    bias: DmTensor<f32, Chip, Cluster<R>, Shards<R, KvHeads>, m![1, Groups, Cache % 32]>,
}

/// What a pass attends first, issued before the work that may run beside its transfers.
pub(crate) struct Landed<R: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName> {
    query: Query<R, KvHeads, Groups, Head>,
    rest: usize,
    first: Window<R, KvHeads, Groups, Head>,
}

type At<R> = m![R / 16 = 1 # (R / 16)];

#[inline]
fn window<R: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, Windows: AxisName>(
    device: &mut Device,
    (pass, at): (usize, usize),
    cache: &Blocks<KvHeads, Head>,
    history: &History<'_, R, Windows>,
) -> Window<R, KvHeads, Groups, Head> {
    let mut blocks: HbmTensor<i32, Chip, m![R % 16, BlockIndex]> = HbmTensor::new();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            history
                .blocks
                .view()
                .tile::<m![R / 16], 1, m![{ At<R> }, R % 16, Windows, BlockIndex]>(pass)
                .tile::<m![Windows], 1, m![
                    { At<R> }, R % 16, Windows = 1 # Windows, BlockIndex
                ]>(at),
            blocks.view_mut(),
        ),
    );
    let mut lengths: HbmTensor<i32, Chip, m![R % 16]> = HbmTensor::new();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            history
                .lengths
                .view()
                .tile::<m![R / 16], 1, m![{ At<R> }, R % 16, Windows]>(pass)
                .tile::<m![Windows], 1, m![{ At<R> }, R % 16, Windows = 1 # Windows]>(at),
            lengths.view_mut(),
        ),
    );
    let tokens = flat_map::<
        DmTensor<
            bf16,
            Chip,
            Cluster<R>,
            m![KvHeads, R % 8, BlockIndex / 2],
            m![1, KeyValue, BlockIndex % 2, Block, Head],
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
    // SAFETY: two consecutive blocks fill each shard's 32 token slots.
    let tokens: DmTensor<
        bf16,
        Chip,
        Cluster<R>,
        Shards<R, KvHeads>,
        m![1, KeyValue, Cache % 32, Head],
    > = unsafe { tokens.reshape() };
    let bias = contramap::<
        DmTensor<f32, Chip, Cluster<R>, Shards<R, KvHeads>, m![1, Groups, Cache % 32]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        history
            .bias
            .view()
            .tile::<m![R / 16], 1, m![{ At<R> }, R % 16, Windows, Cache]>(pass)
            .tile::<m![Windows], 1, m![{ At<R> }, R % 16, Windows = 1 # Windows, Cache]>(at),
    );
    Window { tokens, bias }
}

/// Issues the queries and the first window of pass `pass`.
#[inline]
pub(crate) fn land<
    R: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
>(
    device: &mut Device,
    pass: usize,
    queries: &HbmTensor<bf16, Chip, m![R, KvHeads, Groups, Head]>,
    cache: &Blocks<KvHeads, Head>,
    history: &History<'_, R, Windows>,
) -> Landed<R, KvHeads, Groups, Head> {
    const {
        assert!(
            KvHeads::SIZE == 2,
            "sixteen shards of eight rows fill a cluster"
        )
    };
    let mut longest: HbmTensor<i32, Chip, m![1]> = HbmTensor::new();
    contramap::<_, { Transport::Tdma }, (), _>(
        device,
        (
            history.longest.view().tile::<m![R / 16], 1, At<R>>(pass),
            longest.view_mut(),
        ),
    );
    let query = contramap::<
        DmTensor<bf16, Chip, Cluster<R>, m![KvHeads, R % 8, 16], m![1, Groups, Head]>,
        { Transport::Tdma },
        (),
        _,
    >(
        device,
        queries
            .view()
            .tile::<m![R / 16], 1, m![{ At<R> }, R % 16, KvHeads, Groups, Head]>(pass),
    );
    let first = window(&mut *device, (pass, 0), cache, history);
    Landed {
        // SAFETY: the copies become the shards that read the same query.
        query: unsafe { query.reshape() },
        rest: longest.extent::<m![Windows]>(),
        first,
    }
}

/// The rows of pass `pass` attended over their histories, scores multiplied by the FP32 of bits
/// `SCALE`.
#[inline]
pub(crate) fn attend<
    R: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    const SCALE: usize,
>(
    device: &mut Device,
    pass: usize,
    Landed { query, rest, first }: Landed<R, KvHeads, Groups, Head>,
    cache: &Blocks<KvHeads, Head>,
    history: &History<'_, R, Windows>,
) -> Heads<R, KvHeads, Groups, Head> {
    let first = weigh::<R, KvHeads, Groups, Head, SCALE>(&mut *device, &query, &first);
    <Shard<R, KvHeads, Groups, Head, SCALE> as shard::Partition>::folded(
        device,
        first,
        rest,
        |device, at| {
            let window = window(&mut *device, (pass, at), cache, history);
            weigh::<R, KvHeads, Groups, Head, SCALE>(device, &query, &window)
        },
    )
}

/// What each shard's keys give: its part of the values, and the log-sum-exp that weighs it.
type Part<R, KvHeads, Groups, Head, const SCALE: usize> = (
    shard::Partial<Shard<R, KvHeads, Groups, Head, SCALE>>,
    shard::Local<Shard<R, KvHeads, Groups, Head, SCALE>>,
);

#[inline]
fn weigh<R: AxisName, KvHeads: AxisName, Groups: AxisName, Head: AxisName, const SCALE: usize>(
    device: &mut Device,
    query: &Query<R, KvHeads, Groups, Head>,
    Window { tokens, bias }: &Window<R, KvHeads, Groups, Head>,
) -> Part<R, KvHeads, Groups, Head, SCALE> {
    let (mut partial, mut lse) = (DmTensor::new(), DmTensor::new());
    let half = |at: usize| {
        tokens
            .view()
            .tile::<m![KeyValue], 1, m![1, KeyValue = 1 # 2, Cache % 32, Head]>(at)
    };
    <Shard<R, KvHeads, Groups, Head, SCALE> as shard::Partition>::attend_precise::<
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
