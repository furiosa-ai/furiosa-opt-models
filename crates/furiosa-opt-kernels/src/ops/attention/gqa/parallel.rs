//! Batched paged attention on independent head partitions. A group of lanes reads a
//! window for each row, sharing a query over the sixteen 32-token shards of its head.

use super::{Cache, Pages, Windowed, partition::Geometry, shard};
use crate::Op;
use crate::ops::attention::softmax::merge;
use crate::ops::index::table::BlockIndex;
use crate::tensor::{
    axis::Lanes,
    cache::{Block, Blocks, KeyValue},
};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

// Assign one KV head per cluster on two-head shards of at least sixteen rows.
// This keeps all sixteen 32-token shards on the same reduction tree while
// doubling the number of rows evaluated in a single pass.
#[derive(Clone, Debug)]
struct Heads<R, H>(PhantomData<(R, H)>);
impl<R: AxisName, H: AxisName> AxisName for Heads<R, H> {
    const NAME: Ident = Ident::new("HeadsPerCluster");
    const SIZE: usize = if H::SIZE == 2 && R::SIZE.is_multiple_of(16) {
        1
    } else {
        H::SIZE
    };
}
type Cluster<R, H> = m![H / ({Symbol<Heads<R,H>>}) # 2];
type Local<R, H> = m![H % ({Symbol<Heads<R,H>>})];

#[derive(Clone, Debug)]
struct Layout<R, H>(PhantomData<(R, H)>);
impl<R: AxisName, H: AxisName> AxisName for Layout<R, H> {
    const NAME: Ident = Ident::new("QueryRows");
    const SIZE: usize = if Heads::<R, H>::SIZE < H::SIZE {
        16
    } else {
        Lanes::<R>::SIZE
    };
}

// One tile gathers a window of KV blocks for every query. During prefill
// each of the 16 hardware lanes carries eight rows, sharing the command
// overhead of the gather and the softmax merge.
#[derive(Clone, Debug)]
struct Tile<R, H>(PhantomData<(R, H)>);
impl<R: AxisName, H: AxisName> AxisName for Tile<R, H> {
    const NAME: Ident = Ident::new("QueryTile");
    const SIZE: usize = if H::SIZE == 2 && R::SIZE.is_multiple_of(128) {
        128
    } else {
        Layout::<R, H>::SIZE
    };
}

impl<R: AxisName, H: AxisName> Layout<R, H> {
    type Groups = m![R / ({ Symbol<Tile<R,H>> })];
    type Rows = m![R % ({ Symbol<Tile<R,H>> })];
    // Rows per lane, outermost in the tile to preserve query order.
    type Count = m![{ Self::Rows } / ({ Symbol<Self> })];
    type Lanes = m![R % ({ Symbol<Self> })];
    type Selected = m![{Self::Groups} = 1 # ({Self::Groups})];
    type Elements<Inner: M> = m![{ Self::Selected }, { Self::Rows }, { Inner }];
    type GroupMut<Inner: M> = m![{Self::Groups} = 1 #{!} ({Self::Groups}), {Self::Rows}, {Inner}];
}

type Slices<R, H> =
    m![{Local<R,H>}, { Layout<R,H>::Lanes } # (16 / ({Symbol<Heads<R,H>>})), Cache / 32];
type Agreed<R, H> = m![{Local<R,H>}, { Layout<R,H>::Lanes } # (16 / ({Symbol<Heads<R,H>>})), 16];
type Merged<R, H> =
    m![{Local<R,H>}, { Layout<R,H>::Lanes } # (16 / ({Symbol<Heads<R,H>>})), 1 # 16];
type Partition<R, H, G, D, const SCALE: usize, X> = Geometry<
    X,
    Cluster<R, H>,
    Slices<R, H>,
    Agreed<R, H>,
    Merged<R, H>,
    Layout<R, H>::Count,
    m![G],
    m![D],
    m![Cache % 32],
    Cache,
    16,
    SCALE,
>;
type KeysValues<R, H, D, X, Histories> =
    DmTensor<bf16, X, Cluster<R, H>, Slices<R, H>, m![{ Histories }, KeyValue, Cache % 32, D]>;
type Mask<R, H, X> =
    DmTensor<f32, X, Cluster<R, H>, Slices<R, H>, m![{Layout<R,H>::Count}, Cache % 32]>;
type Rows<R, H, G, D, X> = HbmTensor<bf16, X, m![R, H, G, D]>;

impl<R: AxisName, H: AxisName, G: AxisName, D: AxisName, W: AxisName, X: M, const SCALE: usize>
    Op<(
        &Rows<R, H, G, D, X>,
        &Blocks<H, D, bf16, X>,
        &Pages<R, W, X>,
        usize,
    )> for Windowed<H, G, D, SCALE>
{
    type Output = Rows<R, H, G, D, X>;

    /// The caller reads the number of additional windows once per launch. Padded block
    /// offsets must be readable. The additive mask hides tokens outside the visible interval.
    fn forward(
        &self,
        device: &mut Device,
        (query, pool, pages, rest): (
            &Rows<R, H, G, D, X>,
            &Blocks<H, D, bf16, X>,
            &Pages<R, W, X>,
            usize,
        ),
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        for group in 0..<Layout<R, H>::Groups as M>::SIZE {
            self.group::<R, W, X, false, Layout<R, H>::Count>(
                device,
                query,
                pool,
                pages,
                rest,
                group,
                &mut output,
                |_| (),
            );
        }
        output
    }
}

impl<H: AxisName, G: AxisName, D: AxisName, const SCALE: usize> Windowed<H, G, D, SCALE> {
    /// In each tile of 128 queries, the last 16 global page lists cover
    /// their respective lanes when every earlier list is a matching prefix.
    /// The caller checks this condition before setting `shared_prefix`.
    /// Every query retains its own mask, including in partial windows.
    pub fn global_prefill<R: AxisName, W: AxisName, X: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &Pages<R, W, X>,
        rest: usize,
        shared_prefix: bool,
    ) -> Rows<R, H, G, D, X> {
        self.global_prefetched(device, query, pool, pages, rest, shared_prefix, |_| ())
    }

    /// Invoke the transfer once, after the first gather when the prefix
    /// is shared, or after attention when each row needs its own history.
    pub(crate) fn global_prefetched<R: AxisName, W: AxisName, X: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &Pages<R, W, X>,
        rest: usize,
        shared_prefix: bool,
        mut prefetch: impl FnMut(&mut Device),
    ) -> Rows<R, H, G, D, X> {
        const {
            assert!(R::SIZE.is_multiple_of(128) && H::SIZE == 2 && W::SIZE > 1);
        }
        if shared_prefix {
            let mut output = HbmTensor::new();
            for group in 0..<Layout<R, H>::Groups as M>::SIZE {
                self.group::<R, W, X, false, m![1]>(
                    device,
                    query,
                    pool,
                    pages,
                    rest,
                    group,
                    &mut output,
                    |device| {
                        if group == 0 {
                            prefetch(device);
                        }
                    },
                );
            }
            output
        } else {
            let result = self.forward(device, (query, pool, pages, rest));
            prefetch(device);
            result
        }
    }

    /// For a single group of decode rows, issue the transfer of the output
    /// coefficients immediately after gathering the final window.
    pub(crate) fn prefetched<R: AxisName, W: AxisName, X: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &Pages<R, W, X>,
        rest: usize,
        prefetch: impl FnMut(&mut Device),
    ) -> Rows<R, H, G, D, X> {
        const {
            assert!(<Layout<R, H>::Groups as M>::SIZE == 1);
        }
        let mut output = HbmTensor::new();
        self.group::<R, W, X, true, Layout<R, H>::Count>(
            device,
            query,
            pool,
            pages,
            rest,
            0,
            &mut output,
            prefetch,
        );
        output
    }

    fn group<R: AxisName, W: AxisName, X: M, const LAST: bool, Histories: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &Pages<R, W, X>,
        rest: usize,
        group: usize,
        output: &mut Rows<R, H, G, D, X>,
        mut prefetch: impl FnMut(&mut Device),
    ) {
        const {
            assert!(
                16 % H::SIZE == 0 && Layout::<R, H>::Lanes::SIZE <= 16 / <Local<R, H> as M>::SIZE
            );
            assert!(W::SIZE > 0);
            assert!(
                Histories::SIZE == Layout::<R, H>::Count::SIZE
                    || (Histories::SIZE == 1 && Layout::<R, H>::Count::SIZE == 8 && W::SIZE > 1)
            );
        }
        let q: DmTensor<bf16, X, Cluster<R, H>, Agreed<R, H>, m![{Layout<R,H>::Count}, G, D]> =
            query
                .view()
                .tile::<Layout<R, H>::Groups, 1, Layout<R, H>::Elements<m![H, G, D]>>(group)
                .to_dm(&mut device.tdma);
        // SAFETY: each copy of the query feeds one shard in the same physical slice.
        let q: DmTensor<bf16, X, Cluster<R, H>, Slices<R, H>, m![{Layout<R,H>::Count}, G, D]> =
            unsafe { q.reshape() };
        let load = |device: &mut Device, window: usize| {
            let kv: DmTensor<
                bf16,
                X,
                Cluster<R, H>,
                m![{Local<R,H>}, { Layout<R,H>::Lanes } # (16 / ({Symbol<Heads<R,H>>})), BlockIndex / 2],
                m![{ Histories }, KeyValue, BlockIndex % 2, Block, D],
            > = if const { W::SIZE == 1 && <Layout<R, H>::Groups as M>::SIZE == 1 } {
                // One local window and one row tile already occupy the
                // complete tables. Gather without staging another HBM copy.
                pool.tokens
                    .gather::<m![1], m![Block, KeyValue, H, D]>()
                    .by_byte_offsets(&pages.table)
                    .prefix::<m![BlockIndex], _>(&pages.lengths, 0)
                    .to_dm(&mut device.tdma)
            } else {
                type Counts<R, H, W> =
                    m![W = 1 # W, { Layout<R,H>::Selected }, { Layout<R,H>::Rows }];
                let table = pages
                    .table
                    .view()
                    .tile::<m![W], 1, m![R, W = 1 # W, BlockIndex]>(window)
                    .tile::<Layout<R, H>::Groups, 1, Layout<R, H>::Elements<m![W = 1 # W, BlockIndex]>>(group);
                let counts = pages
                    .lengths
                    .view()
                    .tile::<m![W], 1, m![W = 1 # W, R]>(window)
                    .tile::<Layout<R, H>::Groups, 1, Counts<R, H, W>>(group);
                type ReadRows<R, H, Histories> = m![{Histories}, {Layout<R,H>::Lanes}];
                let mut offsets: HbmTensor<i32, X, m![{ReadRows<R,H,Histories>}, BlockIndex]> =
                    HbmTensor::new();
                let mut lengths: HbmTensor<i32, X, ReadRows<R, H, Histories>> = HbmTensor::new();
                if const { Histories::SIZE == Layout::<R, H>::Count::SIZE } {
                    table.to_hbm_view(&mut device.tdma, offsets.view_mut());
                    counts.to_hbm_view(&mut device.tdma, lengths.view_mut());
                } else {
                    // Read only the final list of each lane. Both contractions
                    // can reuse one copy of K and V across all eight queries.
                    type Last<R, H> = m![{ Layout<R,H>::Selected }, { Layout<R,H>::Count } = 1 # ({ Layout<R,H>::Count }), { Layout<R,H>::Lanes }];
                    let last = Layout::<R, H>::Count::SIZE - 1;
                    table
                        .tile::<Layout<R, H>::Count, 1, m![{ Last<R,H> }, W = 1 # W, BlockIndex]>(
                            last,
                        )
                        .to_hbm_view(&mut device.tdma, offsets.view_mut());
                    counts
                        .tile::<Layout<R, H>::Count, 1, m![W = 1 # W, { Last<R,H> }]>(last)
                        .to_hbm_view(&mut device.tdma, lengths.view_mut());
                }
                pool.tokens
                    .gather::<m![1], m![Block, KeyValue, H, D]>()
                    .by_byte_offsets(&offsets)
                    .prefix::<m![BlockIndex], _>(&lengths, 0)
                    .to_dm(&mut device.tdma)
            };
            // SAFETY: each shard holds two consecutive blocks of 16 tokens.
            let kv: KeysValues<R, H, D, X, Histories> = unsafe { kv.reshape() };
            let bias: Mask<R, H, X> = pages
                .bias
                .view()
                .tile::<m![W], 1, m![R,W = 1 # W,Cache]>(window)
                .tile::<Layout<R, H>::Groups, 1, Layout<R, H>::Elements<m![W = 1 # W,Cache]>>(group)
                .to_dm(&mut device.tdma);
            (kv, bias)
        };
        let compute =
            |device: &mut Device, kv: KeysValues<R, H, D, X, Histories>, bias: Mask<R, H, X>| {
                let mut partial = shard::Partial::<Partition<R, H, G, D, SCALE, X>>::new();
                let mut lse = shard::Local::<Partition<R, H, G, D, SCALE, X>>::new();
                <Partition<R, H, G, D, SCALE, X> as shard::Partition>::attend_precise::<
                    Layout<R, H>::Count,
                    Histories,
                    Layout<R, H>::Count,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    q.view(),
                    kv.view()
                        .tile::<m![KeyValue], 1, m![{Histories},KeyValue = 1 # 2,Cache % 32,D]>(0),
                    kv.view()
                        .tile::<m![KeyValue], 1, m![{Histories},KeyValue = 1 # 2,Cache % 32,D]>(1),
                    bias.view(),
                    partial.view_mut(),
                    lse.view_mut(),
                );
                (partial, lse)
            };
        // Prefill amortizes the projection transfer across many rows.
        // For decode, issuing it after the last gather prevents earlier
        // windows from blocking subsequent KV reads on the DMA engine.
        let (kv, bias) = load(device, 0);
        if (const { !LAST || W::SIZE == 1 }) || rest == 0 {
            prefetch(device);
        }
        let (partial, lse) = compute(device, kv, bias);
        let merged = <Partition<R, H, G, D, SCALE, X> as shard::Partition>::remaining(
            device,
            rest,
            partial,
            lse,
            |device, window| {
                let (kv, bias) = load(device, window);
                if (const { LAST && W::SIZE > 1 }) && window == rest {
                    prefetch(device);
                }
                compute(device, kv, bias)
            },
        );
        merged.view().to_hbm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<Layout<R, H>::Groups, 1, Layout<R, H>::GroupMut<m![H, G, D]>>(group),
        );
    }
}

// Each of the 32 lanes sees four or eight consecutive prompt queries.
type SlidingRows<R> = m![R % (R / 32)];
type SlidingLanes<R> = m![R / (R / 32)];

impl<H: AxisName, G: AxisName, D: AxisName, const SCALE: usize> Windowed<H, G, D, SCALE> {
    /// Prefill a local window of 128 tokens with up to 15 masked positions
    /// at its start. Eight 32-token shards are sufficient, so each cluster
    /// processes all queries for one KV head. The caller supplies block-aligned
    /// offsets with the visible interval inside that prefix. Set `shared`
    /// only if the penultimate list covers every earlier list in each
    /// of 16 equal groups of consecutive queries.
    pub fn sliding_prefill<R: AxisName, W: AxisName, X: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &Pages<R, W, X>,
        shared: bool,
    ) -> Rows<R, H, G, D, X> {
        self.sliding_prefetched(device, query, pool, pages, shared, |_| ())
            .0
    }

    /// Dispatch the following projection transfer after the cache and
    /// visibility mask reach DM. The attention commands can then overlap it.
    pub(crate) fn sliding_prefetched<R: AxisName, W: AxisName, X: M, T>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &Pages<R, W, X>,
        shared: bool,
        prefetch: impl FnOnce(&mut Device) -> T,
    ) -> (Rows<R, H, G, D, X>, T) {
        type PackedShards<R> = m![{SlidingLanes<R>}, Cache % 256 / 32];
        type Replicas<R> = m![{SlidingLanes<R>}, 8];
        type ResultSlices<R> = m![{SlidingLanes<R>},1 # 8];
        type Short<R, H, G, D, X, const SCALE: usize> = Geometry<
            X,
            m![H],
            PackedShards<R>,
            Replicas<R>,
            ResultSlices<R>,
            SlidingRows<R>,
            m![G],
            m![D],
            m![Cache % 32],
            Cache,
            8,
            SCALE,
        >;
        const {
            assert!(H::SIZE == 2 && W::SIZE == 1 && (R::SIZE == 128 || R::SIZE == 256));
        }
        let q: DmTensor<bf16, X, m![H], Replicas<R>, m![{ SlidingRows<R> }, G, D]> =
            query.to_dm(&mut device.tdma);
        // SAFETY: each query copy feeds one local shard in the same slice.
        let q: DmTensor<bf16, X, m![H], PackedShards<R>, m![{ SlidingRows<R> }, G, D]> =
            unsafe { q.reshape() };
        type Lanes<R> = m![{SlidingLanes<R>}, BlockIndex % 16 / 2];
        type Items<D> = m![KeyValue, BlockIndex % 2, Block, D];
        let kv: DmTensor<bf16, X, m![H], Lanes<R>, m![{SlidingRows<R>},{Items<D>}]> = if shared {
            // The last row of an aligned lane pair can start on a new page.
            // Read its list and the penultimate list independently.
            axes![LaneHalf = 2];
            type PairLanes<R> = m![R / (R / 16), LaneHalf, BlockIndex % 16 / 2];
            type Runs<R> = m![R / (R / 16), R % 2];
            type Pairs<R> = m![R % (R / 16) / 2];
            type Last<R> = m![R / (R/16), {Pairs<R>}=1#({Pairs<R>}),R%2];
            let last_pair = Pairs::<R>::SIZE - 1;
            let mut offsets: HbmTensor<i32, X, m![{Runs<R>}, BlockIndex % 16]> = HbmTensor::new();
            pages.table.view()
                .tile::<Pairs<R>,1,m![{Last<R>},W,BlockIndex]>(last_pair)
                .tile::<m![BlockIndex/16],1,m![{Last<R>},W,BlockIndex / 16 = 1 # 2, BlockIndex % 16]>(0)
                .to_hbm_view(&mut device.tdma,offsets.view_mut());
            let mut lengths: HbmTensor<i32, X, Runs<R>> = HbmTensor::new();
            pages
                .lengths
                .view()
                .tile::<Pairs<R>, 1, m![W,{Last<R>}]>(last_pair)
                .to_hbm_view(&mut device.tdma, lengths.view_mut());
            // Each lane receives both lists. The anonymous two-way
            // broadcast avoids copying the first list between slices.
            let pair: DmTensor<
                bf16,
                X,
                m![H],
                m![R / (R / 16), 2, BlockIndex % 16 / 2],
                m![R % 2, {Items<D>}],
            > = pool
                .tokens
                .gather::<m![1], m![Block, KeyValue, H, D]>()
                .by_byte_offsets(&offsets)
                .prefix::<m![BlockIndex % 16], _>(&lengths, 0)
                .to_dm(&mut device.tdma);
            type List<R> = m![R % 2 / 1];
            type OneList<R, D> = m![{List<R>} = 1 # 2, {Items<D>}];
            // SAFETY: label the replica axis without moving any data.
            // LaneHalf selects which replica consumes the last list.
            let pair: DmTensor<bf16, X, m![H], PairLanes<R>, m![R % 2, {Items<D>}]> =
                unsafe { pair.reshape() };
            let first = pair.view().tile::<List<R>, 1, OneList<R, D>>(0);
            // Broadcast the first list, then replace only the last query.
            // Individual masks still determine the visible keys in each row.
            type Streams<R, D> = m![{SlidingRows<R>}, KeyValue, BlockIndex % 2, Block, D / 16];
            let mut kv: DmTensor<bf16, X, m![H], PairLanes<R>, m![{SlidingRows<R>},{Items<D>}]> =
                device
                    .main
                    .begin(first)
                    .fetch::<Streams<R, D>, m![D % 16]>()
                    .collect::<Streams<R, D>, m![D % 16]>()
                    .commit_trim::<m![D % 16]>()
                    .commit();
            pair.view()
                .slice_tile::<m![LaneHalf], 1, m![R/(R/16), LaneHalf=1#2,BlockIndex%16/2]>(1)
                .tile::<List<R>,1,OneList<R,D>>(1)
                .to_dm_view(
                    &mut device.tdma,
                    kv.view_mut()
                        .slice_tile::<m![LaneHalf], 1, m![R/(R/16), LaneHalf=1#{!}2,BlockIndex%16/2]>(1)
                        .tile::<SlidingRows<R>, 1, m![{SlidingRows<R>}=1#{!}(R/32),{Items<D>}]>(
                            SlidingRows::<R>::SIZE - 1,
                        ),
                );
            // SAFETY: two adjacent lanes per pair reconstruct the original
            // 32-lane slice order. Every shard stays in its physical slice.
            unsafe { kv.reshape() }
        } else {
            let mut offsets: HbmTensor<i32, X, m![R, BlockIndex % 16]> = HbmTensor::new();
            pages
                .table
                .view()
                .tile::<m![BlockIndex / 16], 1, m![R,W,BlockIndex/16=1#2,BlockIndex%16]>(0)
                .to_hbm_view(&mut device.tdma, offsets.view_mut());
            pool.tokens
                .gather::<m![1], m![Block, KeyValue, H, D]>()
                .by_byte_offsets(&offsets)
                .prefix::<m![BlockIndex % 16], _>(&pages.lengths, 0)
                .to_dm(&mut device.tdma)
        };
        // SAFETY: two consecutive 16-token blocks form one 32-token shard.
        let kv: DmTensor<
            bf16,
            X,
            m![H],
            PackedShards<R>,
            m![{ SlidingRows<R> }, KeyValue, Cache % 32, D],
        > = unsafe { kv.reshape() };
        let bias: DmTensor<f32, X, m![H], PackedShards<R>, m![{ SlidingRows<R> }, Cache % 32]> =
            pages
                .bias
                .view()
                .tile::<m![Cache / 256], 1, m![R,W, Cache / 256 = 1 # 2, Cache % 256]>(0)
                .to_dm(&mut device.tdma);
        let weight = prefetch(device);
        let mut partial = shard::Partial::<Short<R, H, G, D, X, SCALE>>::new();
        let mut lse = shard::Local::<Short<R, H, G, D, X, SCALE>>::new();
        <Short<R, H, G, D, X, SCALE> as shard::Partition>::attend_precise::<
            SlidingRows<R>,
            SlidingRows<R>,
            SlidingRows<R>,
            _,
            _,
            _,
            _,
            _,
        >(
            device,
            q.view(),
            kv.view()
                .tile::<m![KeyValue], 1, m![{ SlidingRows<R> }, KeyValue = 1 # 2, Cache % 32, D]>(
                    0,
                ),
            kv.view()
                .tile::<m![KeyValue], 1, m![{ SlidingRows<R> }, KeyValue = 1 # 2, Cache % 32, D]>(
                    1,
                ),
            bias.view(),
            partial.view_mut(),
            lse.view_mut(),
        );
        let total = sliding_divisor::<R, H, G, X>(device, &lse);
        let top = merge::maximum::<Cache, m![1], m![{ SlidingRows<R> }, G], Replicas<R>, _, _, _, _>(
            device,
            lse.view(),
        );
        let merged: DmTensor<bf16, X, m![H], ResultSlices<R>, m![{ SlidingRows<R> }, G, D]> =
            merge::weighted::<Cache, m![1], m![{ SlidingRows<R> }, G], m![D], _, _, _, _, _, _, _>(
                device,
                (partial.view(), lse.view()),
                top,
                total,
            );
        (merged.to_hbm(&mut device.tdma), weight)
    }
}

/// The full merge adds one sixteenth of epsilon on each shard *before* the
/// inter-slice reduction. Preserve that FP32 addition tree, including the
/// masked shards. Only the scalar statistics need the original 16-way layout.
fn sliding_divisor<R: AxisName, H: AxisName, G: AxisName, X: M>(
    device: &mut Device,
    lses: &DmTensor<
        f32,
        X,
        m![H],
        m![{SlidingLanes<R>}, Cache % 256 / 32],
        m![{ SlidingRows<R> }, G, 1 # 8],
    >,
) -> VrfTensor<
    f32,
    X,
    m![H],
    m![{SlidingLanes<R>}, Cache % 256 / 32],
    m![{m![{ SlidingRows<R> }, G]}, 1 # 8],
> {
    type Active<R> = m![R / (R / 2) = 1 # 2, R % (R / 2) / (R / 32),Cache % 256 / 32];
    let mut totals: DmTensor<
        f32,
        X,
        m![H],
        m![{SlidingLanes<R>}, Cache % 256 / 32],
        m![{ SlidingRows<R> }, G, 1 # 8],
    > = DmTensor::new();
    type Shards<R> = m![R % (R / 2) / (R / 32), Cache / 32];
    type Joint<R> = m![R % (R / 2) / (R / 32), 16];
    #[unroll]
    for half in 0..2 {
        let mut expanded: DmTensor<f32, X, m![H], Shards<R>, m![{ SlidingRows<R> }, G, 1 # 8]> =
            DmTensor::new();
        lses.view()
            .slice_tile::<m![R / (R / 2)], 1, Active<R>>(half)
            .to_dm_view(
                &mut device.tdma,
                expanded
                    .view_mut()
                    .slice_tile::<m![Cache / 256], 1, m![R % (R / 2) / (R / 32), Cache / 256 = 1 #{!} 2, Cache % 256 / 32]>(0),
            );
        // Shard seven is masked for all supported local histories.
        lses.view()
            .slice_tile::<m![R / (R / 2)], 1, Active<R>>(half)
            .slice_tile::<m![Cache % 256 / 32], 1, m![R / (R / 2) = 1 # 2,R % (R / 2) / (R / 32),Cache % 256 / 32 = 1 # 8]>(7)
            .to_dm_view(
                &mut device.tdma,
                expanded
                    .view_mut()
                    .slice_tile::<m![Cache / 256], 1, m![R % (R / 2) / (R / 32), Cache / 256 = 1 #{!} 2, Cache % 256 / 32]>(1),
            );
        let top = merge::maximum::<Cache, m![1], m![{ SlidingRows<R> }, G], Joint<R>, _, _, _, _>(
            device,
            expanded.view(),
        );
        let total: DmTensor<f32, X, m![H], Joint<R>, m![{ SlidingRows<R> }, G, 1 # 8]> =
            merge::divisor::<Cache, m![1], m![{ SlidingRows<R> }, G], Joint<R>, _, _, _, _>(
                &mut device.main,
                expanded.view(),
                &top,
                const { 1e-6f32 / 16. },
            )
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: the divisor is replicated across all 16 shards in each row.
        let total: DmTensor<f32, X, m![H], Shards<R>, m![{ SlidingRows<R> }, G, 1 # 8]> =
            unsafe { total.reshape() };
        total
            .view()
            .slice_tile::<m![Cache / 256], 1, m![R % (R / 2) / (R / 32), Cache / 256 = 1 # 2, Cache % 256 / 32]>(0)
            .to_dm_view(
                &mut device.tdma,
                totals
                    .view_mut()
                    .slice_tile::<m![R / (R / 2)], 1, m![R / (R / 2) = 1 #{!} 2,R % (R / 2) / (R / 32),Cache % 256 / 32]>(half),
            );
    }
    device
        .sub
        .begin(totals.view())
        .fetch::<m![{ SlidingRows<R> }, G], m![1 # 8]>()
        .collect::<m![{ SlidingRows<R> }, G], m![1 # 8]>()
        .to_vrf()
}
