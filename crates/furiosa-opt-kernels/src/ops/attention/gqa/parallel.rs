//! Batched paged attention on independent head partitions. A group of lanes reads a
//! window for each row, sharing a query over the sixteen 32-token shards of its head.

use super::{Cache, Pages, Windowed, partition::Geometry, shard};
use crate::Module;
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
pub struct Heads<R, H>(PhantomData<(R, H)>);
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
pub struct Layout<R, H>(PhantomData<(R, H)>);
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
pub struct Tile<R, H>(PhantomData<(R, H)>);
impl<R: AxisName, H: AxisName> AxisName for Tile<R, H> {
    const NAME: Ident = Ident::new("QueryTile");
    const SIZE: usize = if H::SIZE == 2 && R::SIZE.is_multiple_of(128) {
        128
    } else if H::SIZE == 2 && matches!(R::SIZE, 32 | 64) {
        R::SIZE
    } else {
        Layout::<R, H>::SIZE
    };
}

impl<R: AxisName, H: AxisName> Layout<R, H> {
    type Groups = m![R / ({ Symbol<Tile<R,H>> })];
    pub type Rows = m![R % ({ Symbol<Tile<R,H>> })];
    // Rows per lane, outermost in the tile to preserve query order.
    pub type Count = m![{ Self::Rows } / ({ Symbol<Self> })];
    pub type Lanes = m![R % ({ Symbol<Self> })];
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
    true,
>;
type KeysValues<R, H, D, X, Histories> =
    DmTensor<bf16, X, Cluster<R, H>, Slices<R, H>, m![{ Histories }, KeyValue, Cache % 32, D]>;
type Query<R, H, G, D, X> =
    DmTensor<bf16, X, Cluster<R, H>, Slices<R, H>, m![{Layout<R,H>::Count}, G, D]>;
type Mask<R, H, X> =
    DmTensor<f32, X, Cluster<R, H>, Slices<R, H>, m![{Layout<R,H>::Count}, Cache % 32]>;
type Rows<R, H, G, D, X> = HbmTensor<bf16, X, m![R, H, G, D]>;

/// Through one decode tile, reading a contiguous table is cheaper than
/// issuing a descriptor gather for every partition in every global layer.
pub const DIRECT_ROWS: usize = 64;

/// At 32 and 64 rows, staging the first list overlaps with the query
/// transfer and synchronizes the two clusters before gathering KV.
pub const DIRECT_FIRST_ROWS: usize = 16;

/// Global causal histories with shared physical page lists. Only the active
/// prefix of each window-major array, up through `rest`, is read.
#[derive(DeviceSend)]
pub struct Stream<R: AxisName, W: AxisName, X: M> {
    /// For up to DIRECT_ROWS queries, block offsets in window-major order.
    /// For larger tiles, per-request block lists packed into whole partitions.
    pub table: HbmTensor<i32, X, m![W, R, BlockIndex]>,
    /// Byte offset of each query's block list in the packed table.
    /// Direct tables above DIRECT_FIRST_ROWS supply only the first
    /// window of offsets. Smaller direct reads leave this unused.
    pub lists: HbmTensor<i32, X, m![W, R]>,
    /// Number of visible blocks, zero for partitions past a query's end.
    pub lengths: HbmTensor<i32, X, m![W, R]>,
    /// Up to one partial mask per row, plus the two constant masks.
    pub bias: HbmTensor<f32, X, m![{ Symbol<Masks<R>> }, Cache]>,
    /// Byte offsets selecting the additive mask of each query.
    pub masks: HbmTensor<i32, X, m![W, R]>,
    pub rest: HbmTensor<i32, X, m![1]>,
}

#[derive(Debug, Clone)]
pub struct Masks<R>(PhantomData<R>);
impl<R: AxisName> AxisName for Masks<R> {
    const NAME: Ident = Ident::new("Masks");
    const SIZE: usize = R::SIZE + 2;
}

type PartitionData<R, H, D, X, Histories> = (KeysValues<R, H, D, X, Histories>, Mask<R, H, X>);

/// A single partition in the placement used by both contractions.
pub trait PageSource<R: AxisName, X: M> {
    const WINDOWS: usize;

    fn load<H: AxisName, D: AxisName, Histories: M>(
        &self,
        device: &mut Device,
        pool: &Blocks<H, D, bf16, X>,
        group: usize,
        window: usize,
    ) -> PartitionData<R, H, D, X, Histories>;
}

impl<R: AxisName, W: AxisName, X: M> PageSource<R, X> for Pages<R, W, X> {
    const WINDOWS: usize = W::SIZE;

    fn load<H: AxisName, D: AxisName, Histories: M>(
        &self,
        device: &mut Device,
        pool: &Blocks<H, D, bf16, X>,
        group: usize,
        window: usize,
    ) -> PartitionData<R, H, D, X, Histories> {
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
                .by_byte_offsets(&self.table)
                .prefix::<m![BlockIndex], _>(&self.lengths, 0)
                .to_dm(&mut device.tdma)
        } else {
            type Counts<R, H, W> = m![W = 1 # W, { Layout<R,H>::Selected }, { Layout<R,H>::Rows }];
            let table = self
                .table
                .view()
                .tile::<m![W], 1, m![R, W = 1 # W, BlockIndex]>(window)
                .tile::<Layout<R, H>::Groups, 1, Layout<R, H>::Elements<m![W = 1 # W, BlockIndex]>>(
                    group,
                );
            let counts = self
                .lengths
                .view()
                .tile::<m![W], 1, m![W = 1 # W, R]>(window)
                .tile::<Layout<R, H>::Groups, 1, Counts<R, H, W>>(group);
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
                    .tile::<Layout<R, H>::Count, 1, m![{ Last<R,H> }, W = 1 # W, BlockIndex]>(last)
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
        let bias: Mask<R, H, X> = self
            .bias
            .view()
            .tile::<m![W], 1, m![R,W = 1 # W,Cache]>(window)
            .tile::<Layout<R, H>::Groups, 1, Layout<R, H>::Elements<m![W = 1 # W,Cache]>>(group)
            .to_dm(&mut device.tdma);
        (kv, bias)
    }
}

type ReadRows<R, H, Histories> = m![{Histories}, {Layout<R,H>::Lanes}];

impl<R: AxisName, W: AxisName, X: M> PageSource<R, X> for Stream<R, W, X> {
    const WINDOWS: usize = W::SIZE;

    fn load<H: AxisName, D: AxisName, Histories: M>(
        &self,
        device: &mut Device,
        pool: &Blocks<H, D, bf16, X>,
        group: usize,
        window: usize,
    ) -> PartitionData<R, H, D, X, Histories> {
        const {
            assert!(H::SIZE == 2);
        }
        let offsets: HbmTensor<i32, X, m![{ ReadRows<R,H,Histories> },BlockIndex]> =
            if (const { R::SIZE <= DIRECT_FIRST_ROWS })
                || ((const { R::SIZE <= DIRECT_ROWS }) && window != 0)
            {
                // SAFETY: one decode group uses every row of this window in
                // order. The gather only reads the selected contiguous page list.
                const {
                    assert!(<Layout<R, H>::Groups as M>::SIZE == 1);
                    assert!(ReadRows::<R, H, Histories>::SIZE == R::SIZE);
                }
                unsafe {
                    self.table
                        .view()
                        .tile::<m![W], 1, m![W = 1 # W, R, BlockIndex]>(window)
                        .reshape::<X, m![R, BlockIndex]>()
                        .alias()
                }
            } else {
                let lists = select::<R, W, X, H, Histories>(device, &self.lists, group, window);
                // Expand only the lists needed by this tile.
                let entries: DmTensor<
                    i32,
                    X,
                    m![1 # 2],
                    m![{ ReadRows<R,H,Histories> } # 256],
                    m![BlockIndex],
                > = self
                    .table
                    .gather::<m![W, R], m![BlockIndex]>()
                    .by_byte_offsets(&lists)
                    .to_dm(&mut device.tdma);
                entries.to_hbm(&mut device.tdma)
            };
        let lengths = select::<R, W, X, H, Histories>(device, &self.lengths, group, window);
        let kv: DmTensor<
            bf16,
            X,
            Cluster<R, H>,
            m![{Local<R,H>}, { Layout<R,H>::Lanes } # (16 / ({Symbol<Heads<R,H>>})), BlockIndex / 2],
            m![{ Histories }, KeyValue, BlockIndex % 2, Block, D],
        > = pool
            .tokens
            .gather::<m![1], m![Block, KeyValue, H, D]>()
            .by_byte_offsets(&offsets)
            .prefix::<m![BlockIndex], _>(&lengths, 0)
            .to_dm(&mut device.tdma);
        let bias = self.load_bias::<H>(device, group, window);
        // SAFETY: each shard holds two consecutive blocks of 16 tokens.
        (unsafe { kv.reshape() }, bias)
    }
}

impl<R: AxisName, W: AxisName, X: M> Stream<R, W, X> {
    fn load_bias<H: AxisName>(
        &self,
        device: &mut Device,
        group: usize,
        window: usize,
    ) -> Mask<R, H, X> {
        let masks = select::<R, W, X, H, Layout<R, H>::Count>(device, &self.masks, group, window);
        let bias = self
            .bias
            .gather::<m![{ Symbol<Masks<R>> }], m![Cache]>()
            .by_byte_offsets(&masks);
        // The same causal mask applies to both KV heads. Duplicate across
        // clusters for wide tiles or within one cluster for small decode.
        if const { Heads::<R, H>::SIZE == 1 } {
            let mask: DmTensor<
                f32,
                X,
                m![2],
                m![{Layout<R,H>::Lanes} # 16, Cache / 32],
                m![{Layout<R,H>::Count},Cache % 32],
            > = bias.to_dm(&mut device.tdma);
            // SAFETY: each cluster holds one head and the identical row lanes.
            unsafe { mask.reshape() }
        } else {
            let mask: DmTensor<
                f32,
                X,
                m![1 # 2],
                m![2,{Layout<R,H>::Lanes} # 8, Cache / 32],
                m![{Layout<R,H>::Count},Cache % 32],
            > = bias.to_dm(&mut device.tdma);
            // SAFETY: the two copies coincide with the two local head slices.
            unsafe { mask.reshape() }
        }
    }
}

impl<R: AxisName, W: AxisName, X: M> Stream<R, W, X> {
    /// A single request spanning both 128-row groups. Load one copy of
    /// the keys and values with separate masks for the two sets of queries.
    fn load_pair<H: AxisName, D: AxisName>(
        &self,
        device: &mut Device,
        pool: &Blocks<H, D, bf16, X>,
        prefix: usize,
        window: usize,
    ) -> (KeysValues<R, H, D, X, m![1]>, Mask<R, H, X>, Mask<R, H, X>) {
        // SAFETY: a single request's list starts at table offset zero.
        // Its active windows are consecutive full BlockIndex records.
        let offsets: HbmTensor<i32, X, m![BlockIndex]> = unsafe {
            self.table
                .view()
                .reshape::<X, m![R, W, BlockIndex]>()
                .tile::<m![R], 1, m![R=1 # R,W,BlockIndex]>(0)
                .tile::<m![W], 1, m![R=1 # R,W=1 # W,BlockIndex]>(window)
                .reshape::<X, m![BlockIndex]>()
                .alias()
        };
        // One KV head per cluster and 16 query lanes per head.
        // Broadcast the same 32 blocks to every lane.
        type Window<R, H, D, X> = DmTensor<
            bf16,
            X,
            Cluster<R, H>,
            m![16, BlockIndex / 2],
            m![KeyValue, BlockIndex % 2, Block, D],
        >;
        if window + 2 < prefix {
            let kv: Window<R, H, D, X> = pool
                .tokens
                .gather::<m![1], m![Block, KeyValue, H, D]>()
                .by_byte_offsets(&offsets)
                .to_dm(&mut device.tdma);
            let mut bias = Mask::<R, H, X>::new();
            bias.view_mut().memset(0., &mut device.sub);
            let mut second = Mask::<R, H, X>::new();
            second.view_mut().memset(0., &mut device.sub);
            // SAFETY: two adjacent blocks form one 32-token shard per lane.
            // SAFETY: two adjacent blocks form one 32-token shard per lane.
            return (unsafe { kv.reshape() }, bias, second);
        }
        // The last query sees a superset of all other visible blocks.
        // Per-row masks still hide later keys, even in a window
        // containing no visible keys for some earlier rows.
        let mut lengths = HbmTensor::<i32, X, m![1]>::new();
        self.lengths
            .view()
            .tile::<m![W], 1, m![W=1 # W,R]>(window)
            .tile::<m![R], 1, m![W=1 # W,R=1 # R]>(R::SIZE - 1)
            .to_hbm_view(&mut device.tdma, lengths.view_mut());
        let kv: Window<R, H, D, X> = pool
            .tokens
            .gather::<m![1], m![Block, KeyValue, H, D]>()
            .by_byte_offsets(&offsets)
            .prefix::<m![BlockIndex], _>(&lengths, 0)
            .to_dm(&mut device.tdma);
        let bias = self.load_bias::<H>(device, 0, window);
        let second = self.load_bias::<H>(device, 1, window);
        // SAFETY: two adjacent blocks form one 32-token shard per lane.
        (unsafe { kv.reshape() }, bias, second)
    }
}

impl<
    R: AxisName,
    H: AxisName,
    G: AxisName,
    D: AxisName,
    P: PageSource<R, X>,
    X: M,
    const SCALE: usize,
> Module<(&Rows<R, H, G, D, X>, &Blocks<H, D, bf16, X>, &P, usize)> for Windowed<H, G, D, SCALE>
{
    type Output = Rows<R, H, G, D, X>;

    /// The caller reads the number of additional windows once per launch. Padded block
    /// offsets must be readable. The additive mask hides tokens outside the visible interval.
    fn forward(
        &self,
        device: &mut Device,
        (query, pool, pages, rest): (&Rows<R, H, G, D, X>, &Blocks<H, D, bf16, X>, &P, usize),
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        for group in 0..<Layout<R, H>::Groups as M>::SIZE {
            self.group::<R, P, X, false, Layout<R, H>::Count>(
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
    pub fn global_prefill<R: AxisName, P: PageSource<R, X>, X: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &P,
        rest: usize,
        shared_prefix: bool,
    ) -> Rows<R, H, G, D, X> {
        self.global_prefetched(device, query, pool, pages, rest, shared_prefix, |_| ())
    }

    /// Invoke the transfer once, after the first gather when the prefix
    /// is shared, or after attention when each row needs its own history.
    pub(crate) fn global_prefetched<R: AxisName, P: PageSource<R, X>, X: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &P,
        rest: usize,
        shared_prefix: bool,
        mut prefetch: impl FnMut(&mut Device),
    ) -> Rows<R, H, G, D, X> {
        const {
            assert!(R::SIZE.is_multiple_of(128) && H::SIZE == 2 && P::WINDOWS > 1);
        }
        if shared_prefix {
            let mut output = HbmTensor::new();
            for group in 0..<Layout<R, H>::Groups as M>::SIZE {
                self.group::<R, P, X, false, m![1]>(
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
    pub(crate) fn prefetched<R: AxisName, P: PageSource<R, X>, X: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &P,
        rest: usize,
        prefetch: impl FnMut(&mut Device),
    ) -> Rows<R, H, G, D, X> {
        const {
            assert!(<Layout<R, H>::Groups as M>::SIZE == 1);
        }
        let mut output = HbmTensor::new();
        self.group::<R, P, X, true, Layout<R, H>::Count>(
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

    fn grouped_part<const COUNT: usize, R: AxisName, X: M>(
        device: &mut Device,
        q: &Query<R, H, G, D, X>,
        kv: &KeysValues<R, H, D, X, m![{Layout<R,H>::Count}=2#2]>,
        bias: &Mask<R, H, X>,
        partial: &mut shard::Partial<Partition<R, H, G, D, SCALE, X>>,
        lse: &mut shard::Local<Partition<R, H, G, D, SCALE, X>>,
        start: usize,
        slot: usize,
    ) {
        type Band<R, H> = m![{Layout<R,H>::Count}=2#2];
        <Partition<R, H, G, D, SCALE, X> as shard::Partition>::attend_precise::<
            m![{Layout<R,H>::Count}={COUNT}#{COUNT}],
            m![1],
            m![{Layout<R,H>::Count}={COUNT}#{COUNT}],
            _,
            _,
            _,
            _,
            _,
        >(
            device,
            q.view()
                .tile::<Layout<R, H>::Count, COUNT, m![{Layout<R,H>::Count}={COUNT}#8,G,D]>(start),
            kv.view()
                .tile::<Band<R, H>, 1, m![{Layout<R,H>::Count}=1#2,KeyValue,Cache%32,D]>(slot)
                .tile::<m![KeyValue], 1, m![{Layout<R,H>::Count}=1#2,KeyValue=1#2,Cache%32,D]>(0),
            kv.view()
                .tile::<Band<R, H>, 1, m![{Layout<R,H>::Count}=1#2,KeyValue,Cache%32,D]>(slot)
                .tile::<m![KeyValue], 1, m![{Layout<R,H>::Count}=1#2,KeyValue=1#2,Cache%32,D]>(1),
            bias.view()
                .tile::<Layout<R, H>::Count, COUNT, m![{Layout<R,H>::Count}={COUNT}#8,Cache%32]>(
                    start,
                ),
            partial
                .view_mut()
                .tile::<Layout<R, H>::Count, COUNT, m![{Layout<R,H>::Count}={COUNT}#{!}8,G,D]>(
                    start,
                ),
            lse.view_mut()
                .tile::<Layout<R, H>::Count, COUNT, m![{Layout<R,H>::Count}={COUNT}#{!}8,G,1#8]>(
                    start,
                ),
        );
    }

    /// Use two lists per lane. The first list covers seven queries, and
    /// the last query has its own. The host has checked both page prefixes
    /// and supplied the same row permutation for every window.
    pub(crate) fn grouped_prefill<R: AxisName, W: AxisName, X: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &Stream<R, W, X>,
        rest: usize,
        permutation: &HbmTensor<i32, X, m![R]>,
        mut prefetch: impl FnMut(&mut Device),
    ) -> Rows<R, H, G, D, X> {
        const {
            assert!(R::SIZE == 256 && H::SIZE == 2 && W::SIZE > 1);
        }
        let mut result = Rows::<R, H, G, D, X>::new();
        for group in 0..2 {
            let mut indices: HbmTensor<i32, X, m![R % 128]> = HbmTensor::new();
            permutation
                .view()
                .tile::<m![R / 128], 1, m![R/128=1#2,R%128]>(group)
                .to_hbm_view(&mut device.tdma, indices.view_mut());
            let q: DmTensor<bf16, X, m![H], m![R % 128 / 8, 16], m![R % 8, G, D]> = query
                .gather::<m![R], m![H, G, D]>()
                .by_byte_offsets(&indices)
                .to_dm(&mut device.tdma);
            // SAFETY: the lane, shard and eight within-lane queries are in
            // partition order. Only their axis names change.
            let q: Query<R, H, G, D, X> = unsafe { q.reshape() };
            let compute = |device: &mut Device, at: usize| {
                let (kv, bias) =
                    pages.load::<H, D, m![{Layout<R,H>::Count}=2#2]>(device, pool, group, at);
                let mut partial = shard::Partial::<Partition<R, H, G, D, SCALE, X>>::new();
                let mut lse = shard::Local::<Partition<R, H, G, D, SCALE, X>>::new();
                Self::grouped_part::<7, R, X>(device, &q, &kv, &bias, &mut partial, &mut lse, 0, 0);
                Self::grouped_part::<1, R, X>(device, &q, &kv, &bias, &mut partial, &mut lse, 7, 1);
                (partial, lse)
            };
            let (partial, lse) = compute(device, 0);
            if group == 0 {
                prefetch(device);
            }
            let merged = <Partition<R, H, G, D, SCALE, X> as shard::Partition>::remaining(
                device, rest, partial, lse, compute,
            );
            // SAFETY: restore the eight consecutive rows per lane. Scatter
            // uses exactly the query gather offsets, disjoint on both tiles.
            let merged: DmTensor<bf16, X, m![H], m![R%128/8,1#16], m![R % 8, G, D]> =
                unsafe { merged.reshape() };
            result
                .view_mut()
                .scatter::<m![R], m![H, G, D]>()
                .by_byte_offsets(indices.view())
                .from_dm(&mut device.tdma, merged);
        }
        result
    }

    /// Fold both 128-row groups over each window of the same request,
    /// preserving separate per-query partials, masks and reduction order.
    pub(crate) fn paired_prefill<R: AxisName, W: AxisName, X: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &Stream<R, W, X>,
        rest: usize,
        prefix: usize,
        mut prefetch: impl FnMut(&mut Device),
    ) -> Rows<R, H, G, D, X> {
        const {
            assert!(R::SIZE == 256 && H::SIZE == 2 && W::SIZE > 1);
        }
        let first = Self::read_query(device, query, 0);
        let (kv, bias0, bias1) = pages.load_pair(device, pool, prefix, 0);
        // The first contraction can run while the second query arrives.
        let second = Self::read_query(device, query, 1);
        prefetch(device);
        let (mut c0, mut l0, prepared) =
            Self::compute_with_values(device, &first, &kv, bias0, None);
        let (mut c1, mut l1, _) =
            Self::compute_with_values(device, &second, &kv, bias1, Some(prepared));
        for at in 0..rest {
            let (kv, bias0, bias1) = pages.load_pair(device, pool, prefix, at + 1);
            let (p, l, prepared) = Self::compute_with_values(device, &first, &kv, bias0, None);
            (c0, l0) = <Partition<R, H, G, D, SCALE, X> as shard::Partition>::fold(
                device, &c0, &l0, &p, &l,
            );
            let (p, l, _) = Self::compute_with_values(device, &second, &kv, bias1, Some(prepared));
            (c1, l1) = <Partition<R, H, G, D, SCALE, X> as shard::Partition>::fold(
                device, &c1, &l1, &p, &l,
            );
        }
        let mut output = Rows::<R, H, G, D, X>::new();
        let merged = <Partition<R, H, G, D, SCALE, X> as shard::Partition>::finish(device, c0, l0);
        Self::write_group(device, &merged, &mut output, 0);
        let merged = <Partition<R, H, G, D, SCALE, X> as shard::Partition>::finish(device, c1, l1);
        Self::write_group(device, &merged, &mut output, 1);
        output
    }

    fn group<R: AxisName, P: PageSource<R, X>, X: M, const LAST: bool, Histories: M>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &P,
        rest: usize,
        group: usize,
        output: &mut Rows<R, H, G, D, X>,
        mut prefetch: impl FnMut(&mut Device),
    ) {
        const {
            assert!(
                16 % H::SIZE == 0 && Layout::<R, H>::Lanes::SIZE <= 16 / <Local<R, H> as M>::SIZE
            );
            assert!(P::WINDOWS > 0);
            assert!(
                Histories::SIZE == Layout::<R, H>::Count::SIZE
                    || (Histories::SIZE == 1 && Layout::<R, H>::Count::SIZE == 8 && P::WINDOWS > 1)
            );
        }
        let q = Self::read_query(device, query, group);
        let load = |device: &mut Device, window: usize| {
            pages.load::<H, D, Histories>(device, pool, group, window)
        };
        let (kv, bias) = load(device, 0);
        let merged = if const { LAST && P::WINDOWS > 1 } {
            // Decode has just one row tile. Gather the next global window
            // during the current dot products and softmax. Fold in the
            // original order and issue O only after the last KV read.
            let (carry, running) = if rest == 0 {
                prefetch(device);
                Self::compute(device, &q, &kv, bias)
            } else {
                let mut staged = load(device, 1);
                let (mut carry, mut running) = Self::compute(device, &q, &kv, bias);
                for window in 1..rest {
                    let next = load(device, window + 1);
                    let (partial, lse) = Self::compute(device, &q, &staged.0, staged.1);
                    (carry, running) = <Partition<R, H, G, D, SCALE, X> as shard::Partition>::fold(
                        device, &carry, &running, &partial, &lse,
                    );
                    staged = next;
                }
                prefetch(device);
                let (partial, lse) = Self::compute(device, &q, &staged.0, staged.1);
                <Partition<R, H, G, D, SCALE, X> as shard::Partition>::fold(
                    device, &carry, &running, &partial, &lse,
                )
            };
            <Partition<R, H, G, D, SCALE, X> as shard::Partition>::finish(device, carry, running)
        } else {
            prefetch(device);
            let (partial, lse) = Self::compute(device, &q, &kv, bias);
            <Partition<R, H, G, D, SCALE, X> as shard::Partition>::remaining(
                device,
                rest,
                partial,
                lse,
                |device, window| {
                    let (kv, bias) = load(device, window);
                    Self::compute(device, &q, &kv, bias)
                },
            )
        };
        Self::write_group(device, &merged, output, group);
    }

    fn read_query<R: AxisName, X: M>(
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        group: usize,
    ) -> Query<R, H, G, D, X> {
        let q: DmTensor<bf16, X, Cluster<R, H>, Agreed<R, H>, m![{Layout<R,H>::Count}, G, D]> =
            query
                .view()
                .tile::<Layout<R, H>::Groups, 1, Layout<R, H>::Elements<m![H, G, D]>>(group)
                .to_dm(&mut device.tdma);
        // SAFETY: each copy of the query feeds one shard in the same physical slice.
        let q: DmTensor<bf16, X, Cluster<R, H>, Slices<R, H>, m![{Layout<R,H>::Count}, G, D]> =
            unsafe { q.reshape() };
        q
    }
    fn compute<R: AxisName, X: M, Histories: M>(
        device: &mut Device,
        q: &Query<R, H, G, D, X>,
        kv: &KeysValues<R, H, D, X, Histories>,
        bias: Mask<R, H, X>,
    ) -> (
        shard::Partial<Partition<R, H, G, D, SCALE, X>>,
        shard::Local<Partition<R, H, G, D, SCALE, X>>,
    ) {
        let (out, stats, _) = Self::compute_with_values(device, q, kv, bias, None);
        (out, stats)
    }

    // Two adjacent groups share a gathered window. Keep the first
    // group's transposed values in the tensor registers for the second.
    fn compute_with_values<R: AxisName, X: M, Histories: M>(
        device: &mut Device,
        q: &Query<R, H, G, D, X>,
        kv: &KeysValues<R, H, D, X, Histories>,
        bias: Mask<R, H, X>,
        prepared: Option<shard::Values<Partition<R, H, G, D, SCALE, X>, Histories>>,
    ) -> (
        shard::Partial<Partition<R, H, G, D, SCALE, X>>,
        shard::Local<Partition<R, H, G, D, SCALE, X>>,
        shard::Values<Partition<R, H, G, D, SCALE, X>, Histories>,
    ) {
        let mut partial = shard::Partial::<Partition<R, H, G, D, SCALE, X>>::new();
        let mut lse = shard::Local::<Partition<R, H, G, D, SCALE, X>>::new();
        let values = <Partition<R, H, G, D, SCALE, X> as shard::Partition>::attend_with_values::<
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
            prepared,
        );
        (partial, lse, values)
    }
    fn write_group<R: AxisName, X: M>(
        device: &mut Device,
        merged: &shard::Attended<Partition<R, H, G, D, SCALE, X>>,
        output: &mut Rows<R, H, G, D, X>,
        group: usize,
    ) {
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
        self.sliding_prefetched(device, query, pool, pages, shared as usize, None, |_| ())
            .0
    }

    /// Dispatch the following projection transfer after the cache and
    /// visibility mask reach DM. The attention commands can then overlap it.
    /// Mode 0 reads independent histories and mode 1 shares a list over
    /// each pair of lanes. Mode 2 requires a permutation of the 256 rows
    /// in query byte offsets, also used to scatter results after attention.
    /// Mode 3 has global-only offsets and uses the same local pairs as mode 1.
    pub(crate) fn sliding_prefetched<R: AxisName, W: AxisName, X: M, T>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &Pages<R, W, X>,
        mode: usize,
        permutation: Option<&HbmTensor<i32, X, m![R]>>,
        prefetch: impl FnOnce(&mut Device) -> T,
    ) -> (Rows<R, H, G, D, X>, T) {
        if const { R::SIZE == 64 } {
            // Two independent rows per lane. A 128-token window plus
            // an unaligned first page always fits eight 32-key shards.
            self.sliding_rows::<2, 1, _, _, _, _>(device, query, pool, pages, 0, None, prefetch)
        } else if const { R::SIZE == 256 } {
            self.sliding_rows::<8, 7, _, _, _, _>(
                device,
                query,
                pool,
                pages,
                mode,
                permutation,
                prefetch,
            )
        } else {
            self.sliding_rows::<4, 3, _, _, _, _>(
                device,
                query,
                pool,
                pages,
                mode,
                permutation,
                prefetch,
            )
        }
    }

    /// All rows in the selected interval use one history. Name the
    /// contraction rows without padding so each history enters the TRF
    /// once, including when the last query occupies the second slot.
    fn sliding_part<const N: usize, const COUNT: usize, R: AxisName, X: M>(
        device: &mut Device,
        q: &DmTensor<bf16, X, m![H], PackedShards<R>, m![{SlidingRows<R>},G,D]>,
        kv: &DmTensor<bf16, X, m![H], PackedShards<R>, m![R % 2, KeyValue, Cache % 32, D]>,
        bias: &DmTensor<f32, X, m![H], PackedShards<R>, m![{SlidingRows<R>},Cache%32]>,
        partial: &mut shard::Partial<Short<R, H, G, D, X, SCALE>>,
        lse: &mut shard::Local<Short<R, H, G, D, X, SCALE>>,
        start: usize,
        slot: usize,
    ) {
        <Short<R, H, G, D, X, SCALE> as shard::Partition>::attend_precise::<
            m![{SlidingRows<R>}={COUNT} # {COUNT}],
            m![1],
            m![{SlidingRows<R>}={COUNT} # {COUNT}],
            _,
            _,
            _,
            _,
            _,
        >(
            device,
            q.view()
                .tile::<SlidingRows<R>, COUNT, m![{SlidingRows<R>}={COUNT}#{N},G,D]>(start),
            kv.view()
                .tile::<m![R % 2], 1, m![R%2=1#2,KeyValue,Cache%32,D]>(slot)
                .tile::<m![KeyValue], 1, m![R%2=1#2,KeyValue=1#2,Cache%32,D]>(0),
            kv.view()
                .tile::<m![R % 2], 1, m![R%2=1#2,KeyValue,Cache%32,D]>(slot)
                .tile::<m![KeyValue], 1, m![R%2=1#2,KeyValue=1#2,Cache%32,D]>(1),
            bias.view()
                .tile::<SlidingRows<R>, COUNT, m![{SlidingRows<R>}={COUNT}#{N},Cache%32]>(start),
            partial
                .view_mut()
                .tile::<SlidingRows<R>, COUNT, m![{SlidingRows<R>}={COUNT}#{!}{N},G,D]>(start),
            lse.view_mut()
                .tile::<SlidingRows<R>, COUNT, m![{SlidingRows<R>}={COUNT}#{!}{N},G,1#8]>(start),
        );
    }

    fn sliding_rows<const N: usize, const PRIOR: usize, R: AxisName, W: AxisName, X: M, T>(
        &self,
        device: &mut Device,
        query: &Rows<R, H, G, D, X>,
        pool: &Blocks<H, D, bf16, X>,
        pages: &Pages<R, W, X>,
        mode: usize,
        permutation: Option<&HbmTensor<i32, X, m![R]>>,
        prefetch: impl FnOnce(&mut Device) -> T,
    ) -> (Rows<R, H, G, D, X>, T) {
        const {
            assert!(H::SIZE == 2 && W::SIZE == 1 && R::SIZE == 32 * N && PRIOR + 1 == N);
        }
        let read_query = |device: &mut Device| {
            let q: DmTensor<bf16, X, m![H], Replicas<R>, m![{ SlidingRows<R> }, G, D]> =
                if let Some(indices) = permutation
                    && mode == 2
                {
                    query
                        .gather::<m![R], m![H, G, D]>()
                        .by_byte_offsets(indices)
                        .to_dm(&mut device.tdma)
                } else {
                    query.to_dm(&mut device.tdma)
                };
            // SAFETY: each query copy feeds one local shard in the same slice.
            let q: DmTensor<bf16, X, m![H], PackedShards<R>, m![{ SlidingRows<R> }, G, D]> =
                unsafe { q.reshape() };
            q
        };
        type Lanes<R> = m![{SlidingLanes<R>}, BlockIndex % 16 / 2];
        type Items<D> = m![KeyValue, BlockIndex % 2, Block, D];
        let mut partial = shard::Partial::<Short<R, H, G, D, X, SCALE>>::new();
        let mut lse = shard::Local::<Short<R, H, G, D, X, SCALE>>::new();
        let mask = |device:&mut Device| -> DmTensor<f32,X,m![H],PackedShards<R>,m![{SlidingRows<R>},Cache%32]> {
            pages.bias.view()
                .tile::<m![Cache / 256],1,m![R,W,Cache / 256 = 1 # 2,Cache % 256]>(0)
                .to_dm(&mut device.tdma)
        };
        let weight = if (const { R::SIZE >= 128 }) && mode != 0 {
            type History<R, H, D, X> =
                DmTensor<bf16, X, m![H], PackedShards<R>, m![R % 2, KeyValue, Cache % 32, D]>;
            let (prior, last, q, bias): (History<R, H, D, X>, History<R, H, D, X>, _, _) = if (const {
                R::SIZE == 256
            })
                && mode == 2
            {
                // Adjacent pairs here are the last two rows of a single
                // lane. The first of these covers all preceding rows.
                type Runs<R> = m![{SlidingLanes<R>}, R%2];
                type Pairs<R> = m![R % (R / 32) / 2];
                type Last<R> = m![{SlidingLanes<R>},{Pairs<R>}=1#({Pairs<R>}),R%2];
                let last_pair = Pairs::<R>::SIZE - 1;
                let mut offsets: HbmTensor<i32, X, m![{Runs<R>},BlockIndex%16]> = HbmTensor::new();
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
                let q = read_query(device);
                let pair: DmTensor<bf16, X, m![H], Lanes<R>, m![R%2,{Items<D>}]> = pool
                    .tokens
                    .gather::<m![1], m![Block, KeyValue, H, D]>()
                    .by_byte_offsets(&offsets)
                    .prefix::<m![BlockIndex % 16], _>(&lengths, 0)
                    .to_dm(&mut device.tdma);
                let bias = mask(device);
                let duplicate: DmTensor<bf16, X, m![H], Lanes<R>, m![R%2,{Items<D>}]> = device
                    .main
                    .begin(pair.view())
                    .fetch::<m![R % 2, KeyValue, BlockIndex % 2, Block, D / 16], m![D % 16]>()
                    .collect::<m![R % 2, KeyValue, BlockIndex % 2, Block, D / 16], m![D % 16]>()
                    .commit_trim::<m![D % 16]>()
                    .commit();
                // SAFETY: adjacent sixteen-token blocks give each shard
                // its two complete thirty-two-token histories.
                unsafe { (pair.reshape(), duplicate.reshape(), q, bias) }
            } else {
                // The last row of an aligned lane pair can start on a new page.
                // Read its list and the penultimate list independently.
                axes![LaneHalf = 2];
                type PairLanes<R> = m![R / (R / 16), LaneHalf, BlockIndex % 16 / 2];
                type Runs<R> = m![R / (R / 16), R % 2];
                type Pairs<R> = m![R % (R / 16) / 2];
                type Last<R> = m![R / (R/16), {Pairs<R>}=1#({Pairs<R>}),R%2];
                let last_pair = Pairs::<R>::SIZE - 1;
                let mut offsets: HbmTensor<i32, X, m![{Runs<R>}, BlockIndex % 16]> =
                    HbmTensor::new();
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
                // Transfer the queries while the gather prepares its row counts.
                let q = read_query(device);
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
                let bias = mask(device);
                let first = pair.view().tile::<List<R>, 1, OneList<R, D>>(0);
                // Broadcast the first list, then replace only the last query.
                // Individual masks still determine the visible keys in each row.
                type Streams<R, D> = m![R % 2, KeyValue, BlockIndex % 2, Block, D / 16];
                let mut kv: DmTensor<bf16, X, m![H], PairLanes<R>, m![R % 2,{Items<D>}]> = device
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
                            .tile::<m![R%2], 1, m![R % 2=1#{!}2,{Items<D>}]>(
                                1,
                            ),
                    );
                // SAFETY: adjacent lane pairs restore the 32 lanes. Each
                // slice still holds two consecutive 16-token blocks.
                unsafe { (pair.reshape(), kv.reshape(), q, bias) }
            };
            let weight = prefetch(device);
            // The first queries read the original gather. They can start
            // while the transfer for the last query finishes in a second buffer.
            Self::sliding_part::<N, PRIOR, R, X>(
                device,
                &q,
                &prior,
                &bias,
                &mut partial,
                &mut lse,
                0,
                0,
            );
            Self::sliding_part::<N, 1, R, X>(
                device,
                &q,
                &last,
                &bias,
                &mut partial,
                &mut lse,
                PRIOR,
                1,
            );
            weight
        } else {
            let q = read_query(device);
            let kv: DmTensor<bf16, X, m![H], Lanes<R>, m![{SlidingRows<R>},{Items<D>}]> = {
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
            let bias = mask(device);
            let weight = prefetch(device);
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
            weight
        };
        let total = sliding_divisor::<R, H, G, X>(device, &lse);
        let top = merge::maximum::<Cache, m![1], m![{ SlidingRows<R> }, G], Replicas<R>, _, _, _, _>(
            device,
            lse.view(),
        );
        let merged: DmTensor<bf16, X, m![H], ResultSlices<R>, m![{ SlidingRows<R> }, G, D]> =
            merge::weighted::<
                true,
                Cache,
                m![1],
                m![{ SlidingRows<R> }, G],
                m![D],
                _,
                _,
                _,
                _,
                _,
                _,
                _,
            >(device, (partial.view(), lse.view()), top, total);
        if let Some(indices) = permutation
            && mode == 2
        {
            let mut rows = Rows::<R, H, G, D, X>::new();
            rows.view_mut()
                .scatter::<m![R], m![H, G, D]>()
                .by_byte_offsets(indices.view())
                .from_dm(&mut device.tdma, merged);
            (rows, weight)
        } else {
            (merged.to_hbm(&mut device.tdma), weight)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use super::{Cache, Stream};
    use crate::Module;
    use crate::ops::attention::Strategy;
    use crate::ops::{
        attention::{Attention, geometry, gqa::DIRECT_ROWS},
        index::table::BlockIndex,
    };
    use crate::tensor::parallel::Shard;
    use crate::tensor::{
        axis::Rows,
        cache::{Block, Blocks, KeyValue},
        scalar::F32,
    };
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![Kv = 2, Head = 128, Groups = 8, Windows = 512];
    type Chips = m![{ Symbol<Shard<4>> }];
    type Pool = Blocks<Kv, Head, bf16, Chips>;
    type Query<R> = HbmTensor<bf16, Chips, m![R, Kv, Groups, Head]>;
    type Gqa = Attention<
        PhantomData<(Kv, Groups, Head)>,
        F32<{ geometry::scale(Head::SIZE) }>,
        { Strategy::Windows },
    >;

    #[device(chip = 4)]
    fn history<R: AxisName>(
        device: &mut Device,
        query: &Query<R>,
        pool: &Pool,
        pages: &Stream<R, Windows, Chips>,
    ) -> Query<R> {
        let rest = pages.rest.extent::<m![Windows]>();
        if const { R::SIZE == 128 } {
            Gqa::default().global_prefill(device, query, pool, pages, rest, true)
        } else {
            Gqa::default().forward(device, (query, pool, pages, rest))
        }
    }

    async fn upload<D: MaterializableScalar, S: M>(
        device: &mut Device,
        values: Vec<D>,
    ) -> HbmTensor<D, Chips, S> {
        HostTensor::<D, m![{ Chips }, { S }]>::from_vec(values.repeat(4))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn masked_history_over_mixed_lengths() {
        check::<Rows<1>>(&[4097]).await;
        check::<Rows<1>>(&[262144]).await;
        check::<Rows<4>>(&[128, 4097, 262143, 262144]).await;
        check::<Rows<2>>(&[1, 513]).await;
        check::<Rows<4>>(&[511, 512, 2560, 2561]).await;
        check::<Rows<8>>(&[1, 16, 127, 128, 129, 511, 512, 2049]).await;
        check::<Rows<16>>(&[
            1, 16, 17, 127, 128, 129, 496, 511, 512, 513, 640, 1023, 1024, 1200, 2000, 2175,
        ])
        .await;
        // A whole 128-row prefill tile shares physical page lists within
        // each lane, but every row has a different final visible token.
        let prompt: Vec<_> = (2049..=2176).collect();
        check::<Rows<128>>(&prompt).await;
        // Adjacent lanes, groups and both prefill tiles have independent page lists.
        let ragged: Vec<_> = (0..256).map(|i| (i * 1031) % 1600 + 1).collect();
        check::<Rows<32>>(&ragged[..32]).await;
        check::<Rows<64>>(&ragged[..64]).await;
        check::<Rows<256>>(&ragged).await;
        let mut wide: Vec<_> = (0..64).map(|i| (i * 1049 + 511) % 8192 + 1).collect();
        wide[..8].copy_from_slice(&[1, 511, 512, 513, 2560, 2561, 4097, 8192]);
        check::<Rows<32>>(&wide[..32]).await;
        check::<Rows<64>>(&wide).await;
        wide[14] = 262143;
        wide[17] = 262144;
        check::<Rows<32>>(&wide[..32]).await;
        check::<Rows<64>>(&wide).await;
    }

    async fn check<R: AxisName>(lengths: &[usize]) {
        assert_eq!(R::SIZE, lengths.len());
        let mut device = crate::tests::open(history.topology());
        let mut entries = Vec::new();
        let longest = *lengths.iter().max().unwrap();
        // Test all 512 partitions without allocating a whole decoder cache.
        // The first 511 partitions reuse one pattern. The last partition is
        // distinct and has one prominent final key, visible only at 262144.
        let long = longest == 262144;
        // Only shared prefill reuses a lane's physical history across rows.
        let lane = |row: usize| if R::SIZE == 128 { row % 16 } else { row };
        let physical = |row: usize, position: usize| {
            if long {
                position % 512 + usize::from(position >= 262144 - 512) * 512
            } else {
                (position + lane(row) * Block::SIZE) % longest.next_multiple_of(Block::SIZE)
            }
        };
        let value = |position: usize, head: usize| {
            if long && position == 1023 {
                return 24.;
            }
            (position / 512 + head * 5) as f32 + (position % 16) as f32 / 16.
        };
        // Exactly representable BF16 scalars, repeated across a 128-element head.
        // The host can compute the dot product from one element. Larger partitions
        // get higher logits in alternating groups, lower logits in their neighbors.
        let key = |position: usize, head: usize| {
            if long && position == 1023 {
                return 0.75;
            }
            let offset = (position / 16 + 5 * head) % 7;
            (position / 512 * 8 + offset) as f32 / 128. - 0.125
        };
        let query_value = |row: usize, group: usize| {
            let sign = if (row + group) % 2 == 0 { 1. } else { -1. };
            sign * group as f32 / 4.
        };
        let blocks = (physical(0, longest - 1) + 1).div_ceil(Block::SIZE);
        for block in (0..blocks).rev() {
            let values = (0..Block::SIZE * KeyValue::SIZE * Kv::SIZE * Head::SIZE)
                .map(|i| {
                    let row = i / Head::SIZE / Kv::SIZE;
                    let position = block * Block::SIZE + row / 2;
                    let head = i / Head::SIZE % Kv::SIZE;
                    bf16::from_f32(if row % 2 == 0 {
                        key(position, head)
                    } else {
                        value(position, head)
                    })
                })
                .collect();
            entries.push(upload(&mut device, values).await);
        }
        let pool = Pool {
            tokens: entries.into_iter().collect(),
        };
        let query: Query<R> = upload(
            &mut device,
            (0..R::SIZE * Kv::SIZE * Groups::SIZE * Head::SIZE)
                .map(|i| {
                    let group = i / Head::SIZE;
                    bf16::from_f32(query_value(
                        group / Groups::SIZE / Kv::SIZE,
                        group % Groups::SIZE,
                    ))
                })
                .collect(),
        )
        .await;
        // Tile reads rotate physical block order independently of mask selection.
        let mut table = vec![0; Windows::SIZE * R::SIZE * BlockIndex::SIZE];
        let stride = longest.div_ceil(Cache::SIZE) * BlockIndex::SIZE;
        for row in 0..R::SIZE {
            for block in 0..longest.div_ceil(Block::SIZE) {
                let at = if R::SIZE <= DIRECT_ROWS {
                    (block / BlockIndex::SIZE * R::SIZE + row) * BlockIndex::SIZE
                        + block % BlockIndex::SIZE
                } else {
                    lane(row) * stride + block
                };
                let page = physical(row, block * Block::SIZE) / Block::SIZE;
                table[at] = (blocks - 1 - page) as i32 * Pool::BLOCK_STRIDE;
            }
        }
        let start = |i: usize, len: usize| {
            if long || i % 2 == 0 || len % Cache::SIZE < 128 {
                0
            } else {
                len.saturating_sub(128)
            }
        };
        let mut lists = vec![0; Windows::SIZE * R::SIZE];
        let mut counts = lists.clone();
        let mut masks = lists.clone();
        let mut bias = vec![f32::NEG_INFINITY; (2 + R::SIZE) * Cache::SIZE];
        bias[..Cache::SIZE].fill(0.);
        let rest = (longest - 1) / Cache::SIZE;
        for window in 0..=rest {
            for (row, &len) in lengths.iter().enumerate() {
                let first = window * Cache::SIZE;
                let end = len.saturating_sub(first).min(Cache::SIZE);
                let from = start(row, len).saturating_sub(first).min(Cache::SIZE);
                let index = window * R::SIZE + row;
                let offset = if R::SIZE <= DIRECT_ROWS {
                    index * BlockIndex::SIZE
                } else {
                    lane(row) * stride + window * BlockIndex::SIZE
                };
                lists[index] = (offset * size_of::<i32>()) as i32;
                counts[index] = end.div_ceil(Block::SIZE) as i32;
                let offset = if end == from {
                    Cache::SIZE
                } else if end - from == Cache::SIZE {
                    0
                } else {
                    let at = (row + 2) * Cache::SIZE;
                    bias[at + from..at + end].fill(0.);
                    at
                };
                masks[index] = (offset * size_of::<f32>()) as i32;
            }
        }
        let pages = Stream {
            table: upload(&mut device, table).await,
            lists: upload(&mut device, lists).await,
            lengths: upload(&mut device, counts).await,
            bias: upload(&mut device, bias).await,
            masks: upload(&mut device, masks).await,
            rest: upload(&mut device, vec![rest as i32]).await,
        };
        let actual = launch(history, (&mut device, &query, &pool, &pages))
            .await
            .unwrap()
            .to_host::<m![{ Chips }, R, Kv, Groups, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (idx, y) in actual.chunks_exact(Head::SIZE).enumerate() {
            let row = idx / Groups::SIZE / Kv::SIZE % R::SIZE;
            let head = idx / Groups::SIZE % Kv::SIZE;
            let group = idx % Groups::SIZE;
            let len = lengths[row];
            let from = start(row, len);
            // Evaluate a single softmax over
            // the complete visible interval, independently of page boundaries.
            let q = query_value(row, group) * (Head::SIZE as f32).sqrt();
            let (sum, mass) = (from..len).fold((0., 0.), |(sum, mass), i| {
                let weight = f64::from(q * key(physical(row, i), head)).exp();
                (
                    sum + weight * f64::from(value(physical(row, i), head)),
                    mass + weight,
                )
            });
            let mean = (sum / mass) as f32;
            let rounded = bf16::from_f32(mean).to_f32();
            // Each log-sum-exp merge is FP32. Allow one BF16 ulp at the final conversion.
            for v in y {
                assert!(
                    (v.to_f32() - rounded).abs() <= rounded.abs() / 128.,
                    "row {row} head {head} group {group} got {v:?}, mean {mean}"
                );
            }
        }
    }
}

/// Select this tile's words for a partition. The KV read may use a
/// common prefix from the last row in each lane. Masks always use all rows.
fn select<R: AxisName, W: AxisName, X: M, H: AxisName, Histories: M>(
    device: &mut Device,
    array: &HbmTensor<i32, X, m![W, R]>,
    group: usize,
    window: usize,
) -> HbmTensor<i32, X, ReadRows<R, H, Histories>> {
    // One decode tile uses a contiguous group of indices.
    if const { R::SIZE <= DIRECT_ROWS } {
        // SAFETY: contiguous read-only words, one per decode row.
        const {
            assert!(<Layout<R, H>::Groups as M>::SIZE == 1);
            assert!(ReadRows::<R, H, Histories>::SIZE == R::SIZE);
        }
        return unsafe {
            array
                .view()
                .tile::<m![W], 1, m![W = 1 # W,R]>(window)
                .reshape::<X, m![R]>()
                .alias()
        };
    }
    type Words<R, H, W> = m![W = 1 # W, {Layout<R,H>::Selected}, {Layout<R,H>::Rows}];
    let tile = array
        .view()
        .tile::<m![W], 1, m![W = 1 # W, R]>(window)
        .tile::<Layout<R, H>::Groups, 1, Words<R, H, W>>(group);
    let mut result = HbmTensor::new();
    if const { Histories::SIZE == Layout::<R, H>::Count::SIZE } {
        tile.to_hbm_view(&mut device.tdma, result.view_mut());
    } else if const { Histories::SIZE == 2 } {
        // Grouped prefill reads the two final page lists per lane.
        type End<R, H, W> =
            m![W=1#W,{Layout<R,H>::Selected},{Layout<R,H>::Count}=2#8,{Layout<R,H>::Lanes}];
        tile.tile::<Layout<R, H>::Count, 2, End<R, H, W>>(6)
            .to_hbm_view(&mut device.tdma, result.view_mut());
    } else {
        type Last<R, H, W> = m![W = 1 # W, { Layout<R,H>::Selected }, { Layout<R,H>::Count } = 1 # ({ Layout<R,H>::Count }), { Layout<R,H>::Lanes }];
        tile.tile::<Layout<R, H>::Count, 1, Last<R, H, W>>(Layout::<R, H>::Count::SIZE - 1)
            .to_hbm_view(&mut device.tdma, result.view_mut());
    }
    result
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
    // Move the two halves of the lane axis into the time axis, so
    // both halves use the same maximum and divisor instructions.
    // Each row still has 16 shards, with eight empty shards contributing
    // only their per-shard epsilon.
    type Both<R> = m![R/(R/2),{SlidingRows<R>}];
    type Shards<R> = m![R % (R / 2) / (R / 32), Cache / 32];
    type Joint<R> = m![R % (R / 2) / (R / 32), 16];
    type Low<R> = m![R%(R/2)/(R/32),Cache/256=1#2,Cache%256/32];
    type WriteLow<R> = m![R%(R/2)/(R/32),Cache/256=1#{!}2,Cache%256/32];
    type Stats<R, G> = m![{Both<R>},G,1#8];
    let mut expanded: DmTensor<f32, X, m![H], Shards<R>, Stats<R, G>> = DmTensor::new();
    expanded
        .view_mut()
        .memset(f32::NEG_INFINITY, &mut device.sub);
    lses.view().to_dm_view(
        &mut device.tdma,
        expanded
            .view_mut()
            .slice_tile::<m![Cache / 256], 1, WriteLow<R>>(0),
    );
    let top = merge::maximum::<Cache, m![1], m![{Both<R>},G], Joint<R>, _, _, _, _>(
        device,
        expanded.view(),
    );
    let total: DmTensor<f32, X, m![H], Joint<R>, Stats<R, G>> =
        merge::divisor::<Cache, m![1], m![{Both<R>},G], Joint<R>, _, _, _, _>(
            &mut device.main,
            expanded.view(),
            &top,
            const { 1e-6f32 / 16. },
        )
        .commit_trim::<m![1#8]>()
        .commit();
    // SAFETY: each row's divisor is replicated over its sixteen shards.
    let total: DmTensor<f32, X, m![H], Shards<R>, Stats<R, G>> = unsafe { total.reshape() };
    let mut totals: DmTensor<f32, X, m![H], PackedShards<R>, m![{SlidingRows<R>},G,1#8]> =
        DmTensor::new();
    total
        .view()
        .slice_tile::<m![Cache / 256], 1, Low<R>>(0)
        .to_dm_view(&mut device.tdma, totals.view_mut());
    device
        .sub
        .begin(totals.view())
        .fetch::<m![{ SlidingRows<R> }, G], m![1 # 8]>()
        .collect::<m![{ SlidingRows<R> }, G], m![1 # 8]>()
        .to_vrf()
}
