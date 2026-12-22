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
pub const DIRECT_ROWS: usize = 16;

/// Global causal histories with shared physical page lists. Only the active
/// prefix of each window-major array, up through `rest`, is read.
#[derive(DeviceSend)]
pub struct Stream<R: AxisName, W: AxisName, X: M> {
    /// For up to DIRECT_ROWS queries, block offsets in window-major order.
    /// For larger tiles, per-request block lists packed into whole partitions.
    pub table: HbmTensor<i32, X, m![W, R, BlockIndex]>,
    /// Byte offset of each query's block list in the packed table.
    /// Unused for direct reads.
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
            if const { R::SIZE <= DIRECT_ROWS } {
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
> Op<(&Rows<R, H, G, D, X>, &Blocks<H, D, bf16, X>, &P, usize)> for Windowed<H, G, D, SCALE>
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
        if const { R::SIZE == 256 } {
            self.sliding_rows::<8, 7, _, _, _, _>(device, query, pool, pages, shared, prefetch)
        } else {
            self.sliding_rows::<4, 3, _, _, _, _>(device, query, pool, pages, shared, prefetch)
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
        shared: bool,
        prefetch: impl FnOnce(&mut Device) -> T,
    ) -> (Rows<R, H, G, D, X>, T) {
        const {
            assert!(H::SIZE == 2 && W::SIZE == 1 && R::SIZE == 32 * N && PRIOR + 1 == N);
        }
        let read_query = |device: &mut Device| {
            let q: DmTensor<bf16, X, m![H], Replicas<R>, m![{ SlidingRows<R> }, G, D]> =
                query.to_dm(&mut device.tdma);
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
        let weight = if shared {
            type History<R, H, D, X> =
                DmTensor<bf16, X, m![H], PackedShards<R>, m![R % 2, KeyValue, Cache % 32, D]>;
            let (prior, last, q, bias): (History<R, H, D, X>, History<R, H, D, X>, _, _) = {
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
            merge::weighted::<Cache, m![1], m![{ SlidingRows<R> }, G], m![D], _, _, _, _, _, _, _>(
                device,
                (partial.view(), lse.view()),
                top,
                total,
            );
        (merged.to_hbm(&mut device.tdma), weight)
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
    // Short decode and the 32/64-row packed tiles each use one
    // contiguous group of indices, including the packed-list offsets.
    if const { R::SIZE <= DIRECT_ROWS || (H::SIZE == 2 && matches!(R::SIZE, 32 | 64)) } {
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
        // Complete the original 16-way reduction with eight empty
        // shards. Masked shards contribute only the per-shard epsilon.
        expanded
            .view_mut()
            .memset(f32::NEG_INFINITY, &mut device.sub);
        lses.view()
            .slice_tile::<m![R / (R / 2)], 1, Active<R>>(half)
            .to_dm_view(
                &mut device.tdma,
                expanded
                    .view_mut()
                    .slice_tile::<m![Cache / 256], 1, m![R % (R / 2) / (R / 32), Cache / 256 = 1 #{!} 2, Cache % 256 / 32]>(0),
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
