use crate::Op;
use crate::tensor::{axis::Lanes, live::Live, mapping::Rows as Layout};
use furiosa_opt_std::prelude::*;

use super::{Attention, Chip, KeyValue, TileGroups};
use crate::ops::index::table::{BlockCounts, BlockIndex};
use crate::schedule::algebra::{Context, Mapping};
use crate::specialize::attention::Strategy;
use crate::tensor::cache::{Block, Blocks};
use crate::tensor::scalar::{F32, Value};
use std::marker::PhantomData;

use crate::ops::linear;
pub use paged::{Pages, Read};

mod dm_paged;
mod flash_pe;
mod flash_pe_wide;
mod flash_shared;
mod paged;
mod partition;
pub(crate) mod shard;

axes![
    Cache = 512, // tokens one attention window holds; histories and block tables tile by it
    WinQuad = 4,
    WinHalf = 2,
    WinPair = 2,
    WinOne = 1,
    RowEight = 8,
];

/// The shards of `Count` row groups, every group of the envelope unless one is named.
pub(crate) type Partition<
    Rows,
    KvHeads,
    Groups,
    Head,
    const SCALE: usize,
    Count = RowGroups<Rows>,
    Chips = Chip,
> = partition::Geometry<
    Chips,
    Cluster<Rows>,
    CacheSlices<Rows, KvHeads>,
    Agreed<Rows, KvHeads>,
    Merged<Rows, KvHeads>,
    Count,
    m![Groups],
    m![Head],
    m![Cache % 64],
    Cache,
    8,
    SCALE,
>;

/// The shards of the row groups of one `N`-row tile, which one pass attends.
pub(super) type TileShards<
    Rows,
    KvHeads,
    Groups,
    Head,
    const SCALE: usize,
    const N: usize,
    Chips = Chip,
> = Partition<Rows, KvHeads, Groups, Head, SCALE, TileRows<Rows, N>, Chips>;

/// Windows a history may span after the first, which the bounded loop carries: the peeled first
/// window is why the loop's envelope is one short of a history's.
#[derive(Clone, Debug)]
pub(crate) struct Rest<Windows>(PhantomData<Windows>);

impl<Windows: AxisName> AxisName for Rest<Windows> {
    const NAME: Ident = Ident::new("Rest");
    const SIZE: usize = Windows::SIZE - 1;
}

/// Four lanes per cluster fill the chip with eight rows; fewer rows leave padded lanes.
pub(super) type Cluster<Rows> = m![{ Layout<Rows>::Lanes } # 8 / 4];

/// A head's eight shards are consecutive slices so the inter-slice reducer can combine them.
/// The four lanes stay within each head's processing element, each occupying its own eight slices.
type CacheSlices<Rows, KvHeads> = m![KvHeads # 8, { Layout<Rows>::Lanes } # 8 % 4, Cache / 64];

/// All eight shard slices hold a copy of the same reduced statistic.
type Agreed<Rows, KvHeads> = m![KvHeads # 8, { Layout<Rows>::Lanes } # 8 % 4, 8];

/// One slice per row and head holds the merged attention.
pub(super) type Merged<Rows, KvHeads> = m![KvHeads # 8, { Layout<Rows>::Lanes } # 8 % 4, 1 # 8];

type RowGroups<Rows> = linear::Groups<Rows>;

/// The row groups of an `N`-row tile; at 32 rows the four independent row groups that fill the
/// 64 KiB register file, the most one pass attends.
pub(super) type TileRows<Rows, const N: usize = 32> =
    m![{ RowGroups<Rows> } % ({ Symbol<TileGroups<Rows, N>> })];

/// The `N`-row tile a row group belongs to.
pub(super) type Tiles<Rows, const N: usize = 32> =
    m![{ RowGroups<Rows> } / ({ Symbol<TileGroups<Rows, N>> })];

/// Pass `.0` over an envelope's `N`-row tiles: the row groups of that tile, attended together.
#[derive(Clone, Copy)]
pub struct Pass<const N: usize>(pub usize);

#[derive(Clone, Debug)]
pub struct MaxPack<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for MaxPack<KvHeads> {
    const NAME: Ident = Ident::new("MaxPack");
    const SIZE: usize =
        if KvHeads::SIZE > 0 && KvHeads::SIZE < 8 && 8usize.is_multiple_of(KvHeads::SIZE) {
            8 / KvHeads::SIZE
        } else {
            1
        };
}

#[derive(Clone, Debug)]
pub struct HeadSlots<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for HeadSlots<KvHeads> {
    const NAME: Ident = Ident::new("HeadSlots");
    const SIZE: usize =
        if KvHeads::SIZE > 0 && KvHeads::SIZE < 8 && 8usize.is_multiple_of(KvHeads::SIZE) {
            KvHeads::SIZE
        } else {
            8
        };
}

#[derive(Clone, Debug)]
pub struct Pack<Rows, KvHeads, const N: usize>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName, const N: usize> AxisName for Pack<Rows, KvHeads, N> {
    const NAME: Ident = Ident::new("Pack");
    const SIZE: usize = {
        let groups = <RowGroups<Rows> as M>::SIZE;
        let tile = TileGroups::<Rows, N>::SIZE;
        let mut pack = MaxPack::<KvHeads>::SIZE;
        while pack > 1 {
            if groups.is_multiple_of(pack * tile) {
                break;
            }
            pack /= 2;
        }
        pack
    };
}

#[derive(Clone, Debug)]
pub struct PackGroups<Rows, KvHeads, const N: usize>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName, const N: usize> AxisName for PackGroups<Rows, KvHeads, N> {
    const NAME: Ident = Ident::new("PackGroups");
    const SIZE: usize = Pack::<Rows, KvHeads, N>::SIZE * TileGroups::<Rows, N>::SIZE;
}

type PackSlots<Rows, KvHeads, const N: usize> = m![
    { RowGroups<Rows> } % ({ Symbol<PackGroups<Rows, KvHeads, N>> })
        / ({ Symbol<TileGroups<Rows, N>> })
];

#[derive(Clone, Debug)]
struct PackedTileCount<Rows, KvHeads, const N: usize>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName, const N: usize> AxisName
    for PackedTileCount<Rows, KvHeads, N>
{
    const NAME: Ident = Ident::new("GqaPackedTileCount");
    const SIZE: usize = <PackedTiles<Rows, KvHeads, N> as M>::SIZE;
}

#[derive(Clone, Debug)]
pub(super) struct PackedTileSpan<Rows, KvHeads, const N: usize>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName, const N: usize> AxisName
    for PackedTileSpan<Rows, KvHeads, N>
{
    const NAME: Ident = Ident::new("GqaPackedTileSpan");
    const SIZE: usize = Rows::SIZE / PackedTileCount::<Rows, KvHeads, N>::SIZE;
}

#[derive(Clone, Debug)]
struct ActiveTileBound<Rows, KvHeads, const N: usize>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName, const N: usize> AxisName
    for ActiveTileBound<Rows, KvHeads, N>
{
    const NAME: Ident = Ident::new("GqaActiveTileBound");
    const SIZE: usize = PackedTileCount::<Rows, KvHeads, N>::SIZE + 1;
}

#[derive(Clone, Debug)]
struct SharedGroupCount<Rows, KvHeads, const N: usize>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName, const N: usize> AxisName
    for SharedGroupCount<Rows, KvHeads, N>
{
    const NAME: Ident = Ident::new("GqaSharedGroupCount");
    const SIZE: usize = {
        let tiles = <PackedTiles<Rows, KvHeads, N> as M>::SIZE;
        if tiles >= 4 && tiles.is_multiple_of(4) {
            tiles / 4
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct SharedGrpAxis<Rows, KvHeads, const N: usize>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName, const N: usize> AxisName
    for SharedGrpAxis<Rows, KvHeads, N>
{
    const NAME: Ident = Ident::new("GqaSharedGrpAxis");
    const SIZE: usize = {
        let tiles = <PackedTiles<Rows, KvHeads, N> as M>::SIZE;
        if tiles >= 4 && tiles.is_multiple_of(4) {
            4
        } else {
            tiles
        }
    };
}

#[derive(Clone, Debug)]
struct BurstGrpSl<Rows, KvHeads, const N: usize>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName, const N: usize> AxisName for BurstGrpSl<Rows, KvHeads, N> {
    const NAME: Ident = Ident::new("GqaBurstGrpSl");
    const SIZE: usize = {
        let h = HeadSlots::<KvHeads>::SIZE;
        let s = SharedGrpAxis::<Rows, KvHeads, N>::SIZE;
        if h <= s { h } else { s }
    };
}

axes![SharedGrp = 4];

type PackedTiles<Rows, KvHeads, const N: usize> =
    m![{ RowGroups<Rows> } / ({ Symbol<PackGroups<Rows, KvHeads, N>> })];

type PackedSlices<Rows, KvHeads, const N: usize> = m![
    { PackSlots<Rows, KvHeads, N> } # ({ Symbol<MaxPack<KvHeads>> }),
    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
    { Layout<Rows>::Lanes } # 8 % 4,
    Cache / 64
];

type PackedAgreed<Rows, KvHeads, const N: usize> = m![
    { PackSlots<Rows, KvHeads, N> } # ({ Symbol<MaxPack<KvHeads>> }),
    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
    { Layout<Rows>::Lanes } # 8 % 4,
    8
];

type PackedMerged<Rows, KvHeads, const N: usize> = m![
    { PackSlots<Rows, KvHeads, N> } # ({ Symbol<MaxPack<KvHeads>> }),
    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
    { Layout<Rows>::Lanes } # 8 % 4,
    1 # 8
];

type PackedShards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips = Chip> =
    partition::Geometry<
        Chips,
        Cluster<Rows>,
        PackedSlices<Rows, KvHeads, N>,
        PackedAgreed<Rows, KvHeads, N>,
        PackedMerged<Rows, KvHeads, N>,
        TileRows<Rows, N>,
        m![Groups],
        m![Head],
        m![Cache % 64],
        Cache,
        8,
        SCALE,
    >;

type PackedChunk<Rows, KvHeads, Head, const N: usize, Chips = Chip, D = bf16> = DmTensor<
    D,
    Chips,
    Cluster<Rows>,
    PackedSlices<Rows, KvHeads, N>,
    m![{ TileRows<Rows, N> }, KeyValue, Cache % 64, Head],
>;

type SharedChunk<Rows, KvHeads, Head, const N: usize, Chips = Chip, D = bf16> = DmTensor<
    D,
    Chips,
    Cluster<Rows>,
    PackedSlices<Rows, KvHeads, N>,
    m![KeyValue, Cache % 64, Head],
>;

type SharedSingleSlices<Rows, KvHeads> = m![
    { Symbol<QPack<Rows, KvHeads>> } # ({ Symbol<MaxPack<KvHeads>> }),
    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
    Cache / 64,
    1 # 4
];

type SharedSingleKv<Rows, KvHeads, Head, Chips = Chip, D = bf16> = DmTensor<
    D,
    Chips,
    Cluster<Rows>,
    SharedSingleSlices<Rows, KvHeads>,
    m![KeyValue, Cache % 64, Head],
>;

#[derive(Clone, Debug)]
struct QRow8;

impl AxisName for QRow8 {
    const NAME: Ident = Ident::new("GqaQRow8");
    const SIZE: usize = 8;
}

#[derive(Clone, Debug)]
struct QPack<Rows, KvHeads>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName> AxisName for QPack<Rows, KvHeads> {
    const NAME: Ident = Ident::new("GqaQPack");
    const SIZE: usize = {
        let unit = QRow8::SIZE * <Layout<Rows>::Lanes as M>::SIZE;
        let max_p = MaxPack::<KvHeads>::SIZE;
        if unit > 0 && Rows::SIZE >= unit && Rows::SIZE.is_multiple_of(unit) {
            let avail = Rows::SIZE / unit;
            let mut p = max_p;
            while p > 1 {
                if avail.is_multiple_of(p) {
                    break;
                }
                p /= 2;
            }
            p
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct QGrps<Rows, KvHeads>(PhantomData<(Rows, KvHeads)>);

impl<Rows: AxisName, KvHeads: AxisName> AxisName for QGrps<Rows, KvHeads> {
    const NAME: Ident = Ident::new("GqaQGrps");
    const SIZE: usize = {
        let denom = QRow8::SIZE * QPack::<Rows, KvHeads>::SIZE * <Layout<Rows>::Lanes as M>::SIZE;
        if denom > 0 && Rows::SIZE.is_multiple_of(denom) {
            Rows::SIZE / denom
        } else {
            1
        }
    };
}

type SharedOnlineSlices<Rows, KvHeads> = m![
    { Symbol<QPack<Rows, KvHeads>> } # ({ Symbol<MaxPack<KvHeads>> }),
    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
    Cache / 64,
    { Layout<Rows>::Lanes } # 8 % 4
];

type SharedMergeSlices<Rows, KvHeads> = m![
    { Symbol<QPack<Rows, KvHeads>> } # ({ Symbol<MaxPack<KvHeads>> }),
    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
    { Layout<Rows>::Lanes } # 8 % 4,
    Cache / 64
];

type SharedMergeAgreed<Rows, KvHeads> = m![
    { Symbol<QPack<Rows, KvHeads>> } # ({ Symbol<MaxPack<KvHeads>> }),
    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
    { Layout<Rows>::Lanes } # 8 % 4,
    8
];

type SharedMergeMerged<Rows, KvHeads> = m![
    { Symbol<QPack<Rows, KvHeads>> } # ({ Symbol<MaxPack<KvHeads>> }),
    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
    { Layout<Rows>::Lanes } # 8 % 4,
    1 # 8
];

type SharedOnlineShards<Rows, KvHeads, Groups, Head, const SCALE: usize, Chips = Chip> =
    partition::Geometry<
        Chips,
        Cluster<Rows>,
        SharedOnlineSlices<Rows, KvHeads>,
        SharedMergeAgreed<Rows, KvHeads>,
        SharedMergeMerged<Rows, KvHeads>,
        m![QRow8],
        m![Groups],
        m![Head],
        m![Cache % 64],
        Cache,
        8,
        SCALE,
    >;

type SharedMergeShards<Rows, KvHeads, Groups, Head, const SCALE: usize, Chips = Chip> =
    partition::Geometry<
        Chips,
        Cluster<Rows>,
        SharedMergeSlices<Rows, KvHeads>,
        SharedMergeAgreed<Rows, KvHeads>,
        SharedMergeMerged<Rows, KvHeads>,
        m![QRow8],
        m![Groups],
        m![Head],
        m![Cache % 64],
        Cache,
        8,
        SCALE,
    >;

#[derive(Clone, Debug)]
struct PlanRowSl<Rows, KvHeads, Windows, const N: usize>(PhantomData<(Rows, KvHeads, Windows)>);

impl<Rows: AxisName, KvHeads: AxisName, Windows: AxisName, const N: usize> AxisName
    for PlanRowSl<Rows, KvHeads, Windows, N>
{
    const NAME: Ident = Ident::new("GqaPlanRowSl");
    const SIZE: usize = {
        let cap = if Windows::SIZE > 0 && Windows::SIZE <= 256 {
            256 / Windows::SIZE
        } else {
            1
        };
        let half_ts = PackedTileSpan::<Rows, KvHeads, N>::SIZE / 2;
        let bound = if half_ts > 0 { half_ts } else { 1 };
        if cap <= bound { cap } else { bound }
    };
}

#[derive(Clone, Debug)]
struct WinBlk8<Windows>(PhantomData<Windows>);

impl<Windows: AxisName> AxisName for WinBlk8<Windows> {
    const NAME: Ident = Ident::new("GqaWinBlk8");
    const SIZE: usize = if Windows::SIZE >= 8 && Windows::SIZE.is_multiple_of(8) {
        Windows::SIZE / 8
    } else {
        1
    };
}
#[derive(Clone, Debug)]
struct WinChunk8<Windows>(PhantomData<Windows>);

impl<Windows: AxisName> AxisName for WinChunk8<Windows> {
    const NAME: Ident = Ident::new("GqaWinChunk8");
    const SIZE: usize = Windows::SIZE / WinBlk8::<Windows>::SIZE;
}

#[derive(Clone, Debug)]
struct PlanPadSl<Rows, KvHeads, Windows, const N: usize>(PhantomData<(Rows, KvHeads, Windows)>);

impl<Rows: AxisName, KvHeads: AxisName, Windows: AxisName, const N: usize> AxisName
    for PlanPadSl<Rows, KvHeads, Windows, N>
{
    const NAME: Ident = Ident::new("GqaPlanPadSl");
    const SIZE: usize = {
        let used = Windows::SIZE * PlanRowSl::<Rows, KvHeads, Windows, N>::SIZE;
        if used > 0 && 256usize.is_multiple_of(used) {
            256 / used
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct PlanLocalRows<Rows, KvHeads, Windows, const N: usize>(PhantomData<(Rows, KvHeads, Windows)>);

impl<Rows: AxisName, KvHeads: AxisName, Windows: AxisName, const N: usize> AxisName
    for PlanLocalRows<Rows, KvHeads, Windows, N>
{
    const NAME: Ident = Ident::new("GqaPlanLocalRows");
    const SIZE: usize = {
        let ts = PackedTileSpan::<Rows, KvHeads, N>::SIZE;
        let rs = PlanRowSl::<Rows, KvHeads, Windows, N>::SIZE;
        if rs > 0 && ts.is_multiple_of(rs) {
            ts / rs
        } else {
            1
        }
    };
}

type SharedTileChunk<Rows, KvHeads, Head, Chips = Chip> = DmTensor<
    bf16,
    Chips,
    Cluster<Rows>,
    CacheSlices<Rows, KvHeads>,
    m![KeyValue, Cache % 64, Head],
>;

pub(super) type PackedInDm<Rows, KvHeads, Head, const N: usize, Chips = Chip, D = bf16> = DmTensor<
    D,
    Chips,
    Cluster<Rows>,
    m![
        { PackSlots<Rows, KvHeads, N> } # ({ Symbol<MaxPack<KvHeads>> }),
        KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
        { Layout<Rows>::Lanes } # 8 % 4,
        BlockIndex / 4
    ],
    m![{ TileRows<Rows, N> }, KeyValue, BlockIndex % 4, Block, Head],
>;

pub(super) type SharedSingleDm<KvHeads, Head, Chips = Chip, D = bf16> = DmTensor<
    D,
    Chips,
    crate::tensor::mapping::BroadcastClusters,
    m![
        1 # ({ Symbol<MaxPack<KvHeads>> }),
        KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
        1 # 4,
        BlockIndex / 4
    ],
    m![KeyValue, BlockIndex % 4, Block, Head],
>;

type PackedEntries<Rows, KvHeads, const N: usize, Chips = Chip> = HbmTensor<
    i32,
    Chips,
    m![
        { PackSlots<Rows, KvHeads, N> },
        { TileRows<Rows, N> },
        { Layout<Rows>::Lanes },
        BlockIndex
    ],
>;

type PackedLengths<Rows, KvHeads, const N: usize, Chips = Chip> = HbmTensor<
    i32,
    Chips,
    m![
        { PackSlots<Rows, KvHeads, N> },
        { TileRows<Rows, N> },
        { Layout<Rows>::Lanes }
    ],
>;

/// Pass `.0` over packed `N`-row tiles filling the eight-PE slice partition.
pub struct PackedPass<KvHeads, const N: usize>(pub usize, PhantomData<fn() -> KvHeads>);

impl<KvHeads, const N: usize> Clone for PackedPass<KvHeads, N> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<KvHeads, const N: usize> Copy for PackedPass<KvHeads, N> {}

impl<KvHeads, const N: usize> PackedPass<KvHeads, N> {
    pub const fn new(tile: usize) -> Self {
        Self(tile, PhantomData)
    }
}

/// Source extension for row-group head-slot packed attention passes.
pub(crate) trait PackedSource<
    Rows: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Chips: M,
    const N: usize,
>
{
    type Index;
    type Scalar: shard::KvScalar;
    type SharedLengths;

    fn prepare_packed(
        &self,
        device: &mut Device,
        at: usize,
        pass: PackedPass<KvHeads, N>,
    ) -> Self::Index;

    fn load_packed(
        &self,
        device: &mut Device,
        index: &Self::Index,
    ) -> PackedChunk<Rows, KvHeads, Head, N, Chips, Self::Scalar>;

    fn shared_all_diff(&self, _device: &mut Device, _rest: usize) -> Option<Value<Chips>> {
        None
    }

    fn load_shared_all_window(
        &self,
        _device: &mut Device,
        _at: usize,
    ) -> SharedChunk<Rows, KvHeads, Head, N, Chips, bf16> {
        unreachable!("shared window load is only called when shared_all_diff returns Some")
    }

    /// Returns `(diff_flag, max_length)` for window `at` when shared-KV gather is supported;
    /// `diff_flag == 0` iff every row shares the exact same block-table entries on window `at`.
    fn shared_window_diff(
        &self,
        _device: &mut Device,
        _at: usize,
    ) -> Option<(Value<Chips>, Value<Chips>)> {
        None
    }

    fn load_shared_window(
        &self,
        _device: &mut Device,
        _at: usize,
        _length: &Value<Chips>,
    ) -> SharedChunk<Rows, KvHeads, Head, N, Chips> {
        unreachable!("shared window load is only called when shared_window_diff returns Some")
    }

    fn load_shared_tile_window(
        &self,
        _device: &mut Device,
        _at: usize,
        _length: &Value<Chips>,
    ) -> SharedTileChunk<Rows, KvHeads, Head, Chips> {
        unreachable!("shared tile window load is only called when shared_window_diff returns Some")
    }

    fn shared_window_from(&self, _device: &mut Device, _at: usize) -> Option<Value<Chips>> {
        None
    }

    fn shared_prefix_plan(
        &self,
        _device: &mut Device,
        _rest: usize,
    ) -> Option<(Value<Chips>, Value<Chips>)> {
        None
    }

    fn shared_window_length(
        &self,
        _device: &mut Device,
        _at: usize,
        _start_tile: usize,
    ) -> HbmTensor<i32, Chips, m![1]> {
        unreachable!("shared window length is only called when shared_window_from returns Some")
    }

    fn shared_window_lengths(
        &self,
        _device: &mut Device,
        _count: usize,
        _start_tile: usize,
    ) -> Self::SharedLengths {
        unreachable!("shared window lengths is only called when shared_window_from returns Some")
    }

    fn load_shared_suffix_window(
        &self,
        _device: &mut Device,
        _at: usize,
        _length: &HbmTensor<i32, Chips, m![1]>,
    ) -> SharedChunk<Rows, KvHeads, Head, N, Chips, Self::Scalar> {
        unreachable!("shared suffix load is only called when shared_window_from returns Some")
    }

    fn load_shared_suffix_window_at(
        &self,
        _device: &mut Device,
        _at: usize,
        _lengths: &Self::SharedLengths,
    ) -> SharedChunk<Rows, KvHeads, Head, N, Chips, Self::Scalar> {
        unreachable!("shared suffix load is only called when shared_window_from returns Some")
    }

    fn load_shared_single_at(
        &self,
        _device: &mut Device,
        _at: usize,
        _lengths: &Self::SharedLengths,
    ) -> SharedSingleKv<Rows, KvHeads, Head, Chips, bf16> {
        unreachable!("shared single load is only called when shared_prefix_plan returns Some")
    }

    fn active_rest_tiles(&self, _device: &mut Device) -> Option<Value<Chips>> {
        None
    }

    fn shared_live_window_diff(
        &self,
        _device: &mut Device,
        _rest: usize,
        _live_tiles: usize,
    ) -> Option<Value<Chips>> {
        None
    }
}

/// Five-level DM hardware placement of paged grouped-query attention cache chunks.
pub struct GqaMap<Rows, KvHeads, Head, Windows, Chips = m![1], const N: usize = 32>(
    PhantomData<(Rows, KvHeads, Head, Windows, Chips)>,
);

impl<Rows: AxisName, KvHeads: AxisName, Head: AxisName, Windows: AxisName, Chips: M, const N: usize>
    Mapping for GqaMap<Rows, KvHeads, Head, Windows, Chips, N>
{
    type Sequence = m![Windows, { Tiles<Rows, N> }];
    type Chip = Chips;
    type Cluster = Cluster<Rows>;
    type Slice = CacheSlices<Rows, KvHeads>;
    type InSlice = m![{ TileRows<Rows, N> }, KeyValue, Cache % 64, Head];
}

/// The cache rows a step reads, 64 whole rows of one head per slice, each row its token's key
/// and value; `Count` row groups of them, every group unless one is named.
type Chunk<Rows, KvHeads, Head, Count = RowGroups<Rows>, Chips = Chip> = DmTensor<
    bf16,
    Chips,
    Cluster<Rows>,
    CacheSlices<Rows, KvHeads>,
    m![{ Count }, KeyValue, Cache % 64, Head],
>;

#[cfg(test)]
type EnvelopeTensor<Rows, KvHeads, Head, Windows> =
    HbmTensor<bf16, Chip, m![Rows, Windows, Cache, KeyValue, KvHeads, Head]>;

/// Every window of every row's history, for rows that carry it outright; in DRAM, since a slice's
/// sixteen-chunk data memory would otherwise bound the windows a history spans.
#[cfg(test)]
pub(super) struct Envelope<'a, Rows: AxisName, KvHeads: AxisName, Head: AxisName, Windows: AxisName>(
    pub &'a EnvelopeTensor<Rows, KvHeads, Head, Windows>,
);

/// One chunk as the gather writes it, needing no repartition: each table entry's token block on its
/// shard and its heads over their eight slices, the cells of [`Chunk`].
type InDm<Rows, KvHeads, Head, Count = RowGroups<Rows>, Chips = Chip> = DmTensor<
    bf16,
    Chips,
    Cluster<Rows>,
    m![KvHeads # 8, { Layout<Rows>::Lanes } # 8 % 4, BlockIndex / 4],
    m![{ Count }, KeyValue, BlockIndex % 4, Block, Head],
>;

/// One chunk's entries of a step's table, the only shape a gather takes an index in.
type Entries<Rows, Chips = Chip> = HbmTensor<i32, Chips, m![Rows, BlockIndex]>;

/// One chunk's entries of the row groups of one `N`-row tile, their lanes in order.
type TileEntries<Rows, const N: usize, Chips = Chip> =
    HbmTensor<i32, Chips, m![{ TileRows<Rows, N> }, { Layout<Rows>::Lanes }, BlockIndex]>;

pub(super) struct PagedPrefix<
    'l,
    Small: AxisName,
    PageRows: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M = Chip,
> {
    pub blocks: &'l Blocks<KvHeads, Head, bf16, Chips>,
    pub table: &'l HbmTensor<i32, Chips, m![PageRows, Windows, BlockIndex]>,
    pub lengths: &'l BlockCounts<PageRows, Windows, Chips>,
    pub small: PhantomData<Small>,
}

impl<
    Small: AxisName,
    PageRows: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
    const N: usize,
> PackedSource<Small, KvHeads, Head, Chips, N>
    for PagedPrefix<'_, Small, PageRows, KvHeads, Head, Windows, Chips>
{
    type Scalar = bf16;
    type SharedLengths = ();
    type Index = (
        PackedEntries<Small, KvHeads, N, Chips>,
        PackedLengths<Small, KvHeads, N, Chips>,
    );

    fn prepare_packed(
        &self,
        device: &mut Device,
        at: usize,
        pass: PackedPass<KvHeads, N>,
    ) -> Self::Index {
        const {
            assert!(PageRows::SIZE.is_multiple_of(Small::SIZE));
            assert!(<PackedTiles<Small, KvHeads, N> as M>::SIZE == 1);
        }
        let mut entries = PackedEntries::<Small, KvHeads, N, Chips>::new();
        // SAFETY: `PageRows` is a multiple of `Small`; tile 0 selects the first `Small` rows.
        unsafe {
            self.table
                .view()
                .reshape::<Chips, m![PageRows / Small, Small, Windows, BlockIndex]>()
        }
        .tile::<m![PageRows / Small], 1, m![
            PageRows / Small = 1 # (PageRows / Small),
            Small,
            Windows,
            BlockIndex
        ]>(0)
        .tile::<m![Windows], 1, m![
            PageRows / Small = 1 # (PageRows / Small),
            Small,
            Windows = 1 # Windows,
            BlockIndex
        ]>(at)
        .tile::<PackedTiles<Small, KvHeads, N>, 1, m![
            PageRows / Small = 1 # (PageRows / Small),
            { PackedTiles<Small, KvHeads, N> } = 1 # ({ PackedTiles<Small, KvHeads, N> }),
            { PackSlots<Small, KvHeads, N> },
            { TileRows<Small, N> },
            { Layout<Small>::Lanes },
            Windows = 1 # Windows,
            BlockIndex
        ]>(pass.0)
        .to_hbm_view(&mut device.tdma, entries.view_mut());

        let mut lengths = PackedLengths::<Small, KvHeads, N, Chips>::new();
        // SAFETY: `PageRows` is a multiple of `Small`; tile 0 selects the first `Small` rows.
        unsafe {
            self.lengths
                .view()
                .reshape::<Chips, m![Windows, PageRows / Small, Small]>()
        }
        .tile::<m![Windows], 1, m![Windows = 1 # Windows, PageRows / Small, Small]>(at)
        .tile::<m![PageRows / Small], 1, m![
            Windows = 1 # Windows,
            PageRows / Small = 1 # (PageRows / Small),
            Small
        ]>(0)
        .tile::<PackedTiles<Small, KvHeads, N>, 1, m![
            Windows = 1 # Windows,
            PageRows / Small = 1 # (PageRows / Small),
            { PackedTiles<Small, KvHeads, N> } = 1 # ({ PackedTiles<Small, KvHeads, N> }),
            { PackSlots<Small, KvHeads, N> },
            { TileRows<Small, N> },
            { Layout<Small>::Lanes }
        ]>(pass.0)
        .to_hbm_view(&mut device.tdma, lengths.view_mut());
        (entries, lengths)
    }

    fn load_packed(
        &self,
        device: &mut Device,
        (entries, lengths): &Self::Index,
    ) -> PackedChunk<Small, KvHeads, Head, N, Chips> {
        let in_dm: PackedInDm<Small, KvHeads, Head, N, Chips> = self
            .blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(entries)
            .prefix::<m![BlockIndex], _>(lengths, 0)
            .overfetch()
            .to_dm(&mut device.tdma);
        // SAFETY: a shard's four blocks are its 64 consecutive slots, preserving cell order.
        unsafe { in_dm.reshape() }
    }
}

/// A layer's cache blocks and the table of blocks each row reads.
pub struct Paged<
    'l,
    Rows: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M = Chip,
    D: MaterializableScalar = bf16,
> {
    pub blocks: &'l Blocks<KvHeads, Head, D, Chips>,
    pub table: &'l HbmTensor<i32, Chips, m![Rows, Windows, BlockIndex]>,
    pub lengths: &'l BlockCounts<Rows, Windows, Chips>,
}

#[cfg(test)]
impl<Rows: AxisName, KvHeads: AxisName, Head: AxisName, Windows: AxisName> Op<usize>
    for Envelope<'_, Rows, KvHeads, Head, Windows>
{
    type Output = Chunk<Rows, KvHeads, Head>;

    fn forward(&self, device: &mut Device, at: usize) -> Self::Output {
        let mut chunk = Chunk::<Rows, KvHeads, Head>::new();
        self.0
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache, KeyValue, KvHeads, Head]>(at)
            .to_dm_view(&mut device.tdma, chunk.view_mut());
        chunk
    }
}

#[cfg(test)]
impl<Rows: AxisName, KvHeads: AxisName, Head: AxisName, Windows: AxisName, const N: usize>
    Op<(usize, Pass<N>)> for Envelope<'_, Rows, KvHeads, Head, Windows>
{
    type Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, N>>;

    /// Window `at` of the row groups of `pass` alone.
    fn forward(&self, device: &mut Device, (at, pass): (usize, Pass<N>)) -> Self::Output {
        let mut chunk = Chunk::<Rows, KvHeads, Head, TileRows<Rows, N>>::new();
        self.0
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache, KeyValue, KvHeads, Head]>(at)
            .tile::<Tiles<Rows, N>, 1, m![
                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }), { TileRows<Rows, N> },
                { Layout<Rows>::Lanes }, Windows = 1 # Windows, Cache, KeyValue, KvHeads, Head
            ]>(pass.0)
            .to_dm_view(&mut device.tdma, chunk.view_mut());
        chunk
    }
}

impl<Rows: AxisName, KvHeads: AxisName, Head: AxisName, Windows: AxisName, Chips: M> Op<usize>
    for Paged<'_, Rows, KvHeads, Head, Windows, Chips>
{
    type Output = Chunk<Rows, KvHeads, Head, RowGroups<Rows>, Chips>;

    /// A gather takes its index as a whole tensor, so one chunk's entries are copied out of the
    /// table before they address the pool.
    fn forward(&self, device: &mut Device, at: usize) -> Self::Output {
        let mut entries = Entries::<Rows, Chips>::new();
        self.table
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .to_hbm_view(&mut device.tdma, entries.view_mut());
        let mut lengths: HbmTensor<i32, Chips, m![Rows]> = HbmTensor::new();
        self.lengths
            .view()
            .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
            .to_hbm_view(&mut device.tdma, lengths.view_mut());
        let in_dm: InDm<Rows, KvHeads, Head, RowGroups<Rows>, Chips> = self
            .blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(&entries)
            .prefix::<m![BlockIndex], _>(&lengths, 0)
            // Every table entry is readable and the bias masks a row's tokens past its prefix.
            .overfetch()
            .to_dm(&mut device.tdma);
        // SAFETY: a shard's four blocks are its 64 consecutive slots, so both nests name the same
        // cells in the same order.
        unsafe { in_dm.reshape() }
    }
}

impl<Rows: AxisName, KvHeads: AxisName, Head: AxisName, Windows: AxisName, Chips: M, const N: usize>
    Op<(usize, Pass<N>)> for Paged<'_, Rows, KvHeads, Head, Windows, Chips>
{
    type Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, N>, Chips>;

    /// Window `at` of the row groups of `pass` alone: only their entries address the pool.
    fn forward(&self, device: &mut Device, (at, pass): (usize, Pass<N>)) -> Self::Output {
        let mut entries = TileEntries::<Rows, N, Chips>::new();
        self.table
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .tile::<Tiles<Rows, N>, 1, m![
                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }), { TileRows<Rows, N> },
                { Layout<Rows>::Lanes }, Windows = 1 # Windows, BlockIndex
            ]>(pass.0)
            .to_hbm_view(&mut device.tdma, entries.view_mut());
        let in_dm: InDm<Rows, KvHeads, Head, TileRows<Rows, N>, Chips> = self
            .blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(&entries)
            .to_dm(&mut device.tdma);
        // SAFETY: a shard's four blocks are its 64 consecutive slots, so both nests name the same
        // cells in the same order.
        unsafe { in_dm.reshape() }
    }
}

#[cfg(test)]
impl<Rows: AxisName, KvHeads: AxisName, Head: AxisName, Windows: AxisName, const N: usize>
    PackedSource<Rows, KvHeads, Head, Chip, N> for Envelope<'_, Rows, KvHeads, Head, Windows>
{
    type Index = (usize, PackedPass<KvHeads, N>);
    type Scalar = bf16;
    type SharedLengths = ();

    fn prepare_packed(
        &self,
        _device: &mut Device,
        at: usize,
        pass: PackedPass<KvHeads, N>,
    ) -> Self::Index {
        (at, pass)
    }

    fn load_packed(
        &self,
        device: &mut Device,
        &(at, pass): &Self::Index,
    ) -> PackedChunk<Rows, KvHeads, Head, N, Chip> {
        let mut chunk = PackedChunk::<Rows, KvHeads, Head, N, Chip>::new();
        self.0
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache, KeyValue, KvHeads, Head]>(
                at,
            )
            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                { PackSlots<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                Windows = 1 # Windows,
                Cache,
                KeyValue,
                KvHeads,
                Head
            ]>(pass.0)
            .to_dm_view(&mut device.tdma, chunk.view_mut());
        chunk
    }
}

impl<
    Rows: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
    D: shard::KvScalar,
    const N: usize,
> PackedSource<Rows, KvHeads, Head, Chips, N>
    for Paged<'_, Rows, KvHeads, Head, Windows, Chips, D>
{
    type Index = (
        PackedEntries<Rows, KvHeads, N, Chips>,
        PackedLengths<Rows, KvHeads, N, Chips>,
    );
    type Scalar = D;
    type SharedLengths = HbmTensor<i32, Chips, m![Windows, 1 # 8]>;

    fn prepare_packed(
        &self,
        device: &mut Device,
        at: usize,
        pass: PackedPass<KvHeads, N>,
    ) -> Self::Index {
        let mut entries = PackedEntries::<Rows, KvHeads, N, Chips>::new();
        self.table
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                { PackSlots<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                Windows = 1 # Windows,
                BlockIndex
            ]>(pass.0)
            .to_hbm_view(&mut device.tdma, entries.view_mut());
        let mut lengths = PackedLengths::<Rows, KvHeads, N, Chips>::new();
        self.lengths
            .view()
            .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                Windows = 1 # Windows,
                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                { PackSlots<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes }
            ]>(pass.0)
            .to_hbm_view(&mut device.tdma, lengths.view_mut());
        (entries, lengths)
    }

    fn load_packed(
        &self,
        device: &mut Device,
        (entries, lengths): &Self::Index,
    ) -> PackedChunk<Rows, KvHeads, Head, N, Chips, D> {
        let raw: PackedInDm<Rows, KvHeads, Head, N, Chips, D> = self
            .blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(entries)
            .prefix::<m![BlockIndex], _>(lengths, 0)
            .overfetch()
            .to_dm(&mut device.tdma);
        unsafe { raw.reshape() }
    }

    fn shared_live_window_diff(
        &self,
        device: &mut Device,
        rest: usize,
        live_tiles: usize,
    ) -> Option<Value<Chips>> {
        use crate::tensor::mapping::{BroadcastClusters, BroadcastSlices};
        type TileRowsCount<Rows, KvHeads, const N: usize> =
            m![{ PackSlots<Rows, KvHeads, N> }, { TileRows<Rows, N> }, { Layout<Rows>::Lanes }];
        if const {
            !(Rows::SIZE.is_multiple_of(8)
                && <Pack<Rows, KvHeads, N> as AxisName>::SIZE
                    == <MaxPack<KvHeads> as AxisName>::SIZE)
        } {
            return None;
        }
        let reduce_tile = |device: &mut Device, at: usize, tile: usize| {
            let mut tab: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![{ TileRowsCount<Rows, KvHeads, N> }, BlockIndex],
            > = DmTensor::new();
            self.table
                .view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    Windows = 1 # Windows,
                    BlockIndex
                ]>(tile)
                .to_dm_view(&mut device.tdma, tab.view_mut());
            let hi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![BlockIndex]> =
                device
                    .main
                    .begin(tab.view())
                    .fetch::<m![{ TileRowsCount<Rows, KvHeads, N> }, BlockIndex / 8], m![
                        BlockIndex % 8
                    ]>()
                    .collect::<m![{ TileRowsCount<Rows, KvHeads, N> }, BlockIndex / 8], m![
                        BlockIndex % 8
                    ]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ TileRowsCount<Rows, KvHeads, N> }, BlockIndex / 4], m![
                        BlockIndex % 4
                    ]>()
                    .vector_intra_slice_reduce::<Rows, m![BlockIndex / 4], m![BlockIndex % 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_concat::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .vector_final()
                    .commit_trim::<m![BlockIndex % 8]>()
                    .commit();
            let neg_lo: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![BlockIndex]> =
                device
                    .main
                    .begin(tab.view())
                    .fetch::<m![{ TileRowsCount<Rows, KvHeads, N> }, BlockIndex / 8], m![
                        BlockIndex % 8
                    ]>()
                    .collect::<m![{ TileRowsCount<Rows, KvHeads, N> }, BlockIndex / 8], m![
                        BlockIndex % 8
                    ]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::MulInt, -1)
                    .vector_narrow_split::<m![{ TileRowsCount<Rows, KvHeads, N> }, BlockIndex / 4], m![
                        BlockIndex % 4
                    ]>()
                    .vector_intra_slice_reduce::<Rows, m![BlockIndex / 4], m![BlockIndex % 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_concat::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .vector_final()
                    .commit_trim::<m![BlockIndex % 8]>()
                    .commit();
            let mut len: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                TileRowsCount<Rows, KvHeads, N>,
            > = DmTensor::new();
            self.lengths
                .view()
                .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    Windows = 1 # Windows,
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes }
                ]>(tile)
                .to_dm_view(&mut device.tdma, len.view_mut());
            let lhi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> = device
                .main
                .begin(len.view())
                .fetch::<m![{ TileRowsCount<Rows, KvHeads, N> } / 8], m![
                    { TileRowsCount<Rows, KvHeads, N> } % 8
                ]>()
                .collect::<m![{ TileRowsCount<Rows, KvHeads, N> } / 8], m![
                    { TileRowsCount<Rows, KvHeads, N> } % 8
                ]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ TileRowsCount<Rows, KvHeads, N> } / 4], m![
                    { TileRowsCount<Rows, KvHeads, N> } % 4
                ]>()
                .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let lneg: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> = device
                .main
                .begin(len.view())
                .fetch::<m![{ TileRowsCount<Rows, KvHeads, N> } / 8], m![
                    { TileRowsCount<Rows, KvHeads, N> } % 8
                ]>()
                .collect::<m![{ TileRowsCount<Rows, KvHeads, N> } / 8], m![
                    { TileRowsCount<Rows, KvHeads, N> } % 8
                ]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::MulInt, -1)
                .vector_narrow_split::<m![{ TileRowsCount<Rows, KvHeads, N> } / 4], m![
                    { TileRowsCount<Rows, KvHeads, N> } % 4
                ]>()
                .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            (hi, neg_lo, lhi, lneg)
        };
        let window_diff = |device: &mut Device, at: usize| {
            let (tab_hi, tab_neg_lo, len_hi, len_neg_lo) = if live_tiles
                == <PackedTiles<Rows, KvHeads, N> as M>::SIZE
            {
                let mut tab0: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![Rows, BlockIndex],
                > = DmTensor::new();
                self.table
                    .view()
                    .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
                    .to_dm_view(&mut device.tdma, tab0.view_mut());
                let hi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![BlockIndex]> =
                    device
                        .main
                        .begin(tab0.view())
                        .fetch::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                        .collect::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Rows, BlockIndex / 4], m![BlockIndex % 4]>()
                        .vector_intra_slice_reduce::<Rows, m![BlockIndex / 4], m![BlockIndex % 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_concat::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .vector_final()
                        .commit_trim::<m![BlockIndex % 8]>()
                        .commit();
                let neg_lo: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![BlockIndex],
                > = device
                    .main
                    .begin(tab0.view())
                    .fetch::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                    .collect::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::MulInt, -1)
                    .vector_narrow_split::<m![Rows, BlockIndex / 4], m![BlockIndex % 4]>()
                    .vector_intra_slice_reduce::<Rows, m![BlockIndex / 4], m![BlockIndex % 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_concat::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .vector_final()
                    .commit_trim::<m![BlockIndex % 8]>()
                    .commit();
                let mut len0: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![Rows]> =
                    DmTensor::new();
                self.lengths
                    .view()
                    .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
                    .to_dm_view(&mut device.tdma, len0.view_mut());
                let lhi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                    device
                        .main
                        .begin(len0.view())
                        .fetch::<m![Rows / 8], m![Rows % 8]>()
                        .collect::<m![Rows / 8], m![Rows % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Rows / 4], m![Rows % 4]>()
                        .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                let lneg: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                    device
                        .main
                        .begin(len0.view())
                        .fetch::<m![Rows / 8], m![Rows % 8]>()
                        .collect::<m![Rows / 8], m![Rows % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::MulInt, -1)
                        .vector_narrow_split::<m![Rows / 4], m![Rows % 4]>()
                        .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                (hi, neg_lo, lhi, lneg)
            } else {
                let (mut tab_hi, mut tab_neg_lo, mut len_hi, mut len_neg_lo) =
                    reduce_tile(device, at, 0);
                for step in 0..live_tiles - 1 {
                    let (hi, neg_lo, lhi, lneg) = reduce_tile(device, at, step + 1);
                    let hi_vrf: VrfTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![BlockIndex / 8, BlockIndex % 8],
                    > = device
                        .sub
                        .begin(hi.view())
                        .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .to_vrf();
                    tab_hi = device
                        .main
                        .begin(tab_hi.view())
                        .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_clip(ClipBinaryOpI32::Max, &hi_vrf)
                        .vector_final()
                        .commit_trim::<m![BlockIndex % 8]>()
                        .commit();
                    let neg_vrf: VrfTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![BlockIndex / 8, BlockIndex % 8],
                    > = device
                        .sub
                        .begin(neg_lo.view())
                        .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .to_vrf();
                    tab_neg_lo = device
                        .main
                        .begin(tab_neg_lo.view())
                        .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_clip(ClipBinaryOpI32::Max, &neg_vrf)
                        .vector_final()
                        .commit_trim::<m![BlockIndex % 8]>()
                        .commit();
                    let lhi_vrf: VrfTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .sub
                        .begin(lhi.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                    len_hi = device
                        .main
                        .begin(len_hi.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_clip(ClipBinaryOpI32::Max, &lhi_vrf)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    let lneg_vrf: VrfTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .sub
                        .begin(lneg.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                    len_neg_lo = device
                        .main
                        .begin(len_neg_lo.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_clip(ClipBinaryOpI32::Max, &lneg_vrf)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                }
                (tab_hi, tab_neg_lo, len_hi, len_neg_lo)
            };
            let tab_neg_vrf: VrfTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![BlockIndex / 8, BlockIndex % 8],
            > = device
                .sub
                .begin(tab_neg_lo.view())
                .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                .to_vrf();
            let tab_span: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .main
                    .begin(tab_hi.view())
                    .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::AddFxp, &tab_neg_vrf)
                    .vector_narrow_split::<m![BlockIndex / 4], m![BlockIndex % 4]>()
                    .vector_intra_slice_reduce::<BlockIndex, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            let lneg_vrf: VrfTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .sub
                    .begin(len_neg_lo.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
            let len_span: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .main
                    .begin(len_hi.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::AddFxp, &lneg_vrf)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            let len_span_vrf: VrfTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .sub
                    .begin(len_span.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
            device
                .main
                .begin(tab_span.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, &len_span_vrf)
                .vector_clip(ClipBinaryOpI32::Max, 0)
                .vector_clip(ClipBinaryOpI32::Min, 1)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit::<m![1 # 8]>()
        };
        let mut diff_dm = window_diff(device, 0);
        if rest > 0 {
            let mut last_diff = window_diff(device, rest);
            let next_vrf: VrfTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .sub
                    .begin(last_diff.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
            diff_dm = device
                .main
                .begin(diff_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpI32::Max, &next_vrf)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let _ = &mut last_diff;
        }
        let mut flag: Value<Chips> = HbmTensor::new();
        diff_dm
            .view()
            .to_hbm_view(&mut device.tdma, flag.view_mut());
        Some(flag)
    }

    fn shared_all_diff(&self, device: &mut Device, rest: usize) -> Option<Value<Chips>> {
        use crate::tensor::mapping::{BroadcastClusters, BroadcastSlices};
        if const {
            !(Rows::SIZE.is_multiple_of(8)
                && <Pack<Rows, KvHeads, N> as AxisName>::SIZE
                    == <MaxPack<KvHeads> as AxisName>::SIZE)
        } {
            return None;
        }
        if const { Rows::SIZE.is_multiple_of(256) && BlockIndex::SIZE == 32 } {
            let window_flag_fast = |device: &mut Device,
                                    at: usize|
             -> DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![1 # 8],
            > {
                let mut tab: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    m![Rows / (Rows / 32) # 256],
                    m![Rows % (Rows / 32), BlockIndex],
                > = DmTensor::new();
                self.table
                    .view()
                    .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
                    .to_dm_view(&mut device.tdma, tab.view_mut());
                let tab_hi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![BlockIndex]> =
                    device
                        .main
                        .begin(tab.view())
                        .fetch::<m![Rows % (Rows / 32), BlockIndex / 8], m![BlockIndex % 8]>()
                        .collect::<m![Rows % (Rows / 32), BlockIndex / 8], m![BlockIndex % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Rows % (Rows / 32), BlockIndex / 4], m![
                            BlockIndex % 4
                        ]>()
                        .vector_intra_slice_reduce::<Rows, m![BlockIndex / 4], m![BlockIndex % 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_concat::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .vector_inter_slice_reduce::<BroadcastSlices, m![BlockIndex / 8]>(
                            InterSliceReduceOpI32::Max,
                        )
                        .vector_final()
                        .commit_trim::<m![BlockIndex % 8]>()
                        .commit();
                let tab_neg_lo: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![BlockIndex],
                > = device
                    .main
                    .begin(tab.view())
                    .fetch::<m![Rows % (Rows / 32), BlockIndex / 8], m![BlockIndex % 8]>()
                    .collect::<m![Rows % (Rows / 32), BlockIndex / 8], m![BlockIndex % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::MulInt, -1)
                    .vector_narrow_split::<m![Rows % (Rows / 32), BlockIndex / 4], m![
                        BlockIndex % 4
                    ]>()
                    .vector_intra_slice_reduce::<Rows, m![BlockIndex / 4], m![BlockIndex % 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_concat::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .vector_inter_slice_reduce::<BroadcastSlices, m![BlockIndex / 8]>(
                        InterSliceReduceOpI32::Max,
                    )
                    .vector_final()
                    .commit_trim::<m![BlockIndex % 8]>()
                    .commit();
                let tab_neg_vrf: VrfTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![BlockIndex / 8, BlockIndex % 8],
                > = device
                    .sub
                    .begin(tab_neg_lo.view())
                    .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .to_vrf();
                let tab_span: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                    device
                        .main
                        .begin(tab_hi.view())
                        .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::AddFxp, &tab_neg_vrf)
                        .vector_narrow_split::<m![BlockIndex / 4], m![BlockIndex % 4]>()
                        .vector_intra_slice_reduce::<BlockIndex, m![1], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                let mut len: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    m![Rows / (Rows / 32) # 256],
                    m![Rows % (Rows / 32)],
                > = DmTensor::new();
                self.lengths
                    .view()
                    .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
                    .to_dm_view(&mut device.tdma, len.view_mut());
                let len_hi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                    device
                        .main
                        .begin(len.view())
                        .fetch::<m![Rows % (Rows / 32) / 8], m![Rows % 8]>()
                        .collect::<m![Rows % (Rows / 32) / 8], m![Rows % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Rows % (Rows / 32) / 4], m![Rows % 4]>()
                        .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(
                            IntraSliceReduceOpI32::Max,
                        )
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_inter_slice_reduce::<BroadcastSlices, m![1]>(
                            InterSliceReduceOpI32::Max,
                        )
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                let len_neg_lo: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![1 # 8],
                > = device
                    .main
                    .begin(len.view())
                    .fetch::<m![Rows % (Rows / 32) / 8], m![Rows % 8]>()
                    .collect::<m![Rows % (Rows / 32) / 8], m![Rows % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::MulInt, -1)
                    .vector_narrow_split::<m![Rows % (Rows / 32) / 4], m![Rows % 4]>()
                    .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_inter_slice_reduce::<BroadcastSlices, m![1]>(InterSliceReduceOpI32::Max)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                let len_neg_vrf: VrfTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![1 # 8],
                > = device
                    .sub
                    .begin(len_neg_lo.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let tab_span_vrf: VrfTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![1 # 8],
                > = device
                    .sub
                    .begin(tab_span.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                device
                    .main
                    .begin(len_hi.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::AddFxp, &len_neg_vrf)
                    .vector_clip(ClipBinaryOpI32::Max, &tab_span_vrf)
                    .vector_clip(ClipBinaryOpI32::Min, 1)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit()
            };
            let mut acc = window_flag_fast(device, 0);
            for at in 0..rest {
                let wf = window_flag_fast(device, at + 1);
                let wf_vrf: VrfTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                    device
                        .sub
                        .begin(wf.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                acc = device
                    .main
                    .begin(acc.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpI32::Max, &wf_vrf)
                    .vector_clip(ClipBinaryOpI32::Min, 1)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            }
            let mut flag: Value<Chips> = HbmTensor::new();
            acc.view().to_hbm_view(&mut device.tdma, flag.view_mut());
            return Some(flag);
        }
        let window_flag = |device: &mut Device,
                           at: usize|
         -> DmTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![1 # 8],
        > {
            let mut tab: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![Rows, BlockIndex],
            > = DmTensor::new();
            self.table
                .view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
                .to_dm_view(&mut device.tdma, tab.view_mut());
            let tab_hi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![BlockIndex]> =
                device
                    .main
                    .begin(tab.view())
                    .fetch::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                    .collect::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Rows, BlockIndex / 4], m![BlockIndex % 4]>()
                    .vector_intra_slice_reduce::<Rows, m![BlockIndex / 4], m![BlockIndex % 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_concat::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .vector_final()
                    .commit_trim::<m![BlockIndex % 8]>()
                    .commit();
            let tab_neg_lo: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![BlockIndex],
            > = device
                .main
                .begin(tab.view())
                .fetch::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                .collect::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::MulInt, -1)
                .vector_narrow_split::<m![Rows, BlockIndex / 4], m![BlockIndex % 4]>()
                .vector_intra_slice_reduce::<Rows, m![BlockIndex / 4], m![BlockIndex % 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_concat::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                .vector_final()
                .commit_trim::<m![BlockIndex % 8]>()
                .commit();
            let tab_neg_vrf: VrfTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![BlockIndex / 8, BlockIndex % 8],
            > = device
                .sub
                .begin(tab_neg_lo.view())
                .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                .to_vrf();
            let tab_span: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .main
                    .begin(tab_hi.view())
                    .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::AddFxp, &tab_neg_vrf)
                    .vector_narrow_split::<m![BlockIndex / 4], m![BlockIndex % 4]>()
                    .vector_intra_slice_reduce::<BlockIndex, m![1], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            let mut len: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![Rows]> =
                DmTensor::new();
            self.lengths
                .view()
                .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
                .to_dm_view(&mut device.tdma, len.view_mut());
            let len_hi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .main
                    .begin(len.view())
                    .fetch::<m![Rows / 8], m![Rows % 8]>()
                    .collect::<m![Rows / 8], m![Rows % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Rows / 4], m![Rows % 4]>()
                    .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            let len_neg_lo: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .main
                    .begin(len.view())
                    .fetch::<m![Rows / 8], m![Rows % 8]>()
                    .collect::<m![Rows / 8], m![Rows % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::MulInt, -1)
                    .vector_narrow_split::<m![Rows / 4], m![Rows % 4]>()
                    .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            let len_neg_vrf: VrfTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .sub
                    .begin(len_neg_lo.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
            let tab_span_vrf: VrfTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .sub
                    .begin(tab_span.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
            device
                .main
                .begin(len_hi.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, &len_neg_vrf)
                .vector_clip(ClipBinaryOpI32::Max, &tab_span_vrf)
                .vector_clip(ClipBinaryOpI32::Min, 1)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit()
        };
        let mut acc = window_flag(device, 0);
        for at in 0..rest {
            let wf = window_flag(device, at + 1);
            let wf_vrf: VrfTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .sub
                    .begin(wf.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
            acc = device
                .main
                .begin(acc.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpI32::Max, &wf_vrf)
                .vector_clip(ClipBinaryOpI32::Min, 1)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        }
        let mut flag: Value<Chips> = HbmTensor::new();
        acc.view().to_hbm_view(&mut device.tdma, flag.view_mut());
        Some(flag)
    }

    fn load_shared_all_window(
        &self,
        device: &mut Device,
        at: usize,
    ) -> SharedChunk<Rows, KvHeads, Head, N, Chips, bf16> {
        let mut entries: HbmTensor<i32, Chips, m![BlockIndex]> = HbmTensor::new();
        self.table
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(0)
            .to_hbm_view(&mut device.tdma, entries.view_mut());
        let mut length: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
        self.lengths
            .view()
            .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
            .tile::<m![Rows], 1, m![Windows = 1 # Windows, Rows = 1 # Rows]>(0)
            .to_hbm_view(&mut device.tdma, length.view_mut());
        let raw: SharedSingleDm<KvHeads, Head, Chips, D> = self
            .blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(&entries)
            .prefix::<m![BlockIndex], _>(&length, 0)
            .overfetch()
            .to_dm(&mut device.tdma);
        let single: SharedSingleDm<KvHeads, Head, Chips, bf16> =
            shard::KvScalar::decode_shared_single::<KvHeads, Head, Chips>(device, raw);
        let in_hbm: HbmTensor<bf16, Chips, m![KeyValue, KvHeads, BlockIndex, Block, Head]> =
            single.to_hbm(&mut device.tdma);
        let broadcast: DmTensor<
            bf16,
            Chips,
            m![2],
            m![
                ({ Symbol<MaxPack<KvHeads>> }),
                KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                4,
                BlockIndex / 4
            ],
            m![KeyValue, BlockIndex % 4, Block, Head],
        > = in_hbm.to_dm(&mut device.tdma);
        unsafe { broadcast.reshape() }
    }

    fn active_rest_tiles(&self, device: &mut Device) -> Option<Value<Chips>> {
        use crate::tensor::mapping::{BroadcastClusters, BroadcastSlices};
        type Tc<Rows, KvHeads, const N: usize> = Symbol<PackedTileCount<Rows, KvHeads, N>>;
        type Ts<Rows, KvHeads, const N: usize> = Symbol<PackedTileSpan<Rows, KvHeads, N>>;
        if const {
            !(Windows::SIZE >= 2
                && PackedTileCount::<Rows, KvHeads, N>::SIZE >= 2
                && PackedTileSpan::<Rows, KvHeads, N>::SIZE.is_multiple_of(8))
        } {
            return None;
        }
        let mut len1: DmTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> }],
        > = DmTensor::new();
        unsafe {
            self.lengths.view().reshape::<Chips, m![
                Windows,
                { Tc<Rows, KvHeads, N> },
                { Ts<Rows, KvHeads, N> }
            ]>()
        }
        .tile::<m![Windows], 1, m![
            Windows = 1 # Windows,
            { Tc<Rows, KvHeads, N> },
            { Ts<Rows, KvHeads, N> }
        ]>(1)
        .to_dm_view(&mut device.tdma, len1.view_mut());
        let tile_active: DmTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
        > = device
            .main
            .begin(len1.view())
            .fetch::<m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } / 8], m![{ Ts<Rows, KvHeads, N> } % 8]>()
            .collect::<m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } / 8], m![{ Ts<Rows, KvHeads, N> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } / 4], m![{ Ts<Rows, KvHeads, N> } % 4]>()
            .vector_intra_slice_reduce::<
                PackedTileSpan<Rows, KvHeads, N>,
                m![{ Tc<Rows, KvHeads, N> }],
                m![1 # 4],
            >(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpI32::Max, 0)
            .vector_clip(ClipBinaryOpI32::Min, 1)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let count_dm: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> = device
            .main
            .begin(tile_active.view())
            .fetch::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
            .collect::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<PackedTileCount<Rows, KvHeads, N>, m![1], m![1 # 4]>(
                IntraSliceReduceOpI32::AddSat,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpI32::Max, 1)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mut count: Value<Chips> = HbmTensor::new();
        count_dm
            .view()
            .to_hbm_view(&mut device.tdma, count.view_mut());
        Some(count)
    }

    fn shared_window_diff(
        &self,
        device: &mut Device,
        at: usize,
    ) -> Option<(Value<Chips>, Value<Chips>)> {
        use crate::tensor::mapping::{BroadcastClusters, BroadcastSlices};
        if const { !Rows::SIZE.is_multiple_of(8) } {
            return None;
        }
        let mut tab0: DmTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![Rows, BlockIndex],
        > = DmTensor::new();
        self.table
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .to_dm_view(&mut device.tdma, tab0.view_mut());
        let tab_hi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![BlockIndex]> =
            device
                .main
                .begin(tab0.view())
                .fetch::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                .collect::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Rows, BlockIndex / 4], m![BlockIndex % 4]>()
                .vector_intra_slice_reduce::<Rows, m![BlockIndex / 4], m![BlockIndex % 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_concat::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                .vector_final()
                .commit_trim::<m![BlockIndex % 8]>()
                .commit();
        let tab_neg_lo: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![BlockIndex]> =
            device
                .main
                .begin(tab0.view())
                .fetch::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                .collect::<m![Rows, BlockIndex / 8], m![BlockIndex % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::MulInt, -1)
                .vector_narrow_split::<m![Rows, BlockIndex / 4], m![BlockIndex % 4]>()
                .vector_intra_slice_reduce::<Rows, m![BlockIndex / 4], m![BlockIndex % 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_concat::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                .vector_final()
                .commit_trim::<m![BlockIndex % 8]>()
                .commit();
        let tab_neg_vrf: VrfTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![BlockIndex / 8, BlockIndex % 8],
        > = device
            .sub
            .begin(tab_neg_lo.view())
            .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
            .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
            .to_vrf();
        let flag_dm: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> = device
            .main
            .begin(tab_hi.view())
            .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
            .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &tab_neg_vrf)
            .vector_narrow_split::<m![BlockIndex / 4], m![BlockIndex % 4]>()
            .vector_intra_slice_reduce::<BlockIndex, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpI32::Min, 1)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mut flag: Value<Chips> = HbmTensor::new();
        flag_dm
            .view()
            .to_hbm_view(&mut device.tdma, flag.view_mut());

        let mut len0: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![Rows]> =
            DmTensor::new();
        self.lengths
            .view()
            .tile::<m![Windows], 1, m![Windows = 1 # Windows, Rows]>(at)
            .to_dm_view(&mut device.tdma, len0.view_mut());
        let len_hi: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> = device
            .main
            .begin(len0.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Rows / 4], m![Rows % 4]>()
            .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mut max_len: Value<Chips> = HbmTensor::new();
        len_hi
            .view()
            .to_hbm_view(&mut device.tdma, max_len.view_mut());
        Some((flag, max_len))
    }

    fn load_shared_window(
        &self,
        device: &mut Device,
        at: usize,
        length: &Value<Chips>,
    ) -> SharedChunk<Rows, KvHeads, Head, N, Chips> {
        use crate::tensor::mapping::BroadcastClusters;
        let mut entries: HbmTensor<i32, Chips, m![BlockIndex]> = HbmTensor::new();
        self.table
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(0)
            .to_hbm_view(&mut device.tdma, entries.view_mut());
        let raw: SharedSingleDm<KvHeads, Head, Chips, D> = self
            .blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(&entries)
            .prefix::<m![BlockIndex], _>(length, 0)
            .overfetch()
            .to_dm(&mut device.tdma);
        let single: SharedSingleDm<KvHeads, Head, Chips, bf16> =
            shard::KvScalar::decode_shared_single::<KvHeads, Head, Chips>(device, raw);
        let in_hbm: HbmTensor<bf16, Chips, m![KeyValue, KvHeads, BlockIndex, Block, Head]> =
            single.to_hbm(&mut device.tdma);
        let broadcast: DmTensor<
            bf16,
            Chips,
            m![2],
            m![
                ({ Symbol<MaxPack<KvHeads>> }),
                KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                4,
                BlockIndex / 4
            ],
            m![KeyValue, BlockIndex % 4, Block, Head],
        > = in_hbm.to_dm(&mut device.tdma);
        // SAFETY: broadcast factors match `Cluster`, `PackedSlices`, and 4 blocks == 64 slots.
        unsafe { broadcast.reshape() }
    }

    fn load_shared_tile_window(
        &self,
        device: &mut Device,
        at: usize,
        length: &Value<Chips>,
    ) -> SharedTileChunk<Rows, KvHeads, Head, Chips> {
        use crate::tensor::mapping::BroadcastClusters;
        let mut entries: HbmTensor<i32, Chips, m![BlockIndex]> = HbmTensor::new();
        self.table
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(0)
            .to_hbm_view(&mut device.tdma, entries.view_mut());
        let raw: SharedSingleDm<KvHeads, Head, Chips, D> = self
            .blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(&entries)
            .prefix::<m![BlockIndex], _>(length, 0)
            .overfetch()
            .to_dm(&mut device.tdma);
        let single: SharedSingleDm<KvHeads, Head, Chips, bf16> =
            shard::KvScalar::decode_shared_single::<KvHeads, Head, Chips>(device, raw);
        let in_hbm: HbmTensor<bf16, Chips, m![KeyValue, KvHeads, BlockIndex, Block, Head]> =
            single.to_hbm(&mut device.tdma);
        let broadcast: DmTensor<
            bf16,
            Chips,
            m![2],
            m![KvHeads # 8, 4, BlockIndex / 4],
            m![KeyValue, BlockIndex % 4, Block, Head],
        > = in_hbm.to_dm(&mut device.tdma);
        // SAFETY: broadcast factors match `Cluster`, `CacheSlices`, and 4 blocks == 64 slots.
        unsafe { broadcast.reshape() }
    }

    fn shared_window_from(&self, device: &mut Device, at: usize) -> Option<Value<Chips>> {
        if const {
            !(Rows::SIZE.is_multiple_of(8)
                && <Pack<Rows, KvHeads, N> as AxisName>::SIZE
                    == <MaxPack<KvHeads> as AxisName>::SIZE
                && PackedTileCount::<Rows, KvHeads, N>::SIZE >= 2
                && PackedTileSpan::<Rows, KvHeads, N>::SIZE.is_multiple_of(8))
        } {
            return None;
        }
        let tile_diff = self.window_tile_diff::<N>(device, at);
        Some(Self::suffix_start_from_diff::<N>(device, &tile_diff))
    }

    fn shared_prefix_plan(
        &self,
        device: &mut Device,
        rest: usize,
    ) -> Option<(Value<Chips>, Value<Chips>)> {
        use crate::tensor::mapping::{BroadcastClusters, BroadcastSlices};
        type Tc<Rows, KvHeads, const N: usize> = Symbol<PackedTileCount<Rows, KvHeads, N>>;
        if const {
            !(Rows::SIZE.is_multiple_of(8)
                && <Pack<Rows, KvHeads, N> as AxisName>::SIZE
                    == <MaxPack<KvHeads> as AxisName>::SIZE
                && PackedTileCount::<Rows, KvHeads, N>::SIZE >= 2
                && PackedTileSpan::<Rows, KvHeads, N>::SIZE.is_multiple_of(8))
        } {
            return None;
        }
        if const {
            Windows::SIZE >= 2
                && Windows::SIZE <= 64
                && Windows::SIZE.is_power_of_two()
                && PackedTileSpan::<Rows, KvHeads, N>::SIZE >= 8
                && PlanRowSl::<Rows, KvHeads, Windows, N>::SIZE >= 2
                && PlanRowSl::<Rows, KvHeads, Windows, N>::SIZE.is_power_of_two()
                && PackedTileSpan::<Rows, KvHeads, N>::SIZE
                    .is_multiple_of(PlanRowSl::<Rows, KvHeads, Windows, N>::SIZE)
                && 256usize
                    .is_multiple_of(Windows::SIZE * PlanRowSl::<Rows, KvHeads, Windows, N>::SIZE)
        } {
            type PadSl<Rows, KvHeads, Windows, const N: usize> =
                Symbol<PlanPadSl<Rows, KvHeads, Windows, N>>;
            type RowSl<Rows, KvHeads, Windows, const N: usize> =
                Symbol<PlanRowSl<Rows, KvHeads, Windows, N>>;
            type LocR<Rows, KvHeads, Windows, const N: usize> =
                Symbol<PlanLocalRows<Rows, KvHeads, Windows, N>>;
            type PlanSl<Rows, KvHeads, Windows, const N: usize> = m![
                1 # ({ PadSl<Rows, KvHeads, Windows, N> }),
                Windows,
                { RowSl<Rows, KvHeads, Windows, N> }
            ];
            type PlanMerged<Rows, KvHeads, Windows, const N: usize> = m![
                1 # ({ PadSl<Rows, KvHeads, Windows, N> }),
                Windows,
                1 # ({ RowSl<Rows, KvHeads, Windows, N> })
            ];
            let mut ref_dm: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                PlanMerged<Rows, KvHeads, Windows, N>,
                m![BlockIndex],
            > = DmTensor::new();
            self.table
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(Rows::SIZE - 1)
                .to_dm_view(&mut device.tdma, ref_dm.view_mut());
            let ref_vrf: VrfTensor<
                i32,
                Chips,
                BroadcastClusters,
                PlanMerged<Rows, KvHeads, Windows, N>,
                m![BlockIndex / 8, BlockIndex % 8],
            > = device
                .sub
                .begin(ref_dm.view())
                .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
                .to_vrf();
            let mut tab_all: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                PlanSl<Rows, KvHeads, Windows, N>,
                m![{ Tc<Rows, KvHeads, N> }, { LocR<Rows, KvHeads, Windows, N> }, BlockIndex],
            > = DmTensor::new();
            // SAFETY: `Rows == Tc * RowSl * LocR` in contiguous row order.
            unsafe {
                self.table.view().reshape::<Chips, m![
                    { Tc<Rows, KvHeads, N> },
                    { RowSl<Rows, KvHeads, Windows, N> },
                    { LocR<Rows, KvHeads, Windows, N> },
                    Windows,
                    BlockIndex
                ]>()
            }
            .to_dm_view(&mut device.tdma, tab_all.view_mut());
            let tile_hi: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                PlanMerged<Rows, KvHeads, Windows, N>,
                m![{ Tc<Rows, KvHeads, N> }, BlockIndex],
            > = device
                .main
                .begin(tab_all.view())
                .fetch::<
                    m![
                        { Tc<Rows, KvHeads, N> },
                        { LocR<Rows, KvHeads, Windows, N> },
                        BlockIndex / 8
                    ],
                    m![BlockIndex % 8],
                >()
                .collect::<
                    m![
                        { Tc<Rows, KvHeads, N> },
                        { LocR<Rows, KvHeads, Windows, N> },
                        BlockIndex / 8
                    ],
                    m![BlockIndex % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![
                        { Tc<Rows, KvHeads, N> },
                        { LocR<Rows, KvHeads, Windows, N> },
                        BlockIndex / 4
                    ],
                    m![BlockIndex % 4],
                >()
                .vector_intra_slice_reduce::<
                    PlanLocalRows<Rows, KvHeads, Windows, N>,
                    m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 4],
                    m![BlockIndex % 4],
                >(IntraSliceReduceOpI32::Max)
                .vector_widen_concat::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![
                    BlockIndex % 8
                ]>()
                .vector_inter_slice_reduce::<
                    PlanMerged<Rows, KvHeads, Windows, N>,
                    m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8],
                >(InterSliceReduceOpI32::Max)
                .vector_final()
                .commit_trim::<m![BlockIndex % 8]>()
                .commit();
            let tile_neg_lo: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                PlanMerged<Rows, KvHeads, Windows, N>,
                m![{ Tc<Rows, KvHeads, N> }, BlockIndex],
            > = device
                .main
                .begin(tab_all.view())
                .fetch::<
                    m![
                        { Tc<Rows, KvHeads, N> },
                        { LocR<Rows, KvHeads, Windows, N> },
                        BlockIndex / 8
                    ],
                    m![BlockIndex % 8],
                >()
                .collect::<
                    m![
                        { Tc<Rows, KvHeads, N> },
                        { LocR<Rows, KvHeads, Windows, N> },
                        BlockIndex / 8
                    ],
                    m![BlockIndex % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::MulInt, -1)
                .vector_narrow_split::<
                    m![
                        { Tc<Rows, KvHeads, N> },
                        { LocR<Rows, KvHeads, Windows, N> },
                        BlockIndex / 4
                    ],
                    m![BlockIndex % 4],
                >()
                .vector_intra_slice_reduce::<
                    PlanLocalRows<Rows, KvHeads, Windows, N>,
                    m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 4],
                    m![BlockIndex % 4],
                >(IntraSliceReduceOpI32::Max)
                .vector_widen_concat::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![
                    BlockIndex % 8
                ]>()
                .vector_inter_slice_reduce::<
                    PlanMerged<Rows, KvHeads, Windows, N>,
                    m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8],
                >(InterSliceReduceOpI32::Max)
                .vector_final()
                .commit_trim::<m![BlockIndex % 8]>()
                .commit();
            drop(tab_all);
            let hi_diff: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                PlanMerged<Rows, KvHeads, Windows, N>,
                m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
            > = device
                .main
                .begin(tile_hi.view())
                .fetch::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![BlockIndex % 8]>()
                .collect::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![BlockIndex % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxp, &ref_vrf)
                .vector_narrow_split::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 4], m![
                    BlockIndex % 4
                ]>()
                .vector_intra_slice_reduce::<BlockIndex, m![{ Tc<Rows, KvHeads, N> }], m![1 # 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let lo_diff: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                PlanMerged<Rows, KvHeads, Windows, N>,
                m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
            > = device
                .main
                .begin(tile_neg_lo.view())
                .fetch::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![BlockIndex % 8]>()
                .collect::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![BlockIndex % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, &ref_vrf)
                .vector_narrow_split::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 4], m![
                    BlockIndex % 4
                ]>()
                .vector_intra_slice_reduce::<BlockIndex, m![{ Tc<Rows, KvHeads, N> }], m![1 # 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(tile_hi);
            drop(tile_neg_lo);
            drop(ref_vrf);
            drop(ref_dm);
            let lo_vrf: VrfTensor<
                i32,
                Chips,
                BroadcastClusters,
                PlanMerged<Rows, KvHeads, Windows, N>,
                m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
            > = device
                .sub
                .begin(lo_diff.view())
                .fetch::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                .collect::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                .to_vrf();
            let diff_win_dm: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                PlanMerged<Rows, KvHeads, Windows, N>,
                m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
            > = device
                .main
                .begin(hi_diff.view())
                .fetch::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                .collect::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpI32::Max, &lo_vrf)
                .vector_clip(ClipBinaryOpI32::Min, 1)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let zero_win_dm: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                PlanMerged<Rows, KvHeads, Windows, N>,
                m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
            > = device
                .main
                .begin(hi_diff.view())
                .fetch::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                .collect::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::MulInt, 0)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(hi_diff);
            drop(lo_diff);
            drop(lo_vrf);
            let mut diff_win_hbm: HbmTensor<
                i32,
                Chips,
                m![Windows, { Tc<Rows, KvHeads, N> }, 1 # 8],
            > = HbmTensor::new();
            diff_win_dm
                .view()
                .to_hbm_view(&mut device.tdma, diff_win_hbm.view_mut());
            let mut masked_hbm: HbmTensor<
                i32,
                Chips,
                m![Windows, { Tc<Rows, KvHeads, N> }, 1 # 8],
            > = HbmTensor::new();
            zero_win_dm
                .view()
                .to_hbm_view(&mut device.tdma, masked_hbm.view_mut());
            drop(diff_win_dm);
            drop(zero_win_dm);
            let total_w = rest + 1;
            let chunk_w = WinChunk8::<Windows>::SIZE;
            if const { WinBlk8::<Windows>::SIZE > 1 } {
                type Wb<Windows> = Symbol<WinBlk8<Windows>>;
                type Wc<Windows> = Symbol<WinChunk8<Windows>>;
                for blk in 0..total_w / chunk_w {
                    // SAFETY: `Windows == WinBlk8 * WinChunk8` in contiguous window order.
                    unsafe {
                        diff_win_hbm.view().reshape::<Chips, m![
                            { Wb<Windows> },
                            { Wc<Windows> },
                            { Tc<Rows, KvHeads, N> },
                            1 # 8
                        ]>()
                    }
                    .tile::<m![{ Wb<Windows> }], 1, m![
                        { Wb<Windows> } = 1 # ({ Wb<Windows> }),
                        { Wc<Windows> },
                        { Tc<Rows, KvHeads, N> },
                        1 # 8
                    ]>(blk)
                    .to_hbm_view(
                        &mut device.tdma,
                        unsafe {
                            masked_hbm.view_mut().reshape::<Chips, m![
                                { Wb<Windows> },
                                { Wc<Windows> },
                                { Tc<Rows, KvHeads, N> },
                                1 # 8
                            ]>()
                        }
                        .tile::<m![{ Wb<Windows> }], 1, m![
                            { Wb<Windows> } = 1 #{!} ({ Wb<Windows> }),
                            { Wc<Windows> },
                            { Tc<Rows, KvHeads, N> },
                            1 # 8
                        ]>(blk),
                    );
                }
                let base = (total_w / chunk_w) * chunk_w;
                for r in 0..total_w % chunk_w {
                    let w = base + r;
                    diff_win_hbm
                        .view()
                        .tile::<m![Windows], 1, m![
                            Windows = 1 # Windows,
                            { Tc<Rows, KvHeads, N> },
                            1 # 8
                        ]>(w)
                        .to_hbm_view(
                            &mut device.tdma,
                            masked_hbm.view_mut().tile::<m![Windows], 1, m![
                                Windows = 1 #{!} Windows,
                                { Tc<Rows, KvHeads, N> },
                                1 # 8
                            ]>(w),
                        );
                }
            } else {
                for w in 0..total_w {
                    diff_win_hbm
                        .view()
                        .tile::<m![Windows], 1, m![
                            Windows = 1 # Windows,
                            { Tc<Rows, KvHeads, N> },
                            1 # 8
                        ]>(w)
                        .to_hbm_view(
                            &mut device.tdma,
                            masked_hbm.view_mut().tile::<m![Windows], 1, m![
                                Windows = 1 #{!} Windows,
                                { Tc<Rows, KvHeads, N> },
                                1 # 8
                            ]>(w),
                        );
                }
            }
            let mut masked_dm: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![Windows, { Tc<Rows, KvHeads, N> }, 1 # 8],
            > = DmTensor::new();
            masked_hbm
                .view()
                .to_dm_view(&mut device.tdma, masked_dm.view_mut());
            let final_comb: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
            > = device
                .main
                .begin(masked_dm.view())
                .fetch::<m![{ Tc<Rows, KvHeads, N> }, Windows], m![1 # 8]>()
                .collect::<m![{ Tc<Rows, KvHeads, N> }, Windows], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_intra_slice_reduce::<Windows, m![{ Tc<Rows, KvHeads, N> }], m![1 # 4]>(
                    IntraSliceReduceOpI32::Max,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(masked_dm);
            let zero_dm: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .main
                    .begin(
                        final_comb
                            .view()
                            .tile::<m![{ Tc<Rows, KvHeads, N> }], 1, m![
                                { Tc<Rows, KvHeads, N> } = 1 # ({ Tc<Rows, KvHeads, N> }),
                                1 # 8
                            ]>(0),
                    )
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::MulInt, 0)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            let from_val = Self::suffix_start_from_diff::<N>(device, &final_comb);
            let shared_from_u =
                from_val.extent::<m![{ Symbol<ActiveTileBound<Rows, KvHeads, N>> }]>();
            let tiles = PackedTileCount::<Rows, KvHeads, N>::SIZE;
            let mut shared_from: Value<Chips> = HbmTensor::new();
            let mut shared_rest: Value<Chips> = HbmTensor::new();
            from_val
                .view()
                .to_hbm_view(&mut device.tdma, shared_from.view_mut());
            if shared_from_u == 0 || shared_from_u + 2 > tiles {
                zero_dm
                    .view()
                    .to_hbm_view(&mut device.tdma, shared_rest.view_mut());
            } else {
                let mut win_idx_hbm: HbmTensor<i32, Chips, m![1 # 8]> = HbmTensor::new();
                zero_dm
                    .view()
                    .to_hbm_view(&mut device.tdma, win_idx_hbm.view_mut());
                let mut last_active_hbm: HbmTensor<i32, Chips, m![1 # 8]> = HbmTensor::new();
                zero_dm
                    .view()
                    .to_hbm_view(&mut device.tdma, last_active_hbm.view_mut());
                for step in 0..rest {
                    let at = step + 1;
                    let mut cur_idx: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = DmTensor::new();
                    win_idx_hbm
                        .view()
                        .to_dm_view(&mut device.tdma, cur_idx.view_mut());
                    let next_idx: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .main
                        .begin(cur_idx.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::AddFxp, 1)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    next_idx
                        .view()
                        .to_hbm_view(&mut device.tdma, win_idx_hbm.view_mut());
                    let max_len_hbm = self.suffix_max_length_hbm::<N>(device, at, shared_from_u);
                    let mut max_len: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = DmTensor::new();
                    max_len_hbm
                        .view()
                        .to_dm_view(&mut device.tdma, max_len.view_mut());
                    let has_tok_vrf: VrfTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .main
                        .begin(max_len.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_clip(ClipBinaryOpI32::Max, 0)
                        .vector_clip(ClipBinaryOpI32::Min, 1)
                        .vector_final()
                        .to_vrf(&mut device.sub);
                    let cand_vrf: VrfTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .main
                        .begin(next_idx.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::MulInt, &has_tok_vrf)
                        .vector_final()
                        .to_vrf(&mut device.sub);
                    let mut cur_active: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = DmTensor::new();
                    last_active_hbm
                        .view()
                        .to_dm_view(&mut device.tdma, cur_active.view_mut());
                    let next_active: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .main
                        .begin(cur_active.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_clip(ClipBinaryOpI32::Max, &cand_vrf)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    next_active
                        .view()
                        .to_hbm_view(&mut device.tdma, last_active_hbm.view_mut());
                }
                let mut final_active: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![1 # 8],
                > = DmTensor::new();
                last_active_hbm
                    .view()
                    .to_dm_view(&mut device.tdma, final_active.view_mut());
                final_active
                    .view()
                    .to_hbm_view(&mut device.tdma, shared_rest.view_mut());
            }
            return Some((shared_from, shared_rest));
        }
        let combined_init = self.window_tile_diff::<N>(device, 0);
        let w0_from_val = Self::suffix_start_from_diff::<N>(device, &combined_init);
        let w0_from = w0_from_val.extent::<m![{ Symbol<ActiveTileBound<Rows, KvHeads, N>> }]>();
        let tiles = PackedTileCount::<Rows, KvHeads, N>::SIZE;
        let zero_dm: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> = device
            .main
            .begin(
                combined_init
                    .view()
                    .tile::<m![{ Tc<Rows, KvHeads, N> }], 1, m![
                        { Tc<Rows, KvHeads, N> } = 1 # ({ Tc<Rows, KvHeads, N> }),
                        1 # 8
                    ]>(0),
            )
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::MulInt, 0)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mut shared_from: Value<Chips> = HbmTensor::new();
        let mut shared_rest: Value<Chips> = HbmTensor::new();
        if w0_from + 2 > tiles {
            w0_from_val
                .view()
                .to_hbm_view(&mut device.tdma, shared_from.view_mut());
            zero_dm
                .view()
                .to_hbm_view(&mut device.tdma, shared_rest.view_mut());
        } else {
            let mut combined_hbm: HbmTensor<i32, Chips, m![{ Tc<Rows, KvHeads, N> }, 1 # 8]> =
                HbmTensor::new();
            combined_init
                .view()
                .to_hbm_view(&mut device.tdma, combined_hbm.view_mut());
            let mut win_idx_hbm: HbmTensor<i32, Chips, m![1 # 8]> = HbmTensor::new();
            zero_dm
                .view()
                .to_hbm_view(&mut device.tdma, win_idx_hbm.view_mut());
            let mut last_active_hbm: HbmTensor<i32, Chips, m![1 # 8]> = HbmTensor::new();
            zero_dm
                .view()
                .to_hbm_view(&mut device.tdma, last_active_hbm.view_mut());
            for step in 0..rest {
                let at = step + 1;
                let mut cur_comb: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
                > = DmTensor::new();
                combined_hbm
                    .view()
                    .to_dm_view(&mut device.tdma, cur_comb.view_mut());
                let diff_w = self.window_tile_diff::<N>(device, at);
                let diff_vrf: VrfTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
                > = device
                    .sub
                    .begin(diff_w.view())
                    .fetch::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                    .collect::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                    .to_vrf();
                let merged_diff: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
                > = device
                    .main
                    .begin(cur_comb.view())
                    .fetch::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                    .collect::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpI32::Max, &diff_vrf)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                merged_diff
                    .view()
                    .to_hbm_view(&mut device.tdma, combined_hbm.view_mut());

                if w0_from > 0 {
                    let mut cur_idx: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = DmTensor::new();
                    win_idx_hbm
                        .view()
                        .to_dm_view(&mut device.tdma, cur_idx.view_mut());
                    let next_idx: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .main
                        .begin(cur_idx.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::AddFxp, 1)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    next_idx
                        .view()
                        .to_hbm_view(&mut device.tdma, win_idx_hbm.view_mut());

                    let max_len_hbm = self.suffix_max_length_hbm::<N>(device, at, w0_from);
                    let mut max_len: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = DmTensor::new();
                    max_len_hbm
                        .view()
                        .to_dm_view(&mut device.tdma, max_len.view_mut());
                    let has_tok_vrf: VrfTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .main
                        .begin(max_len.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_clip(ClipBinaryOpI32::Max, 0)
                        .vector_clip(ClipBinaryOpI32::Min, 1)
                        .vector_final()
                        .to_vrf(&mut device.sub);
                    let cand_vrf: VrfTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .main
                        .begin(next_idx.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp(FxpBinaryOp::MulInt, &has_tok_vrf)
                        .vector_final()
                        .to_vrf(&mut device.sub);
                    let mut cur_active: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = DmTensor::new();
                    last_active_hbm
                        .view()
                        .to_dm_view(&mut device.tdma, cur_active.view_mut());
                    let next_active: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .main
                        .begin(cur_active.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_clip(ClipBinaryOpI32::Max, &cand_vrf)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    next_active
                        .view()
                        .to_hbm_view(&mut device.tdma, last_active_hbm.view_mut());
                }
            }
            let mut final_comb: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
            > = DmTensor::new();
            combined_hbm
                .view()
                .to_dm_view(&mut device.tdma, final_comb.view_mut());
            let from_val = Self::suffix_start_from_diff::<N>(device, &final_comb);
            from_val
                .view()
                .to_hbm_view(&mut device.tdma, shared_from.view_mut());
            if w0_from > 0 {
                let mut final_active: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![1 # 8],
                > = DmTensor::new();
                last_active_hbm
                    .view()
                    .to_dm_view(&mut device.tdma, final_active.view_mut());
                final_active
                    .view()
                    .to_hbm_view(&mut device.tdma, shared_rest.view_mut());
            } else {
                zero_dm
                    .view()
                    .to_hbm_view(&mut device.tdma, shared_rest.view_mut());
            }
        }
        Some((shared_from, shared_rest))
    }

    fn shared_window_length(
        &self,
        device: &mut Device,
        at: usize,
        start_tile: usize,
    ) -> HbmTensor<i32, Chips, m![1]> {
        use crate::tensor::mapping::BroadcastClusters;
        let max_len_hbm = self.suffix_max_length_hbm::<N>(device, at, start_tile);
        let mut max_len_dm: DmTensor<
            i32,
            Chips,
            BroadcastClusters,
            crate::tensor::mapping::BroadcastSlices,
            m![1 # 8],
        > = DmTensor::new();
        max_len_hbm
            .view()
            .to_dm_view(&mut device.tdma, max_len_dm.view_mut());
        let clamped_len: DmTensor<
            i32,
            Chips,
            BroadcastClusters,
            crate::tensor::mapping::BroadcastSlices,
            m![1 # 8],
        > = device
            .main
            .begin(max_len_dm.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpI32::Max, 1)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mut length: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
        clamped_len
            .view()
            .to_hbm_view(&mut device.tdma, length.view_mut());
        length
    }

    fn shared_window_lengths(
        &self,
        device: &mut Device,
        count: usize,
        start_tile: usize,
    ) -> Self::SharedLengths {
        let mut lengths: HbmTensor<i32, Chips, m![Windows, 1 # 8]> = HbmTensor::new();
        if const {
            Rows::SIZE >= 8
                && Rows::SIZE.is_multiple_of(8)
                && Rows::SIZE / 8 <= 256
                && Windows::SIZE * 32 <= 65_536
        } {
            if start_tile == 0 {
                use crate::tensor::mapping::{BroadcastClusters, BroadcastSlices};
                let mut all_len: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    m![Rows / 8 # 256],
                    m![Windows, Rows % 8],
                > = DmTensor::new();
                self.lengths
                    .view()
                    .to_dm_view(&mut device.tdma, all_len.view_mut());
                let clamped: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    BroadcastSlices,
                    m![Windows, 1 # 8],
                > = device
                    .main
                    .begin(all_len.view())
                    .fetch::<m![Windows], m![Rows % 8]>()
                    .collect::<m![Windows], m![Rows % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Windows, Rows % 8 / 4], m![Rows % 4]>()
                    .vector_intra_slice_reduce::<Rows, m![Windows], m![1 # 4]>(
                        IntraSliceReduceOpI32::Max,
                    )
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_clip(ClipBinaryOpI32::Max, 1)
                    .vector_inter_slice_reduce::<BroadcastSlices, m![Windows]>(
                        InterSliceReduceOpI32::Max,
                    )
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
                clamped
                    .view()
                    .to_hbm_view(&mut device.tdma, lengths.view_mut());
            } else {
                for w in 0..count {
                    let len_w =
                        <Self as PackedSource<Rows, KvHeads, Head, Chips, N>>::shared_window_length(
                            self, device, w, start_tile,
                        );
                    len_w.view().to_hbm_view(
                        &mut device.tdma,
                        lengths
                            .view_mut()
                            .tile::<m![Windows], 1, m![Windows = 1 #{!} Windows, 1 # 8]>(w),
                    );
                }
            }
        } else {
            for w in 0..count {
                let len_w =
                    <Self as PackedSource<Rows, KvHeads, Head, Chips, N>>::shared_window_length(
                        self, device, w, start_tile,
                    );
                len_w.view().to_hbm_view(
                    &mut device.tdma,
                    lengths
                        .view_mut()
                        .tile::<m![Windows], 1, m![Windows = 1 #{!} Windows, 1 # 8]>(w),
                );
            }
        }
        lengths
    }

    fn load_shared_suffix_window_at(
        &self,
        device: &mut Device,
        at: usize,
        lengths: &Self::SharedLengths,
    ) -> SharedChunk<Rows, KvHeads, Head, N, Chips, Self::Scalar> {
        let mut length: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
        lengths
            .view()
            .tile::<m![Windows], 1, m![Windows = 1 # Windows, 1 # 8]>(at)
            .to_hbm_view(&mut device.tdma, length.view_mut());
        <Self as PackedSource<Rows, KvHeads, Head, Chips, N>>::load_shared_suffix_window(
            self, device, at, &length,
        )
    }

    fn load_shared_suffix_window(
        &self,
        device: &mut Device,
        at: usize,
        length: &HbmTensor<i32, Chips, m![1]>,
    ) -> SharedChunk<Rows, KvHeads, Head, N, Chips, Self::Scalar> {
        // SAFETY: row `Rows - 1`'s `BlockIndex` entries for window `at` are contiguous in HBM.
        let entries: HbmTensor<i32, Chips, m![BlockIndex]> = unsafe {
            self.table
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(Rows::SIZE - 1)
                .tile::<m![Windows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(at)
                .alias()
        };
        if const { MaxPack::<KvHeads>::SIZE == 4 } {
            self.gather_shared_broadcast::<N, m![4], m![2]>(device, &entries, length)
        } else if const { MaxPack::<KvHeads>::SIZE == 2 } {
            self.gather_shared_broadcast::<N, m![2], m![4]>(device, &entries, length)
        } else if const { MaxPack::<KvHeads>::SIZE == 8 } {
            self.gather_shared_broadcast::<N, m![8], m![1]>(device, &entries, length)
        } else {
            self.gather_shared_broadcast::<N, m![1], m![8]>(device, &entries, length)
        }
    }

    fn load_shared_single_at(
        &self,
        device: &mut Device,
        at: usize,
        lengths: &Self::SharedLengths,
    ) -> SharedSingleKv<Rows, KvHeads, Head, Chips, bf16> {
        let mut length: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
        lengths
            .view()
            .tile::<m![Windows], 1, m![Windows = 1 # Windows, 1 # 8]>(at)
            .to_hbm_view(&mut device.tdma, length.view_mut());
        // SAFETY: row `Rows - 1`'s `BlockIndex` entries for window `at` are contiguous in HBM.
        let entries: HbmTensor<i32, Chips, m![BlockIndex]> = unsafe {
            self.table
                .view()
                .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows, BlockIndex]>(Rows::SIZE - 1)
                .tile::<m![Windows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(at)
                .alias()
        };
        if const { MaxPack::<KvHeads>::SIZE == 4 } {
            self.gather_shared_quad::<m![4], m![2]>(device, &entries, &length)
        } else if const { MaxPack::<KvHeads>::SIZE == 2 } {
            self.gather_shared_quad::<m![2], m![4]>(device, &entries, &length)
        } else if const { MaxPack::<KvHeads>::SIZE == 8 } {
            self.gather_shared_quad::<m![8], m![1]>(device, &entries, &length)
        } else {
            self.gather_shared_quad::<m![1], m![8]>(device, &entries, &length)
        }
    }
}

impl<
    Rows: AxisName,
    KvHeads: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Chips: M,
    D: shard::KvScalar,
> Paged<'_, Rows, KvHeads, Head, Windows, Chips, D>
{
    fn gather_shared_quad<Pack: M, Heads: M + Count>(
        &self,
        device: &mut Device,
        entries: &HbmTensor<i32, Chips, m![BlockIndex]>,
        length: &HbmTensor<i32, Chips, m![1]>,
    ) -> SharedSingleKv<Rows, KvHeads, Head, Chips, bf16> {
        let raw: DmTensor<
            D,
            Chips,
            m![2],
            m![{ Pack }, KvHeads # ({ Heads }), BlockIndex / 4, 1 # 4],
            m![KeyValue, BlockIndex % 4, Block, Head],
        > = self
            .blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(entries)
            .prefix::<m![BlockIndex], _>(length, 0)
            .overfetch()
            .to_dm(&mut device.tdma);
        // SAFETY: `Cluster == m![2]`, `Pack == MaxPack`, and `4` blocks == `64` cache slots.
        let quad: SharedSingleKv<Rows, KvHeads, Head, Chips, D> = unsafe { raw.reshape() };
        shard::KvScalar::decode_single_kv(device, quad)
    }
    fn gather_shared_broadcast<const N: usize, Pack: M, Heads: M + Count>(
        &self,
        device: &mut Device,
        entries: &HbmTensor<i32, Chips, m![BlockIndex]>,
        length: &HbmTensor<i32, Chips, m![1]>,
    ) -> SharedChunk<Rows, KvHeads, Head, N, Chips, D> {
        let broadcast: DmTensor<
            D,
            Chips,
            m![2],
            m![{ Pack }, KvHeads # ({ Heads }), 4, BlockIndex / 4],
            m![KeyValue, BlockIndex % 4, Block, Head],
        > = self
            .blocks
            .tokens
            .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
            .by_byte_offsets(entries)
            .prefix::<m![BlockIndex], _>(length, 0)
            .overfetch()
            .to_dm(&mut device.tdma);
        // SAFETY: broadcast factors match `Cluster`, `PackedSlices`, and 4 blocks == 64 slots.
        unsafe { broadcast.reshape() }
    }

    fn window_tile_diff<const N: usize>(
        &self,
        device: &mut Device,
        at: usize,
    ) -> DmTensor<
        i32,
        Chips,
        crate::tensor::mapping::BroadcastClusters,
        crate::tensor::mapping::BroadcastSlices,
        m![{ Symbol<PackedTileCount<Rows, KvHeads, N>> }, 1 # 8],
    > {
        use crate::tensor::mapping::{BroadcastClusters, BroadcastSlices};
        type Tc<Rows, KvHeads, const N: usize> = Symbol<PackedTileCount<Rows, KvHeads, N>>;
        type Ts<Rows, KvHeads, const N: usize> = Symbol<PackedTileSpan<Rows, KvHeads, N>>;
        let mut ref_dm: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![BlockIndex]> =
            DmTensor::new();
        self.table
            .view()
            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, BlockIndex]>(at)
            .tile::<m![Rows], 1, m![Rows = 1 # Rows, Windows = 1 # Windows, BlockIndex]>(
                Rows::SIZE - 1,
            )
            .to_dm_view(&mut device.tdma, ref_dm.view_mut());
        let ref_vrf: VrfTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![BlockIndex / 8, BlockIndex % 8],
        > = device
            .sub
            .begin(ref_dm.view())
            .fetch::<m![BlockIndex / 8], m![BlockIndex % 8]>()
            .collect::<m![BlockIndex / 8], m![BlockIndex % 8]>()
            .to_vrf();
        let (tile_hi, tile_neg_lo): (
            DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![{ Tc<Rows, KvHeads, N> }, BlockIndex],
            >,
            DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![{ Tc<Rows, KvHeads, N> }, BlockIndex],
            >,
        ) = if const {
            PackedTileSpan::<Rows, KvHeads, N>::SIZE >= 8
                && PackedTileSpan::<Rows, KvHeads, N>::SIZE.is_multiple_of(8)
                && PackedTileSpan::<Rows, KvHeads, N>::SIZE / 8 <= 256
        } {
            let mut tab_w: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                m![{ Ts<Rows, KvHeads, N> } / 8 # 256],
                m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } % 8, BlockIndex],
            > = DmTensor::new();
            // SAFETY: `Rows == PackedTileCount * PackedTileSpan` in contiguous row order.
            unsafe {
                self.table.view().reshape::<Chips, m![
                    { Tc<Rows, KvHeads, N> },
                    { Ts<Rows, KvHeads, N> } / 8,
                    { Ts<Rows, KvHeads, N> } % 8,
                    Windows,
                    BlockIndex
                ]>()
            }
            .tile::<m![Windows], 1, m![
                { Tc<Rows, KvHeads, N> },
                { Ts<Rows, KvHeads, N> } / 8,
                { Ts<Rows, KvHeads, N> } % 8,
                Windows = 1 # Windows,
                BlockIndex
            ]>(at)
            .to_dm_view(&mut device.tdma, tab_w.view_mut());
            let hi = device
                .main
                .begin(tab_w.view())
                .fetch::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } % 8, BlockIndex / 8],
                    m![BlockIndex % 8],
                >()
                .collect::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } % 8, BlockIndex / 8],
                    m![BlockIndex % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } % 8, BlockIndex / 4],
                    m![BlockIndex % 4],
                >()
                .vector_intra_slice_reduce::<
                    PackedTileSpan<Rows, KvHeads, N>,
                    m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 4],
                    m![BlockIndex % 4],
                >(IntraSliceReduceOpI32::Max)
                .vector_widen_concat::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![
                    BlockIndex % 8
                ]>()
                .vector_inter_slice_reduce::<
                    BroadcastSlices,
                    m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8],
                >(InterSliceReduceOpI32::Max)
                .vector_final()
                .commit_trim::<m![BlockIndex % 8]>()
                .commit();
            let neg_lo = device
                .main
                .begin(tab_w.view())
                .fetch::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } % 8, BlockIndex / 8],
                    m![BlockIndex % 8],
                >()
                .collect::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } % 8, BlockIndex / 8],
                    m![BlockIndex % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::MulInt, -1)
                .vector_narrow_split::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } % 8, BlockIndex / 4],
                    m![BlockIndex % 4],
                >()
                .vector_intra_slice_reduce::<
                    PackedTileSpan<Rows, KvHeads, N>,
                    m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 4],
                    m![BlockIndex % 4],
                >(IntraSliceReduceOpI32::Max)
                .vector_widen_concat::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![
                    BlockIndex % 8
                ]>()
                .vector_inter_slice_reduce::<
                    BroadcastSlices,
                    m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8],
                >(InterSliceReduceOpI32::Max)
                .vector_final()
                .commit_trim::<m![BlockIndex % 8]>()
                .commit();
            (hi, neg_lo)
        } else {
            let mut tab_w: DmTensor<
                i32,
                Chips,
                BroadcastClusters,
                BroadcastSlices,
                m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> }, BlockIndex],
            > = DmTensor::new();
            // SAFETY: `Rows == PackedTileCount * PackedTileSpan` in contiguous row order.
            unsafe {
                self.table.view().reshape::<Chips, m![
                    { Tc<Rows, KvHeads, N> },
                    { Ts<Rows, KvHeads, N> },
                    Windows,
                    BlockIndex
                ]>()
            }
            .tile::<m![Windows], 1, m![
                { Tc<Rows, KvHeads, N> },
                { Ts<Rows, KvHeads, N> },
                Windows = 1 # Windows,
                BlockIndex
            ]>(at)
            .to_dm_view(&mut device.tdma, tab_w.view_mut());
            let hi = device
                .main
                .begin(tab_w.view())
                .fetch::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> }, BlockIndex / 8],
                    m![BlockIndex % 8],
                >()
                .collect::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> }, BlockIndex / 8],
                    m![BlockIndex % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> }, BlockIndex / 4],
                    m![BlockIndex % 4],
                >()
                .vector_intra_slice_reduce::<
                    PackedTileSpan<Rows, KvHeads, N>,
                    m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 4],
                    m![BlockIndex % 4],
                >(IntraSliceReduceOpI32::Max)
                .vector_widen_concat::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![
                    BlockIndex % 8
                ]>()
                .vector_final()
                .commit_trim::<m![BlockIndex % 8]>()
                .commit();
            let neg_lo = device
                .main
                .begin(tab_w.view())
                .fetch::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> }, BlockIndex / 8],
                    m![BlockIndex % 8],
                >()
                .collect::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> }, BlockIndex / 8],
                    m![BlockIndex % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::MulInt, -1)
                .vector_narrow_split::<
                    m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> }, BlockIndex / 4],
                    m![BlockIndex % 4],
                >()
                .vector_intra_slice_reduce::<
                    PackedTileSpan<Rows, KvHeads, N>,
                    m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 4],
                    m![BlockIndex % 4],
                >(IntraSliceReduceOpI32::Max)
                .vector_widen_concat::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![
                    BlockIndex % 8
                ]>()
                .vector_final()
                .commit_trim::<m![BlockIndex % 8]>()
                .commit();
            (hi, neg_lo)
        };
        let hi_diff: DmTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
        > = device
            .main
            .begin(tile_hi.view())
            .fetch::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![BlockIndex % 8]>()
            .collect::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![BlockIndex % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, &ref_vrf)
            .vector_narrow_split::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 4], m![BlockIndex % 4]>()
            .vector_intra_slice_reduce::<
                BlockIndex,
                m![{ Tc<Rows, KvHeads, N> }],
                m![1 # 4],
            >(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let lo_diff: DmTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
        > = device
            .main
            .begin(tile_neg_lo.view())
            .fetch::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![BlockIndex % 8]>()
            .collect::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 8], m![BlockIndex % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &ref_vrf)
            .vector_narrow_split::<m![{ Tc<Rows, KvHeads, N> }, BlockIndex / 4], m![BlockIndex % 4]>()
            .vector_intra_slice_reduce::<
                BlockIndex,
                m![{ Tc<Rows, KvHeads, N> }],
                m![1 # 4],
            >(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let lo_vrf: VrfTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
        > = device
            .sub
            .begin(lo_diff.view())
            .fetch::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
            .collect::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(hi_diff.view())
            .fetch::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
            .collect::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpI32::Max, &lo_vrf)
            .vector_clip(ClipBinaryOpI32::Min, 1)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    }

    fn suffix_start_from_diff<const N: usize>(
        device: &mut Device,
        tile_diff: &DmTensor<
            i32,
            Chips,
            crate::tensor::mapping::BroadcastClusters,
            crate::tensor::mapping::BroadcastSlices,
            m![{ Symbol<PackedTileCount<Rows, KvHeads, N>> }, 1 # 8],
        >,
    ) -> Value<Chips> {
        use crate::tensor::mapping::{BroadcastClusters, BroadcastSlices};
        type Tc<Rows, KvHeads, const N: usize> = Symbol<PackedTileCount<Rows, KvHeads, N>>;
        let mut diff_hbm: HbmTensor<i32, Chips, m![{ Tc<Rows, KvHeads, N> }, 1 # 8]> =
            HbmTensor::new();
        tile_diff
            .view()
            .to_hbm_view(&mut device.tdma, diff_hbm.view_mut());
        let zero_dm: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> = device
            .main
            .begin(tile_diff.view().tile::<m![{ Tc<Rows, KvHeads, N> }], 1, m![
                { Tc<Rows, KvHeads, N> } = 1 # ({ Tc<Rows, KvHeads, N> }),
                1 # 8
            ]>(0))
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::MulInt, 0)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let mut idx_hbm: HbmTensor<i32, Chips, m![1 # 8]> = HbmTensor::new();
        zero_dm
            .view()
            .to_hbm_view(&mut device.tdma, idx_hbm.view_mut());
        let mut max_hbm: HbmTensor<i32, Chips, m![1 # 8]> = HbmTensor::new();
        zero_dm
            .view()
            .to_hbm_view(&mut device.tdma, max_hbm.view_mut());
        let tc = PackedTileCount::<Rows, KvHeads, N>::SIZE;
        for t in 0..tc {
            let mut cur_idx: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                DmTensor::new();
            idx_hbm
                .view()
                .to_dm_view(&mut device.tdma, cur_idx.view_mut());
            let next_idx: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .main
                    .begin(cur_idx.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::AddFxp, 1)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            next_idx
                .view()
                .to_hbm_view(&mut device.tdma, idx_hbm.view_mut());
            let idx_vrf: VrfTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .sub
                    .begin(next_idx.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
            let mut cur_diff: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                DmTensor::new();
            diff_hbm
                .view()
                .tile::<m![{ Tc<Rows, KvHeads, N> }], 1, m![
                    { Tc<Rows, KvHeads, N> } = 1 # ({ Tc<Rows, KvHeads, N> }),
                    1 # 8
                ]>(t)
                .to_dm_view(&mut device.tdma, cur_diff.view_mut());
            let cand_vrf: VrfTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .main
                    .begin(cur_diff.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::MulInt, &idx_vrf)
                    .vector_final()
                    .to_vrf(&mut device.sub);
            let mut cur_max: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                DmTensor::new();
            max_hbm
                .view()
                .to_dm_view(&mut device.tdma, cur_max.view_mut());
            let next_max: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .main
                    .begin(cur_max.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_clip(ClipBinaryOpI32::Max, &cand_vrf)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            next_max
                .view()
                .to_hbm_view(&mut device.tdma, max_hbm.view_mut());
        }
        let mut final_max: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
            DmTensor::new();
        max_hbm
            .view()
            .to_dm_view(&mut device.tdma, final_max.view_mut());
        let mut out: Value<Chips> = HbmTensor::new();
        final_max
            .view()
            .to_hbm_view(&mut device.tdma, out.view_mut());
        out
    }

    fn suffix_max_length_hbm<const N: usize>(
        &self,
        device: &mut Device,
        at: usize,
        start_tile: usize,
    ) -> HbmTensor<i32, Chips, m![1 # 8]> {
        use crate::tensor::mapping::{BroadcastClusters, BroadcastSlices};
        type Tc<Rows, KvHeads, const N: usize> = Symbol<PackedTileCount<Rows, KvHeads, N>>;
        type Ts<Rows, KvHeads, const N: usize> = Symbol<PackedTileSpan<Rows, KvHeads, N>>;
        let mut len_w: DmTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> }],
        > = DmTensor::new();
        // SAFETY: `Rows == PackedTileCount * PackedTileSpan` in contiguous row order.
        unsafe {
            self.lengths.view().reshape::<Chips, m![
                Windows,
                { Tc<Rows, KvHeads, N> },
                { Ts<Rows, KvHeads, N> }
            ]>()
        }
        .tile::<m![Windows], 1, m![
            Windows = 1 # Windows,
            { Tc<Rows, KvHeads, N> },
            { Ts<Rows, KvHeads, N> }
        ]>(at)
        .to_dm_view(&mut device.tdma, len_w.view_mut());
        let tile_len: DmTensor<
            i32,
            Chips,
            BroadcastClusters,
            BroadcastSlices,
            m![{ Tc<Rows, KvHeads, N> }, 1 # 8],
        > = device
            .main
            .begin(len_w.view())
            .fetch::<
                m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } / 8],
                m![{ Ts<Rows, KvHeads, N> } % 8],
            >()
            .collect::<
                m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } / 8],
                m![{ Ts<Rows, KvHeads, N> } % 8],
            >()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Tc<Rows, KvHeads, N> }, { Ts<Rows, KvHeads, N> } / 4],
                m![{ Ts<Rows, KvHeads, N> } % 4],
            >()
            .vector_intra_slice_reduce::<
                PackedTileSpan<Rows, KvHeads, N>,
                m![{ Tc<Rows, KvHeads, N> }],
                m![1 # 4],
            >(IntraSliceReduceOpI32::Max)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let tc = PackedTileCount::<Rows, KvHeads, N>::SIZE;
        let mut acc_hbm: HbmTensor<i32, Chips, m![1 # 8]> = HbmTensor::new();
        if start_tile == 0 {
            let all_max: DmTensor<i32, Chips, BroadcastClusters, BroadcastSlices, m![1 # 8]> =
                device
                    .main
                    .begin(tile_len.view())
                    .fetch::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                    .collect::<m![{ Tc<Rows, KvHeads, N> }], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_intra_slice_reduce::<
                        PackedTileCount<Rows, KvHeads, N>,
                        m![1],
                        m![1 # 4],
                    >(IntraSliceReduceOpI32::Max)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            all_max
                .view()
                .to_hbm_view(&mut device.tdma, acc_hbm.view_mut());
        } else {
            let mut tile_len_hbm: HbmTensor<i32, Chips, m![{ Tc<Rows, KvHeads, N> }, 1 # 8]> =
                HbmTensor::new();
            tile_len
                .view()
                .to_hbm_view(&mut device.tdma, tile_len_hbm.view_mut());
            tile_len_hbm
                .view()
                .tile::<m![{ Tc<Rows, KvHeads, N> }], 1, m![
                    { Tc<Rows, KvHeads, N> } = 1 # ({ Tc<Rows, KvHeads, N> }),
                    1 # 8
                ]>(tc - 1)
                .to_hbm_view(&mut device.tdma, acc_hbm.view_mut());
            if start_tile < tc - 1 {
                for off in 0..tc - 1 - start_tile {
                    let t = start_tile + off;
                    let mut cur_dm: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = DmTensor::new();
                    tile_len_hbm
                        .view()
                        .tile::<m![{ Tc<Rows, KvHeads, N> }], 1, m![
                            { Tc<Rows, KvHeads, N> } = 1 # ({ Tc<Rows, KvHeads, N> }),
                            1 # 8
                        ]>(t)
                        .to_dm_view(&mut device.tdma, cur_dm.view_mut());
                    let cur_vrf: VrfTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .sub
                        .begin(cur_dm.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                    let mut cur_acc: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = DmTensor::new();
                    acc_hbm
                        .view()
                        .to_dm_view(&mut device.tdma, cur_acc.view_mut());
                    let next_acc: DmTensor<
                        i32,
                        Chips,
                        BroadcastClusters,
                        BroadcastSlices,
                        m![1 # 8],
                    > = device
                        .main
                        .begin(cur_acc.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_clip(ClipBinaryOpI32::Max, &cur_vrf)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    next_acc
                        .view()
                        .to_hbm_view(&mut device.tdma, acc_hbm.view_mut());
                }
            }
        }
        acc_hbm
    }
}

/// One of the chunk's two halves, the keys or the values of its tokens.
type Half<Count, Head> = m![{ Count }, KeyValue = 1 # 2, Cache % 64, Head];

/// The query rows of the head a slice owns, for `Count` row groups.
type Query<Rows, KvHeads, Groups, Head, Count = RowGroups<Rows>, Chips = Chip> =
    DmTensor<bf16, Chips, Cluster<Rows>, CacheSlices<Rows, KvHeads>, m![{ Count }, Groups, Head]>;

/// One query per row and KV head, ready for its local shards to consume.
pub type Heads<Rows, KvHeads, Groups, Head, Chips = Chip> = DmTensor<
    bf16,
    Chips,
    Cluster<Rows>,
    Merged<Rows, KvHeads>,
    m![{ RowGroups<Rows> }, Groups, Head],
>;

/// Each shard's bias of its 64 slots, held per query row: a register operand repeats a single flit,
/// so an operand eight flits wide names the `Groups` axis of the logits it multiplies.
type Bias<Rows, KvHeads, Count = RowGroups<Rows>, Chips = Chip> =
    DmTensor<f32, Chips, Cluster<Rows>, CacheSlices<Rows, KvHeads>, m![{ Count }, Cache % 64]>;

pub(super) type Local<Rows, KvHeads, Groups, Head, const SCALE: usize, Chips = Chip> = shard::Local<
    Partition<Rows, KvHeads, Groups, Head, SCALE, RowGroups<Rows>, Chips>,
    RowGroups<Rows>,
>;

pub(super) type Partial<Rows, KvHeads, Groups, Head, const SCALE: usize, Chips = Chip> =
    shard::Partial<
        Partition<Rows, KvHeads, Groups, Head, SCALE, RowGroups<Rows>, Chips>,
        RowGroups<Rows>,
    >;

/// Every head's attention over its values, one slice per lane and head.
pub type Attended<Rows, KvHeads, Groups, Head, Chips = Chip> = DmTensor<
    bf16,
    Chips,
    Cluster<Rows>,
    Merged<Rows, KvHeads>,
    m![{ RowGroups<Rows> }, Groups, Head],
>;

/// Grouped-query attention of `KvHeads` KV heads of `Groups` query heads of `Head` channels over
/// the windows of each row's paged history, every score multiplied by the FP32 of bits `SCALE`.
pub type Windowed<KvHeads, Groups, Head, const SCALE: usize> =
    Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>, { Strategy::Windows }>;

/// The queries, the history they read, its mask, the windows after the first and the live rows.
pub type History<'a, Rows, KvHeads, Groups, Head, Windows, Source, Chips = Chip> = (
    &'a Heads<Rows, KvHeads, Groups, Head, Chips>,
    &'a Source,
    &'a HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
    &'a Value<Chips>,
    Live<(), Rows>,
);

impl<
    'a,
    Rows: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Windows: AxisName,
    Source,
    Chips: M,
    const SCALE: usize,
> Op<History<'a, Rows, KvHeads, Groups, Head, Windows, Source, Chips>>
    for Windowed<KvHeads, Groups, Head, SCALE>
where
    Source: Op<usize, Output = Chunk<Rows, KvHeads, Head, RowGroups<Rows>, Chips>>
        + Op<(usize, Pass<32>), Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, 32>, Chips>>
        + Op<(usize, Pass<16>), Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, 16>, Chips>>
        + Op<(usize, Pass<8>), Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, 8>, Chips>>
        + PackedSource<Rows, KvHeads, Head, Chips, 32>
        + PackedSource<Rows, KvHeads, Head, Chips, 16>,
{
    type Output = Attended<Rows, KvHeads, Groups, Head, Chips>;

    /// Attends each row's history and merges its shard-local softmax terms, window zero seeding the
    /// carries; row groups run in shared passes when all hold a live row, else only the live ones.
    fn forward(
        &self,
        device: &mut Device,
        (query, history, bias, rest, live): History<
            'a,
            Rows,
            KvHeads,
            Groups,
            Head,
            Windows,
            Source,
            Chips,
        >,
    ) -> Self::Output {
        const {
            assert!(
                KvHeads::SIZE > 0 && KvHeads::SIZE <= 8,
                "one pass of the partition holds up to eight KV heads of four lanes and eight shards"
            )
        };
        if const {
            Head::SIZE <= 128
                && <RowGroups<Rows> as M>::SIZE <= <TileGroups<Rows, 32> as AxisName>::SIZE
        } && live.count::<Lanes<Rows>>() == <RowGroups<Rows> as M>::SIZE
        {
            // A slice holds the query rows of the head it owns: each head is copied once, then
            // broadcast to the eight shards inside its processing element.
            let projected: Query<Rows, KvHeads, Groups, Head, RowGroups<Rows>, Chips> = device
                .sub
                .begin(query.view())
                .fetch::<m![{ RowGroups<Rows> }, Groups, Head / 16], m![Head % 16]>()
                .switch::<CacheSlices<Rows, KvHeads>, m![{ RowGroups<Rows> }, Groups, Head / 16]>(
                    SwitchConfig::CustomBroadcast { ring_size: 8 },
                )
                .collect::<m![{ RowGroups<Rows> }, Groups, Head / 16], m![Head % 16]>()
                .commit_trim::<m![Head % 16]>()
                .commit();
            return <Partition<Rows, KvHeads, Groups, Head, SCALE, RowGroups<Rows>, Chips> as shard::Partition>::windows(
                device,
                rest.extent::<m![{ Symbol<Rest<Windows>> }]>(),
                |device, at| {
                    // Staged per window, not before the loop, a slice holds one window's bias
                    // however many a history spans, and a skipped window moves nothing.
                    let chunk = history.forward(&mut *device, at);
                    let mut admitted = Bias::<Rows, KvHeads, RowGroups<Rows>, Chips>::new();
                    bias.view()
                        .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                        .to_dm_view(&mut device.tdma, admitted.view_mut());
                    attend::<Rows, KvHeads, Groups, Head, SCALE, Chips>(
                        device, &projected, &chunk, &admitted,
                    )
                },
            );
        }
        let rest = rest.extent::<m![{ Symbol<Rest<Windows>> }]>();
        let mut attended = Attended::<Rows, KvHeads, Groups, Head, Chips>::new();
        let inputs = (query, history, bias, rest);
        // Passes over 32-row tiles (or 16-row tiles when Head > 128 to fit the 64 KiB TRF),
        // packing `8 / KvHeads` tiles into the eight-PE slice partition when `KvHeads < 8`.
        let (groups, wide, half) = (
            live.count::<Lanes<Rows>>(),
            <TileGroups<Rows, 32> as AxisName>::SIZE,
            <TileGroups<Rows, 16> as AxisName>::SIZE,
        );
        if const { Head::SIZE <= 128 } {
            if const { Pack::<Rows, KvHeads, 32>::SIZE > 1 } {
                let packed = <PackGroups<Rows, KvHeads, 32> as AxisName>::SIZE;
                if const { <PackedTiles<Rows, KvHeads, 32> as M>::SIZE >= 2 }
                    && groups == <RowGroups<Rows> as M>::SIZE
                {
                    self.packed_full_envelope::<Rows, Windows, Source, Chips, 32>(
                        device,
                        inputs,
                        &mut attended,
                    );
                    return attended;
                }
                for tile in 0..groups / packed {
                    self.packed_pass(
                        device,
                        inputs,
                        PackedPass::<KvHeads, 32>::new(tile),
                        &mut attended,
                    );
                }
                let done = groups / packed * packed;
                for tile in 0..(groups - done) / wide {
                    self.pass(
                        device,
                        inputs,
                        Pass::<32>(done / wide + tile),
                        &mut attended,
                    );
                }
            } else if const { <Tiles<Rows, 32> as M>::SIZE >= 2 }
                && groups == <RowGroups<Rows> as M>::SIZE
            {
                self.tile_full_envelope::<Rows, Windows, Source, Chips, 32>(
                    device,
                    inputs,
                    &mut attended,
                );
                return attended;
            } else {
                for tile in 0..groups / wide {
                    self.pass(device, inputs, Pass::<32>(tile), &mut attended);
                }
            }
            for tile in 0..groups % wide / half {
                let pass = Pass::<16>(groups / wide * (wide / half) + tile);
                self.pass(device, inputs, pass, &mut attended);
            }
            for tile in 0..groups % half {
                self.pass(
                    device,
                    inputs,
                    Pass::<8>(groups / half * half + tile),
                    &mut attended,
                );
            }
        } else {
            if const { Pack::<Rows, KvHeads, 16>::SIZE > 1 } {
                let packed = <PackGroups<Rows, KvHeads, 16> as AxisName>::SIZE;
                if const {
                    <PackedTiles<Rows, KvHeads, 16> as M>::SIZE >= 2
                        && <PackedTiles<Rows, KvHeads, 16> as M>::SIZE <= 4
                } && groups == <RowGroups<Rows> as M>::SIZE
                {
                    self.packed_full_envelope::<Rows, Windows, Source, Chips, 16>(
                        device,
                        inputs,
                        &mut attended,
                    );
                    return attended;
                }
                if const {
                    <PackedTiles<Rows, KvHeads, 16> as M>::SIZE > 4
                        && <PackedTiles<Rows, KvHeads, 16> as M>::SIZE.is_multiple_of(2)
                } && groups == <RowGroups<Rows> as M>::SIZE
                {
                    self.packed_pairs_envelope::<Rows, Windows, Source, Chips, 16>(
                        device,
                        inputs,
                        &mut attended,
                    );
                    return attended;
                }
                for tile in 0..groups / packed {
                    self.packed_pass(
                        device,
                        inputs,
                        PackedPass::<KvHeads, 16>::new(tile),
                        &mut attended,
                    );
                }
                let done = groups / packed * packed;
                for tile in 0..(groups - done) / half {
                    self.pass(
                        device,
                        inputs,
                        Pass::<16>(done / half + tile),
                        &mut attended,
                    );
                }
            } else {
                for tile in 0..groups / half {
                    self.pass(device, inputs, Pass::<16>(tile), &mut attended);
                }
            }
            for tile in 0..groups % half {
                self.pass(
                    device,
                    inputs,
                    Pass::<8>(groups / half * half + tile),
                    &mut attended,
                );
            }
        }
        attended
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, const SCALE: usize>
    Windowed<KvHeads, Groups, Head, SCALE>
{
    fn packed_pass<Rows: AxisName, Windows: AxisName, Source, Chips: M, const N: usize>(
        &self,
        device: &mut Device,
        (query, history, bias, rest): (
            &Heads<Rows, KvHeads, Groups, Head, Chips>,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
            usize,
        ),
        pass: PackedPass<KvHeads, N>,
        attended: &mut Attended<Rows, KvHeads, Groups, Head, Chips>,
    ) where
        Source: PackedSource<Rows, KvHeads, Head, Chips, N>,
    {
        let mut staged: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedMerged<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        > = DmTensor::new();
        query
            .view()
            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                { PackSlots<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                Groups,
                Head
            ]>(pass.0)
            .to_dm_view(&mut device.tdma, staged.view_mut());
        let projected: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        > = device
            .sub
            .begin(staged.view())
            .fetch::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
            .switch::<PackedSlices<Rows, KvHeads, N>, m![{ TileRows<Rows, N> }, Groups, Head / 16]>(
                SwitchConfig::CustomBroadcast { ring_size: 8 },
            )
            .collect::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit();
        let merged =
            <PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::windows(
                device,
                rest,
                |device, at| {
                    let index = history.prepare_packed(&mut *device, at, pass);
                    let chunk = history.load_packed(&mut *device, &index);
                    let mut admitted: DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![{ TileRows<Rows, N> }, Cache % 64],
                    > = DmTensor::new();
                    bias.view()
                        .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                        .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                            { PackSlots<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            { Layout<Rows>::Lanes },
                            Windows = 1 # Windows,
                            Cache
                        ]>(pass.0)
                        .to_dm_view(&mut device.tdma, admitted.view_mut());
                    let mut partial = shard::Partial::<
                        PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                    >::new();
                    let mut lse = shard::Local::<
                        PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                    >::new();
                    <PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                        TileRows<Rows, N>,
                        Source::Scalar,
                        _,
                        _,
                        _,
                        _,
                        _,
                    >(
                        device,
                        projected.view(),
                        chunk
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                        chunk
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                        admitted.view(),
                        partial.view_mut(),
                        lse.view_mut(),
                    );
                    (partial, lse)
                },
            );
        merged.view().to_dm_view(
            &mut device.tdma,
            attended
                .view_mut()
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    Groups,
                    Head
                ]>(pass.0),
        );
    }

    fn packed_full_envelope<Rows: AxisName, Windows: AxisName, Source, Chips: M, const N: usize>(
        &self,
        device: &mut Device,
        (query, history, bias, rest): (
            &Heads<Rows, KvHeads, Groups, Head, Chips>,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
            usize,
        ),
        attended: &mut Attended<Rows, KvHeads, Groups, Head, Chips>,
    ) where
        Source: PackedSource<Rows, KvHeads, Head, Chips, N>,
    {
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;

        let mut staged_all: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedMerged<Rows, KvHeads, N>,
            m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
        > = DmTensor::new();
        query
            .view()
            .to_dm_view(&mut device.tdma, staged_all.view_mut());
        let projected_all: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
        > = device
            .sub
            .begin(staged_all.view())
            .fetch::<m![
                { PackedTiles<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                Groups,
                Head / 16
            ], m![Head % 16]>()
            .switch::<PackedSlices<Rows, KvHeads, N>, m![
                { PackedTiles<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                Groups,
                Head / 16
            ]>(SwitchConfig::CustomBroadcast { ring_size: 8 })
            .collect::<m![
                { PackedTiles<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                Groups,
                Head / 16
            ], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit();

        let mut carry_all: DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
        > = DmTensor::new();
        let mut running_all: DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
        > = DmTensor::new();

        let load_bias = |device: &mut Device,
                         at: usize,
                         tile: usize,
                         admitted: &mut DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Cache % 64],
        >| {
            bias.view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    Windows = 1 # Windows,
                    Cache
                ]>(tile)
                .to_dm_view(&mut device.tdma, admitted.view_mut());
        };

        let tiles = <PackedTiles<Rows, KvHeads, N> as M>::SIZE;
        let run_w0_per_tile = |device: &mut Device,
                               carry_all: &mut DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
        >,
                               running_all: &mut DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
        >| {
            #[unroll]
            for pair in 0..tiles / 2 {
                let (a, b) = (2 * pair, 2 * pair + 1);
                let idx_a = history.prepare_packed(device, 0, PackedPass::new(a));
                let idx_b = history.prepare_packed(device, 0, PackedPass::new(b));
                let chunk_a = history.load_packed(device, &idx_a);
                let mut admitted_a = DmTensor::new();
                load_bias(device, 0, a, &mut admitted_a);
                let chunk_b = history.load_packed(device, &idx_b);
                let mut admitted_b = DmTensor::new();
                load_bias(device, 0, b, &mut admitted_b);
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                    TileRows<Rows, N>, Source::Scalar,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(a),
                    chunk_a
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk_a
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    admitted_a.view(),
                    carry_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(a),
                    running_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(a),
                );
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                    TileRows<Rows, N>, Source::Scalar,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(b),
                    chunk_b
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk_b
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    admitted_b.view(),
                    carry_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(b),
                    running_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(b),
                );
            }
            if const { <PackedTiles<Rows, KvHeads, N> as M>::SIZE % 2 == 1 } {
                let last = tiles - 1;
                let idx = history.prepare_packed(device, 0, PackedPass::new(last));
                let chunk = history.load_packed(device, &idx);
                let mut admitted = DmTensor::new();
                load_bias(device, 0, last, &mut admitted);
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                    TileRows<Rows, N>,
                    Source::Scalar,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(last),
                    chunk
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    admitted.view(),
                    carry_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(last),
                    running_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(last),
                );
            }
        };

        let shared_w0 = if const {
            <Pack<Rows, KvHeads, N> as AxisName>::SIZE == <MaxPack<KvHeads> as AxisName>::SIZE
                && Head::SIZE <= 128
                && Rows::SIZE * Groups::SIZE * Head::SIZE <= 786_432
        } {
            history.shared_window_diff(device, 0)
        } else {
            None
        };
        if let Some((diff_flag, max_len)) = shared_w0 {
            if diff_flag.extent::<m![2]>() == 0 {
                self.run_packed_shared_window::<Rows, Windows, Source, Chips, N, true>(
                    device,
                    0,
                    &max_len,
                    (&projected_all, history, bias),
                    (&mut carry_all, &mut running_all),
                );
            } else {
                run_w0_per_tile(device, &mut carry_all, &mut running_all);
            }
        } else {
            run_w0_per_tile(device, &mut carry_all, &mut running_all);
        }

        for at in 0..rest {
            let run_rest_per_tile = |device: &mut Device,
                                     carry_all: &mut DmTensor<
                f32,
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
            >,
                                     running_all: &mut DmTensor<
                f32,
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
            >| {
                #[unroll]
                for tile in 0..tiles {
                    let idx = history.prepare_packed(device, at + 1, PackedPass::new(tile));
                    let chunk = history.load_packed(device, &idx);
                    let mut admitted = DmTensor::new();
                    load_bias(device, at + 1, tile, &mut admitted);
                    let mut partial = shard::Partial::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                    >::new();
                    let mut lse =
                        shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                        TileRows<Rows, N>, Source::Scalar,
                        _,
                        _,
                        _,
                        _,
                        _,
                    >(
                        device,
                        projected_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            Head
                        ]>(tile),
                        chunk
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                        chunk
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                        admitted.view(),
                        partial.view_mut(),
                        lse.view_mut(),
                    );
                    let mut carry = shard::Partial::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                    >::new();
                    carry_all
                        .view()
                        .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            Head
                        ]>(tile)
                        .to_dm_view(&mut device.tdma, carry.view_mut());
                    let mut running =
                        shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                    running_all
                        .view()
                        .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ]>(tile)
                        .to_dm_view(&mut device.tdma, running.view_mut());
                    let (folded, stat) =
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold(
                            device, &carry, &running, &partial, &lse,
                        );
                    folded.view().to_dm_view(
                        &mut device.tdma,
                        carry_all
                            .view_mut()
                            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } =
                                    1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Head
                            ]>(tile),
                    );
                    stat.view().to_dm_view(
                        &mut device.tdma,
                        running_all
                            .view_mut()
                            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } =
                                    1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile),
                    );
                }
            };
            let shared_w = if const {
                <Pack<Rows, KvHeads, N> as AxisName>::SIZE == <MaxPack<KvHeads> as AxisName>::SIZE
                    && Head::SIZE <= 256
            } {
                history.shared_window_diff(device, at + 1)
            } else {
                None
            };
            if let Some((diff_flag, max_len)) = shared_w {
                if diff_flag.extent::<m![2]>() == 0 {
                    self.run_packed_shared_window::<Rows, Windows, Source, Chips, N, false>(
                        device,
                        at + 1,
                        &max_len,
                        (&projected_all, history, bias),
                        (&mut carry_all, &mut running_all),
                    );
                } else {
                    run_rest_per_tile(device, &mut carry_all, &mut running_all);
                }
            } else {
                run_rest_per_tile(device, &mut carry_all, &mut running_all);
            }
        }

        #[unroll]
        for tile in 0..tiles {
            let merged =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window(
                    device,
                    carry_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile),
                    running_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(tile),
                );
            merged.view().to_dm_view(
                &mut device.tdma,
                attended.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    Groups,
                    Head
                ]>(tile),
            );
        }
    }

    pub(super) fn packed_single_hbm<
        Rows: AxisName,
        Windows: AxisName,
        Source,
        Chips: M,
        const N: usize,
    >(
        &self,
        device: &mut Device,
        (query, history, bias, rest): (
            HbmTensorView<'_, bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
            usize,
        ),
        out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
    ) where
        Source: PackedSource<Rows, KvHeads, Head, Chips, N>,
    {
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;
        let mut staged: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedMerged<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        > = DmTensor::new();
        unsafe {
            query.reshape::<Chips, m![
                { PackedTiles<Rows, KvHeads, N> },
                { PackSlots<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                KvHeads,
                Groups,
                Head
            ]>()
        }
        .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
            { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
            { PackSlots<Rows, KvHeads, N> },
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            KvHeads,
            Groups,
            Head
        ]>(0)
        .to_dm_view(&mut device.tdma, staged.view_mut());
        let proj_0: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        > = device
            .sub
            .begin(staged.view())
            .fetch::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
            .switch::<PackedSlices<Rows, KvHeads, N>, m![{ TileRows<Rows, N> }, Groups, Head / 16]>(
                SwitchConfig::CustomBroadcast { ring_size: 8 },
            )
            .collect::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit();
        let load_bias0 = |device: &mut Device,
                          at: usize,
                          admitted: &mut DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Cache % 64],
        >| {
            bias.view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                .to_dm_view(&mut device.tdma, admitted.view_mut());
        };
        let attend_tile = |device: &mut Device,
                           chunk: &PackedChunk<Rows, KvHeads, Head, N, Chips, Source::Scalar>,
                           admitted: &DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Cache % 64],
        >,
                           carry: &mut shard::Partial<
            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
        >,
                           running: &mut shard::Local<
            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
        >| {
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                TileRows<Rows, N>,
                Source::Scalar,
                _,
                _,
                _,
                _,
                _,
            >(
                device,
                proj_0.view(),
                chunk
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                chunk
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                admitted.view(),
                carry.view_mut(),
                running.view_mut(),
            );
        };
        let idx_0 = history.prepare_packed(device, 0, PackedPass::new(0));
        let chunk_0 = history.load_packed(device, &idx_0);
        let mut adm_0 = DmTensor::new();
        load_bias0(device, 0, &mut adm_0);
        let mut carry_0 =
            shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
        let mut run_0 = shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
        attend_tile(device, &chunk_0, &adm_0, &mut carry_0, &mut run_0);
        drop(chunk_0);
        drop(adm_0);
        for at in 0..rest {
            let idx_n = history.prepare_packed(device, at + 1, PackedPass::new(0));
            let chunk_n = history.load_packed(device, &idx_n);
            let mut adm_n = DmTensor::new();
            load_bias0(device, at + 1, &mut adm_n);
            let mut partial =
                shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut lse =
                shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            attend_tile(device, &chunk_n, &adm_n, &mut partial, &mut lse);
            (carry_0, run_0) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold(
                    device, &carry_0, &run_0, &partial, &lse,
                );
        }
        let merged =
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window(
                device,
                carry_0.view(),
                run_0.view(),
            );
        let dst = unsafe {
            out.view_mut().reshape::<Chips, m![
                { PackedTiles<Rows, KvHeads, N> },
                { PackSlots<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                KvHeads,
                Groups,
                Head
            ]>()
        };
        merged.view().to_hbm_view(
            &mut device.tdma,
            dst.tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                { PackSlots<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                KvHeads,
                Groups,
                Head
            ]>(0),
        );
    }

    pub(super) fn packed_pairs_hbm<
        Rows: AxisName,
        Windows: AxisName,
        Source,
        Chips: M,
        const N: usize,
    >(
        &self,
        device: &mut Device,
        (query, history, bias, rest): (
            HbmTensorView<'_, bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
            usize,
        ),
        out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
    ) where
        Source: PackedSource<Rows, KvHeads, Head, Chips, N>,
    {
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;

        let project_tile = |device: &mut Device,
                            tile: usize|
         -> DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        > {
            let mut staged: DmTensor<
                bf16,
                Chips,
                Cluster<Rows>,
                PackedMerged<Rows, KvHeads, N>,
                m![{ TileRows<Rows, N> }, Groups, Head],
            > = DmTensor::new();
            // SAFETY: `Rows` splits into `[PackedTiles, PackSlots, TileRows, Lanes]` in order.
            unsafe {
                query.clone().reshape::<Chips, m![
                    { PackedTiles<Rows, KvHeads, N> },
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    KvHeads,
                    Groups,
                    Head
                ]>()
            }
            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                { PackSlots<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                KvHeads,
                Groups,
                Head
            ]>(tile)
            .to_dm_view(&mut device.tdma, staged.view_mut());
            device
                .sub
                .begin(staged.view())
                .fetch::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
                .switch::<PackedSlices<Rows, KvHeads, N>, m![{ TileRows<Rows, N> }, Groups, Head / 16]>(
                    SwitchConfig::CustomBroadcast { ring_size: 8 },
                )
                .collect::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
                .commit_trim::<m![Head % 16]>()
                .commit()
        };

        let load_bias = |device: &mut Device,
                         at: usize,
                         tile: usize,
                         admitted: &mut DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Cache % 64],
        >| {
            bias.view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    Windows = 1 # Windows,
                    Cache
                ]>(tile)
                .to_dm_view(&mut device.tdma, admitted.view_mut());
        };

        let store_merged = |device: &mut Device,
                            out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
                            tile: usize,
                            carry: &shard::Partial<
            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
        >,
                            running: &shard::Local<
            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
        >| {
            let merged =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window(
                    device,
                    carry.view(),
                    running.view(),
                );
            // SAFETY: `Rows` splits into `[PackedTiles, PackSlots, TileRows, Lanes]` in order.
            let dst = unsafe {
                out.view_mut().reshape::<Chips, m![
                    { PackedTiles<Rows, KvHeads, N> },
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    KvHeads,
                    Groups,
                    Head
                ]>()
            };
            merged.view().to_hbm_view(
                &mut device.tdma,
                dst.tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } =
                        1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    KvHeads,
                    Groups,
                    Head
                ]>(tile),
            );
        };

        let tiles = <PackedTiles<Rows, KvHeads, N> as M>::SIZE;
        let shared_all =
            if const { Head::SIZE <= 128 && Rows::SIZE * Groups::SIZE * Head::SIZE <= 786_432 } {
                history.shared_all_diff(device, rest)
            } else {
                None
            };
        if let Some(diff_flag) = shared_all {
            if diff_flag.extent::<m![2]>() == 0 {
                type SharedHalf<Head> = m![KeyValue = 1 # 2, Cache % 64, Head];
                if const {
                    <PackedTiles<Rows, KvHeads, N> as M>::SIZE >= 4
                        && <PackedTiles<Rows, KvHeads, N> as M>::SIZE.is_multiple_of(4)
                        && <PackedTiles<Rows, KvHeads, N> as M>::SIZE <= 16
                } {
                    type Grps<Rows, KvHeads, const N: usize> =
                        Symbol<SharedGroupCount<Rows, KvHeads, N>>;
                    type Sga<Rows, KvHeads, const N: usize> =
                        Symbol<SharedGrpAxis<Rows, KvHeads, N>>;
                    type GrpCount<Rows, KvHeads, const N: usize> =
                        m![{ Sga<Rows, KvHeads, N> }, { TileRows<Rows, N> }];
                    let groups = SharedGroupCount::<Rows, KvHeads, N>::SIZE;

                    let mut staged_all: DmTensor<
                        bf16,
                        Chips,
                        Cluster<Rows>,
                        PackedMerged<Rows, KvHeads, N>,
                        m![{ Grps<Rows, KvHeads, N> }, { Sga<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
                    > = DmTensor::new();
                    unsafe {
                        query.clone().reshape::<Chips, m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { PackSlots<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            { Layout<Rows>::Lanes },
                            KvHeads,
                            Groups,
                            Head
                        ]>()
                    }
                    .to_dm_view(&mut device.tdma, staged_all.view_mut());
                    let proj_all: DmTensor<
                        bf16,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![{ Grps<Rows, KvHeads, N> }, { Sga<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
                    > = device
                        .sub
                        .begin(staged_all.view())
                        .fetch::<m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            Head / 16
                        ], m![Head % 16]>()
                        .switch::<PackedSlices<Rows, KvHeads, N>, m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            Head / 16
                        ]>(SwitchConfig::CustomBroadcast { ring_size: 8 })
                        .collect::<m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            Head / 16
                        ], m![Head % 16]>()
                        .commit_trim::<m![Head % 16]>()
                        .commit();
                    drop(staged_all);

                    let load_bias_sub = |device: &mut Device,
                                         at: usize,
                                         tile: usize,
                                         admitted: &mut DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![{ TileRows<Rows, N> }, Cache % 64],
                    >| {
                        bias.view()
                            .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } =
                                    1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { PackSlots<Rows, KvHeads, N> },
                                { TileRows<Rows, N> },
                                { Layout<Rows>::Lanes },
                                Windows = 1 # Windows,
                                Cache
                            ]>(tile)
                            .to_dm_view(&mut device.tdma, admitted.view_mut());
                    };

                    let run_phase_a_grp = |device: &mut Device,
                                           at: usize,
                                           key_trf: &shard::SharedKeyTrf<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                    >,
                                           all_weights: &mut DmTensor<
                        bf16,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            Cache % 64
                        ],
                    >,
                                           all_sums: &mut DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ],
                    >,
                                           all_lse: &mut DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ],
                    >| {
                        let mut bias_a = DmTensor::new();
                        load_bias_sub(device, at, 0, &mut bias_a);
                        let mut bias_b = DmTensor::new();
                        load_bias_sub(device, at, 1, &mut bias_b);
                        #[unroll]
                        for g in 0..groups {
                            #[unroll]
                            for sub in 0..4 {
                                let tile = g * 4 + sub;
                                let cur_bias = if tile % 2 == 0 { &bias_a } else { &bias_b };
                                let max_t = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::qk_exp_shared::<
                                        TileRows<Rows, N>,
                                        _,
                                        _,
                                        _,
                                    >(
                                        device,
                                        proj_all
                                            .view()
                                            .tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 # ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> },
                                                { TileRows<Rows, N> },
                                                Groups,
                                                Head
                                            ]>(g)
                                            .tile::<m![{ Sga<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 # ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> } = 1 # ({ Sga<Rows, KvHeads, N> }),
                                                { TileRows<Rows, N> },
                                                Groups,
                                                Head
                                            ]>(sub),
                                        key_trf,
                                        cur_bias.view(),
                                        all_weights
                                            .view_mut()
                                            .tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> },
                                                { TileRows<Rows, N> },
                                                Groups,
                                                Cache % 64
                                            ]>(g)
                                            .tile::<m![{ Sga<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> } = 1 #{!} ({ Sga<Rows, KvHeads, N> }),
                                                { TileRows<Rows, N> },
                                                Groups,
                                                Cache % 64
                                            ]>(sub),
                                    );
                                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::sum_shared::<
                                        TileRows<Rows, N>,
                                        _,
                                        _,
                                    >(
                                        device,
                                        all_weights
                                            .view()
                                            .tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 # ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> },
                                                { TileRows<Rows, N> },
                                                Groups,
                                                Cache % 64
                                            ]>(g)
                                            .tile::<m![{ Sga<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 # ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> } = 1 # ({ Sga<Rows, KvHeads, N> }),
                                                { TileRows<Rows, N> },
                                                Groups,
                                                Cache % 64
                                            ]>(sub),
                                        all_sums
                                            .view_mut()
                                            .tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> },
                                                { TileRows<Rows, N> },
                                                Groups,
                                                1 # 8
                                            ]>(g)
                                            .tile::<m![{ Sga<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> } = 1 #{!} ({ Sga<Rows, KvHeads, N> }),
                                                { TileRows<Rows, N> },
                                                Groups,
                                                1 # 8
                                            ]>(sub),
                                    );
                                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::lse_shared::<
                                        TileRows<Rows, N>,
                                        _,
                                        _,
                                    >(
                                        device,
                                        all_sums
                                            .view()
                                            .tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 # ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> },
                                                { TileRows<Rows, N> },
                                                Groups,
                                                1 # 8
                                            ]>(g)
                                            .tile::<m![{ Sga<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 # ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> } = 1 # ({ Sga<Rows, KvHeads, N> }),
                                                { TileRows<Rows, N> },
                                                Groups,
                                                1 # 8
                                            ]>(sub),
                                        &max_t,
                                        all_lse
                                            .view_mut()
                                            .tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> },
                                                { TileRows<Rows, N> },
                                                Groups,
                                                1 # 8
                                            ]>(g)
                                            .tile::<m![{ Sga<Rows, KvHeads, N> }], 1, m![
                                                { Grps<Rows, KvHeads, N> } =
                                                    1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                                { Sga<Rows, KvHeads, N> } = 1 #{!} ({ Sga<Rows, KvHeads, N> }),
                                                { TileRows<Rows, N> },
                                                Groups,
                                                1 # 8
                                            ]>(sub),
                                    );
                                if tile + 2 < tiles {
                                    if tile % 2 == 0 {
                                        load_bias_sub(device, at, tile + 2, &mut bias_a);
                                    } else {
                                        load_bias_sub(device, at, tile + 2, &mut bias_b);
                                    }
                                }
                            }
                        }
                    };

                    let shared0 = history.load_shared_all_window(device, 0);
                    let key_trf0 = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                        device,
                        shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                    );
                    let mut all_weights: DmTensor<
                        bf16,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            Cache % 64
                        ],
                    > = DmTensor::new();
                    let mut all_sums: DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ],
                    > = DmTensor::new();
                    let mut all_lse: DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ],
                    > = DmTensor::new();
                    run_phase_a_grp(
                        device,
                        0,
                        &key_trf0,
                        &mut all_weights,
                        &mut all_sums,
                        &mut all_lse,
                    );
                    drop(key_trf0);
                    let val_trf0 = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val(
                        device,
                        shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                    );
                    if rest == 0 {
                        #[unroll]
                        for g in 0..groups {
                            let mut carry = shard::Partial::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                GrpCount<Rows, KvHeads, N>,
                            >::new();
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                                GrpCount<Rows, KvHeads, N>,
                                _,
                                _,
                                _,
                            >(
                                device,
                                all_weights.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Cache % 64
                                ]>(g),
                                all_sums.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(g),
                                &val_trf0,
                                carry.view_mut(),
                            );
                            let merged = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window_count::<
                                GrpCount<Rows, KvHeads, N>,
                                _,
                                _,
                            >(
                                device,
                                carry.view(),
                                all_lse.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(g),
                            );
                            let dst = unsafe {
                                out.view_mut().reshape::<Chips, m![
                                    { Grps<Rows, KvHeads, N> },
                                    { Sga<Rows, KvHeads, N> },
                                    { PackSlots<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    { Layout<Rows>::Lanes },
                                    KvHeads,
                                    Groups,
                                    Head
                                ]>()
                            };
                            let mut burst: DmTensor<
                                bf16,
                                Chips,
                                Cluster<Rows>,
                                m![
                                    { Sga<Rows, KvHeads, N> } % ({ Symbol<BurstGrpSl<Rows, KvHeads, N>> })
                                        # ({ Symbol<HeadSlots<KvHeads>> }),
                                    { PackSlots<Rows, KvHeads, N> } # ({ Symbol<MaxPack<KvHeads>> }),
                                    { TileRows<Rows, N> } # 4,
                                    { Layout<Rows>::Lanes } # 8 % 4,
                                    1 # 2
                                ],
                                m![
                                    { Sga<Rows, KvHeads, N> } / ({ Symbol<BurstGrpSl<Rows, KvHeads, N>> }),
                                    KvHeads,
                                    Groups,
                                    Head
                                ],
                            > = DmTensor::new();
                            merged.view().to_dm_view(&mut device.tdma, burst.view_mut());
                            unsafe {
                                burst.view().reshape::<Chips, Cluster<Rows>, m![
                                    { Sga<Rows, KvHeads, N> } % ({ Symbol<BurstGrpSl<Rows, KvHeads, N>> })
                                        # ({ Symbol<HeadSlots<KvHeads>> }),
                                    { PackSlots<Rows, KvHeads, N> } # ({ Symbol<MaxPack<KvHeads>> }),
                                    { TileRows<Rows, N> } # 4,
                                    { Layout<Rows>::Lanes } # 8 % 4,
                                    1 # 2
                                ], m![
                                    { Sga<Rows, KvHeads, N> } / ({ Symbol<BurstGrpSl<Rows, KvHeads, N>> }),
                                    KvHeads,
                                    Groups,
                                    Head
                                ]>()
                            }
                            .to_hbm_view(
                                &mut device.tdma,
                                dst.tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { PackSlots<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    { Layout<Rows>::Lanes },
                                    KvHeads,
                                    Groups,
                                    Head
                                ]>(g),
                            );
                        }
                        return;
                    }

                    let mut c0 = shard::Partial::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        GrpCount<Rows, KvHeads, N>,
                    >::new();
                    let mut c1 = shard::Partial::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        GrpCount<Rows, KvHeads, N>,
                    >::new();
                    let mut c2 = shard::Partial::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        GrpCount<Rows, KvHeads, N>,
                    >::new();
                    let mut c3 = shard::Partial::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        GrpCount<Rows, KvHeads, N>,
                    >::new();
                    let mut r0 = shard::Local::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        GrpCount<Rows, KvHeads, N>,
                    >::new();
                    let mut r1 = shard::Local::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        GrpCount<Rows, KvHeads, N>,
                    >::new();
                    let mut r2 = shard::Local::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        GrpCount<Rows, KvHeads, N>,
                    >::new();
                    let mut r3 = shard::Local::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        GrpCount<Rows, KvHeads, N>,
                    >::new();
                    if const { SharedGroupCount::<Rows, KvHeads, N>::SIZE == 4 } {
                        let init_grp = |device: &mut Device,
                                        g: usize,
                                        c: &mut shard::Partial<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            GrpCount<Rows, KvHeads, N>,
                        >,
                                        r: &mut shard::Local<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            GrpCount<Rows, KvHeads, N>,
                        >| {
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                                GrpCount<Rows, KvHeads, N>,
                                _,
                                _,
                                _,
                            >(
                                device,
                                all_weights.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Cache % 64
                                ]>(g),
                                all_sums.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(g),
                                &val_trf0,
                                c.view_mut(),
                            );
                            all_lse
                                .view()
                                .tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(g)
                                .to_dm_view(&mut device.tdma, r.view_mut());
                        };
                        init_grp(device, 0, &mut c0, &mut r0);
                        init_grp(device, 1, &mut c1, &mut r1);
                        init_grp(device, 2, &mut c2, &mut r2);
                        init_grp(device, 3, &mut c3, &mut r3);
                        drop(val_trf0);
                        drop(shared0);

                        for at in 0..rest {
                            let shared_w = history.load_shared_all_window(device, at + 1);
                            let key_trf_w = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                                device,
                                shared_w.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                            );
                            run_phase_a_grp(
                                device,
                                at + 1,
                                &key_trf_w,
                                &mut all_weights,
                                &mut all_sums,
                                &mut all_lse,
                            );
                            drop(key_trf_w);
                            let val_trf_w = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val(
                                device,
                                shared_w.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                            );
                            let fold_grp = |device: &mut Device,
                                            g: usize,
                                            c: &mut shard::Partial<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                GrpCount<Rows, KvHeads, N>,
                            >,
                                            r: &mut shard::Local<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                GrpCount<Rows, KvHeads, N>,
                            >| {
                                let mut partial = shard::Partial::<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                    GrpCount<Rows, KvHeads, N>,
                                >::new();
                                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                                    GrpCount<Rows, KvHeads, N>,
                                    _,
                                    _,
                                    _,
                                >(
                                    device,
                                    all_weights.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                        { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                        { Sga<Rows, KvHeads, N> },
                                        { TileRows<Rows, N> },
                                        Groups,
                                        Cache % 64
                                    ]>(g),
                                    all_sums.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                        { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                        { Sga<Rows, KvHeads, N> },
                                        { TileRows<Rows, N> },
                                        Groups,
                                        1 # 8
                                    ]>(g),
                                    &val_trf_w,
                                    partial.view_mut(),
                                );
                                let mut folded = shard::Partial::<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                    GrpCount<Rows, KvHeads, N>,
                                >::new();
                                let mut stat = shard::Local::<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                    GrpCount<Rows, KvHeads, N>,
                                >::new();
                                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold_count::<
                                    GrpCount<Rows, KvHeads, N>,
                                    _,
                                    _,
                                    _,
                                    _,
                                    _,
                                    _,
                                >(
                                    device,
                                    c.view(),
                                    r.view(),
                                    partial.view(),
                                    all_lse.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                        { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                        { Sga<Rows, KvHeads, N> },
                                        { TileRows<Rows, N> },
                                        Groups,
                                        1 # 8
                                    ]>(g),
                                    folded.view_mut(),
                                    stat.view_mut(),
                                );
                                *c = folded;
                                *r = stat;
                            };
                            fold_grp(device, 0, &mut c0, &mut r0);
                            fold_grp(device, 1, &mut c1, &mut r1);
                            fold_grp(device, 2, &mut c2, &mut r2);
                            fold_grp(device, 3, &mut c3, &mut r3);
                            drop(val_trf_w);
                            drop(shared_w);
                        }

                        let mut finish_grp = |device: &mut Device,
                                              g: usize,
                                              c: &shard::Partial<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            GrpCount<Rows, KvHeads, N>,
                        >,
                                              r: &shard::Local<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            GrpCount<Rows, KvHeads, N>,
                        >| {
                            let merged = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window_count::<
                                GrpCount<Rows, KvHeads, N>,
                                _,
                                _,
                            >(device, c.view(), r.view());
                            let dst = unsafe {
                                out.view_mut().reshape::<Chips, m![
                                    { Grps<Rows, KvHeads, N> },
                                    { Sga<Rows, KvHeads, N> },
                                    { PackSlots<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    { Layout<Rows>::Lanes },
                                    KvHeads,
                                    Groups,
                                    Head
                                ]>()
                            };
                            let mut burst: DmTensor<
                                bf16,
                                Chips,
                                Cluster<Rows>,
                                m![
                                    { Sga<Rows, KvHeads, N> } % ({ Symbol<BurstGrpSl<Rows, KvHeads, N>> })
                                        # ({ Symbol<HeadSlots<KvHeads>> }),
                                    { PackSlots<Rows, KvHeads, N> } # ({ Symbol<MaxPack<KvHeads>> }),
                                    { TileRows<Rows, N> } # 4,
                                    { Layout<Rows>::Lanes } # 8 % 4,
                                    1 # 2
                                ],
                                m![
                                    { Sga<Rows, KvHeads, N> } / ({ Symbol<BurstGrpSl<Rows, KvHeads, N>> }),
                                    KvHeads,
                                    Groups,
                                    Head
                                ],
                            > = DmTensor::new();
                            merged.view().to_dm_view(&mut device.tdma, burst.view_mut());
                            unsafe {
                                burst.view().reshape::<Chips, Cluster<Rows>, m![
                                    { Sga<Rows, KvHeads, N> } % ({ Symbol<BurstGrpSl<Rows, KvHeads, N>> })
                                        # ({ Symbol<HeadSlots<KvHeads>> }),
                                    { PackSlots<Rows, KvHeads, N> } # ({ Symbol<MaxPack<KvHeads>> }),
                                    { TileRows<Rows, N> } # 4,
                                    { Layout<Rows>::Lanes } # 8 % 4,
                                    1 # 2
                                ], m![
                                    { Sga<Rows, KvHeads, N> } / ({ Symbol<BurstGrpSl<Rows, KvHeads, N>> }),
                                    KvHeads,
                                    Groups,
                                    Head
                                ]>()
                            }
                            .to_hbm_view(
                                &mut device.tdma,
                                dst.tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { PackSlots<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    { Layout<Rows>::Lanes },
                                    KvHeads,
                                    Groups,
                                    Head
                                ]>(g),
                            );
                        };
                        finish_grp(device, 0, &c0, &r0);
                        finish_grp(device, 1, &c1, &r1);
                        finish_grp(device, 2, &c2, &r2);
                        finish_grp(device, 3, &c3, &r3);
                        return;
                    }
                    drop((c0, c1, c2, c3, r0, r1, r2, r3));

                    let mut carry_all: DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            Head
                        ],
                    > = DmTensor::new();
                    let mut running_all: DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { Grps<Rows, KvHeads, N> },
                            { Sga<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ],
                    > = DmTensor::new();
                    #[unroll]
                    for g in 0..groups {
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                            GrpCount<Rows, KvHeads, N>,
                            _,
                            _,
                            _,
                        >(
                            device,
                            all_weights.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                { Sga<Rows, KvHeads, N> },
                                { TileRows<Rows, N> },
                                Groups,
                                Cache % 64
                            ]>(g),
                            all_sums.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                { Sga<Rows, KvHeads, N> },
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(g),
                            &val_trf0,
                            carry_all.view_mut().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                { Grps<Rows, KvHeads, N> } = 1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                { Sga<Rows, KvHeads, N> },
                                { TileRows<Rows, N> },
                                Groups,
                                Head
                            ]>(g),
                        );
                    }
                    all_lse
                        .view()
                        .to_dm_view(&mut device.tdma, running_all.view_mut());
                    drop(val_trf0);
                    drop(shared0);

                    for at in 0..rest {
                        let shared_w = history.load_shared_all_window(device, at + 1);
                        let key_trf_w = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                            device,
                            shared_w.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                        );
                        run_phase_a_grp(
                            device,
                            at + 1,
                            &key_trf_w,
                            &mut all_weights,
                            &mut all_sums,
                            &mut all_lse,
                        );
                        drop(key_trf_w);
                        let val_trf_w = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val(
                            device,
                            shared_w.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                        );
                        #[unroll]
                        for g in 0..groups {
                            let mut partial = shard::Partial::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                GrpCount<Rows, KvHeads, N>,
                            >::new();
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                                GrpCount<Rows, KvHeads, N>,
                                _,
                                _,
                                _,
                            >(
                                device,
                                all_weights.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Cache % 64
                                ]>(g),
                                all_sums.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(g),
                                &val_trf_w,
                                partial.view_mut(),
                            );
                            let mut folded = shard::Partial::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                GrpCount<Rows, KvHeads, N>,
                            >::new();
                            let mut stat = shard::Local::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                GrpCount<Rows, KvHeads, N>,
                            >::new();
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold_count::<
                                GrpCount<Rows, KvHeads, N>,
                                _,
                                _,
                                _,
                                _,
                                _,
                                _,
                            >(
                                device,
                                carry_all.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Head
                                ]>(g),
                                running_all.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(g),
                                partial.view(),
                                all_lse.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(g),
                                folded.view_mut(),
                                stat.view_mut(),
                            );
                            folded.view().to_dm_view(
                                &mut device.tdma,
                                carry_all.view_mut().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Head
                                ]>(g),
                            );
                            stat.view().to_dm_view(
                                &mut device.tdma,
                                running_all.view_mut().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(g),
                            );
                        }
                        drop(val_trf_w);
                        drop(shared_w);
                    }

                    #[unroll]
                    for g in 0..groups {
                        let merged = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window_count::<
                            GrpCount<Rows, KvHeads, N>,
                            _,
                            _,
                        >(
                            device,
                            carry_all.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                { Sga<Rows, KvHeads, N> },
                                { TileRows<Rows, N> },
                                Groups,
                                Head
                            ]>(g),
                            running_all.view().tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                { Sga<Rows, KvHeads, N> },
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(g),
                        );
                        let dst = unsafe {
                            out.view_mut().reshape::<Chips, m![
                                { Grps<Rows, KvHeads, N> },
                                { Sga<Rows, KvHeads, N> },
                                { PackSlots<Rows, KvHeads, N> },
                                { TileRows<Rows, N> },
                                { Layout<Rows>::Lanes },
                                KvHeads,
                                Groups,
                                Head
                            ]>()
                        };
                        merged.view().to_hbm_view(
                            &mut device.tdma,
                            dst.tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                { Grps<Rows, KvHeads, N> } = 1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                { Sga<Rows, KvHeads, N> },
                                { PackSlots<Rows, KvHeads, N> },
                                { TileRows<Rows, N> },
                                { Layout<Rows>::Lanes },
                                KvHeads,
                                Groups,
                                Head
                            ]>(g),
                        );
                    }
                    return;
                }
                let run_shared_phase_a = |device: &mut Device,
                                          at: usize,
                                          key_trf: &shard::SharedKeyTrf<
                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                >,
                                          all_weights: &mut DmTensor<
                    bf16,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![
                        { PackedTiles<Rows, KvHeads, N> },
                        { TileRows<Rows, N> },
                        Groups,
                        Cache % 64
                    ],
                >,
                                          all_sums: &mut DmTensor<
                    f32,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
                >,
                                          all_lse: &mut DmTensor<
                    f32,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
                >| {
                    let run_tile_a = |device: &mut Device,
                                      tile: usize,
                                      proj: &DmTensor<
                        bf16,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![{ TileRows<Rows, N> }, Groups, Head],
                    >,
                                      admitted: &DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![{ TileRows<Rows, N> }, Cache % 64],
                    >,
                                      all_weights: &mut DmTensor<
                        bf16,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { PackedTiles<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            Cache % 64
                        ],
                    >,
                                      all_sums: &mut DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { PackedTiles<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ],
                    >,
                                      all_lse: &mut DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![
                            { PackedTiles<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ],
                    >| {
                        let max_t = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::qk_exp_shared::<
                                    TileRows<Rows, N>,
                                    _,
                                    _,
                                    _,
                                >(
                                    device,
                                    proj.view(),
                                    key_trf,
                                    admitted.view(),
                                    all_weights.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                        { PackedTiles<Rows, KvHeads, N> } =
                                            1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                        { TileRows<Rows, N> },
                                        Groups,
                                        Cache % 64
                                    ]>(tile),
                                );
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::sum_shared::<
                                    TileRows<Rows, N>,
                                    _,
                                    _,
                                >(
                                    device,
                                    all_weights.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                        { PackedTiles<Rows, KvHeads, N> } =
                                            1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                        { TileRows<Rows, N> },
                                        Groups,
                                        Cache % 64
                                    ]>(tile),
                                    all_sums.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                        { PackedTiles<Rows, KvHeads, N> } =
                                            1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                        { TileRows<Rows, N> },
                                        Groups,
                                        1 # 8
                                    ]>(tile),
                                );
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::lse_shared::<
                                    TileRows<Rows, N>,
                                    _,
                                    _,
                                >(
                                    device,
                                    all_sums.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                        { PackedTiles<Rows, KvHeads, N> } =
                                            1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                        { TileRows<Rows, N> },
                                        Groups,
                                        1 # 8
                                    ]>(tile),
                                    &max_t,
                                    all_lse.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                        { PackedTiles<Rows, KvHeads, N> } =
                                            1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                        { TileRows<Rows, N> },
                                        Groups,
                                        1 # 8
                                    ]>(tile),
                                );
                    };
                    let mut proj_a = project_tile(device, 0);
                    let mut bias_a = DmTensor::new();
                    load_bias(device, at, 0, &mut bias_a);
                    let mut proj_b = project_tile(device, 1);
                    let mut bias_b = DmTensor::new();
                    load_bias(device, at, 1, &mut bias_b);
                    let pairs = tiles / 2;
                    #[unroll]
                    for pair in 0..pairs - 1 {
                        let (a, b) = (2 * pair, 2 * pair + 1);
                        run_tile_a(device, a, &proj_a, &bias_a, all_weights, all_sums, all_lse);
                        proj_a = project_tile(device, b + 1);
                        load_bias(device, at, b + 1, &mut bias_a);
                        run_tile_a(device, b, &proj_b, &bias_b, all_weights, all_sums, all_lse);
                        proj_b = project_tile(device, b + 2);
                        load_bias(device, at, b + 2, &mut bias_b);
                    }
                    let (a, b) = (tiles - 2, tiles - 1);
                    run_tile_a(device, a, &proj_a, &bias_a, all_weights, all_sums, all_lse);
                    run_tile_a(device, b, &proj_b, &bias_b, all_weights, all_sums, all_lse);
                };

                let shared0 = history.load_shared_all_window(device, 0);
                let key_trf0 = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                    device,
                    shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                );
                let mut all_weights: DmTensor<
                    bf16,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![
                        { PackedTiles<Rows, KvHeads, N> },
                        { TileRows<Rows, N> },
                        Groups,
                        Cache % 64
                    ],
                > = DmTensor::new();
                let mut all_sums: DmTensor<
                    f32,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
                > = DmTensor::new();
                let mut all_lse: DmTensor<
                    f32,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
                > = DmTensor::new();
                run_shared_phase_a(
                    device,
                    0,
                    &key_trf0,
                    &mut all_weights,
                    &mut all_sums,
                    &mut all_lse,
                );
                drop(key_trf0);
                let val_trf0 = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val(
                    device,
                    shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                );
                if rest == 0 {
                    #[unroll]
                    for tile in 0..tiles {
                        let mut carry = shard::Partial::<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                            TileRows<Rows, N>,
                            _,
                            _,
                            _,
                        >(
                            device,
                            all_weights.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Cache % 64
                            ]>(tile),
                            all_sums.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile),
                            &val_trf0,
                            carry.view_mut(),
                        );
                        let merged = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window(
                            device,
                            carry.view(),
                            all_lse.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile),
                        );
                        let dst = unsafe {
                            out.view_mut().reshape::<Chips, m![
                                { PackedTiles<Rows, KvHeads, N> },
                                { PackSlots<Rows, KvHeads, N> },
                                { TileRows<Rows, N> },
                                { Layout<Rows>::Lanes },
                                KvHeads,
                                Groups,
                                Head
                            ]>()
                        };
                        merged.view().to_hbm_view(
                            &mut device.tdma,
                            dst.tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } =
                                    1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                { PackSlots<Rows, KvHeads, N> },
                                { TileRows<Rows, N> },
                                { Layout<Rows>::Lanes },
                                KvHeads,
                                Groups,
                                Head
                            ]>(tile),
                        );
                    }
                    return;
                }
                let mut carry_all: DmTensor<
                    f32,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
                > = DmTensor::new();
                let mut running_all: DmTensor<
                    f32,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
                > = DmTensor::new();
                #[unroll]
                for tile in 0..tiles {
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                        TileRows<Rows, N>,
                        _,
                        _,
                        _,
                    >(
                        device,
                        all_weights.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            Cache % 64
                        ]>(tile),
                        all_sums.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ]>(tile),
                        &val_trf0,
                        carry_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            Head
                        ]>(tile),
                    );
                }
                all_lse
                    .view()
                    .to_dm_view(&mut device.tdma, running_all.view_mut());
                drop(val_trf0);
                drop(shared0);

                for at in 0..rest {
                    let shared_w = history.load_shared_all_window(device, at + 1);
                    let key_trf_w = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                        device,
                        shared_w.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                    );
                    run_shared_phase_a(
                        device,
                        at + 1,
                        &key_trf_w,
                        &mut all_weights,
                        &mut all_sums,
                        &mut all_lse,
                    );
                    drop(key_trf_w);
                    let val_trf_w = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val(
                        device,
                        shared_w.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                    );
                    #[unroll]
                    for tile in 0..tiles {
                        let mut partial = shard::Partial::<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                            TileRows<Rows, N>,
                            _,
                            _,
                            _,
                        >(
                            device,
                            all_weights.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Cache % 64
                            ]>(tile),
                            all_sums.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile),
                            &val_trf_w,
                            partial.view_mut(),
                        );
                        let mut carry = shard::Partial::<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        carry_all
                            .view()
                            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Head
                            ]>(tile)
                            .to_dm_view(&mut device.tdma, carry.view_mut());
                        let mut running = shard::Local::<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        running_all
                            .view()
                            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile)
                            .to_dm_view(&mut device.tdma, running.view_mut());
                        let mut lse = shard::Local::<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        all_lse
                            .view()
                            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile)
                            .to_dm_view(&mut device.tdma, lse.view_mut());
                        let (folded, stat) =
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold(
                                device, &carry, &running, &partial, &lse,
                            );
                        folded.view().to_dm_view(
                            &mut device.tdma,
                            carry_all
                                .view_mut()
                                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                    { PackedTiles<Rows, KvHeads, N> } =
                                        1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Head
                                ]>(tile),
                        );
                        stat.view().to_dm_view(
                            &mut device.tdma,
                            running_all
                                .view_mut()
                                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                    { PackedTiles<Rows, KvHeads, N> } =
                                        1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(tile),
                        );
                    }
                    drop(val_trf_w);
                    drop(shared_w);
                }

                #[unroll]
                for tile in 0..tiles {
                    let merged = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window(
                        device,
                        carry_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            Head
                        ]>(tile),
                        running_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ]>(tile),
                    );
                    let dst = unsafe {
                        out.view_mut().reshape::<Chips, m![
                            { PackedTiles<Rows, KvHeads, N> },
                            { PackSlots<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            { Layout<Rows>::Lanes },
                            KvHeads,
                            Groups,
                            Head
                        ]>()
                    };
                    merged.view().to_hbm_view(
                        &mut device.tdma,
                        dst.tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } =
                                1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                            { PackSlots<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            { Layout<Rows>::Lanes },
                            KvHeads,
                            Groups,
                            Head
                        ]>(tile),
                    );
                }
                return;
            }
        }

        let shared_w0 = if const {
            <Pack<Rows, KvHeads, N> as AxisName>::SIZE == <MaxPack<KvHeads> as AxisName>::SIZE
                && Head::SIZE <= 128
                && Rows::SIZE * Groups::SIZE * Head::SIZE <= 786_432
        } {
            history.shared_window_diff(device, 0)
        } else {
            None
        };
        if let Some((diff0_flag, max_len0)) = shared_w0 {
            if diff0_flag.extent::<m![2]>() == 0 {
                let mut projected_all: DmTensor<
                    bf16,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
                > = DmTensor::new();
                #[unroll]
                for tile in 0..tiles {
                    let proj = project_tile(device, tile);
                    proj.view().to_dm_view(
                        &mut device.tdma,
                        projected_all
                            .view_mut()
                            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } =
                                    1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Head
                            ]>(tile),
                    );
                }
                let mut carry_all: DmTensor<
                    f32,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
                > = DmTensor::new();
                let mut running_all: DmTensor<
                    f32,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
                > = DmTensor::new();
                self.run_packed_shared_window::<Rows, Windows, Source, Chips, N, true>(
                    device,
                    0,
                    &max_len0,
                    (&projected_all, history, bias),
                    (&mut carry_all, &mut running_all),
                );
                for k in 0..rest {
                    let w = k + 1;
                    let run_rest_per_tile = |device: &mut Device,
                                             carry_all: &mut DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
                    >,
                                             running_all: &mut DmTensor<
                        f32,
                        Chips,
                        Cluster<Rows>,
                        PackedSlices<Rows, KvHeads, N>,
                        m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
                    >| {
                        #[unroll]
                        for tile in 0..tiles {
                            let idx = history.prepare_packed(device, w, PackedPass::new(tile));
                            let chunk = history.load_packed(device, &idx);
                            let mut admitted = DmTensor::new();
                            load_bias(device, w, tile, &mut admitted);
                            let mut partial = shard::Partial::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            >::new();
                            let mut lse = shard::Local::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            >::new();
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                                TileRows<Rows, N>,
                                Source::Scalar,
                                _,
                                _,
                                _,
                                _,
                                _,
                            >(
                                device,
                                projected_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                    { PackedTiles<Rows, KvHeads, N> } =
                                        1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Head
                                ]>(tile),
                                chunk
                                    .view()
                                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                                chunk
                                    .view()
                                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                                admitted.view(),
                                partial.view_mut(),
                                lse.view_mut(),
                            );
                            let mut carry = shard::Partial::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            >::new();
                            carry_all
                                .view()
                                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                    { PackedTiles<Rows, KvHeads, N> } =
                                        1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Head
                                ]>(tile)
                                .to_dm_view(&mut device.tdma, carry.view_mut());
                            let mut running = shard::Local::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            >::new();
                            running_all
                                .view()
                                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                    { PackedTiles<Rows, KvHeads, N> } =
                                        1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(tile)
                                .to_dm_view(&mut device.tdma, running.view_mut());
                            let (folded, stat) = <Shards<
                                Rows,
                                KvHeads,
                                Groups,
                                Head,
                                SCALE,
                                N,
                                Chips,
                            > as shard::Partition>::fold(
                                device, &carry, &running, &partial, &lse
                            );
                            folded.view().to_dm_view(
                                &mut device.tdma,
                                carry_all
                                    .view_mut()
                                    .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                        { PackedTiles<Rows, KvHeads, N> } =
                                            1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                        { TileRows<Rows, N> },
                                        Groups,
                                        Head
                                    ]>(tile),
                            );
                            stat.view().to_dm_view(
                                &mut device.tdma,
                                running_all
                                    .view_mut()
                                    .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                        { PackedTiles<Rows, KvHeads, N> } =
                                            1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                                        { TileRows<Rows, N> },
                                        Groups,
                                        1 # 8
                                    ]>(tile),
                            );
                        }
                    };
                    if let Some((diff_w, max_len_w)) = history.shared_window_diff(device, w) {
                        if diff_w.extent::<m![2]>() == 0 {
                            self.run_packed_shared_window::<Rows, Windows, Source, Chips, N, false>(
                                device,
                                w,
                                &max_len_w,
                                (&projected_all, history, bias),
                                (&mut carry_all, &mut running_all),
                            );
                        } else {
                            run_rest_per_tile(device, &mut carry_all, &mut running_all);
                        }
                    } else {
                        run_rest_per_tile(device, &mut carry_all, &mut running_all);
                    }
                }
                #[unroll]
                for tile in 0..tiles {
                    let merged =
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window(
                            device,
                            carry_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } =
                                    1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Head
                            ]>(tile),
                            running_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                                { PackedTiles<Rows, KvHeads, N> } =
                                    1 # ({ PackedTiles<Rows, KvHeads, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile),
                        );
                    // SAFETY: `Rows` splits into `[PackedTiles, PackSlots, TileRows, Lanes]` in order.
                    let dst = unsafe {
                        out.view_mut().reshape::<Chips, m![
                            { PackedTiles<Rows, KvHeads, N> },
                            { PackSlots<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            { Layout<Rows>::Lanes },
                            KvHeads,
                            Groups,
                            Head
                        ]>()
                    };
                    merged.view().to_hbm_view(
                        &mut device.tdma,
                        dst.tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } =
                                1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                            { PackSlots<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            { Layout<Rows>::Lanes },
                            KvHeads,
                            Groups,
                            Head
                        ]>(tile),
                    );
                }
                return;
            }
        }
        if rest == 0 {
            let idx_0 = history.prepare_packed(device, 0, PackedPass::new(0));
            let mut idx_b = history.prepare_packed(device, 0, PackedPass::new(1));
            let mut proj_a = project_tile(device, 0);
            let mut proj_b = project_tile(device, 1);
            let mut chunk_a = history.load_packed(device, &idx_0);
            let mut admitted_a = DmTensor::new();
            load_bias(device, 0, 0, &mut admitted_a);
            let mut chunk_b = history.load_packed(device, &idx_b);
            let mut admitted_b = DmTensor::new();
            load_bias(device, 0, 1, &mut admitted_b);
            let pairs = tiles / 2;
            #[unroll]
            for pair in 0..pairs - 1 {
                let (a, b) = (2 * pair, 2 * pair + 1);
                let mut carry_a =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                let mut run_a =
                    shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                    TileRows<Rows, N>, Source::Scalar,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    proj_a.view(),
                    chunk_a
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk_a
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    admitted_a.view(),
                    carry_a.view_mut(),
                    run_a.view_mut(),
                );
                let idx_n = history.prepare_packed(device, 0, PackedPass::new(b + 1));
                idx_b = history.prepare_packed(device, 0, PackedPass::new(b + 2));
                let next_chunk_a = history.load_packed(device, &idx_n);
                let mut next_admitted_a = DmTensor::new();
                load_bias(device, 0, b + 1, &mut next_admitted_a);
                let mut carry_b =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                let mut run_b =
                    shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                    TileRows<Rows, N>, Source::Scalar,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    proj_b.view(),
                    chunk_b
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk_b
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    admitted_b.view(),
                    carry_b.view_mut(),
                    run_b.view_mut(),
                );
                store_merged(device, out, a, &carry_a, &run_a);
                store_merged(device, out, b, &carry_b, &run_b);
                let next_proj_a = project_tile(device, b + 1);
                let next_proj_b = project_tile(device, b + 2);
                let next_chunk_b = history.load_packed(device, &idx_b);
                let mut next_admitted_b = DmTensor::new();
                load_bias(device, 0, b + 2, &mut next_admitted_b);
                proj_a = next_proj_a;
                proj_b = next_proj_b;
                chunk_a = next_chunk_a;
                chunk_b = next_chunk_b;
                admitted_a = next_admitted_a;
                admitted_b = next_admitted_b;
            }
            let (a, b) = (tiles - 2, tiles - 1);
            let mut carry_a =
                shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut run_a =
                shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                TileRows<Rows, N>,
                Source::Scalar,
                _,
                _,
                _,
                _,
                _,
            >(
                device,
                proj_a.view(),
                chunk_a
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                chunk_a
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                admitted_a.view(),
                carry_a.view_mut(),
                run_a.view_mut(),
            );
            let mut carry_b =
                shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut run_b =
                shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                TileRows<Rows, N>,
                Source::Scalar,
                _,
                _,
                _,
                _,
                _,
            >(
                device,
                proj_b.view(),
                chunk_b
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                chunk_b
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                admitted_b.view(),
                carry_b.view_mut(),
                run_b.view_mut(),
            );
            store_merged(device, out, a, &carry_a, &run_a);
            store_merged(device, out, b, &carry_b, &run_b);
            return;
        }
        let attend_tile = |device: &mut Device,
                           proj: &DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        >,
                           chunk: &PackedChunk<Rows, KvHeads, Head, N, Chips, Source::Scalar>,
                           admitted: &DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Cache % 64],
        >,
                           carry: &mut shard::Partial<
            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
        >,
                           running: &mut shard::Local<
            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
        >| {
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                TileRows<Rows, N>,
                Source::Scalar,
                _,
                _,
                _,
                _,
                _,
            >(
                device,
                proj.view(),
                chunk
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                chunk
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                admitted.view(),
                carry.view_mut(),
                running.view_mut(),
            );
        };
        let attend_and_fold = |device: &mut Device,
                               proj: &DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        >,
                               chunk: &PackedChunk<
            Rows,
            KvHeads,
            Head,
            N,
            Chips,
            Source::Scalar,
        >,
                               admitted: &DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Cache % 64],
        >,
                               carry: &mut shard::Partial<
            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
        >,
                               running: &mut shard::Local<
            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
        >| {
            if const { <PackedTiles<Rows, KvHeads, N> as M>::SIZE <= 4 } {
                let (folded, stat) =
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_fold(
                        device,
                        proj.view(),
                        chunk
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                        chunk
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                        admitted.view(),
                        carry,
                        running,
                    );
                *carry = folded;
                *running = stat;
            } else {
                let mut part =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                let mut lse =
                    shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                attend_tile(device, proj, chunk, admitted, &mut part, &mut lse);
                let (folded, stat) =
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold(
                        device, carry, running, &part, &lse,
                    );
                *carry = folded;
                *running = stat;
            }
        };

        let active_tiles = if const { Windows::SIZE > 4 } {
            if let Some(val) = history.active_rest_tiles(device) {
                val.extent::<m![{ Symbol<ActiveTileBound<Rows, KvHeads, N>> }]>()
            } else {
                tiles
            }
        } else {
            tiles
        };

        if const { <PackedTiles<Rows, KvHeads, N> as M>::SIZE.is_multiple_of(4) } {
            if rest > 0 && active_tiles == tiles {
                if let Some((from_val, rest_val)) = history.shared_prefix_plan(device, rest) {
                    let shared_from =
                        from_val.extent::<m![{ Symbol<ActiveTileBound<Rows, KvHeads, N>> }]>();
                    let shared_rest = rest_val.extent::<m![Windows]>();
                    if shared_from + 2 <= tiles {
                        let effective_rest = if shared_rest == 0 { rest } else { shared_rest };
                        type SharedHalf<Head> = m![KeyValue = 1 # 2, Cache % 64, Head];
                        type TileWeight<Rows, KvHeads, Groups, const N: usize, Chips> = DmTensor<
                            bf16,
                            Chips,
                            Cluster<Rows>,
                            PackedSlices<Rows, KvHeads, N>,
                            m![{ TileRows<Rows, N> }, Groups, Cache % 64],
                        >;
                        type TileProj<Rows, KvHeads, Groups, Head, const N: usize, Chips> =
                            DmTensor<
                                bf16,
                                Chips,
                                Cluster<Rows>,
                                PackedSlices<Rows, KvHeads, N>,
                                m![{ TileRows<Rows, N> }, Groups, Head],
                            >;
                        let phase_a_one = |device: &mut Device,
                                           proj: &TileProj<
                            Rows,
                            KvHeads,
                            Groups,
                            Head,
                            N,
                            Chips,
                        >,
                                           key_trf: &shard::SharedKeyTrf<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >,
                                           admitted: &DmTensor<
                            f32,
                            Chips,
                            Cluster<Rows>,
                            PackedSlices<Rows, KvHeads, N>,
                            m![{ TileRows<Rows, N> }, Cache % 64],
                        >|
                         -> (
                            TileWeight<Rows, KvHeads, Groups, N, Chips>,
                            shard::Local<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>,
                            shard::Local<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>,
                        ) {
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::qk_softmax_shared_owned::<
                            TileRows<Rows, N>,
                            _,
                            _,
                        >(device, proj.view(), key_trf, admitted.view())
                        };
                        let phase_b_init = |device: &mut Device,
                                            wt: &TileWeight<Rows, KvHeads, Groups, N, Chips>,
                                            sum: &shard::Local<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >,
                                            val_trf: &shard::SharedValTrf<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >|
                         -> shard::Partial<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        > {
                            let mut carry = shard::Partial::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            >::new();
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                            TileRows<Rows, N>,
                            _,
                            _,
                            _,
                        >(device, wt.view(), sum.view(), val_trf, carry.view_mut());
                            carry
                        };
                        let phase_b_fold = |device: &mut Device,
                                            wt: &TileWeight<Rows, KvHeads, Groups, N, Chips>,
                                            sum: &shard::Local<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >,
                                            lse: &shard::Local<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >,
                                            val_trf: &shard::SharedValTrf<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >,
                                            carry: &mut shard::Partial<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >,
                                            run: &mut shard::Local<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >| {
                            let (folded, stat) = <Shards<
                                Rows,
                                KvHeads,
                                Groups,
                                Head,
                                SCALE,
                                N,
                                Chips,
                            > as shard::Partition>::weighted_sum_fold_shared(
                                device,
                                wt.view(),
                                sum,
                                lse,
                                val_trf,
                                carry,
                                run,
                            );
                            *carry = folded;
                            *run = stat;
                        };

                        let shared_lengths =
                            history.shared_window_lengths(device, effective_rest + 1, shared_from);
                        type Grps<Rows, KvHeads, const N: usize> =
                            Symbol<SharedGroupCount<Rows, KvHeads, N>>;
                        type Sga<Rows, KvHeads, const N: usize> =
                            Symbol<SharedGrpAxis<Rows, KvHeads, N>>;
                        type GrpCount<Rows, KvHeads, const N: usize> =
                            m![{ Sga<Rows, KvHeads, N> }, { TileRows<Rows, N> }];
                        if const {
                            QPack::<Rows, KvHeads>::SIZE == MaxPack::<KvHeads>::SIZE
                                && QGrps::<Rows, KvHeads>::SIZE
                                    * QRow8::SIZE
                                    * QPack::<Rows, KvHeads>::SIZE
                                    * <Layout<Rows>::Lanes as M>::SIZE
                                    == Rows::SIZE
                                && Groups::SIZE.is_multiple_of(2)
                                && Groups::SIZE <= 8
                                && Groups::SIZE * Head::SIZE * 8 * 2 <= 32_768
                                && Groups::SIZE * 64 * 8 * 2 <= 32_768
                                && Head::SIZE.is_multiple_of(32)
                                && MaxPack::<KvHeads>::SIZE * 4 <= 256
                                && <Layout<Rows>::Lanes as M>::SIZE == 8
                        } {
                            type QShards<Rows, KvHeads, Groups, Head, const SCALE: usize, Chips> =
                                SharedOnlineShards<Rows, KvHeads, Groups, Head, SCALE, Chips>;
                            type MShards<Rows, KvHeads, Groups, Head, const SCALE: usize, Chips> =
                                SharedMergeShards<Rows, KvHeads, Groups, Head, SCALE, Chips>;
                            type Qg<Rows, KvHeads> = Symbol<QGrps<Rows, KvHeads>>;
                            type Qp<Rows, KvHeads> = Symbol<QPack<Rows, KvHeads>>;
                            let ring_size = 4usize;
                            let load_bias_online = |device: &mut Device,
                                                    at: usize,
                                                    mb: usize,
                                                    admitted: &mut DmTensor<
                                f32,
                                Chips,
                                Cluster<Rows>,
                                SharedOnlineSlices<Rows, KvHeads>,
                                m![QRow8, Cache % 64],
                            >| {
                                // SAFETY: `Rows == QGrps * QRow8 * QPack * Lanes`.
                                unsafe {
                                    bias.view().reshape::<Chips, m![
                                        { Qg<Rows, KvHeads> },
                                        QRow8,
                                        { Qp<Rows, KvHeads> },
                                        { Layout<Rows>::Lanes },
                                        Windows,
                                        Cache
                                    ]>()
                                }
                                .tile::<m![Windows], 1, m![
                                    { Qg<Rows, KvHeads> },
                                    QRow8,
                                    { Qp<Rows, KvHeads> },
                                    { Layout<Rows>::Lanes },
                                    Windows = 1 # Windows,
                                    Cache
                                ]>(at)
                                .tile::<m![{ Qg<Rows, KvHeads> }], 1, m![
                                    { Qg<Rows, KvHeads> } = 1 # ({ Qg<Rows, KvHeads> }),
                                    QRow8,
                                    { Qp<Rows, KvHeads> },
                                    { Layout<Rows>::Lanes },
                                    Windows = 1 # Windows,
                                    Cache
                                ]>(mb)
                                .to_dm_view(&mut device.tdma, admitted.view_mut());
                            };
                            for mb in 0..QGrps::<Rows, KvHeads>::SIZE {
                                let mut staged_mb: DmTensor<
                                    bf16,
                                    Chips,
                                    Cluster<Rows>,
                                    SharedMergeMerged<Rows, KvHeads>,
                                    m![QRow8, Groups, Head],
                                > = DmTensor::new();
                                // SAFETY: `Rows == QGrps * QRow8 * QPack * Lanes`.
                                unsafe {
                                    query.clone().reshape::<Chips, m![
                                        { Qg<Rows, KvHeads> },
                                        QRow8,
                                        { Qp<Rows, KvHeads> },
                                        { Layout<Rows>::Lanes },
                                        KvHeads,
                                        Groups,
                                        Head
                                    ]>()
                                }
                                .tile::<m![{ Qg<Rows, KvHeads> }], 1, m![
                                    { Qg<Rows, KvHeads> } = 1 # ({ Qg<Rows, KvHeads> }),
                                    QRow8,
                                    { Qp<Rows, KvHeads> },
                                    { Layout<Rows>::Lanes },
                                    KvHeads,
                                    Groups,
                                    Head
                                ]>(mb)
                                .to_dm_view(&mut device.tdma, staged_mb.view_mut());
                                let proj_merge: DmTensor<
                                    bf16,
                                    Chips,
                                    Cluster<Rows>,
                                    SharedMergeSlices<Rows, KvHeads>,
                                    m![QRow8, Groups, Head],
                                > = device
                                    .sub
                                    .begin(staged_mb.view())
                                    .fetch::<m![QRow8, Groups, Head / 16], m![Head % 16]>()
                                    .switch::<SharedMergeSlices<Rows, KvHeads>, m![
                                        QRow8,
                                        Groups,
                                        Head / 16
                                    ]>(SwitchConfig::CustomBroadcast {
                                        ring_size: 8,
                                    })
                                    .collect::<m![QRow8, Groups, Head / 16], m![Head % 16]>()
                                    .commit_trim::<m![Head % 16]>()
                                    .commit();
                                drop(staged_mb);
                                let q_trf: shard::QStatTrf<
                                    QShards<Rows, KvHeads, Groups, Head, SCALE, Chips>,
                                    QRow8,
                                > = device
                                    .sub
                                    .begin(proj_merge.view())
                                    .fetch::<m![QRow8, Groups, Head / 16], m![Head % 16]>()
                                    .switch::<
                                        SharedOnlineSlices<Rows, KvHeads>,
                                        m![QRow8, Groups, Head / 16],
                                    >(SwitchConfig::Transpose {
                                        slice1: ring_size,
                                        slice0: 8,
                                    })
                                    .collect::<m![QRow8, Groups, Head / 16], m![Head % 16]>()
                                    .to_trf();
                                drop(proj_merge);

                                let shared0 =
                                    history.load_shared_single_at(device, 0, &shared_lengths);
                                let mut ad0 = DmTensor::new();
                                load_bias_online(device, 0, mb, &mut ad0);
                                let mut shared_cur =
                                    history.load_shared_single_at(device, 1, &shared_lengths);
                                let mut ad_cur = DmTensor::new();
                                load_bias_online(device, 1, mb, &mut ad_cur);
                                let (mut o_acc, mut m_acc, mut l_acc) = <QShards<
                                    Rows,
                                    KvHeads,
                                    Groups,
                                    Head,
                                    SCALE,
                                    Chips,
                                > as shard::Partition>::shared_qstat_first::<
                                    QRow8,
                                    _,
                                    _,
                                    _,
                                    _,
                                >(
                                    device,
                                    &q_trf,
                                    shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                                    shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                                    ad0.view(),
                                    ring_size,
                                );
                                drop(shared0);
                                drop(ad0);

                                type OnlineBias<Rows, KvHeads, Chips> = DmTensor<
                                    f32,
                                    Chips,
                                    Cluster<Rows>,
                                    SharedOnlineSlices<Rows, KvHeads>,
                                    m![QRow8, Cache % 64],
                                >;
                                let step_qstat = |device: &mut Device,
                                                  next_w: usize,
                                                  cur: SharedSingleKv<
                                    Rows,
                                    KvHeads,
                                    Head,
                                    Chips,
                                    bf16,
                                >,
                                                  cur_ad: OnlineBias<Rows, KvHeads, Chips>,
                                                  o_acc: &mut shard::QStatOut<
                                    QShards<Rows, KvHeads, Groups, Head, SCALE, Chips>,
                                    QRow8,
                                >,
                                                  m_acc: &mut shard::QStatStat<
                                    QShards<Rows, KvHeads, Groups, Head, SCALE, Chips>,
                                    QRow8,
                                >,
                                                  l_acc: &mut shard::QStatPad<
                                    QShards<Rows, KvHeads, Groups, Head, SCALE, Chips>,
                                    QRow8,
                                >|
                                 -> (
                                    SharedSingleKv<Rows, KvHeads, Head, Chips, bf16>,
                                    OnlineBias<Rows, KvHeads, Chips>,
                                ) {
                                    let next = history.load_shared_single_at(
                                        device,
                                        next_w,
                                        &shared_lengths,
                                    );
                                    let mut next_ad = DmTensor::new();
                                    load_bias_online(device, next_w, mb, &mut next_ad);
                                    <QShards<Rows, KvHeads, Groups, Head, SCALE, Chips> as shard::Partition>::shared_qstat_next::<
                                        QRow8,
                                        _,
                                        _,
                                        _,
                                        _,
                                    >(
                                        device,
                                        &q_trf,
                                        cur.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                                        cur.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                                        cur_ad.view(),
                                        ring_size,
                                        o_acc,
                                        m_acc,
                                        l_acc,
                                    );
                                    drop(cur);
                                    drop(cur_ad);
                                    (next, next_ad)
                                };

                                let mid_pairs = (effective_rest - 1) / 2;
                                for p in 0..mid_pairs {
                                    let w_b = 2 * p + 2;
                                    let (shared_next, ad_next) = step_qstat(
                                        device, w_b, shared_cur, ad_cur, &mut o_acc, &mut m_acc,
                                        &mut l_acc,
                                    );
                                    (shared_cur, ad_cur) = step_qstat(
                                        device,
                                        w_b + 1,
                                        shared_next,
                                        ad_next,
                                        &mut o_acc,
                                        &mut m_acc,
                                        &mut l_acc,
                                    );
                                }
                                if (effective_rest - 1) % 2 == 1 {
                                    let (last_s, last_a) = step_qstat(
                                        device,
                                        effective_rest,
                                        shared_cur,
                                        ad_cur,
                                        &mut o_acc,
                                        &mut m_acc,
                                        &mut l_acc,
                                    );
                                    <QShards<Rows, KvHeads, Groups, Head, SCALE, Chips> as shard::Partition>::shared_qstat_next::<
                                        QRow8,
                                        _,
                                        _,
                                        _,
                                        _,
                                    >(
                                        device,
                                        &q_trf,
                                        last_s.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                                        last_s.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                                        last_a.view(),
                                        ring_size,
                                        &mut o_acc,
                                        &mut m_acc,
                                        &mut l_acc,
                                    );
                                    drop(last_s);
                                    drop(last_a);
                                } else {
                                    <QShards<Rows, KvHeads, Groups, Head, SCALE, Chips> as shard::Partition>::shared_qstat_next::<
                                        QRow8,
                                        _,
                                        _,
                                        _,
                                        _,
                                    >(
                                        device,
                                        &q_trf,
                                        shared_cur.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                                        shared_cur.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                                        ad_cur.view(),
                                        ring_size,
                                        &mut o_acc,
                                        &mut m_acc,
                                        &mut l_acc,
                                    );
                                    drop(shared_cur);
                                    drop(ad_cur);
                                }
                                drop(q_trf);

                                let o_merge: shard::Partial<
                                    MShards<Rows, KvHeads, Groups, Head, SCALE, Chips>,
                                    m![QRow8],
                                > = device
                                    .main
                                    .begin(o_acc.view())
                                    .fetch::<m![QRow8, Groups, Head / 8], m![Head % 8]>()
                                    .switch::<
                                        SharedMergeSlices<Rows, KvHeads>,
                                        m![QRow8, Groups, Head / 8],
                                    >(SwitchConfig::Transpose {
                                        slice1: 8,
                                        slice0: ring_size,
                                    })
                                    .collect::<m![QRow8, Groups, Head / 8], m![Head % 8]>()
                                    .commit_trim::<m![Head % 8]>()
                                    .commit();
                                drop(o_acc);
                                let m_pad: DmTensor<
                                    f32,
                                    Chips,
                                    Cluster<Rows>,
                                    SharedOnlineSlices<Rows, KvHeads>,
                                    m![Groups, QRow8, 1 # 8],
                                > = device
                                    .main
                                    .begin(m_acc.view())
                                    .fetch::<m![Groups, 1], m![QRow8]>()
                                    .collect::<m![Groups, 1], m![QRow8]>()
                                    .transpose::<m![Groups, QRow8], m![1 # 8]>()
                                    .commit_trim::<m![1 # 8]>()
                                    .commit();
                                drop(m_acc);
                                let m_merge: shard::Local<
                                    MShards<Rows, KvHeads, Groups, Head, SCALE, Chips>,
                                    m![QRow8],
                                > = device
                                    .main
                                    .begin(m_pad.view())
                                    .fetch::<m![QRow8, Groups], m![1 # 8]>()
                                    .switch::<SharedMergeSlices<Rows, KvHeads>, m![QRow8, Groups]>(
                                        SwitchConfig::Transpose {
                                            slice1: 8,
                                            slice0: ring_size,
                                        },
                                    )
                                    .collect::<m![QRow8, Groups], m![1 # 8]>()
                                    .commit_trim::<m![1 # 8]>()
                                    .commit();
                                drop(m_pad);
                                let l_merge: shard::Local<
                                    MShards<Rows, KvHeads, Groups, Head, SCALE, Chips>,
                                    m![QRow8],
                                > = device
                                    .main
                                    .begin(l_acc.view())
                                    .fetch::<m![QRow8, Groups], m![1 # 8]>()
                                    .switch::<SharedMergeSlices<Rows, KvHeads>, m![QRow8, Groups]>(
                                        SwitchConfig::Transpose {
                                            slice1: 8,
                                            slice0: ring_size,
                                        },
                                    )
                                    .collect::<m![QRow8, Groups], m![1 # 8]>()
                                    .commit_trim::<m![1 # 8]>()
                                    .commit();
                                drop(l_acc);
                                let merged = <MShards<
                                    Rows,
                                    KvHeads,
                                    Groups,
                                    Head,
                                    SCALE,
                                    Chips,
                                > as shard::Partition>::merge_online_count::<m![QRow8]>(
                                    device, o_merge, m_merge, l_merge,
                                );
                                // SAFETY: `Rows == QGrps * QRow8 * QPack * Lanes`.
                                let dst = unsafe {
                                    out.view_mut().reshape::<Chips, m![
                                        { Qg<Rows, KvHeads> },
                                        QRow8,
                                        { Qp<Rows, KvHeads> },
                                        { Layout<Rows>::Lanes },
                                        KvHeads,
                                        Groups,
                                        Head
                                    ]>()
                                };
                                merged.view().to_hbm_view(
                                    &mut device.tdma,
                                    dst.tile::<m![{ Qg<Rows, KvHeads> }], 1, m![
                                        { Qg<Rows, KvHeads> } = 1 #{!} ({ Qg<Rows, KvHeads> }),
                                        QRow8,
                                        { Qp<Rows, KvHeads> },
                                        { Layout<Rows>::Lanes },
                                        KvHeads,
                                        Groups,
                                        Head
                                    ]>(mb),
                                );
                            }
                        } else if const {
                            <GrpCount<Rows, KvHeads, N> as M>::SIZE * 64 * 4 <= 4096
                                && <GrpCount<Rows, KvHeads, N> as M>::SIZE * Groups::SIZE * 32
                                    <= 2048
                        } {
                            let load_bias_grp = |device: &mut Device,
                                                 at: usize,
                                                 mb: usize,
                                                 admitted: &mut DmTensor<
                                f32,
                                Chips,
                                Cluster<Rows>,
                                PackedSlices<Rows, KvHeads, N>,
                                m![{ Sga<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Cache % 64],
                            >| {
                                // SAFETY: `Rows == Grps * Sga * PackSlots * TileRows * Lanes`.
                                unsafe {
                                    bias.view().reshape::<Chips, m![
                                        { Grps<Rows, KvHeads, N> },
                                        { Sga<Rows, KvHeads, N> },
                                        { PackSlots<Rows, KvHeads, N> },
                                        { TileRows<Rows, N> },
                                        { Layout<Rows>::Lanes },
                                        Windows,
                                        Cache
                                    ]>()
                                }
                                .tile::<m![Windows], 1, m![
                                    { Grps<Rows, KvHeads, N> },
                                    { Sga<Rows, KvHeads, N> },
                                    { PackSlots<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    { Layout<Rows>::Lanes },
                                    Windows = 1 # Windows,
                                    Cache
                                ]>(at)
                                .tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { PackSlots<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    { Layout<Rows>::Lanes },
                                    Windows = 1 # Windows,
                                    Cache
                                ]>(mb)
                                .to_dm_view(&mut device.tdma, admitted.view_mut());
                            };
                            for mb in 0..tiles / 4 {
                                let mut staged_mb: DmTensor<
                                    bf16,
                                    Chips,
                                    Cluster<Rows>,
                                    PackedMerged<Rows, KvHeads, N>,
                                    m![{ Sga<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
                                > = DmTensor::new();
                                // SAFETY: `Rows == Grps * Sga * PackSlots * TileRows * Lanes`.
                                unsafe {
                                    query.clone().reshape::<Chips, m![
                                        { Grps<Rows, KvHeads, N> },
                                        { Sga<Rows, KvHeads, N> },
                                        { PackSlots<Rows, KvHeads, N> },
                                        { TileRows<Rows, N> },
                                        { Layout<Rows>::Lanes },
                                        KvHeads,
                                        Groups,
                                        Head
                                    ]>()
                                }
                                .tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 # ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { PackSlots<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    { Layout<Rows>::Lanes },
                                    KvHeads,
                                    Groups,
                                    Head
                                ]>(mb)
                                .to_dm_view(&mut device.tdma, staged_mb.view_mut());
                                let proj_mb: DmTensor<
                                    bf16,
                                    Chips,
                                    Cluster<Rows>,
                                    PackedSlices<Rows, KvHeads, N>,
                                    m![{ Sga<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
                                > = device
                                    .sub
                                    .begin(staged_mb.view())
                                    .fetch::<m![
                                        { Sga<Rows, KvHeads, N> },
                                        { TileRows<Rows, N> },
                                        Groups,
                                        Head / 16
                                    ], m![Head % 16]>()
                                    .switch::<PackedSlices<Rows, KvHeads, N>, m![
                                        { Sga<Rows, KvHeads, N> },
                                        { TileRows<Rows, N> },
                                        Groups,
                                        Head / 16
                                    ]>(
                                        SwitchConfig::CustomBroadcast { ring_size: 8 }
                                    )
                                    .collect::<m![
                                        { Sga<Rows, KvHeads, N> },
                                        { TileRows<Rows, N> },
                                        Groups,
                                        Head / 16
                                    ], m![Head % 16]>()
                                    .commit_trim::<m![Head % 16]>()
                                    .commit();
                                drop(staged_mb);

                                let shared0 = history.load_shared_suffix_window_at(
                                    device,
                                    0,
                                    &shared_lengths,
                                );
                                let key_trf0 = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                                device,
                                shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                            );
                                let val_t0 = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::transpose_shared_val(
                                device,
                                shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                            );
                                drop(shared0);
                                let mut ad0 = DmTensor::new();
                                load_bias_grp(device, 0, mb, &mut ad0);
                                let mut shared_cur = history.load_shared_suffix_window_at(
                                    device,
                                    1,
                                    &shared_lengths,
                                );
                                let (mut o_acc, mut m_acc, mut l_acc) = <Shards<
                                    Rows,
                                    KvHeads,
                                    Groups,
                                    Head,
                                    SCALE,
                                    N,
                                    Chips,
                                > as shard::Partition>::shared_online_first::<
                                    GrpCount<Rows, KvHeads, N>,
                                    _,
                                    _,
                                >(
                                    device,
                                    proj_mb.view(),
                                    key_trf0,
                                    val_t0,
                                    ad0.view(),
                                );
                                drop(ad0);

                                let step_online = |device: &mut Device,
                                                   w: usize,
                                                   next_w: usize,
                                                   cur: SharedChunk<
                                    Rows,
                                    KvHeads,
                                    Head,
                                    N,
                                    Chips,
                                    Source::Scalar,
                                >,
                                                   o_acc: &mut shard::Partial<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                    GrpCount<Rows, KvHeads, N>,
                                >,
                                                   m_acc: &mut shard::Local<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                    GrpCount<Rows, KvHeads, N>,
                                >,
                                                   l_acc: &mut shard::Local<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                    GrpCount<Rows, KvHeads, N>,
                                >|
                                 -> SharedChunk<
                                    Rows,
                                    KvHeads,
                                    Head,
                                    N,
                                    Chips,
                                    Source::Scalar,
                                > {
                                    let key = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                                    device,
                                    cur.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                                );
                                    let val_t = <Shards<
                                        Rows,
                                        KvHeads,
                                        Groups,
                                        Head,
                                        SCALE,
                                        N,
                                        Chips,
                                    > as shard::Partition>::transpose_shared_val(
                                        device,
                                        cur.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                                    );
                                    drop(cur);
                                    let mut ad = DmTensor::new();
                                    load_bias_grp(device, w, mb, &mut ad);
                                    let next = history.load_shared_suffix_window_at(
                                        device,
                                        next_w,
                                        &shared_lengths,
                                    );
                                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::shared_online_next::<
                                    GrpCount<Rows, KvHeads, N>,
                                    _,
                                    _,
                                >(device, proj_mb.view(), key, val_t, ad.view(), o_acc, m_acc, l_acc);
                                    drop(ad);
                                    next
                                };

                                let mid_pairs = (effective_rest - 1) / 2;
                                for p in 0..mid_pairs {
                                    let w_a = 2 * p + 1;
                                    let w_b = 2 * p + 2;
                                    let shared_next = step_online(
                                        device, w_a, w_b, shared_cur, &mut o_acc, &mut m_acc,
                                        &mut l_acc,
                                    );
                                    shared_cur = step_online(
                                        device,
                                        w_b,
                                        w_b + 1,
                                        shared_next,
                                        &mut o_acc,
                                        &mut m_acc,
                                        &mut l_acc,
                                    );
                                }
                                if (effective_rest - 1) % 2 == 1 {
                                    shared_cur = step_online(
                                        device,
                                        effective_rest - 1,
                                        effective_rest,
                                        shared_cur,
                                        &mut o_acc,
                                        &mut m_acc,
                                        &mut l_acc,
                                    );
                                }
                                let w_last = effective_rest;
                                let key_last = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                                device,
                                shared_cur.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                            );
                                let val_t_last = <Shards<
                                    Rows,
                                    KvHeads,
                                    Groups,
                                    Head,
                                    SCALE,
                                    N,
                                    Chips,
                                > as shard::Partition>::transpose_shared_val(
                                    device,
                                    shared_cur
                                        .view()
                                        .tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                                );
                                drop(shared_cur);
                                let mut ad_last = DmTensor::new();
                                load_bias_grp(device, w_last, mb, &mut ad_last);
                                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::shared_online_next::<
                                GrpCount<Rows, KvHeads, N>,
                                _,
                                _,
                            >(
                                device,
                                proj_mb.view(),
                                key_last,
                                val_t_last,
                                ad_last.view(),
                                &mut o_acc,
                                &mut m_acc,
                                &mut l_acc,
                            );
                                drop(ad_last);
                                drop(proj_mb);
                                let merged = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_online_count::<
                                GrpCount<Rows, KvHeads, N>,
                            >(device, o_acc, m_acc, l_acc);
                                // SAFETY: `Rows == Grps * Sga * PackSlots * TileRows * Lanes`.
                                let dst = unsafe {
                                    out.view_mut().reshape::<Chips, m![
                                        { Grps<Rows, KvHeads, N> },
                                        { Sga<Rows, KvHeads, N> },
                                        { PackSlots<Rows, KvHeads, N> },
                                        { TileRows<Rows, N> },
                                        { Layout<Rows>::Lanes },
                                        KvHeads,
                                        Groups,
                                        Head
                                    ]>()
                                };
                                merged.view().to_hbm_view(
                                &mut device.tdma,
                                dst.tile::<m![{ Grps<Rows, KvHeads, N> }], 1, m![
                                    { Grps<Rows, KvHeads, N> } = 1 #{!} ({ Grps<Rows, KvHeads, N> }),
                                    { Sga<Rows, KvHeads, N> },
                                    { PackSlots<Rows, KvHeads, N> },
                                    { TileRows<Rows, N> },
                                    { Layout<Rows>::Lanes },
                                    KvHeads,
                                    Groups,
                                    Head
                                ]>(mb),
                            );
                            }
                        } else {
                            for mb in 0..tiles / 4 {
                                let (t0, t1, t2, t3) = (4 * mb, 4 * mb + 1, 4 * mb + 2, 4 * mb + 3);
                                let proj0 = project_tile(device, t0);
                                let proj1 = project_tile(device, t1);
                                let proj2 = project_tile(device, t2);
                                let proj3 = project_tile(device, t3);

                                let shared0 = history.load_shared_suffix_window_at(
                                    device,
                                    0,
                                    &shared_lengths,
                                );
                                let key_trf0 = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                                device,
                                shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                            );
                                let val_t0 = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::transpose_shared_val(
                                device,
                                shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                            );
                                drop(shared0);
                                let mut ad0 = DmTensor::new();
                                load_bias(device, 0, t0, &mut ad0);
                                let mut ad1 = DmTensor::new();
                                load_bias(device, 0, t1, &mut ad1);
                                let mut ad2 = DmTensor::new();
                                load_bias(device, 0, t2, &mut ad2);
                                let mut ad3 = DmTensor::new();
                                load_bias(device, 0, t3, &mut ad3);
                                let mut shared_cur = history.load_shared_suffix_window_at(
                                    device,
                                    1,
                                    &shared_lengths,
                                );
                                let (wt0, sum0, mut run0) =
                                    phase_a_one(device, &proj0, &key_trf0, &ad0);
                                let (wt1, sum1, mut run1) =
                                    phase_a_one(device, &proj1, &key_trf0, &ad1);
                                let (wt2, sum2, mut run2) =
                                    phase_a_one(device, &proj2, &key_trf0, &ad2);
                                let (wt3, sum3, mut run3) =
                                    phase_a_one(device, &proj3, &key_trf0, &ad3);
                                drop(key_trf0);
                                let val_trf0 = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val_trf(
                                device,
                                &val_t0,
                            );
                                drop(val_t0);
                                let mut carry0 = phase_b_init(device, &wt0, &sum0, &val_trf0);
                                let mut carry1 = phase_b_init(device, &wt1, &sum1, &val_trf0);
                                let mut carry2 = phase_b_init(device, &wt2, &sum2, &val_trf0);
                                let mut carry3 = phase_b_init(device, &wt3, &sum3, &val_trf0);
                                drop(val_trf0);
                                drop((wt0, wt1, wt2, wt3, sum0, sum1, sum2, sum3));

                                let step_prefetch = |device: &mut Device,
                                                     w: usize,
                                                     next_w: usize,
                                                     cur: SharedChunk<
                                    Rows,
                                    KvHeads,
                                    Head,
                                    N,
                                    Chips,
                                    Source::Scalar,
                                >,
                                                     carry0: &mut shard::Partial<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                >,
                                                     run0: &mut shard::Local<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                >,
                                                     carry1: &mut shard::Partial<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                >,
                                                     run1: &mut shard::Local<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                >,
                                                     carry2: &mut shard::Partial<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                >,
                                                     run2: &mut shard::Local<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                >,
                                                     carry3: &mut shard::Partial<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                >,
                                                     run3: &mut shard::Local<
                                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                                >|
                                 -> SharedChunk<
                                    Rows,
                                    KvHeads,
                                    Head,
                                    N,
                                    Chips,
                                    Source::Scalar,
                                > {
                                    let key = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                                    device,
                                    cur.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                                );
                                    let val_t = <Shards<
                                        Rows,
                                        KvHeads,
                                        Groups,
                                        Head,
                                        SCALE,
                                        N,
                                        Chips,
                                    > as shard::Partition>::transpose_shared_val(
                                        device,
                                        cur.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                                    );
                                    drop(cur);
                                    let mut ad0 = DmTensor::new();
                                    load_bias(device, w, t0, &mut ad0);
                                    let mut ad1 = DmTensor::new();
                                    load_bias(device, w, t1, &mut ad1);
                                    let mut ad2 = DmTensor::new();
                                    load_bias(device, w, t2, &mut ad2);
                                    let mut ad3 = DmTensor::new();
                                    load_bias(device, w, t3, &mut ad3);
                                    let next = history.load_shared_suffix_window_at(
                                        device,
                                        next_w,
                                        &shared_lengths,
                                    );
                                    let (wt0, sum0, lse0) = phase_a_one(device, &proj0, &key, &ad0);
                                    let (wt1, sum1, lse1) = phase_a_one(device, &proj1, &key, &ad1);
                                    let (wt2, sum2, lse2) = phase_a_one(device, &proj2, &key, &ad2);
                                    let (wt3, sum3, lse3) = phase_a_one(device, &proj3, &key, &ad3);
                                    drop(key);
                                    let val = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val_trf(
                                    device,
                                    &val_t,
                                );
                                    drop(val_t);
                                    phase_b_fold(device, &wt0, &sum0, &lse0, &val, carry0, run0);
                                    phase_b_fold(device, &wt1, &sum1, &lse1, &val, carry1, run1);
                                    phase_b_fold(device, &wt2, &sum2, &lse2, &val, carry2, run2);
                                    phase_b_fold(device, &wt3, &sum3, &lse3, &val, carry3, run3);
                                    next
                                };

                                let mid_pairs = (effective_rest - 1) / 2;
                                for p in 0..mid_pairs {
                                    let w_a = 2 * p + 1;
                                    let w_b = 2 * p + 2;
                                    let shared_next = step_prefetch(
                                        device,
                                        w_a,
                                        w_b,
                                        shared_cur,
                                        &mut carry0,
                                        &mut run0,
                                        &mut carry1,
                                        &mut run1,
                                        &mut carry2,
                                        &mut run2,
                                        &mut carry3,
                                        &mut run3,
                                    );
                                    shared_cur = step_prefetch(
                                        device,
                                        w_b,
                                        w_b + 1,
                                        shared_next,
                                        &mut carry0,
                                        &mut run0,
                                        &mut carry1,
                                        &mut run1,
                                        &mut carry2,
                                        &mut run2,
                                        &mut carry3,
                                        &mut run3,
                                    );
                                }
                                if (effective_rest - 1) % 2 == 1 {
                                    shared_cur = step_prefetch(
                                        device,
                                        effective_rest - 1,
                                        effective_rest,
                                        shared_cur,
                                        &mut carry0,
                                        &mut run0,
                                        &mut carry1,
                                        &mut run1,
                                        &mut carry2,
                                        &mut run2,
                                        &mut carry3,
                                        &mut run3,
                                    );
                                }
                                let w_last = effective_rest;
                                let key_last = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                                device,
                                shared_cur.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                            );
                                let val_t_last = <Shards<
                                    Rows,
                                    KvHeads,
                                    Groups,
                                    Head,
                                    SCALE,
                                    N,
                                    Chips,
                                > as shard::Partition>::transpose_shared_val(
                                    device,
                                    shared_cur
                                        .view()
                                        .tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                                );
                                drop(shared_cur);
                                let mut ad_a = DmTensor::new();
                                load_bias(device, w_last, t0, &mut ad_a);
                                let mut ad_b = DmTensor::new();
                                load_bias(device, w_last, t1, &mut ad_b);
                                let (wt0, sum0, lse0) =
                                    phase_a_one(device, &proj0, &key_last, &ad_a);
                                load_bias(device, w_last, t2, &mut ad_a);
                                let (wt1, sum1, lse1) =
                                    phase_a_one(device, &proj1, &key_last, &ad_b);
                                load_bias(device, w_last, t3, &mut ad_b);
                                let (wt2, sum2, lse2) =
                                    phase_a_one(device, &proj2, &key_last, &ad_a);
                                let (wt3, sum3, lse3) =
                                    phase_a_one(device, &proj3, &key_last, &ad_b);
                                drop(key_last);
                                let val_last = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val_trf(
                                device,
                                &val_t_last,
                            );
                                drop(val_t_last);
                                phase_b_fold(
                                    device,
                                    &wt0,
                                    &sum0,
                                    &lse0,
                                    &val_last,
                                    &mut carry0,
                                    &mut run0,
                                );
                                phase_b_fold(
                                    device,
                                    &wt1,
                                    &sum1,
                                    &lse1,
                                    &val_last,
                                    &mut carry1,
                                    &mut run1,
                                );
                                phase_b_fold(
                                    device,
                                    &wt2,
                                    &sum2,
                                    &lse2,
                                    &val_last,
                                    &mut carry2,
                                    &mut run2,
                                );
                                phase_b_fold(
                                    device,
                                    &wt3,
                                    &sum3,
                                    &lse3,
                                    &val_last,
                                    &mut carry3,
                                    &mut run3,
                                );
                                store_merged(device, out, t0, &carry0, &run0);
                                store_merged(device, out, t1, &carry1, &run1);
                                store_merged(device, out, t2, &carry2, &run2);
                                store_merged(device, out, t3, &carry3, &run3);
                            }
                        }

                        for tile in 0..shared_from {
                            let proj = project_tile(device, tile);
                            let idx0 = history.prepare_packed(device, 0, PackedPass::new(tile));
                            let ch0 = history.load_packed(device, &idx0);
                            let mut ad0 = DmTensor::new();
                            load_bias(device, 0, tile, &mut ad0);
                            let mut carry = shard::Partial::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            >::new();
                            let mut run = shard::Local::<
                                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                            >::new();
                            attend_tile(device, &proj, &ch0, &ad0, &mut carry, &mut run);
                            let pairs = rest / 2;
                            for p in 0..pairs {
                                let w0 = 2 * p + 1;
                                let w1 = 2 * p + 2;
                                let idx_a =
                                    history.prepare_packed(device, w0, PackedPass::new(tile));
                                let idx_b =
                                    history.prepare_packed(device, w1, PackedPass::new(tile));
                                let ch_a = history.load_packed(device, &idx_a);
                                let mut ad_a = DmTensor::new();
                                load_bias(device, w0, tile, &mut ad_a);
                                let ch_b = history.load_packed(device, &idx_b);
                                let mut ad_b = DmTensor::new();
                                load_bias(device, w1, tile, &mut ad_b);
                                attend_and_fold(device, &proj, &ch_a, &ad_a, &mut carry, &mut run);
                                attend_and_fold(device, &proj, &ch_b, &ad_b, &mut carry, &mut run);
                            }
                            if rest % 2 == 1 {
                                let idx_l =
                                    history.prepare_packed(device, rest, PackedPass::new(tile));
                                let ch_l = history.load_packed(device, &idx_l);
                                let mut ad_l = DmTensor::new();
                                load_bias(device, rest, tile, &mut ad_l);
                                attend_and_fold(device, &proj, &ch_l, &ad_l, &mut carry, &mut run);
                            }
                            store_merged(device, out, tile, &carry, &run);
                        }
                        return;
                    }
                }
            }
        }

        if const { Windows::SIZE <= 4 } {
            for pair in 0..tiles / 2 {
                let (a, b) = (2 * pair, 2 * pair + 1);
                let proj_a = project_tile(device, a);
                let proj_b = project_tile(device, b);
                let idx_a = history.prepare_packed(device, 0, PackedPass::new(a));
                let idx_b = history.prepare_packed(device, 0, PackedPass::new(b));
                let chunk_a = history.load_packed(device, &idx_a);
                let mut admitted_a = DmTensor::new();
                load_bias(device, 0, a, &mut admitted_a);
                let chunk_b = history.load_packed(device, &idx_b);
                let mut admitted_b = DmTensor::new();
                load_bias(device, 0, b, &mut admitted_b);
                let mut carry_a =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                let mut run_a =
                    shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                let mut carry_b =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                let mut run_b =
                    shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                attend_tile(
                    device,
                    &proj_a,
                    &chunk_a,
                    &admitted_a,
                    &mut carry_a,
                    &mut run_a,
                );
                attend_tile(
                    device,
                    &proj_b,
                    &chunk_b,
                    &admitted_b,
                    &mut carry_b,
                    &mut run_b,
                );
                for at in 0..rest {
                    let idx_a = history.prepare_packed(device, at + 1, PackedPass::new(a));
                    let chunk_a = history.load_packed(device, &idx_a);
                    let mut adm_a = DmTensor::new();
                    load_bias(device, at + 1, a, &mut adm_a);
                    attend_and_fold(device, &proj_a, &chunk_a, &adm_a, &mut carry_a, &mut run_a);
                    let idx_b = history.prepare_packed(device, at + 1, PackedPass::new(b));
                    let chunk_b = history.load_packed(device, &idx_b);
                    let mut adm_b = DmTensor::new();
                    load_bias(device, at + 1, b, &mut adm_b);
                    attend_and_fold(device, &proj_b, &chunk_b, &adm_b, &mut carry_b, &mut run_b);
                }
                store_merged(device, out, a, &carry_a, &run_a);
                store_merged(device, out, b, &carry_b, &run_b);
            }
            return;
        }

        if active_tiles == 1 {
            let proj_0 = project_tile(device, 0);
            let idx_0 = history.prepare_packed(device, 0, PackedPass::new(0));
            let chunk0 = history.load_packed(device, &idx_0);
            let mut adm0 = DmTensor::new();
            load_bias(device, 0, 0, &mut adm0);
            let mut carry_0 =
                shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut run_0 =
                shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            attend_tile(device, &proj_0, &chunk0, &adm0, &mut carry_0, &mut run_0);
            let pairs = rest / 2;
            for p in 0..pairs {
                let w0 = 2 * p + 1;
                let w1 = 2 * p + 2;
                let idx_a = history.prepare_packed(device, w0, PackedPass::new(0));
                let idx_b = history.prepare_packed(device, w1, PackedPass::new(0));
                let ch_a = history.load_packed(device, &idx_a);
                let mut ad_a = DmTensor::new();
                load_bias(device, w0, 0, &mut ad_a);
                let ch_b = history.load_packed(device, &idx_b);
                let mut ad_b = DmTensor::new();
                load_bias(device, w1, 0, &mut ad_b);
                attend_and_fold(device, &proj_0, &ch_a, &ad_a, &mut carry_0, &mut run_0);
                attend_and_fold(device, &proj_0, &ch_b, &ad_b, &mut carry_0, &mut run_0);
            }
            if rest % 2 == 1 {
                let idx_l = history.prepare_packed(device, rest, PackedPass::new(0));
                let ch_l = history.load_packed(device, &idx_l);
                let mut ad_l = DmTensor::new();
                load_bias(device, rest, 0, &mut ad_l);
                attend_and_fold(device, &proj_0, &ch_l, &ad_l, &mut carry_0, &mut run_0);
                store_merged(device, out, 0, &carry_0, &run_0);
            } else {
                store_merged(device, out, 0, &carry_0, &run_0);
            }
            for rem in 0..tiles - 1 {
                let tile = rem + 1;
                let proj = project_tile(device, tile);
                let idx = history.prepare_packed(device, 0, PackedPass::new(tile));
                let ch = history.load_packed(device, &idx);
                let mut adm = DmTensor::new();
                load_bias(device, 0, tile, &mut adm);
                let mut carry =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                let mut run =
                    shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                attend_tile(device, &proj, &ch, &adm, &mut carry, &mut run);
                store_merged(device, out, tile, &carry, &run);
            }
            return;
        }

        let active_pairs = (active_tiles + 1) / 2;
        for pair in 0..active_pairs {
            let (a, b) = (2 * pair, 2 * pair + 1);
            let proj_a = project_tile(device, a);
            let proj_b = project_tile(device, b);
            let idx_a0 = history.prepare_packed(device, 0, PackedPass::new(a));
            let idx_b0 = history.prepare_packed(device, 0, PackedPass::new(b));
            let chunk_a = history.load_packed(device, &idx_a0);
            let mut admitted_a = DmTensor::new();
            load_bias(device, 0, a, &mut admitted_a);
            let chunk_b = history.load_packed(device, &idx_b0);
            let mut admitted_b = DmTensor::new();
            load_bias(device, 0, b, &mut admitted_b);
            let mut carry_a =
                shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut run_a =
                shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut carry_b =
                shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut run_b =
                shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            attend_tile(
                device,
                &proj_a,
                &chunk_a,
                &admitted_a,
                &mut carry_a,
                &mut run_a,
            );
            let idx_a1 = history.prepare_packed(device, 1, PackedPass::new(a));
            let ch_a1 = history.load_packed(device, &idx_a1);
            let mut ad_a1 = DmTensor::new();
            load_bias(device, 1, a, &mut ad_a1);
            attend_tile(
                device,
                &proj_b,
                &chunk_b,
                &admitted_b,
                &mut carry_b,
                &mut run_b,
            );
            let idx_b1 = history.prepare_packed(device, 1, PackedPass::new(b));
            let ch_b1 = history.load_packed(device, &idx_b1);
            let mut ad_b1 = DmTensor::new();
            load_bias(device, 1, b, &mut ad_b1);
            attend_and_fold(device, &proj_a, &ch_a1, &ad_a1, &mut carry_a, &mut run_a);
            attend_and_fold(device, &proj_b, &ch_b1, &ad_b1, &mut carry_b, &mut run_b);

            let rem_win = rest - 1;
            let quad = rem_win / 2;
            for q in 0..quad {
                let w0 = 2 * q + 2;
                let w1 = 2 * q + 3;
                let idx_a0 = history.prepare_packed(device, w0, PackedPass::new(a));
                let idx_b0 = history.prepare_packed(device, w0, PackedPass::new(b));
                let ch_a0 = history.load_packed(device, &idx_a0);
                let mut ad_a0 = DmTensor::new();
                load_bias(device, w0, a, &mut ad_a0);
                let ch_b0 = history.load_packed(device, &idx_b0);
                let mut ad_b0 = DmTensor::new();
                load_bias(device, w0, b, &mut ad_b0);
                attend_and_fold(device, &proj_a, &ch_a0, &ad_a0, &mut carry_a, &mut run_a);
                let idx_a1 = history.prepare_packed(device, w1, PackedPass::new(a));
                let ch_a1 = history.load_packed(device, &idx_a1);
                let mut ad_a1 = DmTensor::new();
                load_bias(device, w1, a, &mut ad_a1);
                attend_and_fold(device, &proj_b, &ch_b0, &ad_b0, &mut carry_b, &mut run_b);
                let idx_b1 = history.prepare_packed(device, w1, PackedPass::new(b));
                let ch_b1 = history.load_packed(device, &idx_b1);
                let mut ad_b1 = DmTensor::new();
                load_bias(device, w1, b, &mut ad_b1);
                attend_and_fold(device, &proj_a, &ch_a1, &ad_a1, &mut carry_a, &mut run_a);
                attend_and_fold(device, &proj_b, &ch_b1, &ad_b1, &mut carry_b, &mut run_b);
            }
            if rem_win % 2 == 1 {
                let idx_a = history.prepare_packed(device, rest, PackedPass::new(a));
                let idx_b = history.prepare_packed(device, rest, PackedPass::new(b));
                let ch_a = history.load_packed(device, &idx_a);
                let mut ad_a = DmTensor::new();
                load_bias(device, rest, a, &mut ad_a);
                let ch_b = history.load_packed(device, &idx_b);
                let mut ad_b = DmTensor::new();
                load_bias(device, rest, b, &mut ad_b);
                attend_and_fold(device, &proj_a, &ch_a, &ad_a, &mut carry_a, &mut run_a);
                attend_and_fold(device, &proj_b, &ch_b, &ad_b, &mut carry_b, &mut run_b);
                store_merged(device, out, a, &carry_a, &run_a);
                store_merged(device, out, b, &carry_b, &run_b);
            } else {
                store_merged(device, out, a, &carry_a, &run_a);
                store_merged(device, out, b, &carry_b, &run_b);
            }
        }
        for rem in 0..tiles / 2 - active_pairs {
            let pair = active_pairs + rem;
            let (a, b) = (2 * pair, 2 * pair + 1);
            let copy_tile0 = |device: &mut Device,
                              out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
                              dst_tile: usize| {
                let mut scratch: HbmTensor<
                    bf16,
                    Chips,
                    m![{ Symbol<PackedTileSpan<Rows, KvHeads, N>> }, KvHeads, Groups, Head],
                > = HbmTensor::new();
                // SAFETY: `Rows == PackedTiles * PackedTileSpan` in row-major order.
                unsafe {
                    out.view().reshape::<Chips, m![
                        { PackedTiles<Rows, KvHeads, N> },
                        { Symbol<PackedTileSpan<Rows, KvHeads, N>> },
                        KvHeads,
                        Groups,
                        Head
                    ]>()
                }
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { Symbol<PackedTileSpan<Rows, KvHeads, N>> },
                    KvHeads,
                    Groups,
                    Head
                ]>(0)
                .to_hbm_view(&mut device.tdma, scratch.view_mut());
                // SAFETY: `Rows == PackedTiles * PackedTileSpan` in row-major order.
                let dst = unsafe {
                    out.view_mut().reshape::<Chips, m![
                        { PackedTiles<Rows, KvHeads, N> },
                        { Symbol<PackedTileSpan<Rows, KvHeads, N>> },
                        KvHeads,
                        Groups,
                        Head
                    ]>()
                }
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                    { Symbol<PackedTileSpan<Rows, KvHeads, N>> },
                    KvHeads,
                    Groups,
                    Head
                ]>(dst_tile);
                scratch.view().to_hbm_view(&mut device.tdma, dst);
            };
            copy_tile0(device, out, a);
            copy_tile0(device, out, b);
        }
    }

    pub(super) fn packed_small_hbm<
        Small: AxisName,
        PageRows: AxisName,
        Windows: AxisName,
        Source,
        Chips: M,
        const N: usize,
    >(
        &self,
        device: &mut Device,
        (query, history, bias, rest): (
            HbmTensorView<'_, bf16, Chips, m![Small, KvHeads, Groups, Head]>,
            &Source,
            &HbmTensor<f32, Chips, m![PageRows, Windows, Cache]>,
            usize,
        ),
        out: &mut HbmTensor<bf16, Chips, m![Small, KvHeads, Groups, Head]>,
    ) where
        Source: PackedSource<Small, KvHeads, Head, Chips, N>,
    {
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;
        const {
            assert!(PageRows::SIZE.is_multiple_of(Small::SIZE));
            assert!(<PackedTiles<Small, KvHeads, N> as M>::SIZE == 1);
            assert!(PackedTileSpan::<Small, KvHeads, N>::SIZE == Small::SIZE);
        }

        let mut staged: DmTensor<
            bf16,
            Chips,
            Cluster<Small>,
            PackedMerged<Small, KvHeads, N>,
            m![{ TileRows<Small, N> }, Groups, Head],
        > = DmTensor::new();
        // SAFETY: `Small` equals `[PackSlots, TileRows, Lanes]` in row order.
        unsafe {
            query.reshape::<Chips, m![
                { PackSlots<Small, KvHeads, N> },
                { TileRows<Small, N> },
                { Layout<Small>::Lanes },
                KvHeads,
                Groups,
                Head
            ]>()
        }
        .to_dm_view(&mut device.tdma, staged.view_mut());
        let proj_0: DmTensor<
            bf16,
            Chips,
            Cluster<Small>,
            PackedSlices<Small, KvHeads, N>,
            m![{ TileRows<Small, N> }, Groups, Head],
        > = device
            .sub
            .begin(staged.view())
            .fetch::<m![{ TileRows<Small, N> }, Groups, Head / 16], m![Head % 16]>()
            .switch::<PackedSlices<Small, KvHeads, N>, m![
                { TileRows<Small, N> },
                Groups,
                Head / 16
            ]>(SwitchConfig::CustomBroadcast { ring_size: 8 })
            .collect::<m![{ TileRows<Small, N> }, Groups, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit();

        let load_bias0 = |device: &mut Device,
                          at: usize,
                          admitted: &mut DmTensor<
            f32,
            Chips,
            Cluster<Small>,
            PackedSlices<Small, KvHeads, N>,
            m![{ TileRows<Small, N> }, Cache % 64],
        >| {
            // SAFETY: `PageRows` is a multiple of `Small`; tile 0 selects the first `Small` rows.
            unsafe {
                bias.view()
                    .reshape::<Chips, m![PageRows / Small, Small, Windows, Cache]>()
            }
            .tile::<m![PageRows / Small], 1, m![
                PageRows / Small = 1 # (PageRows / Small),
                Small,
                Windows,
                Cache
            ]>(0)
            .tile::<m![Windows], 1, m![
                PageRows / Small = 1 # (PageRows / Small),
                Small,
                Windows = 1 # Windows,
                Cache
            ]>(at)
            .tile::<PackedTiles<Small, KvHeads, N>, 1, m![
                PageRows / Small = 1 # (PageRows / Small),
                { PackedTiles<Small, KvHeads, N> } = 1 # ({ PackedTiles<Small, KvHeads, N> }),
                { PackSlots<Small, KvHeads, N> },
                { TileRows<Small, N> },
                { Layout<Small>::Lanes },
                Windows = 1 # Windows,
                Cache
            ]>(0)
            .to_dm_view(&mut device.tdma, admitted.view_mut());
        };

        let attend_tile = |device: &mut Device,
                           chunk: &PackedChunk<Small, KvHeads, Head, N, Chips, Source::Scalar>,
                           admitted: &DmTensor<
            f32,
            Chips,
            Cluster<Small>,
            PackedSlices<Small, KvHeads, N>,
            m![{ TileRows<Small, N> }, Cache % 64],
        >,
                           carry: &mut shard::Partial<
            Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips>,
        >,
                           running: &mut shard::Local<
            Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips>,
        >| {
            <Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                TileRows<Small, N>,
                Source::Scalar,
                _,
                _,
                _,
                _,
                _,
            >(
                device,
                proj_0.view(),
                chunk
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Small, N>, Head>>(0),
                chunk
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Small, N>, Head>>(1),
                admitted.view(),
                carry.view_mut(),
                running.view_mut(),
            );
        };
        let attend_and_fold = |device: &mut Device,
                               chunk: &PackedChunk<
            Small,
            KvHeads,
            Head,
            N,
            Chips,
            Source::Scalar,
        >,
                               admitted: &DmTensor<
            f32,
            Chips,
            Cluster<Small>,
            PackedSlices<Small, KvHeads, N>,
            m![{ TileRows<Small, N> }, Cache % 64],
        >,
                               carry: &mut shard::Partial<
            Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips>,
        >,
                               running: &mut shard::Local<
            Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips>,
        >| {
            let mut partial =
                shard::Partial::<Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut lse =
                shard::Local::<Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            attend_tile(device, chunk, admitted, &mut partial, &mut lse);
            let (folded, stat) =
                <Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold(
                    device, carry, running, &partial, &lse,
                );
            *carry = folded;
            *running = stat;
        };

        let idx_0 = history.prepare_packed(device, 0, PackedPass::new(0));
        let chunk0 = history.load_packed(device, &idx_0);
        let mut adm0 = DmTensor::new();
        load_bias0(device, 0, &mut adm0);
        let mut carry_0 =
            shard::Partial::<Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
        let mut run_0 =
            shard::Local::<Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
        attend_tile(device, &chunk0, &adm0, &mut carry_0, &mut run_0);

        let quads = rest / 4;
        for q in 0..quads {
            let w0 = 4 * q + 1;
            let w1 = 4 * q + 2;
            let w2 = 4 * q + 3;
            let w3 = 4 * q + 4;
            let idx_0 = history.prepare_packed(device, w0, PackedPass::new(0));
            let idx_1 = history.prepare_packed(device, w1, PackedPass::new(0));
            let ch_0 = history.load_packed(device, &idx_0);
            let mut ad_0 = DmTensor::new();
            load_bias0(device, w0, &mut ad_0);
            let ch_1 = history.load_packed(device, &idx_1);
            let mut ad_1 = DmTensor::new();
            load_bias0(device, w1, &mut ad_1);
            attend_and_fold(device, &ch_0, &ad_0, &mut carry_0, &mut run_0);
            let idx_2 = history.prepare_packed(device, w2, PackedPass::new(0));
            let ch_2 = history.load_packed(device, &idx_2);
            let mut ad_2 = DmTensor::new();
            load_bias0(device, w2, &mut ad_2);
            attend_and_fold(device, &ch_1, &ad_1, &mut carry_0, &mut run_0);
            let idx_3 = history.prepare_packed(device, w3, PackedPass::new(0));
            let ch_3 = history.load_packed(device, &idx_3);
            let mut ad_3 = DmTensor::new();
            load_bias0(device, w3, &mut ad_3);
            attend_and_fold(device, &ch_2, &ad_2, &mut carry_0, &mut run_0);
            attend_and_fold(device, &ch_3, &ad_3, &mut carry_0, &mut run_0);
        }
        let rem = rest % 4;
        for r in 0..rem {
            let w = 4 * quads + 1 + r;
            let idx = history.prepare_packed(device, w, PackedPass::new(0));
            let ch = history.load_packed(device, &idx);
            let mut ad = DmTensor::new();
            load_bias0(device, w, &mut ad);
            attend_and_fold(device, &ch, &ad, &mut carry_0, &mut run_0);
        }
        let merged =
            <Shards<Small, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window(
                device,
                carry_0.view(),
                run_0.view(),
            );
        // SAFETY: `Small` equals `[PackSlots, TileRows, Lanes]` in row order.
        let dst0 = unsafe {
            out.view_mut().reshape::<Chips, m![
                { PackSlots<Small, KvHeads, N> },
                { TileRows<Small, N> },
                { Layout<Small>::Lanes },
                KvHeads,
                Groups,
                Head
            ]>()
        };
        merged.view().to_hbm_view(&mut device.tdma, dst0);
    }

    pub(super) fn narrow_splitk_tile0_hbm<
        Small: AxisName,
        PageRows: AxisName,
        Windows: AxisName,
        Chips: M,
    >(
        &self,
        device: &mut Device,
        (query, history, bias, rest): (
            HbmTensorView<'_, bf16, Chips, m![Small, KvHeads, Groups, Head]>,
            &Paged<'_, PageRows, KvHeads, Head, Windows, Chips>,
            &HbmTensor<f32, Chips, m![PageRows, Windows, Cache]>,
            usize,
        ),
        out: &mut HbmTensor<bf16, Chips, m![Small, KvHeads, Groups, Head]>,
    ) {
        type SplitSlices<Rows, KvHeads, WSlot> = m![
            WSlot # ({ Symbol<MaxPack<KvHeads>> }),
            KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
            { Layout<Rows>::Lanes } # 8 % 4,
            Cache / 64
        ];
        type SplitAgreed<Rows, KvHeads, WSlot> = m![
            WSlot # ({ Symbol<MaxPack<KvHeads>> }),
            KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
            { Layout<Rows>::Lanes } # 8 % 4,
            8
        ];
        type SplitMerged<Rows, KvHeads, WSlot> = m![
            WSlot # ({ Symbol<MaxPack<KvHeads>> }),
            KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
            { Layout<Rows>::Lanes } # 8 % 4,
            1 # 8
        ];
        type SplitShards<Rows, KvHeads, Groups, Head, const SCALE: usize, WSlot, Chips> =
            partition::Geometry<
                Chips,
                Cluster<Rows>,
                SplitSlices<Rows, KvHeads, WSlot>,
                SplitAgreed<Rows, KvHeads, WSlot>,
                SplitMerged<Rows, KvHeads, WSlot>,
                m![WinOne],
                m![Groups],
                m![Head],
                m![Cache % 64],
                Cache,
                8,
                SCALE,
            >;
        type SplitChunk<Rows, KvHeads, Head, WSlot, Chips> = DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            SplitSlices<Rows, KvHeads, WSlot>,
            m![WinOne, KeyValue, Cache % 64, Head],
        >;
        type SplitInDm<Rows, KvHeads, Head, WSlot, Chips> = DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            m![
                WSlot # ({ Symbol<MaxPack<KvHeads>> }),
                KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                { Layout<Rows>::Lanes } # 8 % 4,
                BlockIndex / 4
            ],
            m![KeyValue, BlockIndex % 4, Block, Head],
        >;
        type SplitInDmOne<Rows, KvHeads, Head, Chips> = DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            m![
                1 # ({ Symbol<MaxPack<KvHeads>> }),
                KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                { Layout<Rows>::Lanes } # 8 % 4,
                BlockIndex / 4
            ],
            m![KeyValue, BlockIndex % 4, Block, Head],
        >;
        type SplitBias<Rows, KvHeads, WSlot, Chips> = DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            SplitSlices<Rows, KvHeads, WSlot>,
            m![WinOne, Cache % 64],
        >;
        type SplitProj<Rows, KvHeads, Groups, Head, WSlot, Chips> = DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            SplitSlices<Rows, KvHeads, WSlot>,
            m![WinOne, Groups, Head],
        >;
        type SplitHalf<Head> = m![WinOne, KeyValue = 1 # 2, Cache % 64, Head];

        let q_eight = unsafe {
            query.reshape::<Chips, m![
                Small / RowEight,
                { Layout<PageRows>::Lanes },
                KvHeads,
                Groups,
                Head
            ]>()
        }
        .tile::<m![Small / RowEight], 1, m![
            Small / RowEight = 1 # (Small / RowEight),
            { Layout<PageRows>::Lanes },
            KvHeads,
            Groups,
            Head
        ]>(0);

        let mut finish_one = |device: &mut Device,
                              carry: &shard::Partial<
            SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
        >,
                              run: &shard::Local<
            SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
        >| {
            let merged = <SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips> as shard::Partition>::merge_window(
                device,
                carry.view(),
                run.view(),
            );
            #[unroll]
            for t in 0..Small::SIZE / 8 {
                let dst = unsafe {
                    out.view_mut().reshape::<Chips, m![
                        Small / RowEight,
                        { Layout<PageRows>::Lanes },
                        KvHeads,
                        Groups,
                        Head
                    ]>()
                }
                .tile::<m![Small / RowEight], 1, m![
                    Small / RowEight = 1 #{!} (Small / RowEight),
                    { Layout<PageRows>::Lanes },
                    KvHeads,
                    Groups,
                    Head
                ]>(t);
                merged.view().to_hbm_view(&mut device.tdma, dst);
            }
        };

        let load_one = |device: &mut Device,
                        w: usize|
         -> (
            SplitChunk<PageRows, KvHeads, Head, WinOne, Chips>,
            SplitBias<PageRows, KvHeads, WinOne, Chips>,
        ) {
            let mut entries: HbmTensor<i32, Chips, m![{ Layout<PageRows>::Lanes }, BlockIndex]> =
                HbmTensor::new();
            unsafe {
                history.table.view().reshape::<Chips, m![
                    { RowGroups<PageRows> },
                    { Layout<PageRows>::Lanes },
                    Windows,
                    BlockIndex
                ]>()
            }
            .tile::<RowGroups<PageRows>, 1, m![
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes },
                Windows,
                BlockIndex
            ]>(0)
            .tile::<m![Windows], 1, m![
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes },
                Windows = 1 # Windows,
                BlockIndex
            ]>(w)
            .to_hbm_view(&mut device.tdma, entries.view_mut());
            let mut lengths: HbmTensor<i32, Chips, m![{ Layout<PageRows>::Lanes }]> =
                HbmTensor::new();
            unsafe {
                history.lengths.view().reshape::<Chips, m![
                    Windows,
                    { RowGroups<PageRows> },
                    { Layout<PageRows>::Lanes }
                ]>()
            }
            .tile::<m![Windows], 1, m![
                Windows = 1 # Windows,
                { RowGroups<PageRows> },
                { Layout<PageRows>::Lanes }
            ]>(w)
            .tile::<RowGroups<PageRows>, 1, m![
                Windows = 1 # Windows,
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes }
            ]>(0)
            .to_hbm_view(&mut device.tdma, lengths.view_mut());
            let in_dm: SplitInDmOne<PageRows, KvHeads, Head, Chips> = history
                .blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
                .by_byte_offsets(&entries)
                .prefix::<m![BlockIndex], _>(&lengths, 0)
                .overfetch()
                .to_dm(&mut device.tdma);
            let chunk: SplitChunk<PageRows, KvHeads, Head, WinOne, Chips> =
                unsafe { in_dm.reshape() };
            let mut admitted: SplitBias<PageRows, KvHeads, WinOne, Chips> = DmTensor::new();
            unsafe {
                bias.view().reshape::<Chips, m![
                    { RowGroups<PageRows> },
                    { Layout<PageRows>::Lanes },
                    Windows,
                    Cache
                ]>()
            }
            .tile::<RowGroups<PageRows>, 1, m![
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes },
                Windows,
                Cache
            ]>(0)
            .tile::<m![Windows], 1, m![
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes },
                Windows = 1 # Windows,
                Cache
            ]>(w)
            .to_dm_view(&mut device.tdma, admitted.view_mut());
            (chunk, admitted)
        };

        let fold_pair_to_one = |device: &mut Device,
                                carry2: &shard::Partial<
            SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinPair, Chips>,
        >,
                                run2: &shard::Local<
            SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinPair, Chips>,
        >|
         -> (
            shard::Partial<SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>>,
            shard::Local<SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>>,
        ) {
            let mut c0 = shard::Partial::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
            >::new();
            let mut c1 = shard::Partial::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
            >::new();
            let mut r0 = shard::Local::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
            >::new();
            let mut r1 = shard::Local::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
            >::new();
            carry2
                .view()
                .slice_tile::<m![WinPair], 1, m![
                    WinPair = 1 # ({ Symbol<MaxPack<KvHeads>> }),
                    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                    { Layout<PageRows>::Lanes } # 8 % 4,
                    Cache / 64
                ]>(0)
                .to_dm_view(&mut device.tdma, c0.view_mut());
            carry2
                .view()
                .slice_tile::<m![WinPair], 1, m![
                    WinPair = 1 # ({ Symbol<MaxPack<KvHeads>> }),
                    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                    { Layout<PageRows>::Lanes } # 8 % 4,
                    Cache / 64
                ]>(1)
                .to_dm_view(&mut device.tdma, c1.view_mut());
            run2.view()
                .slice_tile::<m![WinPair], 1, m![
                    WinPair = 1 # ({ Symbol<MaxPack<KvHeads>> }),
                    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                    { Layout<PageRows>::Lanes } # 8 % 4,
                    Cache / 64
                ]>(0)
                .to_dm_view(&mut device.tdma, r0.view_mut());
            run2.view()
                .slice_tile::<m![WinPair], 1, m![
                    WinPair = 1 # ({ Symbol<MaxPack<KvHeads>> }),
                    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                    { Layout<PageRows>::Lanes } # 8 % 4,
                    Cache / 64
                ]>(1)
                .to_dm_view(&mut device.tdma, r1.view_mut());
            <SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips> as shard::Partition>::fold(
                device, &c0, &r0, &c1, &r1,
            )
        };

        if rest == 0 {
            let mut staged1: DmTensor<
                bf16,
                Chips,
                Cluster<PageRows>,
                SplitMerged<PageRows, KvHeads, WinOne>,
                m![WinOne, Groups, Head],
            > = DmTensor::new();
            q_eight.to_dm_view(&mut device.tdma, staged1.view_mut());
            let proj1: SplitProj<PageRows, KvHeads, Groups, Head, WinOne, Chips> = device
                .sub
                .begin(staged1.view())
                .fetch::<m![WinOne, Groups, Head / 16], m![Head % 16]>()
                .switch::<SplitSlices<PageRows, KvHeads, WinOne>, m![WinOne, Groups, Head / 16]>(
                    SwitchConfig::CustomBroadcast { ring_size: 8 },
                )
                .collect::<m![WinOne, Groups, Head / 16], m![Head % 16]>()
                .commit_trim::<m![Head % 16]>()
                .commit();
            let (ch, ad) = load_one(device, 0);
            let mut carry1 = shard::Partial::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
            >::new();
            let mut run1 = shard::Local::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
            >::new();
            <SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips> as shard::Partition>::attend::<
                m![WinOne],
                _,
                _,
                _,
                _,
                _,
            >(
                device,
                proj1.view(),
                ch.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(0),
                ch.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(1),
                ad.view(),
                carry1.view_mut(),
                run1.view_mut(),
            );
            finish_one(device, &carry1, &run1);
            return;
        }
        if rest < 3 {
            let mut staged2: DmTensor<
                bf16,
                Chips,
                Cluster<PageRows>,
                SplitMerged<PageRows, KvHeads, WinPair>,
                m![WinOne, Groups, Head],
            > = DmTensor::new();
            q_eight.to_dm_view(&mut device.tdma, staged2.view_mut());
            let proj2: SplitProj<PageRows, KvHeads, Groups, Head, WinPair, Chips> = device
                .sub
                .begin(staged2.view())
                .fetch::<m![WinOne, Groups, Head / 16], m![Head % 16]>()
                .switch::<SplitSlices<PageRows, KvHeads, WinPair>, m![WinOne, Groups, Head / 16]>(
                    SwitchConfig::CustomBroadcast { ring_size: 8 },
                )
                .collect::<m![WinOne, Groups, Head / 16], m![Head % 16]>()
                .commit_trim::<m![Head % 16]>()
                .commit();
            let mut entries2: HbmTensor<
                i32,
                Chips,
                m![{ Layout<PageRows>::Lanes }, WinPair, BlockIndex],
            > = HbmTensor::new();
            unsafe {
                history.table.view().reshape::<Chips, m![
                    { RowGroups<PageRows> },
                    { Layout<PageRows>::Lanes },
                    Windows / WinPair,
                    WinPair,
                    BlockIndex
                ]>()
            }
            .tile::<RowGroups<PageRows>, 1, m![
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes },
                Windows / WinPair,
                WinPair,
                BlockIndex
            ]>(0)
            .tile::<m![Windows / WinPair], 1, m![
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes },
                Windows / WinPair = 1 # (Windows / WinPair),
                WinPair,
                BlockIndex
            ]>(0)
            .to_hbm_view(&mut device.tdma, entries2.view_mut());
            let mut lengths2: HbmTensor<i32, Chips, m![{ Layout<PageRows>::Lanes }, WinPair]> =
                HbmTensor::new();
            unsafe {
                history.lengths.view().reshape::<Chips, m![
                    Windows / WinPair,
                    WinPair,
                    { RowGroups<PageRows> },
                    { Layout<PageRows>::Lanes }
                ]>()
            }
            .tile::<m![Windows / WinPair], 1, m![
                Windows / WinPair = 1 # (Windows / WinPair),
                WinPair,
                { RowGroups<PageRows> },
                { Layout<PageRows>::Lanes }
            ]>(0)
            .tile::<RowGroups<PageRows>, 1, m![
                Windows / WinPair = 1 # (Windows / WinPair),
                WinPair,
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes }
            ]>(0)
            .to_hbm_view(&mut device.tdma, lengths2.view_mut());
            let in_dm2: SplitInDm<PageRows, KvHeads, Head, WinPair, Chips> = history
                .blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
                .by_byte_offsets(&entries2)
                .prefix::<m![BlockIndex], _>(&lengths2, 0)
                .overfetch()
                .to_dm(&mut device.tdma);
            let chunk2: SplitChunk<PageRows, KvHeads, Head, WinPair, Chips> =
                unsafe { in_dm2.reshape() };
            let mut adm2: SplitBias<PageRows, KvHeads, WinPair, Chips> = DmTensor::new();
            unsafe {
                bias.view().reshape::<Chips, m![
                    { RowGroups<PageRows> },
                    { Layout<PageRows>::Lanes },
                    Windows / WinPair,
                    WinPair,
                    Cache
                ]>()
            }
            .tile::<RowGroups<PageRows>, 1, m![
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes },
                Windows / WinPair,
                WinPair,
                Cache
            ]>(0)
            .tile::<m![Windows / WinPair], 1, m![
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes },
                Windows / WinPair = 1 # (Windows / WinPair),
                WinPair,
                Cache
            ]>(0)
            .to_dm_view(&mut device.tdma, adm2.view_mut());
            let mut carry2 = shard::Partial::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinPair, Chips>,
            >::new();
            let mut run2 = shard::Local::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinPair, Chips>,
            >::new();
            <SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinPair, Chips> as shard::Partition>::attend::<
                m![WinOne],
                _,
                _,
                _,
                _,
                _,
            >(
                device,
                proj2.view(),
                chunk2.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(0),
                chunk2.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(1),
                adm2.view(),
                carry2.view_mut(),
                run2.view_mut(),
            );
            let (mut carry1, mut run1) = fold_pair_to_one(device, &carry2, &run2);
            if rest == 2 {
                let mut proj1: SplitProj<PageRows, KvHeads, Groups, Head, WinOne, Chips> =
                    DmTensor::new();
                proj2
                    .view()
                    .slice_tile::<m![WinPair], 1, m![
                        WinPair = 1 # ({ Symbol<MaxPack<KvHeads>> }),
                        KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                        { Layout<PageRows>::Lanes } # 8 % 4,
                        Cache / 64
                    ]>(0)
                    .to_dm_view(&mut device.tdma, proj1.view_mut());
                let (ch, ad) = load_one(device, 2);
                let mut part = shard::Partial::<
                    SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
                >::new();
                let mut lse = shard::Local::<
                    SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
                >::new();
                <SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips> as shard::Partition>::attend::<
                    m![WinOne],
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    proj1.view(),
                    ch.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(0),
                    ch.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(1),
                    ad.view(),
                    part.view_mut(),
                    lse.view_mut(),
                );
                (carry1, run1) = <SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips> as shard::Partition>::fold(
                    device, &carry1, &run1, &part, &lse,
                );
                finish_one(device, &carry1, &run1);
            } else {
                finish_one(device, &carry1, &run1);
            }
            return;
        }

        let mut staged4: DmTensor<
            bf16,
            Chips,
            Cluster<PageRows>,
            SplitMerged<PageRows, KvHeads, WinQuad>,
            m![WinOne, Groups, Head],
        > = DmTensor::new();
        q_eight.to_dm_view(&mut device.tdma, staged4.view_mut());
        let proj4: SplitProj<PageRows, KvHeads, Groups, Head, WinQuad, Chips> = device
            .sub
            .begin(staged4.view())
            .fetch::<m![WinOne, Groups, Head / 16], m![Head % 16]>()
            .switch::<SplitSlices<PageRows, KvHeads, WinQuad>, m![WinOne, Groups, Head / 16]>(
                SwitchConfig::CustomBroadcast { ring_size: 8 },
            )
            .collect::<m![WinOne, Groups, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit();

        let (all_entries, all_lengths) =
            if const { Windows::SIZE.is_multiple_of(4) && Windows::SIZE / 4 <= 256 } {
                use crate::tensor::mapping::BroadcastClusters;
                let mut entries_dm: DmTensor<
                    i32,
                    Chips,
                    BroadcastClusters,
                    m![Windows / WinQuad # 256],
                    m![{ Layout<PageRows>::Lanes }, WinQuad, BlockIndex],
                > = DmTensor::new();
                // SAFETY: `PageRows == RowGroups * Lanes` and `Windows == (Windows / 4) * 4`.
                unsafe {
                    history.table.view().reshape::<Chips, m![
                        { RowGroups<PageRows> },
                        { Layout<PageRows>::Lanes },
                        Windows / WinQuad,
                        WinQuad,
                        BlockIndex
                    ]>()
                }
                .tile::<RowGroups<PageRows>, 1, m![
                    { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                    { Layout<PageRows>::Lanes },
                    Windows / WinQuad,
                    WinQuad,
                    BlockIndex
                ]>(0)
                .to_dm_view(&mut device.tdma, entries_dm.view_mut());
                let mut entries_hbm: HbmTensor<
                    i32,
                    Chips,
                    m![Windows / WinQuad, { Layout<PageRows>::Lanes }, WinQuad, BlockIndex],
                > = HbmTensor::new();
                entries_dm
                    .view()
                    .to_hbm_view(&mut device.tdma, entries_hbm.view_mut());
                drop(entries_dm);

                let mut lengths_hbm: HbmTensor<
                    i32,
                    Chips,
                    m![Windows / WinQuad, { Layout<PageRows>::Lanes }, WinQuad],
                > = HbmTensor::new();
                // SAFETY: `PageRows == RowGroups * Lanes` and `Windows == (Windows / 4) * 4`.
                unsafe {
                    history.lengths.view().reshape::<Chips, m![
                        Windows / WinQuad,
                        WinQuad,
                        { RowGroups<PageRows> },
                        { Layout<PageRows>::Lanes }
                    ]>()
                }
                .tile::<RowGroups<PageRows>, 1, m![
                    Windows / WinQuad,
                    WinQuad,
                    { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                    { Layout<PageRows>::Lanes }
                ]>(0)
                .to_hbm_view(&mut device.tdma, lengths_hbm.view_mut());
                (Some(entries_hbm), Some(lengths_hbm))
            } else {
                (None, None)
            };

        let load_quad = |device: &mut Device,
                         q_idx: usize|
         -> (
            SplitChunk<PageRows, KvHeads, Head, WinQuad, Chips>,
            SplitBias<PageRows, KvHeads, WinQuad, Chips>,
        ) {
            let (entries, lengths): (
                HbmTensor<i32, Chips, m![{ Layout<PageRows>::Lanes }, WinQuad, BlockIndex]>,
                HbmTensor<i32, Chips, m![{ Layout<PageRows>::Lanes }, WinQuad]>,
            ) = if let (Some(e_all), Some(l_all)) = (&all_entries, &all_lengths) {
                // SAFETY: quad `q_idx` is contiguous in quad-major HBM (`4 KiB` / `128 B` aligned).
                unsafe {
                    (
                        e_all
                            .view()
                            .tile::<m![Windows / WinQuad], 1, m![
                                Windows / WinQuad = 1 # (Windows / WinQuad),
                                { Layout<PageRows>::Lanes },
                                WinQuad,
                                BlockIndex
                            ]>(q_idx)
                            .alias(),
                        l_all
                            .view()
                            .tile::<m![Windows / WinQuad], 1, m![
                                Windows / WinQuad = 1 # (Windows / WinQuad),
                                { Layout<PageRows>::Lanes },
                                WinQuad
                            ]>(q_idx)
                            .alias(),
                    )
                }
            } else {
                let mut entries: HbmTensor<
                    i32,
                    Chips,
                    m![{ Layout<PageRows>::Lanes }, WinQuad, BlockIndex],
                > = HbmTensor::new();
                unsafe {
                    history.table.view().reshape::<Chips, m![
                        { RowGroups<PageRows> },
                        { Layout<PageRows>::Lanes },
                        Windows / WinQuad,
                        WinQuad,
                        BlockIndex
                    ]>()
                }
                .tile::<RowGroups<PageRows>, 1, m![
                    { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                    { Layout<PageRows>::Lanes },
                    Windows / WinQuad,
                    WinQuad,
                    BlockIndex
                ]>(0)
                .tile::<m![Windows / WinQuad], 1, m![
                    { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                    { Layout<PageRows>::Lanes },
                    Windows / WinQuad = 1 # (Windows / WinQuad),
                    WinQuad,
                    BlockIndex
                ]>(q_idx)
                .to_hbm_view(&mut device.tdma, entries.view_mut());
                let mut lengths: HbmTensor<i32, Chips, m![{ Layout<PageRows>::Lanes }, WinQuad]> =
                    HbmTensor::new();
                unsafe {
                    history.lengths.view().reshape::<Chips, m![
                        Windows / WinQuad,
                        WinQuad,
                        { RowGroups<PageRows> },
                        { Layout<PageRows>::Lanes }
                    ]>()
                }
                .tile::<m![Windows / WinQuad], 1, m![
                    Windows / WinQuad = 1 # (Windows / WinQuad),
                    WinQuad,
                    { RowGroups<PageRows> },
                    { Layout<PageRows>::Lanes }
                ]>(q_idx)
                .tile::<RowGroups<PageRows>, 1, m![
                    Windows / WinQuad = 1 # (Windows / WinQuad),
                    WinQuad,
                    { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                    { Layout<PageRows>::Lanes }
                ]>(0)
                .to_hbm_view(&mut device.tdma, lengths.view_mut());
                (entries, lengths)
            };
            let in_dm: SplitInDm<PageRows, KvHeads, Head, WinQuad, Chips> = history
                .blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
                .by_byte_offsets(&entries)
                .prefix::<m![BlockIndex], _>(&lengths, 0)
                .overfetch()
                .to_dm(&mut device.tdma);
            let chunk: SplitChunk<PageRows, KvHeads, Head, WinQuad, Chips> =
                unsafe { in_dm.reshape() };
            let mut admitted: SplitBias<PageRows, KvHeads, WinQuad, Chips> = DmTensor::new();
            unsafe {
                bias.view().reshape::<Chips, m![
                    { RowGroups<PageRows> },
                    { Layout<PageRows>::Lanes },
                    Windows / WinQuad,
                    WinQuad,
                    Cache
                ]>()
            }
            .tile::<RowGroups<PageRows>, 1, m![
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes },
                Windows / WinQuad,
                WinQuad,
                Cache
            ]>(0)
            .tile::<m![Windows / WinQuad], 1, m![
                { RowGroups<PageRows> } = 1 # ({ RowGroups<PageRows> }),
                { Layout<PageRows>::Lanes },
                Windows / WinQuad = 1 # (Windows / WinQuad),
                WinQuad,
                Cache
            ]>(q_idx)
            .to_dm_view(&mut device.tdma, admitted.view_mut());
            (chunk, admitted)
        };
        let attend_fold_quad = |device: &mut Device,
                                ch: &SplitChunk<PageRows, KvHeads, Head, WinQuad, Chips>,
                                ad: &SplitBias<PageRows, KvHeads, WinQuad, Chips>,
                                carry: &mut shard::Partial<
            SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips>,
        >,
                                run: &mut shard::Local<
            SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips>,
        >| {
            let (folded, stat) = <SplitShards<
                PageRows,
                KvHeads,
                Groups,
                Head,
                SCALE,
                WinQuad,
                Chips,
            > as shard::Partition>::attend_fold(
                device,
                proj4.view(),
                ch.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(0),
                ch.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(1),
                ad.view(),
                carry,
                run,
            );
            *carry = folded;
            *run = stat;
        };

        let total_wins = rest + 1;
        let quads = total_wins / 4;
        let (ch0, ad0) = load_quad(device, 0);
        let attend_init_quad = |device: &mut Device,
                                ch: &SplitChunk<PageRows, KvHeads, Head, WinQuad, Chips>,
                                ad: &SplitBias<PageRows, KvHeads, WinQuad, Chips>,
                                carry: &mut shard::Partial<
            SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips>,
        >,
                                run: &mut shard::Local<
            SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips>,
        >| {
            <SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips> as shard::Partition>::attend::<
                m![WinOne],
                _,
                _,
                _,
                _,
                _,
            >(
                device,
                proj4.view(),
                ch.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(0),
                ch.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(1),
                ad.view(),
                carry.view_mut(),
                run.view_mut(),
            );
        };
        let mut finish_quad4 = |device: &mut Device,
                                carry4: &shard::Partial<
            SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips>,
        >,
                                run4: &shard::Local<
            SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips>,
        >| {
            let mut c_lo = shard::Partial::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinPair, Chips>,
            >::new();
            let mut c_hi = shard::Partial::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinPair, Chips>,
            >::new();
            let mut r_lo = shard::Local::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinPair, Chips>,
            >::new();
            let mut r_hi = shard::Local::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinPair, Chips>,
            >::new();
            let carry4_split = unsafe {
                carry4.view().reshape::<Chips, Cluster<PageRows>, m![
                    WinHalf # ({ Symbol<MaxPack<KvHeads>> } / 2),
                    WinPair,
                    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                    { Layout<PageRows>::Lanes } # 8 % 4,
                    Cache / 64
                ], m![WinOne, Groups, Head]>()
            };
            let run4_split = unsafe {
                run4.view().reshape::<Chips, Cluster<PageRows>, m![
                    WinHalf # ({ Symbol<MaxPack<KvHeads>> } / 2),
                    WinPair,
                    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                    { Layout<PageRows>::Lanes } # 8 % 4,
                    Cache / 64
                ], m![WinOne, Groups, 1 # 8]>()
            };
            carry4_split
                .slice_tile::<m![WinHalf # ({ Symbol<MaxPack<KvHeads>> } / 2)], 1, m![
                    WinHalf = 1 # ({ Symbol<MaxPack<KvHeads>> } / 2),
                    WinPair,
                    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                    { Layout<PageRows>::Lanes } # 8 % 4,
                    Cache / 64
                ]>(0)
                .to_dm_view(&mut device.tdma, c_lo.view_mut());
            carry4_split
                .slice_tile::<m![WinHalf # ({ Symbol<MaxPack<KvHeads>> } / 2)], 1, m![
                    WinHalf = 1 # ({ Symbol<MaxPack<KvHeads>> } / 2),
                    WinPair,
                    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                    { Layout<PageRows>::Lanes } # 8 % 4,
                    Cache / 64
                ]>(1)
                .to_dm_view(&mut device.tdma, c_hi.view_mut());
            run4_split
                .slice_tile::<m![WinHalf # ({ Symbol<MaxPack<KvHeads>> } / 2)], 1, m![
                    WinHalf = 1 # ({ Symbol<MaxPack<KvHeads>> } / 2),
                    WinPair,
                    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                    { Layout<PageRows>::Lanes } # 8 % 4,
                    Cache / 64
                ]>(0)
                .to_dm_view(&mut device.tdma, r_lo.view_mut());
            run4_split
                .slice_tile::<m![WinHalf # ({ Symbol<MaxPack<KvHeads>> } / 2)], 1, m![
                    WinHalf = 1 # ({ Symbol<MaxPack<KvHeads>> } / 2),
                    WinPair,
                    KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                    { Layout<PageRows>::Lanes } # 8 % 4,
                    Cache / 64
                ]>(1)
                .to_dm_view(&mut device.tdma, r_hi.view_mut());
            let (carry2, run2) = <SplitShards<
                PageRows,
                KvHeads,
                Groups,
                Head,
                SCALE,
                WinPair,
                Chips,
            > as shard::Partition>::fold(
                device, &c_lo, &r_lo, &c_hi, &r_hi
            );
            let (mut carry1, mut run1) = fold_pair_to_one(device, &carry2, &run2);

            let rem_w = total_wins % 4;
            if rem_w > 0 {
                let mut proj1: SplitProj<PageRows, KvHeads, Groups, Head, WinOne, Chips> =
                    DmTensor::new();
                proj4
                    .view()
                    .slice_tile::<m![WinQuad], 1, m![
                        WinQuad = 1 # ({ Symbol<MaxPack<KvHeads>> }),
                        KvHeads # ({ Symbol<HeadSlots<KvHeads>> }),
                        { Layout<PageRows>::Lanes } # 8 % 4,
                        Cache / 64
                    ]>(0)
                    .to_dm_view(&mut device.tdma, proj1.view_mut());
                for r in 0..rem_w {
                    let w = 4 * quads + r;
                    let (ch, ad) = load_one(device, w);
                    let mut part = shard::Partial::<
                        SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
                    >::new();
                    let mut lse = shard::Local::<
                        SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips>,
                    >::new();
                    <SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinOne, Chips> as shard::Partition>::attend::<
                        m![WinOne],
                        _,
                        _,
                        _,
                        _,
                        _,
                    >(
                        device,
                        proj1.view(),
                        ch.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(0),
                        ch.view().tile::<m![KeyValue], 1, SplitHalf<Head>>(1),
                        ad.view(),
                        part.view_mut(),
                        lse.view_mut(),
                    );
                    (carry1, run1) = <SplitShards<
                        PageRows,
                        KvHeads,
                        Groups,
                        Head,
                        SCALE,
                        WinOne,
                        Chips,
                    > as shard::Partition>::fold(
                        device, &carry1, &run1, &part, &lse
                    );
                }
                finish_one(device, &carry1, &run1);
            } else {
                finish_one(device, &carry1, &run1);
            }
        };

        let rest_quads = quads - 1;
        if const { Windows::SIZE >= 64 } && rest_quads == 15 {
            let mut carry4 = shard::Partial::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips>,
            >::new();
            let mut run4 = shard::Local::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips>,
            >::new();
            let (mut cur_c, mut cur_a) = load_quad(device, 1);
            attend_init_quad(device, &ch0, &ad0, &mut carry4, &mut run4);
            drop((ch0, ad0));
            #[unroll]
            for k in 1..15 {
                let (next_c, next_a) = load_quad(device, k + 1);
                attend_fold_quad(device, &cur_c, &cur_a, &mut carry4, &mut run4);
                drop((cur_c, cur_a));
                cur_c = next_c;
                cur_a = next_a;
            }
            attend_fold_quad(device, &cur_c, &cur_a, &mut carry4, &mut run4);
            drop((cur_c, cur_a));
            finish_quad4(device, &carry4, &run4);
        } else {
            let mut carry4 = shard::Partial::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips>,
            >::new();
            let mut run4 = shard::Local::<
                SplitShards<PageRows, KvHeads, Groups, Head, SCALE, WinQuad, Chips>,
            >::new();
            attend_init_quad(device, &ch0, &ad0, &mut carry4, &mut run4);
            drop((ch0, ad0));
            let groups5 = rest_quads / 5;
            for g in 0..groups5 {
                let q0 = 5 * g + 1;
                let (c0, a0) = load_quad(device, q0);
                let (c1, a1) = load_quad(device, q0 + 1);
                attend_fold_quad(device, &c0, &a0, &mut carry4, &mut run4);
                drop((c0, a0));
                let (c2, a2) = load_quad(device, q0 + 2);
                attend_fold_quad(device, &c1, &a1, &mut carry4, &mut run4);
                drop((c1, a1));
                let (c3, a3) = load_quad(device, q0 + 3);
                attend_fold_quad(device, &c2, &a2, &mut carry4, &mut run4);
                drop((c2, a2));
                let (c4, a4) = load_quad(device, q0 + 4);
                attend_fold_quad(device, &c3, &a3, &mut carry4, &mut run4);
                drop((c3, a3));
                attend_fold_quad(device, &c4, &a4, &mut carry4, &mut run4);
            }
            let tail = rest_quads % 5;
            for r in 0..tail {
                let q_idx = 5 * groups5 + 1 + r;
                let (c, a) = load_quad(device, q_idx);
                attend_fold_quad(device, &c, &a, &mut carry4, &mut run4);
            }
            finish_quad4(device, &carry4, &run4);
        }
    }

    fn packed_pairs_envelope<Rows: AxisName, Windows: AxisName, Source, Chips: M, const N: usize>(
        &self,
        device: &mut Device,
        (query, history, bias, rest): (
            &Heads<Rows, KvHeads, Groups, Head, Chips>,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
            usize,
        ),
        attended: &mut Attended<Rows, KvHeads, Groups, Head, Chips>,
    ) where
        Source: PackedSource<Rows, KvHeads, Head, Chips, N>,
    {
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;

        let project_tile = |device: &mut Device,
                            tile: usize|
         -> DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        > {
            let mut staged: DmTensor<
                bf16,
                Chips,
                Cluster<Rows>,
                PackedMerged<Rows, KvHeads, N>,
                m![{ TileRows<Rows, N> }, Groups, Head],
            > = DmTensor::new();
            query
                .view()
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    Groups,
                    Head
                ]>(tile)
                .to_dm_view(&mut device.tdma, staged.view_mut());
            device
                .sub
                .begin(staged.view())
                .fetch::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
                .switch::<PackedSlices<Rows, KvHeads, N>, m![{ TileRows<Rows, N> }, Groups, Head / 16]>(
                    SwitchConfig::CustomBroadcast { ring_size: 8 },
                )
                .collect::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
                .commit_trim::<m![Head % 16]>()
                .commit()
        };

        let load_bias = |device: &mut Device,
                         at: usize,
                         tile: usize,
                         admitted: &mut DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Cache % 64],
        >| {
            bias.view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    Windows = 1 # Windows,
                    Cache
                ]>(tile)
                .to_dm_view(&mut device.tdma, admitted.view_mut());
        };

        let tiles = <PackedTiles<Rows, KvHeads, N> as M>::SIZE;
        for pair in 0..tiles / 2 {
            let (a, b) = (2 * pair, 2 * pair + 1);
            let proj_a = project_tile(device, a);
            let proj_b = project_tile(device, b);
            let idx_a = history.prepare_packed(device, 0, PackedPass::new(a));
            let idx_b = history.prepare_packed(device, 0, PackedPass::new(b));
            let chunk_a = history.load_packed(device, &idx_a);
            let mut admitted_a = DmTensor::new();
            load_bias(device, 0, a, &mut admitted_a);
            let chunk_b = history.load_packed(device, &idx_b);
            let mut admitted_b = DmTensor::new();
            load_bias(device, 0, b, &mut admitted_b);
            let mut carry_a =
                shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut run_a =
                shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut carry_b =
                shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            let mut run_b =
                shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                TileRows<Rows, N>,
                Source::Scalar,
                _,
                _,
                _,
                _,
                _,
            >(
                device,
                proj_a.view(),
                chunk_a
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                chunk_a
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                admitted_a.view(),
                carry_a.view_mut(),
                run_a.view_mut(),
            );
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                TileRows<Rows, N>,
                Source::Scalar,
                _,
                _,
                _,
                _,
                _,
            >(
                device,
                proj_b.view(),
                chunk_b
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                chunk_b
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                admitted_b.view(),
                carry_b.view_mut(),
                run_b.view_mut(),
            );
            for at in 0..rest {
                let rest_step = |device: &mut Device,
                                 tile: usize,
                                 proj: &DmTensor<
                    bf16,
                    Chips,
                    Cluster<Rows>,
                    PackedSlices<Rows, KvHeads, N>,
                    m![{ TileRows<Rows, N> }, Groups, Head],
                >,
                                 carry: &mut shard::Partial<
                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                >,
                                 running: &mut shard::Local<
                    Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                >| {
                    let idx = history.prepare_packed(device, at + 1, PackedPass::new(tile));
                    let chunk = history.load_packed(device, &idx);
                    let mut admitted = DmTensor::new();
                    load_bias(device, at + 1, tile, &mut admitted);
                    let mut partial = shard::Partial::<
                        Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                    >::new();
                    let mut lse =
                        shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_kv::<
                            TileRows<Rows, N>, Source::Scalar,
                            _,
                            _,
                            _,
                            _,
                            _,
                        >(
                            device,
                            proj.view(),
                            chunk
                                .view()
                                .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                            chunk
                                .view()
                                .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                            admitted.view(),
                            partial.view_mut(),
                            lse.view_mut(),
                        );
                    let (folded, stat) =
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold(
                                device, carry, running, &partial, &lse,
                            );
                    *carry = folded;
                    *running = stat;
                };
                rest_step(device, a, &proj_a, &mut carry_a, &mut run_a);
                rest_step(device, b, &proj_b, &mut carry_b, &mut run_b);
            }
            let mut store_merged = |device: &mut Device,
                                    tile: usize,
                                    carry: &shard::Partial<
                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
            >,
                                    running: &shard::Local<
                Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
            >| {
                let merged =
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window(
                            device,
                            carry.view(),
                            running.view(),
                        );
                merged.view().to_dm_view(
                    &mut device.tdma,
                    attended
                        .view_mut()
                        .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } =
                                1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                            { PackSlots<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            Groups,
                            Head
                        ]>(tile),
                );
            };
            store_merged(device, a, &carry_a, &run_a);
            store_merged(device, b, &carry_b, &run_b);
        }
    }

    /// Attends the row groups of `pass` over their histories and writes their rows in `attended`.
    fn pass<Rows: AxisName, Windows: AxisName, Source, Chips: M, const N: usize>(
        &self,
        device: &mut Device,
        (query, history, bias, rest): (
            &Heads<Rows, KvHeads, Groups, Head, Chips>,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
            usize,
        ),
        pass: Pass<N>,
        attended: &mut Attended<Rows, KvHeads, Groups, Head, Chips>,
    ) where
        Source: Op<(usize, Pass<N>), Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, N>, Chips>>,
    {
        let projected: Query<Rows, KvHeads, Groups, Head, TileRows<Rows, N>, Chips> = device
            .sub
            .begin(query.view().tile::<Tiles<Rows, N>, 1, m![
                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }), { TileRows<Rows, N> }, Groups, Head
            ]>(pass.0))
            .fetch::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
            .switch::<CacheSlices<Rows, KvHeads>, m![{ TileRows<Rows, N> }, Groups, Head / 16]>(
                SwitchConfig::CustomBroadcast { ring_size: 8 },
            )
            .collect::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit();
        let merged =
            <TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::windows(
                device,
                rest,
                |device, at| {
                    let chunk = history.forward(&mut *device, (at, pass));
                    let mut admitted = Bias::<Rows, KvHeads, TileRows<Rows, N>, Chips>::new();
                    bias.view()
                        .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                        .tile::<Tiles<Rows, N>, 1, m![
                            { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }), { TileRows<Rows, N> },
                            { Layout<Rows>::Lanes }, Windows = 1 # Windows, Cache
                        ]>(pass.0)
                        .to_dm_view(&mut device.tdma, admitted.view_mut());
                    let mut partial = shard::Partial::<
                        TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                    >::new();
                    let mut lse = shard::Local::<
                        TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                    >::new();
                    <TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend::<
                        TileRows<Rows, N>,
                        _,
                        _,
                        _,
                        _,
                        _,
                    >(
                        device,
                        projected.view(),
                        chunk
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                        chunk
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                        admitted.view(),
                        partial.view_mut(),
                        lse.view_mut(),
                    );
                    (partial, lse)
                },
            );
        merged.view().to_dm_view(
            &mut device.tdma,
            attended.view_mut().tile::<Tiles<Rows, N>, 1, m![
                { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }), { TileRows<Rows, N> },
                Groups, Head
            ]>(pass.0),
        );
    }

    fn tile_full_envelope<Rows: AxisName, Windows: AxisName, Source, Chips: M, const N: usize>(
        &self,
        device: &mut Device,
        (query, history, bias, rest): (
            &Heads<Rows, KvHeads, Groups, Head, Chips>,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
            usize,
        ),
        attended: &mut Attended<Rows, KvHeads, Groups, Head, Chips>,
    ) where
        Source: Op<(usize, Pass<N>), Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, N>, Chips>>
            + PackedSource<Rows, KvHeads, Head, Chips, N>,
    {
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;

        let projected_all: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            CacheSlices<Rows, KvHeads>,
            m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, Head],
        > = device
            .sub
            .begin(query.view())
            .fetch::<m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, Head / 16], m![
                Head % 16
            ]>()
            .switch::<CacheSlices<Rows, KvHeads>, m![
                { Tiles<Rows, N> },
                { TileRows<Rows, N> },
                Groups,
                Head / 16
            ]>(SwitchConfig::CustomBroadcast { ring_size: 8 })
            .collect::<m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, Head / 16], m![
                Head % 16
            ]>()
            .commit_trim::<m![Head % 16]>()
            .commit();

        let mut carry_all: DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            CacheSlices<Rows, KvHeads>,
            m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, Head],
        > = DmTensor::new();
        let mut running_all: DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            CacheSlices<Rows, KvHeads>,
            m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
        > = DmTensor::new();

        self.run_tile_window::<Rows, Windows, Source, Chips, N, true>(
            device,
            0,
            (&projected_all, history, bias),
            (&mut carry_all, &mut running_all),
        );
        for at in 0..rest {
            self.run_tile_window::<Rows, Windows, Source, Chips, N, false>(
                device,
                at + 1,
                (&projected_all, history, bias),
                (&mut carry_all, &mut running_all),
            );
        }

        let tiles = <Tiles<Rows, N> as M>::SIZE;
        for tile in 0..tiles {
            let merged =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window(
                    device,
                    carry_all.view().tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile),
                    running_all.view().tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(tile),
                );
            merged.view().to_dm_view(
                &mut device.tdma,
                attended.view_mut().tile::<Tiles<Rows, N>, 1, m![
                    { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                    { TileRows<Rows, N> },
                    Groups,
                    Head
                ]>(tile),
            );
        }
    }

    fn run_tile_window<
        Rows: AxisName,
        Windows: AxisName,
        Source,
        Chips: M,
        const N: usize,
        const FIRST: bool,
    >(
        &self,
        device: &mut Device,
        at: usize,
        (projected_all, history, bias): (
            &DmTensor<
                bf16,
                Chips,
                Cluster<Rows>,
                CacheSlices<Rows, KvHeads>,
                m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, Head],
            >,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
        ),
        (carry_all, running_all): (
            &mut DmTensor<
                f32,
                Chips,
                Cluster<Rows>,
                CacheSlices<Rows, KvHeads>,
                m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, Head],
            >,
            &mut DmTensor<
                f32,
                Chips,
                Cluster<Rows>,
                CacheSlices<Rows, KvHeads>,
                m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
            >,
        ),
    ) where
        Source: Op<(usize, Pass<N>), Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, N>, Chips>>
            + PackedSource<Rows, KvHeads, Head, Chips, N>,
    {
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;
        type SharedHalf<Head> = m![KeyValue = 1 # 2, Cache % 64, Head];

        let load_bias =
            |device: &mut Device,
             tile: usize,
             admitted: &mut Bias<Rows, KvHeads, TileRows<Rows, N>, Chips>| {
                bias.view()
                    .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                    .tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        Windows = 1 # Windows,
                        Cache
                    ]>(tile)
                    .to_dm_view(&mut device.tdma, admitted.view_mut());
            };
        let tiles = <Tiles<Rows, N> as M>::SIZE;

        if let Some((diff_flag, max_len)) = history.shared_window_diff(device, at) {
            if diff_flag.extent::<m![2]>() == 0 {
                let shared = history.load_shared_tile_window(device, at, &max_len);
                let key_trf =
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                        device,
                        shared.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                    );
                let mut all_weights: DmTensor<
                    bf16,
                    Chips,
                    Cluster<Rows>,
                    CacheSlices<Rows, KvHeads>,
                    m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, Cache % 64],
                > = DmTensor::new();
                let mut all_sums: DmTensor<
                    f32,
                    Chips,
                    Cluster<Rows>,
                    CacheSlices<Rows, KvHeads>,
                    m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
                > = DmTensor::new();
                let mut all_lse: DmTensor<
                    f32,
                    Chips,
                    Cluster<Rows>,
                    CacheSlices<Rows, KvHeads>,
                    m![{ Tiles<Rows, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
                > = DmTensor::new();
                #[unroll]
                for tile in 0..tiles {
                    let mut admitted = Bias::<Rows, KvHeads, TileRows<Rows, N>, Chips>::new();
                    load_bias(device, tile, &mut admitted);
                    let max_t =
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::qk_exp_shared::<
                            TileRows<Rows, N>,
                            _,
                            _,
                            _,
                        >(
                            device,
                            projected_all.view().tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Head
                            ]>(tile),
                            &key_trf,
                            admitted.view(),
                            all_weights.view_mut().tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Cache % 64
                            ]>(tile),
                        );
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::sum_shared::<
                        TileRows<Rows, N>,
                        _,
                        _,
                    >(
                        device,
                        all_weights.view().tile::<Tiles<Rows, N>, 1, m![
                            { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            Cache % 64
                        ]>(tile),
                        all_sums.view_mut().tile::<Tiles<Rows, N>, 1, m![
                            { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ]>(tile),
                    );
                    let lse_dst = if const { FIRST } {
                        running_all.view_mut().tile::<Tiles<Rows, N>, 1, m![
                            { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ]>(tile)
                    } else {
                        all_lse.view_mut().tile::<Tiles<Rows, N>, 1, m![
                            { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ]>(tile)
                    };
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::lse_shared::<
                        TileRows<Rows, N>,
                        _,
                        _,
                    >(
                        device,
                        all_sums.view().tile::<Tiles<Rows, N>, 1, m![
                            { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ]>(tile),
                        &max_t,
                        lse_dst,
                    );
                }
                drop(key_trf);
                let val_trf =
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val(
                        device,
                        shared.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                    );
                #[unroll]
                for tile in 0..tiles {
                    if const { FIRST } {
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                            TileRows<Rows, N>,
                            _,
                            _,
                            _,
                        >(
                            device,
                            all_weights.view().tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Cache % 64
                            ]>(tile),
                            all_sums.view().tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile),
                            &val_trf,
                            carry_all.view_mut().tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Head
                            ]>(tile),
                        );
                    } else {
                        let mut partial = shard::Partial::<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                            TileRows<Rows, N>,
                            _,
                            _,
                            _,
                        >(
                            device,
                            all_weights.view().tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Cache % 64
                            ]>(tile),
                            all_sums.view().tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile),
                            &val_trf,
                            partial.view_mut(),
                        );
                        let mut lse = shard::Local::<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        all_lse
                            .view()
                            .tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile)
                            .to_dm_view(&mut device.tdma, lse.view_mut());
                        let mut carry = shard::Partial::<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        carry_all
                            .view()
                            .tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Head
                            ]>(tile)
                            .to_dm_view(&mut device.tdma, carry.view_mut());
                        let mut running = shard::Local::<
                            Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        running_all
                            .view()
                            .tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile)
                            .to_dm_view(&mut device.tdma, running.view_mut());
                        let (folded, stat) =
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold(
                                device, &carry, &running, &partial, &lse,
                            );
                        folded.view().to_dm_view(
                            &mut device.tdma,
                            carry_all.view_mut().tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                Head
                            ]>(tile),
                        );
                        stat.view().to_dm_view(
                            &mut device.tdma,
                            running_all.view_mut().tile::<Tiles<Rows, N>, 1, m![
                                { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                                { TileRows<Rows, N> },
                                Groups,
                                1 # 8
                            ]>(tile),
                        );
                    }
                }
                return;
            }
        }

        for tile in 0..tiles {
            let chunk = history.forward(&mut *device, (at, Pass::<N>(tile)));
            let mut admitted = Bias::<Rows, KvHeads, TileRows<Rows, N>, Chips>::new();
            load_bias(device, tile, &mut admitted);
            if const { FIRST } {
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected_all.view().tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile),
                    chunk
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    admitted.view(),
                    carry_all.view_mut().tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile),
                    running_all.view_mut().tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(tile),
                );
            } else {
                let mut partial =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                let mut lse =
                    shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected_all.view().tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile),
                    chunk
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    admitted.view(),
                    partial.view_mut(),
                    lse.view_mut(),
                );
                let mut carry =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                carry_all
                    .view()
                    .tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile)
                    .to_dm_view(&mut device.tdma, carry.view_mut());
                let mut running =
                    shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                running_all
                    .view()
                    .tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(tile)
                    .to_dm_view(&mut device.tdma, running.view_mut());
                let (folded, stat) =
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold(
                        device, &carry, &running, &partial, &lse,
                    );
                folded.view().to_dm_view(
                    &mut device.tdma,
                    carry_all.view_mut().tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile),
                );
                stat.view().to_dm_view(
                    &mut device.tdma,
                    running_all.view_mut().tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(tile),
                );
            }
        }
    }

    fn run_packed_shared_window<
        Rows: AxisName,
        Windows: AxisName,
        Source,
        Chips: M,
        const N: usize,
        const FIRST: bool,
    >(
        &self,
        device: &mut Device,
        at: usize,
        max_len: &Value<Chips>,
        (projected_all, history, bias): (
            &DmTensor<
                bf16,
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
            >,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
        ),
        (carry_all, running_all): (
            &mut DmTensor<
                f32,
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Head],
            >,
            &mut DmTensor<
                f32,
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
            >,
        ),
    ) where
        Source: PackedSource<Rows, KvHeads, Head, Chips, N>,
    {
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;
        type SharedHalf<Head> = m![KeyValue = 1 # 2, Cache % 64, Head];

        let tiles = <PackedTiles<Rows, KvHeads, N> as M>::SIZE;
        let shared = history.load_shared_window(device, at, max_len);
        let key_trf =
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                device,
                shared.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
            );
        let mut all_weights: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, Cache % 64],
        > = DmTensor::new();
        let mut all_sums: DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
        > = DmTensor::new();
        let mut all_lse: DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ PackedTiles<Rows, KvHeads, N> }, { TileRows<Rows, N> }, Groups, 1 # 8],
        > = DmTensor::new();
        #[unroll]
        for tile in 0..tiles {
            let mut admitted: DmTensor<
                f32,
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                m![{ TileRows<Rows, N> }, Cache % 64],
            > = DmTensor::new();
            bias.view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    Windows = 1 # Windows,
                    Cache
                ]>(tile)
                .to_dm_view(&mut device.tdma, admitted.view_mut());
            let max_t =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::qk_exp_shared::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected_all.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile),
                    &key_trf,
                    admitted.view(),
                    all_weights.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Cache % 64
                    ]>(tile),
                );
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::sum_shared::<
                TileRows<Rows, N>,
                _,
                _,
            >(
                device,
                all_weights.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { TileRows<Rows, N> },
                    Groups,
                    Cache % 64
                ]>(tile),
                all_sums.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                    { TileRows<Rows, N> },
                    Groups,
                    1 # 8
                ]>(tile),
            );
            let lse_dst = if const { FIRST } {
                running_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                    { TileRows<Rows, N> },
                    Groups,
                    1 # 8
                ]>(tile)
            } else {
                all_lse.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                    { TileRows<Rows, N> },
                    Groups,
                    1 # 8
                ]>(tile)
            };
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::lse_shared::<
                TileRows<Rows, N>,
                _,
                _,
            >(
                device,
                all_sums.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { TileRows<Rows, N> },
                    Groups,
                    1 # 8
                ]>(tile),
                &max_t,
                lse_dst,
            );
        }
        drop(key_trf);
        let val_trf =
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val(
                device,
                shared.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
            );
        #[unroll]
        for tile in 0..tiles {
            if const { FIRST } {
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    all_weights.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Cache % 64
                    ]>(tile),
                    all_sums.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(tile),
                    &val_trf,
                    carry_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile),
                );
            } else {
                let mut partial =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    all_weights.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Cache % 64
                    ]>(tile),
                    all_sums.view().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(tile),
                    &val_trf,
                    partial.view_mut(),
                );
                let mut lse =
                    shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                all_lse
                    .view()
                    .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(tile)
                    .to_dm_view(&mut device.tdma, lse.view_mut());
                let mut carry =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                carry_all
                    .view()
                    .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile)
                    .to_dm_view(&mut device.tdma, carry.view_mut());
                let mut running =
                    shard::Local::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                running_all
                    .view()
                    .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(tile)
                    .to_dm_view(&mut device.tdma, running.view_mut());
                let (folded, stat) =
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::fold(
                        device, &carry, &running, &partial, &lse,
                    );
                folded.view().to_dm_view(
                    &mut device.tdma,
                    carry_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(tile),
                );
                stat.view().to_dm_view(
                    &mut device.tdma,
                    running_all.view_mut().tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } = 1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(tile),
                );
            }
        }
    }

    pub(super) fn shared_kv_hbm<
        Rows: AxisName,
        Windows: AxisName,
        Source,
        Chips: M,
        const N: usize,
    >(
        &self,
        device: &mut Device,
        (query, history, bias, rest, live_tiles): (
            HbmTensorView<'_, bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
            usize,
            usize,
        ),
        out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
    ) where
        Source: PackedSource<Rows, KvHeads, Head, Chips, N>,
    {
        axes![SharedStrip = 4];
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            PackedShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;
        type StripRows<Rows, const N: usize> = m![SharedStrip, { TileRows<Rows, N> }];
        type StripShards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            partition::Geometry<
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                PackedAgreed<Rows, KvHeads, N>,
                PackedMerged<Rows, KvHeads, N>,
                StripRows<Rows, N>,
                m![Groups],
                m![Head],
                m![Cache % 64],
                Cache,
                8,
                SCALE,
            >;
        type SharedHalf<Head> = m![KeyValue = 1 # 2, Cache % 64, Head];

        let project_tile = |device: &mut Device,
                            tile: usize|
         -> DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        > {
            let mut staged: DmTensor<
                bf16,
                Chips,
                Cluster<Rows>,
                PackedMerged<Rows, KvHeads, N>,
                m![{ TileRows<Rows, N> }, Groups, Head],
            > = DmTensor::new();
            // SAFETY: `Rows` splits into `[PackedTiles, PackSlots, TileRows, Lanes]` in order.
            unsafe {
                query.clone().reshape::<Chips, m![
                    { PackedTiles<Rows, KvHeads, N> },
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    KvHeads,
                    Groups,
                    Head
                ]>()
            }
            .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                { PackSlots<Rows, KvHeads, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                KvHeads,
                Groups,
                Head
            ]>(tile)
            .to_dm_view(&mut device.tdma, staged.view_mut());
            device
                .sub
                .begin(staged.view())
                .fetch::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
                .switch::<PackedSlices<Rows, KvHeads, N>, m![{ TileRows<Rows, N> }, Groups, Head / 16]>(
                    SwitchConfig::CustomBroadcast { ring_size: 8 },
                )
                .collect::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
                .commit_trim::<m![Head % 16]>()
                .commit()
        };

        let load_bias = |device: &mut Device,
                         at: usize,
                         tile: usize,
                         admitted: &mut DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            PackedSlices<Rows, KvHeads, N>,
            m![{ TileRows<Rows, N> }, Cache % 64],
        >| {
            bias.view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                .tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                    { PackedTiles<Rows, KvHeads, N> } = 1 # ({ PackedTiles<Rows, KvHeads, N> }),
                    { PackSlots<Rows, KvHeads, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    Windows = 1 # Windows,
                    Cache
                ]>(tile)
                .to_dm_view(&mut device.tdma, admitted.view_mut());
        };

        let mut run_full_strip = |device: &mut Device, base: usize| {
            let mut proj_all: DmTensor<
                bf16,
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                m![SharedStrip, { TileRows<Rows, N> }, Groups, Head],
            > = DmTensor::new();
            #[unroll]
            for slot in 0..4 {
                let proj = project_tile(device, base + slot);
                proj.view().to_dm_view(
                    &mut device.tdma,
                    proj_all.view_mut().tile::<m![SharedStrip], 1, m![
                        SharedStrip = 1 #{!} SharedStrip,
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(slot),
                );
            }
            let merged =
                <StripShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::windows(
                    device,
                    rest,
                    |device, at| {
                        let shared = history.load_shared_all_window(device, at);
                        let key_trf = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                            device,
                            shared.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
                        );
                        let mut all_weights: DmTensor<
                            bf16,
                            Chips,
                            Cluster<Rows>,
                            PackedSlices<Rows, KvHeads, N>,
                            m![SharedStrip, { TileRows<Rows, N> }, Groups, Cache % 64],
                        > = DmTensor::new();
                        let mut all_sums: DmTensor<
                            f32,
                            Chips,
                            Cluster<Rows>,
                            PackedSlices<Rows, KvHeads, N>,
                            m![SharedStrip, { TileRows<Rows, N> }, Groups, 1 # 8],
                        > = DmTensor::new();
                        let mut all_lse = shard::Local::<
                            StripShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        #[unroll]
                        for slot in 0..4 {
                            let mut admitted = DmTensor::new();
                            load_bias(device, at, base + slot, &mut admitted);
                            let max_t = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::qk_exp_shared::<
                                TileRows<Rows, N>,
                                _,
                                _,
                                _,
                            >(
                                device,
                                proj_all.view().tile::<m![SharedStrip], 1, m![
                                    SharedStrip = 1 # SharedStrip,
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Head
                                ]>(slot),
                                &key_trf,
                                admitted.view(),
                                all_weights.view_mut().tile::<m![SharedStrip], 1, m![
                                    SharedStrip = 1 #{!} SharedStrip,
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Cache % 64
                                ]>(slot),
                            );
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::sum_shared::<
                                TileRows<Rows, N>,
                                _,
                                _,
                            >(
                                device,
                                all_weights.view().tile::<m![SharedStrip], 1, m![
                                    SharedStrip = 1 # SharedStrip,
                                    { TileRows<Rows, N> },
                                    Groups,
                                    Cache % 64
                                ]>(slot),
                                all_sums.view_mut().tile::<m![SharedStrip], 1, m![
                                    SharedStrip = 1 #{!} SharedStrip,
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(slot),
                            );
                            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::lse_shared::<
                                TileRows<Rows, N>,
                                _,
                                _,
                            >(
                                device,
                                all_sums.view().tile::<m![SharedStrip], 1, m![
                                    SharedStrip = 1 # SharedStrip,
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(slot),
                                &max_t,
                                all_lse.view_mut().tile::<m![SharedStrip], 1, m![
                                    SharedStrip = 1 #{!} SharedStrip,
                                    { TileRows<Rows, N> },
                                    Groups,
                                    1 # 8
                                ]>(slot),
                            );
                        }
                        drop(key_trf);
                        let val_trf = <StripShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val(
                            device,
                            shared.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
                        );
                        let mut partial = shard::Partial::<
                            StripShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>,
                        >::new();
                        <StripShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                            StripRows<Rows, N>,
                            _,
                            _,
                            _,
                        >(
                            device,
                            all_weights.view(),
                            all_sums.view(),
                            &val_trf,
                            partial.view_mut(),
                        );
                        drop(val_trf);
                        (partial, all_lse)
                    },
                );
            #[unroll]
            for slot in 0..4 {
                // SAFETY: `Rows` splits into `[PackedTiles, PackSlots, TileRows, Lanes]` in order.
                let dst = unsafe {
                    out.view_mut().reshape::<Chips, m![
                        { PackedTiles<Rows, KvHeads, N> },
                        { PackSlots<Rows, KvHeads, N> },
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        KvHeads,
                        Groups,
                        Head
                    ]>()
                };
                merged
                    .view()
                    .tile::<m![SharedStrip], 1, m![
                        SharedStrip = 1 # SharedStrip,
                        { TileRows<Rows, N> },
                        Groups,
                        Head
                    ]>(slot)
                    .to_hbm_view(
                        &mut device.tdma,
                        dst.tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                            { PackedTiles<Rows, KvHeads, N> } =
                                1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                            { PackSlots<Rows, KvHeads, N> },
                            { TileRows<Rows, N> },
                            { Layout<Rows>::Lanes },
                            KvHeads,
                            Groups,
                            Head
                        ]>(base + slot),
                    );
            }
        };
        let full_strips = live_tiles / SharedStrip::SIZE;
        let max_strips = <PackedTiles<Rows, KvHeads, N> as M>::SIZE / SharedStrip::SIZE;
        #[unroll]
        for strip in 0..max_strips {
            if strip < full_strips {
                run_full_strip(device, strip * SharedStrip::SIZE);
            }
        }
        let rem_tiles = live_tiles % SharedStrip::SIZE;
        if rem_tiles > 0 {
            let base = full_strips * SharedStrip::SIZE;
            let shared0 = history.load_shared_all_window(device, 0);
            let mut all_weights: DmTensor<
                bf16,
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                m![SharedStrip, { TileRows<Rows, N> }, Groups, Cache % 64],
            > = DmTensor::new();
            let mut all_sums: DmTensor<
                f32,
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                m![SharedStrip, { TileRows<Rows, N> }, Groups, 1 # 8],
            > = DmTensor::new();
            let mut all_lse: DmTensor<
                f32,
                Chips,
                Cluster<Rows>,
                PackedSlices<Rows, KvHeads, N>,
                m![SharedStrip, { TileRows<Rows, N> }, Groups, 1 # 8],
            > = DmTensor::new();
            let key_trf = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_key(
                device,
                shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(0),
            );
            for slot in 0..rem_tiles {
                let proj = project_tile(device, base + slot);
                let mut admitted = DmTensor::new();
                load_bias(device, 0, base + slot, &mut admitted);
                let max_t = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::qk_exp_shared::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    proj.view(),
                    &key_trf,
                    admitted.view(),
                    all_weights.view_mut().tile::<m![SharedStrip], 1, m![
                        SharedStrip = 1 #{!} SharedStrip,
                        { TileRows<Rows, N> },
                        Groups,
                        Cache % 64
                    ]>(slot),
                );
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::sum_shared::<
                    TileRows<Rows, N>,
                    _,
                    _,
                >(
                    device,
                    all_weights.view().tile::<m![SharedStrip], 1, m![
                        SharedStrip = 1 # SharedStrip,
                        { TileRows<Rows, N> },
                        Groups,
                        Cache % 64
                    ]>(slot),
                    all_sums.view_mut().tile::<m![SharedStrip], 1, m![
                        SharedStrip = 1 #{!} SharedStrip,
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(slot),
                );
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::lse_shared::<
                    TileRows<Rows, N>,
                    _,
                    _,
                >(
                    device,
                    all_sums.view().tile::<m![SharedStrip], 1, m![
                        SharedStrip = 1 # SharedStrip,
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(slot),
                    &max_t,
                    all_lse.view_mut().tile::<m![SharedStrip], 1, m![
                        SharedStrip = 1 #{!} SharedStrip,
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(slot),
                );
            }
            drop(key_trf);
            let val_trf = <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::load_shared_val(
                device,
                shared0.view().tile::<m![KeyValue], 1, SharedHalf<Head>>(1),
            );
            for slot in 0..rem_tiles {
                let mut carry =
                    shard::Partial::<Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>::new();
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::weighted_sum_shared::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    all_weights.view().tile::<m![SharedStrip], 1, m![
                        SharedStrip = 1 # SharedStrip,
                        { TileRows<Rows, N> },
                        Groups,
                        Cache % 64
                    ]>(slot),
                    all_sums.view().tile::<m![SharedStrip], 1, m![
                        SharedStrip = 1 # SharedStrip,
                        { TileRows<Rows, N> },
                        Groups,
                        1 # 8
                    ]>(slot),
                    &val_trf,
                    carry.view_mut(),
                );
                let merged =
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_window(
                        device,
                        carry.view(),
                        all_lse.view().tile::<m![SharedStrip], 1, m![
                            SharedStrip = 1 # SharedStrip,
                            { TileRows<Rows, N> },
                            Groups,
                            1 # 8
                        ]>(slot),
                    );
                // SAFETY: `Rows` splits into `[PackedTiles, PackSlots, TileRows, Lanes]` in order.
                let dst = unsafe {
                    out.view_mut().reshape::<Chips, m![
                        { PackedTiles<Rows, KvHeads, N> },
                        { PackSlots<Rows, KvHeads, N> },
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        KvHeads,
                        Groups,
                        Head
                    ]>()
                };
                merged.view().to_hbm_view(
                    &mut device.tdma,
                    dst.tile::<PackedTiles<Rows, KvHeads, N>, 1, m![
                        { PackedTiles<Rows, KvHeads, N> } =
                            1 #{!} ({ PackedTiles<Rows, KvHeads, N> }),
                        { PackSlots<Rows, KvHeads, N> },
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        KvHeads,
                        Groups,
                        Head
                    ]>(base + slot),
                );
            }
            drop(val_trf);
        }
    }

    pub(super) fn pass_pipelined_with<
        Rows: AxisName,
        Windows: AxisName,
        Source,
        Chips: M,
        const N: usize,
        const MODE: usize,
    >(
        &self,
        device: &mut Device,
        (history, bias, rest): (
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
            usize,
        ),
        tile: usize,
        staged: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            Merged<Rows, KvHeads>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        >,
        mut store_merged: impl FnMut(
            &mut Device,
            shard::Attended<TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>,
        ),
        mut on_tail: impl FnMut(&mut Device),
    ) where
        Source: Op<(usize, Pass<N>), Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, N>, Chips>>,
    {
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;

        let projected: Query<Rows, KvHeads, Groups, Head, TileRows<Rows, N>, Chips> = device
            .sub
            .begin(staged.view())
            .fetch::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
            .switch::<CacheSlices<Rows, KvHeads>, m![{ TileRows<Rows, N> }, Groups, Head / 16]>(
                SwitchConfig::CustomBroadcast { ring_size: 8 },
            )
            .collect::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit();

        let load_win = |device: &mut Device, at: usize| {
            let chunk = history.forward(&mut *device, (at, Pass::<N>(tile)));
            let mut admitted = Bias::<Rows, KvHeads, TileRows<Rows, N>, Chips>::new();
            bias.view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                .tile::<Tiles<Rows, N>, 1, m![
                    { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    Windows = 1 # Windows,
                    Cache
                ]>(tile)
                .to_dm_view(&mut device.tdma, admitted.view_mut());
            (chunk, admitted)
        };

        if const { MODE == 0 } {
            let (chunk_a, bias_a) = load_win(device, 0);
            on_tail(device);
            let (o, m, l) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_first::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected.view(),
                    chunk_a
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk_a
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    bias_a.view(),
                );
            let merged =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_online(
                    device, o, m, l,
                );
            store_merged(device, merged);
        } else if const { MODE == 1 } {
            axes![Win2 = 2];
            let mut all_bias: DmTensor<
                f32,
                Chips,
                Cluster<Rows>,
                CacheSlices<Rows, KvHeads>,
                m![{ TileRows<Rows, N> }, Win2, Cache % 64],
            > = DmTensor::new();
            // SAFETY: `Windows` is even; preload both windows' bias once before the two gathers.
            unsafe {
                bias.view().reshape::<Chips, m![
                    { Tiles<Rows, N> },
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    Windows / 2,
                    Win2,
                    Cache
                ]>()
            }
            .tile::<Tiles<Rows, N>, 1, m![
                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                Windows / 2,
                Win2,
                Cache
            ]>(tile)
            .tile::<m![Windows / 2], 1, m![
                { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                Windows / 2 = 1 # (Windows / 2),
                Win2,
                Cache
            ]>(0)
            .to_dm_view(&mut device.tdma, all_bias.view_mut());
            let chunk_a = history.forward(&mut *device, (0, Pass::<N>(tile)));
            let chunk_b = history.forward(&mut *device, (1, Pass::<N>(tile)));
            on_tail(device);
            let (o, m, l) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_first::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected.view(),
                    chunk_a
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk_a
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    all_bias.view().tile::<m![Win2], 1, m![
                        { TileRows<Rows, N> },
                        Win2 = 1 # Win2,
                        Cache % 64
                    ]>(0),
                );
            drop(chunk_a);
            let (o, m, l) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_next::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected.view(),
                    chunk_b
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk_b
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    all_bias.view().tile::<m![Win2], 1, m![
                        { TileRows<Rows, N> },
                        Win2 = 1 # Win2,
                        Cache % 64
                    ]>(1),
                    o,
                    m,
                    l,
                );
            drop(chunk_b);
            drop(all_bias);
            let merged =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_online(
                    device, o, m, l,
                );
            store_merged(device, merged);
        } else if const { MODE == 3 } {
            let (mut chunk_cur, mut bias_cur) = load_win(device, 0);
            let (chunk_1, bias_1) = load_win(device, 1);
            let (mut o, mut m, mut l) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_first::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected.view(),
                    chunk_cur
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk_cur
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    bias_cur.view(),
                );
            drop(chunk_cur);
            drop(bias_cur);
            chunk_cur = chunk_1;
            bias_cur = bias_1;
            #[unroll]
            for at in 1..7 {
                let (chunk_next, bias_next) = load_win(device, at + 1);
                (o, m, l) =
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_next::<
                        TileRows<Rows, N>,
                        _,
                        _,
                        _,
                    >(
                        device,
                        projected.view(),
                        chunk_cur
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                        chunk_cur
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                        bias_cur.view(),
                        o,
                        m,
                        l,
                    );
                drop(chunk_cur);
                drop(bias_cur);
                chunk_cur = chunk_next;
                bias_cur = bias_next;
            }
            on_tail(device);
            (o, m, l) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_next::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected.view(),
                    chunk_cur
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk_cur
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    bias_cur.view(),
                    o,
                    m,
                    l,
                );
            drop(chunk_cur);
            drop(bias_cur);
            let merged =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_online(
                    device, o, m, l,
                );
            store_merged(device, merged);
        } else {
            let (chunk0, bias0) = load_win(device, 0);
            let (mut o, mut m, mut l) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_first::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected.view(),
                    chunk0
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk0
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    bias0.view(),
                );
            drop(chunk0);
            drop(bias0);
            for at in 0..rest {
                let (chunk_w, bias_w) = load_win(device, at + 1);
                (o, m, l) =
                    <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_next::<
                        TileRows<Rows, N>,
                        _,
                        _,
                        _,
                    >(
                        device,
                        projected.view(),
                        chunk_w
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                        chunk_w
                            .view()
                            .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                        bias_w.view(),
                        o,
                        m,
                        l,
                    );
                drop(chunk_w);
                drop(bias_w);
            }
            on_tail(device);
            let merged =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_online(
                    device, o, m, l,
                );
            store_merged(device, merged);
        }
    }

    pub(super) fn pass_hbm_pipelined<
        Rows: AxisName,
        Windows: AxisName,
        Source,
        Chips: M,
        const N: usize,
        const MODE: usize,
    >(
        &self,
        device: &mut Device,
        (query, history, bias, rest): (
            HbmTensorView<'_, bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
            usize,
        ),
        tile: usize,
        out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
    ) where
        Source: Op<(usize, Pass<N>), Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, N>, Chips>>,
    {
        let mut staged: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            Merged<Rows, KvHeads>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        > = DmTensor::new();
        // SAFETY: `Rows` splits into `[Tiles, TileRows, Lanes]` in row order.
        unsafe {
            query.reshape::<Chips, m![
                { Tiles<Rows, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                KvHeads,
                Groups,
                Head
            ]>()
        }
        .tile::<Tiles<Rows, N>, 1, m![
            { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            KvHeads,
            Groups,
            Head
        ]>(tile)
        .to_dm_view(&mut device.tdma, staged.view_mut());
        self.pass_pipelined_with::<Rows, Windows, Source, Chips, N, MODE>(
            device,
            (history, bias, rest),
            tile,
            staged,
            |device, merged| {
                // SAFETY: `Rows` splits into `[Tiles, TileRows, Lanes]` in row order.
                let dst = unsafe {
                    out.view_mut().reshape::<Chips, m![
                        { Tiles<Rows, N> },
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        KvHeads,
                        Groups,
                        Head
                    ]>()
                };
                merged.view().to_hbm_view(
                    &mut device.tdma,
                    dst.tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        KvHeads,
                        Groups,
                        Head
                    ]>(tile),
                );
            },
            |_| {},
        );
    }

    pub(super) fn pass_8win_paged_with<
        Rows: AxisName,
        Windows: AxisName,
        Chips: M,
        const N: usize,
    >(
        &self,
        device: &mut Device,
        (history, bias): (
            &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
        ),
        tile: usize,
        staged: DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            Merged<Rows, KvHeads>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        >,
        mut store_merged: impl FnMut(
            &mut Device,
            shard::Attended<TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>,
        ),
        mut on_tail: impl FnMut(&mut Device),
    ) {
        axes![Win8 = 8];
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;
        const {
            assert!(Windows::SIZE.is_multiple_of(8));
        }

        let mut entries8: HbmTensor<
            i32,
            Chips,
            m![Win8, { TileRows<Rows, N> }, { Layout<Rows>::Lanes }, BlockIndex],
        > = HbmTensor::new();
        // SAFETY: `Windows` is a multiple of 8; pre-extract all 8 windows once so each gather avoids per-window HBM copy.
        unsafe {
            history.table.view().reshape::<Chips, m![
                { Tiles<Rows, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                Windows / 8,
                Win8,
                BlockIndex
            ]>()
        }
        .tile::<Tiles<Rows, N>, 1, m![
            { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            Windows / 8,
            Win8,
            BlockIndex
        ]>(tile)
        .tile::<m![Windows / 8], 1, m![
            { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            Windows / 8 = 1 # (Windows / 8),
            Win8,
            BlockIndex
        ]>(0)
        .to_hbm_view(&mut device.tdma, entries8.view_mut());

        let projected: Query<Rows, KvHeads, Groups, Head, TileRows<Rows, N>, Chips> = device
            .sub
            .begin(staged.view())
            .fetch::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
            .switch::<CacheSlices<Rows, KvHeads>, m![{ TileRows<Rows, N> }, Groups, Head / 16]>(
                SwitchConfig::CustomBroadcast { ring_size: 8 },
            )
            .collect::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
            .commit_trim::<m![Head % 16]>()
            .commit();

        let mut all_bias: DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            CacheSlices<Rows, KvHeads>,
            m![{ TileRows<Rows, N> }, Win8, Cache % 64],
        > = DmTensor::new();
        // SAFETY: `Windows` is a multiple of 8; preload group-shared bias once before gathers.
        unsafe {
            bias.view().reshape::<Chips, m![
                { Tiles<Rows, N> },
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                Windows / 8,
                Win8,
                Cache
            ]>()
        }
        .tile::<Tiles<Rows, N>, 1, m![
            { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            Windows / 8,
            Win8,
            Cache
        ]>(tile)
        .tile::<m![Windows / 8], 1, m![
            { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            Windows / 8 = 1 # (Windows / 8),
            Win8,
            Cache
        ]>(0)
        .to_dm_view(&mut device.tdma, all_bias.view_mut());

        let load_win = |device: &mut Device, at: usize| {
            // SAFETY: window `at` occupies contiguous slice `at` of `entries8`.
            let entries: TileEntries<Rows, N, Chips> = unsafe {
                entries8
                    .view()
                    .tile::<m![Win8], 1, m![
                        Win8 = 1 # Win8,
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        BlockIndex
                    ]>(at)
                    .alias()
            };
            let in_dm: InDm<Rows, KvHeads, Head, TileRows<Rows, N>, Chips> = history
                .blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
                .by_byte_offsets(&entries)
                .to_dm(&mut device.tdma);
            // SAFETY: four 16-token blocks fill 64 shard slots in identical order.
            let chunk: Chunk<Rows, KvHeads, Head, TileRows<Rows, N>, Chips> =
                unsafe { in_dm.reshape() };
            chunk
        };

        let bias_at = |at: usize| {
            all_bias.view().tile::<m![Win8], 1, m![
                { TileRows<Rows, N> },
                Win8 = 1 # Win8,
                Cache % 64
            ]>(at)
        };

        let mut chunk_cur = load_win(device, 0);
        let chunk_1 = load_win(device, 1);
        let (mut o, mut m, mut l) =
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_first::<
                TileRows<Rows, N>,
                _,
                _,
                _,
            >(
                device,
                projected.view(),
                chunk_cur
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                chunk_cur
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                bias_at(0),
            );
        drop(chunk_cur);
        chunk_cur = chunk_1;
        #[unroll]
        for at in 1..7 {
            let chunk_next = load_win(device, at + 1);
            (o, m, l) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_next::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    projected.view(),
                    chunk_cur
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    chunk_cur
                        .view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    bias_at(at),
                    o,
                    m,
                    l,
                );
            drop(chunk_cur);
            chunk_cur = chunk_next;
        }
        on_tail(device);
        (o, m, l) =
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_next::<
                TileRows<Rows, N>,
                _,
                _,
                _,
            >(
                device,
                projected.view(),
                chunk_cur
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                chunk_cur
                    .view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                bias_at(7),
                o,
                m,
                l,
            );
        drop(chunk_cur);
        drop(all_bias);
        let merged =
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_online(
                device, o, m, l,
            );
        store_merged(device, merged);
    }

    pub(super) fn pass_4tiles_2win_paged_with<
        Rows: AxisName,
        Windows: AxisName,
        Chips: M,
        const N: usize,
    >(
        &self,
        device: &mut Device,
        (history, bias): (
            &Paged<'_, Rows, KvHeads, Head, Windows, Chips>,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
        ),
        load_staged: impl Fn(
            &mut Device,
            usize,
        ) -> DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            Merged<Rows, KvHeads>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        >,
        mut store_tile: impl FnMut(
            &mut Device,
            usize,
            shard::Attended<TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>,
        ),
        mut on_tail: impl FnMut(&mut Device),
    ) {
        axes![Tiles4 = 4, Win2 = 2];
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;
        const {
            assert!(<Tiles<Rows, N> as M>::SIZE.is_multiple_of(4));
            assert!(Windows::SIZE.is_multiple_of(2));
        }

        let mut entries4x2: HbmTensor<
            i32,
            Chips,
            m![Tiles4, Win2, { TileRows<Rows, N> }, { Layout<Rows>::Lanes }, BlockIndex],
        > = HbmTensor::new();
        // SAFETY: pre-extract all 4 tiles x 2 windows once so every gather avoids per-window HBM copy.
        unsafe {
            history.table.view().reshape::<Chips, m![
                { Tiles<Rows, N> } / 4,
                Tiles4,
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                Windows / 2,
                Win2,
                BlockIndex
            ]>()
        }
        .tile::<m![{ Tiles<Rows, N> } / 4], 1, m![
            { Tiles<Rows, N> } / 4 = 1 # ({ Tiles<Rows, N> } / 4),
            Tiles4,
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            Windows / 2,
            Win2,
            BlockIndex
        ]>(0)
        .tile::<m![Windows / 2], 1, m![
            { Tiles<Rows, N> } / 4 = 1 # ({ Tiles<Rows, N> } / 4),
            Tiles4,
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            Windows / 2 = 1 # (Windows / 2),
            Win2,
            BlockIndex
        ]>(0)
        .to_hbm_view(&mut device.tdma, entries4x2.view_mut());

        let load_q = |device: &mut Device,
                      tile: usize|
         -> Query<Rows, KvHeads, Groups, Head, TileRows<Rows, N>, Chips> {
            let staged = load_staged(device, tile);
            device
                .sub
                .begin(staged.view())
                .fetch::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
                .switch::<CacheSlices<Rows, KvHeads>, m![{ TileRows<Rows, N> }, Groups, Head / 16]>(
                    SwitchConfig::CustomBroadcast { ring_size: 8 },
                )
                .collect::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
                .commit_trim::<m![Head % 16]>()
                .commit()
        };

        let mut all_bias: DmTensor<
            f32,
            Chips,
            Cluster<Rows>,
            CacheSlices<Rows, KvHeads>,
            m![Tiles4, { TileRows<Rows, N> }, Win2, Cache % 64],
        > = DmTensor::new();
        // SAFETY: load all 4 tiles x 2 windows bias once so all 8 KV gathers run back-to-back.
        unsafe {
            bias.view().reshape::<Chips, m![
                { Tiles<Rows, N> } / 4,
                Tiles4,
                { TileRows<Rows, N> },
                { Layout<Rows>::Lanes },
                Windows / 2,
                Win2,
                Cache
            ]>()
        }
        .tile::<m![{ Tiles<Rows, N> } / 4], 1, m![
            { Tiles<Rows, N> } / 4 = 1 # ({ Tiles<Rows, N> } / 4),
            Tiles4,
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            Windows / 2,
            Win2,
            Cache
        ]>(0)
        .tile::<m![Windows / 2], 1, m![
            { Tiles<Rows, N> } / 4 = 1 # ({ Tiles<Rows, N> } / 4),
            Tiles4,
            { TileRows<Rows, N> },
            { Layout<Rows>::Lanes },
            Windows / 2 = 1 # (Windows / 2),
            Win2,
            Cache
        ]>(0)
        .to_dm_view(&mut device.tdma, all_bias.view_mut());

        let load_win = |device: &mut Device, tile: usize, at: usize| {
            // SAFETY: `(tile, at)` is contiguous inside `entries4x2`.
            let entries: TileEntries<Rows, N, Chips> = unsafe {
                entries4x2
                    .view()
                    .tile::<m![Tiles4], 1, m![
                        Tiles4 = 1 # Tiles4,
                        Win2,
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        BlockIndex
                    ]>(tile)
                    .tile::<m![Win2], 1, m![
                        Tiles4 = 1 # Tiles4,
                        Win2 = 1 # Win2,
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        BlockIndex
                    ]>(at)
                    .alias()
            };
            let in_dm: InDm<Rows, KvHeads, Head, TileRows<Rows, N>, Chips> = history
                .blocks
                .tokens
                .gather::<m![1], m![Block, KeyValue, KvHeads, Head]>()
                .by_byte_offsets(&entries)
                .to_dm(&mut device.tdma);
            // SAFETY: four 16-token blocks fill 64 shard slots in identical order.
            let chunk: Chunk<Rows, KvHeads, Head, TileRows<Rows, N>, Chips> =
                unsafe { in_dm.reshape() };
            chunk
        };

        let bias_at = |tile: usize, at: usize| {
            all_bias
                .view()
                .tile::<m![Tiles4], 1, m![
                    Tiles4 = 1 # Tiles4,
                    { TileRows<Rows, N> },
                    Win2,
                    Cache % 64
                ]>(tile)
                .tile::<m![Win2], 1, m![
                    Tiles4 = 1 # Tiles4,
                    { TileRows<Rows, N> },
                    Win2 = 1 # Win2,
                    Cache % 64
                ]>(at)
        };

        let qs = [
            load_q(device, 0),
            load_q(device, 1),
            load_q(device, 2),
            load_q(device, 3),
        ];
        let mut ch0 = load_win(device, 0, 0);
        #[unroll]
        for t in 0..3 {
            let ch1 = load_win(device, t, 1);
            let (o, m_s, l_s) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_first::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    qs[t].view(),
                    ch0.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    ch0.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    bias_at(t, 0),
                );
            drop(ch0);
            let ch_next0 = load_win(device, t + 1, 0);
            let (o, m_s, l_s) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_next::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    qs[t].view(),
                    ch1.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    ch1.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    bias_at(t, 1),
                    o,
                    m_s,
                    l_s,
                );
            drop(ch1);
            let merged =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_online(
                    device, o, m_s, l_s,
                );
            store_tile(device, t, merged);
            ch0 = ch_next0;
        }
        let ch1 = load_win(device, 3, 1);
        on_tail(device);
        let (o, m_s, l_s) =
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_first::<
                TileRows<Rows, N>,
                _,
                _,
                _,
            >(
                device,
                qs[3].view(),
                ch0.view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                ch0.view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                bias_at(3, 0),
            );
        drop(ch0);
        let (o, m_s, l_s) =
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_next::<
                TileRows<Rows, N>,
                _,
                _,
                _,
            >(
                device,
                qs[3].view(),
                ch1.view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                ch1.view()
                    .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                bias_at(3, 1),
                o,
                m_s,
                l_s,
            );
        drop(ch1);
        drop(qs);
        drop(all_bias);
        let merged =
            <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_online(
                device, o, m_s, l_s,
            );
        store_tile(device, 3, merged);
    }

    pub(super) fn pass_4tiles_2win_with<
        Rows: AxisName,
        Windows: AxisName,
        Source,
        Chips: M,
        const N: usize,
    >(
        &self,
        device: &mut Device,
        (history, bias): (&Source, &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>),
        load_staged: impl Fn(
            &mut Device,
            usize,
        ) -> DmTensor<
            bf16,
            Chips,
            Cluster<Rows>,
            Merged<Rows, KvHeads>,
            m![{ TileRows<Rows, N> }, Groups, Head],
        >,
        mut store_tile: impl FnMut(
            &mut Device,
            usize,
            shard::Attended<TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>>,
        ),
    ) where
        Source: Op<(usize, Pass<N>), Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, N>, Chips>>,
    {
        type Shards<Rows, KvHeads, Groups, Head, const SCALE: usize, const N: usize, Chips> =
            TileShards<Rows, KvHeads, Groups, Head, SCALE, N, Chips>;

        let load_q = |device: &mut Device,
                      tile: usize|
         -> Query<Rows, KvHeads, Groups, Head, TileRows<Rows, N>, Chips> {
            let staged = load_staged(device, tile);
            device
                .sub
                .begin(staged.view())
                .fetch::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
                .switch::<CacheSlices<Rows, KvHeads>, m![{ TileRows<Rows, N> }, Groups, Head / 16]>(
                    SwitchConfig::CustomBroadcast { ring_size: 8 },
                )
                .collect::<m![{ TileRows<Rows, N> }, Groups, Head / 16], m![Head % 16]>()
                .commit_trim::<m![Head % 16]>()
                .commit()
        };

        let load_win = |device: &mut Device, tile: usize, at: usize| {
            let chunk = history.forward(&mut *device, (at, Pass::<N>(tile)));
            let mut admitted = Bias::<Rows, KvHeads, TileRows<Rows, N>, Chips>::new();
            bias.view()
                .tile::<m![Windows], 1, m![Rows, Windows = 1 # Windows, Cache]>(at)
                .tile::<Tiles<Rows, N>, 1, m![
                    { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    Windows = 1 # Windows,
                    Cache
                ]>(tile)
                .to_dm_view(&mut device.tdma, admitted.view_mut());
            (chunk, admitted)
        };

        for pair in 0..2 {
            let t0 = 2 * pair;
            let t1 = t0 + 1;
            let q0 = load_q(device, t0);
            let (ch00, b00) = load_win(device, t0, 0);
            let (ch01, b01) = load_win(device, t0, 1);
            let (o0, m0_s, l0_s) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_first::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    q0.view(),
                    ch00.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    ch00.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    b00.view(),
                );
            drop(ch00);
            drop(b00);
            let q1 = load_q(device, t1);
            let (ch10, b10) = load_win(device, t1, 0);
            let (o0, m0_s, l0_s) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_next::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    q0.view(),
                    ch01.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    ch01.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    b01.view(),
                    o0,
                    m0_s,
                    l0_s,
                );
            drop(ch01);
            drop(b01);
            drop(q0);
            let m0 =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_online(
                    device, o0, m0_s, l0_s,
                );
            store_tile(device, t0, m0);

            let (ch11, b11) = load_win(device, t1, 1);
            let (o1, m1_s, l1_s) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_first::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    q1.view(),
                    ch10.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    ch10.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    b10.view(),
                );
            drop(ch10);
            drop(b10);
            let (o1, m1_s, l1_s) =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::attend_online_next::<
                    TileRows<Rows, N>,
                    _,
                    _,
                    _,
                >(
                    device,
                    q1.view(),
                    ch11.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(0),
                    ch11.view()
                        .tile::<m![KeyValue], 1, Half<TileRows<Rows, N>, Head>>(1),
                    b11.view(),
                    o1,
                    m1_s,
                    l1_s,
                );
            drop(ch11);
            drop(b11);
            drop(q1);
            let m1 =
                <Shards<Rows, KvHeads, Groups, Head, SCALE, N, Chips> as shard::Partition>::merge_online(
                    device, o1, m1_s, l1_s,
                );
            store_tile(device, t1, m1);
        }
    }

    pub(super) fn pass_hbm_4tiles_2win<
        Rows: AxisName,
        Windows: AxisName,
        Source,
        Chips: M,
        const N: usize,
    >(
        &self,
        device: &mut Device,
        (query, history, bias): (
            HbmTensorView<'_, bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
            &Source,
            &HbmTensor<f32, Chips, m![Rows, Windows, Cache]>,
        ),
        out: &mut HbmTensor<bf16, Chips, m![Rows, KvHeads, Groups, Head]>,
    ) where
        Source: Op<(usize, Pass<N>), Output = Chunk<Rows, KvHeads, Head, TileRows<Rows, N>, Chips>>,
    {
        self.pass_4tiles_2win_with::<Rows, Windows, Source, Chips, N>(
            device,
            (history, bias),
            |device, tile| {
                let mut staged: DmTensor<
                    bf16,
                    Chips,
                    Cluster<Rows>,
                    Merged<Rows, KvHeads>,
                    m![{ TileRows<Rows, N> }, Groups, Head],
                > = DmTensor::new();
                // SAFETY: `Rows` splits into `[Tiles, TileRows, Lanes]` in row order.
                unsafe {
                    query.clone().reshape::<Chips, m![
                        { Tiles<Rows, N> },
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        KvHeads,
                        Groups,
                        Head
                    ]>()
                }
                .tile::<Tiles<Rows, N>, 1, m![
                    { Tiles<Rows, N> } = 1 # ({ Tiles<Rows, N> }),
                    { TileRows<Rows, N> },
                    { Layout<Rows>::Lanes },
                    KvHeads,
                    Groups,
                    Head
                ]>(tile)
                .to_dm_view(&mut device.tdma, staged.view_mut());
                staged
            },
            |device, tile, merged| {
                // SAFETY: `Rows` splits into `[Tiles, TileRows, Lanes]` in row order.
                let dst = unsafe {
                    out.view_mut().reshape::<Chips, m![
                        { Tiles<Rows, N> },
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        KvHeads,
                        Groups,
                        Head
                    ]>()
                };
                merged.view().to_hbm_view(
                    &mut device.tdma,
                    dst.tile::<Tiles<Rows, N>, 1, m![
                        { Tiles<Rows, N> } = 1 #{!} ({ Tiles<Rows, N> }),
                        { TileRows<Rows, N> },
                        { Layout<Rows>::Lanes },
                        KvHeads,
                        Groups,
                        Head
                    ]>(tile),
                );
            },
        );
    }
}

/// Attention in the partition the chunk was gathered in: each shard scores its own 64 slots and
/// normalises them by its own sum, so the partial it returns is already the shard's attention.
fn attend<
    Rows: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    const SCALE: usize,
    Chips: M,
>(
    device: &mut Device,
    query: &Query<Rows, KvHeads, Groups, Head, RowGroups<Rows>, Chips>,
    chunk: &Chunk<Rows, KvHeads, Head, RowGroups<Rows>, Chips>,
    bias: &Bias<Rows, KvHeads, RowGroups<Rows>, Chips>,
) -> (
    Partial<Rows, KvHeads, Groups, Head, SCALE, Chips>,
    Local<Rows, KvHeads, Groups, Head, SCALE, Chips>,
) {
    let mut partial = Partial::<Rows, KvHeads, Groups, Head, SCALE, Chips>::new();
    let mut lse = Local::<Rows, KvHeads, Groups, Head, SCALE, Chips>::new();
    #[unroll]
    for tile in 0..<Tiles<Rows> as M>::SIZE {
        <Partition<Rows, KvHeads, Groups, Head, SCALE, RowGroups<Rows>, Chips> as shard::Partition>::attend::<TileRows<Rows>, _, _, _, _, _>(
            device,
            query
                .view()
                .tile::<Tiles<Rows>, 1, m![{ Tiles<Rows> } = 1 # ({ Tiles<Rows> }), { TileRows<Rows> }, Groups, Head]>(tile),
            chunk
                .view()
                .tile::<m![KeyValue], 1, Half<RowGroups<Rows>, Head>>(0)
                .tile::<Tiles<Rows>, 1, m![
                    { Tiles<Rows> } = 1 # ({ Tiles<Rows> }), { TileRows<Rows> }, KeyValue = 1 # 2, Cache % 64, Head
                ]>(tile),
            chunk
                .view()
                .tile::<m![KeyValue], 1, Half<RowGroups<Rows>, Head>>(1)
                .tile::<Tiles<Rows>, 1, m![
                    { Tiles<Rows> } = 1 # ({ Tiles<Rows> }), { TileRows<Rows> }, KeyValue = 1 # 2, Cache % 64, Head
                ]>(tile),
            bias.view()
                .tile::<Tiles<Rows>, 1, m![{ Tiles<Rows> } = 1 # ({ Tiles<Rows> }), { TileRows<Rows> }, Cache % 64]>(tile),
            partial
                .view_mut()
                .tile::<Tiles<Rows>, 1, m![{ Tiles<Rows> } = 1 #{!} ({ Tiles<Rows> }), { TileRows<Rows> }, Groups, Head]>(tile),
            lse.view_mut().tile::<Tiles<Rows>, 1, m![
                { Tiles<Rows> } = 1 #{!} ({ Tiles<Rows> }), { TileRows<Rows> }, Groups, 1 # 8
            ]>(tile),
        );
    }
    (partial, lse)
}

pub(crate) const fn context(context: Context) -> Context {
    crate::specialize::attention::context(context)
}

const _: () = {
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

#[cfg(test)]
mod tests {
    use crate::Op;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    use super::shard::Partition;
    use super::{Cache, Chip, KeyValue, Live, Paged, Windowed};
    use crate::ops::attention::geometry::QueryGroups;
    use crate::ops::attention::tests::{Blocks, Chunks, Head, KvHeads};
    use crate::ops::index::table::BlockCounts;
    use crate::ops::index::table::block_counts;
    use crate::ops::index::table::{BlockIndex, PADDING_BIAS, TEST_TOKENS};
    use crate::ops::normalization::tests::random;
    use crate::tensor::axis::Rows;
    use crate::tensor::axis::{Eight, Single, Sixteen};
    use crate::tensor::cache::Block;
    use crate::tensor::live::tests::count;
    use crate::tensor::scalar::Value;
    use crate::tests::DEVICE;
    use std::f32::consts::FRAC_1_SQRT_2;
    use std::iter::repeat_n;

    axes![Groups = 2];

    type PrefixGroups = QueryGroups<4>;

    /// The score multiplier of 128-wide heads, `1 / sqrt(128)`.
    const INVERSE_ROOT: usize = (FRAC_1_SQRT_2 / 8.0).to_bits() as usize;

    type Query<Count> = HbmTensor<bf16, Chip, m![Count, KvHeads, Groups, Head]>;

    type Source<Count, Depth = Chunks> =
        HbmTensor<bf16, Chip, m![Count, Depth, Cache, KeyValue, KvHeads, Head]>;

    type Bias<Count, Depth = Chunks> = HbmTensor<f32, Chip, m![Count, Depth, Cache]>;
    type Output<Count> = HbmTensor<bf16, Chip, m![KvHeads, Count, Groups, Head]>;

    type PrefixQuery<Count> = HbmTensor<bf16, Chip, m![Count, KvHeads, PrefixGroups, Head]>;
    type PrefixOutput<Count> = HbmTensor<bf16, Chip, m![KvHeads, Count, PrefixGroups, Head]>;

    #[device(chip = 1)]
    fn attend_rows<const SCALE: usize>(
        device: &mut Device,
        attention: &Windowed<KvHeads, Groups, Head, SCALE>,
        query: &Query<Eight>,
        source: &Source<Eight>,
        bias: &Bias<Eight>,
        rest: &Value,
        output: &mut Output<Eight>,
    ) {
        let query: super::Heads<Eight, KvHeads, Groups, Head> = query.to_dm(&mut device.tdma);
        attention
            .forward(
                &mut *device,
                (&query, &super::Envelope(source), bias, rest, Live::all()),
            )
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }

    #[device(chip = 1)]
    fn attend_row(
        device: &mut Device,
        query: &Query<Single>,
        source: &Source<Single>,
        bias: &Bias<Single>,
        rest: &Value,
        output: &mut Output<Single>,
    ) {
        let query: super::Heads<Single, KvHeads, Groups, Head> = query.to_dm(&mut device.tdma);
        Windowed::<KvHeads, Groups, Head, INVERSE_ROOT>::default()
            .forward(
                &mut *device,
                (&query, &super::Envelope(source), bias, rest, Live::all()),
            )
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }

    #[device(chip = 1)]
    fn gather_rows<Count: AxisName>(
        device: &mut Device,
        blocks: &Blocks,
        table: &HbmTensor<i32, Chip, m![Count, Chunks, BlockIndex]>,
        lengths: &BlockCounts<Count, Chunks>,
        output: &mut HbmTensor<bf16, Chip, m![Chunks, Count, Cache, KeyValue, KvHeads, Head]>,
    ) {
        let history = Paged {
            blocks,
            table,
            lengths,
        };
        for w in 0..Chunks::SIZE {
            history.forward(&mut *device, w).view().to_hbm_view(
                &mut device.tdma,
                output.view_mut().tile::<m![Chunks], 1, m![
                    Chunks = 1 #{!} Chunks, Count, Cache, KeyValue, KvHeads, Head
                ]>(w),
            );
        }
    }

    /// Every table entry writes its block's rows, in order, on the `Block::SIZE` chunk slots at the
    /// entry's position, for `Count` rows whose tables name the pool's blocks in different orders.
    async fn gathers_each_block_onto_its_slots_for<Count: AxisName>() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(gather_rows.topology());
        let row_len = KeyValue::SIZE * KvHeads::SIZE * Head::SIZE;
        let rows = random(TEST_TOKENS * row_len, 0x5851_f42d_4c95_7f2d);
        let blocks = Blocks::from_rows(&mut device, rows.clone()).await;
        let entries = Chunks::SIZE * Cache::SIZE / Block::SIZE;
        let block = |row: usize, at: usize| (3 + row * 37 + at * 11) % (TEST_TOKENS / Block::SIZE);
        let table = HostTensor::<i32, m![Count, Chunks, BlockIndex]>::from_vec(
            (0..Count::SIZE)
                .flat_map(|row| {
                    (0..entries).map(move |at| block(row, at) as i32 * <Blocks>::BLOCK_STRIDE)
                })
                .collect::<Vec<_>>(),
        )
        .to_hbm::<Chip, m![Count, Chunks, BlockIndex]>(&mut device.pdma)
        .await
        .unwrap();
        let mut host =
            HostTensor::<bf16, m![Chunks, Count, Cache, KeyValue, KvHeads, Head]>::zero();
        let mut output = host
            .to_hbm::<Chip, m![Chunks, Count, Cache, KeyValue, KvHeads, Head]>(&mut device.pdma)
            .await
            .unwrap();
        let lengths = block_counts::<Count, Chunks>(vec![
            i32::try_from(Chunks::SIZE * Cache::SIZE)
                .unwrap();
            Count::SIZE
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        launch(
            gather_rows,
            (&mut device, &blocks, &table, &lengths, &mut output),
        )
        .await
        .unwrap();
        output
            .to_host::<m![Chunks, Count, Cache, KeyValue, KvHeads, Head]>(&mut device.pdma)
            .output(&mut host)
            .await
            .unwrap();
        let chunk = host.into_vec();

        for row in 0..Count::SIZE {
            for slot in 0..Chunks::SIZE * Cache::SIZE {
                let pool_row = block(row, slot / Block::SIZE) * Block::SIZE + slot % Block::SIZE;
                let at =
                    (slot / Cache::SIZE * Count::SIZE + row) * Cache::SIZE + slot % Cache::SIZE;
                let got = &chunk[at * row_len..][..row_len];
                let want = &rows[pool_row * row_len..][..row_len];
                assert!(
                    got.iter()
                        .zip(want)
                        .all(|(got, want)| got.to_bits() == want.to_bits()),
                    "row {row} slot {slot} does not hold pool row {pool_row}"
                );
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn gathers_each_block_onto_its_slots() {
        gathers_each_block_onto_its_slots_for::<Eight>().await;
    }

    /// The two valid slots of a row, distinct across rows and in different blocks of eight.
    fn valid(row: usize) -> [usize; 2] {
        let first = 37 + row * 61;
        [first, (first + 259) % Cache::SIZE]
    }

    /// A slot's value as the chunk encodes it.
    fn encoded(slot: usize) -> f32 {
        bf16::from_f32(slot as f32 / Cache::SIZE as f32).to_f32()
    }

    /// Every value row encodes its slot and each row's bias admits two slots in different blocks,
    /// so a row attends to their mean, for eight rows at once and for a row alone.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_only_to_the_valid_slots_of_each_row() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attend_rows.topology());
        let rest = count(0).to_hbm(&mut device.pdma).await.unwrap();
        let slot = |at: usize| (at / (KeyValue::SIZE * KvHeads::SIZE * Head::SIZE)) % Cache::SIZE;
        let chunk: Vec<bf16> = (0..Eight::SIZE
            * Chunks::SIZE
            * Cache::SIZE
            * KeyValue::SIZE
            * KvHeads::SIZE
            * Head::SIZE)
            .map(|at| {
                let key = at / (KvHeads::SIZE * Head::SIZE) % KeyValue::SIZE == 0;
                bf16::from_f32(if key { 0.0 } else { encoded(slot(at)) })
            })
            .collect();
        let bias: Vec<f32> = (0..Eight::SIZE)
            .flat_map(|row| {
                (0..Chunks::SIZE * Cache::SIZE).map(move |at| {
                    if valid(row).contains(&at) {
                        0.0
                    } else {
                        PADDING_BIAS
                    }
                })
            })
            .collect();
        let query = HostTensor::<bf16, m![Eight, KvHeads, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let window_hbm =
            HostTensor::<bf16, m![Eight, Chunks, Cache, KeyValue, KvHeads, Head]>::from_vec(
                chunk.clone(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let bias_hbm: Bias<Eight> =
            HostTensor::<f32, m![Eight, Chunks, Cache]>::from_vec(bias.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let mut output = HostTensor::<bf16, m![KvHeads, Eight, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(
            attend_rows,
            (
                &mut device,
                &Windowed::<KvHeads, Groups, Head, INVERSE_ROOT>::default(),
                &query,
                &window_hbm,
                &bias_hbm,
                &rest,
                &mut output,
            ),
        )
        .await
        .unwrap();
        let batched = output
            .to_host::<m![KvHeads, Eight, Groups, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, value) in batched.iter().enumerate() {
            let row = at / (Groups::SIZE * Head::SIZE) % Eight::SIZE;
            let want = valid(row).map(encoded).iter().sum::<f32>() / 2.0;
            assert!(
                (value.to_f32() - want).abs() <= 1.0 / 512.0,
                "index {at} of row {row}: got {}, want {want}",
                value.to_f32()
            );
        }

        let per_row = Chunks::SIZE * Cache::SIZE * KeyValue::SIZE * KvHeads::SIZE * Head::SIZE;
        let query = HostTensor::<bf16, m![Single, KvHeads, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let window_hbm =
            HostTensor::<bf16, m![Single, Chunks, Cache, KeyValue, KvHeads, Head]>::from_vec(
                chunk[..per_row].to_vec(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let bias_hbm = HostTensor::<f32, m![Single, Chunks, Cache]>::from_vec(
            bias[..Chunks::SIZE * Cache::SIZE].to_vec(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let mut output = HostTensor::<bf16, m![KvHeads, Single, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(
            attend_row,
            (
                &mut device,
                &query,
                &window_hbm,
                &bias_hbm,
                &rest,
                &mut output,
            ),
        )
        .await
        .unwrap();
        let alone = output
            .to_host::<m![KvHeads, Single, Groups, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let batched_row: Vec<bf16> = batched
            .chunks_exact(Eight::SIZE * Groups::SIZE * Head::SIZE)
            .flat_map(|head| head[..Groups::SIZE * Head::SIZE].to_vec())
            .collect();
        assert_eq!(alone, batched_row, "one row alone differs from row 0");
    }

    /// A history whose chunks hold the given constants, admitting the slots of the ones named.
    /// Chunks past the lists hold nothing and admit nothing, so a caller need only describe the
    /// chunks it cares about however wide the envelope grows.
    async fn constant_history(values: &[f32], admitted: &[bool]) -> Vec<bf16> {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attend_rows.topology());
        let rest = count(admitted.len() - 1)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let query = HostTensor::<bf16, m![Eight, KvHeads, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let chunk =
            HostTensor::<bf16, m![Eight, Chunks, Cache, KeyValue, KvHeads, Head]>::from_vec(
                (0..Eight::SIZE
                    * Chunks::SIZE
                    * Cache::SIZE
                    * KeyValue::SIZE
                    * KvHeads::SIZE
                    * Head::SIZE)
                    .map(|at| {
                        let key = at / (KvHeads::SIZE * Head::SIZE) % KeyValue::SIZE == 0;
                        let w = at / (Cache::SIZE * KeyValue::SIZE * KvHeads::SIZE * Head::SIZE)
                            % Chunks::SIZE;
                        bf16::from_f32(if key {
                            0.0
                        } else {
                            *values.get(w).unwrap_or(&0.0)
                        })
                    }),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let bias: Bias<Eight> = HostTensor::<f32, m![Eight, Chunks, Cache]>::from_vec(
            (0..Eight::SIZE).flat_map(|row| {
                (0..Chunks::SIZE * Cache::SIZE).map(move |at| {
                    let slot = at % Cache::SIZE;
                    if *admitted.get(at / Cache::SIZE).unwrap_or(&false)
                        && slot % 8 == 0
                        && slot / 8 <= row
                    {
                        0.0
                    } else {
                        PADDING_BIAS
                    }
                })
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let mut output = HostTensor::<bf16, m![KvHeads, Eight, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(
            attend_rows,
            (
                &mut device,
                &Windowed::<KvHeads, Groups, Head, INVERSE_ROOT>::default(),
                &query,
                &chunk,
                &bias,
                &rest,
                &mut output,
            ),
        )
        .await
        .unwrap();
        output
            .to_host::<m![KvHeads, Eight, Groups, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_row_attends_to_valid_slots_in_its_second_window() {
        let attended = constant_history(&[0.125, 0.625], &[false, true]).await;

        for value in attended {
            assert!(
                (value.to_f32() - 0.625).abs() <= 1.0 / 512.0,
                "got {}, want 0.625",
                value.to_f32()
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn equally_weighted_windows_attend_to_the_mean_of_their_constants() {
        let attended = constant_history(&[0.125, 0.625], &[true, true]).await;

        for value in attended {
            assert!(
                (value.to_f32() - 0.375).abs() <= 1.0 / 512.0,
                "got {}, want 0.375",
                value.to_f32()
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn attends_full_history() {
        let attended = constant_history(&[0.125, 0.25, 0.5, 0.625], &[true; 4]).await;
        assert!(
            attended
                .iter()
                .all(|value| (value.to_f32() - 0.375).abs() <= 1.0 / 512.0)
        );
    }

    #[device(chip = 1)]
    fn attend_prefix<Count: AxisName>(
        device: &mut Device,
        query: &PrefixQuery<Count>,
        blocks: &Blocks,
        table: &HbmTensor<i32, Chip, m![Count, Chunks, BlockIndex]>,
        lengths: &BlockCounts<Count, Chunks>,
        bias: &Bias<Count>,
        (rest, live): (&Value, &Value),
        output: &mut PrefixOutput<Count>,
    ) {
        let query: super::Heads<Count, KvHeads, PrefixGroups, Head> = query.to_dm(&mut device.tdma);
        let history = Paged {
            blocks,
            table,
            lengths,
        };
        Windowed::<KvHeads, PrefixGroups, Head, INVERSE_ROOT>::default()
            .forward(
                &mut *device,
                (&query, &history, bias, rest, Live::<(), Count>::read(live)),
            )
            .view()
            .to_hbm_view(&mut device.tdma, output.view_mut());
    }

    /// Rows `0..live` of `Count` attend over the prefix of the bank each names, through a
    /// scratch poisoned past every prefix; later rows are not live and write nothing checked.
    async fn prefix<Count: AxisName>(rows: &[usize], live: usize) {
        const LENGTHS: [usize; 8] = [0, 1, 63, 64, 65, 511, 512, 513];
        const SHORTER: [usize; 8] = [0, 0, 1, 63, 64, 65, 511, 512];
        assert_eq!(rows.len(), Count::SIZE);
        let query = |bank: usize, group: usize| {
            bf16::from_f32(0.5 + bank as f32 / 8.0 + group as f32 / 4.0)
        };
        let key = |token: usize, head: usize| {
            bf16::from_f32(((token * 3 + head) % 17) as f32 / 32.0 - 0.25)
        };
        let value = |bank: usize, token: usize, head: usize, channel: usize| {
            bf16::from_f32(
                (((token * 3 + head * 5 + bank * 7) % 29) as f32 - 14.0)
                    / 16.0
                    / (1 << (channel % 4)) as f32,
            )
        };
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attend_prefix.topology());
        let rest = count(1).to_hbm(&mut device.pdma).await.unwrap();
        let live_rows = count(live).to_hbm(&mut device.pdma).await.unwrap();
        let blocks = Blocks::from_rows(
            &mut device,
            (0..TEST_TOKENS * KeyValue::SIZE * KvHeads::SIZE * Head::SIZE)
                .map(|at| {
                    let channel = at % Head::SIZE;
                    let head = at / Head::SIZE % KvHeads::SIZE;
                    let kind = at / (Head::SIZE * KvHeads::SIZE) % KeyValue::SIZE;
                    let position = at / (Head::SIZE * KvHeads::SIZE * KeyValue::SIZE);
                    let bank = position / 1024;
                    let token = position % 1024;
                    if token >= LENGTHS[bank] {
                        bf16::from_f32(match (token + channel + kind) % 4 {
                            0 => f32::NAN,
                            1 => -f32::NAN,
                            2 => f32::INFINITY,
                            _ => f32::NEG_INFINITY,
                        })
                    } else if kind == 0 {
                        key(token, head)
                    } else {
                        value(bank, token, head, channel)
                    }
                })
                .collect(),
        )
        .await;
        let table = HostTensor::<i32, m![Count, Chunks, BlockIndex]>::from_vec(
            rows.iter().flat_map(|&row| {
                (0..Chunks::SIZE * Cache::SIZE / Block::SIZE).map(move |at| {
                    (((row % 8) * 1024 / Block::SIZE + at % (1024 / Block::SIZE)) as i32)
                        * <Blocks>::BLOCK_STRIDE
                })
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let query_hbm = HostTensor::<bf16, m![Count, KvHeads, PrefixGroups, Head]>::from_vec(
            rows.iter().flat_map(|&row| {
                (0..KvHeads::SIZE * PrefixGroups::SIZE * Head::SIZE)
                    .map(move |at| query(row % 8, at / Head::SIZE % PrefixGroups::SIZE))
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let mut output =
            HostTensor::<bf16, m![KvHeads, Count, PrefixGroups, Head]>::from_vec(repeat_n(
                bf16::from_f32(f32::NAN),
                KvHeads::SIZE * Count::SIZE * PrefixGroups::SIZE * Head::SIZE,
            ))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        for (phase, admitted) in [LENGTHS, SHORTER, LENGTHS].into_iter().enumerate() {
            let lengths = rows
                .iter()
                .map(|&row| if row < 8 { admitted[row] } else { 0 })
                .collect::<Vec<_>>();
            // The first launch fills scratch with poisoned tails; later launches reuse it
            // while the gather writes only the shorter readable prefix.
            let lengths_hbm: BlockCounts<Count, Chunks> =
                block_counts::<Count, Chunks>(lengths.iter().map(|&length| {
                    if phase == 0 {
                        TEST_TOKENS as i32
                    } else {
                        length as i32
                    }
                }))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let bias = HostTensor::<f32, m![Count, Chunks, Cache]>::from_vec(
                lengths.iter().flat_map(|&length| {
                    (0..Chunks::SIZE * Cache::SIZE)
                        .map(move |token| if token < length { 0.0 } else { PADDING_BIAS })
                }),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            launch(
                attend_prefix,
                (
                    &mut device,
                    &query_hbm,
                    &blocks,
                    &table,
                    &lengths_hbm,
                    &bias,
                    (&rest, &live_rows),
                    &mut output,
                ),
            )
            .await
            .unwrap();
            let got = output
                .to_host::<m![KvHeads, Count, PrefixGroups, Head]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (row, (&bank, &length)) in rows.iter().zip(&lengths).enumerate().take(live) {
                for head in 0..KvHeads::SIZE {
                    for group in 0..PrefixGroups::SIZE {
                        let scores = (0..length)
                            .map(|token| {
                                Head::SIZE as f64
                                    * query(bank % 8, group).to_f32() as f64
                                    * key(token, head).to_f32() as f64
                                    * f32::from_bits(INVERSE_ROOT as u32) as f64
                            })
                            .collect::<Vec<_>>();
                        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights = scores
                            .iter()
                            .map(|&score| (score - top).exp())
                            .collect::<Vec<_>>();
                        let total = weights.iter().sum::<f64>();
                        for channel in 0..Head::SIZE {
                            let want = if length == 0 {
                                0.0
                            } else {
                                weights
                                    .iter()
                                    .enumerate()
                                    .map(|(token, &weight)| {
                                        weight
                                            * value(bank % 8, token, head, channel).to_f32() as f64
                                    })
                                    .sum::<f64>()
                                    / total
                            } as f32;
                            let at = ((head * Count::SIZE + row) * PrefixGroups::SIZE + group)
                                * Head::SIZE
                                + channel;
                            let found = got[at].to_f32();
                            assert!(
                                found.is_finite(),
                                "phase {phase} row {row} length {length} index {at}: {found}"
                            );
                            let error = (found - want).abs();
                            assert!(
                                error <= 1.0 / 128.0,
                                "phase {phase} row {row} length {length} index {at}: {found} != {want}"
                            );
                            if length == 0 {
                                assert_eq!(found, 0.0, "empty row {row}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn wide_rows_preserve_prefix() {
        prefix::<Rows<64>>(
            &(0..64)
                .map(|row| (row * 3 + row / 8) % 8)
                .collect::<Vec<_>>(),
            64,
        )
        .await;
    }

    /// Fewer live rows than the envelope attend each of their groups alone: five whole groups and
    /// a partial sixth, every prefix length among them, attend as when every row is live.
    #[tokio::test(flavor = "current_thread")]
    async fn live_groups_attend_alone() {
        prefix::<Rows<64>>(
            &(0..64)
                .map(|row| (row * 3 + row / 8) % 8)
                .collect::<Vec<_>>(),
            41,
        )
        .await;
    }

    /// One live row of a wide envelope attends alone.
    #[tokio::test(flavor = "current_thread")]
    async fn one_live_row_attends_alone() {
        prefix::<Rows<64>>(&(0..64).map(|row| (row + 7) % 8).collect::<Vec<_>>(), 1).await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn wide_partial_rows_zero() {
        prefix::<Rows<64>>(
            &(0..64)
                .map(|row| if row < 47 { (row * 5 + row / 8) % 8 } else { 8 })
                .collect::<Vec<_>>(),
            64,
        )
        .await;
    }

    /// Four row groups fill one pass: the batch attends in a single trip.
    #[tokio::test(flavor = "current_thread")]
    async fn full_pass_rows_preserve_prefix() {
        prefix::<Rows<32>>(
            &(0..32)
                .map(|row| (row * 3 + row / 8) % 8)
                .collect::<Vec<_>>(),
            32,
        )
        .await;
    }

    /// A pass whose rows all read empty histories writes zeros beside a pass that attends.
    #[tokio::test(flavor = "current_thread")]
    async fn empty_pass_rows_zero() {
        prefix::<Rows<64>>(
            &(0..64)
                .map(|row| if row < 32 { (row * 5 + row / 8) % 8 } else { 8 })
                .collect::<Vec<_>>(),
            64,
        )
        .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn tail_preserves_prefix() {
        prefix::<Eight>(&[0, 1, 2, 3, 4, 5, 6, 7], 8).await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rows_remain_independent() {
        prefix::<Sixteen>(&[7, 6, 5, 4, 3, 2, 1, 0, 8, 9, 10, 11, 12, 13, 14, 15], 16).await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn empty_history_zero() {
        prefix::<Single>(&[0], 1).await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn preserves_short_history() {
        let lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attend_one.topology());
        let query = HostTensor::<bf16, m![Eight, KvHeads, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let chunk =
            HostTensor::<bf16, m![Eight, Single, Cache, KeyValue, KvHeads, Head]>::from_vec(
                (0..Eight::SIZE * Cache::SIZE * KeyValue::SIZE * KvHeads::SIZE * Head::SIZE).map(
                    |at| {
                        bf16::from_f32(if at / (KvHeads::SIZE * Head::SIZE) % KeyValue::SIZE == 0 {
                            0.0
                        } else {
                            0.375
                        })
                    },
                ),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let bias = HostTensor::<f32, m![Eight, Single, Cache]>::from_vec(
            (0..Eight::SIZE).flat_map(|row| {
                (0..Cache::SIZE).map(move |slot| {
                    if slot % 8 == 0 && slot / 8 <= row {
                        0.0
                    } else {
                        PADDING_BIAS
                    }
                })
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let mut output = HostTensor::<bf16, m![KvHeads, Eight, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(
            attend_one,
            (&mut device, &query, &chunk, &bias, &mut output),
        )
        .await
        .unwrap();
        let one = output
            .to_host::<m![KvHeads, Eight, Groups, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        drop(device);
        drop(lease);
        let four = constant_history(&[0.375, f32::NAN, f32::NAN, f32::NAN], &[true]).await;
        assert!(
            one.iter().zip(&four).all(|(one, four)| one == four),
            "the envelope changed attention"
        );
        assert!(
            four.iter()
                .all(|value| (value.to_f32() - 0.375).abs() <= 1.0 / 512.0)
        );
    }

    #[device(chip = 1)]
    fn attend_one(
        device: &mut Device,
        query: &Query<Eight>,
        source: &Source<Eight, Single>,
        bias: &Bias<Eight, Single>,
        output: &mut Output<Eight>,
    ) {
        let chunk: super::Chunk<Eight, KvHeads, Head> = source.to_dm(&mut device.tdma);
        let query: super::Query<Eight, KvHeads, Groups, Head> = query.to_dm(&mut device.tdma);
        let bias: super::Bias<Eight, KvHeads> = bias.to_dm(&mut device.tdma);
        <super::Partition<Eight, KvHeads, Groups, Head, INVERSE_ROOT> as Partition>::windows(
            device,
            0,
            |device, _| {
                super::attend::<Eight, KvHeads, Groups, Head, INVERSE_ROOT, Chip>(
                    device, &query, &chunk, &bias,
                )
            },
        )
        .view()
        .to_hbm_view(&mut device.tdma, output.view_mut());
    }

    /// The weights of a row sum to one over the slots its bias admits, so a chunk holding one
    /// constant everywhere attends to that constant no matter how many slots a row admits. Each
    /// row here admits a different number, one slot in each of the shards up to its own index, so
    /// a normalisation counting shards rather than admitted slots reads a different wrong value in
    /// every row, and every row leaves some shard admitting nothing at all. The constant makes it
    /// independent of which slots those are, which is what this pins that
    /// [`attends_only_to_the_valid_slots_of_each_row`] does not.
    #[tokio::test(flavor = "current_thread")]
    async fn a_constant_window_attends_to_its_constant_however_many_slots_a_row_admits() {
        const VALUE: f32 = 0.375;
        // A shard holds 64 consecutive slots, so slot `at` sits in shard `at / 64`; row `r`
        // admits the first slot of each of the shards up to its own index, and none beyond.
        let admits = |row: usize, at: usize| at % 64 == 0 && at / 64 <= row;
        let admitted = |row: usize| row + 1;

        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attend_rows.topology());
        let rest = count(0).to_hbm(&mut device.pdma).await.unwrap();
        let chunk: Vec<bf16> = (0..Eight::SIZE
            * Chunks::SIZE
            * Cache::SIZE
            * KeyValue::SIZE
            * KvHeads::SIZE
            * Head::SIZE)
            .map(|at| {
                let key = at / (KvHeads::SIZE * Head::SIZE) % KeyValue::SIZE == 0;
                bf16::from_f32(if key { 0.0 } else { VALUE })
            })
            .collect();
        let bias: Vec<f32> = (0..Eight::SIZE)
            .flat_map(|row| {
                (0..Chunks::SIZE * Cache::SIZE)
                    .map(move |at| if admits(row, at) { 0.0 } else { PADDING_BIAS })
            })
            .collect();
        let query = HostTensor::<bf16, m![Eight, KvHeads, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let window_hbm =
            HostTensor::<bf16, m![Eight, Chunks, Cache, KeyValue, KvHeads, Head]>::from_vec(chunk)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let bias_hbm: Bias<Eight> = HostTensor::<f32, m![Eight, Chunks, Cache]>::from_vec(bias)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mut output = HostTensor::<bf16, m![KvHeads, Eight, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(
            attend_rows,
            (
                &mut device,
                &Windowed::<KvHeads, Groups, Head, INVERSE_ROOT>::default(),
                &query,
                &window_hbm,
                &bias_hbm,
                &rest,
                &mut output,
            ),
        )
        .await
        .unwrap();
        let attended = output
            .to_host::<m![KvHeads, Eight, Groups, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, value) in attended.iter().enumerate() {
            let row = at / (Groups::SIZE * Head::SIZE) % Eight::SIZE;
            assert!(
                (value.to_f32() - VALUE).abs() <= 1.0 / 512.0,
                "index {at} of row {row} admitting {} slots: got {}, want {VALUE}",
                admitted(row),
                value.to_f32()
            );
        }
    }

    /// A history whose slots carry chosen scores and values, run against a one-pass stable
    /// softmax over exactly the slots each row admits.
    ///
    /// [`constant_history`] pins the query to zero, so every slot scores the same and every
    /// window's log-sum-exp is equal: nothing there can tell a carry that weighs its two terms
    /// from one that averages them. Scoring the slots is what makes the running maximum and the
    /// two shares observable, and the oracle recomputes the whole attention in one pass so it
    /// shares no structure with the shard-local, folded, then merged form under test.
    ///
    /// The query is one everywhere, so a slot's logit is the sum of its key over `Head` times
    /// the leaf's `SCALE`; the oracle reads the keys back as `bf16` so the two agree on the input
    /// rather than on the arithmetic.
    ///
    /// Only the first `windows` are scored, the rest of the envelope holding nothing, so a caller
    /// need only describe the windows it asks for however wide the envelope grows.
    async fn scored_history<const SCALE: usize>(
        windows: usize,
        score: impl Fn(usize, usize) -> f32 + Copy,
        admits: impl Fn(usize, usize) -> bool + Copy,
    ) -> (Vec<bf16>, Vec<f32>) {
        const ROOT: f32 = 11.313_708;
        // Multiples of a sixteenth, and a per-dimension factor that is a power of two, so every
        // value the device sees is exact in `bf16` and a head-dimension mix-up cannot hide.
        let value = |w: usize, slot: usize, d: usize| {
            ((w * 7 + slot * 3) % 16) as f32 / 16.0 / (1 << (d % 4)) as f32
        };
        let key = |w: usize, slot: usize| bf16::from_f32(score(w, slot) / ROOT);
        let logit = |w: usize, slot: usize| {
            Head::SIZE as f32 * key(w, slot).to_f32() * f32::from_bits(SCALE as u32)
        };

        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attend_rows.topology());
        let rest = count(windows - 1).to_hbm(&mut device.pdma).await.unwrap();
        let query = HostTensor::<bf16, m![Eight, KvHeads, Groups, Head]>::from_vec(
            repeat_n(
                bf16::from_f32(1.0),
                Eight::SIZE * KvHeads::SIZE * Groups::SIZE * Head::SIZE,
            )
            .collect::<Vec<_>>(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let chunk =
            HostTensor::<bf16, m![Eight, Chunks, Cache, KeyValue, KvHeads, Head]>::from_vec(
                (0..Eight::SIZE
                    * Chunks::SIZE
                    * Cache::SIZE
                    * KeyValue::SIZE
                    * KvHeads::SIZE
                    * Head::SIZE)
                    .map(|at| {
                        let d = at % Head::SIZE;
                        let is_key = at / (KvHeads::SIZE * Head::SIZE) % KeyValue::SIZE == 0;
                        let slot = at / (KeyValue::SIZE * KvHeads::SIZE * Head::SIZE) % Cache::SIZE;
                        let w = at / (Cache::SIZE * KeyValue::SIZE * KvHeads::SIZE * Head::SIZE)
                            % Chunks::SIZE;
                        if w >= windows {
                            bf16::from_f32(0.0)
                        } else if is_key {
                            key(w, slot)
                        } else {
                            bf16::from_f32(value(w, slot, d))
                        }
                    }),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let bias: Bias<Eight> = HostTensor::<f32, m![Eight, Chunks, Cache]>::from_vec(
            (0..Eight::SIZE).flat_map(|row| {
                (0..Chunks::SIZE * Cache::SIZE)
                    .map(move |at| if admits(row, at) { 0.0 } else { PADDING_BIAS })
            }),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let mut output = HostTensor::<bf16, m![KvHeads, Eight, Groups, Head]>::zero()
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        launch(
            attend_rows,
            (
                &mut device,
                &Windowed::<KvHeads, Groups, Head, SCALE>::default(),
                &query,
                &chunk,
                &bias,
                &rest,
                &mut output,
            ),
        )
        .await
        .unwrap();
        let attended = output
            .to_host::<m![KvHeads, Eight, Groups, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        let mut want = vec![0.0f32; KvHeads::SIZE * Eight::SIZE * Groups::SIZE * Head::SIZE];
        for row in 0..Eight::SIZE {
            let live: Vec<(usize, usize)> = (0..windows)
                .flat_map(|w| (0..Cache::SIZE).map(move |slot| (w, slot)))
                .filter(|(w, slot)| admits(row, w * Cache::SIZE + slot))
                .collect();
            let top = live
                .iter()
                .map(|&(w, slot)| logit(w, slot))
                .fold(f32::NEG_INFINITY, f32::max);
            let shares: Vec<f32> = live
                .iter()
                .map(|&(w, slot)| (logit(w, slot) - top).exp())
                .collect();
            let total: f32 = shares.iter().sum();
            for d in 0..Head::SIZE {
                let attended: f32 = live
                    .iter()
                    .zip(&shares)
                    .map(|(&(w, slot), share)| share * value(w, slot, d))
                    .sum::<f32>()
                    / total;
                for head in 0..KvHeads::SIZE {
                    for group in 0..Groups::SIZE {
                        want[((head * Eight::SIZE + row) * Groups::SIZE + group) * Head::SIZE
                            + d] = attended;
                    }
                }
            }
        }
        (attended, want)
    }

    /// The device's attention against the oracle's, to the precision `bf16` values and an `f32`
    /// accumulation leave.
    fn agrees(what: &str, got: &[bf16], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        let mut worst = 0.0f32;
        let mut at = 0;
        for (i, (got, want)) in got.iter().zip(want).enumerate() {
            assert!(got.to_f32().is_finite(), "{what}: index {i} is {got:?}");
            let error = (got.to_f32() - want).abs();
            if error > worst {
                worst = error;
                at = i;
            }
        }
        assert!(
            worst <= 1.0 / 128.0,
            "{what}: index {at} differs by {worst}, got {} want {}",
            got[at].to_f32(),
            want[at]
        );
    }

    /// Windows whose slots score differently: a carry that weighed both terms equally, or that
    /// dropped one, reads a different number here where an equally weighted history cannot tell.
    #[tokio::test(flavor = "current_thread")]
    async fn unequal_window_scores_weigh_each_window_by_its_own_statistic() {
        let scores = [-1.5f32, 2.25, 0.5, -0.75];
        let (got, want) = scored_history::<INVERSE_ROOT>(
            4,
            |w, slot| scores[w] + (slot % 5) as f32 / 4.0,
            |_, _| true,
        )
        .await;
        agrees("unequal window scores", &got, &want);
    }

    /// A maximum that rises with every window, so every fold has to advance it. A carry that kept
    /// its first maximum would exponentiate against a stale one and under-weight the later
    /// windows.
    #[tokio::test(flavor = "current_thread")]
    async fn a_rising_maximum_advances_the_carry() {
        let (got, want) = scored_history::<INVERSE_ROOT>(
            4,
            |w, slot| 2.0 * w as f32 + (slot % 3) as f32 / 8.0,
            |_, _| true,
        )
        .await;
        agrees("rising maximum", &got, &want);
    }

    /// The same history in reverse, so every fold has to keep the maximum it already holds. A
    /// carry that took the new window's maximum unconditionally would rescale the whole history
    /// by the wrong factor.
    #[tokio::test(flavor = "current_thread")]
    async fn a_falling_maximum_keeps_the_carry() {
        let (got, want) = scored_history::<INVERSE_ROOT>(
            4,
            |w, slot| 6.0 - 2.0 * w as f32 + (slot % 3) as f32 / 8.0,
            |_, _| true,
        )
        .await;
        agrees("falling maximum", &got, &want);
    }

    /// A window in the middle of the history admitting nothing at all: its shards score only
    /// padding, so it must take no share, and the windows around it must keep theirs.
    #[tokio::test(flavor = "current_thread")]
    async fn a_masked_middle_window_takes_no_share() {
        let (got, want) = scored_history::<INVERSE_ROOT>(
            4,
            |w, slot| w as f32 - 1.0 + (slot % 7) as f32 / 4.0,
            |_, at| at / Cache::SIZE != 1,
        )
        .await;
        agrees("masked middle window", &got, &want);
    }

    /// The same for the last window, which is the one a carry that folds after the loop rather
    /// than inside it would silently keep.
    #[tokio::test(flavor = "current_thread")]
    async fn a_masked_trailing_window_takes_no_share() {
        let (got, want) = scored_history::<INVERSE_ROOT>(
            4,
            |w, slot| 1.5 * w as f32 + (slot % 7) as f32 / 4.0,
            |_, at| at / Cache::SIZE != 3,
        )
        .await;
        agrees("masked trailing window", &got, &want);
    }

    /// Histories past the 2048 slots four windows hold, one length per row so no two rows span
    /// the same count of windows: the boundary itself, the slot after it, and a history twice as
    /// long, all in one launch. A per-row envelope taken from any one row, or a fold that stops
    /// at the fourth window, reads the wrong number here for every other row.
    #[tokio::test(flavor = "current_thread")]
    async fn histories_past_four_windows_attend_to_their_own_lengths() {
        const LENGTHS: [usize; 8] = [2048, 2049, 4096, 2560, 3000, 513, 512, 1];
        let windows = LENGTHS.iter().max().unwrap().div_ceil(Cache::SIZE);
        let (got, want) = scored_history::<INVERSE_ROOT>(
            windows,
            |w, slot| (slot % 13) as f32 / 4.0 - w as f32 / 2.0,
            |row, at| at < LENGTHS[row],
        )
        .await;
        agrees("histories past four windows", &got, &want);
    }

    /// Rows admitting different counts of scored slots, spread so that every row leaves some
    /// shard of some window admitting nothing. This is what a normalisation counting shards or
    /// windows rather than admitted slots cannot get right for every row at once.
    #[tokio::test(flavor = "current_thread")]
    async fn rows_admitting_different_counts_attend_to_their_own_slots() {
        let (got, want) = scored_history::<INVERSE_ROOT>(
            4,
            |w, slot| (slot % 11) as f32 / 3.0 - w as f32,
            |row, at| at % (row + 3) == 0 && (at / 64) % 3 != 2,
        )
        .await;
        agrees("unequal admitted counts", &got, &want);
    }

    /// Two leaves that differ only in their scale attend differently, each as an oracle that
    /// applies its own scale says.
    #[tokio::test(flavor = "current_thread")]
    async fn scores_scale_by_the_leaf_scale() {
        const DOUBLED: usize = (FRAC_1_SQRT_2 / 4.0).to_bits() as usize;
        // The score follows the value: a sharper softmax moves the average to larger values.
        let score = |w: usize, slot: usize| ((w * 7 + slot * 3) % 16) as f32 / 4.0 - w as f32 / 2.0;
        let (got, want) = scored_history::<INVERSE_ROOT>(2, score, |_, _| true).await;
        agrees("head scale", &got, &want);
        let (sharper, sharper_want) = scored_history::<DOUBLED>(2, score, |_, _| true).await;
        agrees("doubled scale", &sharper, &sharper_want);
        assert!(
            want.iter()
                .zip(&sharper_want)
                .any(|(one, other)| (one - other).abs() > 4.0 / 128.0),
            "the two scales must attend apart by more than the agreement tolerance"
        );
    }

    /// `GqaMap` satisfies hardware mapping legality and GQA runs on compute contexts.
    #[test]
    fn gqa_mapping_and_context_bounds() {
        use crate::schedule::algebra::{Context, is_legal_mapping};

        axes![TestRows = 32, TestWindows = 4];
        type Map = super::GqaMap<TestRows, KvHeads, Head, TestWindows>;
        type Tp4Map = super::GqaMap<TestRows, KvHeads, Head, TestWindows, m![4], 32>;
        assert!(is_legal_mapping::<Map>());
        assert!(is_legal_mapping::<Tp4Map>());
        assert_eq!(super::context(Context::Main), Context::Main);
        assert_eq!(super::context(Context::Sub), Context::Sub);
    }

    axes![
        SharedRows = 256,
        SharedKv = 1,
        SharedGroups = 8,
        SharedHead = 256,
        SharedQueries = 2048,
        SharedWindows = 4
    ];

    const SHARED_SCALE: usize = crate::ops::attention::geometry::scale(SharedHead::SIZE);

    #[device(chip = 1)]
    fn attend_shared_prefix(
        device: &mut Device,
        query: &HbmTensor<bf16, Chip, m![SharedRows, SharedQueries]>,
        blocks: &crate::tensor::cache::Blocks<SharedKv, SharedHead, bf16, Chip>,
        pages: &super::Pages<SharedRows, SharedWindows, Chip>,
    ) -> HbmTensor<bf16, Chip, m![SharedRows, SharedQueries]> {
        crate::Module::forward(
            &Windowed::<SharedKv, SharedGroups, SharedHead, SHARED_SCALE>::default(),
            device,
            (),
            &mut (),
            (query, blocks, pages),
        )
    }

    /// Multi-window shared-KV 2-phase TRF matches FP32 reference across shared prefix and causal windows.
    #[tokio::test(flavor = "current_thread")]
    async fn shared_prefix_windows_match_reference() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(attend_shared_prefix.topology());
        let rows = SharedRows::SIZE;
        let win_n = SharedWindows::SIZE;
        let blk_n = BlockIndex::SIZE;
        let head = SharedHead::SIZE;
        let groups = SharedGroups::SIZE;
        let windows = 3usize;
        let total_tokens = windows * Cache::SIZE;
        let stride = crate::tensor::cache::Blocks::<SharedKv, SharedHead, bf16, Chip>::BLOCK_STRIDE;

        let mut pool = vec![bf16::from_f32(0.0); total_tokens * 2 * head];
        for tok in 0..total_tokens {
            let win = tok / Cache::SIZE;
            for d in 0..head {
                let k = ((tok * 5 + d * 3 + win * 7) % 19) as f32 / 32.0 - 0.25;
                let v = (((tok * 3 + d * 7 + win * 11) % 23) as f32 - 11.0) / 16.0;
                pool[(tok * 2) * head + d] = bf16::from_f32(k);
                pool[(tok * 2 + 1) * head + d] = bf16::from_f32(v);
            }
        }
        let blocks = crate::tensor::cache::Blocks::<SharedKv, SharedHead, bf16, Chip>::from_rows(
            &mut device,
            pool.clone(),
        )
        .await;

        let mut table_vec = vec![0i32; rows * win_n * blk_n];
        for r in 0..rows {
            for w in 0..windows {
                for blk in 0..blk_n {
                    table_vec[(r * win_n + w) * blk_n + blk] = ((w * blk_n + blk) as i32) * stride;
                }
            }
        }
        let table =
            HostTensor::<i32, m![SharedRows, SharedWindows, BlockIndex]>::from_vec(table_vec)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();

        let mut len_vec = vec![0i32; win_n * rows];
        let mut bias_vec = vec![f32::NEG_INFINITY; rows * win_n * Cache::SIZE];
        for w in 0..windows {
            for r in 0..rows {
                let valid = if w < 2 {
                    Cache::SIZE
                } else if r == 0 {
                    0
                } else {
                    r + 1
                };
                len_vec[w * rows + r] = valid.div_ceil(Block::SIZE) as i32;
                let base = (r * win_n + w) * Cache::SIZE;
                for t in 0..valid {
                    bias_vec[base + t] = 0.0;
                }
            }
        }
        let lengths: BlockCounts<SharedRows, SharedWindows, Chip> =
            HostTensor::<i32, m![SharedWindows, SharedRows]>::from_vec(len_vec)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let bias = HostTensor::<f32, m![SharedRows, SharedWindows, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let rest = count(windows - 1).to_hbm(&mut device.pdma).await.unwrap();
        let pages = super::Pages {
            table,
            lengths,
            bias,
            rest,
        };

        let mut q_vec = vec![bf16::from_f32(0.0); rows * groups * head];
        for r in 0..rows {
            for g in 0..groups {
                for d in 0..head {
                    let q = (((r + g * 3 + d * 5) % 17) as f32 - 8.0) / 32.0;
                    q_vec[(r * groups + g) * head + d] = bf16::from_f32(q);
                }
            }
        }
        let query = HostTensor::<bf16, m![SharedRows, SharedQueries]>::from_vec(q_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

        let got = launch(attend_shared_prefix, (&mut device, &query, &blocks, &pages))
            .await
            .unwrap()
            .to_host::<m![SharedRows, SharedQueries]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        let scale = f32::from_bits(SHARED_SCALE as u32);
        for &r in &[0usize, 1, 63, 127, 128, 255] {
            let valid_total = if r == 0 {
                2 * Cache::SIZE
            } else {
                2 * Cache::SIZE + r + 1
            };
            for g in [0usize, 3, 7] {
                let mut scores = Vec::with_capacity(valid_total);
                let mut top = f32::NEG_INFINITY;
                for tok in 0..valid_total {
                    let mut dot = 0.0f32;
                    for d in 0..head {
                        dot += q_vec[(r * groups + g) * head + d].to_f32()
                            * pool[(tok * 2) * head + d].to_f32();
                    }
                    let s = dot * scale;
                    top = top.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - top).exp()).collect();
                let denom: f32 = exps.iter().sum();
                for d in 0..head {
                    let want: f32 = exps
                        .iter()
                        .enumerate()
                        .map(|(tok, &w)| w * pool[(tok * 2 + 1) * head + d].to_f32())
                        .sum::<f32>()
                        / denom;
                    let actual = got[(r * groups + g) * head + d].to_f32();
                    assert!(actual.is_finite(), "r={r} g={g} d={d} non-finite {actual}");
                    assert!(
                        (actual - want).abs() <= 1.0 / 32.0,
                        "r={r} g={g} d={d} got={actual} want={want}"
                    );
                }
            }
        }
    }
}
