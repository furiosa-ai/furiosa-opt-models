//! The wide domain: rows of longer histories, an item a group of 16-slice columns.
//!
//! - A launch picks one group span for every wide item from its longest row and its row count, from
//!   16 to 256 slices; each slice holds the item's four KV heads and at most 64 keys a cluster.
//! - A group of `s` slices is `s / 16` columns of 16 token slices; an item deals its blocks to its
//!   columns four at a time in turn, each block's 16 tokens on the column's 16 slices.
//! - Every wave runs one body: 16 columns gathered, scored, normalized over each item's group and
//!   stored from the group's first column; the wave count and the span are launch values.
//! - Two consecutive waves share one query transfer and one row store, so a single small transfer
//!   sits between two histories.
//! - A row longer than an item takes consecutive items, and a merge after the waves combines
//!   their outputs into the row.

use super::*;
use crate::functional::attention::{DECODES, INPUTS, SLOTS};
use crate::tensor::live::Rows;

mod attend;
mod merge;

axes![
    Column = 16,
    WideTime64 = 64,
    WideTime128 = 128,
    Depth = 5,
    Quad = 4,
    Eight = 8,
    Lane = 8
];

/// Every column's `Inner` slices, a PE's four columns bit-reversed: a history gather then visits a
/// slot's columns in table order, so each PE copies its index list in runs.
pub(super) type ColumnSlices<Inner> = m![Column / 4, Column % 2, Column % 4 / 2, { Inner }];

/// Wide item slots: every launch's.
pub type Columns = Rows<SLOTS>;
/// Wide rows: every launch's.
pub type Decodes = Rows<DECODES>;

/// Items a merge combines into one row.
#[derive(Clone, Debug)]
pub struct Input;

impl AxisName for Input {
    const NAME: Ident = Ident::new("Input");
    const SIZE: usize = INPUTS;
}

/// The smallest group: one column.
const LEAST: usize = 4;
/// Rows past the attended rows' last 16 take no writes; each column of a wave owns one of them.
pub const SINKS: usize = Column::SIZE;

/// A launch's wide rows as items: the launch counts as loop extents and the tables the wide body
/// reads, its waves `Waves`.
#[derive(DeviceSend)]
pub struct Wide<
    KvHeads: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Chips: M = Chip,
    Time: AxisName = WideTime64,
> {
    pub waves: Index<Chips>,
    pub depth: Index<Chips>,
    pub units: Index<Chips>,
    pub merges: Index<Chips>,
    pub tables: Tables<Waves, Chips, Time>,
    pub jobs: Jobs<Decodes, Input, Chips>,
    /// Each token slice's key positions, which each layer writes for its waves.
    pub keys: HbmTensor<i32, Chips, m![Block, Time]>,
    /// Every wave's column limits, a flit a column and each column's waves contiguous, which each
    /// layer writes at once; a launch writes and its chains read only its pairs of waves.
    pub limits: Limits<Waves, Chips>,
    pub geometry: PhantomData<(KvHeads, Head, Waves, Time)>,
}

type Limits<Waves, Chips = Chip> = HbmTensor<i32, Chips, m![Column, Waves, 1 # 8]>;

/// The counts of a [`Wide`], which a launch reads once, at its start.
#[derive(Clone, Copy)]
pub struct Shape {
    pub waves: usize,
    pub depth: usize,
    /// The eight-slot units a slice scores: its item's longest column, rounded up.
    pub units: usize,
    /// Merge tiles of eight rows; none when every row fits one item.
    pub merges: usize,
}

impl Shape {
    /// `log2` of the columns an item takes when its row alone decides: four, 4,096 keys. Of the
    /// constant depths, its slowest call is the least slower than the best depth for the call.
    pub const FIXED: i32 = 2;
    /// The waves whose queries and rows the item body moves in one transfer.
    pub const PAIR: usize = 2;

    /// The blocks of a row of `keys` keys.
    pub const fn blocks(keys: i32) -> i32 {
        let shift = Block::SIZE.ilog2();
        (keys + (1 << shift) - 1) >> shift
    }

    /// The items a row of `blocks` blocks takes at `depth`: `Time << depth` blocks an item.
    pub const fn items<Time: AxisName>(blocks: i32, depth: i32) -> i32 {
        let shift = (Time::SIZE * Column::SIZE).ilog2();
        let groups = Column::SIZE as i32 >> depth;
        (blocks * groups + (1 << shift) - 1) >> shift
    }

    /// The waves `items` items of `1 << depth` columns fill.
    pub const fn waves(items: i32, depth: i32) -> i32 {
        ((items << depth) + Column::SIZE as i32 - 1) / Column::SIZE as i32
    }

    /// Whether `capacity` waves, used in pairs, and the item slots hold `waves` waves of `items`
    /// items.
    pub const fn fits(waves: i32, items: i32, capacity: usize) -> bool {
        (waves as usize).next_multiple_of(Self::PAIR) <= capacity && items as usize <= Columns::SIZE
    }

    /// The most waves a launch of at most `rows` rows of at most `keys` keys uses: a wave's 16
    /// columns hold `Time` blocks of a row each at any column count, and a launch uses whole pairs.
    pub const fn most(rows: usize, keys: usize) -> usize {
        let wave = Column::SIZE * WideTime64::SIZE * Block::SIZE;
        (rows * keys.div_ceil(wave)).next_multiple_of(Self::PAIR)
    }

    /// Whether `rows` rows of at most `keys` keys each fit `waves` waves and the item slots at the
    /// [`FIXED`](Self::FIXED) depth.
    pub const fn fixes(rows: usize, keys: usize, waves: usize) -> bool {
        let items = Self::items::<WideTime64>(Self::blocks(keys as i32), Self::FIXED);
        let items = rows as i32 * items;
        rows <= Decodes::SIZE && Self::fits(Self::waves(items, Self::FIXED), items, waves)
    }

    /// Byte stride of an item's slot of f32 outputs.
    pub const fn partial_stride<KvHeads: AxisName, G: AxisName, Head: AxisName>() -> i32 {
        (<m![KvHeads, G, Head]>::SIZE * size_of::<f32>()) as i32
    }

    /// Byte stride of an item's slot of log-sum-exps.
    pub const fn scale_stride<KvHeads: AxisName, G: AxisName>() -> i32 {
        (<m![KvHeads, G, Lane]>::SIZE * size_of::<f32>()) as i32
    }
}

/// Each wave's columns: their blocks' pool offsets, filled slots, keys past their own offset, query
/// and output row offsets, and their item's f32 output and log-sum-exp offsets for a merge.
#[derive(DeviceSend)]
pub struct Tables<Waves: AxisName, Chips: M = Chip, Time: AxisName = WideTime64> {
    pub entries: HbmTensor<i32, Chips, m![Waves, Time, Column]>,
    pub lengths: HbmTensor<i32, Chips, m![Waves, Column]>,
    pub queries: HbmTensor<i32, Chips, m![Waves, Column]>,
    pub outputs: HbmTensor<i32, Chips, m![Waves, Column]>,
    pub partials: HbmTensor<i32, Chips, m![Waves, Column]>,
    pub scales: HbmTensor<i32, Chips, m![Waves, Column]>,
}

/// What a merge reads of each row, a row a flit: its first item, its items, and its index; and
/// each input's ordinal `q` within its job, for the eight jobs of a tile.
#[derive(DeviceSend)]
pub struct Jobs<Decodes: AxisName, Input: AxisName, Chips: M = Chip> {
    pub firsts: HbmTensor<i32, Chips, m![Decodes, 1 # 8]>,
    pub counts: HbmTensor<i32, Chips, m![Decodes, 1 # 8]>,
    pub rows: HbmTensor<i32, Chips, m![Decodes, 1 # 8]>,
    pub inputs: HbmTensor<i32, Chips, m![{ m![Eight, Input] }, 1 # 8]>,
}

impl<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M, Time: AxisName>
    Wide<KvHeads, Head, Waves, Chips, Time>
{
    /// Bytes of each HBM allocation a layer's items of `G` groups a KV head make: every item's
    /// f32 output, and its log-sum-exp.
    pub(crate) const fn scratch<G: AxisName>() -> [usize; 2] {
        [
            <m![Columns, KvHeads, G, Head]>::SIZE * size_of::<f32>(),
            <m![Columns, KvHeads, G, Lane]>::SIZE * size_of::<f32>(),
        ]
    }

    /// The launch's counts.
    pub(crate) fn shape(&self) -> Shape {
        Shape {
            waves: self.waves.extent::<m![Waves]>(),
            depth: self.depth.extent::<m![Depth]>() + LEAST,
            units: self.units.extent::<m![Time / 8]>(),
            merges: self.merges.extent::<m![Decodes / 8]>(),
        }
    }
}

#[allow(
    dead_code,
    reason = "the lint misses uses of inherent associated types"
)]
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    /// An item tensor on the token slices of a cluster's 16 columns, `E` its elements.
    pub(super) type WideDm<D: Scalar, E: M, Chips: M> =
        Self::ItemDm<ColumnSlices<m![Block]>, D, E, Chips>;
    type WideVrf<D: MaterializableScalar, E: M, Chips: M> =
        Self::ItemVrf<ColumnSlices<m![Block]>, D, E, Chips>;
    type WideInDm<Kv: Scalar, Chips: M, Time: AxisName> =
        Self::WideDm<Kv, m![Time, KeyValue, KvHeads % ({ Local<KvHeads> }), Head], Chips>;
    type WideKeys<Chips: M, Time: AxisName> = Self::WideDm<i32, m![Time], Chips>;
    /// A column's limit on each of its token slices.
    type WideLimit<Chips: M> = Self::WideDm<i32, m![1 # 8], Chips>;
    /// Every wave's column limits on each column's first slice.
    type WideLimits<Waves: AxisName, Chips: M> =
        DmTensor<i32, Chips, Self::ItemCluster, ColumnSlices<m![1 # 16]>, m![Waves, 1 # 8]>;
    /// Four consecutive waves' queries, wave `w` at `w % 4`, a (head, group) row a column and token
    /// slice, so a pair of waves arrives while the pair before is read.
    type WideQueries<Waves: AxisName, Chips: M> = DmTensor<
        bf16,
        Chips,
        Self::ItemCluster,
        ColumnSlices<m![KvHeads % ({ Local<KvHeads> }) # 4, Groups # 4]>,
        m![Waves % 4, Head],
    >;
    /// A slice's query rows: its item's groups of every KV head the slice holds.
    pub(super) type WideRows = m![KvHeads % ({ Local<KvHeads> }), Groups];
    /// Two consecutive waves' rounded rows, wave `w`'s at `w % 2`, stored together.
    pub(super) type WideRounded<Waves: AxisName, Chips: M> =
        Self::WideDm<bf16, m![Waves % 2, { Self::WideRows }, Head], Chips>;
    /// What a merge keeps of a wave: each item's f32 output, mass and largest score.
    type WideKept<Chips: M> = Self::Kept<ColumnSlices<m![Block]>, Self::WideRows, Chips>;
    type WideLocal<Chips: M> =
        Self::WideDm<f32, m![KvHeads % ({ Local<KvHeads> }), Groups, 1 # 8], Chips>;
    /// Each item's f32 output and log-sum-exp, a slot an item, as a merge reads them; a
    /// log-sum-exp's register is stored whole, its lanes named, as a transfer moves whole flits.
    type WidePartials<Columns: AxisName, Chips: M> =
        HbmTensor<f32, Chips, m![Columns, KvHeads, Groups, Head]>;
    type WideScales<Columns: AxisName, Chips: M> =
        HbmTensor<f32, Chips, m![Columns, KvHeads, Groups, Lane]>;
    /// A merge tile: eight jobs by 32 slices, each slice two consecutive inputs of its job.
    type MergeDm<Input: AxisName, E: M, Chips: M> =
        DmTensor<f32, Chips, Self::ItemCluster, m![Eight, Input / 2], E>;
}
