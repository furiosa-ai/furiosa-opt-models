//! Llama 3, and what every decoder of its binding shares: the tree of its roots over a model's
//! [`Config`] and its layer, and one launch of a step.
//!
//! - [`CatalogBody`] is the one body every checkpoint format instantiates: the format chooses only the
//!   projections of its [`CatalogLayer`], [`Dense`] or [`WeightScaled`]. A family names its
//!   dimensions, its epsilon and whether its query and key heads are normed; Llama's are taken as
//!   projected.
//! - A launch reads its work's counts once, and the model's rotary table prepares its [`Context`]
//!   from its [`Operands`], the rows' rotation gathered; the body and head then run over spans of
//!   the live rows, each layer on its range of the launch's cache, and the head reads the selected
//!   rows' tokens out tile by tile.
//! - Every launch is compiled for one envelope of rows; its rotary table, prompt chunks and work
//!   items cover the context of its model's windows, [`Positions`].
//! - Llama's vocabulary compiles as 131072 rows, `vocab_size` 128256 padded; the head's bias lowers
//!   the padded rows.

use crate::Module;
use crate::functional::activation::swiglu::GateUp;
use crate::functional::attention::full::head::Replicated;
use crate::functional::attention::geometry;
use crate::functional::elementwise::add;
use crate::functional::elementwise::complex::{Gathered, Tile};
use crate::functional::embedding;
use crate::functional::linear::affine::Columns;
use crate::functional::linear::fp8;
use crate::functional::normalization::{Blocked, Offset, Part, rms_norm};
use crate::models::decoder::{
    BaseModel, Chunks, Config, ForCausalLM, ForSequenceClassification, Groups, Head, Hidden,
    Intermediate, KvHeads, QueryHeads, QueryWidth, Vocabulary, Windows,
};
use crate::modules::activation::SwiGlu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::Add;
use crate::modules::feedforward::Mlp;
use crate::modules::language::{Backbone, Embedding, Readout, Selected};
use crate::modules::linear::Linear;
use crate::modules::lora::{Layer as Projections, Rank, Ranks};
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::{InputHalf, OutputHalf, Rotary, Row, Table};
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language, lora};
use crate::primitives::{Transport, contramap};
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::scalar::{F32, Index};
use crate::tensor::{
    Chip, Parameter, Weight, alloc,
    cache::{self, Block, Blocks},
    hbm, live,
    live::Live,
    prelude::*,
};
use core::marker::PhantomData;
pub use schedule::{BlockScaled, ChannelScaled};
pub(in crate::models::decoder) use schedule::{CodedLayer, CodedProjections};

mod schedule;

pub mod paged {
    //! The attention work of a launch over a paged cache, as its host packs it: the rows from row 0
    //! attended one at a time as work items over the pool, then the prompt chunks after them.
    //!
    //! - [`Work`] is what the host packs and stages for a launch; [`Work::read`] reads its counts
    //!   once at the launch's start into the [`Context`] every layer borrows.
    //! - An item is one row's keys on an aligned group of slices. A launch's rows split by history
    //!   length into two domains: rows of short histories pack two to a group of four-slice columns
    //!   ([`packed`]), longer ones take groups of 16-slice columns ([`wide`]).
    //! - A column holds at most four query groups of a KV head: a row of more groups attends them a
    //!   [`GroupTile`] at a time, each tile an item row of its own over the row's history.

    use crate::tensor::{Chip, live::Live, prelude::*, scalar::Index};
    pub use causal::{CausalChunkMasks, CausalChunkPages};
    use core::marker::PhantomData;
    pub use wide::{WideTime64, WideTime128};

    /// A launch's attention work as its host packed it: heads of `Head` channels, `G` to each of
    /// `KvHeads`, items within `Waves` wide waves and at most `Sequences` prompt chunks, each over
    /// at most `W` 512-key windows of history.
    #[derive(DeviceSend)]
    pub struct Work<
        Sequences: AxisName,
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        W: AxisName,
    > {
        /// The rows from row 0, each attended over its own history in the pool.
        pub items: Items<KvHeads, G, Head, Waves>,
        /// The prompt chunks after them.
        pub chunks: chunks::Invocation<Sequences, W>,
    }

    /// A launch's [`Work`] as its layers borrow it, with the counts its loops run read once.
    pub struct Context<
        'a,
        Sequences: AxisName,
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        W: AxisName,
        R,
    > {
        pub(crate) work: &'a Work<Sequences, KvHeads, G, Head, Waves, W>,
        pub(crate) items: Live<(), R>,
        pub(crate) shape: Shape,
        pub(crate) chunks: usize,
    }

    impl<
        Sequences: AxisName,
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        W: AxisName,
    > Work<Sequences, KvHeads, G, Head, Waves, W>
    {
        /// The work as a launch's layers read it: a read of launch metadata holds the command issue
        /// until the DMA queue drains, so a launch reads these at its start, once.
        pub fn read<R: AxisName>(&self) -> Context<'_, Sequences, KvHeads, G, Head, Waves, W, R> {
            let chunks = self.chunks.live.extent::<m![Sequences]>();
            Context {
                work: self,
                items: Live::<(), R>::read(&self.items.rows),
                shape: self.items.shape(),
                chunks,
            }
        }
    }

    /// A launch's decode rows as items of its domains: the rows, and each domain's launch counts
    /// and tables, `Waves` wide waves; `S` is the slots of rows over records that take them.
    #[derive(DeviceSend)]
    pub struct Items<
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        Chips: M + 'static = Chip,
        Time: AxisName = WideTime64,
        S = (),
    > {
        pub rows: Index<Chips>,
        pub packed: packed::Packed<KvHeads, Head, Chips>,
        pub wide: wide::Wide<KvHeads, Head, Waves, Chips, Time>,
        pub slots: S,
        pub groups: PhantomData<G>,
    }

    /// The counts of an [`Items`], which a launch reads once, at its start.
    #[derive(Clone, Copy)]
    pub struct Shape<S = ()> {
        pub(crate) packed: packed::Shape,
        pub(crate) wide: wide::Shape,
        pub(crate) slots: S,
    }

    pub type ItemsShape<S = ()> = Shape<S>;

    impl Shape {
        /// The most wide waves a launch of at most `rows` rows of `G` query groups a KV head uses
        /// when each row attends at most `keys` keys, whether its rows share the choice of their
        /// items or each has its own: the capacity that holds any such launch.
        pub const fn waves<G: AxisName>(rows: usize, keys: usize) -> usize {
            let rows = rows * GroupTile::<G>::TILES;
            let waves = wide::Shape::most(rows, keys);
            // A batch-invariant load serves every call its line admits.
            assert!(
                rows <= DECODES
                    && packed::Shape::fixes(rows)
                    && wide::Shape::fixes(rows, keys, waves),
                "a fixed tiling of every row over the whole context exceeds the compiled items"
            );
            waves
        }
    }

    impl<
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        Chips: M + 'static,
        Time: AxisName,
    > Items<KvHeads, G, Head, Waves, Chips, Time>
    {
        /// The launch's counts.
        pub fn shape(&self) -> Shape {
            Shape {
                packed: self.packed.shape(),
                wide: self.wide.shape(),
                slots: (),
            }
        }
    }

    impl<
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        Chips: M + 'static,
        Time: AxisName,
        T: AxisName,
        J: AxisName,
    > Items<KvHeads, G, Head, Waves, Chips, Time, slots::Slots<KvHeads, Head, Waves, T, J, Chips>>
    {
        /// The launch's counts.
        pub fn shape(&self) -> Shape<slots::Shape> {
            Shape {
                packed: self.packed.shape(),
                wide: self.wide.shape(),
                slots: self.slots.shape(),
            }
        }
    }

    /// The `N` waves a domain's items are compiled for.
    #[derive(Clone, Debug)]
    pub struct Waves<const N: usize>;

    impl<const N: usize> AxisName for Waves<N> {
        const NAME: Ident = Ident::new("Waves");
        const SIZE: usize = N;
    }

    /// The query groups of one tile of `G`, at most four: an item attends a tile of each KV head.
    #[derive(Clone, Debug)]
    pub struct GroupTile<G>(PhantomData<G>);

    impl<G: AxisName> GroupTile<G> {
        /// The tiles of `G`.
        pub const TILES: usize = G::SIZE.div_ceil(4);
    }

    impl<G: AxisName> AxisName for GroupTile<G> {
        const NAME: Ident = G::NAME;
        const SIZE: usize = G::SIZE / Self::TILES;
    }

    /// The rows of `R`, each as its tiles of `G`'s groups in turn: an item row a tile.
    #[derive(Clone, Debug)]
    pub struct Tiled<R, G>(PhantomData<(R, G)>);

    impl<R: AxisName, G: AxisName> AxisName for Tiled<R, G> {
        const NAME: Ident = R::NAME;
        const SIZE: usize = R::SIZE * GroupTile::<G>::TILES;
    }

    /// `Rows` rows, then the sinks.
    #[derive(Clone, Debug)]
    pub struct ReachRows<Rows>(PhantomData<Rows>);

    impl<Rows: AxisName> AxisName for ReachRows<Rows> {
        const NAME: Ident = Ident::new("ItemsReachRows");
        const SIZE: usize = Rows::SIZE + SINKS;
    }

    /// Rows past the attended rows' last ones take no writes: both domains' sinks lie in them.
    pub const SINKS: usize = if packed::SINKS > wide::SINKS {
        packed::SINKS
    } else {
        wide::SINKS
    };

    /// Waves of each domain of a decode launch's items.
    pub(crate) const WAVES: usize = 128;

    /// Wide item slots, each an item's f32 output and log-sum-exp a merge reads.
    pub(crate) const SLOTS: usize = 2048;

    /// Wide rows a launch holds, each a merge job.
    pub(crate) const DECODES: usize = 1024;

    /// Items a merge combines into one row.
    pub(crate) const INPUTS: usize = 64;

    pub mod packed {
        //! The packed domain: rows of short histories, two rows a group of four-slice columns.
        //!
        //! - A cluster's 256 slices are 64 columns of four token slices; a block's 16 tokens go
        //!   four to each token slice of one column, so a slice holds 64 slots of the cluster's
        //!   four KV heads.
        //! - A launch picks one group span for every packed item, from 4 to 256 slices, and every
        //!   group holds two query lanes, two rows' queries scored against the group's one key
        //!   stream; the host may leave a lane empty. A lane's item deals its blocks to its group's
        //!   columns a block round each, the second lane's from a launch-wide round on.
        //! - A packed row is one item: a row longer than a cluster's columns hold is wide.

        use super::WAVES;
        use crate::tensor::{Chip, cache::Block, prelude::*, scalar::Index};
        use core::marker::PhantomData;

        axes![Column = 64, Round = 16, Slot = 64, Pack = 2, Depth = 6];

        /// `log2` of the smallest group, one column.
        const LEAST: usize = 2;
        /// Rows past the attended rows' last 256 take no writes; each column lane of each wave of a
        /// pair owns one of them.
        pub const SINKS: usize = 2 * Column::SIZE * Pack::SIZE;

        /// A launch's packed rows as items: the launch counts as loop extents and the tables the
        /// packed body reads.
        #[derive(DeviceSend)]
        pub struct Packed<KvHeads: AxisName, Head: AxisName, Chips: M = Chip> {
            pub waves: Index<Chips>,
            pub depth: Index<Chips>,
            pub units: Index<Chips>,
            pub tables: Tables<Waves, Chips>,
            /// Each lane's key position of every slot of each token slice, which each layer writes
            /// for its waves: a lane sees a slot whose position is below its column's limit.
            pub keys: HbmTensor<i32, Chips, m![Pack, Block / 4, Slot]>,
            /// Every wave's limit of each column lane, a flit each, which a pair of waves writes
            /// together.
            pub limits: Limits<Waves, Chips>,
            pub geometry: PhantomData<(KvHeads, Head)>,
        }

        /// The waves of every launch's packed domain.
        pub type Waves = super::Waves<WAVES>;

        type Limits<Waves, Chips = Chip> = HbmTensor<i32, Chips, m![Waves, Column, Pack, 1 # 8]>;

        /// The counts of a [`Packed`], which a launch reads once, at its start.
        #[derive(Clone, Copy)]
        pub struct Shape {
            pub waves: usize,
            /// `log2` of a group's slices.
            pub depth: usize,
            /// The eight-slot units a slice scores: its longest column's rounds, rounded up.
            pub units: usize,
        }

        impl Shape {
            /// The waves `rows` rows take in groups of `columns` columns holding `lanes` rows each.
            pub const fn waves(rows: usize, columns: usize, lanes: usize) -> usize {
                rows.div_ceil(lanes).div_ceil(Column::SIZE / columns)
            }

            /// Whether `rows` rows fit the compiled waves, one column and one lane a row.
            pub const fn fixes(rows: usize) -> bool {
                Self::waves(rows, 1, 1) <= Waves::SIZE
            }
        }

        /// Each wave's columns: the pool byte offset of every block round they fill and the rounds
        /// they fill, and for each lane the byte offsets of its query and output rows.
        #[derive(DeviceSend)]
        pub struct Tables<Waves: AxisName, Chips: M = Chip> {
            pub entries: HbmTensor<i32, Chips, m![Waves, Column, Round]>,
            pub lengths: HbmTensor<i32, Chips, m![Waves, Column]>,
            pub queries: HbmTensor<i32, Chips, m![Waves, Column, Pack]>,
            pub outputs: HbmTensor<i32, Chips, m![Waves, Column, Pack]>,
        }

        impl<KvHeads: AxisName, Head: AxisName, Chips: M> Packed<KvHeads, Head, Chips> {
            /// The launch's counts.
            pub(super) fn shape(&self) -> Shape {
                Shape {
                    waves: self.waves.extent::<m![Waves]>(),
                    depth: self.depth.extent::<m![Depth]>() + LEAST,
                    units: self.units.extent::<m![Slot / 8]>(),
                }
            }
        }
    }

    pub mod wide {
        //! The wide domain: rows of longer histories, an item a group of 16-slice columns.
        //!
        //! - A launch picks one group span for every wide item from its longest row and its row
        //!   count, from 16 to 256 slices; each slice holds the item's four KV heads and at most 64
        //!   keys a cluster.
        //! - A group of `s` slices is `s / 16` columns of 16 token slices; an item deals its blocks
        //!   to its columns four at a time in turn, each block's 16 tokens on the column's 16
        //!   slices.
        //! - A row longer than an item takes consecutive items, and a merge after the waves
        //!   combines their outputs into the row.

        use super::{DECODES, INPUTS, SLOTS};
        use crate::tensor::{Chip, cache::Block, live::Rows, prelude::*, scalar::Index};
        use core::marker::PhantomData;

        axes![
            Column = 16,
            WideTime64 = 64,
            WideTime128 = 128,
            Depth = 5,
            Quad = 4,
            Eight = 8,
            Lane = 8
        ];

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
        /// Rows past the attended rows' last 16 take no writes; each column of a wave owns one of
        /// them.
        pub const SINKS: usize = Column::SIZE;

        /// A launch's wide rows as items: the launch counts as loop extents and the tables the wide
        /// body reads, its waves `Waves`.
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
            /// Every wave's column limits, a flit a column and each column's waves contiguous,
            /// which each layer writes at once; a launch writes and its chains read only its pairs
            /// of waves.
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
            /// `log2` of the columns an item takes when its row alone decides: four, 4,096 keys. Of
            /// the constant depths, its slowest call is the least slower than the best depth for
            /// the call.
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

            /// Whether `capacity` waves, used in pairs, and the item slots hold `waves` waves of
            /// `items` items.
            pub const fn fits(waves: i32, items: i32, capacity: usize) -> bool {
                (waves as usize).next_multiple_of(Self::PAIR) <= capacity
                    && items as usize <= Columns::SIZE
            }

            /// The most waves a launch of at most `rows` rows of at most `keys` keys uses: a wave's
            /// 16 columns hold `Time` blocks of a row each at any column count, and a launch uses
            /// whole pairs.
            pub const fn most(rows: usize, keys: usize) -> usize {
                let wave = Column::SIZE * WideTime64::SIZE * Block::SIZE;
                (rows * keys.div_ceil(wave)).next_multiple_of(Self::PAIR)
            }

            /// Whether `rows` rows of at most `keys` keys each fit `waves` waves and the item slots
            /// at the [`FIXED`](Self::FIXED) depth.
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

        /// Each wave's columns: their blocks' pool offsets, filled slots, keys past their own
        /// offset, query and output row offsets, and their item's f32 output and log-sum-exp
        /// offsets for a merge.
        #[derive(DeviceSend)]
        pub struct Tables<Waves: AxisName, Chips: M = Chip, Time: AxisName = WideTime64> {
            pub entries: HbmTensor<i32, Chips, m![Waves, Time, Column]>,
            pub lengths: HbmTensor<i32, Chips, m![Waves, Column]>,
            pub queries: HbmTensor<i32, Chips, m![Waves, Column]>,
            pub outputs: HbmTensor<i32, Chips, m![Waves, Column]>,
            pub partials: HbmTensor<i32, Chips, m![Waves, Column]>,
            pub scales: HbmTensor<i32, Chips, m![Waves, Column]>,
        }

        /// What a merge reads of each row, a row a flit: its first item, its items, and its index;
        /// and each input's ordinal `q` within its job, for the eight jobs of a tile.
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
    }

    pub mod slots {
        //! The slot domain: each row keeps one slot through the domain's waves, and the slot
        //! carries the row's softmax from wave to wave.
        //!
        //! - Each cluster's 16 columns of 16 token slices hold two slots each ([`Slot`]), half a
        //!   launch's 64 slots. A launch's slots each span the same number of columns, one to 16,
        //!   the most that leaves a slot for every row.
        //! - Every wave gathers a [`Run`] of cache blocks per slot.

        pub use super::wide::Column;
        use crate::tensor::cache::{Block, KeyValue};
        use crate::tensor::{Chip, prelude::*, scalar::Index};
        use core::marker::PhantomData;

        axes![Half = 2, SlotGroups = 4, Span = 4];

        const COLUMN: usize = Block::SIZE.ilog2() as usize;
        const RECORDS: usize = 64 * 1024 / (KeyValue::SIZE * 128);

        /// Slots per column of a cluster: two when two runs of 16 blocks fit 64 KiB/slice, else
        /// one.
        #[derive(Clone, Debug)]
        pub struct Slot<KvHeads, D>(PhantomData<(KvHeads, D)>);

        impl<KvHeads: AxisName, D: Scalar> AxisName for Slot<KvHeads, D> {
            const NAME: Ident = Ident::new("Slot");
            const SIZE: usize = if RECORDS / (2 * KvHeads::SIZE * D::BITS / 8) >= 16 {
                2
            } else {
                1
            };
        }

        /// Cache blocks of a row gathered into one slot per wave, filling 64 KiB/slice across all
        /// slots.
        #[derive(Clone, Debug)]
        pub struct Run<KvHeads, D>(PhantomData<(KvHeads, D)>);

        impl<KvHeads: AxisName, D: Scalar> AxisName for Run<KvHeads, D> {
            const NAME: Ident = Ident::new("Run");
            const SIZE: usize = RECORDS / (Slot::<KvHeads, D>::SIZE * KvHeads::SIZE * D::BITS / 8);
        }

        /// Slot tables for `Waves` waves of `T`-block runs and `J` slots per column.
        #[derive(DeviceSend)]
        pub struct Slots<
            KvHeads: AxisName,
            Head: AxisName,
            Waves: AxisName,
            T: AxisName,
            J: AxisName,
            Chips: M + 'static = Chip,
        > {
            pub groups: Index<Chips>,
            pub waves: Index<Chips>,
            pub depth: Index<Chips>,
            pub entries: HbmTensor<i32, Chips, m![Waves, T, Half, J, Column]>,
            pub lengths: HbmTensor<i32, Chips, m![Waves, Half, J, Column]>,
            pub queries: HbmTensor<i32, Chips, m![SlotGroups, Half, Column, J]>,
            pub outputs: HbmTensor<i32, Chips, m![SlotGroups, Half, Column, J]>,
            pub limits: Limits<Chips, Waves, J>,
            pub positions: HbmTensor<i32, Chips, m![Block, T]>,
            pub geometry: PhantomData<(KvHeads, Head, Waves, T, J)>,
        }

        type Limits<Chips, Waves, J> = HbmTensor<i32, Chips, m![Half, Column, Waves, J, 1 # 8]>;

        /// Runtime loop counts of a [`Slots`], read once per launch.
        #[derive(Clone, Copy)]
        pub struct Shape {
            pub groups: usize,
            pub waves: usize,
            pub slices: usize,
        }

        impl<
            KvHeads: AxisName,
            Head: AxisName,
            Waves: AxisName,
            T: AxisName,
            J: AxisName,
            Chips: M + 'static,
        > Slots<KvHeads, Head, Waves, T, J, Chips>
        {
            pub(super) fn shape(&self) -> Shape {
                Shape {
                    groups: self.groups.extent::<m![SlotGroups]>(),
                    waves: self.waves.extent::<m![Waves]>(),
                    slices: self.depth.extent::<m![Span]>() + COLUMN,
                }
            }
        }
    }

    pub mod causal {
        //! What a causal prompt chunk reads besides the cache: its counts, block offsets and
        //! positions.

        use crate::tensor::{Chip, cache::Block, prelude::*, scalar::Index};
        use core::marker::PhantomData;

        /// The positions of `W` windows of 512 keys.
        #[derive(Clone, Debug)]
        pub struct Reach<W>(PhantomData<fn() -> W>);

        impl<W: AxisName> AxisName for Reach<W> {
            const NAME: Ident = Ident::new("Reach");
            const SIZE: usize = W::SIZE * 512;
        }

        /// Byte offset of each cache block a chunk reads, in key order.
        pub type BlockTable<W, Chips> = HbmTensor<i32, Chips, m![{ Symbol<Reach<W>> } / Block]>;

        /// The positions `0..W * 512` in order.
        pub type PositionTable<W, Chips> = HbmTensor<i32, Chips, m![{ Symbol<Reach<W>> }]>;

        /// What the host stages for one causal prompt chunk over at most `W` windows of 512 keys.
        #[derive(DeviceSend)]
        pub struct CausalChunkPages<W: AxisName, Chips: M + 'static = Chip> {
            pub rows: Index<Chips>,
            pub history: Index<Chips>,
            pub blocks: BlockTable<W, Chips>,
            pub positions: PositionTable<W, Chips>,
        }

        /// The position table every launch's [`CausalChunkPages`] shares.
        #[derive(DeviceSend)]
        pub struct CausalChunkMasks<W: AxisName, Chips: M + 'static = Chip> {
            pub positions: PositionTable<W, Chips>,
        }
    }

    pub mod chunks {
        //! The prompt chunks of a launch, as its host packs them.

        use crate::tensor::{Chip, cache::Block, prelude::*, scalar::Index};
        use core::marker::PhantomData;

        // A chunk of at most `Query` rows attends in tiles of `Cache` rows: in pairs of four-tile
        // groups, then by a group, then by a tile.
        axes![
            Query = 1024,
            Cache = 128,
            Row = 128,
            TilePair = 8,
            TileGroup = 4,
            SingleTile = 1
        ];

        /// The keys of a history block, by its width.
        pub const DOUBLE: usize = 2048;
        pub const WIDE: usize = 1024;
        pub const HALF: usize = 512;

        /// The causal mask of a tile of rows over as many keys.
        pub type Causal = HbmTensor<i8, Chip, m![Row, Cache]>;

        /// The tiles of history a chunk attends at most: those of `W` 512-key windows.
        #[derive(Clone, Debug)]
        pub struct Chunks<W>(PhantomData<fn() -> W>);

        impl<W: AxisName> AxisName for Chunks<W> {
            const NAME: Ident = Ident::new("Chunks");
            const SIZE: usize = W::SIZE * HALF / Cache::SIZE;
        }

        /// The identity slot table of chunks over `W` windows: every key's position in a full
        /// history.
        pub type SlotTable<W> = HbmTensor<i32, Chip, m![{ Symbol<Chunks<W>> }, Cache]>;

        impl<W: AxisName> Chunks<W> {
            /// Block table entries of one chunk: every block of a full history.
            pub const TABLE: usize = Self::SIZE * Cache::SIZE / Block::SIZE;
            pub const KEYS: usize = Self::SIZE * Cache::SIZE;
            /// A chunk's shape word: each query domain's record count (pairs, four-tile groups,
            /// single tiles), then each history run's block count (double, wide, early, rest, half,
            /// narrow, partial).
            pub const SHAPE: [usize; 10] = [
                DOMAINS[0],
                DOMAINS[1],
                DOMAINS[2],
                Self::KEYS / DOUBLE + 1,
                2,
                2,
                Self::KEYS / WIDE + 1,
                2,
                4,
                2,
            ];
            /// A chunk's begins words: the first block of each run that does not start at block 0
            /// (wide, rest, half, narrow, partial).
            pub const BEGINS: [usize; 5] = [
                Self::KEYS / WIDE + 1,
                2,
                Self::KEYS / HALF + 1,
                Self::SIZE + 1,
                Self::SIZE + 1,
            ];
            /// Words of a chunk's work-table row: shape, begins, then one a record, small counts
            /// packed low to high under their radix so the table fits the scalar tables a kernel
            /// stages once.
            pub const ROW: usize = 1 + words(&Self::BEGINS) + RECORDS;
        }

        /// The radices of the shape word's record counts, the same for every history: at most one
        /// pair, two four-tile groups and two single tiles.
        pub const DOMAINS: [usize; 3] = [2, 3, 3];
        /// The place of each query domain's first record among a chunk's.
        pub const FIRSTS: [usize; 3] = [0, DOMAINS[0] - 1, DOMAINS[0] + DOMAINS[1] - 2];
        const RECORDS: usize = FIRSTS[2] + DOMAINS[2] - 1;
        /// A record's word: its first tile, its preceding whole fresh blocks, the first and the
        /// count of its fresh panels before it within its own block, its guest count, a bit for
        /// each of its tiles set where the tile holds rows past the chunk's last, and that last row
        /// within the tile.
        pub const RECORD: [usize; 7] = [8, 2, 5, 4, 2, 1 << TilePair::SIZE, Cache::SIZE];
        const _: () = assert!(words(&RECORD) == 1);

        /// The words of the work table of `S` chunks over `W` windows, one row each.
        #[derive(Clone, Debug)]
        pub struct Words<S, W>(PhantomData<(S, W)>);

        impl<S: AxisName, W: AxisName> AxisName for Words<S, W> {
            const NAME: Ident = Ident::new("Words");
            const SIZE: usize = S::SIZE * Chunks::<W>::ROW;
        }

        /// The metadata of the prompt chunks of one launch, one entry per slot of `Sequences`, each
        /// over at most `W` windows of history.
        #[derive(DeviceSend)]
        pub struct Invocation<Sequences: AxisName, W: AxisName> {
            /// The number of live sequences, which come first.
            pub live: Index,
            pub h: HbmTensor<i32, Chip, m![Sequences]>,
            pub lanes: HbmTensor<i32, Chip, m![Sequences, Cache]>,
            pub start: HbmTensor<i32, Chip, m![Sequences]>,
            pub tables: HbmTensor<i32, Chip, m![Sequences, { Symbol<Chunks<W>> }, Cache / Block]>,
            /// Each chunk's row: its shape word, its begins words, then its query records.
            pub work: HbmTensor<i32, Chip, m![{ Symbol<Words<Sequences, W>> }]>,
            pub slots: SlotTable<W>,
            pub causal: Causal,
        }

        /// Where words hold field `k` of those below `radices`: the word, and the field's divisor
        /// in it. Fields pack in turn, one in the next word where the current one would pass I32.
        pub const fn field(radices: &[usize], k: usize) -> (usize, usize) {
            let (mut word, mut divisor, mut at) = (0, 1, 0);
            while at < k {
                divisor *= radices[at];
                at += 1;
                if divisor * radices[at] > i32::MAX as usize + 1 {
                    (word, divisor) = (word + 1, 1);
                }
            }
            (word, divisor)
        }

        /// The words that hold fields below `radices`.
        pub const fn words(radices: &[usize]) -> usize {
            field(radices, radices.len() - 1).0 + 1
        }
    }
}

/// Two-chip tensor-parallel FP8 decoder binding over a model's [`Config`]: the weights in the slab
/// layouts its schedule reads, and a launch's operands over an E4M3 cache.
pub mod sharded {
    use super::paged::causal::{self, CausalChunkPages};
    use super::paged::{Items, ItemsShape, Waves, WideTime128, slots};
    use crate::functional::collective::{Part, Shard};
    use crate::functional::embedding::Ids;
    use crate::models::decoder::{
        Config, Groups, Head, Hidden, Intermediate, KvHeads, QueryHeads, Vocabulary,
    };
    use crate::modules::language::Readout;
    use crate::modules::linear::Linear;
    use crate::modules::normalization::RmsNorm;
    use crate::tensor::cache::{Block, Blocks, LayerPool};
    use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
    use crate::tensor::scalar::{F32, Index};
    use crate::tensor::{Parameter, live, prelude::*};

    axes![MaxRows = 2048];

    /// Rows in one prompt fill of a two-chip launch.
    pub type Wide = live::Rows<256>;

    /// Combined local Q, K and V heads on one chip.
    #[derive(Clone, Debug)]
    pub struct QkvHeads<const C: Config>;

    impl<const C: Config> AxisName for QkvHeads<C> {
        const NAME: Ident = Ident::new("QkvHeads");
        const SIZE: usize = (C.query_heads() + 2 * C.kv_heads) / 2;
    }

    /// Windows of 512 cached keys a prompt chunk attends at most.
    #[derive(Clone, Debug)]
    pub struct AttnWindows<const C: Config>;

    impl<const C: Config> AxisName for AttnWindows<C> {
        const NAME: Ident = Ident::new("AttnWindows");
        const SIZE: usize = C.windows / 2;
    }

    #[derive(Clone, Debug)]
    pub(crate) struct LocalQHeads<const C: Config>;

    impl<const C: Config> AxisName for LocalQHeads<C> {
        const NAME: Ident = Ident::new("LocalQHeads");
        const SIZE: usize = C.query_heads() / 2;
    }

    pub(crate) type DecodeWaves = Waves<64>;
    pub(crate) type WideTime = WideTime128;
    pub(crate) type SlotRun = slots::Run<LocalKvHeads, f8e4m3>;
    pub(crate) type SlotCount = slots::Slot<LocalKvHeads, f8e4m3>;
    pub(crate) type CausalReach<const C: Config> = causal::Reach<AttnWindows<C>>;
    pub(crate) type PositionTable<const C: Config> = causal::PositionTable<AttnWindows<C>, Chips>;

    pub type Chips = m![{ Symbol<Shard<2>> }];
    pub type HalfHidden<const C: Config> = m![{ Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2)];
    pub type LocalHidden<const C: Config> = Part<Hidden<C>, 2>;
    pub type LocalKvHeads = Part<KvHeads, 2>;
    pub type LocalIntermediate<const C: Config> = Part<Intermediate<C>, 2>;

    pub type QkvCluster<const C: Config> =
        m![{ Symbol<QkvHeads<C>> } / ({ Symbol<QkvHeads<C>> } / 2)];
    pub type QkvBlocks<const C: Config> = m![
        { Symbol<QkvHeads<C>> } % ({ Symbol<QkvHeads<C>> } / 2) / ({ Symbol<QkvHeads<C>> } / 8)
    ];
    pub type QkvParts<const C: Config> = m![{ Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 64)];
    pub type QkvSlices<const C: Config> = m![{ QkvBlocks<C> }, { QkvParts<C> }];
    pub type QkvElem<const C: Config> = Pair<
        m![{ Symbol<QkvHeads<C>> } % ({ Symbol<QkvHeads<C>> } / 8), Head / 4],
        m![
            { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 64) / 16,
            Head % 4,
            { Symbol<Hidden<C>> } % 16
        ],
    >;
    pub type QkvSlabs<const C: Config> =
        m![{ QkvCluster<C> }, { QkvBlocks<C> }, { QkvParts<C> }, { QkvElem<C> }];
    pub type QkvScaleElem<const C: Config> = m![
        { QkvCluster<C> },
        { QkvBlocks<C> },
        { Symbol<QkvHeads<C>> } % ({ Symbol<QkvHeads<C>> } / 8),
        Head
    ];

    pub type OCluster<const C: Config> = m![
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<Hidden<C>> } / 4)
    ];
    pub type OBlocks<const C: Config> = m![
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 4) / ({ Symbol<Hidden<C>> } / 16)
    ];
    pub type OParts<const C: Config> = m![{ Symbol<QueryHeads<C>> }, Head / 64];
    pub type OSlices<const C: Config> = m![{ OBlocks<C> }, { OParts<C> }];
    pub type OElem<const C: Config> = m![
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 16) / 4,
        Head % 64 / 16,
        { Symbol<Hidden<C>> } % 4,
        Head % 16
    ];
    pub type OSlabs<const C: Config> =
        m![{ OCluster<C> }, { OBlocks<C> }, { OParts<C> }, { OElem<C> }];

    pub type MlpCluster<const C: Config> =
        m![{ Symbol<LocalIntermediate<C>> } / ({ Symbol<LocalIntermediate<C>> } / 2)];
    pub type MlpBlocks<const C: Config> = m![
        { Symbol<LocalIntermediate<C>> } % ({ Symbol<LocalIntermediate<C>> } / 2)
            / ({ Symbol<LocalIntermediate<C>> } / 8)
    ];
    pub type MlpParts<const C: Config> = m![{ Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 64)];
    pub type MlpSlices<const C: Config> = m![{ MlpBlocks<C> }, { MlpParts<C> }];
    pub type MlpElem<const C: Config> = m![
        { Symbol<LocalIntermediate<C>> } % ({ Symbol<LocalIntermediate<C>> } / 8) / 4,
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 64) / 16,
        { Symbol<LocalIntermediate<C>> } % 4,
        { Symbol<Hidden<C>> } % 16
    ];
    pub type MlpSlabs<const C: Config> =
        m![{ MlpCluster<C> }, { MlpBlocks<C> }, { MlpParts<C> }, { MlpElem<C> }];

    pub type DownOwner<const C: Config> = m![{ Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 2)];
    pub type DownBlocks<const C: Config> = m![
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 2) / ({ Symbol<Hidden<C>> } / 8)
    ];
    pub type DownParts<const C: Config> =
        m![{ Symbol<LocalIntermediate<C>> } / ({ Symbol<LocalIntermediate<C>> } / 64)];
    pub type DownSlices<const C: Config> = m![{ DownBlocks<C> }, { DownParts<C> }];
    pub type DownElem<const C: Config> = m![
        { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 8) / 4,
        { Symbol<LocalIntermediate<C>> } % ({ Symbol<LocalIntermediate<C>> } / 64) / 16,
        { Symbol<Hidden<C>> } % 4,
        { Symbol<LocalIntermediate<C>> } % 16
    ];
    pub type DownSlabs<const C: Config> =
        m![{ DownOwner<C> }, { DownBlocks<C> }, { DownParts<C> }, { DownElem<C> }];

    pub type ScaleScalar = m![1 # 8];
    pub type HalfRows<const C: Config> = HbmTensor<bf16, Chips, m![MaxRows, { HalfHidden<C> }]>;
    pub type RotRows = HbmTensor<bf16, Chips, m![MaxRows, Head]>;
    pub type SlotTable = HbmTensor<i32, Chips, m![MaxRows]>;

    /// APPROX: keys and values are rounded to FP8, which the checkpoint does not ask for.
    pub type AttnBlocks = Blocks<LocalKvHeads, Head, Block, f8e4m3, Chips>;
    pub type CachePool<'a> = LayerPool<'a, LocalKvHeads, Head, f8e4m3, Chips>;
    pub type DecodeItems<const C: Config> =
        Items<LocalKvHeads, Groups<C>, Head, Waves<64>, Chips, WideTime128, DecodeSlots>;
    pub type DecodeShape = ItemsShape<slots::Shape>;
    type DecodeSlots = slots::Slots<LocalKvHeads, Head, Waves<64>, SlotRun, SlotCount, Chips>;
    pub type AttnPages<const C: Config> = CausalChunkPages<AttnWindows<C>, Chips>;

    /// One layer's TP2 static FP8 parameters in memory `X`, a stack of them in `(Depth<L>, X)`.
    #[derive(DeviceSend, Transfer)]
    #[transfer(manual)]
    pub struct Layers<const C: Config, X: Memory> {
        pub input_norm: X::Tensor<bf16, Chips, HalfHidden<C>>,
        pub qkv_inv: X::Tensor<f32, Chips, ScaleScalar>,
        pub qkv_codes: X::Tensor<f8e4m3, Chips, QkvSlabs<C>>,
        pub qkv_scale: X::Tensor<f32, Chips, QkvScaleElem<C>>,
        pub o_inv: X::Tensor<f32, Chips, ScaleScalar>,
        pub o_codes: X::Tensor<f8e4m3, Chips, OSlabs<C>>,
        pub o_scale: X::Tensor<f32, Chips, ScaleScalar>,
        pub post_norm: X::Tensor<bf16, Chips, HalfHidden<C>>,
        pub mlp_inv: X::Tensor<f32, Chips, ScaleScalar>,
        pub gate_codes: X::Tensor<f8e4m3, Chips, MlpSlabs<C>>,
        pub gate_scale: X::Tensor<f32, Chips, ScaleScalar>,
        pub up_codes: X::Tensor<f8e4m3, Chips, MlpSlabs<C>>,
        pub up_scale: X::Tensor<f32, Chips, ScaleScalar>,
        pub down_inv: X::Tensor<f32, Chips, ScaleScalar>,
        pub down_codes: X::Tensor<f8e4m3, Chips, DownSlabs<C>>,
        pub down_scale: X::Tensor<f32, Chips, ScaleScalar>,
    }

    /// Two-chip FP8 causal language model holding `N` distinct stacked layers. A chip embeds its
    /// half of the hidden features; both chips hold the final norm and the head whole.
    #[derive(DeviceSend, Transfer)]
    #[transfer(manual)]
    pub struct ForCausalLM<
        const C: Config,
        const N: usize,
        const E: usize,
        X: Memory = Dram,
        Stack = Layers<C, (Depth<N>, X)>,
    > {
        pub embed_tokens:
            X::Tensor<bf16, Chips, m![{ Symbol<Vocabulary<C>> }, { Symbol<LocalHidden<C>> }]>,
        pub layers: Stack,
        pub norm: RmsNorm<
            Hidden<C>,
            F32<E>,
            Chips,
            Parameter<
                m![{ Symbol<Hidden<C>> }],
                Chips,
                X::Tensor<bf16, Chips, m![{ Symbol<Hidden<C>> }]>,
            >,
        >,
        pub lm_head: Readout<
            Linear<
                X::Tensor<bf16, Chips, m![{ Symbol<Vocabulary<C>> }, { Symbol<Hidden<C>> }]>,
                X::Tensor<f32, Chips, m![{ Symbol<Vocabulary<C>> }]>,
            >,
            X::Tensor<i32, Chips, m![{ Symbol<Vocabulary<C>> }]>,
        >,
    }

    /// A launch's next tokens, one for each selected row in order; the tokens past them are unspecified.
    pub type Tokens = HbmTensor<i32, Chips, m![MaxRows]>;

    /// What a launch reads beside its tokens, a copy on both chips; a row past the live ones holds token 0.
    #[derive(DeviceSend)]
    pub struct Operands<const C: Config> {
        /// The count of rows whose next token the launch returns, and those rows.
        pub selected: (Index<Chips>, Ids<MaxRows, Chips>),
        /// The cosines and sines of each row's position, as the rotation multiplies them.
        pub rotation: (RotRows, RotRows),
        /// Each row's cache slot, a byte offset in a layer.
        pub slots: SlotTable,
        /// The rows that attend alone over their history.
        pub items: DecodeItems<C>,
        /// The rows of one prompt chunk, or none.
        pub pages: AttnPages<C>,
    }

    /// Orders the 24 heads of a chip's fused projection: a slice holds two query heads, then a key
    /// head on cluster 0 or a value head on cluster 1.
    pub const fn fused_head(position: usize) -> usize {
        let (cluster, block, third) = (position / 12, position % 12 / 3, position % 3);
        if third < 2 {
            8 * cluster + 2 * block + third
        } else {
            16 + 4 * cluster + block
        }
    }
}

/// Llama's causal model of dimensions `C` and `N` layers `L`.
pub type LlamaForCausalLM<const C: Config, L, const N: usize> = Model<C, L, N, EPSILON>;

/// Llama 3 8B's dimensions.
pub const CONFIG: Config = Config {
    hidden: 4096,
    intermediate: 14336,
    vocabulary: 128256,
    // 128256 rows leave each of a head's slices 4008, which split only into 167 passes of 24 rows;
    // 131072 leave 4096, 16 passes of 256.
    compiled_vocabulary: 131072,
    kv_heads: 8,
    head_dim: 128,
    groups: 4,
    rotated: 128,
    windows: 80,
    layers: 32,
    tempered: false,
};

/// `num_hidden_layers`.
pub const DEPTH: usize = CONFIG.layers;

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// The output features of `Heads` heads of `Head` features, as the contraction's one output axis.
#[derive(Clone, Debug)]
pub struct HeadWidth<Heads, Head>(PhantomData<(Heads, Head)>);

impl<Heads: AxisName, Head: AxisName> AxisName for HeadWidth<Heads, Head> {
    const NAME: Ident = Ident::new("HeadWidth");
    const SIZE: usize = Heads::SIZE * Head::SIZE;
}

/// The binding's body of dimensions `C` and `N` layers `L`: the embedding, the layers stacked leaf by
/// leaf and the final norm.
pub type CatalogBody<const C: Config, L, const N: usize, const E: usize> = Backbone<
    Embedding<Vocabulary<C>, Hidden<C>, Chip>,
    <L as Transfer>::In<(Depth<N>, Dram)>,
    RmsNorm<Hidden<C>, F32<E>, Chip>,
>;

/// One layer of the binding, `model.layers.N`, a subtree that loads alone: its query, key, value,
/// output, packed gate/up and down projections. `H` norms each query and key head, or is `()` where
/// the family takes them as projected; `E` is its norms' epsilon, as FP32 bits.
pub type CatalogLayer<const C: Config, Query, Key, Value, Output, GateUp, Down, H, const E: usize> =
    PreNorm<
        attention::Attention<
            attention::Projection<Query, Key, Value>,
            DotProduct<PhantomData<(KvHeads, Groups<C>, Head)>, F32<SCALE>>,
            Output,
            "o_proj",
            Rotary<Head>,
            (),
            H,
            H,
        >,
        Mlp<GateUp, SwiGlu, Down>,
        RmsNorm<Hidden<C>, F32<E>, Chip>,
        Add,
    >;

/// The layer of BF16 weights.
pub type Dense<const C: Config, H = (), const E: usize = EPSILON> = CatalogLayer<
    C,
    DenseHeads<Hidden<C>, QueryHeads<C>>,
    DenseHeads<Hidden<C>, KvHeads>,
    DenseHeads<Hidden<C>, KvHeads>,
    Linear<HbmTensor<bf16, Chip, m![{ Symbol<Hidden<C>> }, { Symbol<QueryWidth<C>> }]>, ()>,
    Linear<Weight<Hidden<C>, GateUp<Intermediate<C>>, Chip>>,
    Linear<Weight<Intermediate<C>, Hidden<C>, Chip>>,
    H,
    E,
>;

/// The layer of E4M3 weights with one FP32 scale per output channel, over BF16 activations.
pub type WeightScaled<const C: Config, H = (), const E: usize = EPSILON> = CatalogLayer<
    C,
    ScaledHeads<Hidden<C>, QueryHeads<C>>,
    ScaledHeads<Hidden<C>, KvHeads>,
    ScaledHeads<Hidden<C>, KvHeads>,
    Parameter<
        m![{ Symbol<Hidden<C>> }, { Symbol<QueryWidth<C>> }],
        Chip,
        fp8::ChannelScaled<QueryWidth<C>, Hidden<C>>,
    >,
    Linear<
        Weight<
            Hidden<C>,
            GateUp<Intermediate<C>>,
            Chip,
            fp8::ChannelScaled<Hidden<C>, GateUp<Intermediate<C>>>,
        >,
    >,
    Linear<
        Weight<Intermediate<C>, Hidden<C>, Chip, fp8::ChannelScaled<Intermediate<C>, Hidden<C>>>,
    >,
    H,
    E,
>;

/// A projection's channel-scaled weight: `Count` heads of rows over `In` inputs.
type ScaledHeads<In, Count> =
    Parameter<m![Count, Head, In], Chip, fp8::ChannelScaled<In, HeadWidth<Count, Head>>>;

/// The greedy head over the vocabulary rows: the projection whose bias lowers the padded rows, and
/// the first maximum of each row's scores.
pub type LmHead<const C: Config> = Readout<
    Linear<
        HbmTensor<bf16, Chip, m![{ Symbol<Vocabulary<C>> }, { Symbol<Hidden<C>> }]>,
        HbmTensor<f32, Chip, m![{ Symbol<Vocabulary<C>> }]>,
    >,
    HbmTensor<i32, Chip, m![{ Symbol<Vocabulary<C>> }]>,
>;

type DenseHeads<In, Count> = Linear<HbmTensor<bf16, Chip, m![Count, Head, In]>, ()>;

/// The rotary tiles of a launch's rows: the keys', then the queries' where they are
/// [`tempered`](Config::tempered).
pub struct Slots<const C: Config>;

impl<const C: Config> AxisName for Slots<C> {
    const NAME: Ident = Ident::new("Slots");
    const SIZE: usize = 8 * (1 + C.tempered as usize);
}

/// The rows of a launch; a runtime count of them is live.
pub type Capacity = live::Rows<1024>;

/// The rows attention reads and writes: a chunk's last query tile reaches up to one tile past the
/// launch's rows.
pub type Reach = live::Rows<2048>;

/// The prompt chunks of a launch.
pub type Sequences = live::Rows<8>;

/// The positions a launch over dimensions `C` covers: the context they are compiled for, the keys of
/// its windows.
pub struct Positions<const C: Config>;

impl<const C: Config> AxisName for Positions<C> {
    const NAME: Ident = Ident::new("Positions");
    const SIZE: usize = Windows::<C>::SIZE * (32 * Block::SIZE);
}

/// The rows of a rotation table over dimensions `C`: every position's, then where the queries are
/// tempered every position's again, times its temperature.
pub struct Rotations<const C: Config>;

impl<const C: Config> AxisName for Rotations<C> {
    const NAME: Ident = Ident::new("Rotations");
    const SIZE: usize = Positions::<C>::SIZE * (1 + C.tempered as usize);
}

/// The wide waves of a launch over dimensions `C`: those its rows take when each attends the whole
/// context under either tiling, so its call's work holds whatever it admits.
pub struct Waves<const C: Config>;

impl<const C: Config> AxisName for Waves<C> {
    const NAME: Ident = Ident::new("Waves");
    const SIZE: usize = {
        assert!(C.kv_heads == KvHeads::SIZE && C.head_dim == Head::SIZE && C.rotated == C.head_dim);
        paged::ItemsShape::waves::<Groups<C>>(rows::<Windows<C>>(), Positions::<C>::SIZE)
    };
}

/// A launch's attention work: what the host packs and stages for its rows.
pub type Work<const C: Config> =
    paged::Work<Sequences, KvHeads, Groups<C>, Head, Waves<C>, Windows<C>>;

/// A launch's token IDs, one for each of its rows.
pub type Ids = embedding::Ids<Capacity>;

/// A launch's next tokens, one I32 for each selected row in order; rows past them are unspecified.
pub type Tokens = HbmTensor<i32, Chip, m![{ Symbol<Capacity> }]>;

/// A launch's hidden values, a row for each selected row in order; rows past them are unspecified.
pub type Values<const C: Config> =
    HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, { Symbol<Hidden<C>> }]>;

/// A launch's scores, label columns first, a row for each selected row in order; rows past them
/// are unspecified.
pub type Scores = HbmTensor<f32, Chip, m![{ Symbol<Capacity> }, { Symbol<Columns> }]>;

/// A launch's rows of at most `R`, a copy on each chip of `Chips`: each row's token ID, the count of
/// live rows, which come first, and the operands `Attn` of the model's attention.
#[derive(DeviceSend)]
pub struct Input<Attn, R: AxisName = Capacity, Chips: M = Chip> {
    pub tokens: embedding::Ids<R, Chips>,
    pub live: Index<Chips>,
    pub attention: Attn,
}

/// Each launch row's position index and cache slot byte offset.
#[derive(DeviceSend)]
pub struct Batch<Capacity: AxisName, Reach: AxisName, Chips: M + 'static = Chip> {
    pub positions: HbmTensor<i32, Chips, m![Capacity]>,
    pub slot: HbmTensor<i32, Chips, m![Reach]>,
}

/// A launch's operands beside its token IDs and live count: its rows, its attention work and the
/// rows it returns; its rows' rotation is gathered in `Slots` tiles.
#[derive(DeviceSend)]
pub struct Operands<const C: Config> {
    pub batch: Batch<Capacity, Reach>,
    /// The launch's attention work, which the layers attend.
    pub work: Work<C>,
    pub selected: Selected<Capacity>,
}

/// The rotation of a launch's rows, gathered from the positions' table it loads from the config.
pub(crate) type Position<const C: Config> =
    Rotary<Head, Head, bf16, Chip, Table<Rotations<C>, Row<Head>>>;

/// The base model over the body `B` of `N` layers `L`, with the rotary table its launches gather their
/// rows' rotation from.
pub type Over<const C: Config, B, L, const N: usize> = BaseModel<C, B, Position<C>, N, L>;

/// The base model of dimensions `C` and `N` layers `L`, its rows normed by an RMS norm of epsilon `E`.
pub type Base<const C: Config, L, const N: usize, const E: usize> =
    Over<C, CatalogBody<C, L, N, E>, L, N>;

/// The causal model over a [`Base`] and the greedy head, tied to the embedding when `TIED`.
pub type Model<const C: Config, L, const N: usize, const E: usize, const TIED: bool = false> =
    ForCausalLM<C, Base<C, L, N, E>, LmHead<C>, TIED>;

/// The sequence classifier over a [`Base`] and its score head.
pub type Classifier<const C: Config, L, const N: usize, const E: usize> =
    ForSequenceClassification<C, Base<C, L, N, E>, language::Classifier<Hidden<C>>>;

/// The state of a launch's layers: the cache, whose blocks hold each layer's as an equal range in
/// layer order, so a layer selects its range by an entry, then the layers' slots `L`.
pub type Stack<'b, L> = (&'b mut Blocks<KvHeads, Head>, L);

/// A launch's body's state: the hidden rows the embedding writes and the layers' state `L`, a
/// [`Stack`], then the final norm's, which holds none.
pub type Body<'s, const C: Config, L> =
    &'s mut ((HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>, L), ());

/// A launch's state: its body's, then the place `O` its head writes the selected rows' outputs in,
/// their tokens by default.
pub type State<'s, const C: Config, L, O = Tokens> = &'s mut (
    ((HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>, L), ()),
    O,
);

/// A LoRA adapter of dimensions `C` over memory `X`: each layer's [`Terms`].
pub type Adapter<const C: Config, const LAYERS: usize, X> = [Terms<C, X>; LAYERS];

/// One layer's terms of an [`Adapter`]: the updates of its query, key, value and output projections
/// and of its feed-forward's packed gate/up and down projections.
pub type Terms<const C: Config, X> = Projections<
    Factors<Rank<1>, Hidden<C>, HeadWidth<QueryHeads<C>, Head>, X>,
    Factors<Rank<1>, Hidden<C>, HeadWidth<KvHeads, Head>, X>,
    Factors<Rank<1>, Hidden<C>, HeadWidth<KvHeads, Head>, X>,
    Factors<Rank<1>, QueryWidth<C>, Hidden<C>, X>,
    lora::GateUp<Factors<Rank<2>, Hidden<C>, GateUp<Intermediate<C>>, X>>,
    Factors<Rank<1>, Intermediate<C>, Hidden<C>, X>,
>;

/// An update's `[K, In]` and `[Out, K]` factors in memory `X`.
type Factors<K, In, Out, X> = lora::Term<
    <X as Memory>::Tensor<bf16, Chip, m![K, In]>,
    <X as Memory>::Tensor<bf16, Chip, m![Out, K]>,
>;

/// A selection of a launch's rows over the rank columns of its `N` adapters: one on the columns of
/// the adapter that a row runs with, zero on every other.
pub type Selection<const N: usize> =
    HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, { Symbol<Ranks<N>> }]>;

/// What a layer's projections run with in a call of `N` adapters of dimensions `C`: each adapter's
/// terms of the layer, and the adapter of each of the launch's rows.
#[derive(DeviceSend)]
pub struct Adapted<'t, const C: Config, const N: usize> {
    pub terms: [&'t Terms<C, Dram>; N],
    pub selection: &'t Selection<N>,
}

/// What a launch's leaves read beside its token IDs, prepared once before its first layer runs:
/// its rows' rotation and cache slots, its attention work and the rows it returns.
pub type Context<'a, Capacity, Reach, Slots, Work> = (
    (
        Gathered<Slots, Row<Head>>,
        &'a HbmTensor<i32, Chip, m![Reach]>,
        &'a Work,
    ),
    &'a Selected<Capacity>,
);

/// The score multiplier of 128-feature heads.
pub(crate) const SCALE: usize = geometry::scale(Head::SIZE);

pub(crate) type Norm<W, const EPSILON: usize, X = Dram> = RmsNorm<
    W,
    F32<EPSILON>,
    Chip,
    Parameter<m![W], Chip, <X as Memory>::Tensor<bf16, Chip, m![W]>>,
>;

pub(crate) type HiddenHbm<const C: Config> =
    HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, { Symbol<Hidden<C>> }]>;
pub(crate) type RotHbm = HbmTensor<bf16, Chip, m![{ Symbol<Capacity> }, Head]>;
pub(crate) type LayerCache<'a> = cache::Cache<'a, KvHeads, Head, Reach, Capacity>;

pub(crate) type LayerWork<'a, const C: Config> =
    paged::Context<'a, Sequences, KvHeads, Groups<C>, Head, Waves<C>, Windows<C>, Capacity>;

/// The norm of each query and key head, its gain replicated over the slices.
pub(crate) type HeadNorm<const EPSILON: usize> =
    RmsNorm<Head, F32<EPSILON>, Chip, Parameter<Replicated<Head>, Chip>, EPSILON, (Head,)>;

/// The cluster that holds a query or key head.
pub(crate) type ClQ = m![KvHeads / 4];

/// The gain of a head's norm in the slices `S` that hold heads.
pub(crate) type HeadGainDm<S> = DmTensor<bf16, Chip, ClQ, S, m![Head]>;

/// What a launch's layers read beside their weights and its hidden rows.
pub(crate) struct Launch<'a, const C: Config> {
    /// The live rows.
    pub(crate) rows: usize,
    /// The low and the high half of each row's rotation.
    pub(crate) rotation: (&'a RotHbm, &'a RotHbm),
    /// The queries' own where they are [`tempered`](Config::tempered).
    tempered: Option<(&'a RotHbm, &'a RotHbm)>,
    pub(crate) cache: LayerCache<'a>,
    pub(crate) work: &'a LayerWork<'a, C>,
}

impl<'a, const C: Config> Launch<'a, C> {
    /// The rotation of the rows' queries, which scales them where they are
    /// [`tempered`](Config::tempered).
    #[inline]
    pub(crate) fn queries(&self) -> (&'a RotHbm, &'a RotHbm) {
        self.tempered.unwrap_or(self.rotation)
    }
}

axes![RowTile = 128];

type ActS<const C: Config> = m![RowTile / 8, { Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 16)];
pub(crate) type ActInDm<const C: Config> = DmTensor<
    bf16,
    Chip,
    m![2],
    ActS<C>,
    m![RowTile % 8, { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 16)],
>;
pub(crate) type NormGainDm<const C: Config> =
    DmTensor<bf16, Chip, m![2], ActS<C>, m![{ Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 16)]>;

/// A row tile as HBM stores [`Blocked`] rows: one feature part a slice, its rows in one run.
type PartsDm<const C: Config> = DmTensor<
    bf16,
    Chip,
    m![RowTile / 64],
    m![{ Part<Hidden<C>> } # 256],
    m![RowTile % 64, { Offset<Hidden<C>> }],
>;

/// A row tile as HBM stores rows: at least one burst of features a slice.
type RowsDm<const C: Config> = DmTensor<
    bf16,
    Chip,
    m![RowTile / 64],
    m![1 # 4, RowTile % 64 / 8, { Symbol<Hidden<C>> } / ({ Symbol<Hidden<C>> } / 8)],
    m![RowTile % 8, { Symbol<Hidden<C>> } % ({ Symbol<Hidden<C>> } / 8)],
>;

type Embed<const C: Config> = Embedding<
    Vocabulary<C>,
    Hidden<C>,
    Chip,
    Parameter<
        m![{ Symbol<Vocabulary<C>> }, { Symbol<Hidden<C>> }],
        Chip,
        HbmTensor<bf16, Chip, m![{ Symbol<Vocabulary<C>> }, { Symbol<Hidden<C>> }]>,
    >,
>;

pub(crate) type DecoderBody<const C: Config, Layers, const EPSILON: usize> =
    Backbone<Embed<C>, Layers, Norm<Hidden<C>, EPSILON>>;

/// The base model's normalized rows and those its launch returns.
type Outcome<'a, const C: Config> = (
    HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>,
    &'a Selected<Capacity>,
);

/// The rows a call runs at most when each attends all of its `W` windows as a work item: the
/// compiled items hold 64 rows of the shared context and 16 of a longer one.
pub const fn rows<W: AxisName>() -> usize {
    if W::SIZE <= Chunks::SIZE { 64 } else { 16 }
}

/// Runs the embedding, the layers, and the final norm over the base model, returning the
/// normalized rows and the selected row mask for the head.
#[inline]
pub(crate) fn run_body<
    'a,
    's,
    const C: Config,
    Layers,
    const DEPTH: usize,
    const EPSILON: usize,
>(
    device: &mut Device,
    (body, rotary): (&DecoderBody<C, Layers, EPSILON>, &Position<C>),
    (input, embedded, blocks): (
        &mut Input<&'a Operands<C>>,
        &'s mut HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>,
        &'s mut &mut Blocks<KvHeads, Head>,
    ),
    run_stack: impl FnOnce(&mut Device, &Layers, HiddenHbm<C>, Launch<'_, C>) -> HiddenHbm<C>,
) -> (
    HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>>,
    &'a Selected<Capacity>,
) {
    let live = Live::<(), Capacity>::read(&input.live);
    let work = input.attention.work.read::<Capacity>();
    let mut group_rot: Gathered<Slots<C>, Row<Head>> = hbm();
    let live_tiles = live.count::<Tile>();
    embedding::embedding::<(), _>(
        &mut *device,
        (
            &rotary.table,
            &input.attention.batch.positions,
            (&mut group_rot, 0),
            live_tiles,
        ),
    );
    if const { Slots::<C>::SIZE > Capacity::SIZE.div_ceil(Tile::SIZE) } {
        let offset = const { (Rotations::<C>::SIZE / 2) as i32 };
        let tiles = const { Capacity::SIZE.div_ceil(Tile::SIZE) };
        let positions = add(&mut *device, (&input.attention.batch.positions, offset));
        embedding::embedding::<(), _>(
            &mut *device,
            (
                &rotary.table,
                &positions,
                (&mut group_rot, tiles),
                live_tiles,
            ),
        );
    }
    let slots = &input.attention.batch.slot;
    let selected = &input.attention.selected;
    let (rot_low, rot_high) = split_rotary::<C, 0>(&mut *device, &group_rot, live);
    let tempered = match const { C.tempered } {
        true => Some(split_rotary::<C, 1>(&mut *device, &group_rot, live)),
        false => None,
    };
    let Backbone {
        embed_tokens: embedding,
        layers: stack,
        norm,
    } = body;
    embedding.forward(&mut *device, (&input.tokens, live, &mut *embedded));
    let hidden = {
        let mut rows: HiddenHbm<C> = hbm();
        for tile in 0..live.count::<RowTile>() {
            let source = embedded
                .view()
                .tile::<m![{ Symbol<Capacity> } / RowTile], 1, m![
                    { Part<Hidden<C>> },
                    { Symbol<Capacity> } / RowTile = 1 # ({ Symbol<Capacity> } / RowTile),
                    { Symbol<Capacity> } % RowTile,
                    { Offset<Hidden<C>> }
                ]>(tile);
            // SAFETY: the source tile holds `RowTile` rows per feature part under the same outer stride.
            let source = unsafe {
                source.reshape::<Chip, m![
                    { Part<Hidden<C>> },
                    1 # ({ Symbol<Capacity> } / RowTile),
                    RowTile,
                    { Offset<Hidden<C>> }
                ]>()
            };
            let parts = contramap::<PartsDm<C>, { Transport::Tdma }, (), _>(device, source);
            // Through DM, so that neither side of HBM moves a part of a burst.
            let mut dm = alloc::<RowsDm<C>>();
            contramap::<_, { Transport::Tdma }, (), _>(device, (parts.view(), dm.view_mut()));
            rows = contramap::<HiddenHbm<C>, { Transport::Tdma }, (), _>(device, (rows, tile, &dm));
        }
        rows
    };
    let stride = blocks.tokens.len() / DEPTH;
    let cache = LayerCache {
        blocks: &mut **blocks,
        slots,
        rows: live,
        stride,
    };
    let launch = Launch {
        rows: live.rows(),
        rotation: (&rot_low, &rot_high),
        tempered: tempered.as_ref().map(|(low, high)| (low, high)),
        cache,
        work: &work,
    };
    let out = run_stack(&mut *device, stack, hidden, launch);
    let gain = contramap::<NormGainDm<C>, { Transport::Tdma }, (), _>(device, &norm.weight.tensor);
    let mut head: HbmTensor<bf16, Chip, Blocked<Hidden<C>, Capacity>> = hbm();
    for tile in 0..live.count::<RowTile>() {
        let x = contramap::<ActInDm<C>, { Transport::Tdma }, (), _>(device, (&out, tile));
        let y = rms_norm(device, (&x, &gain, F32::<EPSILON>));
        let mut parts = alloc::<PartsDm<C>>();
        contramap::<_, { Transport::Tdma }, (), _>(device, (y.view(), parts.view_mut()));
        let dst = head
            .view_mut()
            .tile::<m![{ Symbol<Capacity> } / RowTile], 1, m![
                { Part<Hidden<C>> },
                { Symbol<Capacity> } / RowTile = 1 #{!} ({ Symbol<Capacity> } / RowTile),
                { Symbol<Capacity> } % RowTile,
                { Offset<Hidden<C>> }
            ]>(tile);
        // SAFETY: destination tile holds `RowTile` rows per feature chunk under the same outer stride.
        let dst = unsafe {
            dst.reshape::<Chip, m![
                { Part<Hidden<C>> },
                1 #{!} ({ Symbol<Capacity> } / RowTile),
                RowTile,
                { Offset<Hidden<C>> }
            ]>()
        };
        contramap::<_, { Transport::Tdma }, (), _>(device, (parts.view(), dst));
    }
    (head, selected)
}

/// The heads `rows` normed by `gain`, or as they are where the family has no norm.
#[inline]
pub(crate) fn normalize<Rows, S: M, const EPSILON: usize>(
    device: &mut Device,
    rows: Rows,
    gain: &Option<HeadGainDm<S>>,
) -> Rows
where
    RmsNorm<Head, F32<EPSILON>, Chip, ()>:
        for<'a> Module<(&'a Rows, &'a HeadGainDm<S>), Output = Rows>,
{
    match gain {
        Some(gain) => {
            RmsNorm::<Head, F32<EPSILON>, Chip, ()>::new(()).forward(device, (&rows, gain))
        }
        None => rows,
    }
}

/// The low and the high halves of the live rows' rotations, those of the `SHIFT`-th table a launch
/// gathers: the keys', then the queries' own where they are [`tempered`](Config::tempered).
#[inline]
pub(crate) fn split_rotary<const C: Config, const SHIFT: usize>(
    device: &mut Device,
    grouped: &Gathered<Slots<C>, Row<Head>>,
    live: Live<(), Capacity>,
) -> (RotHbm, RotHbm) {
    type Half = Row<Head>;
    type Tiles = m![{ Symbol<Capacity> } / Tile];
    type StageDm =
        DmTensor<bf16, Chip, m![Tile / 64], m![Tile % 64, OutputHalf, Half / 32], m![Half % 32]>;
    type HalvesHbm = HbmTensor<bf16, Chip, m![{ Tiles }, Tile, OutputHalf, Half]>;
    let (mut low, mut high) = (alloc::<HalvesHbm>(), alloc::<HalvesHbm>());
    for tile in 0..live.count::<Tile>() {
        let slot = if const { SHIFT == 0 } {
            tile
        } else {
            SHIFT * const { Capacity::SIZE / Tile::SIZE } + tile
        };
        #[unroll]
        for half in 0..InputHalf::SIZE {
            let into = if half == 0 { &mut low } else { &mut high };
            let staged = contramap::<StageDm, { Transport::Tdma }, (), _>(
                device,
                grouped
                    .view()
                    .tile::<m![{ Symbol<Slots<C>> }], 1, m![
                        { Symbol<Slots<C>> } = 1 # ({ Symbol<Slots<C>> }),
                        Tile,
                        OutputHalf,
                        InputHalf,
                        Half
                    ]>(slot)
                    .tile::<m![InputHalf], 1, m![
                        { Symbol<Slots<C>> } = 1 # ({ Symbol<Slots<C>> }),
                        Tile,
                        OutputHalf,
                        InputHalf = 1 # InputHalf,
                        Half
                    ]>(half),
            );
            let into = into.view_mut().tile::<Tiles, 1, m![
                { Tiles } = 1 #{!} ({ Tiles }),
                Tile,
                OutputHalf,
                Half
            ]>(tile);
            contramap::<_, { Transport::Tdma }, (), _>(device, (staged.view(), into));
        }
    }
    // SAFETY: the tiles are the launch's rows, and the output halves of a row its head, in order.
    (unsafe { low.reshape() }, unsafe { high.reshape() })
}
