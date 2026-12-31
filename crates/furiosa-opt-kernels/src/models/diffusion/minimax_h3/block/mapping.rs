//! The axes of the block, what its weights, a request and the rows between its launches hold, and the
//! tensors a launch works in. `Copies` hold the same values in every slice of a broadcast factor,
//! before the slices are named; a `Register` is what a pass reads.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::models::diffusion::minimax_h3::geometry::{AUDIO_ROWS, DEFAULT_MAX_TEXT, PARTS};
use crate::primitives::zip_with::Interleave;

axes![
    ChipAxis = 4,
    Source = 4,
    LocalCap = 10240,
    LocalGroups = 640,
    PackedCap = 10496,
    JoinedCap = 40960,
    JoinedGroups = 2560,
    RowTile = 256,
    Row = 16,
    Width = 5376,
    Time = 3072,
    TimeStep = 2,
    TimeFeatures = 2688,
    ModRows = 8,
    LocalMod = 24192,
    FullMod = 96768,
    Modality = 3,
    JointLanes = 5376,
    QueryKey = 2,
    Head = 128,
    Channel = 136,
    Ones = 8,
    LocalAttended = 1792,
    InterHalf = 7168,
    KeySpans = 17,
    KeySpan = 2560,
    KeyShare = 32,
    KeyBlock = 80,
    KeyGroups = 2720,
    GroupTile = 16,
    GroupBlock = 8,
    GroupRun = 4,
    GroupOne = 1,
    WindowGroups = 64,
    ModChunks = 6,
    SpanTile = 4,
    HeadPad = 16,
    HeadSlot = 8,
    Kept = 168,
    ValueHalf = 2,
    ValueLanes = 1024,
    ValuePair = 2,
    SplitLanes = 640,
    ClusterHeads = 7,
    Band = 8,
    QueryTile = 4096,
    QueryTail = 1024,
    HeadOne = 1,
    HeadQuad = 4,
    QueryGroup = 8,
    QueryShare = 32,
    QueryRow = 16,
];

pub type Chip = m![ChipAxis];
/// `Lane` by `Groups` rows of `In % Chunk` inputs, input quads outermost.
pub(crate) type RowRegister<X, C, S, Lane, Groups, In, Chunk> = TrfTensor<
    bf16,
    X,
    C,
    S,
    Lane,
    m![In % ({ Chunk }) / 4, { Groups } / 4, { Groups } % 4, In % 4],
>;

pub(crate) type Dram<E> = HbmTensor<bf16, Chip, E>;
pub(crate) type ModCluster = m![LocalMod % 2688 / 1344];

pub type RowCount = HbmTensor<i32, Chip, m![1]>;
/// A chip's hidden rows between the blocks.
pub type HiddenLayout = m![LocalGroups, Width / 168, Row, Width % 168];
pub type Hidden = Dram<HiddenLayout>;
/// Four copies of the video's time features, then four of the audio's, with a one in column
/// 2688, where the modulation weights hold their bias.
pub type TimeTable = Dram<m![ModRows, Time]>;
/// The embedded video and audio timesteps, before their activation.
pub type EmbeddedTime = HbmTensor<f32, Chip, m![TimeStep, TimeFeatures]>;
/// Hidden rows a row at a time, as the stages around the blocks hold them.
pub type Packed = Dram<m![PackedCap, Width]>;
/// One for a row that holds a token and zero for a padding row, in every lane.
pub type Keep = Dram<m![LocalGroups, Row, Ones]>;
pub type Rotation = Dram<m![JoinedGroups, Row, Head % 64]>;
/// One per visible key and zero per padding key, for every query's softmax mass.
pub type Visible = Dram<m![KeySpans, KeyShare, Ones, KeyBlock]>;

pub type AdalnLayout = m![
    LocalMod / 2688,
    { ModCluster },
    LocalMod % 1344 / 168,
    Time / 96,
    LocalMod % 168,
    Time % 96
];
pub type NormLayout = m![Width];
/// The gains of the queries' and of the keys' norm.
pub type HeadNormLayout = m![QueryKey, Head];
pub type QkvLayout = m![JointLanes / 672, Width / 168, JointLanes % 672, Width % 168];
pub type OutLayout = m![
    Width / 672,
    Source,
    LocalAttended / 224,
    Width % 672,
    LocalAttended % 224
];
pub type UpLayout = m![InterHalf / 448, Width / 168, InterHalf % 448, Width % 168];
pub type DownLayout = m![Width / 672, InterHalf / 224, Width % 672, InterHalf % 224];

/// Row groups of audio on every chip, and the most of text.
pub(crate) const AUDIO_GROUPS: usize = AUDIO_ROWS / Row::SIZE;
pub(crate) const MAX_TEXT_GROUPS: usize = DEFAULT_MAX_TEXT / (PARTS * Row::SIZE);

const _: () = assert!(
    MAX_TEXT_GROUPS + AUDIO_GROUPS <= (SpanTile::SIZE - 1) * GroupTile::SIZE,
    "text and audio lie in the leading tiles of a modulation"
);

/// Row groups of a head in a query tile that holds `Slots` head slots.
#[derive(Clone, Debug)]
pub(crate) struct TileGroups<Slots>(PhantomData<Slots>);

impl<Slots: AxisName> AxisName for TileGroups<Slots> {
    const NAME: Ident = Ident::new("TileGroups");
    const SIZE: usize = QueryTile::SIZE / (Slots::SIZE * Row::SIZE);
}
pub(crate) type Dm<C, S, E, D = bf16> = DmTensor<D, Chip, C, S, E>;
pub(crate) type Vrf<C, S, E> = VrfTensor<f32, Chip, C, S, E>;
pub(crate) type Trf<C, S, L, E> = TrfTensor<bf16, Chip, C, S, L, E>;

pub(crate) type EachCluster = m![2];
pub(crate) type HeadCluster = m![HeadPad / 8];
/// The half of a tile's, or a block's, row groups a cluster owns.
pub(crate) type TileCluster = m![GroupTile / 8];
pub(crate) type BlockCluster = m![GroupBlock / 4];
/// `Groups` of 16 rows by 32 parts of the features.
pub(crate) type RowGroups<Groups> = Dram<m![Groups, Width / 168, Row, Width % 168]>;
/// One row tile of every chip, in the chips' order.
pub(crate) type WindowRows = RowGroups<WindowGroups>;
/// One row tile of every chip.
pub(crate) type Window = Dram<m![ChipAxis, GroupTile, Width / 168, Row, Width % 168]>;
pub(crate) type TimeRowMut = m![ModRows = 1 #{!} 8, Time / 96 = 28 #{!} 32, Time % 96];
pub(crate) type PackedTileMut = m![PackedCap / 256 = 1 #{!} 41, GroupTile, Row, Width];
pub(crate) type LocalModulation = Dram<m![ModRows, LocalMod]>;
pub(crate) type LocalModTile = m![ModRows, LocalMod / 2688 = 1 #{!} 9, LocalMod % 2688];
pub(crate) type FullModulation = Dram<m![ModRows, FullMod]>;
/// The modulation chunks of every row group of the leading row tiles, and of one all-video tile.
pub(crate) type ModulationTiles = Dram<m![SpanTile, ModChunks, GroupTile, Width]>;
/// Those tiles and the first all-video one, which stands for every later tile.
pub(crate) type Modulation = (ModulationTiles, usize);
/// Heads 7 and 15 are padding: cluster `c` attends head `8 * c + s` in its slot `s`.
pub(crate) type Heads<Groups> = Dram<m![HeadPad, Groups, Row, Head]>;
/// The heads by blocks of eight row groups, and one block to write.
pub(crate) type HeadBlocks<Groups> = m![HeadPad, Groups / 8, GroupBlock, Row, Head];
pub(crate) type HeadBlock<Groups> =
    m![HeadPad, Groups / 8 = 1 #{!} (Groups / 8), GroupBlock, Row, Head];

/// Rows of a cluster's eight value slots in turned squares of eight rows by eight features.
pub(crate) type ValueHeads = Dram<
    m![
        ValueHalf,
        KeyGroups,
        Row / 8,
        ValueLanes / 8,
        Row % 8,
        ValueLanes % 8
    ],
>;

/// Slot 7 is padding, so a row's attended features are its leading 1792.
pub(crate) type JoinedHeads = Dram<
    m![
        JoinedGroups,
        HeadSlot,
        { HeadCluster },
        Head / 32,
        Row,
        Head % 32
    ],
>;

/// One row tile of attended rows.
pub(crate) type AttendedTile = m![GroupTile, LocalAttended / 32, Row, LocalAttended % 32];
pub(crate) type OwnedTile = Dram<m![Source, { AttendedTile }]>;
/// One row tile of this chip from every source chip.
pub(crate) type ExchangedTile = HbmTensor<bf16, m![Source], m![ChipAxis, { AttendedTile }]>;
pub(crate) type GatheredTile = Dram<m![Source, { AttendedTile }]>;
pub(crate) type Intermediate = Dram<m![LocalGroups, InterHalf / 112, Row, InterHalf % 112]>;

pub(crate) type AdalnSlice = m![LocalMod % 1344 / 168, Time / 96];
pub(crate) type TimeParts = Dm<EachCluster, m![8, Time / 96], m![ModRows, Time % 96]>;
pub(crate) type TimeRegister = Trf<ModCluster, AdalnSlice, m![ModRows], Pair<m![1], m![Time % 96]>>;
pub(crate) type AdalnPanel = Dm<ModCluster, AdalnSlice, m![LocalMod % 168, Time % 96]>;
pub(crate) type ModulationPart =
    Dm<ModCluster, m![LocalMod % 1344 / 168, 32], m![ModRows, LocalMod % 168]>;

/// A row tile with its feature parts innermost, as a row's statistics reduce.
pub(crate) type Rows = Dm<TileCluster, m![GroupTile % 8, Width / 168], m![Row, Width % 168]>;
/// A row tile with its row groups innermost, as a projection leaves it.
pub(crate) type Parts = Dm<TileCluster, m![Width / 168, GroupTile % 8], m![Row, Width % 168]>;
pub(crate) type ParamCopies = Dm<EachCluster, m![8, Width / 168], m![Width % 168]>;
pub(crate) type RowsParam = Dm<TileCluster, m![GroupTile % 8, Width / 168], m![Width % 168]>;
pub(crate) type RowsMean = Dm<TileCluster, m![GroupTile % 8, Width / 168], m![Row], f32>;
pub(crate) type RowsRoot = Vrf<TileCluster, m![GroupTile % 8, Width / 168], m![Row]>;
pub(crate) type KeepTile = Dm<TileCluster, m![GroupTile % 8, 32], m![Row, Ones]>;
pub(crate) type KeepCopies = Vrf<TileCluster, m![GroupTile % 8, 32], m![Row, Ones]>;
pub(crate) type KeepRegister = Vrf<TileCluster, m![GroupTile % 8, Width / 168], m![Row, 1 # 8]>;
pub(crate) type ParamRegister = Vrf<TileCluster, m![GroupTile % 8, Width / 168], m![Width % 168]>;
pub(crate) type PartsParam = Dm<TileCluster, m![Width / 168, GroupTile % 8], m![Width % 168]>;
pub(crate) type PartsParamRegister =
    Vrf<TileCluster, m![Width / 168, GroupTile % 8], m![Width % 168]>;

/// One half of every group's rows in `Parts`, where a projection writes.
pub(crate) type PartsHalf = m![Row / 8 = 1 #{!} 2, Row % 8, Width % 168];
/// The turns of `rows * gate + base`: every seven packets, as each waits for the vector engine,
/// whose 32-line register cache holds the gate's 21 lines and a run beside them.
pub(crate) type GateRuns = Interleave<m![Row, Width % 168 / 56], m![Width % 56 / 8]>;

/// Row groups of a block, eight rows each.
pub(crate) type BlockGroups = m![GroupBlock % 4, Row / 8];
pub(crate) type QkvSlice = m![JointLanes / 672, Width / 168];
pub(crate) type QkvRowsCopies =
    Dm<BlockCluster, m![8, Width / 168], m![GroupBlock % 4, Row, Width % 168]>;
pub(crate) type QkvRows = Dm<BlockCluster, QkvSlice, m![GroupBlock % 4, Row, Width % 168]>;
pub(crate) type QkvRegister =
    RowRegister<Chip, BlockCluster, QkvSlice, m![Row % 8], BlockGroups, Width, Broadcast<168>>;
pub(crate) type QkvPanelCopies = Dm<EachCluster, QkvSlice, m![JointLanes % 672, Width % 168]>;
pub(crate) type QkvPanel = Dm<BlockCluster, QkvSlice, m![JointLanes % 672, Width % 168]>;
/// A block's queries, keys and values, eight rows a slice: 32 parts of one whole head and 40
/// features of the split value heads.
pub(crate) type Lanes =
    Dm<BlockCluster, m![JointLanes / 168, { BlockGroups }], m![Row % 8, JointLanes % 168]>;
pub(crate) type PartSlice = m![QueryKey, HeadPad, { BlockGroups }];
pub(crate) type StripSlice = m![HeadPad, GroupTile % 8, Row / 8];
pub(crate) type ValueTile = Dm<
    m![ValueHalf],
    m![GroupTile, Row / 8, ValueLanes / 128],
    m![ValueLanes % 128 / 8, Row % 8, ValueLanes % 8],
>;

/// Whole heads of a row tile over all slices.
pub(crate) type Strip = Dm<TileCluster, StripSlice, m![Row % 8, Head]>;
pub(crate) type HeadGainCopies = Dm<EachCluster, m![QueryKey, 128], m![Head]>;
pub(crate) type HeadGain = Dm<BlockCluster, PartSlice, m![Head]>;
/// A block's lanes in turned squares of eight rows by eight features.
pub(crate) type TurnedLanes = Dm<BlockCluster, PartSlice, m![Kept / 8, Row % 8, Kept % 8]>;
/// A block's whole heads, eight rows a slice.
pub(crate) type PartHeads = Dm<BlockCluster, PartSlice, m![Row % 8, Head]>;
/// The slices of a block's queries, or of its keys.
pub(crate) type HeadsOf = m![QueryKey = 1 # 2, HeadPad, { BlockGroups }];
pub(crate) type HeadMean = Dm<BlockCluster, PartSlice, m![Row % 8], f32>;
pub(crate) type HeadRoot = Vrf<BlockCluster, PartSlice, m![Row % 8]>;
pub(crate) type HeadGainRegister = Vrf<BlockCluster, PartSlice, m![Head]>;
pub(crate) type HalfHead = m![Row % 8, Head / 64 = 1 # 2, Head % 64];
pub(crate) type HalfHeadMut = m![Row % 8, Head / 64 = 1 #{!} 2, Head % 64];
pub(crate) type HalfHeads = Dm<BlockCluster, PartSlice, m![Row % 8, Head % 64]>;
pub(crate) type AngleCopies = Dm<BlockCluster, m![32, { BlockGroups }], m![Row % 8, Head % 64]>;
pub(crate) type Angles = Dm<BlockCluster, PartSlice, m![Row % 8, Head % 64]>;
pub(crate) type AngleRegister = Vrf<BlockCluster, PartSlice, m![Row % 8, Head % 64]>;
/// The queries, keys and values of the joined rows.
pub(crate) type HeadStore = (Heads<JoinedGroups>, Heads<KeyGroups>, ValueHeads);
/// Eight row groups of a cluster's value `Lanes`, in turned squares.
pub(crate) type ValueBlock<Lanes> = m![
    ValueHalf,
    KeyGroups / 8 = 1 #{!} 340,
    KeyGroups % 8,
    Row / 8,
    { Lanes },
    Row % 8,
    ValueLanes % 8
];
/// The slices that hold a cluster's first five value heads, and its two after them.
pub(crate) type SplitSlice = m![ValueHalf, SplitLanes / 40, { BlockGroups }];
pub(crate) type PairSlice = m![ValueHalf, ValuePair, 1 # 8, { BlockGroups }];
/// Where those heads lie among a cluster's value lanes.
pub(crate) type SplitHeads = m![ValueLanes / 8 = 80 #{!} 128];
pub(crate) type PairHeads = m![ValueLanes / 8 = 32 #{!} 128];

/// What a block's norm and rotation read from registers, filled while a projection holds them up.
pub(crate) struct Turns {
    pub(crate) cos: AngleRegister,
    pub(crate) sin: AngleRegister,
    pub(crate) gain: HeadGainRegister,
}

/// A block under projection, and the one before it with what its rotation takes.
pub(crate) struct Step {
    pub(crate) register: QkvRegister,
    pub(crate) projected: Lanes,
    pub(crate) heads: PartHeads,
    pub(crate) turns: Turns,
}

/// Row groups of eight in one half of every group's 16 rows.
pub(crate) type HalfGroups = m![GroupTile % 8];
pub(crate) type OutSlice = m![Width / 672, Source, LocalAttended / 224];
pub(crate) type OutRowsCopies = Dm<TileCluster, m![8, Source, LocalAttended / 224], OutElements>;
pub(crate) type OutElements = m![
    GroupTile % 8,
    LocalAttended % 224 / 32,
    Row,
    LocalAttended % 32
];
pub(crate) type OutRows = Dm<TileCluster, OutSlice, OutElements>;
pub(crate) type OutHalf = m![
    GroupTile % 8,
    LocalAttended % 224 / 32,
    Row / 8 = 1 # 2,
    Row % 8,
    LocalAttended % 32
];
pub(crate) type OutRegister = RowRegister<
    Chip,
    TileCluster,
    OutSlice,
    m![Row % 8],
    HalfGroups,
    LocalAttended,
    Broadcast<224>,
>;
pub(crate) type OutPanelCopies = Dm<EachCluster, OutSlice, m![Width % 672, LocalAttended % 224]>;
pub(crate) type OutPanel = Dm<TileCluster, OutSlice, m![Width % 672, LocalAttended % 224]>;

pub(crate) type UpSlice = m![InterHalf % 3584 / 448, Width / 168];
/// The clusters project the same row band into a half of the pass's features each, so a pass
/// loads every weight once.
pub(crate) type UpRowsCopies = Dm<EachCluster, m![8, Width / 168], m![Band, Row, Width % 168]>;
pub(crate) type UpRows = Dm<m![InterHalf / 3584], UpSlice, m![Band, Row, Width % 168]>;
pub(crate) type UpHalf = m![Band, Row / 8 = 1 # 2, Row % 8, Width % 168];
pub(crate) type UpRegister =
    RowRegister<Chip, m![InterHalf / 3584], UpSlice, m![Row % 8], m![Band], Width, Broadcast<168>>;
pub(crate) type UpPanel = Dm<m![InterHalf / 3584], UpSlice, m![InterHalf % 448, Width % 168]>;
pub(crate) type InterSlice = m![InterHalf % 3584 / 112, Band];
pub(crate) type InterRows = Dm<m![InterHalf / 3584], InterSlice, m![Row, InterHalf % 112]>;
pub(crate) type InterHalfRows = Dm<m![InterHalf / 3584], InterSlice, m![Row % 8, InterHalf % 112]>;
/// One half of every group's rows in `InterRows`, to read and to write.
pub(crate) type InterHalfRow = m![Row / 8 = 1 # 2, Row % 8, InterHalf % 112];
pub(crate) type InterHalfMut = m![Row / 8 = 1 #{!} 2, Row % 8, InterHalf % 112];
pub(crate) type InterRegister = Vrf<m![InterHalf / 3584], InterSlice, m![Row % 8, InterHalf % 112]>;

pub(crate) type DownSlice = m![Width / 672, InterHalf / 224];
pub(crate) type DownRowsCopies = Dm<
    TileCluster,
    m![8, InterHalf / 224],
    m![GroupTile % 8, InterHalf % 224 / 112, Row, InterHalf % 112],
>;
pub(crate) type DownRows =
    Dm<TileCluster, DownSlice, m![GroupTile % 8, InterHalf % 224 / 112, Row, InterHalf % 112]>;
pub(crate) type DownHalf = m![
    GroupTile % 8,
    InterHalf % 224 / 112,
    Row / 8 = 1 # 2,
    Row % 8,
    InterHalf % 112
];
pub(crate) type DownRegister =
    RowRegister<Chip, TileCluster, DownSlice, m![Row % 8], HalfGroups, InterHalf, Broadcast<224>>;
pub(crate) type DownPanelCopies = Dm<EachCluster, DownSlice, m![Width % 672, InterHalf % 224]>;
pub(crate) type DownPanel = Dm<TileCluster, DownSlice, m![Width % 672, InterHalf % 224]>;

pub(crate) type QuerySlices = Pair<m![QueryGroup], m![QueryShare]>;
pub(crate) type QueryRows = Dm<HeadCluster, QuerySlices, m![QueryRow, Head]>;
pub(crate) type KeySlices = Pair<m![QueryGroup], m![KeyShare]>;
pub(crate) type KeyRows = Dm<HeadCluster, KeySlices, m![KeyBlock, Head]>;
pub(crate) type KeyRegister = Trf<
    HeadCluster,
    KeySlices,
    m![KeyBlock % 8],
    m![KeyBlock / 16, Head / 16, KeyBlock % 16 / 8, Head % 16],
>;
pub(crate) type ValueSquares =
    Dm<HeadCluster, KeySlices, m![KeyBlock / 8, Head / 8, KeyBlock % 8, Head % 8]>;
pub(crate) type Values = Dm<HeadCluster, KeySlices, m![Channel, KeyBlock]>;
pub(crate) type HeadPlace = m![Channel = 128 #{!} Channel, KeyBlock];
pub(crate) type HeadValues =
    Pair<Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Bottom }>, Symbol<KeyBlock>>;
pub(crate) type PaddedValues = Dm<HeadCluster, KeySlices, HeadValues>;
pub(crate) type OnesValues =
    Pair<Padding<Symbol<Ones>, Symbol<Channel>, { PaddingKind::Bottom }>, Symbol<KeyBlock>>;
pub(crate) type ValueRegister =
    Trf<HeadCluster, KeySlices, m![Channel % 8], m![KeyBlock / 16, Channel / 8, KeyBlock % 16]>;
pub(crate) type Scores = Dm<HeadCluster, KeySlices, m![QueryShare, QueryRow, KeyBlock], f32>;
pub(crate) type Weights = Dm<HeadCluster, KeySlices, m![QueryShare, QueryRow, KeyBlock]>;
/// A value a query row, in the slices that own the rows.
pub(crate) type Peaks = Dm<HeadCluster, QuerySlices, m![QueryRow], f32>;
pub(crate) type PeakRegister = Vrf<HeadCluster, QuerySlices, m![QueryRow]>;
/// A value a query row, a copy in every key slice.
pub(crate) type PeakCopies =
    Vrf<HeadCluster, Pair<m![QueryGroup], m![32]>, m![QueryShare, QueryRow]>;
pub(crate) type PeakSpread = Vrf<HeadCluster, KeySlices, m![QueryShare, QueryRow]>;
/// The turns between the sums and what a span adds: a run of rows, which the engine's register cache
/// holds beside their decay.
pub(crate) type SumRuns = Interleave<m![Channel / 8], m![QueryRow]>;
pub(crate) type Sums = Dm<HeadCluster, QuerySlices, m![QueryRow, Channel], f32>;
pub(crate) type MassRegister = Vrf<HeadCluster, QuerySlices, m![QueryRow, 1 # 8]>;
/// A row's softmax mass and its weighted values, among the channels of its sums.
pub(crate) type MassPlace = m![QueryRow, [1 # 8] # Channel];
pub(crate) type MeanPlace =
    Pair<Symbol<QueryRow>, Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Top }>>;
pub(crate) type Means = Dm<HeadCluster, QuerySlices, m![QueryRow, Head]>;
/// The slices of a tile's rows, by head slot and row group.
pub(crate) type TileSlice<Slots> =
    m![HeadSlot % ({ Symbol<Slots> }), JoinedGroups % ({ Symbol<TileGroups<Slots>> })];

/// A query tile, and a key span and its values in every copy of it, as they land by head slot.
pub(crate) type TileHeads<Slots> = Dm<
    HeadCluster,
    m![HeadPad % ({ Symbol<Slots> }), JoinedGroups % ({ Symbol<TileGroups<Slots>> })],
    m![Row, Head],
>;
pub(crate) type SpanHeads<Slots, Copies> = Dm<
    HeadCluster,
    m![HeadPad % ({ Symbol<Slots> }), { Copies }, KeyGroups % 160 / 5],
    m![KeyGroups % 5, Row, Head],
>;
pub(crate) type SpanValues<Slots, Copies> = Dm<
    m![ValueHalf],
    m![ValueLanes / 128 % ({ Symbol<Slots> }), { Copies }, KeyGroups % 160 / 5],
    m![
        KeyGroups % 5,
        Row / 8,
        ValueLanes % 128 / 8,
        Row % 8,
        ValueLanes % 8
    ],
>;
pub(crate) type ValueSquare<Slots> = m![
    ValueLanes / 128 % ({ Symbol<Slots> }),
    ValueLanes % 128 / 8,
    Row % 8,
    ValueLanes % 8
];
pub(crate) type VisibleSpan = m![KeySpans = 1 # KeySpans, KeyShare, Ones, KeyBlock];
/// The channels behind a value head's, one a visible key.
pub(crate) type OnesPlace = m![Channel = 8 #{!} Channel, KeyBlock];
/// The attended heads of a tile's slots, as a store takes them.
pub(crate) type AttendedHeads<Slots> =
    m![HeadSlot % ({ Symbol<Slots> }), { HeadCluster }, Head / 32, Row, Head % 32];

/// A scored key span, and what the next one starts from.
pub(crate) struct Scored {
    pub(crate) scores: Scores,
    pub(crate) values: ValueRegister,
    /// The row maximum before this span, in registers, and with it.
    pub(crate) previous: PeakRegister,
    pub(crate) peak: Peaks,
    /// The value sums before this span.
    pub(crate) sums: Sums,
    /// The register of the next span's keys.
    pub(crate) key: KeyRegister,
}

/// Where block `at - 2` of the window of row tile `tile` lies among the joined rows. The two before
/// its first are the last of the window before; before the first window they are blocks this pass
/// has yet to write.
pub(crate) fn window_block((row_tiles, tile): (usize, usize), at: usize) -> usize {
    const { assert!(ChipAxis::SIZE == 4) };
    let peer = if at < 2 { 3 } else { at / 2 - 1 };
    let into = 2 * (peer * row_tiles + tile) + at % 2;
    if at < 2 { into - 2 } else { into }
}

/// Key spans that hold `rows` keys: an odd number, and at least the three a tile's steps take.
pub(crate) fn key_spans(rows: usize) -> usize {
    (rows.div_ceil(KeySpan::SIZE) / 2).max(1) * 2 + 1
}
