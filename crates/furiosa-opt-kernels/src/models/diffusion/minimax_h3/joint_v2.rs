//! Four-chip joint block with exact online-softmax attention, over the primitives of
//! [`algebra`](crate::ops::algebra).
//!
//! - Hidden rows lie in HBM as groups of 16 rows by parts of 168 features, so a slice's run of a
//!   tile is 21 whole 256-byte bursts. `local_rows` is a multiple of 256.
//! - The clusters split a tile's rows and share every weight. A register of 64 rows meets each
//!   weight, and the slices of 32 input parts sum their partials.
//! - Queries, keys and values are compact over the live rows of all chips; hidden and attended
//!   rows keep each chip's capacity.
//! - A chip's rows are text, audio, then video, each a whole number of 16-row groups, and every
//!   group takes the modulation of its modality. A padding row is cleared before the projection of
//!   its heads, so its key scores zero and its value adds nothing.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::packing::{AUDIO_ROWS, DEFAULT_MAX_TEXT, PARTS};
use crate::Module;
use crate::ops::{
    algebra::{Across, Contramap, Dot, Fold, Map, Monoid, Turns, ZipWith, at, at_mut, main, sub},
    index::packed::Timestep,
    linear::contract::rows::{ProjectRows, RowRegister},
    method::{Direct, Main, Pdma, Sub, Switch, Tdma},
    pointwise::{Zero, activation::Silu},
    transfer::{AllGather, AllToAll, InnerTile, TileWindow},
    vector::silu,
};
use crate::tensor::{
    map::ConstMapping,
    mapping::name_copies,
    memory::{self, Memory},
};

pub mod host;

use mapping::*;
pub use mapping::{
    Chip, EmbeddedTime as EmbeddedTimeHbm, Hidden as HiddenHbm, Packed as PackedHbm, PackedCap,
    TimeFeatures, TimeStep, TimeTable as TimeHbm, Width,
};

const EPSILON: f32 = 1e-5;
/// `1 / sqrt(Head)`.
const SCALE: f32 = core::f32::consts::FRAC_1_SQRT_2 / 8.0;
const _: () = assert!(Head::SIZE == 128);
const NEG_LARGE: f32 = -1.0e30;
/// The time step, and the modulation table, of each modality.
const VIDEO: (usize, usize) = (0, 0);
const TEXT: (usize, usize) = (0, 1);
const AUDIO: (usize, usize) = (1, 2);
/// Row groups of audio on every chip, and the most of text.
const AUDIO_GROUPS: usize = AUDIO_ROWS / Row::SIZE;
const MAX_TEXT_GROUPS: usize = DEFAULT_MAX_TEXT / (PARTS * Row::SIZE);

/// Bytes of a chip's hidden rows.
pub const HIDDEN_BYTES: usize = LocalCap::SIZE * Width::SIZE * size_of::<bf16>();

/// The axes of the block, and its tensors by what they hold. `Copies` hold the same values in every
/// slice of a broadcast factor, before the slices are named; a `Register` is what a pass reads.
pub mod mapping {
    use furiosa_opt_std::prelude::*;

    use crate::ops::linear::contract::rows::RowRegister;

    axes![
        ChipAxis = 4,
        Source = 4,
        LocalCap = 10240,
        LocalGroups = 640,
        PackedCap = 10496,
        JoinedCap = 40960,
        JoinedGroups = 2560,
        KeyGroups = 2720,
        RowTile = 256,
        GroupTile = 16,
        GroupBlock = 8,
        GroupRun = 4,
        GroupOne = 1,
        WindowGroups = 64,
        Row = 16,
        Width = 5376,
        Time = 3072,
        TimeStep = 2,
        TimeFeatures = 2688,
        ModRows = 8,
        ModChunks = 6,
        LocalMod = 24192,
        FullMod = 96768,
        Modality = 3,
        SpanTile = 4,
        HeadPad = 16,
        HeadSlot = 8,
        JointLanes = 5376,
        QueryKey = 2,
        Kept = 168,
        ValueHalf = 2,
        ValueLanes = 1024,
        ValuePair = 2,
        SplitLanes = 640,
        ClusterHeads = 7,
        Head = 128,
        Channel = 136,
        Ones = 8,
        LocalAttended = 1792,
        Band = 8,
        InterHalf = 7168,
        QueryTile = 4096,
        QueryTail = 1024,
        HeadOne = 1,
        HeadQuad = 4,
        QueryGroup = 8,
        QueryShare = 32,
        QueryRow = 16,
        KeySpans = 17,
        KeySpan = 2560,
        KeyShare = 32,
        KeyBlock = 80,
    ];

    pub type Chip = m![ChipAxis];
    pub(super) type Hbm<E> = HbmTensor<bf16, Chip, E>;
    pub(super) type Dm<C, S, E, D = bf16> = DmTensor<D, Chip, C, S, E>;
    pub(super) type Vrf<C, S, E> = VrfTensor<f32, Chip, C, S, E>;
    pub(super) type Trf<C, S, L, E> = TrfTensor<bf16, Chip, C, S, L, E>;

    pub(super) type EachCluster = m![2];
    pub(super) type ModCluster = m![LocalMod % 2688 / 1344];
    pub(super) type HeadCluster = m![HeadPad / 8];
    /// The half of a tile's, or a block's, row groups a cluster owns.
    pub(super) type TileCluster = m![GroupTile / 8];
    pub(super) type BlockCluster = m![GroupBlock / 4];

    pub type RowCount = HbmTensor<i32, Chip, m![1]>;
    /// `Groups` of 16 rows by 32 parts of the features.
    pub(super) type RowGroups<Groups> = Hbm<m![Groups, Width / 168, Row, Width % 168]>;
    pub type Hidden = RowGroups<LocalGroups>;
    /// One row tile of every chip, in the chips' order.
    pub(super) type WindowRows = RowGroups<WindowGroups>;
    /// Row tiles 0 and 1 of every chip.
    pub(super) type Windows = (WindowRows, WindowRows);
    /// One row tile of every chip.
    pub(super) type Window = Hbm<m![ChipAxis, GroupTile, Width / 168, Row, Width % 168]>;
    /// Four copies of the video's time features, then four of the audio's, with a one in column
    /// 2688, where the modulation weights hold their bias.
    pub type TimeTable = Hbm<m![ModRows, Time]>;
    /// The embedded video and audio timesteps, before their activation.
    pub type EmbeddedTime = HbmTensor<f32, Chip, m![TimeStep, TimeFeatures]>;
    /// Hidden rows a row at a time, as the stages around the blocks hold them.
    pub type Packed = Hbm<m![PackedCap, Width]>;
    /// One for a row that holds a token and zero for a padding row, in every lane.
    pub type Keep = Hbm<m![LocalGroups, Row, Ones]>;
    pub type Rotation = Hbm<m![JoinedGroups, Row, Head % 64]>;
    /// One per visible key and zero per padding key, for every query's softmax mass.
    pub type Visible = Hbm<m![KeySpans, KeyShare, Ones, KeyBlock]>;
    pub(super) type LocalModulation = Hbm<m![ModRows, LocalMod]>;
    pub(super) type FullModulation = Hbm<m![ModRows, FullMod]>;
    /// The modulation chunks of every row group of the leading row tiles, and of one all-video tile.
    pub(super) type ModulationTiles = Hbm<m![SpanTile, ModChunks, GroupTile, Width]>;
    /// Those tiles and the first all-video one, which stands for every later tile.
    pub(super) type Modulation = (ModulationTiles, usize);
    /// Heads 7 and 15 are padding: cluster `c` attends head `8 * c + s` in its slot `s`.
    pub(super) type Heads<Groups> = Hbm<m![HeadPad, Groups, Row, Head]>;
    /// Rows of a cluster's eight value slots in turned squares of eight rows by eight features.
    pub(super) type ValueHeads = Hbm<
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
    pub(super) type JoinedHeads = Hbm<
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
    pub(super) type AttendedTile = m![GroupTile, LocalAttended / 32, Row, LocalAttended % 32];
    pub(super) type OwnedTile = Hbm<m![Source, { AttendedTile }]>;
    /// One row tile of this chip from every source chip.
    pub(super) type ExchangedTile = HbmTensor<bf16, m![Source], m![ChipAxis, { AttendedTile }]>;
    pub(super) type GatheredTile = Hbm<m![Source, { AttendedTile }]>;
    pub(super) type Intermediate = Hbm<m![LocalGroups, InterHalf / 112, Row, InterHalf % 112]>;

    pub type AdalnLayout = m![
        LocalMod / 2688,
        { ModCluster },
        LocalMod % 1344 / 168,
        Time / 96,
        LocalMod % 168,
        Time % 96
    ];
    pub type AdalnWeight = Hbm<AdalnLayout>;
    pub type NormLayout = m![Width];
    pub type NormWeight = Hbm<NormLayout>;
    /// The gains of the queries' and of the keys' norm.
    pub type HeadNormLayout = m![QueryKey, Head];
    pub type HeadNormWeight = Hbm<HeadNormLayout>;
    pub type QkvLayout = m![JointLanes / 672, Width / 168, JointLanes % 672, Width % 168];
    pub type QkvWeight = Hbm<QkvLayout>;
    pub type OutLayout = m![
        Width / 672,
        Source,
        LocalAttended / 224,
        Width % 672,
        LocalAttended % 224
    ];
    pub type OutWeight = Hbm<OutLayout>;
    pub type UpLayout = m![InterHalf / 448, Width / 168, InterHalf % 448, Width % 168];
    pub type UpWeight = Hbm<UpLayout>;
    pub type DownLayout = m![Width / 672, InterHalf / 224, Width % 672, InterHalf % 224];
    pub type DownWeight = Hbm<DownLayout>;

    pub(super) type AdalnSlice = m![LocalMod % 1344 / 168, Time / 96];
    pub(super) type TimeParts = Dm<EachCluster, m![8, Time / 96], m![ModRows, Time % 96]>;
    pub(super) type TimeRegister =
        Trf<ModCluster, AdalnSlice, m![ModRows], Pair<m![1], m![Time % 96]>>;
    pub(super) type AdalnPanel = Dm<ModCluster, AdalnSlice, m![LocalMod % 168, Time % 96]>;
    pub(super) type ModulationPart =
        Dm<ModCluster, m![LocalMod % 1344 / 168, 32], m![ModRows, LocalMod % 168]>;

    /// A row tile with its feature parts innermost, as a row's statistics reduce.
    pub(super) type Rows = Dm<TileCluster, m![GroupTile % 8, Width / 168], m![Row, Width % 168]>;
    /// A row tile with its row groups innermost, as a projection leaves it.
    pub(super) type Parts = Dm<TileCluster, m![Width / 168, GroupTile % 8], m![Row, Width % 168]>;
    pub(super) type ParamCopies = Dm<EachCluster, m![8, Width / 168], m![Width % 168]>;
    pub(super) type RowsParam = Dm<TileCluster, m![GroupTile % 8, Width / 168], m![Width % 168]>;
    pub(super) type RowsMean = Dm<TileCluster, m![GroupTile % 8, Width / 168], m![Row], f32>;
    pub(super) type KeepTile = Dm<TileCluster, m![GroupTile % 8, 32], m![Row, Ones]>;
    pub(super) type KeepRegister = Vrf<TileCluster, m![GroupTile % 8, Width / 168], m![Row, 1 # 8]>;
    pub(super) type ParamRegister =
        Vrf<TileCluster, m![GroupTile % 8, Width / 168], m![Width % 168]>;
    pub(super) type PartsParam = Dm<TileCluster, m![Width / 168, GroupTile % 8], m![Width % 168]>;
    pub(super) type PartsParamRegister =
        Vrf<TileCluster, m![Width / 168, GroupTile % 8], m![Width % 168]>;

    /// Row groups of a block, eight rows each.
    pub(super) type BlockGroups = m![GroupBlock % 4, Row / 8];
    pub(super) type QkvSlice = m![JointLanes / 672, Width / 168];
    pub(super) type QkvRowsCopies =
        Dm<BlockCluster, m![8, Width / 168], m![GroupBlock % 4, Row, Width % 168]>;
    pub(super) type QkvRows = Dm<BlockCluster, QkvSlice, m![GroupBlock % 4, Row, Width % 168]>;
    pub(super) type QkvRegister =
        RowRegister<Chip, BlockCluster, QkvSlice, m![Row % 8], BlockGroups, Width, Broadcast<168>>;
    pub(super) type QkvPanelCopies = Dm<EachCluster, QkvSlice, m![JointLanes % 672, Width % 168]>;
    pub(super) type QkvPanel = Dm<BlockCluster, QkvSlice, m![JointLanes % 672, Width % 168]>;
    /// A block's queries, keys and values, eight rows a slice: 32 parts of one whole head and 40
    /// features of the split value heads.
    pub(super) type Lanes =
        Dm<BlockCluster, m![JointLanes / 168, { BlockGroups }], m![Row % 8, JointLanes % 168]>;
    pub(super) type PartSlice = m![QueryKey, HeadPad, { BlockGroups }];
    pub(super) type StripSlice = m![HeadPad, GroupTile % 8, Row / 8];
    pub(super) type ValueTile = Dm<
        m![ValueHalf],
        m![GroupTile, Row / 8, ValueLanes / 128],
        m![ValueLanes % 128 / 8, Row % 8, ValueLanes % 8],
    >;
    /// Whole heads of a row tile over all slices.
    pub(super) type Strip = Dm<TileCluster, StripSlice, m![Row % 8, Head]>;
    pub(super) type HeadGainCopies = Dm<EachCluster, m![QueryKey, 128], m![Head]>;
    pub(super) type HeadGain = Dm<BlockCluster, PartSlice, m![Head]>;
    /// A block's lanes in turned squares of eight rows by eight features.
    pub(super) type TurnedLanes = Dm<BlockCluster, PartSlice, m![Kept / 8, Row % 8, Kept % 8]>;
    /// A block's whole heads, eight rows a slice.
    pub(super) type PartHeads = Dm<BlockCluster, PartSlice, m![Row % 8, Head]>;
    pub(super) type HeadMean = Dm<BlockCluster, PartSlice, m![Row % 8], f32>;
    pub(super) type HeadGainRegister = Vrf<BlockCluster, PartSlice, m![Head]>;
    pub(super) type HalfHead = m![Row % 8, Head / 64 = 1 # 2, Head % 64];
    pub(super) type HalfHeads = Dm<BlockCluster, PartSlice, m![Row % 8, Head % 64]>;
    pub(super) type AngleCopies = Dm<BlockCluster, m![32, { BlockGroups }], m![Row % 8, Head % 64]>;
    pub(super) type Angles = Dm<BlockCluster, PartSlice, m![Row % 8, Head % 64]>;
    pub(super) type AngleRegister = Vrf<BlockCluster, PartSlice, m![Row % 8, Head % 64]>;

    /// Row groups of eight in one half of every group's 16 rows.
    pub(super) type HalfGroups = m![GroupTile % 8];
    pub(super) type OutSlice = m![Width / 672, Source, LocalAttended / 224];
    pub(super) type OutRowsCopies =
        Dm<TileCluster, m![8, Source, LocalAttended / 224], OutElements>;
    pub(super) type OutElements = m![
        GroupTile % 8,
        LocalAttended % 224 / 32,
        Row,
        LocalAttended % 32
    ];
    pub(super) type OutRows = Dm<TileCluster, OutSlice, OutElements>;
    pub(super) type OutRegister = RowRegister<
        Chip,
        TileCluster,
        OutSlice,
        m![Row % 8],
        HalfGroups,
        LocalAttended,
        Broadcast<224>,
    >;
    pub(super) type OutPanelCopies =
        Dm<EachCluster, OutSlice, m![Width % 672, LocalAttended % 224]>;
    pub(super) type OutPanel = Dm<TileCluster, OutSlice, m![Width % 672, LocalAttended % 224]>;

    pub(super) type UpSlice = m![InterHalf % 3584 / 448, Width / 168];
    /// The clusters project the same row band into a half of the pass's features each, so a pass
    /// loads every weight once.
    pub(super) type UpRowsCopies = Dm<EachCluster, m![8, Width / 168], m![Band, Row, Width % 168]>;
    pub(super) type UpRows = Dm<m![InterHalf / 3584], UpSlice, m![Band, Row, Width % 168]>;
    pub(super) type UpRegister = RowRegister<
        Chip,
        m![InterHalf / 3584],
        UpSlice,
        m![Row % 8],
        m![Band],
        Width,
        Broadcast<168>,
    >;
    pub(super) type UpPanel = Dm<m![InterHalf / 3584], UpSlice, m![InterHalf % 448, Width % 168]>;
    pub(super) type InterSlice = m![InterHalf % 3584 / 112, Band];
    pub(super) type InterRows = Dm<m![InterHalf / 3584], InterSlice, m![Row, InterHalf % 112]>;
    pub(super) type InterHalfRows =
        Dm<m![InterHalf / 3584], InterSlice, m![Row % 8, InterHalf % 112]>;
    pub(super) type InterRegister =
        Vrf<m![InterHalf / 3584], InterSlice, m![Row % 8, InterHalf % 112]>;

    pub(super) type DownSlice = m![Width / 672, InterHalf / 224];
    pub(super) type DownRowsCopies = Dm<
        TileCluster,
        m![8, InterHalf / 224],
        m![GroupTile % 8, InterHalf % 224 / 112, Row, InterHalf % 112],
    >;
    pub(super) type DownRows =
        Dm<TileCluster, DownSlice, m![GroupTile % 8, InterHalf % 224 / 112, Row, InterHalf % 112]>;
    pub(super) type DownRegister = RowRegister<
        Chip,
        TileCluster,
        DownSlice,
        m![Row % 8],
        HalfGroups,
        InterHalf,
        Broadcast<224>,
    >;
    pub(super) type DownPanelCopies = Dm<EachCluster, DownSlice, m![Width % 672, InterHalf % 224]>;
    pub(super) type DownPanel = Dm<TileCluster, DownSlice, m![Width % 672, InterHalf % 224]>;

    pub(super) type QuerySlices = Pair<m![QueryGroup], m![QueryShare]>;
    pub(super) type QueryRows = Dm<HeadCluster, QuerySlices, m![QueryRow, Head]>;
    pub(super) type KeySlices = Pair<m![QueryGroup], m![KeyShare]>;
    pub(super) type KeyRows = Dm<HeadCluster, KeySlices, m![KeyBlock, Head]>;
    pub(super) type KeyRegister = Trf<
        HeadCluster,
        KeySlices,
        m![KeyBlock % 8],
        m![KeyBlock / 16, Head / 16, KeyBlock % 16 / 8, Head % 16],
    >;
    pub(super) type ValueSquares =
        Dm<HeadCluster, KeySlices, m![KeyBlock / 8, Head / 8, KeyBlock % 8, Head % 8]>;
    pub(super) type Values = Dm<HeadCluster, KeySlices, m![Channel, KeyBlock]>;
    pub(super) type PaddedValues = Dm<
        HeadCluster,
        KeySlices,
        Pair<Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Bottom }>, Symbol<KeyBlock>>,
    >;
    pub(super) type ValueRegister =
        Trf<HeadCluster, KeySlices, m![Channel % 8], m![KeyBlock / 16, Channel / 8, KeyBlock % 16]>;
    pub(super) type Scores = Dm<HeadCluster, KeySlices, m![QueryShare, QueryRow, KeyBlock], f32>;
    pub(super) type Weights = Dm<HeadCluster, KeySlices, m![QueryShare, QueryRow, KeyBlock]>;
    /// A value a query row, in the slices that own the rows.
    pub(super) type Peaks = Dm<HeadCluster, QuerySlices, m![QueryRow], f32>;
    pub(super) type PeakRegister = Vrf<HeadCluster, QuerySlices, m![QueryRow]>;
    /// A value a query row, a copy in every key slice.
    pub(super) type PeakCopies =
        Vrf<HeadCluster, Pair<m![QueryGroup], m![32]>, m![QueryShare, QueryRow]>;
    pub(super) type Sums = Dm<HeadCluster, QuerySlices, m![QueryRow, Channel], f32>;
    pub(super) type MassRegister = Vrf<HeadCluster, QuerySlices, m![QueryRow, 1 # 8]>;
    pub(super) type Means = Dm<HeadCluster, QuerySlices, m![QueryRow, Head]>;
}

/// One four-chip joint block.
#[device(chip = 4)]
pub fn h3_v2_prod(
    device: &mut Device,
    weights: &BlockWeights,
    request: &Request,
    input: &Hidden,
    time: &TimeTable,
) -> Hidden {
    block_body(device, weights, request, input, time)
}

/// What one request fixes for all its blocks and steps.
#[derive(DeviceSend)]
pub struct Request {
    pub cos: Rotation,
    pub sin: Rotation,
    pub visible: Visible,
    pub keep: Keep,
    /// Time features of no timestep, with the column that carries the bias.
    pub time: TimeTable,
    /// Row groups of text that lead every chip's rows; the audio's follow.
    pub text_groups: RowCount,
    pub local_rows: RowCount,
    pub joined_rows: RowCount,
}

/// Weights of one four-chip joint block in the layouts its projections read, held in memory `X`.
#[derive(DeviceSend)]
pub struct BlockWeights<X: Memory = memory::Hbm> {
    pub adaln: X::Tensor<bf16, Chip, AdalnLayout>,
    pub norm1: X::Tensor<bf16, Chip, NormLayout>,
    pub qkv_proj: X::Tensor<bf16, Chip, QkvLayout>,
    pub qk_norm: X::Tensor<bf16, Chip, HeadNormLayout>,
    pub out_proj: X::Tensor<bf16, Chip, OutLayout>,
    pub norm2: X::Tensor<bf16, Chip, NormLayout>,
    pub gate_proj: [X::Tensor<bf16, Chip, UpLayout>; 2],
    pub up_proj: [X::Tensor<bf16, Chip, UpLayout>; 2],
    pub down_proj: [X::Tensor<bf16, Chip, DownLayout>; 2],
}

/// Regroups a step's rows for the blocks, and activates its two timesteps.
#[device(chip = 4)]
pub fn h3_v2_enter(
    device: &mut Device,
    request: &Request,
    input: &Packed,
    time: &EmbeddedTime,
) -> (Hidden, TimeTable) {
    let row_tiles = request
        .local_rows
        .extent::<m![LocalCap]>()
        .div_ceil(RowTile::SIZE);
    let time = activate_time(device, &request.time, time);
    let mut hidden = Hidden::new();
    for tile in 0..row_tiles {
        // SAFETY: row tiles are contiguous.
        let rows: Rows = unsafe {
            input
                .view()
                .reshape::<Chip, m![PackedCap / 256, GroupTile, Row, Width]>()
        }
        .tile::<m![PackedCap / 256], 1, m![PackedCap / 256 = 1 # 41, GroupTile, Row, Width]>(tile)
        .to_dm(&mut device.tdma);
        hidden = Contramap::<Hidden, Tdma>::new().forward(device, (hidden, tile, &rows));
    }
    (hidden, time)
}

/// Returns the last block's rows to the layout of the stages around the blocks.
#[device(chip = 4)]
pub fn h3_v2_leave(device: &mut Device, request: &Request, input: &Hidden) -> Packed {
    pack_rows(device, request, input)
}

/// The normed and modulated rows a block attends, in the layout of the stages around the blocks:
/// a step cache compares the first block's between two steps.
#[device(chip = 4)]
pub fn h3_v2_probe(
    device: &mut Device,
    weights: &BlockWeights,
    request: &Request,
    input: &Hidden,
    time: &TimeTable,
) -> Packed {
    let row_tiles = request
        .local_rows
        .extent::<m![LocalCap]>()
        .div_ceil(RowTile::SIZE);
    let text_groups = request.text_groups.extent::<m![LocalGroups]>();
    let mods = modulation(device, weights, time, text_groups);
    let operands = (&weights.norm1, &request.keep, &mods);
    let (normed, _) = norm_input(device, operands, input, row_tiles);
    pack_rows(device, request, &normed)
}

fn pack_rows(device: &mut Device, request: &Request, input: &Hidden) -> Packed {
    let row_tiles = request
        .local_rows
        .extent::<m![LocalCap]>()
        .div_ceil(RowTile::SIZE);
    let mut packed = Packed::new();
    for tile in 0..row_tiles {
        let rows = Contramap::<Rows, Tdma>::new().forward(device, (input, tile));
        // SAFETY: row tiles are contiguous.
        let to = unsafe {
            packed
                .view_mut()
                .reshape::<Chip, m![PackedCap / 256, GroupTile, Row, Width]>()
        }
        .tile::<m![PackedCap / 256], 1, m![PackedCap / 256 = 1 #{!} 41, GroupTile, Row, Width]>(
            tile,
        );
        rows.view().to_hbm_view(&mut device.tdma, to);
    }
    packed
}

fn activate_time(device: &mut Device, bias: &TimeTable, time: &EmbeddedTime) -> TimeTable {
    // SAFETY: the two names count the same rows and features.
    let time = unsafe {
        time.view()
            .reshape::<Chip, m![Timestep, { Symbol<super::embeddings::Time> }]>()
    };
    let active = Silu.forward(device, time);
    let mut rows = TimeTable::new();
    bias.view().to_hbm_view(&mut device.tdma, rows.view_mut());
    #[unroll]
    for row in 0..ModRows::SIZE {
        // SAFETY: as above, 96 features at a time.
        let from = unsafe {
            active
                .view()
                .reshape::<Chip, m![2], m![1 # 256], m![TimeStep, Time / 96 = 28, Time % 96]>()
        }
        .tile::<m![TimeStep], 1, m![TimeStep = 1 # 2, Time / 96 = 28, Time % 96]>(row / 4);
        let to = rows
            .view_mut()
            .tile::<m![ModRows], 1, m![ModRows = 1 #{!} 8, Time]>(row)
            .tile::<m![Time / 96], 28, m![ModRows = 1 #{!} 8, Time / 96 = 28 #{!} 32, Time % 96]>(
                0,
            );
        from.to_hbm_view(&mut device.tdma, to);
    }
    rows
}

/// Executes one 4-chip joint block over the request's live rows.
pub fn block_body(
    device: &mut Device,
    weights: &BlockWeights,
    request: &Request,
    input: &Hidden,
    time: &TimeTable,
) -> Hidden {
    let live_joined_rows = request.joined_rows.extent::<m![JoinedCap]>();
    let row_tiles = request
        .local_rows
        .extent::<m![LocalCap]>()
        .div_ceil(RowTile::SIZE);
    let text_groups = request.text_groups.extent::<m![LocalGroups]>();
    let mods = device.scope("modulation", |d| modulation(d, weights, time, text_groups));
    // The projection weights land under the norms, which leave the data memory almost empty.
    let qkv = Contramap::<QkvPanelCopies, Tdma>::new().forward(device, &weights.qkv_proj);
    let (normed, windows) = device.scope("norm_input", |d| {
        let operands = (&weights.norm1, &request.keep, &mods);
        norm_input(d, operands, input, row_tiles)
    });
    let (query, key, value) = device.scope("project_heads", |d| {
        let live = (row_tiles, live_joined_rows);
        project_heads(
            d,
            (qkv, &weights.qk_norm),
            (&normed, windows),
            (&request.cos, &request.sin),
            live,
        )
    });
    let attended = device.scope("attend", |d| {
        attend(
            d,
            (&query, &key, &value),
            &request.visible,
            live_joined_rows,
        )
    });
    let (residual, normed) = device.scope("project_attended", |d| {
        project_attended(d, weights, &attended, input, &mods, row_tiles)
    });
    device.scope("feed_forward", |d| {
        feed_forward(d, weights, &normed, residual, &mods, row_tiles)
    })
}

/// Every chip's copy of the six modulation chunks (shift, scale and gate of each half) of every
/// modality, spread over the row groups that take them.
fn modulation(
    device: &mut Device,
    weights: &BlockWeights,
    time: &TimeTable,
    text_groups: usize,
) -> Modulation {
    let t_dm = Contramap::<TimeParts, Tdma>::new().forward(device, time);
    let t_trf = Contramap::<TimeRegister, Direct<Sub>>::new().forward(device, &t_dm);
    let mut local = LocalModulation::new();
    for tile in 0..const { LocalMod::SIZE / 2688 } {
        let w_adaln = Contramap::<AdalnPanel, Tdma>::new().forward(device, (&weights.adaln, tile));
        let mods = Fold::<{ Monoid::Sum }, Dot, ModulationPart, _>::new(Direct::<Main>::new(), Dot)
            .forward(device, (&t_trf, &w_adaln));
        let to = local
            .view_mut()
            .tile::<m![LocalMod / 2688], 1, m![ModRows, LocalMod / 2688 = 1 #{!} 9, LocalMod % 2688]>(
                tile,
            );
        mods.view().to_hbm_view(&mut device.tdma, to);
    }
    let mods = Contramap::<FullModulation, AllGather<Tdma>>::new().forward(device, &local);
    spread_groups(device, &mods, text_groups)
}

/// Copies the modulation of `step` and `modality` to the row groups `Run::SIZE * run..` of the
/// leading row tiles, `Run` of them.
fn copy_groups<Run: AxisName>(
    device: &mut Device,
    mods: &FullModulation,
    (step, modality): (usize, usize),
    tiles: &mut ModulationTiles,
    run: usize,
) {
    // SAFETY: `ModRows` is four copies a timestep, and `FullMod == Modality * ModChunks * Width`.
    let from = unsafe {
        mods.view().reshape::<Chip, m![
            1,
            ModRows / ({ Symbol<Run> }),
            GroupTile % ({ Symbol<Run> }),
            Modality,
            ModChunks,
            Width
        ]>()
    };
    let runs = const { GroupTile::SIZE / Run::SIZE };
    let to = at_mut::<
        m![1],
        m![SpanTile],
        m![ModChunks],
        m![GroupTile / ({ Symbol<Run> })],
        m![GroupTile % ({ Symbol<Run> }), Width],
        _,
        _,
        _,
    >(tiles.view_mut(), (run / runs, run % runs));
    let from = at::<
        m![1],
        m![ModRows / ({ Symbol<Run> })],
        m![GroupTile % ({ Symbol<Run> })],
        m![Modality],
        m![ModChunks, Width],
        _,
        _,
        _,
    >(from, (step * const { 4 / Run::SIZE }, modality));
    from.to_hbm_view(&mut device.tdma, to);
}

/// The modulation of every row group of the tiles that hold text or audio, and of a video tile.
fn spread_groups(device: &mut Device, mods: &FullModulation, text_groups: usize) -> Modulation {
    const { assert!(MAX_TEXT_GROUPS + AUDIO_GROUPS <= (SpanTile::SIZE - 1) * GroupTile::SIZE) };
    let audio = text_groups.min(MAX_TEXT_GROUPS);
    let video_tile = (audio + AUDIO_GROUPS).div_ceil(GroupTile::SIZE);
    let mut tiles = ModulationTiles::new();
    for run in 0..(video_tile + 1) * const { GroupTile::SIZE / GroupRun::SIZE } {
        copy_groups::<GroupRun>(device, mods, VIDEO, &mut tiles, run);
    }
    for group in 0..audio {
        copy_groups::<GroupOne>(device, mods, TEXT, &mut tiles, group);
    }
    for group in 0..AUDIO_GROUPS {
        copy_groups::<GroupOne>(device, mods, AUDIO, &mut tiles, audio + group);
    }
    (tiles, video_tile)
}

/// Modulation chunk `chunk` of row tile `tile`, for the slices of a row's statistics.
fn rows_param(
    device: &mut Device,
    (mods, video_tile): &Modulation,
    chunk: usize,
    tile: usize,
) -> RowsParam {
    let at = (tile.min(*video_tile), chunk);
    Contramap::<RowsParam, Tdma>::new().forward(device, (mods, at))
}

fn rows_gain(device: &mut Device, gain: &NormWeight) -> RowsParam {
    let gain = Contramap::<ParamCopies, Tdma>::new().forward(device, gain);
    name_copies(gain)
}

/// `1 / sqrt(square)` of each row, in registers.
fn inverse_roots<C: M, S: M, R: ConstMapping>(
    device: &mut Device,
    squares: &Dm<C, S, R, f32>,
) -> Vrf<C, S, R> {
    Map::<_, Vrf<C, S, R>, _>::new(sub(), |square| {
        square
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
    })
    .forward(device, squares.view())
}

/// Every row over its root mean square, times the gain. A slice holds one of a row's 32 parts.
fn rows_norm(device: &mut Device, rows: &Rows, gain: &RowsParam) -> Rows {
    let squares = Fold::<{ Monoid::Mean }, _, RowsMean, _, m![Width % 168]>::new(main(), |x| {
        x.vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
    })
    .forward(device, (rows.view(), const { EPSILON / 32.0 }));
    let inverse = inverse_roots(device, &squares);
    let gain = Contramap::<ParamRegister, Direct<Sub>>::new().forward(device, gain);
    ZipWith::<_, Rows, _>::new(main(), |x, (inverse, gain)| {
        x.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
    })
    .forward(device, (rows.view(), (&inverse, &gain)))
}

/// `1 + scale` and `shift` in registers.
fn fill_params(
    device: &mut Device,
    (scale, shift): (&RowsParam, &RowsParam),
) -> (ParamRegister, ParamRegister) {
    let gain = Map::<_, ParamRegister, _>::new(sub(), |scale| {
        scale.vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
    })
    .forward(device, scale.view());
    let bias = Contramap::<ParamRegister, Direct<Sub>>::new().forward(device, shift.view());
    (gain, bias)
}

/// Which rows of a row tile hold a token.
fn fill_keep(device: &mut Device, keep: &KeepTile) -> KeepRegister {
    let keep: Vrf<TileCluster, m![GroupTile % 8, 32], m![Row, Ones]> =
        Contramap::<Vrf<_, _, _>, Direct<Sub>>::new().forward(device, keep);
    // SAFETY: every lane and every feature part holds the same copy.
    unsafe { keep.reshape() }
}

/// Normalizes every row tile. The exchanges of the first two run under the others, so both windows
/// are there when the projections start.
fn norm_input(
    device: &mut Device,
    (gain, keep, mods): (&NormWeight, &Keep, &Modulation),
    input: &Hidden,
    row_tiles: usize,
) -> (Hidden, Windows) {
    let gain = rows_gain(device, gain);
    let last = row_tiles - 1;
    let load = |device: &mut Device, tile: usize| {
        let shift = rows_param(device, mods, 0, tile);
        let scale = rows_param(device, mods, 1, tile);
        let keep = Contramap::<KeepTile, Tdma>::new().forward(device, (keep, tile));
        let rows = Contramap::<Rows, Tdma>::new().forward(device, (input, tile));
        (rows, shift, scale, keep)
    };
    let norm = |device: &mut Device,
                (rows, shift, scale, keep): &(Rows, RowsParam, RowsParam, KeepTile)|
     -> Rows {
        let keep = fill_keep(device, keep);
        let rows = rows_norm(device, rows, &gain);
        let (gain, bias) = fill_params(device, (scale, shift));
        ZipWith::<_, Rows, _>::new(main(), |row, (gain, bias, keep)| {
            row.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gain)
                .vector_fp_binary(FpBinaryOp::AddF, bias)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), keep)
        })
        .forward(device, (rows.view(), (&gain, &bias, &keep)))
    };
    let store = |device: &mut Device, normed: Hidden, tile: usize, rows: &Rows| {
        Contramap::<Hidden, Tdma>::new().forward(device, (normed, tile, rows))
    };
    // The rows of an early exchange lie in a buffer of their own, which no later store touches.
    let exchange = |device: &mut Device, rows: &Rows| -> WindowRows {
        let alone = RowGroups::<GroupTile>::new();
        let alone =
            Contramap::<RowGroups<GroupTile>, Tdma>::new().forward(device, (alone, 0, rows));
        gather_window(device, &alone, 0)
    };
    let first = load(device, 0);
    let first = norm(device, &first);
    let normed = store(device, Hidden::new(), 0, &first);
    let second = load(device, 1.min(last));
    let second = norm(device, &second);
    let mut normed = store(device, normed, 1.min(last), &second);
    let windows = (exchange(device, &first), exchange(device, &second));
    // The next tile loads while this one is normed.
    let mut even = load(device, 2.min(last));
    for pair in 1..row_tiles / 2 {
        let odd = load(device, 2 * pair + 1);
        let rows = norm(device, &even);
        normed = store(device, normed, 2 * pair, &rows);
        even = load(device, last.min(2 * pair + 2));
        let rows = norm(device, &odd);
        normed = store(device, normed, 2 * pair + 1, &rows);
    }
    for _ in 0..row_tiles % 2 {
        let rows = norm(device, &even);
        normed = store(device, normed, last, &rows);
    }
    (normed, windows)
}

/// Row tile `tile` of every chip.
fn gather_window<Groups: AxisName>(
    device: &mut Device,
    normed: &RowGroups<Groups>,
    tile: usize,
) -> WindowRows {
    let window = TileWindow::<{ GroupTile::SIZE }>(tile);
    let window = Contramap::<Window, AllGather<Pdma>>::new().forward(device, (normed, window));
    // SAFETY: `WindowGroups == ChipAxis * GroupTile` in contiguous order.
    unsafe { window.reshape() }
}

/// Gathers the normed rows and projects them into compact queries, keys and values. Padding keys
/// up to an odd number of spans repeat row tile 0 with zero values, so no row maximum moves.
fn project_heads(
    device: &mut Device,
    (weight, gain): (QkvPanelCopies, &HeadNormWeight),
    (normed, windows): (&Hidden, Windows),
    rotation: (&Rotation, &Rotation),
    (row_tiles, live_joined_rows): (usize, usize),
) -> HeadStore {
    let weight: QkvPanel = name_copies(weight);
    let gain = Contramap::<HeadGainCopies, Tdma>::new().forward(device, gain);
    let gain: HeadGain = name_copies(gain);
    let mut heads = (Heads::new(), Heads::new(), ValueHeads::new());
    let operands = (&weight, &gain, rotation);
    let last = row_tiles - 1;
    let (mut even, mut odd) = windows;
    let mut carried = (
        load_block(device, &even, 0),
        load_block(device, &even, 1),
        Zero::<Lanes>::new().forward(device, ()),
        Zero::<PartHeads>::new().forward(device, ()),
    );
    // A window is projected while the next one arrives: once its rows are loaded, it is refilled.
    for pair in 0..row_tiles / 2 {
        let tile = 2 * pair;
        let at = (row_tiles, tile);
        let opened = open_window(device, carried, &even, at, operands, &mut heads);
        even = gather_window(device, normed, last.min(tile + 2));
        carried = close_window(device, opened, &odd, at, operands, &mut heads);
        let at = (row_tiles, tile + 1);
        let opened = open_window(device, carried, &odd, at, operands, &mut heads);
        odd = gather_window(device, normed, last.min(tile + 3));
        carried = close_window(device, opened, &even, at, operands, &mut heads);
    }
    for _ in 0..row_tiles % 2 {
        let at = (row_tiles, last);
        let opened = open_window(device, carried, &even, at, operands, &mut heads);
        carried = close_window(device, opened, &odd, at, operands, &mut heads);
    }
    let last = 2 * ChipAxis::SIZE * row_tiles - 1;
    store_heads(device, &carried.3, last - 1, &mut heads);
    let turned = turn_block(device, &carried.2, last, &mut heads.2);
    let angles = fill_angles(device, rotation, last);
    let turned = rotate_heads(device, &turned, &gain, &angles);
    store_heads(device, &turned, last, &mut heads);
    let (query, mut key, mut value) = heads;

    let spans = key_spans(live_joined_rows);
    let tiles = ChipAxis::SIZE * row_tiles;
    let pad_key = load_strip(device, &key, 0);
    let pad_value = Zero::<ValueTile>::new().forward(device, ());
    for pad in 0..spans * const { KeySpan::SIZE / RowTile::SIZE } - tiles {
        let to = InnerTile::<{ GroupTile::SIZE }>(tiles + pad);
        key = Contramap::<Heads<KeyGroups>, Tdma>::new().forward(device, (key, to, &pad_key));
        value = Contramap::<ValueHeads, Tdma>::new().forward(device, (value, to, &pad_value));
    }
    (query, key, value)
}

type HeadStore = (Heads<JoinedGroups>, Heads<KeyGroups>, ValueHeads);

type QkvOperands<'a> = (&'a QkvPanel, &'a HeadGain, (&'a Rotation, &'a Rotation));

fn load_block(device: &mut Device, rows: &WindowRows, block: usize) -> QkvRows {
    let act = Contramap::<QkvRowsCopies, Tdma>::new().forward(device, (rows, block));
    name_copies(act)
}

/// The cosines and sines of row block `block`, in the slices of every head.
fn fill_angles(
    device: &mut Device,
    (cos, sin): (&Rotation, &Rotation),
    block: usize,
) -> (AngleRegister, AngleRegister) {
    let load = |device: &mut Device, table: &Rotation| -> Angles {
        let angle = Contramap::<AngleCopies, Tdma>::new().forward(device, (table, block));
        name_copies(angle)
    };
    let cos = load(device, cos);
    let sin = load(device, sin);
    (
        Contramap::<AngleRegister, Direct<Sub>>::new().forward(device, &cos),
        Contramap::<AngleRegister, Direct<Sub>>::new().forward(device, &sin),
    )
}

fn project_block(device: &mut Device, register: &QkvRegister, weight: &QkvPanel) -> Lanes {
    let mut lanes = Lanes::new();
    ProjectRows::<168>::new().forward(device, (register, weight, lanes.view_mut()));
    lanes
}

/// Eight row groups of a cluster's value `Lanes`, in turned squares.
type ValueBlock<Lanes> = m![
    ValueHalf,
    KeyGroups / 8 = 1 #{!} 340,
    KeyGroups % 8,
    Row / 8,
    { Lanes },
    Row % 8,
    ValueLanes % 8
];

fn value_block(
    value: &mut ValueHeads,
    block: usize,
) -> HbmTensorViewMut<'_, bf16, Chip, ValueBlock<m![ValueLanes / 8]>> {
    value
        .view_mut()
        .tile::<m![KeyGroups / 8], 1, ValueBlock<m![ValueLanes / 8]>>(block)
}

/// Packs a block's heads, and stores its values in turned squares of eight rows by eight features.
/// Padding head 7 of each cluster's queries and keys holds a whole value head.
fn turn_block(
    device: &mut Device,
    lanes: &Lanes,
    block: usize,
    value: &mut ValueHeads,
) -> PartHeads {
    // SAFETY: `JointLanes == QueryKey * HeadPad * Kept` in the same order.
    let lanes = unsafe {
        lanes
            .view()
            .reshape::<Chip, BlockCluster, PartSlice, m![Row % 8, Kept]>()
    };
    let whole = lanes
        .clone()
        .tile::<m![Kept], 128, m![Row % 8, Kept = 128 # 168]>(0);
    // SAFETY: the leading 128 features of a part are one head.
    let whole =
        unsafe { whole.reshape::<Chip, BlockCluster, PartSlice, m![Row % 8, Head # 168]>() };
    // `Sub` packs the heads and turns the lanes beside a projection, so each slice's share of a
    // stored head is one run.
    let heads = Contramap::<PartHeads, Direct<Sub>>::new().forward(device, whole);
    let lanes = Contramap::<TurnedLanes, Direct<Sub>>::new().forward(device, lanes);
    let split = lanes
        .view()
        .tile::<m![Kept / 8], 5, m![Kept / 8 = 5 # 21, Row % 8, Kept % 8]>(16);
    // SAFETY: the trailing 40 features of a cluster's 16 parts are its first five value heads.
    let split = unsafe {
        split.reshape::<Chip, BlockCluster, m![ValueHalf, SplitLanes / 40, { BlockGroups }], m![
            SplitLanes % 40 / 8 # 21,
            Row % 8,
            SplitLanes % 8
        ]>()
    };
    let to = value_block(value, block)
        .tile::<m![ValueLanes / 8], 80, ValueBlock<m![ValueLanes / 8 = 80 #{!} 128]>>(0);
    // SAFETY: the first five slots are `SplitLanes`, and `GroupBlock` is `KeyGroups % 8`.
    let to = unsafe {
        to.reshape::<Chip, m![
            ValueHalf,
            1 #{!} 340,
            GroupBlock,
            Row / 8,
            SplitLanes / 8 #{!} 128,
            Row % 8,
            SplitLanes % 8
        ]>()
    };
    split.to_hbm_view(&mut device.tdma, to);

    let whole = lanes
        .view()
        .slice_tile::<m![HeadPad % 8], 1, m![
            QueryKey,
            HeadPad / 8,
            HeadPad % 8 = 1 # 8,
            { BlockGroups }
        ]>(7)
        .tile::<m![Kept / 8], 16, m![Kept / 8 = 16 # 21, Row % 8, Kept % 8]>(0);
    // SAFETY: the two padding parts of a cluster hold its last two value heads.
    let whole = unsafe {
        whole.reshape::<Chip, BlockCluster, m![ValueHalf, ValuePair, 1 # 8, { BlockGroups }], m![
            Head / 8 # 21,
            Row % 8,
            Head % 8
        ]>()
    };
    let to = value_block(value, block)
        .tile::<m![ValueLanes / 8], 32, ValueBlock<m![ValueLanes / 8 = 32 #{!} 128]>>(80);
    // SAFETY: the next two slots are the pair, and `GroupBlock` is `KeyGroups % 8`.
    let to = unsafe {
        to.reshape::<Chip, m![
            ValueHalf,
            1 #{!} 340,
            GroupBlock,
            Row / 8,
            [ValuePair, Head / 8] #{!} 128,
            Row % 8,
            Head % 8
        ]>()
    };
    whole.to_hbm_view(&mut device.tdma, to);

    heads
}

/// Stores a block's rotated queries and keys.
fn store_heads(
    device: &mut Device,
    heads: &PartHeads,
    block: usize,
    (query, key, _): &mut HeadStore,
) {
    store_part(device, heads, 0, query, block);
    store_part(device, heads, 1, key, block);
}

fn store_part<Groups: AxisName>(
    device: &mut Device,
    heads: &PartHeads,
    part: usize,
    into: &mut Heads<Groups>,
    block: usize,
) {
    let part = heads
        .view()
        .slice_tile::<m![QueryKey], 1, m![QueryKey = 1 # 2, HeadPad, { BlockGroups }]>(part);
    // SAFETY: blocks of eight row groups are contiguous.
    let into = unsafe {
        into.view_mut()
            .reshape::<Chip, m![HeadPad, Groups / 8, GroupBlock, Row, Head]>()
    }
    .tile::<m![Groups / 8], 1, m![
        HeadPad,
        Groups / 8 = 1 #{!} (Groups / 8),
        GroupBlock,
        Row,
        Head
    ]>(block);
    part.to_hbm_view(&mut device.tdma, into);
}

/// What crosses from one window to the next: the rows of the next two blocks, the lanes of the last
/// block, and the rotated heads of the one before it. The rows cross in DM: a register that enters
/// a loop stays pinned through it, and there are two banks.
type Carried = (QkvRows, QkvRows, Lanes, PartHeads);

/// A block under projection, and the one before it with what its rotation takes.
struct Step {
    register: QkvRegister,
    projected: Lanes,
    heads: PartHeads,
    angles: (AngleRegister, AngleRegister),
}

/// Projects a block from `register`. Beside it, `Sub` fills the idle register bank with the rows
/// `act` and packs the lanes of block `block`, the one before: its rotation waits for the end of
/// this projection, whose sums hold the vector engine. The rotated heads of the block before that
/// store under this projection, which then need not wait for their buffer.
fn start_step(
    device: &mut Device,
    (register, act): (&QkvRegister, &QkvRows),
    (lanes, turned): &(Lanes, PartHeads),
    (block, turned_block): (usize, usize),
    (weight, _, rotation): QkvOperands,
    heads: &mut HeadStore,
) -> Step {
    let projected = project_block(device, register, weight);
    store_heads(device, turned, turned_block, heads);
    Step {
        projected,
        register: Contramap::<QkvRegister, Direct<Sub>>::new().forward(device, act.view()),
        heads: turn_block(device, lanes, block, &mut heads.2),
        angles: fill_angles(device, rotation, block),
    }
}

/// Loads block `block` of `rows` for the step after the next, and rotates the heads.
fn finish_step(
    device: &mut Device,
    step: Step,
    (rows, block): (&WindowRows, usize),
    (_, gain, _): QkvOperands,
) -> (QkvRegister, QkvRows, (Lanes, PartHeads)) {
    let act = load_block(device, rows, block);
    let turned = rotate_heads(device, &step.heads, gain, &step.angles);
    (step.register, act, (step.projected, turned))
}

/// Where block `at - 2` of the window of row tile `tile` lies among the joined rows. The two before
/// its first are the last of the window before; before the first window they are blocks this pass
/// has yet to write.
fn window_block((row_tiles, tile): (usize, usize), at: usize) -> usize {
    const { assert!(ChipAxis::SIZE == 4) };
    let peer = if at < 2 { 3 } else { at / 2 - 1 };
    let into = 2 * (peer * row_tiles + tile) + at % 2;
    if at < 2 { into - 2 } else { into }
}

/// Projects the window `rows`, two blocks a chip, up to where its last rows are loaded.
fn open_window(
    device: &mut Device,
    (first, second, lanes, turned): Carried,
    rows: &WindowRows,
    window: (usize, usize),
    operands: QkvOperands,
    heads: &mut HeadStore,
) -> Step {
    let mut register = Contramap::<QkvRegister, Direct<Sub>>::new().forward(device, first.view());
    let mut act = second;
    let mut done = (lanes, turned);
    #[unroll]
    for at in 0..6 {
        let blocks = (window_block(window, at + 1), window_block(window, at));
        let step = start_step(device, (&register, &act), &done, blocks, operands, heads);
        (register, act, done) = finish_step(device, step, (rows, at + 2), operands);
    }
    let blocks = (window_block(window, 7), window_block(window, 6));
    start_step(device, (&register, &act), &done, blocks, operands, heads)
}

/// Projects the rest of a window and loads the first two blocks of the `next`.
fn close_window(
    device: &mut Device,
    opened: Step,
    next: &WindowRows,
    window: (usize, usize),
    operands: QkvOperands,
    heads: &mut HeadStore,
) -> Carried {
    let (register, first, done) = finish_step(device, opened, (next, 0), operands);
    let blocks = (window_block(window, 8), window_block(window, 7));
    let step = start_step(device, (&register, &first), &done, blocks, operands, heads);
    let (_, second, (lanes, turned)) = finish_step(device, step, (next, 1), operands);
    (first, second, lanes, turned)
}

fn load_strip<Groups: AxisName>(device: &mut Device, heads: &Heads<Groups>, tile: usize) -> Strip {
    let strip = InnerTile::<{ GroupTile::SIZE }>(tile);
    Contramap::<Strip, Tdma>::new().forward(device, (heads, strip))
}

/// Normalizes a block's heads and rotates them by their rows' angles: `low * cos - high * sin` of a
/// head's halves, then `low * sin + high * cos`.
fn rotate_heads(
    device: &mut Device,
    raw: &PartHeads,
    gain: &HeadGain,
    (cos, sin): &(AngleRegister, AngleRegister),
) -> PartHeads {
    let squares = Fold::<{ Monoid::Mean }, _, HeadMean, _, m![Head]>::new(main(), |x| {
        x.vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
    })
    .forward(device, (raw.view(), EPSILON));
    let inverse = inverse_roots(device, &squares);
    let gain = Contramap::<HeadGainRegister, Direct<Sub>>::new().forward(device, gain);
    let heads = ZipWith::<_, PartHeads, _>::new(main(), |x, (inverse, gain)| {
        x.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
    })
    .forward(device, (raw.view(), (&inverse, &gain)));
    let mut turned = PartHeads::new();
    let mut turn = |op: FpBinaryOp, by: (&AngleRegister, &AngleRegister), half: usize| {
        let part = |half: usize| heads.view().tile::<m![Head / 64], 1, HalfHead>(half);
        let into = turned
            .view_mut()
            .tile::<m![Head / 64], 1, m![Row % 8, Head / 64 = 1 #{!} 2, Head % 64]>(half);
        ZipWith::<_, HalfHeads, _, Turns<m![Row % 8, Head % 64 / 8]>>::new(
            main(),
            |pair, (low, high)| {
                pair.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), low, ())
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), (), high)
                    .vector_fp_zip(op)
            },
        )
        .forward(device, (part(0), part(1), by, into));
    };
    turn(FpBinaryOp::SubF, (cos, sin), 0);
    turn(FpBinaryOp::AddF, (sin, cos), 1);
    turned
}

/// Row groups of a head in a query tile that holds `Slots` head slots.
#[derive(Clone, Debug)]
struct TileGroups<Slots>(PhantomData<Slots>);

impl<Slots: AxisName> AxisName for TileGroups<Slots> {
    const NAME: Ident = Ident::new("TileGroups");
    const SIZE: usize = QueryTile::SIZE / (Slots::SIZE * Row::SIZE);
}

/// The query tiles of a cluster's head slots, `Slots` slots at a time: one with whole query tiles,
/// or four with a query tail each. A tile attends one key span of its heads at a time, in `Copies`
/// of it.
struct Lane<'a, Slots, Copies> {
    query: &'a Heads<JoinedGroups>,
    key: &'a Heads<KeyGroups>,
    value: &'a ValueHeads,
    visible: &'a Visible,
    /// The row maximum of no rows.
    floor: &'a Peaks,
    /// Query rows before the first tile's, in tiles.
    first: usize,
    layout: PhantomData<(Slots, Copies)>,
}

impl<Slots: AxisName, Copies: M> Lane<'_, Slots, Copies> {
    /// Tiles that hold the same query rows of different slots, one after the other.
    const GROUPS: usize = ClusterHeads::SIZE.div_ceil(Slots::SIZE);

    /// Attends `count` tiles to `spans` key spans each. A tile's last span is weighed beside the
    /// scores of the next tile's first, so `Main` does not wait between two tiles.
    ///
    /// Every step reads one score buffer and writes the other, so a loop trip takes two steps: it
    /// returns its state to the buffers it came in, which it cannot reuse in between.
    fn attend(
        &self,
        device: &mut Device,
        spans: usize,
        count: usize,
        mut attended: JoinedHeads,
    ) -> JoinedHeads {
        let once = count.min(1);
        // The last tile starts itself again, and nothing reads those scores.
        let next = |tile: usize| (tile + 1).min(count - 1);
        let mut queries = self.queries(device, 0);
        let mut scored = self.start(device, &queries);
        for pair in 0..count / 2 {
            let (even, odd) = (2 * pair, 2 * pair + 1);
            let odd_queries = self.queries(device, odd);
            for k in 0..spans / 2 - 1 {
                scored = self.pair(device, (even, 2 * k), spans, &queries, &scored);
            }
            for _ in 0..once {
                scored = self.approach(device, (even, odd), spans, &queries, &scored);
            }
            for _ in 0..once {
                let ended = self.span::<true>(device, (odd, 1), (odd, 0), &odd_queries, &scored);
                attended = self.store(device, even, &ended, attended);
                scored = self.span::<false>(device, (odd, 2), (odd, 1), &odd_queries, &ended);
            }
            queries = self.queries(device, next(odd));
            for k in 1..spans / 2 {
                scored = self.pair(device, (odd, 2 * k - 1), spans, &odd_queries, &scored);
            }
            for _ in 0..once {
                let (key, values) = ((next(odd), 0), (odd, spans - 1));
                let before = self.span::<false>(device, key, values, &odd_queries, &scored);
                let (key, values) = ((next(odd), 1), (next(odd), 0));
                scored = self.span::<true>(device, key, values, &queries, &before);
                attended = self.store(device, odd, &scored, attended);
            }
        }
        if count % 2 == 1 {
            // Nothing follows this tile, so its last pair may load the last keys for no one.
            let tile = count - 1;
            for k in 0..spans / 2 {
                scored = self.pair(device, (tile, 2 * k), spans, &queries, &scored);
            }
            let ended = self.span::<true>(device, (tile, 1), (tile, 0), &queries, &scored);
            attended = self.store(device, tile, &ended, attended);
        }
        attended
    }

    /// Scores the first span of tile 0.
    fn start(&self, device: &mut Device, queries: &QueryRows) -> Scored {
        let key = self.keys(device, (0, 0));
        let key = fill_key(device, key);
        let scores = score_span(device, queries, &key);
        let next_key = self.keys(device, (0, 1));
        let next = self.values(device, (0, 0));
        let previous = Contramap::<PeakRegister, Direct<Sub>>::new().forward(device, self.floor);
        let sums = Zero::<Sums>::new().forward(device, ());
        let peak = raise_peak(device, &scores, &previous);
        let key = fill_key(device, next_key);
        let values = stage_values(device, next);
        let values = Contramap::<ValueRegister, Direct<Sub>>::new().forward(device, &values);
        Scored {
            scores,
            values,
            previous,
            peak,
            sums,
            key,
        }
    }

    /// Spans `k` and `k + 1` of a tile.
    fn pair(
        &self,
        device: &mut Device,
        (tile, k): (usize, usize),
        spans: usize,
        queries: &QueryRows,
        scored: &Scored,
    ) -> Scored {
        let key = (tile, (k + 3).min(spans - 1));
        let scored = self.span::<false>(device, (tile, k + 2), (tile, k + 1), queries, scored);
        self.span::<false>(device, key, (tile, k + 2), queries, &scored)
    }

    /// The two spans of `tile` before its last, after which come the keys of `next`.
    fn approach(
        &self,
        device: &mut Device,
        (tile, next): (usize, usize),
        spans: usize,
        queries: &QueryRows,
        scored: &Scored,
    ) -> Scored {
        let (key, values) = ((tile, spans - 1), (tile, spans - 2));
        let scored = self.span::<false>(device, key, values, queries, scored);
        self.span::<false>(device, (next, 0), (tile, spans - 1), queries, &scored)
    }

    /// Adds the scored span to its tile's sums. Beside its weights on `Sub`, `Main` scores the next
    /// span for `queries`. That one takes its values from `values`, and the one after it its keys
    /// from `key`. After the `LAST` span of a tile the next starts from no maximum, whose decay
    /// clears the sums.
    fn span<const LAST: bool>(
        &self,
        device: &mut Device,
        key: (usize, usize),
        values: (usize, usize),
        queries: &QueryRows,
        scored: &Scored,
    ) -> Scored {
        // A load waits for all that `Main` was given before it: here the row maximum, not a score.
        let next_key = self.keys(device, key);
        let next = self.values(device, values);
        // `Main` has time under the exponential, and the engine is free until that starts.
        let factor = ZipWith::<_, Peaks, _>::new(main(), |peak, previous: &PeakRegister| {
            peak.vector_fp_binary(FpBinaryOp::SubF, previous)
                .vector_fp_unary(FpUnaryOp::NegExp)
        })
        .forward(device, (scored.peak.view(), &scored.previous));
        let scores = score_span(device, queries, &scored.key);
        let weights = weigh_span(device, &scored.scores, &scored.peak);
        let product = Fold::<{ Monoid::Sum }, Dot, Sums, _>::new(Direct::<Main>::new(), Dot)
            .forward(device, (&weights, &scored.values));
        let peak = if LAST { self.floor } else { &scored.peak };
        let previous = Contramap::<PeakRegister, Direct<Sub>>::new().forward(device, peak);
        let factor = Contramap::<PeakRegister, Direct<Sub>>::new().forward(device, &factor);
        let key = fill_key(device, next_key);
        let values = stage_values(device, next);
        let sums =
            ZipWith::<_, Sums, _, Turns<m![QueryRow / 8, Channel / 8], m![QueryRow % 8]>>::new(
                main(),
                |pair, factor: &PeakRegister| {
                    pair.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), factor, ())
                        .vector_fp_zip(FpBinaryOp::AddF)
                },
            )
            .forward(device, (scored.sums.view(), product.view(), &factor));
        let peak = raise_peak(device, &scores, &previous);
        // The contraction no longer reads its bank.
        let values = Contramap::<ValueRegister, Direct<Sub>>::new().forward(device, &values);
        Scored {
            scores,
            values,
            previous,
            peak,
            sums,
            key,
        }
    }

    /// Slot group and row tile of `tile`.
    fn place(&self, tile: usize) -> (usize, usize) {
        (tile % Self::GROUPS, self.first + tile / Self::GROUPS)
    }

    fn queries(&self, device: &mut Device, tile: usize) -> QueryRows {
        let rows = at::<
            m![{ HeadCluster }],
            m![HeadPad % 8 / ({ Symbol<Slots> })],
            m![HeadPad % ({ Symbol<Slots> })],
            m![JoinedGroups / ({ Symbol<TileGroups<Slots>> })],
            m![JoinedGroups % ({ Symbol<TileGroups<Slots>> }), Row, Head],
            _,
            _,
            _,
        >(self.query.view(), self.place(tile));
        let tile = Contramap::<
            Dm<
                HeadCluster,
                m![HeadPad % ({ Symbol<Slots> }), JoinedGroups % ({ Symbol<TileGroups<Slots>> })],
                m![Row, Head],
            >,
            Tdma,
        >::new()
        .forward(device, rows);
        // SAFETY: `QueryGroup * QueryShare * QueryRow` rows follow in order.
        unsafe { tile.reshape() }
    }

    /// Key span `k` of the heads of `tile`, a copy for each query slice group.
    fn keys(&self, device: &mut Device, (tile, k): (usize, usize)) -> KeyRows {
        let span = at::<
            m![{ HeadCluster }],
            m![HeadPad % 8 / ({ Symbol<Slots> })],
            m![HeadPad % ({ Symbol<Slots> })],
            m![KeyGroups / 160],
            m![KeyGroups % 160, Row, Head],
            _,
            _,
            _,
        >(self.key.view(), (self.place(tile).0, k % KeySpans::SIZE));
        let span = Contramap::<
            Dm<
                HeadCluster,
                m![HeadPad % ({ Symbol<Slots> }), { Copies }, KeyGroups % 160 / 5],
                m![KeyGroups % 5, Row, Head],
            >,
            Tdma,
        >::new()
        .forward(device, span);
        // SAFETY: slots by copies are `QueryGroup`, and a span is `KeyShare * KeyBlock` rows.
        unsafe { span.reshape() }
    }

    /// Value span `k` of the heads of `tile`, and its channels' place above eight copies of its
    /// visibility.
    fn values(&self, device: &mut Device, (tile, k): (usize, usize)) -> (ValueSquares, Values) {
        let span = at::<
            m![ValueHalf],
            m![KeyGroups / 160],
            m![KeyGroups % 160, Row / 8],
            m![ValueLanes / 128 / ({ Symbol<Slots> })],
            m![ValueLanes / 128 % ({ Symbol<Slots> }), ValueLanes % 128 / 8, Row % 8, ValueLanes % 8],
            _,
            _,
            _,
        >(self.value.view(), (k % KeySpans::SIZE, self.place(tile).0));
        let span = Contramap::<
            Dm<
                m![ValueHalf],
                m![ValueLanes / 128 % ({ Symbol<Slots> }), { Copies }, KeyGroups % 160 / 5],
                m![
                    KeyGroups % 5,
                    Row / 8,
                    ValueLanes % 128 / 8,
                    Row % 8,
                    ValueLanes % 8
                ],
            >,
            Tdma,
        >::new()
        .forward(device, span);
        // SAFETY: slots by copies are `QueryGroup`, and a span is `KeyShare * KeyBlock` rows.
        let span: ValueSquares = unsafe { span.reshape() };
        let mut staged = Values::new();
        let ones = staged
            .view_mut()
            .tile::<m![Channel], 8, m![Channel = 8 #{!} Channel, KeyBlock]>(Head::SIZE);
        // SAFETY: trailing 8 channels hold one visibility copy per query slice group.
        let ones = unsafe {
            ones.reshape::<Chip, EachCluster, m![8, KeyShare], Pair<
                Padding<Symbol<Ones>, Symbol<Channel>, { PaddingKind::Bottom }>,
                Symbol<KeyBlock>,
            >>()
        };
        self.visible
            .view()
            .tile::<m![KeySpans], 1, m![KeySpans = 1 # KeySpans, KeyShare, Ones, KeyBlock]>(k)
            .to_dm_view(&mut device.tdma, ones);
        (span, staged)
    }

    /// Stores the means of `tile`, whose sums the step after its last span clears.
    fn store(
        &self,
        device: &mut Device,
        tile: usize,
        ended: &Scored,
        mut into: JoinedHeads,
    ) -> JoinedHeads {
        let means = mean_of(device, &ended.sums);
        // SAFETY: `QueryRow == Row`, and a tile's slots and row groups lie over the slices in order.
        let means: Dm<HeadCluster, TileSlice<Slots>, m![Row, Head]> = unsafe { means.reshape() };
        // Turned to 32 features by row, a slice's store is one run.
        let means = Contramap::<Dm<_, _, m![Head / 32, Row, Head % 32]>, Direct<Sub>>::new()
            .forward(device, means.view());
        // Slot `h` of cluster `c` leaves as attended head `2 * h + c`.
        let (group, rows) = self.place(tile);
        let to = at_mut::<
            m![1],
            m![JoinedGroups / ({ Symbol<TileGroups<Slots>> })],
            m![JoinedGroups % ({ Symbol<TileGroups<Slots>> })],
            m![HeadSlot / ({ Symbol<Slots> })],
            m![HeadSlot % ({ Symbol<Slots> }), { HeadCluster }, Head / 32, Row, Head % 32],
            _,
            _,
            _,
        >(into.view_mut(), (rows, group));
        means.view().to_hbm_view(&mut device.tdma, to);
        into
    }
}

/// The slices of a tile's rows, by head slot and row group.
type TileSlice<Slots> =
    m![HeadSlot % ({ Symbol<Slots> }), JoinedGroups % ({ Symbol<TileGroups<Slots>> })];

fn fill_key(device: &mut Device, key: KeyRows) -> KeyRegister {
    Contramap::<KeyRegister, Direct<Sub>>::new().forward(device, &key)
}

/// Unscaled scores of a query tile against one key span.
fn score_span(device: &mut Device, query: &QueryRows, key: &KeyRegister) -> Scores {
    Fold::<{ Monoid::Sum }, Dot, Scores, _>::new(Switch::<Main>::new(), Dot)
        .forward(device, (query, key))
}

fn stage_values(device: &mut Device, (span, mut staged): (ValueSquares, Values)) -> Values {
    let head = staged
        .view_mut()
        .tile::<m![Channel], 128, m![Channel = 128 #{!} Channel, KeyBlock]>(0);
    // SAFETY: leading 128 channels of `Channel = 136` hold the value head.
    let head = unsafe {
        head.reshape::<Chip, HeadCluster, KeySlices, Pair<
            Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Bottom }>,
            Symbol<KeyBlock>,
        >>()
    };
    Contramap::<PaddedValues, Direct<Sub>>::new().forward(device, (span.view(), head));
    staged
}

/// Weighs a span under its raised maximum `peak`.
fn weigh_span(device: &mut Device, scores: &Scores, peak: &Peaks) -> Weights {
    let spread = Contramap::<PeakCopies, Switch<Sub>>::new().forward(device, peak);
    // SAFETY: every key slice of a query group holds the same copy.
    let spread: Vrf<HeadCluster, KeySlices, m![QueryShare, QueryRow]> = unsafe { spread.reshape() };
    ZipWith::<_, Weights, _>::new(sub(), |score, peak: &Vrf<_, _, _>| {
        let by = (peak, const { -SCALE });
        score
            .vector_fp_ternary_with_mode(FpTernaryOp::FmaF, TernaryArgMode::Mode021, by)
            .vector_fp_unary(FpUnaryOp::NegExp)
    })
    .forward(device, (scores.view(), &spread))
}

fn raise_peak(device: &mut Device, scores: &Scores, previous: &PeakRegister) -> Peaks {
    Fold::<{ Monoid::Max }, _, Peaks, _, Across<m![QueryShare], KeyBlock>>::new(main(), |score| {
        score.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), SCALE)
    })
    .forward(device, (scores.view(), previous))
}

/// Key spans that hold `rows` keys: an odd number, and at least the three a tile's steps take.
fn key_spans(rows: usize) -> usize {
    (rows.div_ceil(KeySpan::SIZE) / 2).max(1) * 2 + 1
}

/// Exact online softmax over an odd number of key spans.
fn attend(
    device: &mut Device,
    (query, key, value): (&Heads<JoinedGroups>, &Heads<KeyGroups>, &ValueHeads),
    visible: &Visible,
    live_joined_rows: usize,
) -> JoinedHeads {
    let attended = JoinedHeads::new();
    let spans = key_spans(live_joined_rows);
    let tails = live_joined_rows.div_ceil(QueryTail::SIZE);
    let mut floor = Peaks::new();
    floor.view_mut().memset(NEG_LARGE, &mut device.sub);
    let slots = Lane::<HeadOne, m![8]> {
        query,
        key,
        value,
        visible,
        floor: &floor,
        first: 0,
        layout: PhantomData,
    };
    let count = tails / 4 * Lane::<HeadOne, m![8]>::GROUPS;
    let attended = slots.attend(device, spans, count, attended);
    let quads = Lane::<HeadQuad, m![2]> {
        query,
        key,
        value,
        visible,
        floor: &floor,
        // Full capacity leaves no tail, and a chain of no tiles still reads its first.
        first: (tails / 4 * 4).min(const { JoinedCap::SIZE / QueryTail::SIZE - 1 }),
        layout: PhantomData,
    };
    let count = tails % 4 * Lane::<HeadQuad, m![2]>::GROUPS;
    quads.attend(device, spans, count, attended)
}

/// A scored key span, and what the next one starts from.
struct Scored {
    scores: Scores,
    values: ValueRegister,
    /// The row maximum before this span, in registers, and with it.
    previous: PeakRegister,
    peak: Peaks,
    /// The value sums before this span.
    sums: Sums,
    /// The register of the next span's keys.
    key: KeyRegister,
}

/// Weighted value sums over the visible softmax mass in their trailing channels.
fn mean_of(device: &mut Device, sums: &Sums) -> Means {
    let ones = sums
        .view()
        .tile::<m![Channel], 8, m![QueryRow, Channel = 8 # Channel]>(Head::SIZE);
    // SAFETY: trailing 8 channels hold the replicated per-row softmax mass.
    let mass = unsafe {
        ones.reshape::<Chip, HeadCluster, QuerySlices, m![QueryRow, [1 # 8] # Channel]>()
    };
    let mass = Contramap::<MassRegister, Direct<Sub>>::new().forward(device, mass);
    let values = sums
        .view()
        .tile::<m![Channel], 128, m![QueryRow, Channel = 128 # Channel]>(0);
    // SAFETY: leading 128 channels hold the weighted value sums.
    let values = unsafe {
        values.reshape::<Chip, HeadCluster, QuerySlices, Pair<
            Symbol<QueryRow>,
            Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Top }>,
        >>()
    };
    ZipWith::<_, Means, _>::new(sub(), |sum, mass: &Vrf<_, _, _>| sum.vector_fp_div(mass))
        .forward(device, (values, &mass))
}

/// Returns every chip's attended rows to their owner, projects them, and closes the residual
/// and the second normalization.
fn project_attended(
    device: &mut Device,
    weights: &BlockWeights,
    attended: &JoinedHeads,
    input: &Hidden,
    mods: &Modulation,
    row_tiles: usize,
) -> (Hidden, Hidden) {
    let gain = rows_gain(device, &weights.norm2);
    let weight = Contramap::<OutPanelCopies, Tdma>::new().forward(device, &weights.out_proj);
    let weight: OutPanel = name_copies(weight);

    let mut closed = (Hidden::new(), Hidden::new());
    let last = row_tiles - 1;
    let own = |device: &mut Device, tile: usize| {
        let mut owned = OwnedTile::new();
        for peer in 0..Source::SIZE {
            let from = peer * row_tiles + tile.min(last);
            owned = own_rows(device, owned, peer, attended, from);
        }
        owned
    };
    let exchange = |device: &mut Device, owned: &OwnedTile| -> GatheredTile {
        let tile = Contramap::<ExchangedTile, AllToAll<Pdma>>::new().forward(device, owned);
        // SAFETY: `Source` and `ChipAxis` name the same four chips, and groups are contiguous.
        unsafe { tile.reshape() }
    };
    let owned = own(device, 0);
    let first = exchange(device, &owned);
    let owned = own(device, 1);
    let mut odd_window = exchange(device, &owned);
    let mut even_owned = own(device, 2);
    let mut act = load_attended(device, &first);
    let mut register = fill_attended(device, &act, 0);
    for pair in 0..row_tiles / 2 {
        let (even, odd) = (2 * pair, 2 * pair + 1);
        let mut out = Parts::new();
        project_half(device, &register, &weight, &mut out, 0);
        let even_window = exchange(device, &even_owned);
        let odd_owned = own(device, odd + 2);
        let odd_act = load_attended(device, &odd_window);
        let second = fill_attended(device, &act, 1);
        project_half(device, &second, &weight, &mut out, 1);
        let third = fill_attended(device, &odd_act, 0);

        let mut odd_out = Parts::new();
        project_half(device, &third, &weight, &mut odd_out, 0);
        // The transfers complete in order, so the closing tile's come before the next rows'.
        let staged = stage_attended(device, &out, even, (input, mods));
        odd_window = exchange(device, &odd_owned);
        even_owned = own(device, even + 4);
        act = load_attended(device, &even_window);
        let fourth = fill_attended(device, &odd_act, 1);
        closed = close_attended(device, staged, even, &gain, closed);
        project_half(device, &fourth, &weight, &mut odd_out, 1);
        register = fill_attended(device, &act, 0);
        let staged = stage_attended(device, &odd_out, odd, (input, mods));
        closed = close_attended(device, staged, odd, &gain, closed);
    }
    for _ in 0..row_tiles % 2 {
        let mut out = Parts::new();
        project_half(device, &register, &weight, &mut out, 0);
        let second = fill_attended(device, &act, 1);
        project_half(device, &second, &weight, &mut out, 1);
        let staged = stage_attended(device, &out, row_tiles - 1, (input, mods));
        closed = close_attended(device, staged, row_tiles - 1, &gain, closed);
    }
    closed
}

/// Copies compact row tile `from` to the rows `peer` owns.
fn own_rows(
    device: &mut Device,
    mut owned: OwnedTile,
    peer: usize,
    attended: &JoinedHeads,
    from: usize,
) -> OwnedTile {
    let rows = attended
        .view()
        .tile::<m![JoinedGroups / 16], 1, m![
            JoinedGroups / 16 = 1 # 160,
            JoinedGroups % 16,
            HeadSlot,
            { HeadCluster },
            Head / 32,
            Row,
            Head % 32
        ]>(from)
        .tile::<m![HeadSlot], 7, m![
            JoinedGroups / 16 = 1 # 160,
            JoinedGroups % 16,
            HeadSlot = 7 # 8,
            { HeadCluster },
            Head / 32,
            Row,
            Head % 32
        ]>(0);
    // SAFETY: `LocalAttended` is the seven heads by two clusters, and row groups keep their order.
    let into = unsafe {
        owned.view_mut().reshape::<Chip, m![
            Source,
            JoinedGroups % 16,
            HeadSlot = 7,
            { HeadCluster },
            Head / 32,
            Row,
            Head % 32
        ]>()
    }
    .tile::<m![Source], 1, m![
        Source = 1 #{!} 4,
        JoinedGroups % 16,
        HeadSlot = 7,
        { HeadCluster },
        Head / 32,
        Row,
        Head % 32
    ]>(peer);
    rows.to_hbm_view(&mut device.tdma, into);
    owned
}

fn load_attended(device: &mut Device, attended: &GatheredTile) -> OutRows {
    let act = Contramap::<OutRowsCopies, Tdma>::new().forward(device, attended);
    name_copies(act)
}

fn fill_attended(device: &mut Device, act: &OutRows, half: usize) -> OutRegister {
    let rows = act.view().tile::<m![Row / 8], 1, m![
        GroupTile % 8,
        LocalAttended % 224 / 32,
        Row / 8 = 1 # 2,
        Row % 8,
        LocalAttended % 32
    ]>(half);
    Contramap::<OutRegister, Direct<Sub>>::new().forward(device, rows)
}

/// A row tile's gate, shift and scale.
type AttendedParams = (RowsParam, RowsParam, RowsParam);

/// Row tile `tile` of the projection and of the block's input, in the slices of a row's
/// statistics, with the modulation that closes it.
fn stage_attended(
    device: &mut Device,
    out: &Parts,
    tile: usize,
    (input, mods): (&Hidden, &Modulation),
) -> (Rows, Rows, AttendedParams) {
    let params = (
        rows_param(device, mods, 2, tile),
        rows_param(device, mods, 3, tile),
        rows_param(device, mods, 4, tile),
    );
    let base = Contramap::<Rows, Tdma>::new().forward(device, (input, tile));
    let out = Contramap::<Rows, Tdma>::new().forward(device, out);
    (out, base, params)
}

/// Closes row tile `tile` of the residual with its projection, and norms it for the feed-forward.
fn close_attended(
    device: &mut Device,
    (out, base, (gate, shift, scale)): (Rows, Rows, AttendedParams),
    tile: usize,
    gain: &RowsParam,
    (mut residual, mut normed): (Hidden, Hidden),
) -> (Hidden, Hidden) {
    let gate = Contramap::<ParamRegister, Direct<Sub>>::new().forward(device, &gate);
    let sum = scale_add(device, &out, &gate, &base);
    residual = Contramap::<Hidden, Tdma>::new().forward(device, (residual, tile, &sum));
    let norm = rows_norm(device, &sum, gain);
    let (gain, bias) = fill_params(device, (&scale, &shift));
    let norm = ZipWith::<_, Rows, _>::new(main(), |row, (gain, bias)| {
        row.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gain)
            .vector_fp_binary(FpBinaryOp::AddF, bias)
    })
    .forward(device, (norm.view(), (&gain, &bias)));
    normed = Contramap::<Hidden, Tdma>::new().forward(device, (normed, tile, &norm));
    (residual, normed)
}

/// Projects a register of one half of every group's rows into that half of `into`.
fn project_half<S: M, In: AxisName, Chunk: Count>(
    device: &mut Device,
    register: &RowRegister<Chip, TileCluster, S, m![Row % 8], HalfGroups, In, Chunk>,
    weight: &Dm<TileCluster, S, Pair<m![Width % 672], Modulo<Symbol<In>, Chunk>>>,
    into: &mut Parts,
    half: usize,
) {
    let into = into
        .view_mut()
        .tile::<m![Row / 8], 1, m![Row / 8 = 1 #{!} 2, Row % 8, Width % 168]>(half);
    ProjectRows::<168>::new().forward(device, (register, weight, into));
}

/// Gated feed-forward, half of the intermediate features at a time.
fn feed_forward(
    device: &mut Device,
    weights: &BlockWeights,
    normed: &Hidden,
    mut residual: Hidden,
    mods: &Modulation,
    row_tiles: usize,
) -> Hidden {
    #[unroll]
    for half in 0..2 {
        let bands = row_tiles * const { GroupTile::SIZE / Band::SIZE };
        let weights_up = (&weights.gate_proj[half], &weights.up_proj[half]);
        let inter = gate_up(device, normed, weights_up, bands);
        let down_w =
            Contramap::<DownPanelCopies, Tdma>::new().forward(device, &weights.down_proj[half]);
        let down_w: DownPanel = name_copies(down_w);
        residual = add_down(device, &inter, &down_w, mods, residual, row_tiles);
    }
    residual
}

fn load_up(device: &mut Device, normed: &Hidden, band: usize) -> UpRows {
    let act = Contramap::<UpRowsCopies, Tdma>::new().forward(device, (normed, band));
    name_copies(act)
}

fn fill_up(device: &mut Device, act: &UpRows, half: usize) -> UpRegister {
    let rows = act.view().tile::<m![Row / 8], 1, m![
        Band,
        Row / 8 = 1 # 2,
        Row % 8,
        Width % 168
    ]>(half);
    Contramap::<UpRegister, Direct<Sub>>::new().forward(device, rows)
}

fn project_up(
    device: &mut Device,
    register: &UpRegister,
    weight: &UpPanel,
    into: &mut InterRows,
    half: usize,
) {
    let into = into
        .view_mut()
        .tile::<m![Row / 8], 1, m![Row / 8 = 1 #{!} 2, Row % 8, InterHalf % 112]>(half);
    ProjectRows::<112>::new().forward(device, (register, weight, into));
}

/// `silu(gate) * up`, half of the rows at a time: registers hold no more of `up`.
fn swiglu(device: &mut Device, gate: &InterRows, up: &InterRows) -> InterRows {
    type Half = m![Row / 8 = 1 # 2, Row % 8, InterHalf % 112];
    let mut gated = InterRows::new();
    #[unroll]
    for half in 0..2 {
        let up = up.view().tile::<m![Row / 8], 1, Half>(half);
        let up = Contramap::<InterRegister, Direct<Sub>>::new().forward(device, up);
        let into = gated
            .view_mut()
            .tile::<m![Row / 8], 1, m![Row / 8 = 1 #{!} 2, Row % 8, InterHalf % 112]>(half);
        ZipWith::<_, InterHalfRows, _>::new(main(), |gate, up| {
            silu(gate).vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), up)
        })
        .forward(
            device,
            (gate.view().tile::<m![Row / 8], 1, Half>(half), &up, into),
        );
    }
    gated
}

/// The gated intermediate features of every row band. A register fills under the
/// projections of the one before it, and the next tile starts before `Sub` gates this one.
fn gate_up(
    device: &mut Device,
    normed: &Hidden,
    (gate_w, up_w): (&UpWeight, &UpWeight),
    bands: usize,
) -> Intermediate {
    let mut inter = Intermediate::new();
    // The first gates need the first rows and one weight, so the other weight loads under them.
    let mut act = load_up(device, normed, 0);
    let mut first = fill_up(device, &act, 0);
    let gate_w = &Contramap::<UpPanel, Tdma>::new().forward(device, gate_w);
    let up_w = &Contramap::<UpPanel, Tdma>::new().forward(device, up_w);
    for pair in 0..bands / 2 {
        let (even, odd) = (2 * pair, 2 * pair + 1);
        let (mut gate, mut up) = (InterRows::new(), InterRows::new());
        project_up(device, &first, gate_w, &mut gate, 0);
        let odd_act = load_up(device, normed, odd);
        project_up(device, &first, up_w, &mut up, 0);
        let second = fill_up(device, &act, 1);
        project_up(device, &second, gate_w, &mut gate, 1);
        let third = fill_up(device, &odd_act, 0);
        project_up(device, &second, up_w, &mut up, 1);

        let (mut odd_gate, mut odd_up) = (InterRows::new(), InterRows::new());
        project_up(device, &third, gate_w, &mut odd_gate, 0);
        act = load_up(device, normed, odd + 1);
        let gated = swiglu(device, &gate, &up);
        inter = Contramap::<Intermediate, Tdma>::new().forward(device, (inter, even, &gated));
        project_up(device, &third, up_w, &mut odd_up, 0);
        let fourth = fill_up(device, &odd_act, 1);
        project_up(device, &fourth, gate_w, &mut odd_gate, 1);
        first = fill_up(device, &act, 0);
        project_up(device, &fourth, up_w, &mut odd_up, 1);
        let gated = swiglu(device, &odd_gate, &odd_up);
        inter = Contramap::<Intermediate, Tdma>::new().forward(device, (inter, odd, &gated));
    }
    for _ in 0..bands % 2 {
        let (mut gate, mut up) = (InterRows::new(), InterRows::new());
        project_up(device, &first, gate_w, &mut gate, 0);
        project_up(device, &first, up_w, &mut up, 0);
        let second = fill_up(device, &act, 1);
        project_up(device, &second, gate_w, &mut gate, 1);
        project_up(device, &second, up_w, &mut up, 1);
        let gated = swiglu(device, &gate, &up);
        inter = Contramap::<Intermediate, Tdma>::new().forward(device, (inter, bands - 1, &gated));
    }
    inter
}

fn load_down(device: &mut Device, inter: &Intermediate, tile: usize) -> DownRows {
    let act = Contramap::<DownRowsCopies, Tdma>::new().forward(device, (inter, tile));
    name_copies(act)
}

fn fill_down(device: &mut Device, act: &DownRows, half: usize) -> DownRegister {
    let rows = act.view().tile::<m![Row / 8], 1, m![
        GroupTile % 8,
        InterHalf % 224 / 112,
        Row / 8 = 1 # 2,
        Row % 8,
        InterHalf % 112
    ]>(half);
    Contramap::<DownRegister, Direct<Sub>>::new().forward(device, rows)
}

/// Adds the gated down projection of every row tile to the residual, staged as [`gate_up`] is.
fn add_down(
    device: &mut Device,
    inter: &Intermediate,
    weight: &DownPanel,
    mods: &Modulation,
    mut residual: Hidden,
    row_tiles: usize,
) -> Hidden {
    let load = |device: &mut Device, residual: &Hidden, tile: usize| -> (Parts, PartsParam) {
        let at = (tile.min(mods.1), 5);
        let gate = Contramap::<PartsParam, Tdma>::new().forward(device, (&mods.0, at));
        let base = Contramap::<Parts, Tdma>::new().forward(device, (residual, tile));
        (base, gate)
    };
    let close =
        |device: &mut Device, down: &Parts, (base, gate): &(Parts, PartsParam), residual, tile| {
            let gate = Contramap::<PartsParamRegister, Direct<Sub>>::new().forward(device, gate);
            let sum = scale_add(device, down, &gate, base);
            Contramap::<Hidden, Tdma>::new().forward(device, (residual, tile, &sum))
        };
    let mut act = load_down(device, inter, 0);
    let mut first = fill_down(device, &act, 0);
    for pair in 0..row_tiles / 2 {
        let (even, odd) = (2 * pair, 2 * pair + 1);
        let mut down = Parts::new();
        project_half(device, &first, weight, &mut down, 0);
        let odd_act = load_down(device, inter, odd);
        let second = fill_down(device, &act, 1);
        project_half(device, &second, weight, &mut down, 1);
        let base = load(device, &residual, even);
        let third = fill_down(device, &odd_act, 0);

        let mut odd_down = Parts::new();
        project_half(device, &third, weight, &mut odd_down, 0);
        act = load_down(device, inter, odd + 1);
        let fourth = fill_down(device, &odd_act, 1);
        residual = close(device, &down, &base, residual, even);
        project_half(device, &fourth, weight, &mut odd_down, 1);
        let base = load(device, &residual, odd);
        first = fill_down(device, &act, 0);
        residual = close(device, &odd_down, &base, residual, odd);
    }
    for _ in 0..row_tiles % 2 {
        let tile = row_tiles - 1;
        let mut down = Parts::new();
        project_half(device, &first, weight, &mut down, 0);
        let second = fill_down(device, &act, 1);
        project_half(device, &second, weight, &mut down, 1);
        let base = load(device, &residual, tile);
        residual = close(device, &down, &base, residual, tile);
    }
    residual
}

/// `rows * gate + base`. The streams turn every seven packets: each turn waits for the vector
/// engine, whose 32-line register cache holds the gate's 21 lines and a run beside them.
fn scale_add<S: M>(
    device: &mut Device,
    rows: &Dm<TileCluster, S, m![Row, Width % 168]>,
    gate: &Vrf<TileCluster, S, m![Width % 168]>,
    base: &Dm<TileCluster, S, m![Row, Width % 168]>,
) -> Dm<TileCluster, S, m![Row, Width % 168]> {
    ZipWith::<_, Dm<_, _, _>, _, Turns<m![Row, Width % 168 / 56], m![Width % 56 / 8]>>::new(
        main(),
        |pair, gate| {
            pair.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gate, ())
                .vector_fp_zip(FpBinaryOp::AddF)
        },
    )
    .forward(device, (rows.view(), base.view(), gate))
}
