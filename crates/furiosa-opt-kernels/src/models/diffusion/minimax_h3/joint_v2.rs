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
    vector::Silu as _,
};
use crate::tensor::map::ConstMapping;

pub mod host;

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

axes![
    ChipAxis = 4,
    Source = 4,
    LocalCap = 10240,
    LocalGroups = 640,
    PackedCap = 10496,
    JoinedCap = 40960,
    JoinedGroups = 2560,
    KeyCap = 43520,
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
    ValueSlot = 8,
    ValueLanes = 1024,
    ValuePair = 2,
    SplitLanes = 640,
    ClusterHeads = 7,
    Head = 128,
    Channel = 136,
    Ones = 8,
    LocalAttended = 1792,
    PaddedAttended = 2048,
    InterPair = 2,
    Band = 8,
    InterTile = 3584,
    InterHalf = 7168,
    QTile = 4096,
    QTail = 1024,
    HeadOne = 1,
    HeadQuad = 4,
    QSl = 8,
    QSub = 32,
    QRows = 16,
    KSpans = 17,
    KSpan = 2560,
    KSl = 32,
    KBlk = 80,
];

pub type Chip = m![ChipAxis];
type Hbm<E> = HbmTensor<bf16, Chip, E>;
type Dm<C, S, E> = DmTensor<bf16, Chip, C, S, E>;
type DmF32<C, S, E> = DmTensor<f32, Chip, C, S, E>;
type Vrf<C, S, E> = VrfTensor<f32, Chip, C, S, E>;
type Trf<C, S, L, E> = TrfTensor<bf16, Chip, C, S, L, E>;

type ClRep = m![2];
type ClLocalMod = m![LocalMod % 2688 / 1344];
type ClHeads = m![HeadPad / 8];
/// The half of a tile's, or a block's, row groups a cluster owns.
type ClTile = m![GroupTile / 8];
type ClBlock = m![GroupBlock / 4];

pub type CountHbm = HbmTensor<i32, Chip, m![1]>;
/// `Groups` of 16 rows by 32 parts of the features.
type RowsHbm<Groups> = Hbm<m![Groups, Width / 168, Row, Width % 168]>;
pub type HiddenHbm = RowsHbm<LocalGroups>;
/// Bytes of a chip's hidden rows.
pub const HIDDEN_BYTES: usize = LocalCap::SIZE * Width::SIZE * size_of::<bf16>();
/// One row tile of every chip, in the chips' order.
type WindowRows = RowsHbm<WindowGroups>;
/// Row tiles 0 and 1 of every chip.
type Windows = (WindowRows, WindowRows);
/// One row tile of every chip.
type WindowHbm = Hbm<m![ChipAxis, GroupTile, Width / 168, Row, Width % 168]>;
/// Four copies of the video's time features, then four of the audio's, with a one in column 2688,
/// where the modulation weights hold their bias.
pub type TimeHbm = Hbm<m![ModRows, Time]>;
/// The embedded video and audio timesteps, before their activation.
pub type EmbeddedTimeHbm = HbmTensor<f32, Chip, m![TimeStep, TimeFeatures]>;
/// Hidden rows a row at a time, as the stages around the blocks hold them.
pub type PackedHbm = Hbm<m![PackedCap, Width]>;
/// One for a row that holds a token and zero for a padding row, in every lane.
pub type KeepHbm = Hbm<m![LocalGroups, Row, Ones]>;
pub type RotHbm = Hbm<m![JoinedGroups, Row, Head % 64]>;
/// One per visible key and zero per padding key, for every query's softmax mass.
pub type VisibleHbm = Hbm<m![KSpans, KSl, Ones, KBlk]>;
type LocalModHbm = Hbm<m![ModRows, LocalMod / 2688, LocalMod % 2688]>;
type ModHbm = Hbm<m![ModRows, FullMod]>;
/// The modulation chunks of every row group of the leading row tiles, and of one all-video tile.
type ModTilesHbm = Hbm<m![SpanTile, ModChunks, GroupTile, Width]>;
/// Those tiles and the first all-video one, which stands for every later tile.
type Modulation = (ModTilesHbm, usize);
/// Heads 7 and 15 are padding: head `8 * c + s` is the head that cluster `c` attends in slot `s`.
type HeadsHbm<Groups> = Hbm<m![HeadPad, Groups, Row, Head]>;
/// Rows of a cluster's eight value slots in turned squares of eight rows by eight features.
type ValuesHbm = Hbm<
    m![
        ValueHalf,
        KeyGroups,
        Row / 8,
        ValueLanes / 8,
        Row % 8,
        ValueLanes % 8
    ],
>;
type SlotHbm<Rows> = Hbm<m![{ ClHeads }, HeadSlot, Rows, Head]>;
/// Slot 7 is padding, so a row's attended features are its leading 1792.
type JoinedHeadsHbm = Hbm<
    m![
        JoinedGroups,
        HeadSlot,
        { ClHeads },
        Head / 32,
        Row,
        Head % 32
    ],
>;
type JoinedAttnHbm = Hbm<m![JoinedGroups, PaddedAttended / 32, Row, PaddedAttended % 32]>;
/// One row tile of attended rows.
type AttendedTile = m![GroupTile, LocalAttended / 32, Row, LocalAttended % 32];
type OwnedTileHbm = Hbm<m![Source, { AttendedTile }]>;
/// One row tile of this chip from every source chip.
type ExchangedTileHbm = HbmTensor<bf16, m![Source], m![ChipAxis, { AttendedTile }]>;
type AttendedTileHbm = Hbm<m![Source, { AttendedTile }]>;
type InterHbm = Hbm<
    m![
        LocalGroups,
        InterPair,
        InterTile / 112,
        Row,
        InterTile % 112
    ],
>;
type InterHalfHbm = Hbm<m![LocalGroups, InterHalf / 112, Row, InterHalf % 112]>;

pub type AdalnWeightHbm = Hbm<
    m![
        LocalMod / 2688,
        { ClLocalMod },
        LocalMod % 1344 / 168,
        Time / 96,
        LocalMod % 168,
        Time % 96
    ],
>;
pub type NormWeightHbm = Hbm<m![Width]>;
/// The gains of the queries' and of the keys' norm.
pub type HeadNormWeightHbm = Hbm<m![QueryKey, Head]>;
pub type QkvWeightHbm = Hbm<m![JointLanes / 672, Width / 168, JointLanes % 672, Width % 168]>;
pub type OutWeightHbm = Hbm<
    m![
        Width / 672,
        Source,
        LocalAttended / 224,
        Width % 672,
        LocalAttended % 224
    ],
>;
pub type MlpUpWeightHbm = Hbm<
    m![
        InterPair,
        InterTile / 448,
        Width / 168,
        InterTile % 448,
        Width % 168
    ],
>;
pub type MlpDownWeightHbm = Hbm<m![Width / 672, InterHalf / 224, Width % 672, InterHalf % 224]>;

type AdalnSlice = m![LocalMod % 1344 / 168, Time / 96];
type TimeDm = Dm<ClRep, m![8, Time / 96], m![ModRows, Time % 96]>;
type TimeTrf = Trf<ClLocalMod, AdalnSlice, m![ModRows], Pair<m![1], m![Time % 96]>>;
type AdalnWeightDm = Dm<ClLocalMod, AdalnSlice, m![LocalMod % 168, Time % 96]>;
type LocalModDm = Dm<ClLocalMod, m![LocalMod % 1344 / 168, 32], m![ModRows, LocalMod % 168]>;

/// A row tile with its feature parts innermost, as a row's statistics reduce.
type RowsDm = Dm<ClTile, m![GroupTile % 8, Width / 168], m![Row, Width % 168]>;
/// A row tile with its row groups innermost, as a projection leaves it.
type PartsDm = Dm<ClTile, m![Width / 168, GroupTile % 8], m![Row, Width % 168]>;
type RowsGainDm = Dm<ClTile, m![GroupTile % 8, Width / 168], m![Width % 168]>;
type RowsParamBcastDm = Dm<ClRep, m![8, Width / 168], m![Width % 168]>;
type RowsParamDm = Dm<ClTile, m![GroupTile % 8, Width / 168], m![Width % 168]>;
type RowsMeanDm = DmF32<ClTile, m![GroupTile % 8, Width / 168], m![Row]>;
type RowsRootVrf = Vrf<ClTile, m![GroupTile % 8, Width / 168], m![Row]>;
type RowsKeepDm = Dm<ClTile, m![GroupTile % 8, 32], m![Row, Ones]>;
type RowsKeepVrf = Vrf<ClTile, m![GroupTile % 8, Width / 168], m![Row, 1 # 8]>;
type RowsGateVrf = Vrf<ClTile, m![GroupTile % 8, Width / 168], m![Width % 168]>;
type PartsParamDm = Dm<ClTile, m![Width / 168, GroupTile % 8], m![Width % 168]>;
type PartsGateVrf = Vrf<ClTile, m![Width / 168, GroupTile % 8], m![Width % 168]>;

/// Row groups of a block, eight rows each.
type BlockGroups = m![GroupBlock % 4, Row / 8];
type QkvSlice = m![JointLanes / 672, Width / 168];
type QkvActDm = Dm<ClBlock, m![8, Width / 168], m![GroupBlock % 4, Row, Width % 168]>;
type QkvAct = Dm<ClBlock, QkvSlice, m![GroupBlock % 4, Row, Width % 168]>;
type QkvRegister =
    RowRegister<Chip, ClBlock, QkvSlice, m![Row % 8], BlockGroups, Width, Broadcast<168>>;
type QkvWeightBcastDm = Dm<ClRep, QkvSlice, m![JointLanes % 672, Width % 168]>;
type QkvWeightDm = Dm<ClBlock, QkvSlice, m![JointLanes % 672, Width % 168]>;
/// A block's queries, keys and values, eight rows a slice: 32 parts of one whole head and 40
/// features of the split value heads.
type LanesDm = Dm<ClBlock, m![JointLanes / 168, { BlockGroups }], m![Row % 8, JointLanes % 168]>;
type PartSlice = m![QueryKey, HeadPad, { BlockGroups }];
type StripSlice = m![HeadPad, GroupTile % 8, Row / 8];
type ValueTileDm = Dm<
    m![ValueHalf],
    m![GroupTile, Row / 8, ValueLanes / 128],
    m![ValueLanes % 128 / 8, Row % 8, ValueLanes % 8],
>;
/// Whole heads of a row tile over all slices.
type StripDm = Dm<ClTile, StripSlice, m![Row % 8, Head]>;
type HeadNormBcastDm = Dm<ClRep, m![QueryKey, 128], m![Head]>;
type HeadNormDm = Dm<ClBlock, PartSlice, m![Head]>;
/// A block's lanes in turned squares of eight rows by eight features.
type TurnedLanesDm = Dm<ClBlock, PartSlice, m![Kept / 8, Row % 8, Kept % 8]>;
/// A block's whole heads, eight rows a slice.
type PartHeadsDm = Dm<ClBlock, PartSlice, m![Row % 8, Head]>;
type HeadMeanDm = DmF32<ClBlock, PartSlice, m![Row % 8]>;
type HeadNormVrf = Vrf<ClBlock, PartSlice, m![Head]>;
type HalfHead = m![Row % 8, Head / 64 = 1 # 2, Head % 64];
type HalfHeadsDm = Dm<ClBlock, PartSlice, m![Row % 8, Head % 64]>;
type AngleBcastDm = Dm<ClBlock, m![32, { BlockGroups }], m![Row % 8, Head % 64]>;
type AngleDm = Dm<ClBlock, PartSlice, m![Row % 8, Head % 64]>;
type AngleVrf = Vrf<ClBlock, PartSlice, m![Row % 8, Head % 64]>;

/// Row groups of eight in one half of every group's 16 rows.
type HalfGroups = m![GroupTile % 8];
type OutSlice = m![Width / 672, Source, LocalAttended / 224];
type OutActDm = Dm<ClTile, m![8, Source, LocalAttended / 224], OutActElem>;
type OutActElem = m![
    GroupTile % 8,
    LocalAttended % 224 / 32,
    Row,
    LocalAttended % 32
];
type OutAct = Dm<ClTile, OutSlice, OutActElem>;
type OutRegister =
    RowRegister<Chip, ClTile, OutSlice, m![Row % 8], HalfGroups, LocalAttended, Broadcast<224>>;
type OutWeightBcastDm = Dm<ClRep, OutSlice, m![Width % 672, LocalAttended % 224]>;
type OutWeightDm = Dm<ClTile, OutSlice, m![Width % 672, LocalAttended % 224]>;

type UpSlice = m![InterTile / 448, Width / 168];
/// The clusters project the same row band into a half of the pass's features each, so a pass loads
/// every weight once.
type UpActDm = Dm<ClRep, m![8, Width / 168], m![Band, Row, Width % 168]>;
type UpAct = Dm<m![InterPair], UpSlice, m![Band, Row, Width % 168]>;
type UpRegister =
    RowRegister<Chip, m![InterPair], UpSlice, m![Row % 8], m![Band], Width, Broadcast<168>>;
type UpWeightDm = Dm<m![InterPair], UpSlice, m![InterTile % 448, Width % 168]>;
type InterSlice = m![InterTile / 112, Band];
type InterDm = Dm<m![InterPair], InterSlice, m![Row, InterTile % 112]>;
type InterRowsDm = Dm<m![InterPair], InterSlice, m![Row % 8, InterTile % 112]>;
type InterVrf = Vrf<m![InterPair], InterSlice, m![Row % 8, InterTile % 112]>;

type DownSlice = m![Width / 672, InterHalf / 224];
type DownActDm = Dm<
    ClTile,
    m![8, InterHalf / 224],
    m![GroupTile % 8, InterHalf % 224 / 112, Row, InterHalf % 112],
>;
type DownAct =
    Dm<ClTile, DownSlice, m![GroupTile % 8, InterHalf % 224 / 112, Row, InterHalf % 112]>;
type DownRegister =
    RowRegister<Chip, ClTile, DownSlice, m![Row % 8], HalfGroups, InterHalf, Broadcast<224>>;
type DownWeightBcastDm = Dm<ClRep, DownSlice, m![Width % 672, InterHalf % 224]>;
type DownWeightDm = Dm<ClTile, DownSlice, m![Width % 672, InterHalf % 224]>;

type QHeadDm = Dm<ClHeads, Pair<m![QSl], m![QSub]>, m![QRows, Head]>;
type KeySlice = Pair<m![QSl], m![KSl]>;
type KeyDm = Dm<ClHeads, KeySlice, m![KBlk, Head]>;
type KTrf =
    Trf<ClHeads, KeySlice, m![KBlk % 8], m![KBlk / 16, Head / 16, KBlk % 16 / 8, Head % 16]>;
type SquaresDm = Dm<ClHeads, KeySlice, m![KBlk / 8, Head / 8, KBlk % 8, Head % 8]>;
type ValuesDm = Dm<ClHeads, KeySlice, m![Channel, KBlk]>;
type PaddedValuesDm = Dm<
    ClHeads,
    KeySlice,
    Pair<Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Bottom }>, Symbol<KBlk>>,
>;
type VTrf = Trf<ClHeads, KeySlice, m![Channel % 8], m![KBlk / 16, Channel / 8, KBlk % 16]>;
type ScoresDm = DmF32<ClHeads, KeySlice, m![QSub, QRows, KBlk]>;
type WeightsDm = Dm<ClHeads, KeySlice, m![QSub, QRows, KBlk]>;
type QuerySlice = Pair<m![QSl], m![QSub]>;
/// A value a query row, in the slices that own the rows.
type RowsF32Dm = DmF32<ClHeads, QuerySlice, m![QRows]>;
type RowsF32Vrf = Vrf<ClHeads, QuerySlice, m![QRows]>;
/// A value a query row, a copy in every key slice.
type SpreadF32Vrf = Vrf<ClHeads, Pair<m![QSl], m![32]>, m![QSub, QRows]>;
type SumsDm = DmF32<ClHeads, Pair<m![QSl], m![QSub]>, m![QRows, Channel]>;
type MassVrf = Vrf<ClHeads, QuerySlice, m![QRows, 1 # 8]>;
type MeanDm = Dm<ClHeads, Pair<m![QSl], m![QSub]>, m![QRows, Head]>;

/// One four-chip joint block.
#[device(chip = 4)]
pub fn h3_v2_prod(
    device: &mut Device,
    weights: &BlockWeights,
    request: &Request,
    input: &HiddenHbm,
    time: &TimeHbm,
) -> HiddenHbm {
    block_body(device, weights, request, input, time)
}

/// What one request fixes for all its blocks and steps.
#[derive(DeviceSend)]
pub struct Request {
    pub cos: RotHbm,
    pub sin: RotHbm,
    pub visible: VisibleHbm,
    pub keep: KeepHbm,
    /// Time features of no timestep, with the column that carries the bias.
    pub time: TimeHbm,
    /// Row groups of text that lead every chip's rows; the audio's follow.
    pub text_groups: CountHbm,
    pub local_rows: CountHbm,
    pub joined_rows: CountHbm,
}

/// Device-resident weights for one 4-chip joint transformer block.
#[derive(DeviceSend)]
pub struct BlockWeights {
    pub adaln: AdalnWeightHbm,
    pub norm1: NormWeightHbm,
    pub qkv_proj: QkvWeightHbm,
    pub qk_norm: HeadNormWeightHbm,
    pub out_proj: OutWeightHbm,
    pub norm2: NormWeightHbm,
    pub gate_proj: [MlpUpWeightHbm; 2],
    pub up_proj: [MlpUpWeightHbm; 2],
    pub down_proj: [MlpDownWeightHbm; 2],
}

/// Regroups a step's rows for the blocks, and activates its two timesteps.
#[device(chip = 4)]
pub fn h3_v2_enter(
    device: &mut Device,
    request: &Request,
    input: &PackedHbm,
    time: &EmbeddedTimeHbm,
) -> (HiddenHbm, TimeHbm) {
    let row_tiles = request
        .local_rows
        .extent::<m![LocalCap]>()
        .div_ceil(RowTile::SIZE);
    let time = activate_time(device, &request.time, time);
    let mut hidden = HiddenHbm::new();
    for tile in 0..row_tiles {
        // SAFETY: row tiles are contiguous.
        let rows: RowsDm = unsafe {
            input
                .view()
                .reshape::<Chip, m![PackedCap / 256, GroupTile, Row, Width]>()
        }
        .tile::<m![PackedCap / 256], 1, m![PackedCap / 256 = 1 # 41, GroupTile, Row, Width]>(tile)
        .to_dm(&mut device.tdma);
        hidden = Contramap::<HiddenHbm, Tdma>::new().forward(device, (hidden, tile, &rows));
    }
    (hidden, time)
}

/// Returns the last block's rows to the layout of the stages around the blocks.
#[device(chip = 4)]
pub fn h3_v2_leave(device: &mut Device, request: &Request, input: &HiddenHbm) -> PackedHbm {
    let row_tiles = request
        .local_rows
        .extent::<m![LocalCap]>()
        .div_ceil(RowTile::SIZE);
    let mut packed = PackedHbm::new();
    for tile in 0..row_tiles {
        let rows = Contramap::<RowsDm, Tdma>::new().forward(device, (input, tile));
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

fn activate_time(device: &mut Device, bias: &TimeHbm, time: &EmbeddedTimeHbm) -> TimeHbm {
    // SAFETY: the two names count the same rows and features.
    let time = unsafe {
        time.view()
            .reshape::<Chip, m![Timestep, { Symbol<super::embeddings::Time> }]>()
    };
    let active = Silu.forward(device, time);
    let mut rows = TimeHbm::new();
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
    input: &HiddenHbm,
    time: &TimeHbm,
) -> HiddenHbm {
    let live_joined_rows = request.joined_rows.extent::<m![JoinedCap]>();
    let row_tiles = request
        .local_rows
        .extent::<m![LocalCap]>()
        .div_ceil(RowTile::SIZE);
    let text_groups = request.text_groups.extent::<m![LocalGroups]>();
    let mods = device.scope("modulation", |d| modulation(d, weights, time, text_groups));
    // The projection weights land under the norms, which leave the data memory almost empty.
    let qkv = Contramap::<QkvWeightBcastDm, Tdma>::new().forward(device, &weights.qkv_proj);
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
    time: &TimeHbm,
    text_groups: usize,
) -> Modulation {
    let t_dm = Contramap::<TimeDm, Tdma>::new().forward(device, time);
    let t_trf = Contramap::<TimeTrf, Direct<Sub>>::new().forward(device, &t_dm);
    let mut mod_tiles = LocalModHbm::new();
    for tile in 0..const { LocalMod::SIZE / 2688 } {
        let w_adaln =
            Contramap::<AdalnWeightDm, Tdma>::new().forward(device, (&weights.adaln, tile));
        let mods = Fold::<{ Monoid::Sum }, Dot, LocalModDm, _>::new(Direct::<Main>::new(), Dot)
            .forward(device, (&t_trf, &w_adaln));
        mod_tiles =
            Contramap::<LocalModHbm, Tdma>::new().forward(device, (mod_tiles, (0, tile), &mods));
    }
    // SAFETY: the tiled local modulation is contiguous in row-major order.
    let mod_local: HbmTensor<bf16, Chip, m![ModRows, LocalMod]> = unsafe { mod_tiles.reshape() };
    let mods = Contramap::<ModHbm, AllGather<Tdma>>::new().forward(device, &mod_local);
    spread_groups(device, &mods, text_groups)
}

/// Copies the modulation of `step` and `modality` to the row groups `Run::SIZE * run..` of the
/// leading row tiles, `Run` of them.
fn copy_groups<Run: AxisName>(
    device: &mut Device,
    mods: &ModHbm,
    (step, modality): (usize, usize),
    tiles: &mut ModTilesHbm,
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
    // SAFETY: row groups are contiguous below every chunk.
    let to = unsafe {
        tiles.view_mut().reshape::<Chip, m![
            1,
            SpanTile,
            ModChunks,
            GroupTile / ({ Symbol<Run> }),
            GroupTile % ({ Symbol<Run> }),
            Width
        ]>()
    };
    let runs = const { GroupTile::SIZE / Run::SIZE };
    at(from, (step * const { 4 / Run::SIZE }, modality))
        .to_hbm_view(&mut device.tdma, at_mut(to, (run / runs, run % runs)));
}

/// The modulation of every row group of the tiles that hold text or audio, and of a video tile.
fn spread_groups(device: &mut Device, mods: &ModHbm, text_groups: usize) -> Modulation {
    const { assert!(MAX_TEXT_GROUPS + AUDIO_GROUPS <= (SpanTile::SIZE - 1) * GroupTile::SIZE) };
    let audio = text_groups.min(MAX_TEXT_GROUPS);
    let video_tile = (audio + AUDIO_GROUPS).div_ceil(GroupTile::SIZE);
    let mut tiles = ModTilesHbm::new();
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
) -> RowsParamDm {
    let at = (tile.min(*video_tile), chunk);
    Contramap::<RowsParamDm, Tdma>::new().forward(device, (mods, at))
}

fn rows_gain(device: &mut Device, gain: &NormWeightHbm) -> RowsGainDm {
    let gain = Contramap::<RowsParamBcastDm, Tdma>::new().forward(device, gain);
    // SAFETY: both clusters and all row groups hold the same copy.
    unsafe { gain.reshape() }
}

/// `1 / sqrt(square)` of each row, in registers.
fn inverse_roots<C: M, S: M, R: ConstMapping>(
    device: &mut Device,
    squares: &DmF32<C, S, R>,
) -> Vrf<C, S, R> {
    Map::<_, Vrf<C, S, R>, _>::new(sub(), |square| {
        square
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
    })
    .forward(device, squares.view())
}

/// Registers of a modulated norm: each row's inverse root mean square, then what every feature is
/// multiplied by and what is added to it.
type Modulated = (RowsRootVrf, RowsGateVrf, RowsGateVrf);

/// What takes `rows` to `norm(rows) * (1 + scale) + shift`. A slice holds one of a row's 32 parts.
fn fill_modulated(
    device: &mut Device,
    rows: &RowsDm,
    gain: &RowsGainDm,
    (scale, shift): (&RowsParamDm, &RowsParamDm),
) -> Modulated {
    let squares = Fold::<{ Monoid::Mean }, _, RowsMeanDm, _, m![Width % 168]>::new(main(), |x| {
        x.vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
    })
    .forward(device, (rows.view(), const { EPSILON / 32.0 }));
    let inverse = inverse_roots(device, &squares);
    let gain = Contramap::<RowsGateVrf, Direct<Sub>>::new().forward(device, gain);
    let gain = Map::<_, RowsGateVrf, _>::new(sub(), |scale| {
        scale
            .vector_fp_binary(FpBinaryOp::AddF, 1.0_f32)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gain)
    })
    .forward(device, scale.view());
    let bias = Contramap::<RowsGateVrf, Direct<Sub>>::new().forward(device, shift.view());
    (inverse, gain, bias)
}

/// Which rows of a row tile hold a token.
fn fill_keep(device: &mut Device, keep: &RowsKeepDm) -> RowsKeepVrf {
    let keep: Vrf<ClTile, m![GroupTile % 8, 32], m![Row, Ones]> =
        Contramap::<Vrf<_, _, _>, Direct<Sub>>::new().forward(device, keep);
    // SAFETY: every lane and every feature part holds the same copy.
    unsafe { keep.reshape() }
}

/// Normalizes every row tile. The exchanges of the first two run under the others, so both windows
/// are there when the projections start.
fn norm_input(
    device: &mut Device,
    (gain, keep, mods): (&NormWeightHbm, &KeepHbm, &Modulation),
    input: &HiddenHbm,
    row_tiles: usize,
) -> (HiddenHbm, Windows) {
    let gain = rows_gain(device, gain);
    let last = row_tiles - 1;
    let load = |device: &mut Device, tile: usize| {
        let shift = rows_param(device, mods, 0, tile);
        let scale = rows_param(device, mods, 1, tile);
        let keep = Contramap::<RowsKeepDm, Tdma>::new().forward(device, (keep, tile));
        let rows = Contramap::<RowsDm, Tdma>::new().forward(device, (input, tile));
        (rows, shift, scale, keep)
    };
    let norm = |device: &mut Device,
                (rows, shift, scale, keep): &(RowsDm, RowsParamDm, RowsParamDm, RowsKeepDm)|
     -> RowsDm {
        let keep = fill_keep(device, keep);
        let (inverse, gain, bias) = fill_modulated(device, rows, &gain, (scale, shift));
        // The third product takes a second command: the vector engine multiplies twice before a sum.
        let scaled = ZipWith::<_, RowsDm, _>::new(main(), |x, (inverse, gain)| {
            x.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
        })
        .forward(device, (rows.view(), (&inverse, &gain)));
        ZipWith::<_, RowsDm, _>::new(main(), |x, (bias, keep)| {
            x.vector_fp_binary(FpBinaryOp::AddF, bias)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), keep)
        })
        .forward(device, (scaled.view(), (&bias, &keep)))
    };
    let store = |device: &mut Device, normed: HiddenHbm, tile: usize, rows: &RowsDm| {
        Contramap::<HiddenHbm, Tdma>::new().forward(device, (normed, tile, rows))
    };
    // The rows of an early exchange lie in a buffer of their own, which no later store touches.
    let exchange = |device: &mut Device, rows: &RowsDm| -> WindowRows {
        let alone = RowsHbm::<GroupTile>::new();
        let alone = Contramap::<RowsHbm<GroupTile>, Tdma>::new().forward(device, (alone, 0, rows));
        gather_window(device, &alone, 0)
    };
    let first = load(device, 0);
    let first = norm(device, &first);
    let normed = store(device, HiddenHbm::new(), 0, &first);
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
    normed: &RowsHbm<Groups>,
    tile: usize,
) -> WindowRows {
    let window = TileWindow::<{ GroupTile::SIZE }>(tile);
    let window = Contramap::<WindowHbm, AllGather<Pdma>>::new().forward(device, (normed, window));
    // SAFETY: `WindowGroups == ChipAxis * GroupTile` in contiguous order.
    unsafe { window.reshape() }
}

/// Gathers the normed rows and projects them into compact queries, keys and values. Padding keys
/// up to an odd number of spans repeat row tile 0 with zero values, so no row maximum moves.
fn project_heads(
    device: &mut Device,
    (weight, gain): (QkvWeightBcastDm, &HeadNormWeightHbm),
    (normed, windows): (&HiddenHbm, Windows),
    rotation: (&RotHbm, &RotHbm),
    (row_tiles, live_joined_rows): (usize, usize),
) -> (SlotHbm<JoinedCap>, SlotHbm<KeyCap>, ValuesHbm) {
    // SAFETY: both clusters hold the same copy.
    let weight: QkvWeightDm = unsafe { weight.reshape() };
    let gain = Contramap::<HeadNormBcastDm, Tdma>::new().forward(device, gain);
    // SAFETY: every slice of the queries, and of the keys, holds the same copy.
    let gain: HeadNormDm = unsafe { gain.reshape() };
    let mut heads = (HeadsHbm::new(), HeadsHbm::new(), ValuesHbm::new());
    let operands = (&weight, &gain, rotation);
    let last = row_tiles - 1;
    let (mut even, mut odd) = windows;
    let mut carried = (
        load_block(device, &even, 0),
        load_block(device, &even, 1),
        Zero::<LanesDm>::new().forward(device, ()),
        Zero::<PartHeadsDm>::new().forward(device, ()),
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
    let pad_value = Zero::<ValueTileDm>::new().forward(device, ());
    for pad in 0..spans * const { KSpan::SIZE / RowTile::SIZE } - tiles {
        let to = InnerTile::<{ GroupTile::SIZE }>(tiles + pad);
        key = Contramap::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (key, to, &pad_key));
        value = Contramap::<ValuesHbm, Tdma>::new().forward(device, (value, to, &pad_value));
    }
    // SAFETY: slot `s` of cluster `c` is head `8 * c + s`, and groups of 16 rows are contiguous.
    unsafe { (query.reshape(), key.reshape(), value) }
}

type Heads = (HeadsHbm<JoinedGroups>, HeadsHbm<KeyGroups>, ValuesHbm);

type QkvOperands<'a> = (&'a QkvWeightDm, &'a HeadNormDm, (&'a RotHbm, &'a RotHbm));

fn load_block(device: &mut Device, rows: &WindowRows, block: usize) -> QkvAct {
    let act = Contramap::<QkvActDm, Tdma>::new().forward(device, (rows, block));
    // SAFETY: all eight output groups hold the same copy.
    unsafe { act.reshape() }
}

/// The cosines and sines of row block `block`, in the slices of every head.
fn fill_angles(
    device: &mut Device,
    (cos, sin): (&RotHbm, &RotHbm),
    block: usize,
) -> (AngleVrf, AngleVrf) {
    let load = |device: &mut Device, table: &RotHbm| -> AngleDm {
        let angle = Contramap::<AngleBcastDm, Tdma>::new().forward(device, (table, block));
        // SAFETY: every head's slices hold the same copy.
        unsafe { angle.reshape() }
    };
    let cos = load(device, cos);
    let sin = load(device, sin);
    (
        Contramap::<AngleVrf, Direct<Sub>>::new().forward(device, &cos),
        Contramap::<AngleVrf, Direct<Sub>>::new().forward(device, &sin),
    )
}

fn project_block(device: &mut Device, register: &QkvRegister, weight: &QkvWeightDm) -> LanesDm {
    let mut lanes = LanesDm::new();
    ProjectRows::<168>::new().forward(device, (register, weight, lanes.view_mut()));
    lanes
}

/// Eight row groups of a cluster's value `Lanes`, in turned squares.
type ValueBlock<Lanes> = m![
    ValueHalf,
    KeyGroups / 8 = 1 #{!} 340,
    GroupBlock,
    Row / 8,
    { Lanes },
    Row % 8,
    ValueLanes % 8
];

fn value_block(
    value: &mut ValuesHbm,
    block: usize,
) -> HbmTensorViewMut<'_, bf16, Chip, ValueBlock<m![ValueLanes / 8]>> {
    // SAFETY: blocks of eight row groups are contiguous.
    unsafe {
        value.view_mut().reshape::<Chip, m![
            ValueHalf,
            KeyGroups / 8,
            GroupBlock,
            Row / 8,
            ValueLanes / 8,
            Row % 8,
            ValueLanes % 8
        ]>()
    }
    .tile::<m![KeyGroups / 8], 1, ValueBlock<m![ValueLanes / 8]>>(block)
}

/// Packs a block's heads, and stores its values in turned squares of eight rows by eight features.
/// Padding head 7 of each cluster's queries and keys holds a whole value head.
fn turn_block(
    device: &mut Device,
    lanes: &LanesDm,
    block: usize,
    value: &mut ValuesHbm,
) -> PartHeadsDm {
    // SAFETY: `JointLanes == QueryKey * HeadPad * Kept` in the same order.
    let lanes = unsafe {
        lanes
            .view()
            .reshape::<Chip, ClBlock, PartSlice, m![Row % 8, Kept]>()
    };
    let whole = lanes
        .clone()
        .tile::<m![Kept], 128, m![Row % 8, Kept = 128 # 168]>(0);
    // SAFETY: the leading 128 features of a part are one head.
    let whole = unsafe { whole.reshape::<Chip, ClBlock, PartSlice, m![Row % 8, Head # 168]>() };
    // `Sub` packs the heads and turns the lanes beside a projection, so each slice's share of a
    // stored head is one run.
    let heads = Contramap::<PartHeadsDm, Direct<Sub>>::new().forward(device, whole);
    let lanes = Contramap::<TurnedLanesDm, Direct<Sub>>::new().forward(device, lanes);
    let split = lanes
        .view()
        .tile::<m![Kept / 8], 5, m![Kept / 8 = 5 # 21, Row % 8, Kept % 8]>(16);
    // SAFETY: the trailing 40 features of a cluster's 16 parts are its first five value heads.
    let split = unsafe {
        split.reshape::<Chip, ClBlock, m![ValueHalf, SplitLanes / 40, { BlockGroups }], m![
            SplitLanes % 40 / 8 # 21,
            Row % 8,
            SplitLanes % 8
        ]>()
    };
    let to = value_block(value, block)
        .tile::<m![ValueLanes / 8], 80, ValueBlock<m![ValueLanes / 8 = 80 #{!} 128]>>(0);
    // SAFETY: the first five slots are `SplitLanes`.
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
        whole.reshape::<Chip, ClBlock, m![ValueHalf, ValuePair, 1 # 8, { BlockGroups }], m![
            Head / 8 # 21,
            Row % 8,
            Head % 8
        ]>()
    };
    let to = value_block(value, block)
        .tile::<m![ValueLanes / 8], 32, ValueBlock<m![ValueLanes / 8 = 32 #{!} 128]>>(80);
    // SAFETY: the next two slots are the pair.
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
    heads: &PartHeadsDm,
    block: usize,
    (query, key, _): &mut Heads,
) {
    store_part(device, heads, 0, query, block);
    store_part(device, heads, 1, key, block);
}

fn store_part<Groups: AxisName>(
    device: &mut Device,
    heads: &PartHeadsDm,
    part: usize,
    into: &mut HeadsHbm<Groups>,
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
type Carried = (QkvAct, QkvAct, LanesDm, PartHeadsDm);

/// A block under projection, and the one before it with what its rotation takes.
struct Step {
    register: QkvRegister,
    projected: LanesDm,
    heads: PartHeadsDm,
    angles: (AngleVrf, AngleVrf),
}

/// Projects a block from `register`. Beside it, `Sub` fills the idle register bank with the rows
/// `act` and packs the lanes of block `block`, the one before: its rotation waits for the end of
/// this projection, whose sums hold the vector engine. The rotated heads of the block before that
/// store under this projection, which then need not wait for their buffer.
fn start_step(
    device: &mut Device,
    (register, act): (&QkvRegister, &QkvAct),
    (lanes, turned): &(LanesDm, PartHeadsDm),
    (block, turned_block): (usize, usize),
    (weight, _, rotation): QkvOperands,
    heads: &mut Heads,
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
) -> (QkvRegister, QkvAct, (LanesDm, PartHeadsDm)) {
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
    heads: &mut Heads,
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
    heads: &mut Heads,
) -> Carried {
    let (register, first, done) = finish_step(device, opened, (next, 0), operands);
    let blocks = (window_block(window, 8), window_block(window, 7));
    let step = start_step(device, (&register, &first), &done, blocks, operands, heads);
    let (_, second, (lanes, turned)) = finish_step(device, step, (next, 1), operands);
    (first, second, lanes, turned)
}

fn load_strip<Groups: AxisName>(
    device: &mut Device,
    heads: &HeadsHbm<Groups>,
    tile: usize,
) -> StripDm {
    let strip = InnerTile::<{ GroupTile::SIZE }>(tile);
    Contramap::<StripDm, Tdma>::new().forward(device, (heads, strip))
}

/// Normalizes a block's heads and rotates them by their rows' angles: `low * cos - high * sin` of a
/// head's halves, then `low * sin + high * cos`.
fn rotate_heads(
    device: &mut Device,
    raw: &PartHeadsDm,
    gain: &HeadNormDm,
    (cos, sin): &(AngleVrf, AngleVrf),
) -> PartHeadsDm {
    let squares = Fold::<{ Monoid::Mean }, _, HeadMeanDm, _, m![Head]>::new(main(), |x| {
        x.vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
    })
    .forward(device, (raw.view(), EPSILON));
    let inverse = inverse_roots(device, &squares);
    let gain = Contramap::<HeadNormVrf, Direct<Sub>>::new().forward(device, gain);
    let heads = ZipWith::<_, PartHeadsDm, _>::new(main(), |x, (inverse, gain)| {
        x.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
    })
    .forward(device, (raw.view(), (&inverse, &gain)));
    let mut turned = PartHeadsDm::new();
    let mut turn = |op: FpBinaryOp, by: (&AngleVrf, &AngleVrf), half: usize| {
        let part = |half: usize| heads.view().tile::<m![Head / 64], 1, HalfHead>(half);
        let into = turned
            .view_mut()
            .tile::<m![Head / 64], 1, m![Row % 8, Head / 64 = 1 #{!} 2, Head % 64]>(half);
        ZipWith::<_, HalfHeadsDm, _, Turns<m![Row % 8, Head % 64 / 8]>>::new(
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

/// Query rows of a head in a tile that holds `Slots` head slots.
#[derive(Clone, Debug)]
struct TileRows<Slots>(PhantomData<Slots>);

impl<Slots: AxisName> AxisName for TileRows<Slots> {
    const NAME: Ident = Ident::new("TileRows");
    const SIZE: usize = QTile::SIZE / Slots::SIZE;
}

/// Row groups of those.
#[derive(Clone, Debug)]
struct TileGroups<Slots>(PhantomData<Slots>);

impl<Slots: AxisName> AxisName for TileGroups<Slots> {
    const NAME: Ident = Ident::new("TileGroups");
    const SIZE: usize = TileRows::<Slots>::SIZE / Row::SIZE;
}

/// The query tiles of a cluster's head slots, `Slots` slots at a time: one with whole query tiles,
/// or four with a query tail each. A tile attends one key span of its heads at a time, in `Copies`
/// of it.
struct Lane<'a, Slots, Copies> {
    query: &'a SlotHbm<JoinedCap>,
    key: &'a SlotHbm<KeyCap>,
    value: &'a ValuesHbm,
    visible: &'a VisibleHbm,
    /// The row maximum of no rows.
    floor: &'a RowsF32Dm,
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
        mut attended: JoinedHeadsHbm,
    ) -> JoinedHeadsHbm {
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
    fn start(&self, device: &mut Device, queries: &QHeadDm) -> Scored {
        let key = self.keys(device, (0, 0));
        let key = fill_key(device, key);
        let scores = score_span(device, queries, &key);
        let next_key = self.keys(device, (0, 1));
        let next = self.values(device, (0, 0));
        let previous = Contramap::<RowsF32Vrf, Direct<Sub>>::new().forward(device, self.floor);
        let sums = Zero::<SumsDm>::new().forward(device, ());
        let peak = raise_peak(device, &scores, &previous);
        let key = fill_key(device, next_key);
        let values = stage_values(device, next);
        let values = Contramap::<VTrf, Direct<Sub>>::new().forward(device, &values);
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
        queries: &QHeadDm,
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
        queries: &QHeadDm,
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
        queries: &QHeadDm,
        scored: &Scored,
    ) -> Scored {
        // A load waits for all that `Main` was given before it: here the row maximum, not a score.
        let next_key = self.keys(device, key);
        let next = self.values(device, values);
        // `Main` has time under the exponential, and the engine is free until that starts.
        let factor = ZipWith::<_, RowsF32Dm, _>::new(main(), |peak, previous: &RowsF32Vrf| {
            peak.vector_fp_binary(FpBinaryOp::SubF, previous)
                .vector_fp_unary(FpUnaryOp::NegExp)
        })
        .forward(device, (scored.peak.view(), &scored.previous));
        let scores = score_span(device, queries, &scored.key);
        let weights = weigh_span(device, &scored.scores, &scored.peak);
        let product = Fold::<{ Monoid::Sum }, Dot, SumsDm, _>::new(Direct::<Main>::new(), Dot)
            .forward(device, (&weights, &scored.values));
        let peak = if LAST { self.floor } else { &scored.peak };
        let previous = Contramap::<RowsF32Vrf, Direct<Sub>>::new().forward(device, peak);
        let factor = Contramap::<RowsF32Vrf, Direct<Sub>>::new().forward(device, &factor);
        let key = fill_key(device, next_key);
        let values = stage_values(device, next);
        let sums = ZipWith::<_, SumsDm, _, Turns<m![QRows / 8, Channel / 8], m![QRows % 8]>>::new(
            main(),
            |pair, factor: &RowsF32Vrf| {
                pair.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), factor, ())
                    .vector_fp_zip(FpBinaryOp::AddF)
            },
        )
        .forward(device, (scored.sums.view(), product.view(), &factor));
        let peak = raise_peak(device, &scores, &previous);
        // The contraction no longer reads its bank.
        let values = Contramap::<VTrf, Direct<Sub>>::new().forward(device, &values);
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

    fn queries(&self, device: &mut Device, tile: usize) -> QHeadDm {
        // SAFETY: rows are contiguous below every head.
        let rows = unsafe {
            self.query.view().reshape::<Chip, m![
                { ClHeads },
                HeadSlot / ({ Symbol<Slots> }),
                HeadSlot % ({ Symbol<Slots> }),
                JoinedCap / ({ Symbol<TileRows<Slots>> }),
                JoinedCap % ({ Symbol<TileRows<Slots>> }),
                Head
            ]>()
        };
        let tile = Contramap::<
            Dm<
                ClHeads,
                m![
                    HeadSlot % ({ Symbol<Slots> }),
                    JoinedCap % ({ Symbol<TileRows<Slots>> }) / 16
                ],
                m![JoinedCap % 16, Head],
            >,
            Tdma,
        >::new()
        .forward(device, at(rows, self.place(tile)));
        // SAFETY: `QSl * QSub * QRows` rows follow in order.
        unsafe { tile.reshape() }
    }

    /// Key span `k` of the heads of `tile`, a copy for each query slice group.
    fn keys(&self, device: &mut Device, (tile, k): (usize, usize)) -> KeyDm {
        // SAFETY: rows are contiguous below every head.
        let spans = unsafe {
            self.key.view().reshape::<Chip, m![
                { ClHeads },
                HeadSlot / ({ Symbol<Slots> }),
                HeadSlot % ({ Symbol<Slots> }),
                KSpans,
                KSpan,
                Head
            ]>()
        };
        let span = Contramap::<
            Dm<
                ClHeads,
                m![HeadSlot % ({ Symbol<Slots> }), { Copies }, KSpan / 80],
                m![KSpan % 80, Head],
            >,
            Tdma,
        >::new()
        .forward(device, at(spans, (self.place(tile).0, k % KSpans::SIZE)));
        // SAFETY: the slots and their copies match `QSl`, and `KSpan == KSl * KBlk`.
        unsafe { span.reshape() }
    }

    /// Value span `k` of the heads of `tile`, and its channels' place above eight copies of its
    /// visibility.
    fn values(&self, device: &mut Device, (tile, k): (usize, usize)) -> (SquaresDm, ValuesDm) {
        // SAFETY: rows of a cluster's slots are contiguous.
        let spans = unsafe {
            self.value.view().reshape::<Chip, m![
                ValueHalf,
                KSpans,
                KSpan / 8,
                ValueSlot / ({ Symbol<Slots> }),
                ValueSlot % ({ Symbol<Slots> }),
                Head / 8,
                KSpan % 8,
                Head % 8
            ]>()
        };
        let span = Contramap::<
            Dm<
                m![ValueHalf],
                m![ValueSlot % ({ Symbol<Slots> }), { Copies }, KSpan / 80],
                m![KSpan % 80 / 8, Head / 8, KSpan % 8, Head % 8],
            >,
            Tdma,
        >::new()
        .forward(device, at(spans, (k % KSpans::SIZE, self.place(tile).0)));
        // SAFETY: the slots and their copies match `QSl`, and `KSpan == KSl * KBlk`.
        let span: SquaresDm = unsafe { span.reshape() };
        let mut staged = ValuesDm::new();
        let ones = staged
            .view_mut()
            .tile::<m![Channel], 8, m![Channel = 8 #{!} Channel, KBlk]>(Head::SIZE);
        // SAFETY: trailing 8 channels hold one visibility copy per query slice group.
        let ones = unsafe {
            ones.reshape::<Chip, ClRep, m![8, KSl], Pair<
                Padding<Symbol<Ones>, Symbol<Channel>, { PaddingKind::Bottom }>,
                Symbol<KBlk>,
            >>()
        };
        self.visible
            .view()
            .tile::<m![KSpans], 1, m![KSpans = 1 # KSpans, KSl, Ones, KBlk]>(k)
            .to_dm_view(&mut device.tdma, ones);
        (span, staged)
    }

    /// Stores the means of `tile`, whose sums the step after its last span clears.
    fn store(
        &self,
        device: &mut Device,
        tile: usize,
        ended: &Scored,
        mut into: JoinedHeadsHbm,
    ) -> JoinedHeadsHbm {
        let means = mean_of(device, &ended.sums);
        // SAFETY: `QRows == Row`, and the tile's slots and row groups lie over the slices in order.
        let means: Dm<ClHeads, TileSlice<Slots>, m![Row, Head]> = unsafe { means.reshape() };
        // Turned to 32 features by row, a slice's store is one run.
        let means = Contramap::<Dm<_, _, m![Head / 32, Row, Head % 32]>, Direct<Sub>>::new()
            .forward(device, means.view());
        // SAFETY: row groups and head slots are contiguous.
        let to = unsafe {
            into.view_mut().reshape::<Chip, m![
                1,
                JoinedGroups / ({ Symbol<TileGroups<Slots>> }),
                JoinedGroups % ({ Symbol<TileGroups<Slots>> }),
                HeadSlot / ({ Symbol<Slots> }),
                HeadSlot % ({ Symbol<Slots> }),
                { ClHeads },
                Head / 32,
                Row,
                Head % 32
            ]>()
        };
        // Slot `h` of cluster `c` leaves as attended head `2 * h + c`.
        let (group, rows) = self.place(tile);
        means
            .view()
            .to_hbm_view(&mut device.tdma, at_mut(to, (rows, group)));
        into
    }
}

/// The slices of a tile's rows, by head slot and row group.
type TileSlice<Slots> =
    m![HeadSlot % ({ Symbol<Slots> }), JoinedGroups % ({ Symbol<TileGroups<Slots>> })];

fn fill_key(device: &mut Device, key: KeyDm) -> KTrf {
    Contramap::<KTrf, Direct<Sub>>::new().forward(device, &key)
}

/// Unscaled scores of a query tile against one key span.
fn score_span(device: &mut Device, query: &QHeadDm, key: &KTrf) -> ScoresDm {
    Fold::<{ Monoid::Sum }, Dot, ScoresDm, _>::new(Switch::<Main>::new(), Dot)
        .forward(device, (query, key))
}

fn stage_values(device: &mut Device, (span, mut staged): (SquaresDm, ValuesDm)) -> ValuesDm {
    let head = staged
        .view_mut()
        .tile::<m![Channel], 128, m![Channel = 128 #{!} Channel, KBlk]>(0);
    // SAFETY: leading 128 channels of `Channel = 136` hold the value head.
    let head = unsafe {
        head.reshape::<Chip, ClHeads, KeySlice, Pair<
            Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Bottom }>,
            Symbol<KBlk>,
        >>()
    };
    Contramap::<PaddedValuesDm, Direct<Sub>>::new().forward(device, (span.view(), head));
    staged
}

/// Weighs a span under its raised maximum `peak`.
fn weigh_span(device: &mut Device, scores: &ScoresDm, peak: &RowsF32Dm) -> WeightsDm {
    let spread = Contramap::<SpreadF32Vrf, Switch<Sub>>::new().forward(device, peak);
    // SAFETY: every key slice of a query group holds the same copy.
    let spread: Vrf<ClHeads, KeySlice, m![QSub, QRows]> = unsafe { spread.reshape() };
    ZipWith::<_, WeightsDm, _>::new(sub(), |score, peak: &Vrf<_, _, _>| {
        let by = (peak, const { -SCALE });
        score
            .vector_fp_ternary_with_mode(FpTernaryOp::FmaF, TernaryArgMode::Mode021, by)
            .vector_fp_unary(FpUnaryOp::NegExp)
    })
    .forward(device, (scores.view(), &spread))
}

fn raise_peak(device: &mut Device, scores: &ScoresDm, previous: &RowsF32Vrf) -> RowsF32Dm {
    Fold::<{ Monoid::Max }, _, RowsF32Dm, _, Across<m![QSub], KBlk>>::new(main(), |score| {
        score.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), SCALE)
    })
    .forward(device, (scores.view(), previous))
}

/// Key spans that hold `rows` keys: an odd number, and at least the three a tile's steps take.
fn key_spans(rows: usize) -> usize {
    (rows.div_ceil(KSpan::SIZE) / 2).max(1) * 2 + 1
}

/// Exact online softmax over an odd number of key spans.
fn attend(
    device: &mut Device,
    (query, key, value): (&SlotHbm<JoinedCap>, &SlotHbm<KeyCap>, &ValuesHbm),
    visible: &VisibleHbm,
    live_joined_rows: usize,
) -> JoinedAttnHbm {
    let attended = JoinedHeadsHbm::new();
    let spans = key_spans(live_joined_rows);
    let tails = live_joined_rows.div_ceil(QTail::SIZE);
    let mut floor = RowsF32Dm::new();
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
        first: (tails / 4 * 4).min(const { JoinedCap::SIZE / QTail::SIZE - 1 }),
        layout: PhantomData,
    };
    let count = tails % 4 * Lane::<HeadQuad, m![2]>::GROUPS;
    let attended = quads.attend(device, spans, count, attended);
    // SAFETY: `PaddedAttended == HeadSlot * 2 * Head`, 32 features at a time in both.
    unsafe { attended.reshape() }
}

/// A scored key span, and what the next one starts from.
struct Scored {
    scores: ScoresDm,
    values: VTrf,
    /// The row maximum before this span, in registers, and with it.
    previous: RowsF32Vrf,
    peak: RowsF32Dm,
    /// The value sums before this span.
    sums: SumsDm,
    /// The register of the next span's keys.
    key: KTrf,
}

/// Weighted value sums over the visible softmax mass in their trailing channels.
fn mean_of(device: &mut Device, sums: &SumsDm) -> MeanDm {
    let ones = sums
        .view()
        .tile::<m![Channel], 8, m![QRows, Channel = 8 # Channel]>(Head::SIZE);
    // SAFETY: trailing 8 channels hold the replicated per-row softmax mass.
    let mass = unsafe {
        ones.reshape::<Chip, ClHeads, Pair<m![QSl], m![QSub]>, m![QRows, [1 # 8] # Channel]>()
    };
    let mass = Contramap::<MassVrf, Direct<Sub>>::new().forward(device, mass);
    let values = sums
        .view()
        .tile::<m![Channel], 128, m![QRows, Channel = 128 # Channel]>(0);
    // SAFETY: leading 128 channels hold the weighted value sums.
    let values = unsafe {
        values.reshape::<Chip, ClHeads, Pair<m![QSl], m![QSub]>, Pair<
            Symbol<QRows>,
            Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Top }>,
        >>()
    };
    ZipWith::<_, MeanDm, _>::new(sub(), |sum, mass: &Vrf<_, _, _>| sum.vector_fp_div(mass))
        .forward(device, (values, &mass))
}

/// Returns every chip's attended rows to their owner, projects them, and closes the residual
/// and the second normalization.
fn project_attended(
    device: &mut Device,
    weights: &BlockWeights,
    attended: &JoinedAttnHbm,
    input: &HiddenHbm,
    mods: &Modulation,
    row_tiles: usize,
) -> (HiddenHbm, HiddenHbm) {
    let gain = rows_gain(device, &weights.norm2);
    let weight = Contramap::<OutWeightBcastDm, Tdma>::new().forward(device, &weights.out_proj);
    // SAFETY: both clusters hold the same copy.
    let weight: OutWeightDm = unsafe { weight.reshape() };

    let mut closed = (HiddenHbm::new(), HiddenHbm::new());
    let last = row_tiles - 1;
    let own = |device: &mut Device, tile: usize| {
        let mut owned = OwnedTileHbm::new();
        for peer in 0..Source::SIZE {
            let from = peer * row_tiles + tile.min(last);
            owned = own_rows(device, owned, peer, attended, from);
        }
        owned
    };
    let exchange = |device: &mut Device, owned: &OwnedTileHbm| -> AttendedTileHbm {
        let tile = Contramap::<ExchangedTileHbm, AllToAll<Pdma>>::new().forward(device, owned);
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
        let mut out = PartsDm::new();
        project_half(device, &register, &weight, &mut out, 0);
        let even_window = exchange(device, &even_owned);
        let odd_owned = own(device, odd + 2);
        let odd_act = load_attended(device, &odd_window);
        let second = fill_attended(device, &act, 1);
        project_half(device, &second, &weight, &mut out, 1);
        let third = fill_attended(device, &odd_act, 0);

        let mut odd_out = PartsDm::new();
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
        let mut out = PartsDm::new();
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
    mut owned: OwnedTileHbm,
    peer: usize,
    attended: &JoinedAttnHbm,
    from: usize,
) -> OwnedTileHbm {
    // SAFETY: row tiles are contiguous.
    let rows = unsafe {
        attended.view().reshape::<Chip, m![
            JoinedGroups / 16,
            JoinedGroups % 16,
            PaddedAttended / 32,
            Row,
            PaddedAttended % 32
        ]>()
    }
    .tile::<m![JoinedGroups / 16], 1, m![
        JoinedGroups / 16 = 1 # 160,
        JoinedGroups % 16,
        PaddedAttended / 32,
        Row,
        PaddedAttended % 32
    ]>(from)
    .tile::<m![PaddedAttended / 32], 56, m![
        JoinedGroups / 16 = 1 # 160,
        JoinedGroups % 16,
        PaddedAttended / 32 = 56 # 64,
        Row,
        PaddedAttended % 32
    ]>(0);
    // SAFETY: the copied rows keep the source row and feature names.
    let into = unsafe {
        owned.view_mut().reshape::<Chip, m![
            Source,
            JoinedGroups % 16,
            PaddedAttended / 32 = 56,
            Row,
            PaddedAttended % 32
        ]>()
    }
    .tile::<m![Source], 1, m![
        Source = 1 #{!} 4,
        JoinedGroups % 16,
        PaddedAttended / 32 = 56,
        Row,
        PaddedAttended % 32
    ]>(peer);
    rows.to_hbm_view(&mut device.tdma, into);
    owned
}

fn load_attended(device: &mut Device, attended: &AttendedTileHbm) -> OutAct {
    let act = Contramap::<OutActDm, Tdma>::new().forward(device, attended);
    // SAFETY: all eight output groups hold the same copy.
    unsafe { act.reshape() }
}

fn fill_attended(device: &mut Device, act: &OutAct, half: usize) -> OutRegister {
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
type AttendedParams = (RowsParamDm, RowsParamDm, RowsParamDm);

/// Row tile `tile` of the projection and of the block's input, in the slices of a row's
/// statistics, with the modulation that closes it.
fn stage_attended(
    device: &mut Device,
    out: &PartsDm,
    tile: usize,
    (input, mods): (&HiddenHbm, &Modulation),
) -> (RowsDm, RowsDm, AttendedParams) {
    let params = (
        rows_param(device, mods, 2, tile),
        rows_param(device, mods, 3, tile),
        rows_param(device, mods, 4, tile),
    );
    let base = Contramap::<RowsDm, Tdma>::new().forward(device, (input, tile));
    let out = Contramap::<RowsDm, Tdma>::new().forward(device, out);
    (out, base, params)
}

/// Closes row tile `tile` of the residual with its projection, and norms it for the feed-forward.
fn close_attended(
    device: &mut Device,
    (out, base, (gate, shift, scale)): (RowsDm, RowsDm, AttendedParams),
    tile: usize,
    gain: &RowsGainDm,
    (mut residual, mut normed): (HiddenHbm, HiddenHbm),
) -> (HiddenHbm, HiddenHbm) {
    let gate = Contramap::<RowsGateVrf, Direct<Sub>>::new().forward(device, &gate);
    let sum = scale_add(device, &out, &gate, &base);
    residual = Contramap::<HiddenHbm, Tdma>::new().forward(device, (residual, tile, &sum));
    let (inverse, gain, bias) = fill_modulated(device, &sum, gain, (&scale, &shift));
    let norm = ZipWith::<_, RowsDm, _>::new(main(), |x, (inverse, gain, bias)| {
        x.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
            .vector_fp_binary(FpBinaryOp::AddF, bias)
    })
    .forward(device, (sum.view(), (&inverse, &gain, &bias)));
    normed = Contramap::<HiddenHbm, Tdma>::new().forward(device, (normed, tile, &norm));
    (residual, normed)
}

/// Projects a register of one half of every group's rows into that half of `into`.
fn project_half<S: M, In: AxisName, Chunk: Count>(
    device: &mut Device,
    register: &RowRegister<Chip, ClTile, S, m![Row % 8], HalfGroups, In, Chunk>,
    weight: &Dm<ClTile, S, Pair<m![Width % 672], Modulo<Symbol<In>, Chunk>>>,
    into: &mut PartsDm,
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
    normed: &HiddenHbm,
    mut residual: HiddenHbm,
    mods: &Modulation,
    row_tiles: usize,
) -> HiddenHbm {
    #[unroll]
    for half in 0..2 {
        let bands = row_tiles * const { GroupTile::SIZE / Band::SIZE };
        let weights_up = (&weights.gate_proj[half], &weights.up_proj[half]);
        let inter = gate_up(device, normed, weights_up, bands);
        // SAFETY: `InterHalf == InterPair * InterTile` in contiguous order.
        let inter: InterHalfHbm = unsafe { inter.reshape() };
        let down_w =
            Contramap::<DownWeightBcastDm, Tdma>::new().forward(device, &weights.down_proj[half]);
        // SAFETY: both clusters hold the same copy.
        let down_w: DownWeightDm = unsafe { down_w.reshape() };
        residual = add_down(device, &inter, &down_w, mods, residual, row_tiles);
    }
    residual
}

fn load_up(device: &mut Device, normed: &HiddenHbm, band: usize) -> UpAct {
    let act = Contramap::<UpActDm, Tdma>::new().forward(device, (normed, band));
    // SAFETY: both clusters and all eight output groups hold the same copy.
    unsafe { act.reshape() }
}

fn fill_up(device: &mut Device, act: &UpAct, half: usize) -> UpRegister {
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
    weight: &UpWeightDm,
    into: &mut InterDm,
    half: usize,
) {
    let into = into
        .view_mut()
        .tile::<m![Row / 8], 1, m![Row / 8 = 1 #{!} 2, Row % 8, InterTile % 112]>(half);
    ProjectRows::<112>::new().forward(device, (register, weight, into));
}

/// `silu(gate) * up`, half of the rows at a time: registers hold no more of `up`.
fn swiglu(device: &mut Device, gate: &InterDm, up: &InterDm) -> InterDm {
    type Half = m![Row / 8 = 1 # 2, Row % 8, InterTile % 112];
    let mut gated = InterDm::new();
    #[unroll]
    for half in 0..2 {
        let up = up.view().tile::<m![Row / 8], 1, Half>(half);
        let up = Contramap::<InterVrf, Direct<Sub>>::new().forward(device, up);
        let into = gated
            .view_mut()
            .tile::<m![Row / 8], 1, m![Row / 8 = 1 #{!} 2, Row % 8, InterTile % 112]>(half);
        ZipWith::<_, InterRowsDm, _>::new(main(), |gate, up| {
            gate.vector_silu()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), up)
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
    normed: &HiddenHbm,
    (gate_w, up_w): (&MlpUpWeightHbm, &MlpUpWeightHbm),
    bands: usize,
) -> InterHbm {
    let mut inter = InterHbm::new();
    // The first gates need no more than the first rows and one weight, so the other loads under them.
    let mut act = load_up(device, normed, 0);
    let mut first = fill_up(device, &act, 0);
    let gate_w = &Contramap::<UpWeightDm, Tdma>::new().forward(device, gate_w);
    let up_w = &Contramap::<UpWeightDm, Tdma>::new().forward(device, up_w);
    for pair in 0..bands / 2 {
        let (even, odd) = (2 * pair, 2 * pair + 1);
        let (mut gate, mut up) = (InterDm::new(), InterDm::new());
        project_up(device, &first, gate_w, &mut gate, 0);
        let odd_act = load_up(device, normed, odd);
        project_up(device, &first, up_w, &mut up, 0);
        let second = fill_up(device, &act, 1);
        project_up(device, &second, gate_w, &mut gate, 1);
        let third = fill_up(device, &odd_act, 0);
        project_up(device, &second, up_w, &mut up, 1);

        let (mut odd_gate, mut odd_up) = (InterDm::new(), InterDm::new());
        project_up(device, &third, gate_w, &mut odd_gate, 0);
        act = load_up(device, normed, odd + 1);
        let gated = swiglu(device, &gate, &up);
        inter = Contramap::<InterHbm, Tdma>::new().forward(device, (inter, even, &gated));
        project_up(device, &third, up_w, &mut odd_up, 0);
        let fourth = fill_up(device, &odd_act, 1);
        project_up(device, &fourth, gate_w, &mut odd_gate, 1);
        first = fill_up(device, &act, 0);
        project_up(device, &fourth, up_w, &mut odd_up, 1);
        let gated = swiglu(device, &odd_gate, &odd_up);
        inter = Contramap::<InterHbm, Tdma>::new().forward(device, (inter, odd, &gated));
    }
    for _ in 0..bands % 2 {
        let (mut gate, mut up) = (InterDm::new(), InterDm::new());
        project_up(device, &first, gate_w, &mut gate, 0);
        project_up(device, &first, up_w, &mut up, 0);
        let second = fill_up(device, &act, 1);
        project_up(device, &second, gate_w, &mut gate, 1);
        project_up(device, &second, up_w, &mut up, 1);
        let gated = swiglu(device, &gate, &up);
        inter = Contramap::<InterHbm, Tdma>::new().forward(device, (inter, bands - 1, &gated));
    }
    inter
}

fn load_down(device: &mut Device, inter: &InterHalfHbm, tile: usize) -> DownAct {
    let act = Contramap::<DownActDm, Tdma>::new().forward(device, (inter, tile));
    // SAFETY: all eight output groups hold the same copy.
    unsafe { act.reshape() }
}

fn fill_down(device: &mut Device, act: &DownAct, half: usize) -> DownRegister {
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
    inter: &InterHalfHbm,
    weight: &DownWeightDm,
    mods: &Modulation,
    mut residual: HiddenHbm,
    row_tiles: usize,
) -> HiddenHbm {
    let load =
        |device: &mut Device, residual: &HiddenHbm, tile: usize| -> (PartsDm, PartsParamDm) {
            let at = (tile.min(mods.1), 5);
            let gate = Contramap::<PartsParamDm, Tdma>::new().forward(device, (&mods.0, at));
            let base = Contramap::<PartsDm, Tdma>::new().forward(device, (residual, tile));
            (base, gate)
        };
    let close = |device: &mut Device,
                 down: &PartsDm,
                 (base, gate): &(PartsDm, PartsParamDm),
                 residual,
                 tile| {
        let gate = Contramap::<PartsGateVrf, Direct<Sub>>::new().forward(device, gate);
        let sum = scale_add(device, down, &gate, base);
        Contramap::<HiddenHbm, Tdma>::new().forward(device, (residual, tile, &sum))
    };
    let mut act = load_down(device, inter, 0);
    let mut first = fill_down(device, &act, 0);
    for pair in 0..row_tiles / 2 {
        let (even, odd) = (2 * pair, 2 * pair + 1);
        let mut down = PartsDm::new();
        project_half(device, &first, weight, &mut down, 0);
        let odd_act = load_down(device, inter, odd);
        let second = fill_down(device, &act, 1);
        project_half(device, &second, weight, &mut down, 1);
        let base = load(device, &residual, even);
        let third = fill_down(device, &odd_act, 0);

        let mut odd_down = PartsDm::new();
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
        let mut down = PartsDm::new();
        project_half(device, &first, weight, &mut down, 0);
        let second = fill_down(device, &act, 1);
        project_half(device, &second, weight, &mut down, 1);
        let base = load(device, &residual, tile);
        residual = close(device, &down, &base, residual, tile);
    }
    residual
}

/// `rows * gate + base`.
fn scale_add<S: M>(
    device: &mut Device,
    rows: &Dm<ClTile, S, m![Row, Width % 168]>,
    gate: &Vrf<ClTile, S, m![Width % 168]>,
    base: &Dm<ClTile, S, m![Row, Width % 168]>,
) -> Dm<ClTile, S, m![Row, Width % 168]> {
    ZipWith::<_, Dm<_, _, _>, _, Turns<m![Row, Width % 168 / 8]>>::new(main(), |pair, gate| {
        pair.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gate, ())
            .vector_fp_zip(FpBinaryOp::AddF)
    })
    .forward(device, (rows.view(), base.view(), gate))
}
