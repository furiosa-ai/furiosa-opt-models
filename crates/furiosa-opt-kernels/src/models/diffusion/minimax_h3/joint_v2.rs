//! Four-chip joint block over atomic ops with exact online-softmax attention and explicit
//! strategy choices (`ag_pdma`, `a2a_pdma`, `ve_sub`, `dm_fuse`).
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

use furiosa_opt_std::prelude::*;

use super::packing::{AUDIO_ROWS, DEFAULT_MAX_TEXT, PARTS};
use crate::Module;
use crate::ops::{
    attention::{Accumulate, Decay, RaiseMax, ShiftExp},
    index::packed::Timestep,
    linear::contract::{
        Contract,
        rows::{FillRows, ProjectRows, RowRegister},
    },
    method::{Direct, Main, Pdma, Sub, Switch, Target, Tdma},
    normalization::RmsNorm,
    pointwise::{Divide, Fill, Modulate, ScaleAdd, SwiGlu, Transpose2d, Zero, activation::Silu},
    rotary::RotateHalves,
    transfer::{AllGather, AllToAll, InnerTile, TileWindow, Transfer},
};

pub mod host;

pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;
/// FP32 bits of `1 / sqrt(Head)`.
pub const SCALE: usize = (core::f32::consts::FRAC_1_SQRT_2 / 8.0).to_bits() as usize;
const _: () = assert!(Head::SIZE == 128 && SCALE == 0x3db5_04f3);
const NEG_LARGE: u32 = (-1.0e30_f32).to_bits();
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
pub type Flag = HbmScalar<bool>;
/// `Groups` of 16 rows by 32 parts of the features.
type RowsHbm<Groups> = Hbm<m![Groups, Width / 168, Row, Width % 168]>;
pub type HiddenHbm = RowsHbm<LocalGroups>;
/// Bytes of a chip's hidden rows.
pub const HIDDEN_BYTES: usize = LocalCap::SIZE * Width::SIZE * size_of::<bf16>();
type JoinedHiddenHbm = RowsHbm<JoinedGroups>;
/// Row tiles 0 and 1 of every chip.
type Windows = (RowsHbm<WindowGroups>, RowsHbm<WindowGroups>);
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
pub type RotHbm = Hbm<m![JoinedGroups, Row, Head % (Head / 2)]>;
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
/// Attended rows by the chip that owns them, `Rows` at a time.
type AttendedRows<Groups> = m![Groups, LocalAttended / 32, Row, LocalAttended % 32];
type OwnedHbm<Groups> = Hbm<m![Source, { AttendedRows<Groups> }]>;
type ExchangedHbm = HbmTensor<bf16, m![Source], m![ChipAxis, { AttendedRows<LocalGroups> }]>;
type AttendedHbm = Hbm<m![Source, { AttendedRows<LocalGroups> }]>;
/// One row tile of this chip from every source chip.
type ExchangedTileHbm = HbmTensor<bf16, m![Source], m![ChipAxis, { AttendedRows<GroupTile> }]>;
type AttendedTileHbm = Hbm<m![Source, { AttendedRows<GroupTile> }]>;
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
/// A block's whole heads, eight rows a slice.
type PartHeadsDm = Dm<ClBlock, PartSlice, m![Row % 8, Head]>;
type AngleBcastDm = Dm<ClBlock, m![32, { BlockGroups }], m![Row % 8, Head % (Head / 2)]>;
type AngleDm = Dm<ClBlock, PartSlice, m![Row % 8, Head % (Head / 2)]>;
type AngleVrf = Vrf<ClBlock, PartSlice, m![Row % 8, Head % (Head / 2)]>;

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
type InterDm = Dm<m![InterPair], m![InterTile / 112, Band], m![Row, InterTile % 112]>;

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

type QTileDm = Dm<ClHeads, m![QTile / 512, QTile % 512 / 16], m![QTile % 16, Head]>;
type QHeadDm = Dm<ClHeads, Pair<m![QSl], m![QSub]>, m![QRows, Head]>;
type KSpanDm = Dm<ClHeads, m![8, KSpan / 80], m![KSpan % 80, Head]>;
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
type MeanDm = Dm<ClHeads, Pair<m![QSl], m![QSub]>, m![QRows, Head]>;

/// Structural strategy switches exposed to the choice contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockPlan {
    pub ag_pdma: bool,
    pub a2a_pdma: bool,
    pub ve_sub: bool,
    pub dm_fuse: bool,
}

impl BlockPlan {
    /// Tiled PDMA exchanges and rows that stay in DM. The vector stages run on `Main`: a projection
    /// holds the slice's one vector engine for its sums, so `Sub` would only read them slower.
    pub const FLOOR: Self = Self {
        ag_pdma: true,
        a2a_pdma: true,
        ve_sub: false,
        dm_fuse: true,
    };

    /// Baseline plan: monolithic TDMA collectives, Main VE, and HBM round-trips.
    pub const TDMA: Self = Self {
        ag_pdma: false,
        a2a_pdma: false,
        ve_sub: false,
        dm_fuse: false,
    };
}

/// Active production strategy plan folded into `h3_v2_prod`.
pub const PLAN: BlockPlan = BlockPlan::FLOOR;

/// Discovery entrypoint loading all four `choice:*` selectors inside `device.scope`.
#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn h3_v2_capture(
    device: &mut Device,
    weights: &BlockWeights,
    request: &Request,
    input: &HiddenHbm,
    time: &TimeHbm,
    sel_ag_pdma: &Flag,
    sel_a2a_pdma: &Flag,
    sel_ve_sub: &Flag,
    sel_dm_fuse: &Flag,
) -> HiddenHbm {
    let ag_pdma = device.scope("choice:ag_pdma", |d| sel_ag_pdma.to_spm(&mut d.tdma));
    let a2a_pdma = device.scope("choice:a2a_pdma", |d| sel_a2a_pdma.to_spm(&mut d.tdma));
    let ve_sub = device.scope("choice:ve_sub", |d| sel_ve_sub.to_spm(&mut d.tdma));
    let dm_fuse = device.scope("choice:dm_fuse", |d| sel_dm_fuse.to_spm(&mut d.tdma));
    let plan = BlockPlan {
        ag_pdma,
        a2a_pdma,
        ve_sub,
        dm_fuse,
    };
    block_body(device, weights, request, input, time, plan)
}

/// Production entrypoint passing `const PLAN` so all strategy branches fold to one arm.
#[device(chip = 4)]
pub fn h3_v2_prod(
    device: &mut Device,
    weights: &BlockWeights,
    request: &Request,
    input: &HiddenHbm,
    time: &TimeHbm,
) -> HiddenHbm {
    block_body(device, weights, request, input, time, PLAN)
}

/// Baseline entrypoint folded to `BlockPlan::TDMA`.
#[device(chip = 4)]
pub fn h3_v2_tdma(
    device: &mut Device,
    weights: &BlockWeights,
    request: &Request,
    input: &HiddenHbm,
    time: &TimeHbm,
) -> HiddenHbm {
    block_body(device, weights, request, input, time, BlockPlan::TDMA)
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
        hidden = Transfer::<HiddenHbm, Tdma>::new().forward(device, (hidden, tile, &rows));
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
        let rows = Transfer::<RowsDm, Tdma>::new().forward(device, (input, tile));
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
    plan: BlockPlan,
) -> HiddenHbm {
    let live_joined_rows = request.joined_rows.extent::<m![JoinedCap]>();
    let row_tiles = request
        .local_rows
        .extent::<m![LocalCap]>()
        .div_ceil(RowTile::SIZE);
    let text_groups = request.text_groups.extent::<m![LocalGroups]>();
    let mods = device.scope("modulation", |d| modulation(d, weights, time, text_groups));
    // The projection weights land under the norms, which leave the data memory almost empty.
    let qkv = Transfer::<QkvWeightBcastDm, Tdma>::new().forward(device, &weights.qkv_proj);
    let (normed, windows) = device.scope("norm_input", |d| {
        let operands = (&weights.norm1, &request.keep, &mods);
        norm_input(d, operands, input, row_tiles, plan)
    });
    let (query, key, value) = device.scope("project_heads", |d| {
        let live = (row_tiles, live_joined_rows);
        project_heads(
            d,
            (qkv, &weights.qk_norm),
            (&normed, windows),
            (&request.cos, &request.sin),
            live,
            plan,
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
        project_attended(d, weights, &attended, input, &mods, row_tiles, plan)
    });
    device.scope("feed_forward", |d| {
        feed_forward(d, weights, &normed, residual, &mods, row_tiles, plan)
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
    let t_dm = Transfer::<TimeDm, Tdma>::new().forward(device, time);
    let t_trf = Transfer::<TimeTrf, Direct<Sub>>::new().forward(device, &t_dm);
    let mut mod_tiles = LocalModHbm::new();
    for tile in 0..const { LocalMod::SIZE / 2688 } {
        let w_adaln =
            Transfer::<AdalnWeightDm, Tdma>::new().forward(device, (&weights.adaln, tile));
        let mods = Contract::<LocalModDm, Direct<Main>>::new().forward(device, (&t_trf, &w_adaln));
        mod_tiles =
            Transfer::<LocalModHbm, Tdma>::new().forward(device, (mod_tiles, (0, tile), &mods));
    }
    // SAFETY: the tiled local modulation is contiguous in row-major order.
    let mod_local: HbmTensor<bf16, Chip, m![ModRows, LocalMod]> = unsafe { mod_tiles.reshape() };
    let mods = Transfer::<ModHbm, AllGather<Tdma>>::new().forward(device, &mod_local);
    spread_groups(device, &mods, text_groups)
}

/// Copies four rows of `mods`, those of `step` and `modality`, to the row groups `4 * run..` of
/// the leading row tiles.
fn copy_groups(
    device: &mut Device,
    mods: &ModHbm,
    (step, modality): (usize, usize),
    tiles: &mut ModTilesHbm,
    run: usize,
) {
    // SAFETY: `ModRows` is four copies a timestep, and `FullMod == Modality * ModChunks * Width`.
    let from = unsafe {
        mods.view()
            .reshape::<Chip, m![TimeStep, GroupTile % 4, Modality, ModChunks, Width]>()
    }
    .tile::<m![TimeStep], 1, m![TimeStep = 1 # 2, GroupTile % 4, Modality, ModChunks, Width]>(step)
    .tile::<m![Modality], 1, m![
        TimeStep = 1 # 2,
        GroupTile % 4,
        Modality = 1 # 3,
        ModChunks,
        Width
    ]>(modality);
    let to = tiles
        .view_mut()
        .tile::<m![SpanTile], 1, m![SpanTile = 1 #{!} 4, ModChunks, GroupTile, Width]>(run / 4)
        .tile::<m![GroupTile / 4], 1, m![
            SpanTile = 1 #{!} 4,
            ModChunks,
            GroupTile / 4 = 1 #{!} 4,
            GroupTile % 4,
            Width
        ]>(run % 4);
    from.to_hbm_view(&mut device.tdma, to);
}

/// As [`copy_groups`], one row group `group`.
fn copy_group(
    device: &mut Device,
    mods: &ModHbm,
    (step, modality): (usize, usize),
    tiles: &mut ModTilesHbm,
    group: usize,
) {
    // SAFETY: as in `copy_groups`.
    let from = unsafe {
        mods.view()
            .reshape::<Chip, m![ModRows, Modality, ModChunks, Width]>()
    }
    .tile::<m![ModRows], 1, m![ModRows = 1 # 8, Modality, ModChunks, Width]>(4 * step)
    .tile::<m![Modality], 1, m![ModRows = 1 # 8, Modality = 1 # 3, ModChunks, Width]>(modality);
    let to = tiles
        .view_mut()
        .tile::<m![SpanTile], 1, m![SpanTile = 1 #{!} 4, ModChunks, GroupTile, Width]>(group / 16)
        .tile::<m![GroupTile], 1, m![
            SpanTile = 1 #{!} 4,
            ModChunks,
            GroupTile = 1 #{!} 16,
            Width
        ]>(group % 16);
    from.to_hbm_view(&mut device.tdma, to);
}

/// The modulation of every row group of the tiles that hold text or audio, and of a video tile.
fn spread_groups(device: &mut Device, mods: &ModHbm, text_groups: usize) -> Modulation {
    const { assert!(MAX_TEXT_GROUPS + AUDIO_GROUPS <= (SpanTile::SIZE - 1) * GroupTile::SIZE) };
    let audio = text_groups.min(MAX_TEXT_GROUPS);
    let video_tile = (audio + AUDIO_GROUPS).div_ceil(GroupTile::SIZE);
    let mut tiles = ModTilesHbm::new();
    for run in 0..(video_tile + 1) * const { GroupTile::SIZE / 4 } {
        copy_groups(device, mods, VIDEO, &mut tiles, run);
    }
    for group in 0..audio {
        copy_group(device, mods, TEXT, &mut tiles, group);
    }
    for group in 0..AUDIO_GROUPS {
        copy_group(device, mods, AUDIO, &mut tiles, audio + group);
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
    Transfer::<RowsParamDm, Tdma>::new().forward(device, (mods, at))
}

fn rows_gain(device: &mut Device, gain: &NormWeightHbm) -> RowsGainDm {
    let gain = Transfer::<RowsParamBcastDm, Tdma>::new().forward(device, gain);
    // SAFETY: both clusters and all row groups hold the same copy.
    unsafe { gain.reshape() }
}

fn norm_modulate(
    device: &mut Device,
    rows: &RowsDm,
    gain: &RowsGainDm,
    (scale, shift): (&RowsParamDm, &RowsParamDm),
    ve_sub: bool,
) -> RowsDm {
    if ve_sub {
        let n = Target::<RmsNorm<Width, EPSILON, Chip, ()>, RowsDm, Direct<Sub>>::default()
            .forward(device, (rows, gain));
        Modulate::<Direct<Sub>>::new().forward(device, (&n, scale, shift))
    } else {
        let n = Target::<RmsNorm<Width, EPSILON, Chip, ()>, RowsDm, Direct<Main>>::default()
            .forward(device, (rows, gain));
        Modulate::<Direct<Main>>::new().forward(device, (&n, scale, shift))
    }
}

/// As [`norm_modulate`], clearing the padding rows.
fn norm_keep(
    device: &mut Device,
    rows: &RowsDm,
    gain: &RowsGainDm,
    (scale, shift): (&RowsParamDm, &RowsParamDm),
    keep: &RowsKeepVrf,
    ve_sub: bool,
) -> RowsDm {
    if ve_sub {
        let n = Target::<RmsNorm<Width, EPSILON, Chip, ()>, RowsDm, Direct<Sub>>::default()
            .forward(device, (rows, gain));
        Modulate::<Direct<Sub>>::new().forward(device, (&n, scale, shift, keep))
    } else {
        let n = Target::<RmsNorm<Width, EPSILON, Chip, ()>, RowsDm, Direct<Main>>::default()
            .forward(device, (rows, gain));
        Modulate::<Direct<Main>>::new().forward(device, (&n, scale, shift, keep))
    }
}

/// Which rows of a row tile hold a token.
fn fill_keep(device: &mut Device, keep: &RowsKeepDm) -> RowsKeepVrf {
    let keep: Vrf<ClTile, m![GroupTile % 8, 32], m![Row, Ones]> =
        Transfer::<Vrf<_, _, _>, Direct<Sub>>::new().forward(device, keep);
    // SAFETY: every lane and every feature part holds the same copy.
    unsafe { keep.reshape() }
}

/// Normalizes every row tile. With `plan.ag_pdma` the exchanges of the first two run under the
/// others, so both windows are there when the projections start.
fn norm_input(
    device: &mut Device,
    (gain, keep, mods): (&NormWeightHbm, &KeepHbm, &Modulation),
    input: &HiddenHbm,
    row_tiles: usize,
    plan: BlockPlan,
) -> (HiddenHbm, Windows) {
    let gain = rows_gain(device, gain);
    let last = row_tiles - 1;
    let load = |device: &mut Device, tile: usize| {
        let shift = rows_param(device, mods, 0, tile);
        let scale = rows_param(device, mods, 1, tile);
        let keep = Transfer::<RowsKeepDm, Tdma>::new().forward(device, (keep, tile));
        let rows = Transfer::<RowsDm, Tdma>::new().forward(device, (input, tile));
        (rows, shift, scale, keep)
    };
    let norm = |device: &mut Device,
                (rows, shift, scale, keep): &(RowsDm, RowsParamDm, RowsParamDm, RowsKeepDm)|
     -> RowsDm {
        let keep = fill_keep(device, keep);
        norm_keep(device, rows, &gain, (scale, shift), &keep, plan.ve_sub)
    };
    let store = |device: &mut Device, normed: HiddenHbm, tile: usize, rows: &RowsDm| {
        Transfer::<HiddenHbm, Tdma>::new().forward(device, (normed, tile, rows))
    };
    // The rows of an early exchange lie in a buffer of their own, which no later store touches.
    let exchange = |device: &mut Device, rows: &RowsDm| -> RowsHbm<WindowGroups> {
        let alone = RowsHbm::<GroupTile>::new();
        let alone = Transfer::<RowsHbm<GroupTile>, Tdma>::new().forward(device, (alone, 0, rows));
        gather_window(device, &alone, 0)
    };
    let first = load(device, 0);
    let first = norm(device, &first);
    let normed = store(device, HiddenHbm::new(), 0, &first);
    let second = load(device, 1.min(last));
    let second = norm(device, &second);
    let mut normed = store(device, normed, 1.min(last), &second);
    let windows = if plan.ag_pdma {
        (exchange(device, &first), exchange(device, &second))
    } else {
        (RowsHbm::new(), RowsHbm::new())
    };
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
) -> RowsHbm<WindowGroups> {
    let window = TileWindow::<{ GroupTile::SIZE }>(tile);
    let window = Transfer::<WindowHbm, AllGather<Pdma>>::new().forward(device, (normed, window));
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
    plan: BlockPlan,
) -> (SlotHbm<JoinedCap>, SlotHbm<KeyCap>, ValuesHbm) {
    // SAFETY: both clusters hold the same copy.
    let weight: QkvWeightDm = unsafe { weight.reshape() };
    let gain = Transfer::<HeadNormBcastDm, Tdma>::new().forward(device, gain);
    // SAFETY: every slice of the queries, and of the keys, holds the same copy.
    let gain: HeadNormDm = unsafe { gain.reshape() };
    let mut heads = (HeadsHbm::new(), HeadsHbm::new(), ValuesHbm::new());
    let operands = (&weight, &gain, rotation);
    let carried = if plan.ag_pdma {
        // A window is projected while the next one arrives.
        let gather = |device: &mut Device, tile| gather_window(device, normed, tile);
        let last = row_tiles - 1;
        let to = |tile: usize| move |peer: usize| peer * row_tiles + tile;
        let (mut even, mut odd) = windows;
        let mut carried = carry(device, &even);
        for pair in 0..row_tiles / 2 {
            let tile = 2 * pair;
            (even, carried, heads) = project_window(
                device,
                carried,
                &even,
                (|peer| peer, to(tile)),
                (&odd, 0),
                operands,
                heads,
                plan,
                |device| gather(device, last.min(tile + 2)),
            );
            (odd, carried, heads) = project_window(
                device,
                carried,
                &odd,
                (|peer| peer, to(tile + 1)),
                (&even, 0),
                operands,
                heads,
                plan,
                |device| gather(device, last.min(tile + 3)),
            );
        }
        for _ in 0..row_tiles % 2 {
            (_, carried, heads) = project_window(
                device,
                carried,
                &even,
                (|peer| peer, to(last)),
                (&odd, 0),
                operands,
                heads,
                plan,
                |_| (),
            );
        }
        carried
    } else {
        let joined = Transfer::<JoinedHiddenHbm, AllGather<Tdma>>::new().forward(device, normed);
        let tiles = const { LocalGroups::SIZE / GroupTile::SIZE };
        let mut carried = carry(device, &joined);
        for tile in 0..row_tiles {
            (_, carried, heads) = project_window(
                device,
                carried,
                &joined,
                (|peer| peer * tiles + tile, |peer| peer * row_tiles + tile),
                (&joined, tile + 1),
                operands,
                heads,
                plan,
                |_| (),
            );
        }
        carried
    };
    let last = 2 * ChipAxis::SIZE * row_tiles - 1;
    let (mut query, mut key, mut value) = heads;
    store_heads(device, &carried.3, last - 1, &mut query, &mut key);
    let turned = turn_block(device, &carried.2, last, &mut value);
    let cos = load_angle(device, rotation.0, last);
    let sin = load_angle(device, rotation.1, last);
    let cos = Transfer::<AngleVrf, Direct<Sub>>::new().forward(device, &cos);
    let sin = Transfer::<AngleVrf, Direct<Sub>>::new().forward(device, &sin);
    let turned = rotate_heads(device, &turned, &gain, (&cos, &sin), plan.ve_sub);
    store_heads(device, &turned, last, &mut query, &mut key);

    let spans = key_spans(live_joined_rows);
    let tiles = ChipAxis::SIZE * row_tiles;
    let pad_key = load_strip(device, &key, 0);
    let pad_value = Zero::<ValueTileDm>::new().forward(device, ());
    for pad in 0..spans * const { KSpan::SIZE / RowTile::SIZE } - tiles {
        let to = InnerTile::<{ GroupTile::SIZE }>(tiles + pad);
        key = Transfer::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (key, to, &pad_key));
        value = Transfer::<ValuesHbm, Tdma>::new().forward(device, (value, to, &pad_value));
    }
    // SAFETY: slot `s` of cluster `c` is head `8 * c + s`, and groups of 16 rows are contiguous.
    unsafe { (query.reshape(), key.reshape(), value) }
}

type Heads = (HeadsHbm<JoinedGroups>, HeadsHbm<KeyGroups>, ValuesHbm);

type QkvOperands<'a> = (&'a QkvWeightDm, &'a HeadNormDm, (&'a RotHbm, &'a RotHbm));

fn load_block<Groups: AxisName>(
    device: &mut Device,
    rows: &RowsHbm<Groups>,
    block: usize,
) -> QkvAct {
    let act = Transfer::<QkvActDm, Tdma>::new().forward(device, (rows, block));
    // SAFETY: all eight output groups hold the same copy.
    unsafe { act.reshape() }
}

/// The first two blocks of `rows`, and zeros for the blocks before them.
fn carry<Groups: AxisName>(device: &mut Device, rows: &RowsHbm<Groups>) -> Carried {
    (
        load_block(device, rows, 0),
        load_block(device, rows, 1),
        Zero::<LanesDm>::new().forward(device, ()),
        Zero::<PartHeadsDm>::new().forward(device, ()),
    )
}

fn load_angle(device: &mut Device, table: &RotHbm, tile: usize) -> AngleDm {
    let angle = Transfer::<AngleBcastDm, Tdma>::new().forward(device, (table, tile));
    // SAFETY: every head's slices hold the same copy.
    unsafe { angle.reshape() }
}

fn project_block(device: &mut Device, register: &QkvRegister, weight: &QkvWeightDm) -> LanesDm {
    let mut lanes = LanesDm::new();
    ProjectRows::<168>::new().forward(device, (register, weight, lanes.view_mut()));
    lanes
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
    let heads: PartHeadsDm = device
        .sub
        .begin(whole)
        .fetch::<m![Row % 8, Head / 16], m![Head % 16]>()
        .collect::<m![Row % 8, Head / 16], m![Head % 16]>()
        .commit_trim::<m![Head % 16]>()
        .commit();
    let lanes = device
        .sub
        .begin(lanes)
        .fetch::<m![Kept / 8, Row % 8 / 2], m![Row % 2, Kept % 8]>()
        .collect::<m![Kept / 8, Row % 8 / 2], m![Row % 2, Kept % 8]>()
        .commit_trim::<m![Row % 2, Kept % 8]>()
        .commit::<m![Kept / 8, Row % 8, Kept % 8]>();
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
    // SAFETY: blocks of eight row groups are contiguous.
    let to = unsafe {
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
    .tile::<m![KeyGroups / 8], 1, m![
        ValueHalf,
        KeyGroups / 8 = 1 #{!} 340,
        GroupBlock,
        Row / 8,
        ValueLanes / 8,
        Row % 8,
        ValueLanes % 8
    ]>(block)
    .tile::<m![ValueLanes / 8], 80, m![
        ValueHalf,
        KeyGroups / 8 = 1 #{!} 340,
        GroupBlock,
        Row / 8,
        ValueLanes / 8 = 80 #{!} 128,
        Row % 8,
        ValueLanes % 8
    ]>(0);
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
    // SAFETY: blocks of eight row groups are contiguous.
    let to = unsafe {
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
    .tile::<m![KeyGroups / 8], 1, m![
        ValueHalf,
        KeyGroups / 8 = 1 #{!} 340,
        GroupBlock,
        Row / 8,
        ValueLanes / 8,
        Row % 8,
        ValueLanes % 8
    ]>(block)
    .tile::<m![ValueLanes / 8], 32, m![
        ValueHalf,
        KeyGroups / 8 = 1 #{!} 340,
        GroupBlock,
        Row / 8,
        ValueLanes / 8 = 32 #{!} 128,
        Row % 8,
        ValueLanes % 8
    ]>(80);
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
    query: &mut HeadsHbm<JoinedGroups>,
    key: &mut HeadsHbm<KeyGroups>,
) {
    let part = |part: usize| {
        let part = heads
            .view()
            .slice_tile::<m![QueryKey], 1, m![QueryKey = 1 # 2, HeadPad, { BlockGroups }]>(part);
        // SAFETY: one of the two halves is selected.
        unsafe {
            part.reshape::<Chip, ClBlock, m![1 # 2, HeadPad, { BlockGroups }], m![Row % 8, Head]>()
        }
    };
    // SAFETY: blocks of eight row groups are contiguous.
    let to = unsafe {
        query
            .view_mut()
            .reshape::<Chip, m![HeadPad, JoinedGroups / 8, GroupBlock, Row, Head]>()
    }
    .tile::<m![JoinedGroups / 8], 1, m![
        HeadPad,
        JoinedGroups / 8 = 1 #{!} 320,
        GroupBlock,
        Row,
        Head
    ]>(block);
    part(0).to_hbm_view(&mut device.tdma, to);
    // SAFETY: as for the queries.
    let to = unsafe {
        key.view_mut()
            .reshape::<Chip, m![HeadPad, KeyGroups / 8, GroupBlock, Row, Head]>()
    }
    .tile::<m![KeyGroups / 8], 1, m![
        HeadPad,
        KeyGroups / 8 = 1 #{!} 340,
        GroupBlock,
        Row,
        Head
    ]>(block);
    part(1).to_hbm_view(&mut device.tdma, to);
}

/// What crosses from one window to the next: the rows of the next two blocks, the lanes of the last
/// block, and the rotated heads of the one before it. The rows cross in DM: a register that enters
/// a loop stays pinned through it, and there are two banks.
type Carried = (QkvAct, QkvAct, LanesDm, PartHeadsDm);

/// Projects a block from `register`. Beside it, `Sub` fills the idle register bank with the rows
/// `act` and packs the lanes of the block before, whose rotation runs between this projection and
/// the next: the projections' sums hold the vector engine. The rotated heads store under the next
/// projection, which then need not wait for their buffer. `under` runs beside this one.
#[allow(clippy::too_many_arguments)]
fn project_step<Groups: AxisName, T>(
    device: &mut Device,
    (register, act): (&QkvRegister, &QkvAct),
    (lanes, turned): (&LanesDm, &PartHeadsDm),
    (lanes_block, turned_block): (usize, usize),
    (rows, following): (&RowsHbm<Groups>, usize),
    (weight, gain, (cos, sin)): QkvOperands,
    (mut query, mut key, mut value): Heads,
    plan: BlockPlan,
    under: impl FnOnce(&mut Device) -> T,
) -> (QkvRegister, QkvAct, (LanesDm, PartHeadsDm), Heads, T) {
    let projected = project_block(device, register, weight);
    store_heads(device, turned, turned_block, &mut query, &mut key);
    let register = FillRows::<QkvRegister>::new().forward(device, act.view());
    let heads = turn_block(device, lanes, lanes_block, &mut value);
    let cos = load_angle(device, cos, lanes_block);
    let sin = load_angle(device, sin, lanes_block);
    let cos = Transfer::<AngleVrf, Direct<Sub>>::new().forward(device, &cos);
    let sin = Transfer::<AngleVrf, Direct<Sub>>::new().forward(device, &sin);
    let under = under(device);
    let act = load_block(device, rows, following);
    let turned = rotate_heads(device, &heads, gain, (&cos, &sin), plan.ve_sub);
    (
        register,
        act,
        (projected, turned),
        (query, key, value),
        under,
    )
}

/// Projects the row tiles `from(peer)` of `rows`, two blocks each, into `to(peer)` and loads the
/// first two blocks of the `following` tile. The tiles before the window's first are the last of
/// the window before it; before the first window they are tiles this pass has yet to write.
#[allow(clippy::too_many_arguments)]
fn project_window<Groups: AxisName, T>(
    device: &mut Device,
    (first, second, lanes, turned): Carried,
    rows: &RowsHbm<Groups>,
    (from, to): (impl Fn(usize) -> usize, impl Fn(usize) -> usize),
    (next_rows, next_tile): (&RowsHbm<Groups>, usize),
    operands: QkvOperands,
    mut heads: Heads,
    plan: BlockPlan,
    under: impl FnOnce(&mut Device) -> T,
) -> (T, Carried, Heads) {
    const { assert!(ChipAxis::SIZE == 4) };
    // Block `at - 2` of the window.
    let into = |at: usize| {
        if at < 2 {
            2 * (to(3) - 1) + at
        } else {
            2 * to(at / 2 - 1) + at % 2
        }
    };
    let mut register = FillRows::<QkvRegister>::new().forward(device, first.view());
    let mut act = second;
    let mut done = (lanes, turned);
    #[unroll]
    for block in 0..6 {
        let following = (rows, 2 * from(block / 2 + 1) + block % 2);
        let next;
        (register, next, done, heads, _) = project_step(
            device,
            (&register, &act),
            (&done.0, &done.1),
            (into(block + 1), into(block)),
            following,
            operands,
            heads,
            plan,
            |_| (),
        );
        act = next;
    }
    // Every row of the window is loaded, so `under` may refill its buffer.
    let (register, first, done, heads, under) = project_step(
        device,
        (&register, &act),
        (&done.0, &done.1),
        (into(7), into(6)),
        (next_rows, 2 * next_tile),
        operands,
        heads,
        plan,
        under,
    );
    let (_, second, (lanes, turned), heads, _) = project_step(
        device,
        (&register, &first),
        (&done.0, &done.1),
        (into(8), into(7)),
        (next_rows, 2 * next_tile + 1),
        operands,
        heads,
        plan,
        |_| (),
    );
    (under, (first, second, lanes, turned), heads)
}

fn load_strip<Groups: AxisName>(
    device: &mut Device,
    heads: &HeadsHbm<Groups>,
    tile: usize,
) -> StripDm {
    let strip = InnerTile::<{ GroupTile::SIZE }>(tile);
    Transfer::<StripDm, Tdma>::new().forward(device, (heads, strip))
}

/// Normalizes a block's heads and rotates them by their rows' angles.
fn rotate_heads(
    device: &mut Device,
    raw: &PartHeadsDm,
    gain: &HeadNormDm,
    angles: (&AngleVrf, &AngleVrf),
    ve_sub: bool,
) -> PartHeadsDm {
    if ve_sub {
        let n = Target::<RmsNorm<Head, EPSILON, Chip, ()>, PartHeadsDm, Direct<Sub>>::default()
            .forward(device, (raw, gain));
        RotateHalves::<Direct<Sub>>::new().forward(device, (&n, angles))
    } else {
        let n = Target::<RmsNorm<Head, EPSILON, Chip, ()>, PartHeadsDm, Direct<Main>>::default()
            .forward(device, (raw, gain));
        RotateHalves::<Direct<Main>>::new().forward(device, (&n, angles))
    }
}

/// Where the query tiles of some heads come from and their means go. A tile attends one key span of
/// its heads at a time.
trait Tiles {
    fn queries(&self, device: &mut Device, tile: usize) -> QHeadDm;
    fn keys(&self, device: &mut Device, at: (usize, usize)) -> KeyDm;
    fn values(&self, device: &mut Device, at: (usize, usize)) -> SquaresDm;
    fn store(
        &self,
        device: &mut Device,
        into: JoinedHeadsHbm,
        tile: usize,
        means: MeanDm,
    ) -> JoinedHeadsHbm;
}

type SlotHeads<'a> = (&'a SlotHbm<JoinedCap>, &'a SlotHbm<KeyCap>, &'a ValuesHbm);

/// The query tiles of every head slot, a slot after the other.
struct SlotTiles<'a>(SlotHeads<'a>);

impl SlotTiles<'_> {
    const fn slot(tile: usize) -> usize {
        tile % ClusterHeads::SIZE
    }
}

/// The query tails from `.1`, of four head slots at a time.
struct QuadTiles<'a>(SlotHeads<'a>, usize);

impl QuadTiles<'_> {
    const QUADS: usize = HeadSlot::SIZE / HeadQuad::SIZE;
}

impl Tiles for SlotTiles<'_> {
    fn queries(&self, device: &mut Device, tile: usize) -> QHeadDm {
        let (query, _, _) = self.0;
        let (h, q) = (Self::slot(tile), tile / ClusterHeads::SIZE);
        let tile = Transfer::<QTileDm, Tdma>::new().forward(device, (query, (h, q)));
        // SAFETY: `QTile == QSl * QSub * QRows` preserves slice and row-major element order.
        unsafe { tile.reshape() }
    }

    fn keys(&self, device: &mut Device, (tile, k): (usize, usize)) -> KeyDm {
        load_span(device, self.0.1, (Self::slot(tile), k))
    }

    fn values(&self, device: &mut Device, (tile, k): (usize, usize)) -> SquaresDm {
        // SAFETY: rows of a cluster's slots are contiguous.
        let span = unsafe {
            self.0.2.view().reshape::<Chip, m![
                ValueHalf,
                KSpans,
                KSpan / 8,
                ValueSlot,
                Head / 8,
                KSpan % 8,
                Head % 8
            ]>()
        }
        .tile::<m![KSpans], 1, m![
            ValueHalf,
            KSpans = 1 # KSpans,
            KSpan / 8,
            ValueSlot,
            Head / 8,
            KSpan % 8,
            Head % 8
        ]>(k % KSpans::SIZE)
        .tile::<m![ValueSlot], 1, m![
            ValueHalf,
            KSpans = 1 # KSpans,
            KSpan / 8,
            ValueSlot = 1 # 8,
            Head / 8,
            KSpan % 8,
            Head % 8
        ]>(Self::slot(tile))
        .to_dm::<m![ValueHalf], m![8, KSpan / 80], m![KSpan % 80 / 8, Head / 8, KSpan % 8, Head % 8]>(
            &mut device.tdma,
        );
        // SAFETY: eight copies match `QSl` and `KSpan == KSl * KBlk`.
        unsafe { span.reshape() }
    }

    fn store(
        &self,
        device: &mut Device,
        mut into: JoinedHeadsHbm,
        tile: usize,
        means: MeanDm,
    ) -> JoinedHeadsHbm {
        let (h, q) = (Self::slot(tile), tile / ClusterHeads::SIZE);
        // Slot `h` of cluster `c` leaves as attended head `2 * h + c`.
        let means = by_quarters::<ClHeads, m![QTile / 512, QTile % 512 / 16]>(device, means);
        // SAFETY: row groups and head slots are contiguous.
        let to = unsafe {
            into.view_mut().reshape::<Chip, m![
                JoinedGroups / 256,
                QTile / 16,
                HeadSlot,
                { ClHeads },
                Head / 32,
                Row,
                Head % 32
            ]>()
        }
        .tile::<m![JoinedGroups / 256], 1, m![
            JoinedGroups / 256 = 1 #{!} 10,
            QTile / 16,
            HeadSlot,
            { ClHeads },
            Head / 32,
            Row,
            Head % 32
        ]>(q)
        .tile::<m![HeadSlot], 1, m![
            JoinedGroups / 256 = 1 #{!} 10,
            QTile / 16,
            HeadSlot = 1 #{!} 8,
            { ClHeads },
            Head / 32,
            Row,
            Head % 32
        ]>(h);
        means.view().to_hbm_view(&mut device.tdma, to);
        into
    }
}

impl Tiles for QuadTiles<'_> {
    fn queries(&self, device: &mut Device, tile: usize) -> QHeadDm {
        let Self((query, _, _), first) = *self;
        let (quad, q) = (tile % Self::QUADS, first + tile / Self::QUADS);
        // SAFETY: rows are contiguous below every head.
        let tile = unsafe {
            query.view().reshape::<Chip, m![
                { ClHeads },
                HeadSlot / 4,
                HeadQuad,
                JoinedCap / 1024,
                QTail,
                Head
            ]>()
        }
        .tile::<m![HeadSlot / 4], 1, m![
            { ClHeads },
            HeadSlot / 4 = 1 # 2,
            HeadQuad,
            JoinedCap / 1024,
            QTail,
            Head
        ]>(quad)
        .tile::<m![JoinedCap / 1024], 1, m![
            { ClHeads },
            HeadSlot / 4 = 1 # 2,
            HeadQuad,
            JoinedCap / 1024 = 1 # 40,
            QTail,
            Head
        ]>(q)
        .to_dm::<ClHeads, m![HeadQuad, QTail / 512, QTail % 512 / 16], m![QTail % 16, Head]>(
            &mut device.tdma,
        );
        // SAFETY: `QSl == HeadQuad * 2`, and `QSub * QRows` rows follow in order.
        unsafe { tile.reshape() }
    }

    fn keys(&self, device: &mut Device, (tile, k): (usize, usize)) -> KeyDm {
        load_quad(device, self.0.1, (tile % Self::QUADS, k))
    }

    fn values(&self, device: &mut Device, (tile, k): (usize, usize)) -> SquaresDm {
        // SAFETY: rows of a cluster's slots are contiguous.
        let span = unsafe {
            self.0.2.view().reshape::<Chip, m![
                ValueHalf,
                KSpans,
                KSpan / 8,
                ValueSlot / 4,
                HeadQuad,
                Head / 8,
                KSpan % 8,
                Head % 8
            ]>()
        }
        .tile::<m![KSpans], 1, m![
            ValueHalf,
            KSpans = 1 # KSpans,
            KSpan / 8,
            ValueSlot / 4,
            HeadQuad,
            Head / 8,
            KSpan % 8,
            Head % 8
        ]>(k % KSpans::SIZE)
        .tile::<m![ValueSlot / 4], 1, m![
            ValueHalf,
            KSpans = 1 # KSpans,
            KSpan / 8,
            ValueSlot / 4 = 1 # 2,
            HeadQuad,
            Head / 8,
            KSpan % 8,
            Head % 8
        ]>(tile % Self::QUADS)
        .to_dm::<m![ValueHalf], m![HeadQuad, 2, KSpan / 80], m![
            KSpan % 80 / 8,
            Head / 8,
            KSpan % 8,
            Head % 8
        ]>(&mut device.tdma);
        // SAFETY: `QSl == HeadQuad * 2` and `KSpan == KSl * KBlk`.
        unsafe { span.reshape() }
    }

    fn store(
        &self,
        device: &mut Device,
        mut into: JoinedHeadsHbm,
        tile: usize,
        means: MeanDm,
    ) -> JoinedHeadsHbm {
        let (quad, q) = (tile % Self::QUADS, self.1 + tile / Self::QUADS);
        // Slot `h` of cluster `c` leaves as attended head `2 * h + c`.
        let means =
            by_quarters::<ClHeads, m![HeadQuad, QTail / 512, QTail % 512 / 16]>(device, means);
        // SAFETY: rows of eight head slots are contiguous.
        let to = unsafe {
            into.view_mut().reshape::<Chip, m![
                JoinedGroups / 64,
                QTail / 16,
                HeadSlot / 4,
                HeadQuad,
                { ClHeads },
                Head / 32,
                Row,
                Head % 32
            ]>()
        }
        .tile::<m![JoinedGroups / 64], 1, m![
            JoinedGroups / 64 = 1 #{!} 40,
            QTail / 16,
            HeadSlot / 4,
            HeadQuad,
            { ClHeads },
            Head / 32,
            Row,
            Head % 32
        ]>(q)
        .tile::<m![HeadSlot / 4], 1, m![
            JoinedGroups / 64 = 1 #{!} 40,
            QTail / 16,
            HeadSlot / 4 = 1 #{!} 2,
            HeadQuad,
            { ClHeads },
            Head / 32,
            Row,
            Head % 32
        ]>(quad);
        means.view().to_hbm_view(&mut device.tdma, to);
        into
    }
}

/// Rows of a head turned to 32 features by row, so a slice's store is one run.
fn by_quarters<C: M, S: M>(
    device: &mut Device,
    means: MeanDm,
) -> Dm<C, S, m![Head / 32, Row, Head % 32]> {
    // SAFETY: `QRows == Row`, and `C` and `S` name the query tile's clusters and slices in order.
    let means: Dm<C, S, m![Row, Head]> = unsafe { means.reshape() };
    device
        .sub
        .begin(means.view())
        .fetch::<m![Head / 32, Row, Head % 32 / 16], m![Head % 16]>()
        .collect::<m![Head / 32, Row, Head % 32 / 16], m![Head % 16]>()
        .commit_trim::<m![Head % 16]>()
        .commit()
}

/// Span `k` of the four head slots from `4 * quad`, two copies each.
fn load_quad(device: &mut Device, heads: &SlotHbm<KeyCap>, (quad, k): (usize, usize)) -> KeyDm {
    // SAFETY: rows are contiguous below every head.
    let span = unsafe {
        heads
            .view()
            .reshape::<Chip, m![{ ClHeads }, HeadSlot / 4, HeadQuad, KSpans, KSpan, Head]>()
    }
    .tile::<m![HeadSlot / 4], 1, m![
        { ClHeads },
        HeadSlot / 4 = 1 # 2,
        HeadQuad,
        KSpans,
        KSpan,
        Head
    ]>(quad)
    .tile::<m![KSpans], 1, m![
        { ClHeads },
        HeadSlot / 4 = 1 # 2,
        HeadQuad,
        KSpans = 1 # KSpans,
        KSpan,
        Head
    ]>(k % KSpans::SIZE)
    .to_dm::<ClHeads, m![HeadQuad, 2, KSpan / 80], m![KSpan % 80, Head]>(&mut device.tdma);
    // SAFETY: `QSl == HeadQuad * 2` and `KSpan == KSl * KBlk`.
    unsafe { span.reshape() }
}

fn fill_key(device: &mut Device, key: KeyDm) -> KTrf {
    Transfer::<KTrf, Direct<Sub>>::new().forward(device, &key)
}

/// Unscaled scores of a query tile against one key span.
fn score_span(device: &mut Device, query: &QHeadDm, key: &KTrf) -> ScoresDm {
    Contract::<ScoresDm, Switch<Main>>::new().forward(device, (query, key))
}

/// Span `k` of head slot `h`, a copy for each of the eight query slice groups.
fn load_span(device: &mut Device, heads: &SlotHbm<KeyCap>, span: (usize, usize)) -> KeyDm {
    let span = Transfer::<KSpanDm, Tdma>::new().forward(device, (heads, span));
    // SAFETY: eight copies match `QSl` and `KSpan == KSl * KBlk`.
    unsafe { span.reshape() }
}

/// A value span, and its channels' place above eight copies of its visibility.
fn load_values(
    device: &mut Device,
    tiles: &impl Tiles,
    visible: &VisibleHbm,
    at: (usize, usize),
) -> (SquaresDm, ValuesDm) {
    let span = tiles.values(device, at);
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
    visible
        .view()
        .tile::<m![KSpans], 1, m![KSpans = 1 # KSpans, KSl, Ones, KBlk]>(at.1)
        .to_dm_view(&mut device.tdma, ones);
    (span, staged)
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
    Transpose2d::<PaddedValuesDm, Direct<Sub>>::new().forward(device, (&span, head));
    staged
}

/// Weighs a span under its raised maximum `peak`.
fn weigh_span(device: &mut Device, scores: &ScoresDm, peak: &RowsF32Dm) -> WeightsDm {
    let spread = Transfer::<SpreadF32Vrf, Switch<Sub>>::new().forward(device, peak);
    // SAFETY: every key slice of a query group holds the same copy.
    let spread: Vrf<ClHeads, KeySlice, m![QSub, QRows]> = unsafe { spread.reshape() };
    ShiftExp::<WeightsDm, Direct<Sub>, SCALE>::new().forward(device, (scores, &spread))
}

fn raise_peak(device: &mut Device, scores: &ScoresDm, previous: &RowsF32Vrf) -> RowsF32Dm {
    RaiseMax::<SCALE, RowsF32Dm, Direct<Main>>::new().forward(device, (scores, previous))
}

/// Key spans that hold `rows` keys: an odd number, and at least the three a tile's steps take.
fn key_spans(rows: usize) -> usize {
    (rows.div_ceil(KSpan::SIZE) / 2).max(1) * 2 + 1
}

/// Exact online softmax over an odd number of key spans.
fn attend(
    device: &mut Device,
    heads: SlotHeads<'_>,
    visible: &VisibleHbm,
    live_joined_rows: usize,
) -> JoinedAttnHbm {
    let attended = JoinedHeadsHbm::new();
    let spans = key_spans(live_joined_rows);
    let tails = live_joined_rows.div_ceil(QTail::SIZE);
    let floor = Fill::<RowsF32Dm, NEG_LARGE>::new().forward(device, ());
    let slots = SlotTiles(heads);
    let count = tails / 4 * ClusterHeads::SIZE;
    let attended = Attend(&slots, visible, &floor).all(device, spans, count, attended);
    // Full capacity leaves no tail, and a chain of no tiles still reads its first.
    let first = (tails / 4 * 4).min(const { JoinedCap::SIZE / QTail::SIZE - 1 });
    let quads = QuadTiles(heads, first);
    let count = tails % 4 * QuadTiles::QUADS;
    let attended = Attend(&quads, visible, &floor).all(device, spans, count, attended);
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

/// Exact online softmax of query tiles over the visible keys. `.2` is the row maximum of no rows.
struct Attend<'a, T>(&'a T, &'a VisibleHbm, &'a RowsF32Dm);

impl<T: Tiles> Attend<'_, T> {
    /// Attends `count` tiles to `spans` key spans each. A tile's last span is weighed beside the
    /// scores of the next tile's first, so `Main` does not wait between two tiles.
    ///
    /// Every step reads one score buffer and writes the other, so a loop trip takes two steps: it
    /// returns its state to the buffers it came in, which it cannot reuse in between.
    fn all(
        &self,
        device: &mut Device,
        spans: usize,
        count: usize,
        mut attended: JoinedHeadsHbm,
    ) -> JoinedHeadsHbm {
        let once = count.min(1);
        // The last tile starts itself again, and nothing reads those scores.
        let next = |tile: usize| (tile + 1).min(count - 1);
        let mut queries = self.0.queries(device, 0);
        let mut scored = self.start(device, &queries);
        for pair in 0..count / 2 {
            let (even, odd) = (2 * pair, 2 * pair + 1);
            let odd_queries = self.0.queries(device, odd);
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
            queries = self.0.queries(device, next(odd));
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
        let Self(tiles, visible, floor) = *self;
        let key = tiles.keys(device, (0, 0));
        let key = fill_key(device, key);
        let scores = score_span(device, queries, &key);
        let next_key = tiles.keys(device, (0, 1));
        let next = load_values(device, tiles, visible, (0, 0));
        let previous = Transfer::<RowsF32Vrf, Direct<Sub>>::new().forward(device, floor);
        let sums = Zero::<SumsDm>::new().forward(device, ());
        let peak = raise_peak(device, &scores, &previous);
        let key = fill_key(device, next_key);
        let values = stage_values(device, next);
        let values = Transfer::<VTrf, Direct<Sub>>::new().forward(device, &values);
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
        let Self(tiles, visible, floor) = *self;
        // A load waits for all that `Main` was given before it: here the row maximum, not a score.
        let next_key = tiles.keys(device, key);
        let next = load_values(device, tiles, visible, values);
        // `Main` has time under the exponential, and the engine is free until that starts.
        let factor = Decay::<RowsF32Dm, Direct<Main>>::new()
            .forward(device, (&scored.previous, &scored.peak));
        let scores = score_span(device, queries, &scored.key);
        let weights = weigh_span(device, &scored.scores, &scored.peak);
        let product =
            Contract::<SumsDm, Direct<Main>>::new().forward(device, (&weights, &scored.values));
        let peak = if LAST { floor } else { &scored.peak };
        let previous = Transfer::<RowsF32Vrf, Direct<Sub>>::new().forward(device, peak);
        let factor = Transfer::<RowsF32Vrf, Direct<Sub>>::new().forward(device, &factor);
        let key = fill_key(device, next_key);
        let values = stage_values(device, next);
        let sums = Accumulate::<SumsDm, Direct<Main>>::new()
            .forward(device, (&scored.sums, &factor, &product));
        let peak = raise_peak(device, &scores, &previous);
        // The contraction no longer reads its bank.
        let values = Transfer::<VTrf, Direct<Sub>>::new().forward(device, &values);
        Scored {
            scores,
            values,
            previous,
            peak,
            sums,
            key,
        }
    }

    /// Stores the means of `tile`, whose sums the step after its last span clears.
    fn store(
        &self,
        device: &mut Device,
        tile: usize,
        ended: &Scored,
        attended: JoinedHeadsHbm,
    ) -> JoinedHeadsHbm {
        let means = mean_of(device, &ended.sums);
        self.0.store(device, attended, tile, means)
    }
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
    let mass: Vrf<ClHeads, Pair<m![QSl], m![QSub]>, m![QRows, 1 # 8]> = device
        .sub
        .begin(mass)
        .fetch::<m![QRows], m![1 # 8]>()
        .collect::<m![QRows], m![1 # 8]>()
        .to_vrf();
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
    Target::<Divide, MeanDm, Direct<Sub>>::default().forward(device, (values, &mass))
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
    plan: BlockPlan,
) -> (HiddenHbm, HiddenHbm) {
    let gain = rows_gain(device, &weights.norm2);
    let weight = Transfer::<OutWeightBcastDm, Tdma>::new().forward(device, &weights.out_proj);
    // SAFETY: both clusters hold the same copy.
    let weight: OutWeightDm = unsafe { weight.reshape() };

    let mut closed = (HiddenHbm::new(), HiddenHbm::new());
    if plan.a2a_pdma {
        // A tile is copied under the projections before its exchange: an exchange waits for its
        // copies where it is issued, and everything behind it waits too.
        let last = row_tiles - 1;
        let own = |device: &mut Device, tile: usize| {
            let mut owned = OwnedHbm::<GroupTile>::new();
            for peer in 0..Source::SIZE {
                let from = peer * row_tiles + tile.min(last);
                owned = own_rows(device, owned, (peer, 0), attended, from);
            }
            owned
        };
        let exchange = |device: &mut Device, owned: &OwnedHbm<GroupTile>| -> AttendedTileHbm {
            let tile = Transfer::<ExchangedTileHbm, AllToAll<Pdma>>::new().forward(device, owned);
            // SAFETY: `Source` and `ChipAxis` name the same four chips, and groups are contiguous.
            unsafe { tile.reshape() }
        };
        let owned = own(device, 0);
        let first = exchange(device, &owned);
        let owned = own(device, 1);
        let mut odd_window = exchange(device, &owned);
        let mut even_owned = own(device, 2);
        let mut act = load_attended(device, (&first, 0));
        let mut register = fill_attended(device, &act, 0);
        for pair in 0..row_tiles / 2 {
            let (even, odd) = (2 * pair, 2 * pair + 1);
            let mut out = PartsDm::new();
            project_half(device, &register, &weight, &mut out, 0);
            let even_window = exchange(device, &even_owned);
            let odd_owned = own(device, odd + 2);
            let odd_act = load_attended(device, (&odd_window, 0));
            let second = fill_attended(device, &act, 1);
            project_half(device, &second, &weight, &mut out, 1);
            let third = fill_attended(device, &odd_act, 0);

            let mut odd_out = PartsDm::new();
            project_half(device, &third, &weight, &mut odd_out, 0);
            // The transfers complete in order, so the closing tile's come before the next rows'.
            let staged;
            (staged, closed) = stage_attended(device, &out, even, (input, mods), closed, plan);
            odd_window = exchange(device, &odd_owned);
            even_owned = own(device, even + 4);
            act = load_attended(device, (&even_window, 0));
            let fourth = fill_attended(device, &odd_act, 1);
            closed = close_attended(device, staged, even, &gain, closed, plan);
            project_half(device, &fourth, &weight, &mut odd_out, 1);
            register = fill_attended(device, &act, 0);
            let staged;
            (staged, closed) = stage_attended(device, &odd_out, odd, (input, mods), closed, plan);
            closed = close_attended(device, staged, odd, &gain, closed, plan);
        }
        for _ in 0..row_tiles % 2 {
            let mut out = PartsDm::new();
            project_half(device, &register, &weight, &mut out, 0);
            let second = fill_attended(device, &act, 1);
            project_half(device, &second, &weight, &mut out, 1);
            let staged;
            (staged, closed) =
                stage_attended(device, &out, row_tiles - 1, (input, mods), closed, plan);
            closed = close_attended(device, staged, row_tiles - 1, &gain, closed, plan);
        }
    } else {
        let mut owned = OwnedHbm::<LocalGroups>::new();
        for peer in 0..Source::SIZE {
            for tile in 0..row_tiles {
                owned = own_rows(
                    device,
                    owned,
                    (peer, tile),
                    attended,
                    peer * row_tiles + tile,
                );
            }
        }
        let exchanged = Transfer::<ExchangedHbm, AllToAll<Tdma>>::new().forward(device, &owned);
        // SAFETY: `Source` and `ChipAxis` name the same four chips, and groups are contiguous.
        let local: AttendedHbm = unsafe { exchanged.reshape() };
        for tile in 0..row_tiles {
            let act = load_attended(device, (&local, tile));
            let mut out = PartsDm::new();
            let first = fill_attended(device, &act, 0);
            project_half(device, &first, &weight, &mut out, 0);
            let second = fill_attended(device, &act, 1);
            project_half(device, &second, &weight, &mut out, 1);
            let staged;
            (staged, closed) = stage_attended(device, &out, tile, (input, mods), closed, plan);
            closed = close_attended(device, staged, tile, &gain, closed, plan);
        }
    }
    closed
}

/// Copies compact row tile `from` to row tile `tile` of the rows `peer` owns.
fn own_rows<Rows: AxisName>(
    device: &mut Device,
    mut owned: OwnedHbm<Rows>,
    (peer, tile): (usize, usize),
    attended: &JoinedAttnHbm,
    from: usize,
) -> OwnedHbm<Rows> {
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
            Rows / 16,
            JoinedGroups % 16,
            PaddedAttended / 32 = 56,
            Row,
            PaddedAttended % 32
        ]>()
    }
    .tile::<m![Source], 1, m![
        Source = 1 #{!} 4,
        Rows / 16,
        JoinedGroups % 16,
        PaddedAttended / 32 = 56,
        Row,
        PaddedAttended % 32
    ]>(peer)
    .tile::<m![Rows / 16], 1, m![
        Source = 1 #{!} 4,
        Rows / 16 = 1 #{!} (Rows / 16),
        JoinedGroups % 16,
        PaddedAttended / 32 = 56,
        Row,
        PaddedAttended % 32
    ]>(tile);
    rows.to_hbm_view(&mut device.tdma, into);
    owned
}

fn load_attended<Groups: AxisName>(
    device: &mut Device,
    (attended, tile): (&Hbm<m![Source, { AttendedRows<Groups> }]>, usize),
) -> OutAct {
    let tile = InnerTile::<{ GroupTile::SIZE }>(tile);
    let act = Transfer::<OutActDm, Tdma>::new().forward(device, (attended, tile));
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
    FillRows::<OutRegister>::new().forward(device, rows)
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
    (mut residual, normed): (HiddenHbm, HiddenHbm),
    plan: BlockPlan,
) -> ((RowsDm, RowsDm, AttendedParams), (HiddenHbm, HiddenHbm)) {
    let params = (
        rows_param(device, mods, 2, tile),
        rows_param(device, mods, 3, tile),
        rows_param(device, mods, 4, tile),
    );
    let base = Transfer::<RowsDm, Tdma>::new().forward(device, (input, tile));
    let out = if plan.dm_fuse {
        Transfer::<RowsDm, Tdma>::new().forward(device, out)
    } else {
        residual = Transfer::<HiddenHbm, Tdma>::new().forward(device, (residual, tile, out));
        Transfer::<RowsDm, Tdma>::new().forward(device, (&residual, tile))
    };
    ((out, base, params), (residual, normed))
}

/// Closes row tile `tile` of the residual with its projection, and norms it for the feed-forward.
fn close_attended(
    device: &mut Device,
    (out, base, (gate, shift, scale)): (RowsDm, RowsDm, AttendedParams),
    tile: usize,
    gain: &RowsGainDm,
    (mut residual, mut normed): (HiddenHbm, HiddenHbm),
    plan: BlockPlan,
) -> (HiddenHbm, HiddenHbm) {
    let gate = Transfer::<RowsGateVrf, Direct<Sub>>::new().forward(device, &gate);
    let sum = scale_add(device, &out, &gate, &base, plan.ve_sub);
    residual = Transfer::<HiddenHbm, Tdma>::new().forward(device, (residual, tile, &sum));
    let norm = norm_modulate(device, &sum, gain, (&scale, &shift), plan.ve_sub);
    normed = Transfer::<HiddenHbm, Tdma>::new().forward(device, (normed, tile, &norm));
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
    plan: BlockPlan,
) -> HiddenHbm {
    #[unroll]
    for half in 0..2 {
        let bands = row_tiles * const { GroupTile::SIZE / Band::SIZE };
        let weights_up = (&weights.gate_proj[half], &weights.up_proj[half]);
        let inter = gate_up(device, normed, weights_up, bands, plan);
        // SAFETY: `InterHalf == InterPair * InterTile` in contiguous order.
        let inter: InterHalfHbm = unsafe { inter.reshape() };
        let down_w =
            Transfer::<DownWeightBcastDm, Tdma>::new().forward(device, &weights.down_proj[half]);
        // SAFETY: both clusters hold the same copy.
        let down_w: DownWeightDm = unsafe { down_w.reshape() };
        residual = add_down(device, &inter, &down_w, mods, residual, row_tiles, plan);
    }
    residual
}

fn load_up(device: &mut Device, normed: &HiddenHbm, band: usize) -> UpAct {
    let act = Transfer::<UpActDm, Tdma>::new().forward(device, (normed, band));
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
    FillRows::<UpRegister>::new().forward(device, rows)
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

fn swiglu(device: &mut Device, gate: &InterDm, up: &InterDm, ve_sub: bool) -> InterDm {
    if ve_sub {
        Target::<SwiGlu, InterDm, Direct<Sub>>::default().forward(device, (gate, up))
    } else {
        Target::<SwiGlu, InterDm, Direct<Main>>::default().forward(device, (gate, up))
    }
}

/// The gated intermediate features of every row band. A register fills under the
/// projections of the one before it, and the next tile starts before `Sub` gates this one.
fn gate_up(
    device: &mut Device,
    normed: &HiddenHbm,
    (gate_w, up_w): (&MlpUpWeightHbm, &MlpUpWeightHbm),
    bands: usize,
    plan: BlockPlan,
) -> InterHbm {
    let mut inter = InterHbm::new();
    // The first gates need no more than the first rows and one weight, so the other loads under them.
    let mut act = load_up(device, normed, 0);
    let mut first = fill_up(device, &act, 0);
    let gate_w = &Transfer::<UpWeightDm, Tdma>::new().forward(device, gate_w);
    let up_w = &Transfer::<UpWeightDm, Tdma>::new().forward(device, up_w);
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
        let gated = swiglu(device, &gate, &up, plan.ve_sub);
        inter = Transfer::<InterHbm, Tdma>::new().forward(device, (inter, even, &gated));
        project_up(device, &third, up_w, &mut odd_up, 0);
        let fourth = fill_up(device, &odd_act, 1);
        project_up(device, &fourth, gate_w, &mut odd_gate, 1);
        first = fill_up(device, &act, 0);
        project_up(device, &fourth, up_w, &mut odd_up, 1);
        let gated = swiglu(device, &odd_gate, &odd_up, plan.ve_sub);
        inter = Transfer::<InterHbm, Tdma>::new().forward(device, (inter, odd, &gated));
    }
    for _ in 0..bands % 2 {
        let (mut gate, mut up) = (InterDm::new(), InterDm::new());
        project_up(device, &first, gate_w, &mut gate, 0);
        project_up(device, &first, up_w, &mut up, 0);
        let second = fill_up(device, &act, 1);
        project_up(device, &second, gate_w, &mut gate, 1);
        project_up(device, &second, up_w, &mut up, 1);
        let gated = swiglu(device, &gate, &up, plan.ve_sub);
        inter = Transfer::<InterHbm, Tdma>::new().forward(device, (inter, bands - 1, &gated));
    }
    inter
}

fn load_down(device: &mut Device, inter: &InterHalfHbm, tile: usize) -> DownAct {
    let act = Transfer::<DownActDm, Tdma>::new().forward(device, (inter, tile));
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
    FillRows::<DownRegister>::new().forward(device, rows)
}

/// Adds the gated down projection of every row tile to the residual, staged as [`gate_up`] is.
fn add_down(
    device: &mut Device,
    inter: &InterHalfHbm,
    weight: &DownWeightDm,
    mods: &Modulation,
    mut residual: HiddenHbm,
    row_tiles: usize,
    plan: BlockPlan,
) -> HiddenHbm {
    let load =
        |device: &mut Device, residual: &HiddenHbm, tile: usize| -> (PartsDm, PartsParamDm) {
            let at = (tile.min(mods.1), 5);
            let gate = Transfer::<PartsParamDm, Tdma>::new().forward(device, (&mods.0, at));
            let base = Transfer::<PartsDm, Tdma>::new().forward(device, (residual, tile));
            (base, gate)
        };
    let close = |device: &mut Device,
                 down: &PartsDm,
                 (base, gate): &(PartsDm, PartsParamDm),
                 residual,
                 tile| {
        let gate = Transfer::<PartsGateVrf, Direct<Sub>>::new().forward(device, gate);
        let sum = scale_add(device, down, &gate, base, plan.ve_sub);
        Transfer::<HiddenHbm, Tdma>::new().forward(device, (residual, tile, &sum))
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

fn scale_add<C: M, S: M, E: crate::tensor::map::ConstMapping + 'static, Y: M>(
    device: &mut Device,
    a: &DmTensor<bf16, Chip, C, S, E>,
    scale: &VrfTensor<f32, Chip, C, S, Y>,
    b: &DmTensor<bf16, Chip, C, S, E>,
    ve_sub: bool,
) -> DmTensor<bf16, Chip, C, S, E> {
    if ve_sub {
        Target::<ScaleAdd, DmTensor<bf16, Chip, C, S, E>, Direct<Sub>>::default()
            .forward(device, (a, scale, b))
    } else {
        Target::<ScaleAdd, DmTensor<bf16, Chip, C, S, E>, Direct<Main>>::default()
            .forward(device, (a, scale, b))
    }
}
