//! Four-chip joint block over atomic ops with exact online-softmax attention and explicit
//! strategy choices (`ag_pdma`, `a2a_pdma`, `ve_sub`, `dm_fuse`).
//!
//! - Hidden rows lie in HBM as groups of 16 rows by parts of 168 features, so a slice's run of a
//!   tile is 21 whole 256-byte bursts. `local_rows` is a multiple of 256.
//! - The clusters split a tile's rows and share every weight. A register of 64 rows meets each
//!   weight, and the slices of 32 input parts sum their partials.
//! - Queries, keys and values are compact over the live rows of all chips; hidden and attended
//!   rows keep each chip's capacity.

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::{
    attention::{Accumulate, Decay, RaiseMax, ShiftExp},
    linear::contract::{
        Contract,
        rows::{FillRows, ProjectRows, RowRegister},
    },
    method::{Direct, Main, Pdma, Sub, Switch, Target, Tdma},
    normalization::RmsNorm,
    pointwise::{Divide, Fill, Modulate, ScaleAdd, SwiGlu, Transpose2d, Zero},
    rotary::RotateHalves,
    transfer::{AllGather, AllToAll, InnerTile, TileWindow, Transfer},
};

pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;
/// FP32 bits of `1 / sqrt(Head)`.
pub const SCALE: usize = (core::f32::consts::FRAC_1_SQRT_2 / 8.0).to_bits() as usize;
const _: () = assert!(Head::SIZE == 128 && SCALE == 0x3db5_04f3);
const NEG_LARGE: u32 = (-1.0e30_f32).to_bits();

axes![
    ChipAxis = 4,
    Source = 4,
    LocalCap = 10240,
    LocalGroups = 640,
    JoinedCap = 40960,
    JoinedGroups = 2560,
    KeyCap = 47104,
    KeyGroups = 2944,
    RowTile = 256,
    GroupTile = 16,
    GroupBlock = 8,
    WindowGroups = 64,
    Row = 16,
    Width = 5376,
    Time = 2816,
    ModRows = 8,
    ModChunks = 6,
    LocalMod = 8064,
    FullMod = 32256,
    HeadPad = 16,
    HeadSlot = 8,
    HeadLanes = 2048,
    ClusterHeads = 7,
    Head = 128,
    Channel = 136,
    Ones = 8,
    LocalAttended = 1792,
    PaddedAttended = 2048,
    InterPair = 2,
    SpanGroups = 128,
    InterTile = 3584,
    InterHalf = 7168,
    QTile = 4096,
    QTail = 1024,
    HeadQuad = 4,
    QSl = 8,
    QSub = 32,
    QRows = 16,
    KSpans = 23,
    KSpan = 2048,
    KSl = 32,
    KBlk = 64,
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
type JoinedHiddenHbm = RowsHbm<JoinedGroups>;
/// One row tile of every chip.
type WindowHbm = Hbm<m![ChipAxis, GroupTile, Width / 168, Row, Width % 168]>;
/// The time features with a one in column 2688, where the modulation weights hold their bias.
pub type TimeHbm = Hbm<m![ModRows, Time]>;
pub type RotHbm = Hbm<m![JoinedGroups, Row, Head % (Head / 2)]>;
/// One per visible key and zero per padding key, for every query's softmax mass. The two spans
/// after the last, odd one repeat the first two.
pub type VisibleHbm = Hbm<m![KSpans, KSl, Ones, KBlk]>;
type LocalModHbm = Hbm<m![ModRows, LocalMod / 2688, LocalMod % 2688]>;
type ModHbm = Hbm<m![ModRows, FullMod]>;
type ModChunksHbm = Hbm<m![ModRows, ModChunks, Width]>;
/// Heads 7 and 15 are padding: head `8 * c + s` is the head that cluster `c` attends in slot `s`.
type HeadsHbm<Groups> = Hbm<m![HeadPad, Groups, Row, Head]>;
type SlotHbm<Rows> = Hbm<m![{ ClHeads }, HeadSlot, Rows, Head]>;
/// Slot 7 is padding, so a row's attended features are its leading 1792.
type JoinedHeadsHbm = Hbm<m![JoinedCap, HeadSlot, { ClHeads }, Head]>;
type JoinedAttnHbm = Hbm<m![JoinedCap, PaddedAttended]>;
/// Attended rows by the chip that owns them, `Rows` at a time.
type OwnedHbm<Rows> = Hbm<m![Source, Rows, LocalAttended]>;
type ExchangedHbm = HbmTensor<bf16, m![Source], m![ChipAxis, LocalCap, LocalAttended]>;
type AttendedHbm = Hbm<m![Source, LocalGroups, Row, LocalAttended]>;
/// One row tile of this chip from every source chip.
type ExchangedTileHbm = HbmTensor<bf16, m![Source], m![ChipAxis, RowTile, LocalAttended]>;
type AttendedTileHbm = Hbm<m![Source, GroupTile, Row, LocalAttended]>;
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
        Time / 704,
        LocalMod % 168,
        Time % 704
    ],
>;
pub type NormWeightHbm = Hbm<m![Width]>;
pub type HeadNormWeightHbm = Hbm<m![Head]>;
pub type QkvWeightHbm = Hbm<m![HeadLanes / 256, Width / 168, HeadLanes % 256, Width % 168]>;
pub type OutWeightHbm = Hbm<
    m![
        Width / 672,
        Source,
        LocalAttended / 224,
        Width % 672,
        LocalAttended % 224
    ],
>;
pub type MlpUpWeightHbm = Hbm<m![InterTile / 448, Width / 168, InterTile % 448, Width % 168]>;
pub type MlpDownWeightHbm = Hbm<m![Width / 672, InterHalf / 224, Width % 672, InterHalf % 224]>;

type AdalnSlice = m![1 # 8, LocalMod % 1344 / 168, Time / 704];
type TimeDm = Dm<ClRep, m![64, Time / 704], m![ModRows, Time % 704]>;
type TimeTrf = Trf<ClLocalMod, AdalnSlice, m![ModRows], Pair<m![1], m![Time % 704]>>;
type AdalnWeightDm = Dm<ClLocalMod, AdalnSlice, m![LocalMod % 168, Time % 704]>;
type LocalModDm = Dm<ClLocalMod, m![1 # 8, LocalMod % 1344 / 168, 4], m![ModRows, LocalMod % 168]>;

/// A row tile with its feature parts innermost, as a row's statistics reduce.
type RowsDm = Dm<ClTile, m![GroupTile % 8, Width / 168], m![Row, Width % 168]>;
/// A row tile with its row groups innermost, as a projection leaves it.
type PartsDm = Dm<ClTile, m![Width / 168, GroupTile % 8], m![Row, Width % 168]>;
type RowsGainDm = Dm<ClTile, m![GroupTile % 8, Width / 168], m![Width % 168]>;
type RowsParamBcastDm = Dm<ClRep, m![8, Width / 168], m![Width % 168]>;
type RowsParamDm = Dm<ClTile, m![8, Width / 168], m![Width % 168]>;
type RowsGateVrf = Vrf<ClTile, m![GroupTile % 8, Width / 168], m![Width % 168]>;
type PartsParamBcastDm = Dm<ClRep, m![Width / 168, 8], m![Width % 168]>;
type PartsGateVrf = Vrf<ClTile, m![Width / 168, GroupTile % 8], m![Width % 168]>;

/// Row groups of a block, eight rows each.
type BlockGroups = m![GroupBlock % 4, Row / 8];
type QkvSlice = m![HeadLanes / 256, Width / 168];
type QkvActDm = Dm<ClBlock, m![8, Width / 168], m![GroupBlock % 4, Row, Width % 168]>;
type QkvAct = Dm<ClBlock, QkvSlice, m![GroupBlock % 4, Row, Width % 168]>;
type QkvRegister =
    RowRegister<Chip, ClBlock, QkvSlice, m![Row % 8], BlockGroups, Width, Broadcast<168>>;
type QkvWeightBcastDm = Dm<ClRep, QkvSlice, m![HeadLanes % 256, Width % 168]>;
type QkvWeightDm = Dm<ClBlock, QkvSlice, m![HeadLanes % 256, Width % 168]>;
type LanesSlice = m![HeadLanes / 256, [HeadLanes % 256 / 128, { BlockGroups }] # 32];
type LanesDm = Dm<ClBlock, LanesSlice, m![Row % 8, HeadLanes % 128]>;
type HeadsSlice = m![HeadPad / 2, [HeadPad % 2, { BlockGroups }] # 32];
/// Whole heads of a block, eight rows a slice.
type HeadsDm = Dm<ClBlock, HeadsSlice, m![Row % 8, Head]>;
type StripSlice = m![HeadPad, GroupTile % 8, Row / 8];
/// Whole heads of a key span over all slices.
type HeadSpanDm =
    Dm<m![SpanGroups / 64], m![HeadPad, SpanGroups % 64 / 4], m![SpanGroups % 4, Row, Head]>;
/// Whole heads of a row tile over all slices.
type StripDm = Dm<ClTile, StripSlice, m![Row % 8, Head]>;
type HeadNormBcastDm = Dm<ClRep, m![256], m![Head]>;
type HeadNormDm = Dm<ClTile, StripSlice, m![Head]>;
type AngleBcastDm = Dm<ClTile, m![16, GroupTile % 8, Row / 8], m![Row % 8, Head % (Head / 2)]>;
type AngleDm = Dm<ClTile, StripSlice, m![Row % 8, Head % (Head / 2)]>;
type AngleVrf = Vrf<ClTile, StripSlice, m![Row % 8, Head % (Head / 2)]>;

/// Row groups of eight in one half of every group's 16 rows.
type HalfGroups = m![GroupTile % 8];
type OutSlice = m![Width / 672, Source, LocalAttended / 224];
type OutActDm =
    Dm<ClTile, m![8, Source, LocalAttended / 224], m![GroupTile % 8, Row, LocalAttended % 224]>;
type OutAct = Dm<ClTile, OutSlice, m![GroupTile % 8, Row, LocalAttended % 224]>;
type OutRegister =
    RowRegister<Chip, ClTile, OutSlice, m![Row % 8], HalfGroups, LocalAttended, Broadcast<224>>;
type OutWeightBcastDm = Dm<ClRep, OutSlice, m![Width % 672, LocalAttended % 224]>;
type OutWeightDm = Dm<ClTile, OutSlice, m![Width % 672, LocalAttended % 224]>;

type UpSlice = m![InterTile / 448, Width / 168];
type UpActDm = Dm<ClTile, m![8, Width / 168], m![GroupTile % 8, Row, Width % 168]>;
type UpAct = Dm<ClTile, UpSlice, m![GroupTile % 8, Row, Width % 168]>;
type UpRegister =
    RowRegister<Chip, ClTile, UpSlice, m![Row % 8], HalfGroups, Width, Broadcast<168>>;
type UpWeightBcastDm = Dm<ClRep, UpSlice, m![InterTile % 448, Width % 168]>;
type UpWeightDm = Dm<ClTile, UpSlice, m![InterTile % 448, Width % 168]>;
type InterDm = Dm<ClTile, m![InterTile / 112, GroupTile % 8], m![Row, InterTile % 112]>;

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
type KSpanDm = Dm<ClHeads, m![8, KSpan / 64], m![KSpan % 64, Head]>;
type KeySlice = Pair<m![QSl], m![KSl]>;
type KeyDm = Dm<ClHeads, KeySlice, m![KBlk, Head]>;
type KTrf =
    Trf<ClHeads, KeySlice, m![KBlk % 8], m![KBlk / 16, Head / 16, KBlk % 16 / 8, Head % 16]>;
type ValuesDm = Dm<ClHeads, KeySlice, m![Channel, KBlk]>;
type PaddedValuesDm = Dm<
    ClHeads,
    KeySlice,
    Pair<Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Bottom }>, Symbol<KBlk>>,
>;
type VTrf = Trf<ClHeads, KeySlice, m![Channel % 8], m![KBlk / 16, Channel / 8, KBlk % 16]>;
type ScoresDm = Dm<ClHeads, KeySlice, m![QSub, QRows, KBlk]>;
type QuerySlice = Pair<m![QSl], m![QSub]>;
/// A value a query row, in the slices that own the rows.
type RowsF32Dm = DmF32<ClHeads, QuerySlice, m![QRows]>;
type RowsF32Vrf = Vrf<ClHeads, QuerySlice, m![QRows]>;
/// A value a query row, a copy in every key slice.
type SpreadF32Dm = DmF32<ClHeads, Pair<m![QSl], m![32]>, m![QSub, QRows]>;
type SumsDm = DmF32<ClHeads, Pair<m![QSl], m![QSub]>, m![QRows, Channel]>;
type MeanDm = Dm<ClHeads, Pair<m![QSl], m![QSub]>, m![QRows, Head]>;
type MeanTileDm = Dm<ClHeads, m![QTile / 512, QTile % 512 / 16], m![QTile % 16, Head]>;

/// Structural strategy switches exposed to the choice contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockPlan {
    pub ag_pdma: bool,
    pub a2a_pdma: bool,
    pub ve_sub: bool,
    pub dm_fuse: bool,
}

impl BlockPlan {
    /// Floor-attacking production plan: tiled PDMA collectives, Sub VE offload, and DM fusion.
    pub const FLOOR: Self = Self {
        ag_pdma: true,
        a2a_pdma: true,
        ve_sub: true,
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
    input: &HiddenHbm,
    time: &TimeHbm,
    cos: &RotHbm,
    sin: &RotHbm,
    visible: &VisibleHbm,
    local_rows: &CountHbm,
    joined_rows: &CountHbm,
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
    let live_local = local_rows.extent::<m![LocalCap]>();
    let live_joined = joined_rows.extent::<m![JoinedCap]>();
    block_body(
        device,
        weights,
        input,
        time,
        cos,
        sin,
        visible,
        live_local,
        live_joined,
        plan,
    )
}

/// Production entrypoint passing `const PLAN` so all strategy branches fold to one arm.
#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn h3_v2_prod(
    device: &mut Device,
    weights: &BlockWeights,
    input: &HiddenHbm,
    time: &TimeHbm,
    cos: &RotHbm,
    sin: &RotHbm,
    visible: &VisibleHbm,
    local_rows: &CountHbm,
    joined_rows: &CountHbm,
) -> HiddenHbm {
    let live_local = local_rows.extent::<m![LocalCap]>();
    let live_joined = joined_rows.extent::<m![JoinedCap]>();
    block_body(
        device,
        weights,
        input,
        time,
        cos,
        sin,
        visible,
        live_local,
        live_joined,
        PLAN,
    )
}

/// Baseline entrypoint folded to `BlockPlan::TDMA`.
#[device(chip = 4)]
#[allow(clippy::too_many_arguments)]
pub fn h3_v2_tdma(
    device: &mut Device,
    weights: &BlockWeights,
    input: &HiddenHbm,
    time: &TimeHbm,
    cos: &RotHbm,
    sin: &RotHbm,
    visible: &VisibleHbm,
    local_rows: &CountHbm,
    joined_rows: &CountHbm,
) -> HiddenHbm {
    let live_local = local_rows.extent::<m![LocalCap]>();
    let live_joined = joined_rows.extent::<m![JoinedCap]>();
    block_body(
        device,
        weights,
        input,
        time,
        cos,
        sin,
        visible,
        live_local,
        live_joined,
        BlockPlan::TDMA,
    )
}

/// Device-resident weights for one 4-chip joint transformer block.
#[derive(DeviceSend)]
pub struct BlockWeights {
    pub adaln: AdalnWeightHbm,
    pub norm1: NormWeightHbm,
    pub q_proj: QkvWeightHbm,
    pub k_proj: QkvWeightHbm,
    pub v_proj: QkvWeightHbm,
    pub q_norm: HeadNormWeightHbm,
    pub k_norm: HeadNormWeightHbm,
    pub out_proj: OutWeightHbm,
    pub norm2: NormWeightHbm,
    pub gate_proj: [MlpUpWeightHbm; 4],
    pub up_proj: [MlpUpWeightHbm; 4],
    pub down_proj: [MlpDownWeightHbm; 2],
}

/// Executes one 4-chip joint block over `live_local_rows` rows a chip and `live_joined_rows` keys.
#[allow(clippy::too_many_arguments)]
pub fn block_body(
    device: &mut Device,
    weights: &BlockWeights,
    input: &HiddenHbm,
    time: &TimeHbm,
    cos: &RotHbm,
    sin: &RotHbm,
    visible: &VisibleHbm,
    live_local_rows: usize,
    live_joined_rows: usize,
    plan: BlockPlan,
) -> HiddenHbm {
    let row_tiles = live_local_rows.div_ceil(RowTile::SIZE);
    let mods = device.scope("modulation", |d| modulation(d, weights, time));
    let normed = device.scope("norm_input", |d| {
        norm_input(d, &weights.norm1, input, &mods, row_tiles, plan)
    });
    let (query, key, value) = device.scope("project_heads", |d| {
        let live = (row_tiles, live_joined_rows);
        project_heads(d, weights, &normed, (cos, sin), live, plan)
    });
    let attended = device.scope("attend", |d| {
        attend(d, (&query, &key, &value), visible, live_joined_rows)
    });
    let (residual, normed) = device.scope("project_attended", |d| {
        project_attended(d, weights, &attended, input, &mods, row_tiles, plan)
    });
    device.scope("feed_forward", |d| {
        feed_forward(d, weights, &normed, residual, &mods, row_tiles, plan)
    })
}

/// Every chip's copy of the six modulation chunks (shift, scale and gate of each half).
fn modulation(device: &mut Device, weights: &BlockWeights, time: &TimeHbm) -> ModChunksHbm {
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
    // SAFETY: `FullMod == ModChunks * Width` in contiguous row-major order.
    unsafe { mods.reshape() }
}

/// Modulation chunk `chunk`, or a gain, in every row group's slices of a row tile.
fn rows_param(device: &mut Device, mods: &ModChunksHbm, chunk: usize) -> RowsParamDm {
    let param = Transfer::<RowsParamBcastDm, Tdma>::new().forward(device, (mods, (0, chunk)));
    // SAFETY: both clusters hold the same copy.
    unsafe { param.reshape() }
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

fn norm_input(
    device: &mut Device,
    gain: &NormWeightHbm,
    input: &HiddenHbm,
    mods: &ModChunksHbm,
    row_tiles: usize,
    plan: BlockPlan,
) -> HiddenHbm {
    let shift = rows_param(device, mods, 0);
    let scale = rows_param(device, mods, 1);
    let gain = rows_gain(device, gain);
    let mut normed = HiddenHbm::new();
    for t in 0..row_tiles {
        let rows = Transfer::<RowsDm, Tdma>::new().forward(device, (input, t));
        let rows = norm_modulate(device, &rows, &gain, (&scale, &shift), plan.ve_sub);
        normed = Transfer::<HiddenHbm, Tdma>::new().forward(device, (normed, t, &rows));
    }
    normed
}

/// Gathers the normed rows and projects them into compact queries, keys and values. Padding keys
/// up to an odd number of spans repeat row tile 0 with zero values, so no row maximum moves; two
/// more spans repeat the first two.
fn project_heads(
    device: &mut Device,
    weights: &BlockWeights,
    normed: &HiddenHbm,
    rotation: (&RotHbm, &RotHbm),
    (row_tiles, live_joined_rows): (usize, usize),
    plan: BlockPlan,
) -> (SlotHbm<JoinedCap>, SlotHbm<KeyCap>, SlotHbm<KeyCap>) {
    let weight = |device: &mut Device, weight: &QkvWeightHbm| -> QkvWeightDm {
        let weight = Transfer::<QkvWeightBcastDm, Tdma>::new().forward(device, weight);
        // SAFETY: both clusters hold the same copy.
        unsafe { weight.reshape() }
    };
    let head_gain = |device: &mut Device, gain: &HeadNormWeightHbm| -> HeadNormDm {
        let gain = Transfer::<HeadNormBcastDm, Tdma>::new().forward(device, gain);
        // SAFETY: every slice holds the same copy.
        unsafe { gain.reshape() }
    };
    let projections = (
        weight(device, &weights.q_proj),
        weight(device, &weights.k_proj),
        weight(device, &weights.v_proj),
    );
    let gains = (
        head_gain(device, &weights.q_norm),
        head_gain(device, &weights.k_norm),
    );
    let mut heads = (HeadsHbm::new(), HeadsHbm::new(), HeadsHbm::new());
    let operands = (&projections, &gains, rotation);
    if plan.ag_pdma {
        // A window is projected while the next one arrives.
        let gather = |device: &mut Device, tile| -> RowsHbm<WindowGroups> {
            let window = TileWindow::<{ GroupTile::SIZE }>(tile);
            let window =
                Transfer::<WindowHbm, AllGather<Pdma>>::new().forward(device, (normed, window));
            // SAFETY: `WindowGroups == ChipAxis * GroupTile` in contiguous order.
            unsafe { window.reshape() }
        };
        let odd_windows = row_tiles % 2;
        let to = |tile: usize| move |peer: usize| peer * row_tiles + tile;
        let mut even = gather(device, 0);
        let mut odd = gather(device, odd_windows + 1);
        for _ in 0..odd_windows {
            let acts = load_tile(device, (&even, 0));
            (even, _, heads) = project_window(
                device,
                &acts,
                &even,
                (|peer| peer, to(0)),
                (&odd, 0),
                operands,
                heads,
                plan,
                |device| gather(device, 1),
            );
        }
        let mut acts = load_tile(device, (&even, 0));
        for pair in 0..row_tiles / 2 {
            let tile = odd_windows + 2 * pair;
            (even, acts, heads) = project_window(
                device,
                &acts,
                &even,
                (|peer| peer, to(tile)),
                (&odd, 0),
                operands,
                heads,
                plan,
                |device| gather(device, tile + 2),
            );
            (odd, acts, heads) = project_window(
                device,
                &acts,
                &odd,
                (|peer| peer, to(tile + 1)),
                (&even, 0),
                operands,
                heads,
                plan,
                |device| gather(device, tile + 3),
            );
        }
    } else {
        let joined = Transfer::<JoinedHiddenHbm, AllGather<Tdma>>::new().forward(device, normed);
        let tiles = const { LocalGroups::SIZE / GroupTile::SIZE };
        let mut acts = load_tile(device, (&joined, 0));
        for tile in 0..row_tiles {
            (_, acts, heads) = project_window(
                device,
                &acts,
                &joined,
                (|peer| peer * tiles + tile, |peer| peer * row_tiles + tile),
                (&joined, tile + 1),
                operands,
                heads,
                plan,
                |_| (),
            );
        }
    }
    let (query, mut key, mut value) = heads;

    let spans = 2 * (live_joined_rows.div_ceil(KSpan::SIZE) / 2) + 1;
    let tiles = ChipAxis::SIZE * row_tiles;
    let pad_key = load_strip(device, &key, 0);
    let pad_value = Zero::<StripDm>::new().forward(device, ());
    for pad in 0..spans * const { KSpan::SIZE / RowTile::SIZE } - tiles {
        let to = InnerTile::<{ GroupTile::SIZE }>(tiles + pad);
        key = Transfer::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (key, to, &pad_key));
        value =
            Transfer::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (value, to, &pad_value));
    }
    for span in 0..2usize {
        let (from, to) = (
            InnerTile::<{ SpanGroups::SIZE }>(span),
            InnerTile::<{ SpanGroups::SIZE }>(spans + span),
        );
        let head = Transfer::<HeadSpanDm, Tdma>::new().forward(device, (&key, from));
        key = Transfer::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (key, to, &head));
        let head = Transfer::<HeadSpanDm, Tdma>::new().forward(device, (&value, from));
        value = Transfer::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (value, to, &head));
    }
    // SAFETY: slot `s` of cluster `c` is head `8 * c + s`, and groups of 16 rows are contiguous.
    unsafe { (query.reshape(), key.reshape(), value.reshape()) }
}

type Heads = (
    HeadsHbm<JoinedGroups>,
    HeadsHbm<KeyGroups>,
    HeadsHbm<KeyGroups>,
);

type QkvOperands<'a> = (
    &'a (QkvWeightDm, QkvWeightDm, QkvWeightDm),
    &'a (HeadNormDm, HeadNormDm),
    (&'a RotHbm, &'a RotHbm),
);

fn load_block<Groups: AxisName>(
    device: &mut Device,
    rows: &RowsHbm<Groups>,
    block: usize,
) -> QkvAct {
    let act = Transfer::<QkvActDm, Tdma>::new().forward(device, (rows, block));
    // SAFETY: all eight output groups hold the same copy.
    unsafe { act.reshape() }
}

fn load_angle(device: &mut Device, table: &RotHbm, tile: usize) -> AngleDm {
    let angle = Transfer::<AngleBcastDm, Tdma>::new().forward(device, (table, tile));
    // SAFETY: every head's slices hold the same copy.
    unsafe { angle.reshape() }
}

fn project_block(device: &mut Device, register: &QkvRegister, weight: &QkvWeightDm) -> HeadsDm {
    let mut lanes = LanesDm::new();
    ProjectRows::<128>::new().forward(device, (register, weight, lanes.view_mut()));
    // SAFETY: `HeadLanes == HeadPad * Head` in the same order.
    unsafe { lanes.reshape() }
}

/// The rows of a tile's two blocks.
type TileActs = (QkvAct, QkvAct);

fn load_tile<Groups: AxisName>(
    device: &mut Device,
    (rows, tile): (&RowsHbm<Groups>, usize),
) -> TileActs {
    (
        load_block(device, rows, 2 * tile),
        load_block(device, rows, 2 * tile + 1),
    )
}

/// Projects a row tile, two blocks, into row tile `tile` of the heads. Returns the `following`
/// tile's rows and the register of its first block.
///
/// A block's rows arrive and fill the idle register bank under the projections before it, and
/// `Sub` rotates the tile's heads once both blocks are out: the projections' sums hold the vector
/// engine, so nothing is gained from rotating them earlier. `under` runs beside a projection.
#[allow(clippy::too_many_arguments)]
fn project_tile<Groups: AxisName, T>(
    device: &mut Device,
    (even, odd_act): (&QkvRegister, &QkvAct),
    tile: usize,
    (rows, following): (&RowsHbm<Groups>, usize),
    ((q_w, k_w, v_w), (q_gain, k_gain), (cos, sin)): QkvOperands,
    (mut query, mut key, mut value): Heads,
    plan: BlockPlan,
    under: impl FnOnce(&mut Device) -> T,
) -> (QkvRegister, TileActs, Heads, T) {
    let block = InnerTile::<{ GroupBlock::SIZE }>(2 * tile);
    let q = project_block(device, even, q_w);
    let odd = FillRows::<QkvRegister>::new().forward(device, odd_act.view());
    let k = project_block(device, even, k_w);
    query = Transfer::<HeadsHbm<JoinedGroups>, Tdma>::new().forward(device, (query, block, &q));
    let next = load_block(device, rows, 2 * following);
    let v = project_block(device, even, v_w);
    let under = under(device);
    key = Transfer::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (key, block, &k));
    let second = InnerTile::<{ GroupBlock::SIZE }>(2 * tile + 1);
    let q = project_block(device, &odd, q_w);
    value = Transfer::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (value, block, &v));
    let register = FillRows::<QkvRegister>::new().forward(device, next.view());
    let k = project_block(device, &odd, k_w);
    query = Transfer::<HeadsHbm<JoinedGroups>, Tdma>::new().forward(device, (query, second, &q));
    let q_raw = load_strip(device, &query, tile);
    let act = load_block(device, rows, 2 * following + 1);
    let v = project_block(device, &odd, v_w);
    key = Transfer::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (key, second, &k));
    let k_raw = load_strip(device, &key, tile);
    let cos = load_angle(device, cos, tile);
    let sin = load_angle(device, sin, tile);
    let cos = Transfer::<AngleVrf, Direct<Sub>>::new().forward(device, &cos);
    let sin = Transfer::<AngleVrf, Direct<Sub>>::new().forward(device, &sin);
    let strip = InnerTile::<{ GroupTile::SIZE }>(tile);
    let rotated = rotate_strip(device, &q_raw, q_gain, (&cos, &sin), plan.ve_sub);
    query =
        Transfer::<HeadsHbm<JoinedGroups>, Tdma>::new().forward(device, (query, strip, &rotated));
    let rotated = rotate_strip(device, &k_raw, k_gain, (&cos, &sin), plan.ve_sub);
    key = Transfer::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (key, strip, &rotated));
    value = Transfer::<HeadsHbm<KeyGroups>, Tdma>::new().forward(device, (value, second, &v));
    (register, (next, act), (query, key, value), under)
}

/// Projects the row tiles `from(peer)` of `rows` into `to(peer)` and loads the `following` tile.
///
/// The loaded rows cross a loop's trips in DM: a register that enters a loop stays pinned through
/// it, and there are two banks.
#[allow(clippy::too_many_arguments)]
fn project_window<Groups: AxisName, T>(
    device: &mut Device,
    (even, odd): &TileActs,
    rows: &RowsHbm<Groups>,
    (from, to): (impl Fn(usize) -> usize, impl Fn(usize) -> usize),
    following: (&RowsHbm<Groups>, usize),
    operands: QkvOperands,
    heads: Heads,
    plan: BlockPlan,
    under: impl FnOnce(&mut Device) -> T,
) -> (T, TileActs, Heads) {
    const { assert!(ChipAxis::SIZE == 4) };
    let even = FillRows::<QkvRegister>::new().forward(device, even.view());
    let (even, (_, odd), heads, _) = project_tile(
        device,
        (&even, odd),
        to(0),
        (rows, from(1)),
        operands,
        heads,
        plan,
        |_| (),
    );
    let (even, (_, odd), heads, _) = project_tile(
        device,
        (&even, &odd),
        to(1),
        (rows, from(2)),
        operands,
        heads,
        plan,
        |_| (),
    );
    let (even, (_, odd), heads, _) = project_tile(
        device,
        (&even, &odd),
        to(2),
        (rows, from(3)),
        operands,
        heads,
        plan,
        |_| (),
    );
    // Every row of the window is read, so `under` may refill its buffer.
    let (_, next, heads, under) = project_tile(
        device,
        (&even, &odd),
        to(3),
        following,
        operands,
        heads,
        plan,
        under,
    );
    (under, next, heads)
}

fn load_strip<Groups: AxisName>(
    device: &mut Device,
    heads: &HeadsHbm<Groups>,
    tile: usize,
) -> StripDm {
    let strip = InnerTile::<{ GroupTile::SIZE }>(tile);
    Transfer::<StripDm, Tdma>::new().forward(device, (heads, strip))
}

/// Normalizes a row tile of heads and rotates it by its rows' angles.
fn rotate_strip(
    device: &mut Device,
    raw: &StripDm,
    gain: &HeadNormDm,
    angles: (&AngleVrf, &AngleVrf),
    ve_sub: bool,
) -> StripDm {
    if ve_sub {
        let n = Target::<RmsNorm<Head, EPSILON, Chip, ()>, StripDm, Direct<Sub>>::default()
            .forward(device, (raw, gain));
        RotateHalves::<Direct<Sub>>::new().forward(device, (&n, angles))
    } else {
        let n = Target::<RmsNorm<Head, EPSILON, Chip, ()>, StripDm, Direct<Main>>::default()
            .forward(device, (raw, gain));
        RotateHalves::<Direct<Main>>::new().forward(device, (&n, angles))
    }
}

/// Where the query tiles of one lane of heads come from and their means go.
trait Lane {
    fn queries(&self, device: &mut Device, q: usize) -> QHeadDm;
    fn keys(&self, device: &mut Device, k: usize) -> KeyDm;
    fn values(&self, device: &mut Device, k: usize) -> KeyDm;
    fn store(
        &self,
        device: &mut Device,
        into: JoinedHeadsHbm,
        q: usize,
        means: MeanDm,
    ) -> JoinedHeadsHbm;
}

type SlotHeads<'a> = (
    &'a SlotHbm<JoinedCap>,
    &'a SlotHbm<KeyCap>,
    &'a SlotHbm<KeyCap>,
);

/// Head slot `.1`, a query tile at a time.
struct SlotLane<'a>(SlotHeads<'a>, usize);

/// The four head slots from `4 * .1`, a query tail of each at a time.
struct QuadLane<'a>(SlotHeads<'a>, usize);

impl Lane for SlotLane<'_> {
    fn queries(&self, device: &mut Device, q: usize) -> QHeadDm {
        let Self((query, _, _), h) = *self;
        let tile = Transfer::<QTileDm, Tdma>::new().forward(device, (query, (h, q)));
        // SAFETY: `QTile == QSl * QSub * QRows` preserves slice and row-major element order.
        unsafe { tile.reshape() }
    }

    fn keys(&self, device: &mut Device, k: usize) -> KeyDm {
        load_span(device, self.0.1, (self.1, k))
    }

    fn values(&self, device: &mut Device, k: usize) -> KeyDm {
        load_span(device, self.0.2, (self.1, k))
    }

    fn store(
        &self,
        device: &mut Device,
        into: JoinedHeadsHbm,
        q: usize,
        means: MeanDm,
    ) -> JoinedHeadsHbm {
        let Self(_, h) = *self;
        // SAFETY: inverse of the re-association in `queries`; slot `h` of cluster `c` leaves as
        // attended head `2 * h + c`.
        let means: MeanTileDm = unsafe { means.reshape() };
        Transfer::<JoinedHeadsHbm, Tdma>::new().forward(device, (into, (q, h), &means))
    }
}

impl Lane for QuadLane<'_> {
    fn queries(&self, device: &mut Device, q: usize) -> QHeadDm {
        let Self((query, _, _), quad) = *self;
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

    fn keys(&self, device: &mut Device, k: usize) -> KeyDm {
        load_quad(device, self.0.1, (self.1, k))
    }

    fn values(&self, device: &mut Device, k: usize) -> KeyDm {
        load_quad(device, self.0.2, (self.1, k))
    }

    fn store(
        &self,
        device: &mut Device,
        mut into: JoinedHeadsHbm,
        q: usize,
        means: MeanDm,
    ) -> JoinedHeadsHbm {
        let Self(_, quad) = *self;
        // SAFETY: inverse of the re-association in `queries`; slot `h` of cluster `c` leaves as
        // attended head `2 * h + c`.
        let means: Dm<ClHeads, m![HeadQuad, QTail / 512, QTail % 512 / 16], m![QTail % 16, Head]> =
            unsafe { means.reshape() };
        // SAFETY: rows of eight head slots are contiguous.
        let to = unsafe {
            into.view_mut().reshape::<Chip, m![
                JoinedCap / 1024,
                QTail,
                HeadSlot / 4,
                HeadQuad,
                { ClHeads },
                Head
            ]>()
        }
        .tile::<m![JoinedCap / 1024], 1, m![
            JoinedCap / 1024 = 1 #{!} 40,
            QTail,
            HeadSlot / 4,
            HeadQuad,
            { ClHeads },
            Head
        ]>(q)
        .tile::<m![HeadSlot / 4], 1, m![
            JoinedCap / 1024 = 1 #{!} 40,
            QTail,
            HeadSlot / 4 = 1 #{!} 2,
            HeadQuad,
            { ClHeads },
            Head
        ]>(quad);
        means.view().to_hbm_view(&mut device.tdma, to);
        into
    }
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
    .to_dm::<ClHeads, m![HeadQuad, 2, KSpan / 64], m![KSpan % 64, Head]>(&mut device.tdma);
    // SAFETY: `QSl == HeadQuad * 2` and `KSpan == KSl * KBlk`.
    unsafe { span.reshape() }
}

fn fill_key(device: &mut Device, key: &KeyDm) -> KTrf {
    Transfer::<KTrf, Direct<Main>>::new().forward(device, key)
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
    lane: &impl Lane,
    visible: &VisibleHbm,
    k: usize,
) -> (KeyDm, ValuesDm) {
    let span = lane.values(device, k);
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
        .tile::<m![KSpans], 1, m![KSpans = 1 # KSpans, KSl, Ones, KBlk]>(k)
        .to_dm_view(&mut device.tdma, ones);
    (span, staged)
}

fn stage_values(device: &mut Device, (span, mut staged): (KeyDm, ValuesDm)) -> ValuesDm {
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

/// The running row maximum and value sums of a query tile.
type Running = (RowsF32Dm, SumsDm);

/// Weighs a scored span on `Sub`, then starts its values' sums on `Main`.
fn weigh_span(
    device: &mut Device,
    scores: &ScoresDm,
    values: &ValuesDm,
    peak: &RowsF32Dm,
) -> (RowsF32Dm, RowsF32Vrf, SumsDm) {
    let prev = Transfer::<RowsF32Vrf, Direct<Sub>>::new().forward(device, peak);
    let peak = RaiseMax::<SCALE, RowsF32Dm, Direct<Sub>>::new().forward(device, (scores, &prev));
    let factor = Decay::<RowsF32Dm, Direct<Sub>>::new().forward(device, (&prev, &peak));
    let factor = Transfer::<RowsF32Vrf, Direct<Sub>>::new().forward(device, &factor);
    let spread = Transfer::<SpreadF32Dm, Switch<Sub>>::new().forward(device, &peak);
    // SAFETY: every key slice of a query group holds the same copy.
    let spread: DmF32<ClHeads, KeySlice, m![QSub, QRows]> = unsafe { spread.reshape() };
    let weights =
        ShiftExp::<ScoresDm, Direct<Sub>, SCALE>::new().forward(device, (scores, &spread));
    let values = Transfer::<VTrf, Direct<Main>>::new().forward(device, values);
    let product = Contract::<SumsDm, Direct<Main>>::new().forward(device, (&weights, &values));
    (peak, factor, product)
}

/// Exact online softmax over an odd number of key spans.
fn attend(
    device: &mut Device,
    heads: SlotHeads<'_>,
    visible: &VisibleHbm,
    live_joined_rows: usize,
) -> JoinedAttnHbm {
    let mut attended = JoinedHeadsHbm::new();
    let pairs = live_joined_rows.div_ceil(KSpan::SIZE) / 2;
    let tails = live_joined_rows.div_ceil(QTail::SIZE);
    for h in 0..ClusterHeads::SIZE {
        let lane = SlotLane(heads, h);
        attended = attend_lane(device, &lane, visible, pairs, (0, tails / 4), attended);
    }
    for quad in 0..const { HeadSlot::SIZE / HeadQuad::SIZE } {
        let lane = QuadLane(heads, quad);
        let tiles = (tails / 4 * 4, tails % 4);
        attended = attend_lane(device, &lane, visible, pairs, tiles, attended);
    }
    // SAFETY: `PaddedAttended == HeadSlot * 2 * Head` in contiguous row-major order.
    unsafe { attended.reshape() }
}

/// A query tile whose first span is scored: its queries, those scores, the register of its second
/// key span, and its first value span.
type Started = (QHeadDm, ScoresDm, KTrf, ValuesDm);

/// Attends `count` query tiles from `first`, a pair a trip to alternate their buffers.
fn attend_lane(
    device: &mut Device,
    lane: &impl Lane,
    visible: &VisibleHbm,
    pairs: usize,
    (first, count): (usize, usize),
    mut attended: JoinedHeadsHbm,
) -> JoinedHeadsHbm {
    let key = lane.keys(device, 0);
    let key = fill_key(device, &key);
    let queries = lane.queries(device, first);
    let scores = score_span(device, &queries, &key);
    let next_key = lane.keys(device, 1);
    let span = load_values(device, lane, visible, 0);
    let key = fill_key(device, &next_key);
    let values = stage_values(device, span);
    let mut even: Started = (queries, scores, key, values);
    for pair in 0..count / 2 {
        let q = first + 2 * pair;
        let odd;
        (odd, attended) = attend_tile(device, lane, visible, pairs, q, &even, attended);
        (even, attended) = attend_tile(device, lane, visible, pairs, q + 1, &odd, attended);
    }
    for _ in 0..count % 2 {
        let q = first + count - 1;
        (_, attended) = attend_tile(device, lane, visible, pairs, q, &even, attended);
    }
    attended
}

/// Attends query tile `q` and starts the next one. While `Sub` weighs span `k`, `Main` scores
/// span `k + 1`; while `Main` sums span `k`, the next values turn; and while it adds the sums, span
/// `k + 2` fills the register. The two spans after
/// the last repeat the first two, so the last step scores the next tile's first span.
fn attend_tile(
    device: &mut Device,
    lane: &impl Lane,
    visible: &VisibleHbm,
    pairs: usize,
    q: usize,
    (queries, first_scores, first_key, first_values): &Started,
    attended: JoinedHeadsHbm,
) -> (Started, JoinedHeadsHbm) {
    let start: Running = (
        Fill::<RowsF32Dm, NEG_LARGE>::new().forward(device, ()),
        Zero::<SumsDm>::new().forward(device, ()),
    );
    let step = |device: &mut Device,
                queries: &QHeadDm,
                k: usize,
                scores: &ScoresDm,
                key: &KTrf,
                values: &ValuesDm,
                (peak, sums): &Running| {
        let next_scores = score_span(device, queries, key);
        let next_key = lane.keys(device, k + 2);
        let span = load_values(device, lane, visible, k + 1);
        let (peak, factor, product) = weigh_span(device, scores, values, peak);
        let values = stage_values(device, span);
        let sums =
            Accumulate::<SumsDm, Direct<Main>>::new().forward(device, (sums, &factor, &product));
        let key = fill_key(device, &next_key);
        (next_scores, key, values, (peak, sums))
    };
    // The odd span count leaves an even number of steps between the first and the last.
    let (mut scores, mut key, mut values, mut running) = step(
        device,
        queries,
        0,
        first_scores,
        first_key,
        first_values,
        &start,
    );
    for pair in 0..pairs - 1 {
        let k = 2 * pair + 1;
        let odd = step(device, queries, k, &scores, &key, &values, &running);
        (scores, key, values, running) =
            step(device, queries, k + 1, &odd.0, &odd.1, &odd.2, &odd.3);
    }
    let k = 2 * pairs - 1;
    let odd = step(device, queries, k, &scores, &key, &values, &running);
    let next_queries = lane.queries(device, q + 1);
    let (scores, key, values, (_, sums)) =
        step(device, &next_queries, k + 1, &odd.0, &odd.1, &odd.2, &odd.3);
    let means = mean_of(device, &sums);
    let attended = lane.store(device, attended, q, means);
    ((next_queries, scores, key, values), attended)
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
    mods: &ModChunksHbm,
    row_tiles: usize,
    plan: BlockPlan,
) -> (HiddenHbm, HiddenHbm) {
    let gate = rows_param(device, mods, 2);
    let shift = rows_param(device, mods, 3);
    let scale = rows_param(device, mods, 4);
    let gain = rows_gain(device, &weights.norm2);
    // SAFETY: every row group holds the same copy.
    let gate: RowsGainDm = unsafe { gate.reshape() };
    let gate = Transfer::<RowsGateVrf, Direct<Sub>>::new().forward(device, &gate);
    let weight = Transfer::<OutWeightBcastDm, Tdma>::new().forward(device, &weights.out_proj);
    // SAFETY: both clusters hold the same copy.
    let weight: OutWeightDm = unsafe { weight.reshape() };

    let operands = AttendedOperands {
        input,
        gate: &gate,
        gain: &gain,
        params: (&scale, &shift),
    };
    let mut closed = (HiddenHbm::new(), HiddenHbm::new());
    if plan.a2a_pdma {
        // A tile is projected while the next one arrives.
        let exchange = |device: &mut Device, tile| -> AttendedTileHbm {
            let mut owned = OwnedHbm::<RowTile>::new();
            for peer in 0..Source::SIZE {
                owned = own_rows(device, owned, (peer, 0), attended, peer * row_tiles + tile);
            }
            let tile = Transfer::<ExchangedTileHbm, AllToAll<Pdma>>::new().forward(device, &owned);
            // SAFETY: `Source` and `ChipAxis` name the same four chips, and groups are contiguous.
            unsafe { tile.reshape() }
        };
        let first = exchange(device, 0);
        let mut odd_window = exchange(device, 1);
        let mut act = load_attended(device, (&first, 0));
        let mut register = fill_attended(device, &act, 0);
        for pair in 0..row_tiles / 2 {
            let (even, odd) = (2 * pair, 2 * pair + 1);
            // Both projections of a tile start before the exchange, which waits for its copies.
            let mut out = PartsDm::new();
            project_half(device, &register, &weight, &mut out, 0);
            let second = fill_attended(device, &act, 1);
            project_half(device, &second, &weight, &mut out, 1);
            let odd_act = load_attended(device, (&odd_window, 0));
            let even_window = exchange(device, even + 2);
            let third = fill_attended(device, &odd_act, 0);

            let mut odd_out = PartsDm::new();
            project_half(device, &third, &weight, &mut odd_out, 0);
            let fourth = fill_attended(device, &odd_act, 1);
            closed = close_attended(device, &out, even, &operands, closed, plan);
            project_half(device, &fourth, &weight, &mut odd_out, 1);
            act = load_attended(device, (&even_window, 0));
            odd_window = exchange(device, odd + 2);
            register = fill_attended(device, &act, 0);
            closed = close_attended(device, &odd_out, odd, &operands, closed, plan);
        }
        for _ in 0..row_tiles % 2 {
            let mut out = PartsDm::new();
            project_half(device, &register, &weight, &mut out, 0);
            let second = fill_attended(device, &act, 1);
            project_half(device, &second, &weight, &mut out, 1);
            closed = close_attended(device, &out, row_tiles - 1, &operands, closed, plan);
        }
    } else {
        let mut owned = OwnedHbm::<LocalCap>::new();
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
            closed = close_attended(device, &out, tile, &operands, closed, plan);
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
        attended
            .view()
            .reshape::<Chip, m![JoinedCap / 256, JoinedCap % 256, PaddedAttended]>()
    }
    .tile::<m![JoinedCap / 256], 1, m![
        JoinedCap / 256 = 1 # 160,
        JoinedCap % 256,
        PaddedAttended
    ]>(from)
    .tile::<m![PaddedAttended], 1792, m![
        JoinedCap / 256 = 1 # 160,
        JoinedCap % 256,
        PaddedAttended = 1792 # 2048
    ]>(0);
    // SAFETY: the copied rows keep the source row and feature names.
    let into = unsafe {
        owned
            .view_mut()
            .reshape::<Chip, m![Source, Rows / 256, JoinedCap % 256, PaddedAttended = 1792]>()
    }
    .tile::<m![Source], 1, m![
        Source = 1 #{!} 4,
        Rows / 256,
        JoinedCap % 256,
        PaddedAttended = 1792
    ]>(peer)
    .tile::<m![Rows / 256], 1, m![
        Source = 1 #{!} 4,
        Rows / 256 = 1 #{!} (Rows / 256),
        JoinedCap % 256,
        PaddedAttended = 1792
    ]>(tile);
    rows.to_hbm_view(&mut device.tdma, into);
    owned
}

struct AttendedOperands<'a> {
    input: &'a HiddenHbm,
    gate: &'a RowsGateVrf,
    gain: &'a RowsGainDm,
    params: (&'a RowsParamDm, &'a RowsParamDm),
}

fn load_attended<Groups: AxisName>(
    device: &mut Device,
    (attended, tile): (&Hbm<m![Source, Groups, Row, LocalAttended]>, usize),
) -> OutAct {
    let tile = InnerTile::<{ GroupTile::SIZE }>(tile);
    let act = Transfer::<OutActDm, Tdma>::new().forward(device, (attended, tile));
    // SAFETY: all eight output groups hold the same copy.
    unsafe { act.reshape() }
}

fn fill_attended(device: &mut Device, act: &OutAct, half: usize) -> OutRegister {
    let rows = act.view().tile::<m![Row / 8], 1, m![
        GroupTile % 8,
        Row / 8 = 1 # 2,
        Row % 8,
        LocalAttended % 224
    ]>(half);
    FillRows::<OutRegister>::new().forward(device, rows)
}

/// Closes row tile `tile` of the residual with its projection, and norms it for the feed-forward.
fn close_attended(
    device: &mut Device,
    out: &PartsDm,
    tile: usize,
    operands: &AttendedOperands<'_>,
    (mut residual, mut normed): (HiddenHbm, HiddenHbm),
    plan: BlockPlan,
) -> (HiddenHbm, HiddenHbm) {
    let base = Transfer::<RowsDm, Tdma>::new().forward(device, (operands.input, tile));
    let out: RowsDm = if plan.dm_fuse {
        Transfer::<RowsDm, Tdma>::new().forward(device, out)
    } else {
        residual = Transfer::<HiddenHbm, Tdma>::new().forward(device, (residual, tile, out));
        Transfer::<RowsDm, Tdma>::new().forward(device, (&residual, tile))
    };
    let sum = scale_add(device, &out, operands.gate, &base, plan.ve_sub);
    residual = Transfer::<HiddenHbm, Tdma>::new().forward(device, (residual, tile, &sum));
    let norm = norm_modulate(device, &sum, operands.gain, operands.params, plan.ve_sub);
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
    mods: &ModChunksHbm,
    row_tiles: usize,
    plan: BlockPlan,
) -> HiddenHbm {
    let gate = Transfer::<PartsParamBcastDm, Tdma>::new().forward(device, (mods, (0, 5)));
    // SAFETY: both clusters and all row groups hold the same copy.
    let gate: Dm<ClTile, m![Width / 168, GroupTile % 8], m![Width % 168]> =
        unsafe { gate.reshape() };
    let gate = Transfer::<PartsGateVrf, Direct<Sub>>::new().forward(device, &gate);
    let up_weight = |device: &mut Device, weight: &MlpUpWeightHbm| -> UpWeightDm {
        let weight = Transfer::<UpWeightBcastDm, Tdma>::new().forward(device, weight);
        // SAFETY: both clusters hold the same copy.
        unsafe { weight.reshape() }
    };
    #[unroll]
    for half in 0..2 {
        let mut inter = InterHbm::new();
        #[unroll]
        for part in 0..2 {
            let gate_w = up_weight(device, &weights.gate_proj[2 * half + part]);
            let up_w = up_weight(device, &weights.up_proj[2 * half + part]);
            inter = gate_up(
                device,
                normed,
                (&gate_w, &up_w),
                (inter, part),
                row_tiles,
                plan,
            );
        }
        // SAFETY: `InterHalf == InterPair * InterTile` in contiguous order.
        let inter: InterHalfHbm = unsafe { inter.reshape() };
        let down_w =
            Transfer::<DownWeightBcastDm, Tdma>::new().forward(device, &weights.down_proj[half]);
        // SAFETY: both clusters hold the same copy.
        let down_w: DownWeightDm = unsafe { down_w.reshape() };
        residual = add_down(device, &inter, &down_w, &gate, residual, row_tiles, plan);
    }
    residual
}

fn load_up(device: &mut Device, normed: &HiddenHbm, tile: usize) -> UpAct {
    let act = Transfer::<UpActDm, Tdma>::new().forward(device, (normed, tile));
    // SAFETY: all eight output groups hold the same copy.
    unsafe { act.reshape() }
}

fn fill_up(device: &mut Device, act: &UpAct, half: usize) -> UpRegister {
    let rows = act.view().tile::<m![Row / 8], 1, m![
        GroupTile % 8,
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

/// Gated part `part` of the intermediate features of every row tile. A register fills under the
/// projections of the one before it, and the next tile starts before `Sub` gates this one.
fn gate_up(
    device: &mut Device,
    normed: &HiddenHbm,
    (gate_w, up_w): (&UpWeightDm, &UpWeightDm),
    (mut inter, part): (InterHbm, usize),
    row_tiles: usize,
    plan: BlockPlan,
) -> InterHbm {
    let mut act = load_up(device, normed, 0);
    let mut first = fill_up(device, &act, 0);
    for pair in 0..row_tiles / 2 {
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
        inter = Transfer::<InterHbm, Tdma>::new().forward(device, (inter, (even, part), &gated));
        project_up(device, &third, up_w, &mut odd_up, 0);
        let fourth = fill_up(device, &odd_act, 1);
        project_up(device, &fourth, gate_w, &mut odd_gate, 1);
        first = fill_up(device, &act, 0);
        project_up(device, &fourth, up_w, &mut odd_up, 1);
        let gated = swiglu(device, &odd_gate, &odd_up, plan.ve_sub);
        inter = Transfer::<InterHbm, Tdma>::new().forward(device, (inter, (odd, part), &gated));
    }
    for _ in 0..row_tiles % 2 {
        let (mut gate, mut up) = (InterDm::new(), InterDm::new());
        project_up(device, &first, gate_w, &mut gate, 0);
        project_up(device, &first, up_w, &mut up, 0);
        let second = fill_up(device, &act, 1);
        project_up(device, &second, gate_w, &mut gate, 1);
        project_up(device, &second, up_w, &mut up, 1);
        let gated = swiglu(device, &gate, &up, plan.ve_sub);
        let to = (row_tiles - 1, part);
        inter = Transfer::<InterHbm, Tdma>::new().forward(device, (inter, to, &gated));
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
    gate: &PartsGateVrf,
    mut residual: HiddenHbm,
    row_tiles: usize,
    plan: BlockPlan,
) -> HiddenHbm {
    let close = |device: &mut Device, down: &PartsDm, base: &PartsDm, residual, tile| {
        let sum = scale_add(device, down, gate, base, plan.ve_sub);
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
        let base = Transfer::<PartsDm, Tdma>::new().forward(device, (&residual, even));
        let third = fill_down(device, &odd_act, 0);

        let mut odd_down = PartsDm::new();
        project_half(device, &third, weight, &mut odd_down, 0);
        act = load_down(device, inter, odd + 1);
        residual = close(device, &down, &base, residual, even);
        let fourth = fill_down(device, &odd_act, 1);
        project_half(device, &fourth, weight, &mut odd_down, 1);
        let base = Transfer::<PartsDm, Tdma>::new().forward(device, (&residual, odd));
        first = fill_down(device, &act, 0);
        residual = close(device, &odd_down, &base, residual, odd);
    }
    for _ in 0..row_tiles % 2 {
        let tile = row_tiles - 1;
        let mut down = PartsDm::new();
        project_half(device, &first, weight, &mut down, 0);
        let second = fill_down(device, &act, 1);
        project_half(device, &second, weight, &mut down, 1);
        let base = Transfer::<PartsDm, Tdma>::new().forward(device, (&residual, tile));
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
