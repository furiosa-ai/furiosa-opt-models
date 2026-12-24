//! Plain-Rust 4-chip joint block over atomic ops with exact online-softmax `SinglePass` attention
//! and explicit structural strategy choices (`ag_pdma`, `a2a_pdma`, `ve_sub`, `dm_fuse`).

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::{
    attention::{Decay, RaiseMax, ShiftExp},
    linear::contract::Contract,
    method::{Direct, Main, Pdma, Sub, Switch, Target, Tdma},
    normalization::RmsNorm,
    pointwise::{Add, Divide, Fill, Modulate, ScaleAdd, SwiGlu, Transpose2d, Zero},
    rotary::Rotary,
    transfer::{AllGather, AllToAll, ClusterSwap, SubRange, TileWindow, Transfer},
};

pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;
pub const SCALE: usize = 0x3dc0_76d9; // 1.0 / sqrt(128.0) in IEEE 754 FP32
const NEG_LARGE: u32 = (-1.0e30_f32).to_bits();
const ONE_BF16: u32 = 0x3f80; // bf16::from_f32(1.0).to_bits()

axes![
    ChipAxis = 4,
    LocalCap = 10240,
    JoinedCap = 40960,
    RowTile = 256,
    QkvTile = 32,
    OutStep = 64,
    MlpStep = 16,
    AgTiles = 10,
    A2aTiles = 4,
    Width = 5376,
    Time = 2688,
    ModRows = 8,
    ModChunks = 6,
    LocalMod = 8064,
    FullMod = 32256,
    LocalHeads = 14,
    ClusterHeads = 7,
    ClusterHeadsPad = 8,
    Head = 128,
    Rotated = 96,
    Channel = 136,
    Attended = 7168,
    OutTiles = 4,
    InterTile = 3584,
    QTile = 4096,
    QSl = 8,
    QSub = 32,
    QRows = 16,
    KSpan = 2048,
    KSl = 32,
    KBlk = 64,
];

pub type Chip = m![ChipAxis];
type Dm<C, S, E> = DmTensor<bf16, Chip, C, S, E>;
type DmF32<C, S, E> = DmTensor<f32, Chip, C, S, E>;
type Trf<C, S, L, E> = TrfTensor<bf16, Chip, C, S, L, E>;

type ClRep = m![2];
type ClLocalMod = m![LocalMod / 4032];
type ClLocalHeads = m![LocalHeads / 7];
type ClAttended = m![Attended / 3584];
type ClInterTile = m![InterTile / 1792];

type AdalnSlice = m![1 # 8, LocalMod % 4032 / 504, Time / 672];
type HiddenSlice = m![RowTile / 8, Width / 672];
type HiddenBcastSlice = m![32, Width / 672];
type HiddenOutSlice = m![OutStep / 8 # 16, Width / 336];
type HiddenOutBcastSlice = m![16, Width / 336];
type HiddenMlpOutSlice = m![MlpStep / 8 # 8, Width / 168];
type HiddenMlpOutBcastSlice = m![8, Width / 168];
type QkvSlice = m![1 # 2, QkvTile / 16, ClusterHeadsPad, Width / 672];
type QkvOutSlice = m![1 # 2, QkvTile / 16, ClusterHeadsPad, QkvTile % 16 / 8 # 8];
type OutSlice = m![Width / 336, Attended % 3584 / 224];
type OutPartSlice = m![Width / 336, OutStep / 8 # 16];
type MlpUpSlice = m![InterTile % 1792 / 56, Width / 672];
type InterOutSlice = m![InterTile % 1792 / 56, MlpStep / 8 # 8];
type MlpDownSlice = m![Width / 168, InterTile % 1792 / 224];
type DownPartSlice = m![Width / 168, MlpStep / 8 # 8];

pub type CountHbm = HbmTensor<i32, Chip, m![1]>;
pub type Flag = HbmScalar<bool>;
pub type HiddenHbm = HbmTensor<bf16, Chip, m![LocalCap, Width]>;
pub type JoinedHiddenHbm = HbmTensor<bf16, Chip, m![JoinedCap, Width]>;
pub type TimeHbm = HbmTensor<bf16, Chip, m![ModRows, Time]>;
pub type RotHbm = HbmTensor<bf16, Chip, m![JoinedCap, Rotated]>;
type LocalModHbm = HbmTensor<bf16, Chip, m![ModRows, LocalMod]>;
type ModHbm = HbmTensor<bf16, Chip, m![ModRows, FullMod]>;
type ModChunksHbm = HbmTensor<bf16, Chip, m![ModRows, ModChunks, Width]>;
type JoinedQkvHbm = HbmTensor<bf16, Chip, m![{ ClLocalHeads }, ClusterHeadsPad, JoinedCap, Head]>;
type JoinedAttnSplitHbm =
    HbmTensor<bf16, Chip, m![{ ClLocalHeads }, LocalHeads % 7, JoinedCap, Head]>;
type JoinedAttnHbm = HbmTensor<bf16, Chip, m![LocalHeads, JoinedCap, Head]>;
type AttendedHbm = HbmTensor<bf16, Chip, m![LocalCap, Attended]>;
type InterHbm = HbmTensor<bf16, Chip, m![LocalCap, OutTiles, InterTile]>;
type QkvSpillHbm = HbmTensor<bf16, Chip, m![{ ClLocalHeads }, ClusterHeadsPad, QkvTile, Head]>;
type OutSpillHbm = HbmTensor<bf16, Chip, m![OutStep, Width]>;
type MlpSpillHbm = HbmTensor<bf16, Chip, m![MlpStep, Width]>;

pub type AdalnWeightHbm = HbmTensor<
    bf16,
    Chip,
    m![
        { ClLocalMod },
        LocalMod % 4032 / 504,
        Time / 672,
        LocalMod % 504,
        Time % 672
    ],
>;
pub type NormWeightHbm = HbmTensor<bf16, Chip, m![Width]>;
pub type HeadNormWeightHbm = HbmTensor<bf16, Chip, m![Head]>;
pub type QkvWeightHbm = HbmTensor<
    bf16,
    Chip,
    m![
        { ClLocalHeads },
        ClusterHeadsPad,
        Width / 672,
        Head,
        Width % 672
    ],
>;
pub type OutWeightHbm =
    HbmTensor<bf16, Chip, m![{ ClAttended }, { OutSlice }, Width % 336, Attended % 224]>;
pub type MlpUpWeightHbm =
    HbmTensor<bf16, Chip, m![{ ClInterTile }, { MlpUpSlice }, InterTile % 56, Width % 672]>;
pub type MlpDownWeightHbm = HbmTensor<
    bf16,
    Chip,
    m![
        { ClInterTile },
        { MlpDownSlice },
        Width % 168,
        InterTile % 224
    ],
>;

type TimeDm = Dm<ClRep, m![8, 8, Time / 672], m![ModRows, Time % 672]>;
type TimeTrf = Trf<ClLocalMod, AdalnSlice, m![ModRows], Pair<m![1], m![Time % 672]>>;
type AdalnWeightDm = Dm<ClLocalMod, AdalnSlice, m![LocalMod % 504, Time % 672]>;
type LocalModDm = Dm<ClLocalMod, m![1 # 8, LocalMod % 4032 / 504, 4], m![ModRows, LocalMod % 504]>;

type HiddenDm = Dm<ClRep, HiddenSlice, m![RowTile % 8, Width % 672]>;
type ModVecDm = Dm<ClRep, HiddenBcastSlice, m![Width % 672]>;
type HiddenNormDm = Dm<ClRep, HiddenSlice, m![Width % 672]>;

type HiddenQkvDm =
    Dm<ClRep, m![1 # 2, QkvTile / 16, QkvTile % 8, Width / 672], m![QkvTile % 16 / 8, Width % 672]>;
type HiddenQkvBcastDm = Dm<
    ClRep,
    m![1 # 2, QkvTile / 16, 8, Width / 672],
    m![QkvTile % 16 / 8, Width % 672 / 16, QkvTile % 8, Width % 16],
>;
type QkvActTrf =
    Trf<ClLocalHeads, QkvSlice, m![QkvTile % 8], Pair<m![QkvTile % 16 / 8], m![Width % 672]>>;
type QkvWeightBcastDm =
    Dm<ClLocalHeads, m![1 # 2, 2, ClusterHeadsPad, Width / 672], m![Head, Width % 672]>;
type QkvWeightDm = Dm<ClLocalHeads, QkvSlice, m![Head, Width % 672]>;
type QkvHeadDm = Dm<ClLocalHeads, QkvOutSlice, m![QkvTile % 8, Head]>;
type HeadNormBcastDm = Dm<ClLocalHeads, m![2, 2, 8, 8], m![Head]>;
type HeadNormDm = Dm<ClLocalHeads, QkvOutSlice, m![Head]>;
type RotTileDm =
    Dm<ClRep, m![1 # 2, QkvTile / 16, 8, QkvTile % 16 / 8 # 8], m![QkvTile % 8, Rotated]>;
type RotVrf = VrfTensor<f32, Chip, ClLocalHeads, QkvOutSlice, m![QkvTile % 8, Rotated]>;

type QTileDm = Dm<ClLocalHeads, m![QTile / 512, QTile % 512 / 16], m![QTile % 16, Head]>;
type QHeadDm = Dm<ClLocalHeads, Pair<m![QSl], m![QSub]>, m![QRows, Head]>;
type KSpanDm = Dm<ClLocalHeads, m![8, KSpan / 64], m![KSpan % 64, Head]>;
type KeyDm = Dm<ClLocalHeads, Pair<m![QSl], m![KSl]>, m![KBlk, Head]>;
type KTrf = Trf<
    ClLocalHeads,
    Pair<m![QSl], m![KSl]>,
    m![KBlk % 8],
    m![KBlk / 16, Head / 16, KBlk % 16 / 8, Head % 16],
>;
type TransposedDm = Dm<ClLocalHeads, Pair<m![QSl], m![KSl]>, m![Channel, KBlk]>;
type PaddedTransposedDm = Dm<
    ClLocalHeads,
    Pair<m![QSl], m![KSl]>,
    Pair<Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Bottom }>, Symbol<KBlk>>,
>;
type VTrf = Trf<
    ClLocalHeads,
    Pair<m![QSl], m![KSl]>,
    m![Channel % 8],
    m![KBlk / 16, Channel / 8, KBlk % 16],
>;
type ScoresDm = Dm<ClLocalHeads, Pair<m![QSl], m![KSl]>, m![QSub, QRows, KBlk]>;
type PeakDm = DmF32<ClLocalHeads, Pair<m![QSl], m![KSl]>, m![QSub, QRows]>;
type DecayVrf = VrfTensor<f32, Chip, ClLocalHeads, Pair<m![QSl], m![QSub]>, m![QRows]>;
type ProductDm = DmF32<ClLocalHeads, Pair<m![QSl], m![QSub]>, m![QRows, Channel]>;
type AttendedHeadDm = Dm<ClLocalHeads, Pair<m![QSl], m![QSub]>, m![QRows, Head]>;

type AttendedStepDm =
    Dm<ClAttended, m![OutStep % 16, Attended % 3584 / 224], m![OutStep / 16, Attended % 224]>;
type AttendedBcastDm = Dm<
    ClAttended,
    m![16, Attended % 3584 / 224],
    m![
        OutStep / 16,
        Attended % 224 / 16,
        OutStep % 16,
        Attended % 16
    ],
>;
type OutActTrf =
    Trf<ClAttended, OutSlice, m![OutStep % 8], Pair<m![OutStep / 8], m![Attended % 224]>>;
type OutWeightDm = Dm<ClAttended, OutSlice, m![Width % 336, Attended % 224]>;
type OutPartDm = Dm<ClRep, OutPartSlice, m![OutStep % 8, Width % 336]>;
type HiddenOutDm = Dm<ClRep, HiddenOutSlice, m![OutStep % 8, Width % 336]>;
type ModVec16Dm = Dm<ClRep, HiddenOutBcastSlice, m![Width % 336]>;
type HiddenNorm16Dm = Dm<ClRep, HiddenOutSlice, m![Width % 336]>;
type Gate16Vrf = VrfTensor<f32, Chip, ClRep, HiddenOutSlice, m![Width % 336]>;

type HiddenMlpDm = Dm<ClRep, m![2, MlpStep, Width / 672], m![Width % 672]>;
type HiddenMlpBcastDm =
    Dm<ClRep, m![2, 16, Width / 672], m![Width % 672 / 16, MlpStep, Width % 16]>;
type MlpUpActTrf =
    Trf<ClInterTile, MlpUpSlice, m![MlpStep % 8], Pair<m![MlpStep / 8], m![Width % 672]>>;
type MlpUpWeightDm = Dm<ClInterTile, MlpUpSlice, m![InterTile % 56, Width % 672]>;
type InterOutDm = Dm<ClInterTile, InterOutSlice, m![MlpStep % 8, InterTile % 56]>;
type InterStepDm = Dm<ClInterTile, m![2, MlpStep, InterTile % 1792 / 224], m![InterTile % 224]>;
type InterBcastDm = Dm<
    ClInterTile,
    m![2, 16, InterTile % 1792 / 224],
    m![InterTile % 224 / 16, MlpStep, InterTile % 16],
>;
type MlpDownActTrf =
    Trf<ClInterTile, MlpDownSlice, m![MlpStep % 8], Pair<m![MlpStep / 8], m![InterTile % 224]>>;
type MlpDownWeightDm = Dm<ClInterTile, MlpDownSlice, m![Width % 168, InterTile % 224]>;
type DownPartDm = Dm<ClRep, DownPartSlice, m![MlpStep % 8, Width % 168]>;
type HiddenMlpOutDm = Dm<ClRep, HiddenMlpOutSlice, m![MlpStep % 8, Width % 168]>;
type ModVec32Dm = Dm<ClRep, HiddenMlpOutBcastSlice, m![Width % 168]>;
type Gate32Vrf = VrfTensor<f32, Chip, ClRep, HiddenMlpOutSlice, m![Width % 168]>;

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
    rot_low: &RotHbm,
    rot_high: &RotHbm,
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
        rot_low,
        rot_high,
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
    rot_low: &RotHbm,
    rot_high: &RotHbm,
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
        rot_low,
        rot_high,
        live_local,
        live_joined,
        PLAN,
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
    pub gate_proj: [MlpUpWeightHbm; OutTiles::SIZE],
    pub up_proj: [MlpUpWeightHbm; OutTiles::SIZE],
    pub down_proj: [MlpDownWeightHbm; OutTiles::SIZE],
}

/// Executes one 4-chip joint block using exact online-softmax `SinglePass` attention.
#[allow(clippy::too_many_arguments)]
pub fn block_body(
    device: &mut Device,
    weights: &BlockWeights,
    input: &HiddenHbm,
    time: &TimeHbm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    live_local_rows: usize,
    live_joined_rows: usize,
    plan: BlockPlan,
) -> HiddenHbm {
    let w_adaln = Transfer::<AdalnWeightDm, Tdma>::new().forward(device, &weights.adaln);
    let t_dm = Transfer::<TimeDm, Tdma>::new().forward(device, time);
    let t_trf = Transfer::<TimeTrf, Direct<Sub>>::new().forward(device, &t_dm);
    let mod_local_dm =
        Contract::<LocalModDm, Direct<Main>>::new().forward(device, (&t_trf, &w_adaln));
    let mod_local_hbm = Transfer::<LocalModHbm, Tdma>::new().forward(device, &mod_local_dm);
    let mods = Transfer::<ModHbm, AllGather<Tdma>>::new().forward(device, &mod_local_hbm);
    // SAFETY: `FullMod == ModChunks * Width` in contiguous row-major order.
    let mods_chunks: ModChunksHbm = unsafe { mods.reshape() };

    let shift1 = Transfer::<ModVecDm, Tdma>::new().forward(device, (&mods_chunks, (0, 0)));
    let scale1 = Transfer::<ModVecDm, Tdma>::new().forward(device, (&mods_chunks, (0, 1)));
    let gate1_16 = Transfer::<ModVec16Dm, Tdma>::new().forward(device, (&mods_chunks, (0, 2)));
    let shift2_16 = Transfer::<ModVec16Dm, Tdma>::new().forward(device, (&mods_chunks, (0, 3)));
    let scale2_16 = Transfer::<ModVec16Dm, Tdma>::new().forward(device, (&mods_chunks, (0, 4)));
    let gate2_32 = Transfer::<ModVec32Dm, Tdma>::new().forward(device, (&mods_chunks, (0, 5)));

    let w_norm1_bcast = Transfer::<ModVecDm, Tdma>::new().forward(device, &weights.norm1);
    // SAFETY: all 32 row slices carry identical broadcasted norm weights.
    let w_norm1: HiddenNormDm = unsafe { w_norm1_bcast.reshape() };

    let local_row_tiles = live_local_rows.div_ceil(RowTile::SIZE);
    let mut norm1_local = HiddenHbm::new();
    for t in 0..local_row_tiles {
        let h = Transfer::<HiddenDm, Tdma>::new().forward(device, (input, t));
        let m1 = norm_and_modulate(device, &h, &w_norm1, &scale1, &shift1, plan.ve_sub);
        norm1_local = Transfer::<HiddenHbm, Tdma>::new().forward(device, (norm1_local, t, &m1));
    }

    let q_w_bcast = Transfer::<QkvWeightBcastDm, Tdma>::new().forward(device, &weights.q_proj);
    let k_w_bcast = Transfer::<QkvWeightBcastDm, Tdma>::new().forward(device, &weights.k_proj);
    let v_w_bcast = Transfer::<QkvWeightBcastDm, Tdma>::new().forward(device, &weights.v_proj);
    // SAFETY: the 2 row-group slices hold identical broadcasted QKV weights.
    let q_w: QkvWeightDm = unsafe { q_w_bcast.reshape() };
    // SAFETY: the 2 row-group slices hold identical broadcasted QKV weights.
    let k_w: QkvWeightDm = unsafe { k_w_bcast.reshape() };
    // SAFETY: the 2 row-group slices hold identical broadcasted QKV weights.
    let v_w: QkvWeightDm = unsafe { v_w_bcast.reshape() };
    let q_norm_bcast = Transfer::<HeadNormBcastDm, Tdma>::new().forward(device, &weights.q_norm);
    let k_norm_bcast = Transfer::<HeadNormBcastDm, Tdma>::new().forward(device, &weights.k_norm);
    // SAFETY: broadcasted head norm weights match `QkvOutSlice` physical slice count.
    let q_norm: HeadNormDm = unsafe { q_norm_bcast.reshape() };
    // SAFETY: broadcasted head norm weights match `QkvOutSlice` physical slice count.
    let k_norm: HeadNormDm = unsafe { k_norm_bcast.reshape() };

    let joined_qkv_tiles = live_joined_rows.div_ceil(QkvTile::SIZE);
    let (q_hbm, k_hbm, v_hbm) = if plan.ag_pdma {
        let mut norm1_joined = JoinedHiddenHbm::new();
        let (mut q_hbm, mut k_hbm, mut v_hbm) = (
            JoinedQkvHbm::new(),
            JoinedQkvHbm::new(),
            JoinedQkvHbm::new(),
        );
        for ag in 0..AgTiles::SIZE {
            norm1_joined = Transfer::<JoinedHiddenHbm, AllGather<Pdma>>::new().forward(
                device,
                (norm1_joined, &norm1_local, TileWindow::<1024>(ag * 1024)),
            );
            for peer in 0..ChipAxis::SIZE {
                for sub in 0..const { 1024 / QkvTile::SIZE } {
                    let j = peer * const { LocalCap::SIZE / QkvTile::SIZE }
                        + ag * const { 1024 / QkvTile::SIZE }
                        + sub;
                    (q_hbm, k_hbm, v_hbm) = project_qkv_tile(
                        device,
                        &norm1_joined,
                        j,
                        &q_w,
                        &k_w,
                        &v_w,
                        &q_norm,
                        &k_norm,
                        rot_low,
                        rot_high,
                        (q_hbm, k_hbm, v_hbm),
                        plan.ve_sub,
                        plan.dm_fuse,
                    );
                }
            }
        }
        (q_hbm, k_hbm, v_hbm)
    } else {
        let norm1_joined =
            Transfer::<JoinedHiddenHbm, AllGather<Tdma>>::new().forward(device, &norm1_local);
        let (mut q_hbm, mut k_hbm, mut v_hbm) = (
            JoinedQkvHbm::new(),
            JoinedQkvHbm::new(),
            JoinedQkvHbm::new(),
        );
        for j in 0..joined_qkv_tiles {
            (q_hbm, k_hbm, v_hbm) = project_qkv_tile(
                device,
                &norm1_joined,
                j,
                &q_w,
                &k_w,
                &v_w,
                &q_norm,
                &k_norm,
                rot_low,
                rot_high,
                (q_hbm, k_hbm, v_hbm),
                plan.ve_sub,
                plan.dm_fuse,
            );
        }
        (q_hbm, k_hbm, v_hbm)
    };

    let attn_joined = attend_single_pass(device, &q_hbm, &k_hbm, &v_hbm, live_joined_rows);

    let w_out = Transfer::<OutWeightDm, Tdma>::new().forward(device, &weights.out_proj);
    let w_norm2_bcast = Transfer::<ModVec16Dm, Tdma>::new().forward(device, &weights.norm2);
    // SAFETY: all 16 row-group slices hold identical broadcasted norm weights.
    let w_norm2_16: HiddenNorm16Dm = unsafe { w_norm2_bcast.reshape() };
    let gate1_vrf = Transfer::<Gate16Vrf, Direct<Sub>>::new().forward(device, &gate1_16);

    let local_out_tiles = live_local_rows.div_ceil(OutStep::SIZE);
    let (mut residual, norm2_hbm) = if plan.a2a_pdma {
        let mut attn_local = AttendedHbm::new();
        let (mut res, mut n2) = (HiddenHbm::new(), HiddenHbm::new());
        for a2a in 0..A2aTiles::SIZE {
            attn_local = Transfer::<AttendedHbm, AllToAll<Pdma>>::new().forward(
                device,
                (attn_local, &attn_joined, TileWindow::<2560>(a2a * 2560)),
            );
            for sub in 0..const { 2560 / OutStep::SIZE } {
                let t = a2a * const { 2560 / OutStep::SIZE } + sub;
                (res, n2) = project_out_tile(
                    device,
                    &attn_local,
                    input,
                    t,
                    &w_out,
                    &w_norm2_16,
                    &gate1_vrf,
                    &scale2_16,
                    &shift2_16,
                    (res, n2),
                    plan.ve_sub,
                    plan.dm_fuse,
                );
            }
        }
        (res, n2)
    } else {
        let attn_local =
            Transfer::<AttendedHbm, AllToAll<Tdma>>::new().forward(device, &attn_joined);
        let (mut res, mut n2) = (HiddenHbm::new(), HiddenHbm::new());
        for t in 0..local_out_tiles {
            (res, n2) = project_out_tile(
                device,
                &attn_local,
                input,
                t,
                &w_out,
                &w_norm2_16,
                &gate1_vrf,
                &scale2_16,
                &shift2_16,
                (res, n2),
                plan.ve_sub,
                plan.dm_fuse,
            );
        }
        (res, n2)
    };

    let gate2_vrf = Transfer::<Gate32Vrf, Direct<Sub>>::new().forward(device, &gate2_32);
    let local_mlp_tiles = live_local_rows.div_ceil(MlpStep::SIZE);
    let mut inter_hbm = InterHbm::new();
    for o in 0..OutTiles::SIZE {
        let w_gate = Transfer::<MlpUpWeightDm, Tdma>::new().forward(device, &weights.gate_proj[o]);
        let w_up = Transfer::<MlpUpWeightDm, Tdma>::new().forward(device, &weights.up_proj[o]);
        let w_down =
            Transfer::<MlpDownWeightDm, Tdma>::new().forward(device, &weights.down_proj[o]);
        if plan.dm_fuse {
            for t in 0..local_mlp_tiles {
                let gated = project_gate_up(device, &norm2_hbm, t, &w_gate, &w_up, plan.ve_sub);
                let m = Transfer::<InterStepDm, Tdma>::new().forward(device, &gated);
                let d_hid = project_down(device, &m, &w_down, plan.ve_sub);
                let base = Transfer::<HiddenMlpOutDm, Tdma>::new().forward(device, (&residual, t));
                let next = scale_add_ve(device, &d_hid, &gate2_vrf, &base, plan.ve_sub);
                residual = Transfer::<HiddenHbm, Tdma>::new().forward(device, (residual, t, &next));
            }
        } else {
            for t in 0..local_mlp_tiles {
                let gated = project_gate_up(device, &norm2_hbm, t, &w_gate, &w_up, plan.ve_sub);
                inter_hbm =
                    Transfer::<InterHbm, Tdma>::new().forward(device, (inter_hbm, (t, o), &gated));
            }
            for t in 0..local_mlp_tiles {
                let m = Transfer::<InterStepDm, Tdma>::new().forward(device, (&inter_hbm, (t, o)));
                let d_hid = project_down(device, &m, &w_down, plan.ve_sub);
                let d_spill = Transfer::<MlpSpillHbm, Tdma>::new().forward(device, &d_hid);
                let d_reload = Transfer::<HiddenMlpOutDm, Tdma>::new().forward(device, &d_spill);
                let base = Transfer::<HiddenMlpOutDm, Tdma>::new().forward(device, (&residual, t));
                let next = scale_add_ve(device, &d_reload, &gate2_vrf, &base, plan.ve_sub);
                residual = Transfer::<HiddenHbm, Tdma>::new().forward(device, (residual, t, &next));
            }
        }
    }
    residual
}

fn norm_and_modulate(
    device: &mut Device,
    h: &HiddenDm,
    w_norm: &HiddenNormDm,
    scale: &ModVecDm,
    shift: &ModVecDm,
    ve_sub: bool,
) -> HiddenDm {
    if ve_sub {
        let n = Target::<RmsNorm<Width, EPSILON, Chip, ()>, HiddenDm, Direct<Sub>>::default()
            .forward(device, (h, w_norm));
        Modulate::<Direct<Sub>>::new().forward(device, (&n, scale, shift))
    } else {
        let n = Target::<RmsNorm<Width, EPSILON, Chip, ()>, HiddenDm, Direct<Main>>::default()
            .forward(device, (h, w_norm));
        Modulate::<Direct<Main>>::new().forward(device, (&n, scale, shift))
    }
}

fn head_norm_rope(
    device: &mut Device,
    x: &QkvHeadDm,
    w_norm: &HeadNormDm,
    low: &RotVrf,
    high: &RotVrf,
    ve_sub: bool,
) -> QkvHeadDm {
    if ve_sub {
        let n = Target::<RmsNorm<Head, EPSILON, Chip, ()>, QkvHeadDm, Direct<Sub>>::default()
            .forward(device, (x, w_norm));
        Target::<Rotary<Head, Rotated, bf16, Chip>, QkvHeadDm, Direct<Sub>>::new(Rotary::new())
            .forward(device, (&n, low, high))
    } else {
        let n = Target::<RmsNorm<Head, EPSILON, Chip, ()>, QkvHeadDm, Direct<Main>>::default()
            .forward(device, (x, w_norm));
        Target::<Rotary<Head, Rotated, bf16, Chip>, QkvHeadDm, Direct<Main>>::new(Rotary::new())
            .forward(device, (&n, low, high))
    }
}

#[allow(clippy::too_many_arguments)]
fn project_qkv_tile(
    device: &mut Device,
    norm1_joined: &JoinedHiddenHbm,
    j: usize,
    q_w: &QkvWeightDm,
    k_w: &QkvWeightDm,
    v_w: &QkvWeightDm,
    q_norm: &HeadNormDm,
    k_norm: &HeadNormDm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    (mut q_hbm, mut k_hbm, mut v_hbm): (JoinedQkvHbm, JoinedQkvHbm, JoinedQkvHbm),
    ve_sub: bool,
    dm_fuse: bool,
) -> (JoinedQkvHbm, JoinedQkvHbm, JoinedQkvHbm) {
    let h = Transfer::<HiddenQkvDm, Tdma>::new().forward(device, (norm1_joined, j));
    let bcast = Transfer::<HiddenQkvBcastDm, Switch<Sub>>::new().forward(device, &h);
    let act = Transfer::<QkvActTrf, Direct<Sub>>::new().forward(device, &bcast);

    let low_dm = Transfer::<RotTileDm, Tdma>::new().forward(device, (rot_low, j));
    let high_dm = Transfer::<RotTileDm, Tdma>::new().forward(device, (rot_high, j));
    let low_vrf = Transfer::<RotVrf, Direct<Sub>>::new().forward(device, &low_dm);
    let high_vrf = Transfer::<RotVrf, Direct<Sub>>::new().forward(device, &high_dm);

    if dm_fuse {
        let q_raw = Contract::<QkvHeadDm, Direct<Main>>::new().forward(device, (&act, q_w));
        let q_rot = head_norm_rope(device, &q_raw, q_norm, &low_vrf, &high_vrf, ve_sub);
        q_hbm = Transfer::<JoinedQkvHbm, Tdma>::new()
            .forward(device, (q_hbm, SubRange::<32>(j), &q_rot));

        let k_raw = Contract::<QkvHeadDm, Direct<Main>>::new().forward(device, (&act, k_w));
        let k_rot = head_norm_rope(device, &k_raw, k_norm, &low_vrf, &high_vrf, ve_sub);
        k_hbm = Transfer::<JoinedQkvHbm, Tdma>::new()
            .forward(device, (k_hbm, SubRange::<32>(j), &k_rot));
    } else {
        let q_raw = Contract::<QkvHeadDm, Direct<Main>>::new().forward(device, (&act, q_w));
        let q_spill = Transfer::<QkvSpillHbm, Tdma>::new().forward(device, &q_raw);
        let q_reload = Transfer::<QkvHeadDm, Tdma>::new().forward(device, &q_spill);
        let q_rot = head_norm_rope(device, &q_reload, q_norm, &low_vrf, &high_vrf, ve_sub);
        q_hbm = Transfer::<JoinedQkvHbm, Tdma>::new()
            .forward(device, (q_hbm, SubRange::<32>(j), &q_rot));

        let k_raw = Contract::<QkvHeadDm, Direct<Main>>::new().forward(device, (&act, k_w));
        let k_spill = Transfer::<QkvSpillHbm, Tdma>::new().forward(device, &k_raw);
        let k_reload = Transfer::<QkvHeadDm, Tdma>::new().forward(device, &k_spill);
        let k_rot = head_norm_rope(device, &k_reload, k_norm, &low_vrf, &high_vrf, ve_sub);
        k_hbm = Transfer::<JoinedQkvHbm, Tdma>::new()
            .forward(device, (k_hbm, SubRange::<32>(j), &k_rot));
    }

    let v_raw = Contract::<QkvHeadDm, Direct<Main>>::new().forward(device, (&act, v_w));
    v_hbm =
        Transfer::<JoinedQkvHbm, Tdma>::new().forward(device, (v_hbm, SubRange::<32>(j), &v_raw));
    (q_hbm, k_hbm, v_hbm)
}

fn attend_single_pass(
    device: &mut Device,
    q_hbm: &JoinedQkvHbm,
    k_hbm: &JoinedQkvHbm,
    v_hbm: &JoinedQkvHbm,
    live_joined_rows: usize,
) -> JoinedAttnHbm {
    let q_tiles = live_joined_rows.div_ceil(QTile::SIZE);
    let k_spans = live_joined_rows.div_ceil(KSpan::SIZE);
    let mut attn_split = JoinedAttnSplitHbm::new();

    for h in 0..ClusterHeads::SIZE {
        for q in 0..q_tiles {
            let q_raw = Transfer::<QTileDm, Tdma>::new().forward(device, (q_hbm, (h, q)));
            // SAFETY: `QTile == QSl * QSub * QRows` preserves slice and row-major element order.
            let q_tile: QHeadDm = unsafe { q_raw.reshape() };
            let mut m_acc = Fill::<PeakDm, NEG_LARGE>::new().forward(device, ());
            let mut o_acc = Zero::<ProductDm>::new().forward(device, ());
            let mut v_tr = Fill::<TransposedDm, ONE_BF16>::new().forward(device, ());

            for k in 0..k_spans {
                let k_raw = Transfer::<KSpanDm, Tdma>::new().forward(device, (k_hbm, (h, k)));
                let v_raw = Transfer::<KSpanDm, Tdma>::new().forward(device, (v_hbm, (h, k)));
                // SAFETY: `Copies` broadcast 8 matches `QSl = 8` and `KSpan == KSl * KBlk`.
                let k_dm: KeyDm = unsafe { k_raw.reshape() };
                // SAFETY: `Copies` broadcast 8 matches `QSl = 8` and `KSpan == KSl * KBlk`.
                let v_dm: KeyDm = unsafe { v_raw.reshape() };
                let k_trf = Transfer::<KTrf, Direct<Sub>>::new().forward(device, &k_dm);
                let scores =
                    Contract::<ScoresDm, Switch<Main>>::new().forward(device, (&q_tile, &k_trf));
                let m_next = RaiseMax::<SCALE, PeakDm, Direct<Sub>>::new()
                    .forward(device, (&scores, &m_acc));
                let probs = ShiftExp::<ScoresDm, Direct<Sub>, SCALE>::new()
                    .forward(device, (&scores, &m_next));
                {
                    let head_dst = v_tr
                        .view_mut()
                        .tile::<m![Channel], 128, m![Channel = 128 #{!} Channel, KBlk]>(0);
                    // SAFETY: leading 128 channels of `Channel = 136` hold the value head.
                    let head_view = unsafe {
                        head_dst.reshape::<Chip, ClLocalHeads, Pair<m![QSl], m![KSl]>, Pair<
                            Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Bottom }>,
                            Symbol<KBlk>,
                        >>()
                    };
                    Transpose2d::<PaddedTransposedDm, Direct<Sub>>::new()
                        .forward(device, (&v_dm, head_view));
                }
                let v_trf = Transfer::<VTrf, Direct<Main>>::new().forward(device, &v_tr);
                let pv =
                    Contract::<ProductDm, Direct<Main>>::new().forward(device, (&probs, &v_trf));
                let decay =
                    Decay::<DecayVrf, Direct<Main>>::new().forward(device, (&m_acc, &m_next));
                o_acc = Target::<ScaleAdd, ProductDm, Direct<Main>>::default()
                    .forward(device, (&o_acc, &decay, &pv));
                m_acc = m_next;
            }

            let ones = o_acc
                .view()
                .tile::<m![Channel], 8, m![QRows, Channel = 8 # Channel]>(Head::SIZE);
            // SAFETY: trailing 8 channels hold the replicated per-row softmax mass.
            let mass = unsafe {
                ones.reshape::<Chip, ClLocalHeads, Pair<m![QSl], m![QSub]>, m![QRows, [1 # 8] # Channel]>()
            };
            let mass_vrf: VrfTensor<
                f32,
                Chip,
                ClLocalHeads,
                Pair<m![QSl], m![QSub]>,
                m![QRows, 1 # 8],
            > = device
                .sub
                .begin(mass)
                .fetch::<m![QRows], m![1 # 8]>()
                .collect::<m![QRows], m![1 # 8]>()
                .to_vrf();
            let vals = o_acc
                .view()
                .tile::<m![Channel], 128, m![QRows, Channel = 128 # Channel]>(0);
            // SAFETY: leading 128 channels hold the weighted value sums.
            let vals_view = unsafe {
                vals.reshape::<Chip, ClLocalHeads, Pair<m![QSl], m![QSub]>, Pair<
                    Symbol<QRows>,
                    Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Top }>,
                >>()
            };
            let att_dm = Target::<Divide, AttendedHeadDm, Direct<Main>>::default()
                .forward(device, (vals_view, &mass_vrf));
            // SAFETY: inverse of the `QTile == QSl * QSub * QRows` re-association above.
            let att_tile: QTileDm = unsafe { att_dm.reshape() };
            attn_split = Transfer::<JoinedAttnSplitHbm, Tdma>::new()
                .forward(device, (attn_split, (h, q), &att_tile));
        }
    }
    // SAFETY: `[ClLocalHeads, LocalHeads % 7]` flattens directly to `LocalHeads`.
    unsafe { attn_split.reshape() }
}

#[allow(clippy::too_many_arguments)]
fn project_out_tile(
    device: &mut Device,
    attn_local: &AttendedHbm,
    input: &HiddenHbm,
    t: usize,
    w_out: &OutWeightDm,
    w_norm2: &HiddenNorm16Dm,
    gate1: &Gate16Vrf,
    scale2: &ModVec16Dm,
    shift2: &ModVec16Dm,
    (mut residual, mut norm2_hbm): (HiddenHbm, HiddenHbm),
    ve_sub: bool,
    dm_fuse: bool,
) -> (HiddenHbm, HiddenHbm) {
    let att = Transfer::<AttendedStepDm, Tdma>::new().forward(device, (attn_local, t));
    let att_bcast = Transfer::<AttendedBcastDm, Switch<Sub>>::new().forward(device, &att);
    let att_trf = Transfer::<OutActTrf, Direct<Sub>>::new().forward(device, &att_bcast);
    let o_part = Contract::<OutPartDm, Direct<Main>>::new().forward(device, (&att_trf, w_out));
    let o_peer = Transfer::<OutPartDm, ClusterSwap>::new().forward(device, &o_part);
    let o_sum = add_ve(device, &o_part, &o_peer, ve_sub);
    let o_hid = Transfer::<HiddenOutDm, Tdma>::new().forward(device, &o_sum);
    let h = Transfer::<HiddenOutDm, Tdma>::new().forward(device, (input, t));

    if dm_fuse {
        let h1 = scale_add_ve(device, &o_hid, gate1, &h, ve_sub);
        let m2 = norm_mod_16(device, &h1, w_norm2, scale2, shift2, ve_sub);
        residual = Transfer::<HiddenHbm, Tdma>::new().forward(device, (residual, t, &h1));
        norm2_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (norm2_hbm, t, &m2));
    } else {
        let o_spill = Transfer::<OutSpillHbm, Tdma>::new().forward(device, &o_hid);
        let o_reload = Transfer::<HiddenOutDm, Tdma>::new().forward(device, &o_spill);
        let h1 = scale_add_ve(device, &o_reload, gate1, &h, ve_sub);
        residual = Transfer::<HiddenHbm, Tdma>::new().forward(device, (residual, t, &h1));
        let h1_reload = Transfer::<HiddenOutDm, Tdma>::new().forward(device, (&residual, t));
        let m2 = norm_mod_16(device, &h1_reload, w_norm2, scale2, shift2, ve_sub);
        norm2_hbm = Transfer::<HiddenHbm, Tdma>::new().forward(device, (norm2_hbm, t, &m2));
    }
    (residual, norm2_hbm)
}

fn norm_mod_16(
    device: &mut Device,
    h: &HiddenOutDm,
    w_norm: &HiddenNorm16Dm,
    scale: &ModVec16Dm,
    shift: &ModVec16Dm,
    ve_sub: bool,
) -> HiddenOutDm {
    if ve_sub {
        let n = Target::<RmsNorm<Width, EPSILON, Chip, ()>, HiddenOutDm, Direct<Sub>>::default()
            .forward(device, (h, w_norm));
        Modulate::<Direct<Sub>>::new().forward(device, (&n, scale, shift))
    } else {
        let n = Target::<RmsNorm<Width, EPSILON, Chip, ()>, HiddenOutDm, Direct<Main>>::default()
            .forward(device, (h, w_norm));
        Modulate::<Direct<Main>>::new().forward(device, (&n, scale, shift))
    }
}

fn project_gate_up(
    device: &mut Device,
    norm2_hbm: &HiddenHbm,
    t: usize,
    w_gate: &MlpUpWeightDm,
    w_up: &MlpUpWeightDm,
    ve_sub: bool,
) -> InterOutDm {
    let n2 = Transfer::<HiddenMlpDm, Tdma>::new().forward(device, (norm2_hbm, t));
    let n2_bcast = Transfer::<HiddenMlpBcastDm, Switch<Sub>>::new().forward(device, &n2);
    let n2_trf = Transfer::<MlpUpActTrf, Direct<Sub>>::new().forward(device, &n2_bcast);
    let gate = Contract::<InterOutDm, Direct<Main>>::new().forward(device, (&n2_trf, w_gate));
    let up = Contract::<InterOutDm, Direct<Main>>::new().forward(device, (&n2_trf, w_up));
    if ve_sub {
        Target::<SwiGlu, InterOutDm, Direct<Sub>>::default().forward(device, (&gate, &up))
    } else {
        Target::<SwiGlu, InterOutDm, Direct<Main>>::default().forward(device, (&gate, &up))
    }
}

fn project_down(
    device: &mut Device,
    inter: &InterStepDm,
    w_down: &MlpDownWeightDm,
    ve_sub: bool,
) -> HiddenMlpOutDm {
    let m_bcast = Transfer::<InterBcastDm, Switch<Sub>>::new().forward(device, inter);
    let m_trf = Transfer::<MlpDownActTrf, Direct<Sub>>::new().forward(device, &m_bcast);
    let d_part = Contract::<DownPartDm, Direct<Main>>::new().forward(device, (&m_trf, w_down));
    let d_peer = Transfer::<DownPartDm, ClusterSwap>::new().forward(device, &d_part);
    let d_sum = add_ve(device, &d_part, &d_peer, ve_sub);
    Transfer::<HiddenMlpOutDm, Tdma>::new().forward(device, &d_sum)
}

fn add_ve<C: M, S: M, E: M + 'static>(
    device: &mut Device,
    lhs: &DmTensor<bf16, Chip, C, S, E>,
    rhs: &DmTensor<bf16, Chip, C, S, E>,
    ve_sub: bool,
) -> DmTensor<bf16, Chip, C, S, E> {
    if ve_sub {
        Target::<Add, DmTensor<bf16, Chip, C, S, E>, Direct<Sub>>::default()
            .forward(device, (lhs, rhs))
    } else {
        Target::<Add, DmTensor<bf16, Chip, C, S, E>, Direct<Main>>::default()
            .forward(device, (lhs, rhs))
    }
}

fn scale_add_ve<C: M, S: M, E: crate::tensor::map::ConstMapping + 'static, Y: M>(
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
