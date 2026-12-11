//! Cluster-parallel `E4` (`4` experts/group = `2`/cluster × `128` slices/expert) NVFP4
//! (`f4e2m1` + `f8e4m3`) batched SwiGLU MoE leaf at full FP8 DPE throughput (`262.14 GMAC/s`).
//!
//! - Splits each expert's 128 slices as `F2(2) × Kh(64)` (`Kq = 64` elements/slice in `gate_up`,
//!   `K_slice = 128` elements/slice in `down`), saturating Renegade's `512` FP8 MACs/slice-cycle
//!   DPE peak (`>= 64` K-elements/slice) with `4`-way weight reuse (`R / 8 % 4`) in `gate_up`,
//!   `16`-row runtime prefix granularity (`R % 192 / 16`) in `down`, and `24 KiB` half-TRF
//!   (`<= 32 KiB` bank) `DHeldHalf` so `down_hold` (`Sub`) overlaps 100% with `restore_dn` (`Main`).
//! - Supports cross-layer pipelined execution (`PipeState`) so rolled multi-layer schedules
//!   overlap `scatter(g=3, layer L)` and `load_gu(g=0, layer L+1)` across layers with `0` bubble.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::ops::hyper::{RowVecHbm, RowsHbm, StreamCollapse, StreamsHbm};
use crate::tensor::axis::Sixteen;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;
use crate::{Module, Op};

axes![
    E4 = 4,
    F2 = 2,
    Kh = 64,
    Kq = 64,
    Fh = 1024,
    Pr = 2,
    P3u = 3,
    P2u = 2,
    S8u = 8,
    Q73 = 73,
    Q36 = 36,
    B1 = 1024,
    Own = 8,
    Out = 512,
    Y1024 = 1024,
    L8 = 8,
    I2 = 2
];

/// Number of `E4` (4-expert) cluster-parallel groups across `Experts`.
#[derive(Clone, Debug)]
pub struct Groups<Experts>(PhantomData<Experts>);

impl<Experts: AxisName> AxisName for Groups<Experts> {
    const NAME: Ident = Ident::new("ClusterGroups");
    const SIZE: usize = {
        assert!(Experts::SIZE >= E4::SIZE && Experts::SIZE.is_multiple_of(E4::SIZE));
        Experts::SIZE / E4::SIZE
    };
}

type Grp<E> = Symbol<Groups<E>>;

type C = m![E4 / 2];
type Sl = m![E4 % 2, F2, Kh];
type DSl = m![E4 % 2, F2, Own, Fh / 128];
type LandSl<R> = m![E4 % 2, F2, Kh / 4, R / 8 % 4];
type Red<R> = m![E4 % 2, F2, R / 8 % 4, Fh % 128 / 64, Fh / 128];
type DRedHalf<R> = m![E4 % 2, F2, Own, R / 8 % 2, Out / 128];

/// Contiguous HBM `gate_up` NVFP4 table (`73 KiB/slice`: `64 KiB` codes + `8 KiB` scales + `1 KiB` tensor scales).
pub type CsGuTable<Experts, Chips = Chip> =
    HbmTensor<i8, Chips, m![{ Grp<Experts> }, E4, F2, Kh, Q73, B1]>;

/// Contiguous HBM `down` NVFP4 table (`36 KiB/slice`: `32 KiB` codes + `4 KiB` scales).
pub type CsDnTable<Experts, Chips = Chip> =
    HbmTensor<i8, Chips, m![{ Grp<Experts> }, E4, F2, Own, Fh / 128, Q36, B1]>;

/// Indexed per-layer HBM `gate_up` NVFP4 table (`[Layers, Groups, E4, F2, Kh, Q73, B1]`).
pub type LayeredCsGuTable<Layers, Experts, Chips = Chip> =
    HbmTensor<i8, Chips, m![Layers, { Grp<Experts> }, E4, F2, Kh, Q73, B1]>;

/// Indexed per-layer HBM `down` NVFP4 table (`[Layers, Groups, E4, F2, Own, Fh / 128, Q36, B1]`).
pub type LayeredCsDnTable<Layers, Experts, Chips = Chip> =
    HbmTensor<i8, Chips, m![Layers, { Grp<Experts> }, E4, F2, Own, Fh / 128, Q36, B1]>;

/// Pre-quantized `f8e4m3` global activation rows `[GlobalRows, Kh(64), Kq(64)]`.
pub type ActRows8<GlobalRows, Chips = Chip> = HbmTensor<f8e4m3, Chips, m![GlobalRows, Kh, Kq]>;

/// Output contribution slots `[Slots, Own(8), Out(512)]` (trailing rows reserved as dump slots).
pub type SlotTable<Slots, Chips = Chip> = HbmTensor<bf16, Chips, m![Slots, Own, Out]>;

type CsGu<Chips> = DmTensor<i8, Chips, C, Sl, m![Q73 # 96, B1]>;
type CsDn<Chips> = DmTensor<i8, Chips, C, DSl, m![Q36 # 64, B1]>;
type GateUpF8<Chips> = DmTensor<f8e4m3, Chips, C, Sl, m![Pr, Fh, Kq]>;
type DownF8<Chips> = DmTensor<f8e4m3, Chips, C, DSl, m![Out / 2, Fh % 128 / 32, Out % 2, Fh % 32]>;
type ScaleGuTrf<Chips> = TrfTensor<f8e4m3, Chips, C, Sl, m![1], m![Pr, Fh, Kq / 16]>;
type ScaleDnTrf<Chips> =
    TrfTensor<f8e4m3, Chips, C, DSl, m![1], m![Out / 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16]>;
type RowsDm<R, Chips> = DmTensor<f8e4m3, Chips, C, LandSl<R>, m![R % 8, R / 32, Kh % 4, Kq]>;
type Held<R, Chips> = TrfTensor<f8e4m3, Chips, C, Sl, m![R % 8], m![R / 8, Kq]>;
type SumsDm<R, Chips> = DmTensor<f32, Chips, C, Red<R>, m![R / 32, Pr, R % 8, Fh % 64]>;
type ActDm<R, Chips> = DmTensor<f8e4m3, Chips, C, Red<R>, m![R / 32, R % 8, Fh % 64]>;
type DHeldHalf<R, Chips> =
    TrfTensor<f8e4m3, Chips, C, DSl, m![R % 8], m![R % 192 / 8, Fh % 128 / 32, Fh % 32]>;
type ContribDm<R, Chips> = DmTensor<bf16, Chips, C, DRedHalf<R>, m![R / 16, R % 8, Out % 128]>;
type ScalarRedVrf<R, Chips> = VrfTensor<f32, Chips, C, Red<R>, m![1 # 8]>;

/// Cross-layer pipelined state (`6` DM pages + HBM `SlotTable`) for zero-bubble rolled multi-layer execution.
pub struct PipeState<MaxRows: AxisName, Slots: AxisName, Chips: M + 'static = Chip> {
    pub slots: SlotTable<Slots, Chips>,
    cur_gu: CsGu<Chips>,
    cur_rows: RowsDm<MaxRows, Chips>,
    prev_out: ContribDm<MaxRows, Chips>,
}

/// Per-group runtime dispatch tables (`32`-row `gate_up`, `192`-row half-TRF `down`, `64`-row scatter).
#[derive(DeviceSend)]
pub struct DispatchPlan<Experts: AxisName, MaxRows: AxisName, Chips: M + 'static = Chip> {
    pub gather_offsets: HbmTensor<i32, Chips, m![{ Grp<Experts> }, E4, F2, MaxRows]>,
    pub scatter_offsets:
        HbmTensor<i32, Chips, m![{ Grp<Experts> }, MaxRows / 64, E4, F2, MaxRows % 64]>,
    pub row_lens: HbmTensor<i32, Chips, m![{ Grp<Experts> }, E4, F2]>,
    pub group_quarters: HbmTensor<i32, Chips, m![Experts]>,
    pub group_blocks: HbmTensor<i32, Chips, m![Experts]>,
    pub group_q0: HbmTensor<i32, Chips, m![Experts]>,
    pub group_u0: HbmTensor<i32, Chips, m![Experts]>,
    pub group_q1: HbmTensor<i32, Chips, m![Experts]>,
    pub group_u1: HbmTensor<i32, Chips, m![Experts]>,
}

/// Packed `E4 Kh=64 Kq=64 F2=2` NVFP4 weights for `Experts` local experts on `Chips`.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(GuTable, DnTable))]
pub struct PackedNvfp4Experts<
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Chips: M + 'static = Chip,
    GuTable = CsGuTable<Experts, Chips>,
    DnTable = CsDnTable<Experts, Chips>,
> {
    pub gu: GuTable,
    pub dn: DnTable,
    shape: PhantomData<fn() -> (Experts, Hidden, Intermediate, Chips)>,
}

impl<
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Chips: M + 'static,
    GuTable,
    DnTable,
> PackedNvfp4Experts<Experts, Hidden, Intermediate, Chips, GuTable, DnTable>
{
    pub const fn new(gu: GuTable, dn: DnTable) -> Self {
        Self {
            gu,
            dn,
            shape: PhantomData,
        }
    }
}

/// Model-agnostic cluster-parallel `E4` NVFP4 batched SwiGLU MoE leaf (`100%` FP8 DPE peak).
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Weights))]
pub struct ClusterNvfp4SwiGlu<
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    MaxRows: AxisName,
    GlobalRows: AxisName,
    Slots: AxisName,
    Chips: M + 'static = Chip,
    Weights = PackedNvfp4Experts<Experts, Hidden, Intermediate, Chips>,
> {
    pub weights: Weights,
    shape: PhantomData<
        fn() -> (
            Experts,
            Hidden,
            Intermediate,
            MaxRows,
            GlobalRows,
            Slots,
            Chips,
        ),
    >,
}

impl<
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    MaxRows: AxisName,
    GlobalRows: AxisName,
    Slots: AxisName,
    Chips: M + 'static,
    Weights,
> ClusterNvfp4SwiGlu<Experts, Hidden, Intermediate, MaxRows, GlobalRows, Slots, Chips, Weights>
{
    pub const fn new(weights: Weights) -> Self {
        Self {
            weights,
            shape: PhantomData,
        }
    }
}

fn load_gu<E: AxisName, Chips: M>(
    device: &mut Device,
    gu_table: &CsGuTable<E, Chips>,
    g: usize,
    dst: &mut CsGu<Chips>,
) {
    gu_table
        .view()
        .tile::<m![{ Grp<E> }], 1, m![{ Grp<E> } = 1 # ({ Grp<E> }), E4, F2, Kh, Q73, B1]>(g)
        .to_dm_view(&mut device.tdma, dst.view_mut());
}

fn load_dn<E: AxisName, Chips: M>(
    device: &mut Device,
    dn_table: &CsDnTable<E, Chips>,
    g: usize,
    dst: &mut CsDn<Chips>,
) {
    dn_table
        .view()
        .tile::<m![{ Grp<E> }], 1, m![{ Grp<E> } = 1 # ({ Grp<E> }), E4, F2, Own, Fh / 128, Q36, B1]>(
            g,
        )
        .to_dm_view(&mut device.tdma, dst.view_mut());
}

fn load_scales_gu<Chips: M>(device: &mut Device, codes: &CsGu<Chips>) -> ScaleGuTrf<Chips> {
    // SAFETY: `P3u = 2` holds `8 KiB` of FP8 block scales `[Pr, Fh, Kq / 16]` in `S8u = 0..2`.
    let v = unsafe {
        codes
            .view()
            .reinterpret::<f8e4m3, m![P3u, S8u, Fh, Kq / 16]>()
    }
    .tile::<m![P3u], 1, m![P3u = 1 # 3, S8u, Fh, Kq / 16]>(2)
    .tile::<m![S8u], 2, m![P3u = 1 # 3, S8u = 2 # 8, Fh, Kq / 16]>(0);
    let v: DmTensorView<'_, f8e4m3, Chips, C, Sl, m![P3u = 1 # 3, Pr # 8, Fh, Kq / 16]> =
        unsafe { v.reshape() };
    device
        .sub
        .begin(v)
        .fetch::<m![Pr, Fh / 8], m![Fh % 8, Kq / 16]>()
        .collect::<m![Pr, Fh / 8], m![Fh % 8, Kq / 16]>()
        .to_trf()
}

fn restore_gu<Chips: M>(
    device: &mut Device,
    codes: &CsGu<Chips>,
    scales: &ScaleGuTrf<Chips>,
    w: &mut GateUpF8<Chips>,
) {
    // SAFETY: `P3u = 0..2` (`64 KiB`) hold `[Pr, Fh, Kq]` packed `f4e2m1` codes.
    let c: DmTensorView<'_, f4e2m1, Chips, C, Sl, m![Pr # 3, Fh, Kq]> = unsafe {
        codes
            .view()
            .reinterpret::<f4e2m1, m![P3u, Fh, Kq]>()
            .tile::<m![P3u], 2, m![P3u = 2 # 3, Fh, Kq]>(0)
            .reshape()
    };
    device
        .main
        .begin(c)
        .fetch::<m![Pr, Fh, Kq / 16], m![Kq % 16]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![Pr, Fh, Kq / 16], m![Kq % 16 # 32]>()
        .contract_outer::<m![Pr, Fh, Kq / 16], m![Kq % 16 # 32], _, _, _>(scales)
        .contract_packet::<m![Kq % 16]>()
        .contract_time::<m![Pr, Fh, Kq / 16]>()
        .contract_lane::<m![Pr, Fh, Kq / 16, Kq % 16 / 8], m![Kq % 8]>(LaneMode::Sequential)
        .cast::<f8e4m3, m![Kq % 8 # 32]>()
        .commit_trim::<m![Kq % 8]>()
        .commit_view(w.view_mut());
}

fn load_scales_dn<Chips: M>(device: &mut Device, codes: &CsDn<Chips>) -> ScaleDnTrf<Chips> {
    // SAFETY: `P2u = 1, S8u = 0` (`4 KiB`) holds `[Out / 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16]` FP8 scales.
    let v = unsafe {
        codes
            .view()
            .reinterpret::<f8e4m3, m![P2u, S8u, Out / 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16]>()
    }
    .tile::<m![P2u], 1, m![P2u = 1 # 2, S8u, Out / 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16]>(1)
    .tile::<m![S8u], 1, m![
        P2u = 1 # 2,
        S8u = 1 # 8,
        Out / 2,
        Fh % 128 / 32,
        Out % 2,
        Fh % 32 / 16
    ]>(0);
    device
        .sub
        .begin(v)
        .fetch::<m![Out / 2 / 2], m![Out / 2 % 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16]>()
        .collect::<m![Out / 2 / 2], m![Out / 2 % 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16]>()
        .to_trf()
}

fn restore_dn<Chips: M>(
    device: &mut Device,
    codes: &CsDn<Chips>,
    scales: &ScaleDnTrf<Chips>,
    w: &mut DownF8<Chips>,
) {
    // SAFETY: `P2u = 0` (`32 KiB`) holds `[Out / 2, Fh % 128 / 32, Out % 2, Fh % 32]` packed `f4e2m1` codes.
    let c = unsafe {
        codes
            .view()
            .reinterpret::<f4e2m1, m![P2u, Out / 2, Fh % 128 / 32, Out % 2, Fh % 32]>()
    }
    .tile::<m![P2u], 1, m![P2u = 1 # 2, Out / 2, Fh % 128 / 32, Out % 2, Fh % 32]>(0);
    device
        .main
        .begin(c)
        .fetch::<m![Out / 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16], m![Fh % 16]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![Out / 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16], m![Fh % 16 # 32]>()
        .contract_outer::<m![Out / 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16], m![Fh % 16 # 32], _, _, _>(
            scales,
        )
        .contract_packet::<m![Fh % 16]>()
        .contract_time::<m![Out / 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16]>()
        .contract_lane::<m![Out / 2, Fh % 128 / 32, Out % 2, Fh % 32 / 16, Fh % 16 / 8], m![Fh % 8]>(
            LaneMode::Sequential,
        )
        .cast::<f8e4m3, m![Fh % 8 # 32]>()
        .commit_trim::<m![Fh % 8]>()
        .commit_view(w.view_mut());
}

fn load_gu_scalar<R: AxisName, Chips: M, const ROW: usize>(
    device: &mut Device,
    codes: &CsGu<Chips>,
) -> ScalarRedVrf<R, Chips> {
    // SAFETY: every slice of an expert block replicates the FP32 scalar at `P3u = 2, Y1024 = ROW`.
    let v: DmTensorView<'_, f32, Chips, C, Red<R>, m![P3u, Y1024, 1 # 8]> = unsafe {
        codes
            .view()
            .reinterpret::<f32, m![P3u, Y1024, L8]>()
            .reshape()
    };
    let v = v
        .tile::<m![P3u], 1, m![P3u = 1 # 3, Y1024, 1 # 8]>(2)
        .tile::<m![Y1024], 1, m![P3u = 1 # 3, Y1024 = 1 # 1024, 1 # 8]>(ROW);
    device
        .sub
        .begin(v)
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

fn group_vec_flat<E: AxisName, Chips: M>(
    v: &HbmTensor<i32, Chips, m![E]>,
    g: usize,
) -> HbmTensor<i32, Chips, m![E4]> {
    // SAFETY: `E == Grp<E> * E4` selects group `g`'s four disjoint entries and nothing mutates `v`.
    unsafe {
        v.view()
            .reshape::<Chips, m![{ Grp<E> }, E4]>()
            .tile::<m![{ Grp<E> }], 1, m![{ Grp<E> } = 1 # ({ Grp<E> }), E4]>(g)
            .alias()
    }
}

fn group_vec<E: AxisName, Chips: M>(
    v: &HbmTensor<i32, Chips, m![{ Grp<E> }, E4, F2]>,
    g: usize,
) -> HbmTensor<i32, Chips, m![E4, F2]> {
    // SAFETY: the tile selects group `g`'s disjoint `[E4, F2]` entries and nothing mutates `v`.
    unsafe {
        v.view()
            .tile::<m![{ Grp<E> }], 1, m![{ Grp<E> } = 1 # ({ Grp<E> }), E4, F2]>(g)
            .alias()
    }
}

fn group_rows<E: AxisName, R: AxisName, Chips: M>(
    v: &HbmTensor<i32, Chips, m![{ Grp<E> }, E4, F2, R]>,
    g: usize,
) -> HbmTensor<i32, Chips, m![E4, F2, R]> {
    // SAFETY: the tile selects group `g`'s disjoint `[E4, F2, R]` offsets and nothing mutates `v`.
    unsafe {
        v.view()
            .tile::<m![{ Grp<E> }], 1, m![{ Grp<E> } = 1 # ({ Grp<E> }), E4, F2, R]>(g)
            .alias()
    }
}

fn land_x<E: AxisName, R: AxisName, G: AxisName, Chips: M + 'static>(
    device: &mut Device,
    x: &ActRows8<G, Chips>,
    plan: &DispatchPlan<E, R, Chips>,
    g: usize,
    rows: &mut RowsDm<R, Chips>,
) {
    let offsets = group_rows::<E, R, Chips>(&plan.gather_offsets, g);
    let lens = group_vec::<E, Chips>(&plan.row_lens, g);
    x.gather::<m![G], m![Kh, Kq]>()
        .by_byte_offsets::<m![E4, F2, R]>(&offsets)
        .prefix::<m![R], _>(&lens, 0)
        .to_dm_view(&mut device.tdma, rows.view_mut());
}

fn hold_x<R: AxisName, Chips: M>(
    device: &mut Device,
    rows: &RowsDm<R, Chips>,
    quarters: usize,
) -> Held<R, Chips> {
    device
        .sub
        .begin(rows.view())
        .fetch::<m![R % 8, R / 32, Kh % 4], m![Kq]>()
        .switch::<Sl, m![R % 8, R / 32, R / 8 % 4]>(SwitchConfig::InterTranspose {
            slice1: 4,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![R % 8, R / 32, R / 8 % 4, Kq / 32], m![Kq % 32]>()
        .to_trf_prefix::<m![R / 32], _, _>(quarters)
}

/// Full-rate (`m![Kq] = 64`, `4`-way weight reuse `R / 8 % 4`) FP8 DPE `gate_up`.
fn gateup<R: AxisName, Chips: M>(
    device: &mut Device,
    w: &GateUpF8<Chips>,
    held: &Held<R, Chips>,
    sums: &mut SumsDm<R, Chips>,
    quarters: usize,
) {
    device
        .main
        .begin(w.view())
        .fetch::<m![R / 32, Pr, Fh / 128, Fh % 128 / 64, Fh % 64, Kq / 32], m![Kq % 32]>()
        .collect::<m![R / 32, Pr, Fh / 128, Fh % 128 / 64, Fh % 64, Kq / 32], m![Kq % 32]>()
        .contract_outer::<m![R / 32, Pr, Fh / 128, Fh % 128 / 64, Fh % 64, R / 8 % 4], m![Kq], _, _, _>(
            held,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![R / 32, Pr, Fh / 128, Fh % 128 / 64, Fh % 64, R / 8 % 4]>()
        .contract_lane::<m![R / 32, Pr, Fh / 128, Fh % 128 / 64, Fh % 64, R / 8 % 4], m![R % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<Red<R>, m![R / 32, Pr, Fh % 64]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .transpose::<m![R / 32, Pr, Fh % 64 / 2, R % 8], m![Fh % 2 # 8]>()
        .commit_trim::<m![Fh % 2]>()
        .commit_prefix::<m![R / 32], _, _>(sums.view_mut(), quarters);
}

fn activate<R: AxisName, Chips: M>(
    device: &mut Device,
    sums: &SumsDm<R, Chips>,
    silu: &mut SumsDm<R, Chips>,
    act: &mut ActDm<R, Chips>,
    gate_scale: &ScalarRedVrf<R, Chips>,
    up_act_scale: &ScalarRedVrf<R, Chips>,
    quarters: usize,
) {
    device
        .main
        .begin(
            sums.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh % 64]>(0),
        )
        .fetch::<m![R / 32, R % 8, Fh % 64 / 8], m![Fh % 8]>()
        .collect::<m![R / 32, R % 8, Fh % 64 / 8], m![Fh % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 32, R % 8, Fh % 64 / 4], m![Fh % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gate_scale)
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_widen_concat::<m![R / 32, R % 8, Fh % 64 / 8], m![Fh % 8]>()
        .vector_final()
        .commit_trim::<m![Fh % 8]>()
        .commit_prefix::<m![R / 32], _, _>(
            silu.view_mut()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 #{!} 2, R % 8, Fh % 64]>(0),
            quarters,
        );
    device
        .main
        .begin_interleaved::<I2, _, _, _, _, _>(
            silu.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh % 64]>(0),
            sums.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh % 64]>(1),
        )
        .fetch::<m![R / 32, R % 8, Fh % 64 / 8, I2], m![Fh % 8]>()
        .collect::<m![R / 32, R % 8, Fh % 64 / 8, I2], m![Fh % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<I2, m![R / 32, R % 8, Fh % 64 / 8]>()
        .vector_narrow_split::<m![R / 32, R % 8, Fh % 64 / 4], m![Fh % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), up_act_scale)
        .vector_widen_concat::<m![R / 32, R % 8, Fh % 64 / 8], m![Fh % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -448.0f32)
        .vector_clip(ClipBinaryOpF32::Min, 448.0f32)
        .vector_final()
        .cast::<f8e4m3, m![Fh % 8 # 32]>()
        .commit_trim::<m![Fh % 8]>()
        .commit_prefix::<m![R / 32], _, _>(act.view_mut(), quarters);
}

/// Broadcasts one `192`-row half into `24 KiB` TRF (`<= 32 KiB` bank) so `down_hold` overlaps `restore_dn`.
fn down_hold_half<R: AxisName, Chips: M>(
    device: &mut Device,
    act: &ActDm<R, Chips>,
    half: usize,
    half_quarters: usize,
) -> DHeldHalf<R, Chips> {
    // SAFETY: `R / 32 == (R / 192, R % 192 / 32)` splits `ActDm` into two 192-row halves.
    let act_h: DmTensorView<
        '_,
        f8e4m3,
        Chips,
        C,
        Red<R>,
        m![R / 192 = 1 # (R / 192), R % 192 / 32, R % 8, Fh % 64],
    > = unsafe {
        act.view()
            .reshape::<Chips, C, Red<R>, m![R / 192, R % 192 / 32, R % 8, Fh % 64]>()
    }
    .tile::<m![R / 192], 1, m![R / 192 = 1 # (R / 192), R % 192 / 32, R % 8, Fh % 64]>(half);
    device
        .sub
        .begin(act_h)
        .fetch::<m![R % 8, R % 192 / 32], m![Fh % 64]>()
        .switch::<DSl, m![R % 8, R % 192 / 32, R / 8 % 4, Fh % 128 / 64]>(
            SwitchConfig::Broadcast1 {
                slice1: 8,
                slice0: 8,
            },
        )
        .collect::<m![R % 8, R % 192 / 32, R / 8 % 4, Fh % 128 / 64, Fh % 64 / 32], m![Fh % 32]>()
        .to_trf_prefix::<m![R % 192 / 32], _, _>(half_quarters)
}

/// Full-rate (`K_slice = 128`, `512` MACs/slice-cycle) FP8 DPE `down` on one `192`-row half (`16`-row units).
fn down_bf16_half<R: AxisName, Chips: M>(
    device: &mut Device,
    w: &DownF8<Chips>,
    dheld: &DHeldHalf<R, Chips>,
    dst: &mut ContribDm<R, Chips>,
    half: usize,
    half_units: usize,
) {
    // SAFETY: `R / 16 == (R / 192, R % 192 / 16)` splits `ContribDm` into two 192-row halves.
    let dst_h = unsafe {
        dst.view_mut()
            .reshape::<Chips, C, DRedHalf<R>, m![R / 192, R % 192 / 16, R % 8, Out % 128]>()
    };
    let dst_slice = dst_h.tile::<m![R / 192], 1, m![
        R / 192 = 1 #{!} (R / 192),
        R % 192 / 16,
        R % 8,
        Out % 128
    ]>(half);
    device
        .main
        .begin(w.view())
        .fetch::<m![
            R % 192 / 16,
            Out / 128,
            Out % 128 / 2,
            Fh % 128 / 32,
            Out % 2
        ], m![Fh % 32]>()
        .collect::<m![
            R % 192 / 16,
            Out / 128,
            Out % 128 / 2,
            Fh % 128 / 32,
            Out % 2
        ], m![Fh % 32]>()
        .contract_outer::<m![
            R % 192 / 16,
            Out / 128,
            Out % 128 / 2,
            Fh % 128 / 32,
            R / 8 % 2
        ], m![Out % 2, Fh % 32], _, _, _>(dheld)
        .contract_packet::<m![Out % 2]>()
        .contract_time::<m![R % 192 / 16, Out / 128, Out % 128 / 2, R / 8 % 2]>()
        .contract_lane::<m![R % 192 / 16, Out / 128, Out % 128 / 2, R / 8 % 2, Out % 2], m![R % 8]>(
            LaneMode::Interleaved,
        )
        .vector_init()
        .vector_inter_slice_reduce::<DRedHalf<R>, m![R % 192 / 16, Out % 128]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .cast::<bf16, m![R % 8 # 16]>()
        .transpose::<m![R % 192 / 16, Out % 128 / 4, R % 8], m![Out % 4 # 16]>()
        .commit_trim::<m![Out % 4]>()
        .commit_prefix::<m![R % 192 / 16], _, _>(dst_slice, half_units);
}

fn scatter_out<E: AxisName, R: AxisName, S: AxisName, Chips: M + 'static>(
    device: &mut Device,
    out: &ContribDm<R, Chips>,
    slots: &mut SlotTable<S, Chips>,
    plan: &DispatchPlan<E, R, Chips>,
    g: usize,
    blocks: usize,
) {
    let group_b = plan.scatter_offsets.view().tile::<m![{ Grp<E> }], 1, m![
        { Grp<E> } = 1 # ({ Grp<E> }),
        R / 64,
        E4,
        F2,
        R % 64
    ]>(g);
    // SAFETY: `R / 16 == (R / 64, R % 64 / 16)` preserves contiguous 64-row block order.
    let out_b: DmTensorView<
        '_,
        bf16,
        Chips,
        C,
        DRedHalf<R>,
        m![R / 64, R % 64 / 16, R % 8, Out % 128],
    > = unsafe { out.view().reshape() };
    for b in 0..blocks {
        // SAFETY: `(g, b)` selects a contiguous `[E4, F2, R % 64]` slice with no padding.
        let off_b: HbmTensor<i32, Chips, m![E4, F2, R % 64]> = unsafe {
            group_b
                .clone()
                .tile::<m![R / 64], 1, m![
                    { Grp<E> } = 1 # ({ Grp<E> }),
                    R / 64 = 1 # (R / 64),
                    E4,
                    F2,
                    R % 64
                ]>(b)
                .alias()
        };
        let dm_b = out_b.clone().tile::<m![R / 64], 1, m![
            R / 64 = 1 # (R / 64),
            R % 64 / 16,
            R % 8,
            Out % 128
        ]>(b);
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![E4, F2, R % 64]>(off_b.view())
            .from_dm_view(&mut device.tdma, dm_b);
    }
}

impl<
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    MaxRows: AxisName,
    GlobalRows: AxisName,
    Slots: AxisName,
    Chips: M + 'static,
    GuTable,
    DnTable,
>
    ClusterNvfp4SwiGlu<
        Experts,
        Hidden,
        Intermediate,
        MaxRows,
        GlobalRows,
        Slots,
        Chips,
        PackedNvfp4Experts<Experts, Hidden, Intermediate, Chips, GuTable, DnTable>,
    >
where
    GuTable: Borrow<CsGuTable<Experts, Chips>>,
    DnTable: Borrow<CsDnTable<Experts, Chips>>,
{
    /// Opens a cross-layer [`PipeState`] by issuing group 0's prologue weight and activation loads.
    pub fn begin_pipe(
        &self,
        device: &mut Device,
        x: &ActRows8<GlobalRows, Chips>,
        plan: &DispatchPlan<Experts, MaxRows, Chips>,
    ) -> PipeState<MaxRows, Slots, Chips> {
        let gu_table = self.weights.gu.borrow();
        let mut cur_gu: CsGu<Chips> = DmTensor::new();
        let mut cur_rows: RowsDm<MaxRows, Chips> = DmTensor::new();
        load_gu::<Experts, Chips>(device, gu_table, 0, &mut cur_gu);
        land_x::<Experts, MaxRows, GlobalRows, Chips>(device, x, plan, 0, &mut cur_rows);
        PipeState {
            slots: SlotTable::new(),
            cur_gu,
            cur_rows,
            prev_out: DmTensor::new(),
        }
    }

    /// Executes one full layer inside an active [`PipeState`], overlapping `g=3`'s scatter with the
    /// next layer's `g=0` `gate_up` and preloading the next layer's `g=0` weights behind `g=3`'s `down`.
    pub fn step_pipe(
        &self,
        device: &mut Device,
        x: &ActRows8<GlobalRows, Chips>,
        plan: &DispatchPlan<Experts, MaxRows, Chips>,
        st: &mut PipeState<MaxRows, Slots, Chips>,
    ) {
        const {
            assert!(Hidden::SIZE == Kh::SIZE * Kq::SIZE);
            assert!(Hidden::SIZE == Own::SIZE * Out::SIZE);
            assert!(Intermediate::SIZE == F2::SIZE * Fh::SIZE);
            assert!(MaxRows::SIZE == 384);
            assert!(Experts::SIZE >= E4::SIZE && Experts::SIZE.is_multiple_of(E4::SIZE));
        }

        let gu_table = self.weights.gu.borrow();
        let dn_table = self.weights.dn.borrow();
        let num_groups = Groups::<Experts>::SIZE;

        #[unroll]
        for g in 0..num_groups {
            let quarters = group_vec_flat::<Experts, Chips>(&plan.group_quarters, g)
                .extent::<m![MaxRows / 32]>();
            let q0 = group_vec_flat::<Experts, Chips>(&plan.group_q0, g)
                .extent::<m![MaxRows % 192 / 32]>();
            let u0 = group_vec_flat::<Experts, Chips>(&plan.group_u0, g)
                .extent::<m![MaxRows % 192 / 16]>();
            let q1 = group_vec_flat::<Experts, Chips>(&plan.group_q1, g)
                .extent::<m![MaxRows % 192 / 32]>();
            let u1 = group_vec_flat::<Experts, Chips>(&plan.group_u1, g)
                .extent::<m![MaxRows % 192 / 16]>();
            let prev_g = (g + num_groups - 1) % num_groups;
            let prev_blocks = group_vec_flat::<Experts, Chips>(&plan.group_blocks, prev_g)
                .extent::<m![MaxRows / 64]>();
            let next_g = (g + 1) % num_groups;

            let mut cur_dn: CsDn<Chips> = DmTensor::new();
            load_dn::<Experts, Chips>(device, dn_table, g, &mut cur_dn);
            let mut w_gu: GateUpF8<Chips> = DmTensor::new();
            {
                let sc_gu = load_scales_gu::<Chips>(device, &st.cur_gu);
                restore_gu::<Chips>(device, &st.cur_gu, &sc_gu, &mut w_gu);
            }
            let g_scale = load_gu_scalar::<MaxRows, Chips, 256>(device, &st.cur_gu);
            let ua_scale = load_gu_scalar::<MaxRows, Chips, 257>(device, &st.cur_gu);

            let held = hold_x::<MaxRows, Chips>(device, &st.cur_rows, quarters);

            // Full-rate `R / 32` (`4`-way weight reuse) FP8 DPE `gateup`.
            let mut sums: SumsDm<MaxRows, Chips> = DmTensor::new();
            gateup::<MaxRows, Chips>(device, &w_gu, &held, &mut sums, quarters);
            drop(held);
            drop(w_gu);

            scatter_out::<Experts, MaxRows, Slots, Chips>(
                device,
                &st.prev_out,
                &mut st.slots,
                plan,
                prev_g,
                prev_blocks,
            );

            // Preload `next_g`'s `x` (overlaps `gateup` tail) and `cs_gu` (overlaps `activate + restore_dn + down`).
            land_x::<Experts, MaxRows, GlobalRows, Chips>(
                device,
                x,
                plan,
                next_g,
                &mut st.cur_rows,
            );
            load_gu::<Experts, Chips>(device, gu_table, next_g, &mut st.cur_gu);

            let mut act: ActDm<MaxRows, Chips> = DmTensor::new();
            {
                let mut silu: SumsDm<MaxRows, Chips> = DmTensor::new();
                activate::<MaxRows, Chips>(
                    device, &sums, &mut silu, &mut act, &g_scale, &ua_scale, quarters,
                );
            }
            drop(sums);

            // Restore `w_dn` (Main, `8.7 us`) overlapped with `24 KiB` `down_hold_half(0)` (Sub, `6 us`)!
            let mut w_dn: DownF8<Chips> = DmTensor::new();
            let dheld0 = {
                let sc_dn = load_scales_dn::<Chips>(device, &cur_dn);
                restore_dn::<Chips>(device, &cur_dn, &sc_dn, &mut w_dn);
                let dh0 = down_hold_half::<MaxRows, Chips>(device, &act, 0, q0);
                drop(sc_dn);
                dh0
            };
            drop(cur_dn);

            down_bf16_half::<MaxRows, Chips>(device, &w_dn, &dheld0, &mut st.prev_out, 0, u0);
            drop(dheld0);
            if u1 > 0 {
                let dheld1 = down_hold_half::<MaxRows, Chips>(device, &act, 1, q1);
                down_bf16_half::<MaxRows, Chips>(device, &w_dn, &dheld1, &mut st.prev_out, 1, u1);
                drop(dheld1);
            }
            drop(act);
            drop(w_dn);
        }
    }

    /// Flushes the final pending group scatter and returns the populated [`SlotTable`].
    pub fn finish_pipe(
        &self,
        device: &mut Device,
        plan: &DispatchPlan<Experts, MaxRows, Chips>,
        mut st: PipeState<MaxRows, Slots, Chips>,
    ) -> SlotTable<Slots, Chips> {
        let last_g = Groups::<Experts>::SIZE - 1;
        let last_blocks = group_vec_flat::<Experts, Chips>(&plan.group_blocks, last_g)
            .extent::<m![MaxRows / 64]>();
        scatter_out::<Experts, MaxRows, Slots, Chips>(
            device,
            &st.prev_out,
            &mut st.slots,
            plan,
            last_g,
            last_blocks,
        );
        st.slots
    }

    /// Executes one standalone layer into an existing `slots` HBM buffer (`0` outer DM pages).
    pub fn run_into(
        &self,
        device: &mut Device,
        x: &ActRows8<GlobalRows, Chips>,
        plan: &DispatchPlan<Experts, MaxRows, Chips>,
        slots: &mut SlotTable<Slots, Chips>,
    ) {
        const {
            assert!(Hidden::SIZE == Kh::SIZE * Kq::SIZE);
            assert!(Hidden::SIZE == Own::SIZE * Out::SIZE);
            assert!(Intermediate::SIZE == F2::SIZE * Fh::SIZE);
            assert!(MaxRows::SIZE == 384);
            assert!(Experts::SIZE >= E4::SIZE && Experts::SIZE.is_multiple_of(E4::SIZE));
        }

        let gu_table = self.weights.gu.borrow();
        let dn_table = self.weights.dn.borrow();
        let num_groups = Groups::<Experts>::SIZE;

        let mut cur_quarters =
            group_vec_flat::<Experts, Chips>(&plan.group_quarters, 0).extent::<m![MaxRows / 32]>();
        let mut cur_blocks =
            group_vec_flat::<Experts, Chips>(&plan.group_blocks, 0).extent::<m![MaxRows / 64]>();
        let mut cur_q0 =
            group_vec_flat::<Experts, Chips>(&plan.group_q0, 0).extent::<m![MaxRows % 192 / 32]>();
        let mut cur_u0 =
            group_vec_flat::<Experts, Chips>(&plan.group_u0, 0).extent::<m![MaxRows % 192 / 16]>();
        let mut cur_q1 =
            group_vec_flat::<Experts, Chips>(&plan.group_q1, 0).extent::<m![MaxRows % 192 / 32]>();
        let mut cur_u1 =
            group_vec_flat::<Experts, Chips>(&plan.group_u1, 0).extent::<m![MaxRows % 192 / 16]>();
        let mut prev_blocks = cur_blocks;

        let mut cur_gu: CsGu<Chips> = DmTensor::new();
        load_gu::<Experts, Chips>(device, gu_table, 0, &mut cur_gu);
        let mut cur_rows: RowsDm<MaxRows, Chips> = DmTensor::new();
        land_x::<Experts, MaxRows, GlobalRows, Chips>(device, x, plan, 0, &mut cur_rows);
        let mut prev_out: Option<ContribDm<MaxRows, Chips>> = None;

        #[unroll]
        for g in 0..num_groups {
            let quarters = cur_quarters;
            let blocks = cur_blocks;
            let q0 = cur_q0;
            let u0 = cur_u0;
            let q1 = cur_q1;
            let u1 = cur_u1;
            let has_next = g + 1 < num_groups;

            let mut cur_dn: CsDn<Chips> = DmTensor::new();
            load_dn::<Experts, Chips>(device, dn_table, g, &mut cur_dn);
            let mut w_gu: GateUpF8<Chips> = DmTensor::new();
            {
                let sc_gu = load_scales_gu::<Chips>(device, &cur_gu);
                restore_gu::<Chips>(device, &cur_gu, &sc_gu, &mut w_gu);
            }
            let g_scale = load_gu_scalar::<MaxRows, Chips, 256>(device, &cur_gu);
            let ua_scale = load_gu_scalar::<MaxRows, Chips, 257>(device, &cur_gu);
            drop(cur_gu);

            let held = hold_x::<MaxRows, Chips>(device, &cur_rows, quarters);
            drop(cur_rows);

            let mut sums: SumsDm<MaxRows, Chips> = DmTensor::new();
            gateup::<MaxRows, Chips>(device, &w_gu, &held, &mut sums, quarters);
            drop(held);
            drop(w_gu);

            if let Some(p_out) = prev_out.take() {
                scatter_out::<Experts, MaxRows, Slots, Chips>(
                    device,
                    &p_out,
                    slots,
                    plan,
                    g - 1,
                    prev_blocks,
                );
                drop(p_out);
            }

            let mut next_rows: RowsDm<MaxRows, Chips> = DmTensor::new();
            if has_next {
                land_x::<Experts, MaxRows, GlobalRows, Chips>(
                    device,
                    x,
                    plan,
                    g + 1,
                    &mut next_rows,
                );
            }
            let mut next_gu: CsGu<Chips> = DmTensor::new();
            if has_next {
                load_gu::<Experts, Chips>(device, gu_table, g + 1, &mut next_gu);
            }

            let mut act: ActDm<MaxRows, Chips> = DmTensor::new();
            {
                let mut silu: SumsDm<MaxRows, Chips> = DmTensor::new();
                activate::<MaxRows, Chips>(
                    device, &sums, &mut silu, &mut act, &g_scale, &ua_scale, quarters,
                );
            }
            drop(sums);

            let mut w_dn: DownF8<Chips> = DmTensor::new();
            let dheld0 = {
                let sc_dn = load_scales_dn::<Chips>(device, &cur_dn);
                restore_dn::<Chips>(device, &cur_dn, &sc_dn, &mut w_dn);
                let dh0 = down_hold_half::<MaxRows, Chips>(device, &act, 0, q0);
                drop(sc_dn);
                dh0
            };
            drop(cur_dn);

            let mut out_bf16: ContribDm<MaxRows, Chips> = DmTensor::new();
            down_bf16_half::<MaxRows, Chips>(device, &w_dn, &dheld0, &mut out_bf16, 0, u0);
            drop(dheld0);
            if u1 > 0 {
                let dheld1 = down_hold_half::<MaxRows, Chips>(device, &act, 1, q1);
                down_bf16_half::<MaxRows, Chips>(device, &w_dn, &dheld1, &mut out_bf16, 1, u1);
                drop(dheld1);
            }
            drop(act);
            drop(w_dn);
            prev_out = Some(out_bf16);

            cur_gu = next_gu;
            cur_rows = next_rows;
            if has_next {
                prev_blocks = blocks;
                cur_quarters = group_vec_flat::<Experts, Chips>(&plan.group_quarters, g + 1)
                    .extent::<m![MaxRows / 32]>();
                cur_blocks = group_vec_flat::<Experts, Chips>(&plan.group_blocks, g + 1)
                    .extent::<m![MaxRows / 64]>();
                cur_q0 = group_vec_flat::<Experts, Chips>(&plan.group_q0, g + 1)
                    .extent::<m![MaxRows % 192 / 32]>();
                cur_u0 = group_vec_flat::<Experts, Chips>(&plan.group_u0, g + 1)
                    .extent::<m![MaxRows % 192 / 16]>();
                cur_q1 = group_vec_flat::<Experts, Chips>(&plan.group_q1, g + 1)
                    .extent::<m![MaxRows % 192 / 32]>();
                cur_u1 = group_vec_flat::<Experts, Chips>(&plan.group_u1, g + 1)
                    .extent::<m![MaxRows % 192 / 16]>();
            }
        }
        drop(cur_gu);
        drop(cur_rows);

        if let Some(last_out) = prev_out.take() {
            let last_g = num_groups - 1;
            scatter_out::<Experts, MaxRows, Slots, Chips>(
                device, &last_out, slots, plan, last_g, cur_blocks,
            );
        }
    }
}

/// Runs layer `layer` of an indexed per-layer NVFP4 expert stack into `slots` (`0` outer DM pages).
#[allow(clippy::too_many_arguments)]
pub fn run_cluster_nvfp4_layer<
    Layers: AxisName,
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    MaxRows: AxisName,
    GlobalRows: AxisName,
    Slots: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    gu_layers: &LayeredCsGuTable<Layers, Experts, Chips>,
    dn_layers: &LayeredCsDnTable<Layers, Experts, Chips>,
    layer: usize,
    x: &ActRows8<GlobalRows, Chips>,
    plan: &DispatchPlan<Experts, MaxRows, Chips>,
    slots: &mut SlotTable<Slots, Chips>,
) {
    // SAFETY: `tile(layer)` selects one layer's disjoint `[Groups, ...]` slice without mutation.
    let gu: CsGuTable<Experts, Chips> = unsafe {
        gu_layers
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, { Grp<Experts> }, E4, F2, Kh, Q73, B1]>(
                layer,
            )
            .alias()
    };
    let dn: CsDnTable<Experts, Chips> = unsafe {
        dn_layers
            .view()
            .tile::<
                m![Layers],
                1,
                m![Layers = 1 # Layers, { Grp<Experts> }, E4, F2, Own, Fh / 128, Q36, B1],
            >(layer)
            .alias()
    };
    let leaf = ClusterNvfp4SwiGlu::<
        Experts,
        Hidden,
        Intermediate,
        MaxRows,
        GlobalRows,
        Slots,
        Chips,
        PackedNvfp4Experts<
            Experts,
            Hidden,
            Intermediate,
            Chips,
            &CsGuTable<Experts, Chips>,
            &CsDnTable<Experts, Chips>,
        >,
    >::new(PackedNvfp4Experts::new(&gu, &dn));
    leaf.run_into(device, x, plan, slots);
}

impl<
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    MaxRows: AxisName,
    GlobalRows: AxisName,
    Slots: AxisName,
    Chips: M + 'static,
    GuTable,
    DnTable,
>
    Op<(
        &ActRows8<GlobalRows, Chips>,
        &DispatchPlan<Experts, MaxRows, Chips>,
    )>
    for ClusterNvfp4SwiGlu<
        Experts,
        Hidden,
        Intermediate,
        MaxRows,
        GlobalRows,
        Slots,
        Chips,
        PackedNvfp4Experts<Experts, Hidden, Intermediate, Chips, GuTable, DnTable>,
    >
where
    GuTable: Borrow<CsGuTable<Experts, Chips>>,
    DnTable: Borrow<CsDnTable<Experts, Chips>>,
{
    type Output = SlotTable<Slots, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (x, plan): (
            &ActRows8<GlobalRows, Chips>,
            &DispatchPlan<Experts, MaxRows, Chips>,
        ),
    ) -> Self::Output {
        let mut slots = SlotTable::<Slots, Chips>::new();
        self.run_into(device, x, plan, &mut slots);
        slots
    }
}

/// Weighted combine of live `[SlotRows, TopK2, Hidden]` slots (`TopK × F2`) via [`StreamCollapse`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct EpSlotCombine<
    SlotRows: AxisName,
    TopK2: AxisName,
    Hidden: AxisName,
    Slots: AxisName,
    Chips: M + 'static = Chip,
>(PhantomData<fn() -> (SlotRows, TopK2, Hidden, Slots, Chips)>);

impl<SlotRows: AxisName, TopK2: AxisName, Hidden: AxisName, Slots: AxisName, Chips: M + 'static>
    EpSlotCombine<SlotRows, TopK2, Hidden, Slots, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<SlotRows: AxisName, TopK2: AxisName, Hidden: AxisName, Slots: AxisName, Chips: M + 'static>
    Op<(
        &SlotTable<Slots, Chips>,
        &RowVecHbm<Chips, SlotRows, Sixteen>,
        &Value<Chips>,
    )> for EpSlotCombine<SlotRows, TopK2, Hidden, Slots, Chips>
{
    type Output = RowsHbm<Chips, SlotRows, Hidden>;

    fn forward(
        &self,
        device: &mut Device,
        (slots, weights, live_rows): (
            &SlotTable<Slots, Chips>,
            &RowVecHbm<Chips, SlotRows, Sixteen>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(Hidden::SIZE == Own::SIZE * Out::SIZE);
            assert!(Slots::SIZE == SlotRows::SIZE * TopK2::SIZE);
            assert!(Sixteen::SIZE >= TopK2::SIZE);
        }
        // SAFETY: `Slots == SlotRows * TopK2` and `Own * Out == Hidden` preserve contiguous row layout.
        let active: StreamsHbm<Chips, SlotRows, TopK2, Hidden> = unsafe {
            slots
                .view()
                .reshape::<Chips, m![SlotRows, TopK2, Hidden]>()
                .alias()
        };
        Module::forward(
            &StreamCollapse::<TopK2>::new(),
            device,
            (),
            &mut (),
            (&active, weights, live_rows),
        )
    }
}
