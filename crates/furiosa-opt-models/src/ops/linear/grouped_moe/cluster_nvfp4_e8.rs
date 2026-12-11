//! Cluster-parallel `E8` (`8` experts/group = `4`/cluster × `64` slices/expert) NVFP4
//! (`f4e2m1` + `f8e4m3`) batched SwiGLU MoE leaf for 4-way tensor-parallel routed experts.
//!
//! - Holds all `64` experts per chip (`Inter_local = 512`) with zero cross-chip skew, dynamic
//!   per-layer `active_groups` (`0` DM back-edge phi-copies via explicit 2-buffer ping-pong),
//!   direct `256-B` 4-bit activation gathers (`Kh%8 × Kq/2 = 256 B`), `0` `WriteCache(1)` unzip,
//!   single-pass `32 KiB` half-TRF `DHeld`, and `256-B` FP8 `SlotTableFp8` (`Out%256 × 1 B`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;

axes![
    E8 = 8,
    Kh = 64,
    Kq = 64,
    Fh512 = 512,
    Pr = 2,
    P2u = 2,
    S8u = 8,
    Q37 = 37,
    Q18 = 18,
    B1 = 1024,
    Own = 8,
    Out = 512,
    Y1024 = 1024,
    L8 = 8,
    I2 = 2,
    Sb2 = 2,
    Sb4 = 4
];

/// Flat 1-D axis of size `Layers * E8` for runtime-indexed `active_groups` extents.
#[derive(Clone, Copy, Debug)]
pub struct FlatLayersE8<Layers>(PhantomData<Layers>);

impl<Layers: AxisName> AxisName for FlatLayersE8<Layers> {
    const NAME: Ident = Ident::new("FlatLayersE8");
    const SIZE: usize = Layers::SIZE * E8::SIZE;
}

/// Flat 1-D axis of size `Layers * MaxGroups` for runtime-indexed per-group extents.
#[derive(Clone, Copy, Debug)]
pub struct LayerGroups<Layers, MaxGroups>(PhantomData<(Layers, MaxGroups)>);

impl<Layers: AxisName, MaxGroups: AxisName> AxisName for LayerGroups<Layers, MaxGroups> {
    const NAME: Ident = Ident::new("LayerGroups");
    const SIZE: usize = Layers::SIZE * MaxGroups::SIZE;
}

/// Flat 1-D axis of size `Layers * MaxGroups * E8`.
#[derive(Clone, Copy, Debug)]
pub struct FlatGroupE8<Layers, MaxGroups>(PhantomData<(Layers, MaxGroups)>);

impl<Layers: AxisName, MaxGroups: AxisName> AxisName for FlatGroupE8<Layers, MaxGroups> {
    const NAME: Ident = Ident::new("FlatGroupE8");
    const SIZE: usize = Layers::SIZE * MaxGroups::SIZE * E8::SIZE;
}

type C = m![E8 / 4];
type Sl = m![E8 % 4, Kh];
type LandSl4<R> = m![E8 % 4, Kh / 8, R / 8 % 8];
type Red<R> = m![E8 % 4, R / 8 % 4, Fh512 % 64 / 32, Fh512 / 64];
type DSl = m![E8 % 4, Own, Fh512 / 64];
type DRed<R> = m![E8 % 4, Own, R / 8 % 4, Out / 256];

/// Indexed per-layer NVFP4 `gate_up` table (`37 KiB/slice`: `32 KiB` codes + `4 KiB` scales + `1 KiB` header).
pub type LayeredGuE8<Layers, Experts, Chips = Chip> =
    HbmTensor<i8, Chips, m![Layers, Experts, Kh, Q37, B1]>;

/// Indexed per-layer NVFP4 `down` table (`18 KiB/slice`: `16 KiB` codes + `2 KiB` scales).
pub type LayeredDnE8<Layers, Experts, Chips = Chip> =
    HbmTensor<i8, Chips, m![Layers, Experts, Own, Fh512 / 64, Q18, B1]>;

/// Packed 4-bit global activation rows `[GlobalRows, Kh / 8, Kh % 8, Kq / 2]` (`256-B` gather atom).
pub type ActRows4<GlobalRows, Chips = Chip> =
    HbmTensor<i8, Chips, m![GlobalRows, Kh / 8, Kh % 8, Kq / 2]>;

/// FP8 output contribution slots `[Slots, Own(8), Out(512)]` (`Out % 256 = 256-B` scatter burst).
pub type SlotTableFp8<Slots, Chips = Chip> = HbmTensor<f8e4m3, Chips, m![Slots, Own, Out]>;

type CsGu<Chips> = DmTensor<i8, Chips, C, Sl, m![Q37 # 64, B1]>;
type CsDn<Chips> = DmTensor<i8, Chips, C, DSl, m![Q18 # 32, B1]>;
type GateUpF8<Chips> = DmTensor<f8e4m3, Chips, C, Sl, m![Pr, Fh512, Kq]>;
type DownF8<Chips> =
    DmTensor<f8e4m3, Chips, C, DSl, m![Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32]>;
type ScaleGuTrf<Chips> = TrfTensor<f8e4m3, Chips, C, Sl, m![1], m![Pr, Fh512, Kq / 16]>;
type ScaleDnTrf<Chips> =
    TrfTensor<f8e4m3, Chips, C, DSl, m![1], m![Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16]>;
type Rows4Dm<R, Chips> = DmTensor<i8, Chips, C, LandSl4<R>, m![R / 64, R % 8, Kh % 8, Kq / 2]>;
type Rows8Dm<R, Chips> = DmTensor<f8e4m3, Chips, C, LandSl4<R>, m![R / 64, R % 8, Kh % 8, Kq]>;
type Held<R, Chips> = TrfTensor<f8e4m3, Chips, C, Sl, m![R % 8], m![R / 8, Kq]>;
type SumsDm<R, Chips> = DmTensor<f32, Chips, C, Red<R>, m![R / 32, Pr, R % 8, Fh512 % 32]>;
type ActDm<R, Chips> = DmTensor<f8e4m3, Chips, C, Red<R>, m![R / 32, R % 8, Fh512 % 32]>;
type DHeld<R, Chips> =
    TrfTensor<f8e4m3, Chips, C, DSl, m![R % 8], m![R / 8, Fh512 % 64 / 32, Fh512 % 32]>;
type ContribDm<R, Chips> = DmTensor<f8e4m3, Chips, C, DRed<R>, m![R / 32, R % 8, Out % 256]>;
type ScalarRedVrf<R, Chips> = VrfTensor<f32, Chips, C, Red<R>, m![1 # 8]>;

/// Per-layer dynamic dispatch tables for `E8` (`MaxRows = 512`, `0` cross-chip skew).
#[derive(DeviceSend)]
pub struct DispatchPlanE8<
    Layers: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    Chips: M + 'static = Chip,
> {
    pub active_groups: HbmTensor<i32, Chips, m![{ Symbol<FlatLayersE8<Layers>> }]>,
    pub gu_offsets: HbmTensor<i32, Chips, m![Layers, MaxGroups, E8]>,
    pub dn_offsets: HbmTensor<i32, Chips, m![Layers, MaxGroups, E8]>,
    pub gather_offsets: HbmTensor<i32, Chips, m![Layers, MaxGroups, E8, MaxRows]>,
    pub scatter_offsets:
        HbmTensor<i32, Chips, m![Layers, MaxGroups, MaxRows / 64, E8, MaxRows % 64]>,
    pub row_lens: HbmTensor<i32, Chips, m![Layers, MaxGroups, E8]>,
    pub group_quarters: HbmTensor<i32, Chips, m![{ Symbol<FlatGroupE8<Layers, MaxGroups>> }]>,
    pub group_blocks: HbmTensor<i32, Chips, m![{ Symbol<FlatGroupE8<Layers, MaxGroups>> }]>,
}

fn load_gu<E: AxisName, Chips: M + 'static>(
    device: &mut Device,
    gu_layer: &HbmTensor<i8, Chips, m![E, Kh, Q37, B1]>,
    exp_off: &HbmTensor<i32, Chips, m![E8]>,
    dst: &mut CsGu<Chips>,
) {
    gu_layer
        .view()
        .gather::<m![E], m![Kh, Q37, B1]>()
        .by_byte_offsets::<m![E8]>(exp_off)
        .to_dm_view(&mut device.tdma, dst.view_mut());
}

fn load_dn<E: AxisName, Chips: M + 'static>(
    device: &mut Device,
    dn_layer: &HbmTensor<i8, Chips, m![E, Own, Fh512 / 64, Q18, B1]>,
    exp_off: &HbmTensor<i32, Chips, m![E8]>,
    dst: &mut CsDn<Chips>,
) {
    dn_layer
        .view()
        .gather::<m![E], m![Own, Fh512 / 64, Q18, B1]>()
        .by_byte_offsets::<m![E8]>(exp_off)
        .to_dm_view(&mut device.tdma, dst.view_mut());
}

fn load_scales_gu<Chips: M>(device: &mut Device, codes: &CsGu<Chips>) -> ScaleGuTrf<Chips> {
    let v = unsafe {
        codes
            .view()
            .reinterpret::<f8e4m3, m![P2u, S8u, Pr, Fh512, Kq / 16]>()
    }
    .tile::<m![P2u], 1, m![P2u = 1 # 2, S8u, Pr, Fh512, Kq / 16]>(1)
    .tile::<m![S8u], 1, m![P2u = 1 # 2, S8u = 1 # 8, Pr, Fh512, Kq / 16]>(0);
    device
        .sub
        .begin(v)
        .fetch::<m![Pr, Fh512 / 8], m![Fh512 % 8, Kq / 16]>()
        .collect::<m![Pr, Fh512 / 8], m![Fh512 % 8, Kq / 16]>()
        .to_trf()
}

fn restore_gu<Chips: M>(
    device: &mut Device,
    codes: &CsGu<Chips>,
    scales: &ScaleGuTrf<Chips>,
    w: &mut GateUpF8<Chips>,
) {
    let c = unsafe {
        codes
            .view()
            .reinterpret::<f4e2m1, m![P2u, Pr, Fh512, Kq]>()
            .tile::<m![P2u], 1, m![P2u = 1 # 2, Pr, Fh512, Kq]>(0)
    };
    device
        .main
        .begin(c)
        .fetch::<m![Pr, Fh512, Kq / 16], m![Kq % 16]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![Pr, Fh512, Kq / 16], m![Kq % 16 # 32]>()
        .contract_outer::<m![Pr, Fh512, Kq / 16], m![Kq % 16 # 32], _, _, _>(scales)
        .contract_packet::<m![Kq % 16]>()
        .contract_time::<m![Pr, Fh512, Kq / 16]>()
        .contract_lane::<m![Pr, Fh512, Kq / 16, Kq % 16 / 8], m![Kq % 8]>(LaneMode::Sequential)
        .cast::<f8e4m3, m![Kq % 8 # 32]>()
        .commit_trim::<m![Kq % 8]>()
        .commit_view(w.view_mut());
}

fn load_scales_dn<Chips: M>(device: &mut Device, codes: &CsDn<Chips>) -> ScaleDnTrf<Chips> {
    let v = unsafe {
        codes
            .view()
            .reinterpret::<f8e4m3, m![P2u, S8u, Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16]>()
    }
    .tile::<m![P2u], 1, m![P2u = 1 # 2, S8u, Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16]>(1)
    .tile::<m![S8u], 1, m![
        P2u = 1 # 2,
        S8u = 1 # 8,
        Out / 2,
        Fh512 % 64 / 32,
        Out % 2,
        Fh512 % 32 / 16
    ]>(0);
    device
        .sub
        .begin(v)
        .fetch::<m![Out / 2 / 4], m![Out / 2 % 4, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16]>()
        .collect::<m![Out / 2 / 4], m![Out / 2 % 4, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16]>()
        .to_trf()
}

fn restore_dn<Chips: M>(
    device: &mut Device,
    codes: &CsDn<Chips>,
    scales: &ScaleDnTrf<Chips>,
    w: &mut DownF8<Chips>,
) {
    let c = unsafe {
        codes
            .view()
            .reinterpret::<f4e2m1, m![P2u, Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32]>()
    }
    .tile::<m![P2u], 1, m![P2u = 1 # 2, Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32]>(0);
    device
        .main
        .begin(c)
        .fetch::<m![Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16], m![Fh512 % 16]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16], m![Fh512 % 16 # 32]>()
        .contract_outer::<
            m![Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16],
            m![Fh512 % 16 # 32],
            _,
            _,
            _,
        >(scales)
        .contract_packet::<m![Fh512 % 16]>()
        .contract_time::<m![Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16]>()
        .contract_lane::<
            m![Out / 2, Fh512 % 64 / 32, Out % 2, Fh512 % 32 / 16, Fh512 % 16 / 8],
            m![Fh512 % 8],
        >(LaneMode::Sequential)
        .cast::<f8e4m3, m![Fh512 % 8 # 32]>()
        .commit_trim::<m![Fh512 % 8]>()
        .commit_view(w.view_mut());
}

fn load_scalar<R: AxisName, Chips: M, const ROW: usize>(
    device: &mut Device,
    codes: &CsGu<Chips>,
) -> ScalarRedVrf<R, Chips> {
    let v: DmTensorView<'_, f32, Chips, C, Red<R>, m![P2u, Y1024, 1 # 8]> = unsafe {
        codes
            .view()
            .reinterpret::<f32, m![P2u, Y1024, L8]>()
            .reshape()
    };
    let v = v
        .tile::<m![P2u], 1, m![P2u = 1 # 2, Y1024, 1 # 8]>(1)
        .tile::<m![Y1024], 1, m![P2u = 1 # 2, Y1024 = 1 # 1024, 1 # 8]>(ROW);
    device
        .sub
        .begin(v)
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf()
}

fn land_x4<G: AxisName, R: AxisName, Chips: M + 'static>(
    device: &mut Device,
    x4: &ActRows4<G, Chips>,
    offsets: &HbmTensor<i32, Chips, m![E8, R]>,
    lens: &HbmTensor<i32, Chips, m![E8]>,
    rows4: &mut Rows4Dm<R, Chips>,
) {
    x4.view()
        .gather::<m![G], m![Kh / 8, Kh % 8, Kq / 2]>()
        .by_byte_offsets::<m![E8, R]>(offsets)
        .prefix::<m![R], _>(lens, 0)
        .to_dm_view(&mut device.tdma, rows4.view_mut());
}

fn decode_x4<R: AxisName, Chips: M>(
    device: &mut Device,
    rows4: &Rows4Dm<R, Chips>,
    rows8: &mut Rows8Dm<R, Chips>,
    blocks64: usize,
) {
    let f4 = unsafe {
        rows4
            .view()
            .reinterpret::<f4e2m1, m![R / 64, R % 8, Kh % 8, Kq]>()
    };
    device
        .main
        .begin(f4)
        .fetch::<m![R / 64, R % 8, Kh % 8, Kq / 32], m![Kq % 32]>()
        .fetch_table_lookup::<f8e4m3>()
        .collect::<m![R / 64, R % 8, Kh % 8, Kq / 32], m![Kq % 32]>()
        .commit_trim::<m![Kq % 32]>()
        .commit_prefix::<m![R / 64], _, _>(rows8.view_mut(), blocks64);
}

fn hold_x<R: AxisName, Chips: M>(
    device: &mut Device,
    rows8: &Rows8Dm<R, Chips>,
    blocks64: usize,
) -> Held<R, Chips> {
    device
        .sub
        .begin(rows8.view())
        .fetch::<m![R % 8, R / 64, Kh % 8], m![Kq]>()
        .switch::<Sl, m![R % 8, R / 64, R / 8 % 8]>(SwitchConfig::InterTranspose {
            slice1: 8,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![R % 8, R / 64, R / 8 % 8, Kq / 32], m![Kq % 32]>()
        .to_trf_prefix::<m![R / 64], _, _>(blocks64)
}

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
        .fetch::<m![R / 32, Pr, Fh512 / 64, Fh512 % 64 / 32, Fh512 % 32, Kq / 32], m![Kq % 32]>()
        .collect::<m![R / 32, Pr, Fh512 / 64, Fh512 % 64 / 32, Fh512 % 32, Kq / 32], m![Kq % 32]>()
        .contract_outer::<m![
            R / 32,
            Pr,
            Fh512 / 64,
            Fh512 % 64 / 32,
            Fh512 % 32,
            R / 8 % 4
        ], m![Kq], _, _, _>(held)
        .contract_packet::<m![1]>()
        .contract_time::<m![
            R / 32,
            Pr,
            Fh512 / 64,
            Fh512 % 64 / 32,
            Fh512 % 32,
            R / 8 % 4
        ]>()
        .contract_lane::<m![
            R / 32,
            Pr,
            Fh512 / 64,
            Fh512 % 64 / 32,
            Fh512 % 32,
            R / 8 % 4
        ], m![R % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<Red<R>, m![R / 32, Pr, Fh512 % 32]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .transpose::<m![R / 32, Pr, Fh512 % 32 / 2, R % 8], m![Fh512 % 2 # 8]>()
        .commit_trim::<m![Fh512 % 2]>()
        .commit_prefix::<m![R / 32], _, _>(sums.view_mut(), quarters);
}

fn activate<R: AxisName, Chips: M>(
    device: &mut Device,
    sums: &SumsDm<R, Chips>,
    silu: &mut SumsDm<R, Chips>,
    act: &mut ActDm<R, Chips>,
    gate_scale: &ScalarRedVrf<R, Chips>,
    up_scale: &ScalarRedVrf<R, Chips>,
    quarters: usize,
) {
    device
        .main
        .begin(
            sums.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh512 % 32]>(0),
        )
        .fetch::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .collect::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 32, R % 8, Fh512 % 32 / 4], m![Fh512 % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gate_scale)
        .vector_stash()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_widen_concat::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_final()
        .commit_trim::<m![Fh512 % 8]>()
        .commit_prefix::<m![R / 32], _, _>(
            silu.view_mut()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 #{!} 2, R % 8, Fh512 % 32]>(0),
            quarters,
        );
    // Placing `I2` outside `R % 8, Fh512 % 32 / 8` avoids `WriteCache(1)` RAW stalls.
    device
        .main
        .begin_interleaved::<I2, _, _, _, _, _>(
            silu.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh512 % 32]>(0),
            sums.view()
                .tile::<m![Pr], 1, m![R / 32, Pr = 1 # 2, R % 8, Fh512 % 32]>(1),
        )
        .fetch::<m![R / 32, I2, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .collect::<m![R / 32, I2, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<I2, m![R / 32, R % 8, Fh512 % 32 / 8]>()
        .vector_narrow_split::<m![R / 32, R % 8, Fh512 % 32 / 4], m![Fh512 % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), up_scale)
        .vector_widen_concat::<m![R / 32, R % 8, Fh512 % 32 / 8], m![Fh512 % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -448.0f32)
        .vector_clip(ClipBinaryOpF32::Min, 448.0f32)
        .vector_final()
        .cast::<f8e4m3, m![Fh512 % 8 # 32]>()
        .commit_trim::<m![Fh512 % 8]>()
        .commit_prefix::<m![R / 32], _, _>(act.view_mut(), quarters);
}

fn down_hold<R: AxisName, Chips: M>(
    device: &mut Device,
    act: &ActDm<R, Chips>,
    quarters: usize,
) -> DHeld<R, Chips> {
    device
        .sub
        .begin(act.view())
        .fetch::<m![R % 8, R / 32], m![Fh512 % 32]>()
        .switch::<DSl, m![R % 8, R / 32, R / 8 % 4, Fh512 % 64 / 32]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 8,
        })
        .collect::<m![R % 8, R / 32, R / 8 % 4, Fh512 % 64 / 32], m![Fh512 % 32]>()
        .to_trf_prefix::<m![R / 32], _, _>(quarters)
}

fn down_fp8<R: AxisName, Chips: M>(
    device: &mut Device,
    w: &DownF8<Chips>,
    dheld: &DHeld<R, Chips>,
    dst: &mut ContribDm<R, Chips>,
    quarters: usize,
) {
    device
        .main
        .begin(w.view())
        .fetch::<m![R / 32, Out / 256, Out % 256 / 2, Fh512 % 64 / 32, Out % 2], m![Fh512 % 32]>()
        .collect::<m![R / 32, Out / 256, Out % 256 / 2, Fh512 % 64 / 32, Out % 2], m![Fh512 % 32]>()
        .contract_outer::<
            m![R / 32, Out / 256, Out % 256 / 2, Fh512 % 64 / 32, R / 8 % 4],
            m![Out % 2, Fh512 % 32],
            _,
            _,
            _,
        >(dheld)
        .contract_packet::<m![Out % 2]>()
        .contract_time::<m![R / 32, Out / 256, Out % 256 / 2, R / 8 % 4]>()
        .contract_lane::<
            m![R / 32, Out / 256, Out % 256 / 2, R / 8 % 4, Out % 2],
            m![R % 8],
        >(LaneMode::Interleaved)
        .vector_init()
        .vector_inter_slice_reduce::<DRed<R>, m![R / 32, Out % 256]>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Max, -448.0f32)
        .vector_clip(ClipBinaryOpF32::Min, 448.0f32)
        .vector_final()
        .cast::<f8e4m3, m![R % 8 # 32]>()
        .transpose::<m![R / 32, Out % 256 / 8, R % 8], m![Out % 8 # 32]>()
        .commit_trim::<m![Out % 8]>()
        .commit_prefix::<m![R / 32], _, _>(dst.view_mut(), quarters);
}

fn scatter_fp8<R: AxisName, S: AxisName, Chips: M + 'static>(
    device: &mut Device,
    out: &ContribDm<R, Chips>,
    slots: &mut SlotTableFp8<S, Chips>,
    scatter_grp: &HbmTensor<i32, Chips, m![R / 64, E8, R % 64]>,
    blocks64: usize,
) {
    let out_b: DmTensorView<
        '_,
        f8e4m3,
        Chips,
        C,
        DRed<R>,
        m![R / 64, R % 64 / 32, R % 8, Out % 256],
    > = unsafe { out.view().reshape() };
    // Single-shot power-of-2 prefix scatter replaces the per-64-row loop so each group emits one ClusterSync.
    if blocks64 <= 1 {
        let off_1: HbmTensor<i32, Chips, m![E8, R % 64]> = unsafe {
            scatter_grp
                .view()
                .tile::<m![R / 64], 1, m![R / 64 = 1 # (R / 64), E8, R % 64]>(0)
                .alias()
        };
        let dm_1 = out_b.tile::<m![R / 64], 1, m![
            R / 64 = 1 # (R / 64),
            R % 64 / 32,
            R % 8,
            Out % 256
        ]>(0);
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![E8, R % 64]>(off_1.view())
            .from_dm_view(&mut device.tdma, dm_1);
    } else if blocks64 <= 2 {
        let off_2: HbmTensor<i32, Chips, m![Sb2, E8, R % 64]> = unsafe {
            scatter_grp
                .view()
                .reshape::<Chips, m![R / 128, Sb2, E8, R % 64]>()
                .tile::<m![R / 128], 1, m![R / 128 = 1 # (R / 128), Sb2, E8, R % 64]>(0)
                .alias()
        };
        let dm_2: DmTensorView<
            '_,
            f8e4m3,
            Chips,
            C,
            DRed<R>,
            m![R / 128 = 1 # (R / 128), Sb2, R % 64 / 32, R % 8, Out % 256],
        > = unsafe {
            out_b
                .reshape::<Chips, C, DRed<R>, m![R / 128, Sb2, R % 64 / 32, R % 8, Out % 256]>()
                .tile::<m![R / 128], 1, m![
                    R / 128 = 1 # (R / 128),
                    Sb2,
                    R % 64 / 32,
                    R % 8,
                    Out % 256
                ]>(0)
        };
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![Sb2, E8, R % 64]>(off_2.view())
            .from_dm_view(&mut device.tdma, dm_2);
    } else if blocks64 <= 4 {
        let off_4: HbmTensor<i32, Chips, m![Sb4, E8, R % 64]> = unsafe {
            scatter_grp
                .view()
                .reshape::<Chips, m![R / 256, Sb4, E8, R % 64]>()
                .tile::<m![R / 256], 1, m![R / 256 = 1 # (R / 256), Sb4, E8, R % 64]>(0)
                .alias()
        };
        let dm_4: DmTensorView<
            '_,
            f8e4m3,
            Chips,
            C,
            DRed<R>,
            m![R / 256 = 1 # (R / 256), Sb4, R % 64 / 32, R % 8, Out % 256],
        > = unsafe {
            out_b
                .reshape::<Chips, C, DRed<R>, m![R / 256, Sb4, R % 64 / 32, R % 8, Out % 256]>()
                .tile::<m![R / 256], 1, m![
                    R / 256 = 1 # (R / 256),
                    Sb4,
                    R % 64 / 32,
                    R % 8,
                    Out % 256
                ]>(0)
        };
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![Sb4, E8, R % 64]>(off_4.view())
            .from_dm_view(&mut device.tdma, dm_4);
    } else {
        slots
            .view_mut()
            .scatter::<m![S], m![Own, Out]>()
            .by_byte_offsets::<m![R / 64, E8, R % 64]>(scatter_grp.view())
            .from_dm_view(&mut device.tdma, out_b);
    }
}

/// Runs layer `layer` of `TP4 E8` (`64` experts/chip, `Inter_local = 512`) into FP8 `slots`.
#[allow(clippy::too_many_arguments)]
pub fn run_cluster_e8_layer<
    Layers: AxisName,
    Experts: AxisName,
    MaxGroups: AxisName,
    MaxRows: AxisName,
    GlobalRows: AxisName,
    Slots: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    gu_layers: &LayeredGuE8<Layers, Experts, Chips>,
    dn_layers: &LayeredDnE8<Layers, Experts, Chips>,
    layer: usize,
    x4: &ActRows4<GlobalRows, Chips>,
    plan: &DispatchPlanE8<Layers, MaxGroups, MaxRows, Chips>,
    slots: &mut SlotTableFp8<Slots, Chips>,
) {
    const {
        assert!(Experts::SIZE >= E8::SIZE && Experts::SIZE.is_multiple_of(E8::SIZE));
        assert!(MaxRows::SIZE == 512);
    }
    let active_t: HbmTensor<i32, Chips, m![E8]> = unsafe {
        plan.active_groups
            .view()
            .reshape::<Chips, m![Layers, E8]>()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, E8]>(layer)
            .alias()
    };
    let n_groups = active_t.extent::<m![MaxGroups]>();
    if n_groups == 0 {
        return;
    }

    let gu_layer: HbmTensor<i8, Chips, m![Experts, Kh, Q37, B1]> = unsafe {
        gu_layers
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, Experts, Kh, Q37, B1]>(layer)
            .alias()
    };
    let dn_layer: HbmTensor<i8, Chips, m![Experts, Own, Fh512 / 64, Q18, B1]> = unsafe {
        dn_layers
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, Experts, Own, Fh512 / 64, Q18, B1]>(
                layer,
            )
            .alias()
    };

    let get_gu_off = |g: usize| -> HbmTensor<i32, Chips, m![E8]> {
        unsafe {
            plan.gu_offsets
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8]>(layer)
                .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8]>(g)
                .alias()
        }
    };
    let get_dn_off = |g: usize| -> HbmTensor<i32, Chips, m![E8]> {
        unsafe {
            plan.dn_offsets
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8]>(layer)
                .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8]>(g)
                .alias()
        }
    };
    let get_gather = |g: usize| -> HbmTensor<i32, Chips, m![E8, MaxRows]> {
        unsafe {
            plan.gather_offsets
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8, MaxRows]>(layer)
                .tile::<
                    m![MaxGroups],
                    1,
                    m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8, MaxRows],
                >(g)
                .alias()
        }
    };
    let get_scatter = |g: usize| -> HbmTensor<i32, Chips, m![MaxRows / 64, E8, MaxRows % 64]> {
        unsafe {
            plan.scatter_offsets
                .view()
                .tile::<
                    m![Layers],
                    1,
                    m![Layers = 1 # Layers, MaxGroups, MaxRows / 64, E8, MaxRows % 64],
                >(layer)
                .tile::<
                    m![MaxGroups],
                    1,
                    m![
                        Layers = 1 # Layers,
                        MaxGroups = 1 # MaxGroups,
                        MaxRows / 64,
                        E8,
                        MaxRows % 64
                    ],
                >(g)
                .alias()
        }
    };
    let get_lens = |g: usize| -> HbmTensor<i32, Chips, m![E8]> {
        unsafe {
            plan.row_lens
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, MaxGroups, E8]>(layer)
                .tile::<m![MaxGroups], 1, m![Layers = 1 # Layers, MaxGroups = 1 # MaxGroups, E8]>(g)
                .alias()
        }
    };
    let get_q = |g: usize| -> usize {
        let flat_idx = layer * MaxGroups::SIZE + g;
        let t: HbmTensor<i32, Chips, m![E8]> = unsafe {
            plan.group_quarters
                .view()
                .reshape::<Chips, m![{ Symbol<LayerGroups<Layers, MaxGroups>> }, E8]>()
                .tile::<m![{ Symbol<LayerGroups<Layers, MaxGroups>> }], 1, m![
                    { Symbol<LayerGroups<Layers, MaxGroups>> } = 1
                        # ({ Symbol<LayerGroups<Layers, MaxGroups>> }),
                    E8
                ]>(flat_idx)
                .alias()
        };
        t.extent::<m![MaxRows / 32]>()
    };
    let get_b = |g: usize| -> usize {
        let flat_idx = layer * MaxGroups::SIZE + g;
        let t: HbmTensor<i32, Chips, m![E8]> = unsafe {
            plan.group_blocks
                .view()
                .reshape::<Chips, m![{ Symbol<LayerGroups<Layers, MaxGroups>> }, E8]>()
                .tile::<m![{ Symbol<LayerGroups<Layers, MaxGroups>> }], 1, m![
                    { Symbol<LayerGroups<Layers, MaxGroups>> } = 1
                        # ({ Symbol<LayerGroups<Layers, MaxGroups>> }),
                    E8
                ]>(flat_idx)
                .alias()
        };
        t.extent::<m![MaxRows / 64]>()
    };

    let mut gu_a: CsGu<Chips> = DmTensor::new();
    let mut gu_b: CsGu<Chips> = DmTensor::new();
    let mut rows_a: Rows4Dm<MaxRows, Chips> = DmTensor::new();
    let mut rows_b: Rows4Dm<MaxRows, Chips> = DmTensor::new();
    let mut r8_a: Rows8Dm<MaxRows, Chips> = DmTensor::new();
    let mut r8_b: Rows8Dm<MaxRows, Chips> = DmTensor::new();
    let mut out_a: ContribDm<MaxRows, Chips> = DmTensor::new();
    let mut out_b: ContribDm<MaxRows, Chips> = DmTensor::new();

    load_gu::<Experts, Chips>(device, &gu_layer, &get_gu_off(0), &mut gu_a);
    land_x4::<GlobalRows, MaxRows, Chips>(device, x4, &get_gather(0), &get_lens(0), &mut rows_a);
    let b0_init = get_b(0);
    decode_x4::<MaxRows, Chips>(device, &rows_a, &mut r8_a, b0_init);

    let run_group = |dev: &mut Device,
                     g: usize,
                     has_prev: bool,
                     has_next: bool,
                     gu_cur: &CsGu<Chips>,
                     gu_next: &mut CsGu<Chips>,
                     r8_cur: &Rows8Dm<MaxRows, Chips>,
                     rows_next: &mut Rows4Dm<MaxRows, Chips>,
                     r8_next: &mut Rows8Dm<MaxRows, Chips>,
                     out_prev: &ContribDm<MaxRows, Chips>,
                     out_cur: &mut ContribDm<MaxRows, Chips>,
                     slots: &mut SlotTableFp8<Slots, Chips>| {
        let quarters = get_q(g);
        let blocks64 = get_b(g);

        let mut cur_dn: CsDn<Chips> = DmTensor::new();
        load_dn::<Experts, Chips>(dev, &dn_layer, &get_dn_off(g), &mut cur_dn);

        let mut w_gu: GateUpF8<Chips> = DmTensor::new();
        let held = {
            let sc_gu = load_scales_gu::<Chips>(dev, gu_cur);
            restore_gu::<Chips>(dev, gu_cur, &sc_gu, &mut w_gu);
            drop(sc_gu);
            hold_x::<MaxRows, Chips>(dev, r8_cur, blocks64)
        };

        if has_prev {
            let pb = get_b(g - 1);
            scatter_fp8::<MaxRows, Slots, Chips>(dev, out_prev, slots, &get_scatter(g - 1), pb);
        }

        let mut sums: SumsDm<MaxRows, Chips> = DmTensor::new();
        gateup::<MaxRows, Chips>(dev, &w_gu, &held, &mut sums, quarters);
        let g_scale = load_scalar::<MaxRows, Chips, 128>(dev, gu_cur);
        let ua_scale = load_scalar::<MaxRows, Chips, 129>(dev, gu_cur);
        drop(held);
        drop(w_gu);

        if has_next {
            land_x4::<GlobalRows, MaxRows, Chips>(
                dev,
                x4,
                &get_gather(g + 1),
                &get_lens(g + 1),
                rows_next,
            );
            load_gu::<Experts, Chips>(dev, &gu_layer, &get_gu_off(g + 1), gu_next);
        }

        let mut act: ActDm<MaxRows, Chips> = DmTensor::new();
        {
            let mut silu: SumsDm<MaxRows, Chips> = DmTensor::new();
            activate::<MaxRows, Chips>(
                dev, &sums, &mut silu, &mut act, &g_scale, &ua_scale, quarters,
            );
        }
        drop(sums);

        let mut w_dn: DownF8<Chips> = DmTensor::new();
        let dheld = {
            let sc_dn = load_scales_dn::<Chips>(dev, &cur_dn);
            restore_dn::<Chips>(dev, &cur_dn, &sc_dn, &mut w_dn);
            let dh = down_hold::<MaxRows, Chips>(dev, &act, quarters);
            if has_next {
                let nb = get_b(g + 1);
                decode_x4::<MaxRows, Chips>(dev, rows_next, r8_next, nb);
            }
            drop(sc_dn);
            dh
        };
        drop(cur_dn);

        down_fp8::<MaxRows, Chips>(dev, &w_dn, &dheld, out_cur, quarters);
        drop(dheld);
        drop(act);
        drop(w_dn);
    };

    let pairs = n_groups / 2;
    for p in 0..pairs {
        let g0 = p * 2;
        let g1 = g0 + 1;
        run_group(
            device,
            g0,
            g0 > 0,
            true,
            &gu_a,
            &mut gu_b,
            &r8_a,
            &mut rows_b,
            &mut r8_b,
            &out_b,
            &mut out_a,
            slots,
        );
        run_group(
            device,
            g1,
            true,
            g1 + 1 < n_groups,
            &gu_b,
            &mut gu_a,
            &r8_b,
            &mut rows_a,
            &mut r8_a,
            &out_a,
            &mut out_b,
            slots,
        );
    }
    if n_groups % 2 == 1 {
        let last = n_groups - 1;
        run_group(
            device,
            last,
            last > 0,
            false,
            &gu_a,
            &mut gu_b,
            &r8_a,
            &mut rows_b,
            &mut r8_b,
            &out_b,
            &mut out_a,
            slots,
        );
        let lb = get_b(last);
        scatter_fp8::<MaxRows, Slots, Chips>(device, &out_a, slots, &get_scatter(last), lb);
    } else {
        let last = n_groups - 1;
        let lb = get_b(last);
        scatter_fp8::<MaxRows, Slots, Chips>(device, &out_b, slots, &get_scatter(last), lb);
    }
}
