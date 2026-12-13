//! Shared NVFP4 restore, gather, gate-up, activation, and down kernels for [`ClusterE8`].

use furiosa_opt_std::prelude::*;

use super::{
    ActDm, ActRows8E8, B1, C, CsDn, CsGu, DHeld, DRed, DSl, DownF8, E8, Fh512, GateUpF8, Held, Kh,
    Kq, L8, Out, Own, P2u, Pr, Q18, Q37, Red, Rows8Dm, S8u, ScalarDRedVrf, ScalarPairRedVrf,
    ScaleDnTrf, ScaleGuTrf, Sl, SumsDm, Y1024,
};

pub(super) fn load_gu<E: AxisName, Chips: M + 'static>(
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

pub(super) fn load_dn<E: AxisName, Chips: M + 'static>(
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

pub(super) fn load_scales_gu<Chips: M>(
    device: &mut Device,
    codes: &CsGu<Chips>,
) -> ScaleGuTrf<Chips> {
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

pub(super) fn restore_gu<Chips: M>(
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

pub(super) fn load_scales_dn<Chips: M>(
    device: &mut Device,
    codes: &CsDn<Chips>,
) -> ScaleDnTrf<Chips> {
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

pub(super) fn restore_dn<Chips: M>(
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

pub(super) fn load_scalar_pair<R: AxisName, Chips: M>(
    device: &mut Device,
    codes: &CsGu<Chips>,
) -> ScalarPairRedVrf<R, Chips> {
    let v: DmTensorView<'_, f32, Chips, C, Red<R>, m![P2u, Y1024 / 2, Pr, 1 # 8]> = unsafe {
        codes
            .view()
            .reinterpret::<f32, m![P2u, Y1024 / 2, Pr, L8]>()
            .reshape()
    };
    let v = v
        .tile::<m![P2u], 1, m![P2u = 1 # 2, Y1024 / 2, Pr, 1 # 8]>(1)
        .tile::<m![Y1024 / 2], 1, m![P2u = 1 # 2, Y1024 / 2 = 1 # 512, Pr, 1 # 8]>(64);
    device
        .sub
        .begin(v)
        .fetch::<m![Pr], m![1 # 8]>()
        .collect::<m![Pr], m![1 # 8]>()
        .to_vrf()
}

pub(super) fn load_scalar_dred<R: AxisName, Chips: M, const ROW: usize>(
    device: &mut Device,
    codes: &CsGu<Chips>,
) -> ScalarDRedVrf<R, Chips> {
    let v: DmTensorView<'_, f32, Chips, C, DRed<R>, m![P2u, Y1024, 1 # 8]> = unsafe {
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

pub(super) fn land_x8<G: AxisName, R: AxisName, Chips: M + 'static>(
    device: &mut Device,
    x8: &ActRows8E8<G, Chips>,
    offsets: &HbmTensor<i32, Chips, m![E8, R]>,
    lens: &HbmTensor<i32, Chips, m![E8]>,
    rows8: &mut Rows8Dm<R, Chips>,
) {
    x8.view()
        .gather::<m![G], m![Kh / 8, Kh % 8, Kq]>()
        .by_byte_offsets::<m![E8, R]>(offsets)
        .prefix::<m![R], _>(lens, 0)
        .to_dm_view(&mut device.tdma, rows8.view_mut());
}

pub(super) fn hold_x<R: AxisName, Chips: M>(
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

pub(super) fn gateup<R: AxisName, Chips: M>(
    device: &mut Device,
    w: &GateUpF8<Chips>,
    held: &Held<R, Chips>,
    gu_scale: &ScalarPairRedVrf<R, Chips>,
    clamp_limit: f32,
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
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![R / 32, Pr, Fh512 % 32, R % 8 / 4], m![R % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gu_scale)
        .vector_widen_concat::<m![R / 32, Pr, Fh512 % 32], m![R % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -clamp_limit)
        .vector_clip(ClipBinaryOpF32::Min, clamp_limit)
        .vector_final()
        .transpose::<m![R / 32, Pr, Fh512 % 32 / 2, R % 8], m![Fh512 % 2 # 8]>()
        .commit_trim::<m![Fh512 % 2]>()
        .commit_prefix::<m![R / 32], _, _>(sums.view_mut(), quarters);
}

pub(super) fn down_hold<R: AxisName, Chips: M>(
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
