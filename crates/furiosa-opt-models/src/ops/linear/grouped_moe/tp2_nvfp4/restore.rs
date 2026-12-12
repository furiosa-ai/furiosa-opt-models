//! Weight gather, activation landing/hold, block scale load, and single-pass NVFP4 restore.

use furiosa_opt_std::prelude::*;

use super::{
    AllW, B1, B2048, C, Cs8, E4, Fw, Held, K16, Kh, Kq, P3w, P4w, PairActFp8, Q55, RowsDm, S8w,
    ScaleAll, ShiftDm, ShiftVrf, Sl8,
};

pub(super) fn load_cs<E: AxisName, Chips: M + 'static>(
    device: &mut Device,
    layer_tbl: &HbmTensor<i8, Chips, m![E, Fw / 32 % 2, Kh, Q55, B1]>,
    exp_off: &HbmTensor<i32, Chips, m![E4]>,
    dst: &mut Cs8<Chips>,
) {
    layer_tbl
        .view()
        .gather::<m![E], m![Fw / 32 % 2, Kh, Q55, B1]>()
        .by_byte_offsets::<m![E4]>(exp_off)
        .to_dm_view(&mut device.tdma, dst.view_mut());
}

pub(super) fn land_x<G: AxisName, R: AxisName, Chips: M + 'static>(
    device: &mut Device,
    x: &PairActFp8<G, Chips>,
    offsets: &HbmTensor<i32, Chips, m![E4, R]>,
    lens: &HbmTensor<i32, Chips, m![E4]>,
    rows: &mut RowsDm<R, Chips>,
) {
    // SAFETY: `2` broadcasts gathered activation rows across both feature-half slices (`Fw / 32 % 2`).
    let dest = unsafe {
        rows.view_mut()
            .reshape::<Chips, C, m![E4 % 2, 2, Kh / 4, R / 8 % 4], m![R % 8, R / 32, Kh % 4, Kq]>()
    };
    x.view()
        .gather::<m![G], m![Kh, Kq]>()
        .by_byte_offsets::<m![E4, R]>(offsets)
        .prefix::<m![R], _>(lens, 0)
        .to_dm_view(&mut device.tdma, dest);
}

pub(super) fn hold_x<R: AxisName, Chips: M>(
    device: &mut Device,
    rows: &RowsDm<R, Chips>,
    quarters: usize,
) -> Held<R, Chips> {
    device
        .sub
        .begin(rows.view())
        .fetch::<m![R % 8, R / 32, Kh % 4], m![Kq]>()
        .switch::<Sl8, m![R % 8, R / 32, R / 8 % 4]>(SwitchConfig::InterTranspose {
            slice1: 4,
            slice0: 1,
            time0: 1,
        })
        .collect::<m![R % 8, R / 32, R / 8 % 4, Kq / 32], m![Kq % 32]>()
        .to_trf_prefix::<m![R / 32], _, _>(quarters)
}

pub(super) fn scales_all<Chips: M>(device: &mut Device, codes: &Cs8<Chips>) -> ScaleAll<Chips> {
    let view = unsafe { codes.view().reinterpret::<f8e4m3, m![P4w, S8w, B2048]>() }
        .tile::<m![P4w], 1, m![P4w = 1 # 4, S8w, B2048]>(3)
        .tile::<m![S8w], 3, m![P4w = 1 # 4, S8w = 3 # 8, B2048]>(0);
    let view: DmTensorView<'_, f8e4m3, Chips, C, Sl8, m![P4w = 1 # 4, P3w # 8, B2048]> =
        unsafe { view.reshape() };
    device
        .sub
        .begin(view)
        .fetch::<m![P3w, B2048 / 32], m![B2048 % 32]>()
        .collect::<m![P3w, B2048 / 32], m![B2048 % 32]>()
        .to_trf()
}

pub(super) fn make_shift_dm<Chips: M>(device: &mut Device, codes0: &Cs8<Chips>) -> ShiftDm<Chips> {
    let src_all = unsafe { codes0.view().reinterpret::<i32, m![P3w # 2048, K16 % 8]>() };
    let src2 = src_all
        .clone()
        .tile::<m![P3w # 2048], 2, m![P3w = 2 # 2048, K16 % 8]>(0);
    let src1 = src_all.tile::<m![P3w # 2048], 1, m![P3w = 1 # 2048, K16 % 8]>(2);
    // Allocate persistent `out` before transient `dm` to avoid SRAM page fragmentation.
    let mut out: ShiftDm<Chips> = DmTensor::new();
    let mut dm: ShiftDm<Chips> = DmTensor::new();
    let d01 = dm
        .view_mut()
        .tile::<m![P3w], 2, m![P3w = 2 #{!} 3, K16 % 8]>(0);
    device
        .main
        .begin(src2)
        .fetch::<m![P3w = 2], m![K16 % 8]>()
        .collect::<m![P3w = 2], m![K16 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_final()
        .commit_trim::<m![K16 % 8]>()
        .commit_view(d01);
    let d2 = dm
        .view_mut()
        .tile::<m![P3w], 1, m![P3w = 1 #{!} 3, K16 % 8]>(2);
    device
        .main
        .begin(src1)
        .fetch::<m![P3w = 1], m![K16 % 8]>()
        .collect::<m![P3w = 1], m![K16 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, 3i32 << 23)
        .vector_final()
        .commit_trim::<m![K16 % 8]>()
        .commit_view(d2);
    device
        .main
        .begin(dm.view())
        .fetch::<m![P3w], m![K16 % 8]>()
        .collect::<m![P3w], m![K16 % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![K16 % 8]>()
        .commit_view(out.view_mut());
    drop(dm);
    out
}

pub(super) fn restore_all<Chips: M, const SHIFT_DOWN: bool>(
    device: &mut Device,
    codes: &Cs8<Chips>,
    scale: &ScaleAll<Chips>,
    shift_dm: Option<&ShiftDm<Chips>>,
    w: &mut AllW<Chips>,
) {
    let view = unsafe { codes.view().reinterpret::<f4e2m1, m![P4w, B2048, K16]>() }
        .tile::<m![P4w], 3, m![P4w = 3 # 4, B2048, K16]>(0);
    let c: DmTensorView<'_, f4e2m1, Chips, C, Sl8, m![P3w # 4, B2048, K16]> =
        unsafe { view.reshape() };
    if const { SHIFT_DOWN } {
        use BitReq::{Ignore, One, Zero};
        let shift_v: ShiftVrf<Chips> = device
            .sub
            .begin(shift_dm.expect("SHIFT_DOWN requires ShiftDm").view())
            .fetch::<m![P3w], m![K16 % 8]>()
            .collect::<m![P3w], m![K16 % 8]>()
            .to_vrf();
        let tiny = TagGuard::matches([One, Ignore, Ignore, Ignore]);
        let norm = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
        device
            .main
            .begin(c)
            .fetch::<m![P3w, B2048], m![K16]>()
            .fetch_table_lookup::<f8e4m3>()
            .collect::<m![P3w, B2048], m![K16 # 32]>()
            .contract_outer::<m![P3w, B2048], m![K16 # 32], _, _, _>(scale)
            .contract_packet::<m![K16]>()
            .contract_time::<m![P3w, B2048]>()
            .contract_lane::<m![P3w, B2048, K16 / 8], m![K16 % 8]>(LaneMode::Sequential)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::LessUnsigned(const { f32::from_bits(4u32 << 23) }),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_reinterpret::<i32>()
            .vector_logic(
                LogicBinaryOpI32::BitAnd,
                Branched::imm(tiny, i32::MIN).imm(norm, -1i32),
            )
            .vector_fxp(
                FxpBinaryOp::SubFxp,
                Branched::imm(tiny, 0i32).rf(norm, &shift_v),
            )
            .vector_reinterpret::<f32>()
            .vector_final()
            .cast::<f8e4m3, m![K16 % 8 # 32]>()
            .commit_trim::<m![K16 % 8]>()
            .commit_view(w.view_mut());
    } else {
        device
            .main
            .begin(c)
            .fetch::<m![P3w, B2048], m![K16]>()
            .fetch_table_lookup::<f8e4m3>()
            .collect::<m![P3w, B2048], m![K16 # 32]>()
            .contract_outer::<m![P3w, B2048], m![K16 # 32], _, _, _>(scale)
            .contract_packet::<m![K16]>()
            .contract_time::<m![P3w, B2048]>()
            .contract_lane::<m![P3w, B2048, K16 / 8], m![K16 % 8]>(LaneMode::Sequential)
            .cast::<f8e4m3, m![K16 % 8 # 32]>()
            .commit_trim::<m![K16 % 8]>()
            .commit_view(w.view_mut());
    }
}
