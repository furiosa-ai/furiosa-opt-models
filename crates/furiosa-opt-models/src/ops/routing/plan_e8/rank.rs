//! Pairwise rank and lone-slice vector operations for `order_groups`.

use furiosa_opt_std::prelude::BitReq::{Ignore, One};
use furiosa_opt_std::prelude::*;

use super::{Chips4, Lone, LoneOp, OneCl, OneSl, PlanRival, Rivals};

pub(super) fn lone_vrf<E: AxisName>(
    device: &mut Device,
    v: &Lone<Chips4, m![E]>,
) -> LoneOp<Chips4, m![E]> {
    device
        .sub
        .begin(v.view())
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .to_vrf()
}

pub(super) fn lone_fxp<E: AxisName>(
    device: &mut Device,
    v: &Lone<Chips4, m![E]>,
    op: FxpBinaryOp,
    imm: i32,
) -> Lone<Chips4, m![E]> {
    device
        .main
        .begin(v.view())
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(op, imm)
        .vector_final()
        .commit_trim::<m![E % 8]>()
        .commit()
}

pub(super) fn lone_keyed<E: AxisName>(
    device: &mut Device,
    v: &Lone<Chips4, m![E]>,
    iota: &LoneOp<Chips4, m![E]>,
) -> Lone<Chips4, m![E]> {
    device
        .main
        .begin(v.view())
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::LeftShift, 8)
        .vector_logic(LogicBinaryOpI32::BitOr, iota)
        .vector_final()
        .commit_trim::<m![E % 8]>()
        .commit()
}

pub(super) fn lone_reduce<E: AxisName>(
    device: &mut Device,
    v: &Lone<Chips4, m![E]>,
    op: IntraSliceReduceOpI32,
) -> Lone<Chips4, m![1 # 8]> {
    device
        .main
        .begin(v.view())
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![E / 4], m![E % 4]>()
        .vector_intra_slice_reduce::<E, m![1], m![1 # 4]>(op)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

pub(super) fn compact_lane0<X: AxisName>(
    device: &mut Device,
    padded: HbmTensorView<'_, i32, Chips4, m![X % 2, X / 2, 1 # 8]>,
) -> Lone<Chips4, m![X]> {
    let lone: Lone<Chips4, m![X % 2, X / 2, 1 # 8]> = padded.to_dm(&mut device.tdma);
    let out: Lone<Chips4, m![X / 2, X % 2]> = device
        .main
        .begin(lone.view())
        .fetch::<m![X / 2, X % 2], m![1 # 8]>()
        .collect::<m![X / 2, X % 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .transpose::<m![X / 2], m![X % 2 # 8]>()
        .commit_trim::<m![X % 2]>()
        .commit();
    unsafe { out.reshape() }
}

pub(super) fn ahead_rank<E: AxisName>(
    device: &mut Device,
    keys: &Lone<Chips4, m![E]>,
    weight: Option<&Lone<Chips4, m![E]>>,
) -> Lone<Chips4, m![E]> {
    let set = TagGuard::matches([One, Ignore, Ignore, Ignore]);
    let cmp = TagMode::Comparison([Cmp::Less(0), Cmp::False, Cmp::False, Cmp::False]);
    if const { E::SIZE <= 64 } {
        let rivals: VrfTensor<i32, Chips4, OneCl, OneSl, m![{ Rivals<E> }]> = device
            .sub
            .begin(unsafe {
                keys.view()
                    .reshape::<Chips4, OneCl, OneSl, m![{ Rivals<E> }]>()
            })
            .fetch::<m![{ Rivals<E> } / 8], m![{ Rivals<E> } % 8]>()
            .collect::<m![{ Rivals<E> } / 8], m![{ Rivals<E> } % 8]>()
            .to_vrf();
        let pairs: Lone<Chips4, m![E / 8, { Rivals<E> }, E % 8]> = device
            .main
            .begin(keys.view())
            .fetch::<m![E / 8, { Rivals<E> }], m![E % 8]>()
            .collect::<m![E / 8, { Rivals<E> }], m![E % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &rivals)
            .vector_final()
            .commit_trim::<m![E % 8]>()
            .commit();
        drop(rivals);
        let chain = device
            .main
            .begin(pairs.view())
            .fetch::<m![E / 8, { Rivals<E> }], m![E % 8]>()
            .collect::<m![E / 8, { Rivals<E> }], m![E % 8]>()
            .vector_init()
            .vector_intra_slice_tag(cmp)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0);
        if let Some(w) = weight {
            let wv: VrfTensor<i32, Chips4, OneCl, OneSl, m![{ Rivals<E> }]> = device
                .sub
                .begin(unsafe {
                    w.view()
                        .reshape::<Chips4, OneCl, OneSl, m![{ Rivals<E> }]>()
                })
                .fetch::<m![{ Rivals<E> } / 8], m![{ Rivals<E> } % 8]>()
                .collect::<m![{ Rivals<E> } / 8], m![{ Rivals<E> } % 8]>()
                .to_vrf();
            chain
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(set, &wv))
                .vector_narrow_split::<m![E / 8, { Rivals<E> }, E % 8 / 4], m![E % 4]>()
                .vector_intra_slice_reduce::<PlanRival<E>, m![E / 8, E % 8 / 4], m![E % 4]>(
                    IntraSliceReduceOpI32::AddSat,
                )
                .vector_widen_concat::<m![E / 8], m![E % 8]>()
                .vector_final()
                .commit_trim::<m![E % 8]>()
                .commit()
        } else {
            chain
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(set, 1))
                .vector_narrow_split::<m![E / 8, { Rivals<E> }, E % 8 / 4], m![E % 4]>()
                .vector_intra_slice_reduce::<PlanRival<E>, m![E / 8, E % 8 / 4], m![E % 4]>(
                    IntraSliceReduceOpI32::AddSat,
                )
                .vector_widen_concat::<m![E / 8], m![E % 8]>()
                .vector_final()
                .commit_trim::<m![E % 8]>()
                .commit()
        }
    } else {
        let kh: HbmTensor<i32, Chips4, m![E]> = keys.to_hbm(&mut device.tdma);
        let chunk: DmTensor<i32, Chips4, OneCl, m![E / 8 # 256], m![E % 8]> =
            kh.to_dm(&mut device.tdma);
        let r_dm: DmTensor<i32, Chips4, OneCl, m![E / 8 # 256], m![{ Rivals<E> }]> =
            unsafe { kh.view().reshape::<Chips4, m![{ Rivals<E> }]>() }.to_dm(&mut device.tdma);
        let rivals: VrfTensor<i32, Chips4, OneCl, m![E / 8 # 256], m![{ Rivals<E> }]> = device
            .sub
            .begin(r_dm.view())
            .fetch::<m![{ Rivals<E> } / 8], m![{ Rivals<E> } % 8]>()
            .collect::<m![{ Rivals<E> } / 8], m![{ Rivals<E> } % 8]>()
            .to_vrf();
        drop(r_dm);
        let pairs: DmTensor<i32, Chips4, OneCl, m![E / 8 # 256], m![{ Rivals<E> }, E % 8]> = device
            .main
            .begin(chunk.view())
            .fetch::<m![{ Rivals<E> }], m![E % 8]>()
            .collect::<m![{ Rivals<E> }], m![E % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &rivals)
            .vector_final()
            .commit_trim::<m![E % 8]>()
            .commit();
        drop(rivals);
        drop(chunk);
        let out_s: DmTensor<i32, Chips4, OneCl, m![E / 8 # 256], m![E % 8]> = if let Some(w) =
            weight
        {
            let wh: HbmTensor<i32, Chips4, m![E]> = w.to_hbm(&mut device.tdma);
            let w_dm: DmTensor<i32, Chips4, OneCl, m![E / 8 # 256], m![{ Rivals<E> }]> =
                unsafe { wh.view().reshape::<Chips4, m![{ Rivals<E> }]>() }.to_dm(&mut device.tdma);
            let wv: VrfTensor<i32, Chips4, OneCl, m![E / 8 # 256], m![{ Rivals<E> }]> = device
                .sub
                .begin(w_dm.view())
                .fetch::<m![{ Rivals<E> } / 8], m![{ Rivals<E> } % 8]>()
                .collect::<m![{ Rivals<E> } / 8], m![{ Rivals<E> } % 8]>()
                .to_vrf();
            drop(w_dm);
            device
                .main
                .begin(pairs.view())
                .fetch::<m![{ Rivals<E> }], m![E % 8]>()
                .collect::<m![{ Rivals<E> }], m![E % 8]>()
                .vector_init()
                .vector_intra_slice_tag(cmp)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(set, &wv))
                .vector_narrow_split::<m![{ Rivals<E> }, E % 8 / 4], m![E % 4]>()
                .vector_intra_slice_reduce::<PlanRival<E>, m![E % 8 / 4], m![E % 4]>(
                    IntraSliceReduceOpI32::AddSat,
                )
                .vector_widen_concat::<m![1], m![E % 8]>()
                .vector_final()
                .commit_trim::<m![E % 8]>()
                .commit()
        } else {
            device
                .main
                .begin(pairs.view())
                .fetch::<m![{ Rivals<E> }], m![E % 8]>()
                .collect::<m![{ Rivals<E> }], m![E % 8]>()
                .vector_init()
                .vector_intra_slice_tag(cmp)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(set, 1))
                .vector_narrow_split::<m![{ Rivals<E> }, E % 8 / 4], m![E % 4]>()
                .vector_intra_slice_reduce::<PlanRival<E>, m![E % 8 / 4], m![E % 4]>(
                    IntraSliceReduceOpI32::AddSat,
                )
                .vector_widen_concat::<m![1], m![E % 8]>()
                .vector_final()
                .commit_trim::<m![E % 8]>()
                .commit()
        };
        drop(pairs);
        let oh: HbmTensor<i32, Chips4, m![E]> = out_s.to_hbm(&mut device.tdma);
        oh.to_dm(&mut device.tdma)
    }
}
