//! Group top-2 / top-G masking for `sqrt(softplus(x))` group-score routing.

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const NOT_MATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);
const NEGATIVE: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const ZERO: TagGuard = TagGuard::matches([Ignore, One, Ignore, Ignore]);

#[derive(Clone, Copy, Debug)]
pub(super) struct GroupWidth<Experts, Groups>(core::marker::PhantomData<(Experts, Groups)>);

impl<Experts: AxisName, Groups: AxisName> AxisName for GroupWidth<Experts, Groups> {
    const NAME: Ident = Ident::new("GroupWidth");
    const SIZE: usize = Experts::SIZE / Groups::SIZE;
}

pub(super) type Gw<E, G> = Symbol<GroupWidth<E, G>>;

pub(super) fn to_keys<E: AxisName, Chips: M, Cl: M, Sl: M>(
    device: &mut Device,
    biased: &DmTensor<f32, Chips, Cl, Sl, m![E]>,
) -> DmTensor<i32, Chips, Cl, Sl, m![E]> {
    device
        .main
        .begin(biased.view())
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0),
            Cmp::Equal(0.0),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO, 0))
        .vector_final()
        .commit_trim::<m![E % 8]>()
        .commit()
}

pub(super) fn mask_groups<
    Experts: AxisName,
    Groups: AxisName,
    TopGroups: AxisName,
    Chips: M,
    DCl: M,
    DSl: M,
>(
    device: &mut Device,
    biased: &DmTensor<f32, Chips, DCl, DSl, m![Experts]>,
    ranks_dm: &DmTensor<i32, Chips, DCl, DSl, m![Experts]>,
    eligible: DmTensor<i32, Chips, DCl, DSl, m![Experts]>,
) -> DmTensor<i32, Chips, DCl, DSl, m![Experts]> {
    let g_keys: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> =
        unsafe { eligible.reshape() };
    let g_ranks_dm: DmTensorView<'_, i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> =
        unsafe { ranks_dm.view().reshape() };
    let g_ranks_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> = device
        .sub
        .begin(g_ranks_dm.clone())
        .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .to_vrf();
    let g_biased_vrf: VrfTensor<f32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> = device
        .sub
        .begin(unsafe {
            biased
                .view()
                .reshape::<Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]>()
        })
        .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .to_vrf();

    let mut g_elig = g_keys;
    let mut g_sum: DmTensor<f32, Chips, DCl, DSl, m![Groups, 1 # 8]> = DmTensor::new();
    for top2 in 0..2usize {
        let bk: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
            .main
            .begin(g_elig.view())
            .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
            .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Groups, { Gw<Experts, Groups> } / 4], m![{ Gw<Experts, Groups> } % 4]>()
            .vector_intra_slice_reduce::<GroupWidth<Experts, Groups>, m![Groups], m![1 # 4]>(
                IntraSliceReduceOpI32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let bk_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
            .sub
            .begin(bk.view())
            .fetch::<m![Groups], m![1 # 8]>()
            .collect::<m![Groups], m![1 # 8]>()
            .to_vrf();
        drop(bk);
        let kd: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> = device
            .main
            .begin(g_elig.view())
            .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
            .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &bk_vrf)
            .vector_final()
            .commit_trim::<m![{ Gw<Experts, Groups> } % 8]>()
            .commit();
        drop(bk_vrf);
        let br: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
            .main
            .begin(kd.view())
            .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
            .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(NOT_MATCHED, i32::MIN).rf(MATCHED, &g_ranks_vrf),
            )
            .vector_narrow_split::<m![Groups, { Gw<Experts, Groups> } / 4], m![{ Gw<Experts, Groups> } % 4]>()
            .vector_intra_slice_reduce::<GroupWidth<Experts, Groups>, m![Groups], m![1 # 4]>(
                IntraSliceReduceOpI32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        drop(kd);
        let br_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
            .sub
            .begin(br.view())
            .fetch::<m![Groups], m![1 # 8]>()
            .collect::<m![Groups], m![1 # 8]>()
            .to_vrf();
        drop(br);
        let rd: DmTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> = device
            .main
            .begin(g_ranks_dm.clone())
            .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
            .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &br_vrf)
            .vector_final()
            .commit_trim::<m![{ Gw<Experts, Groups> } % 8]>()
            .commit();
        drop(br_vrf);
        let val: DmTensor<f32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
            .main
            .begin(rd.view())
            .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
            .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_reinterpret::<f32>()
            .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
            .vector_logic(LogicBinaryOpF32::BitOr, Branched::rf(MATCHED, &g_biased_vrf))
            .vector_narrow_split::<m![Groups, { Gw<Experts, Groups> } / 4], m![{ Gw<Experts, Groups> } % 4]>()
            .vector_intra_slice_reduce::<GroupWidth<Experts, Groups>, m![Groups], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        if top2 == 0 {
            g_sum = val;
            let prev_vrf: VrfTensor<i32, Chips, DCl, DSl, m![Groups, { Gw<Experts, Groups> }]> =
                device
                    .sub
                    .begin(g_elig.view())
                    .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                    .to_vrf();
            g_elig = device
                .main
                .begin(rd.view())
                .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(MATCHED, i32::MIN).rf(NOT_MATCHED, &prev_vrf),
                )
                .vector_final()
                .commit_trim::<m![{ Gw<Experts, Groups> } % 8]>()
                .commit();
            drop(prev_vrf);
        } else {
            let v2: VrfTensor<f32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
                .sub
                .begin(val.view())
                .fetch::<m![Groups], m![1 # 8]>()
                .collect::<m![Groups], m![1 # 8]>()
                .to_vrf();
            g_sum = device
                .main
                .begin(g_sum.view())
                .fetch::<m![Groups], m![1 # 8]>()
                .collect::<m![Groups], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &v2)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(v2);
        }
        drop(rd);
    }
    drop(g_ranks_vrf);
    drop(g_biased_vrf);
    drop(g_elig);

    let gs_keys: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
        .main
        .begin(g_sum.view())
        .fetch::<m![Groups], m![1 # 8]>()
        .collect::<m![Groups], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0.0),
            Cmp::Equal(0.0),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitXor, Branched::imm(NEGATIVE, i32::MAX))
        .vector_logic(LogicBinaryOpI32::BitAnd, Branched::imm(ZERO, 0))
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(g_sum);

    let g_id_dm: DmTensor<i32, Chips, DCl, DSl, m![Groups, 1 # 8]> = device
        .main
        .begin(g_ranks_dm)
        .fetch::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .collect::<m![Groups, { Gw<Experts, Groups> } / 8], m![{ Gw<Experts, Groups> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Groups, { Gw<Experts, Groups> } / 4], m![{ Gw<Experts, Groups> } % 4]>()
        .vector_intra_slice_reduce::<GroupWidth<Experts, Groups>, m![Groups], m![1 # 4]>(
            IntraSliceReduceOpI32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    super::group_mask::pick_top_groups::<Experts, Groups, TopGroups, Chips, DCl, DSl>(
        device, gs_keys, g_id_dm, biased,
    )
}
