//! In-DM `128`-block FP8 output quantizer for [`BlockLinear::forward_grouped_fp8`](super::BlockLinear::forward_grouped_fp8).

use furiosa_opt_std::prelude::*;

use super::block_linear::{BlockScales, Row128};
use crate::ops::pointwise::cast::Finite;

const INV_FP8_MAX: f32 = 1.0 / f8e4m3::LARGEST;
const SCALE_FLOOR: f32 = f32::from_bits((127 - 22) << 23);
const MAG_MASK: f32 = f32::from_bits(0x7fff_ffff);

pub(super) type GrpOutSl<O> = m![
    O / 256,
    Row128 % 64 / 8,
    O % 256 / 128,
    Row128 / 64,
    Row128 % 8 / 4
];
pub(super) type GrpPartSl<I, O> = m![I / 1024, O / 128, Row128 % 64 / 8];
pub(super) type GrpPermSl<I, O> = m![O / 256, Row128 % 64 / 8, O % 256 / 128, I / 1024];

/// Permutes `y_part` (`4` K-groups), reduces across `In / 1024`, and quantizes `128`-blocks to FP8.
#[allow(clippy::too_many_arguments)]
pub(super) fn reduce_grouped_out<
    In: AxisName,
    Out: AxisName,
    MaxRows: AxisName,
    Groups: AxisName,
    TotalOut: AxisName,
    Chips: M,
>(
    d: &mut Device,
    wave: usize,
    gp: usize,
    y_part: DmTensor<
        f32,
        Chips,
        m![Groups % 2],
        GrpPartSl<In, Out>,
        m![Row128 / 64, Row128 % 8, Out % 128],
    >,
    qo: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, TotalOut]>,
    so: &mut BlockScales<MaxRows, TotalOut, Chips>,
) {
    let mut y_perm: DmTensor<
        f32,
        Chips,
        m![Groups % 2],
        GrpPermSl<In, Out>,
        m![Row128 / 64, Row128 % 8, Out % 128],
    > = DmTensor::new();
    y_part.view().to_dm_view(&mut d.tdma, y_perm.view_mut());
    drop(y_part);
    let y_sum: DmTensor<f32, Chips, m![Groups % 2], GrpOutSl<Out>, m![Row128 % 4, Out % 128]> = d
        .main
        .begin(y_perm.view())
        .fetch::<m![Row128 / 64, Row128 % 8 / 4, Row128 % 4, Out % 128 / 8], m![Out % 8]>()
        .collect::<m![Row128 / 64, Row128 % 8 / 4, Row128 % 4, Out % 128 / 8], m![Out % 8]>()
        .vector_init()
        .vector_inter_slice_reduce::<GrpOutSl<Out>, m![Row128 % 4, Out % 128 / 8]>(
            InterSliceReduceOpF32::Add,
        )
        .vector_final()
        .commit_trim::<m![Out % 8]>()
        .commit();
    drop(y_perm);
    quantize_grouped_out::<Out, MaxRows, Groups, TotalOut, Chips>(d, wave, gp, y_sum, qo, so);
}

/// Quantizes `y_sum` (`Out % 128` per slice) into `256-B` burst `(q_out, s_out)` in DM.
#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_grouped_out<
    Out: AxisName,
    MaxRows: AxisName,
    Groups: AxisName,
    TotalOut: AxisName,
    Chips: M,
>(
    d: &mut Device,
    wave: usize,
    gp: usize,
    y_sum: DmTensor<f32, Chips, m![Groups % 2], GrpOutSl<Out>, m![Row128 % 4, Out % 128]>,
    qo: &mut HbmTensor<f8e4m3, Chips, m![MaxRows, TotalOut]>,
    so: &mut BlockScales<MaxRows, TotalOut, Chips>,
) {
    type GrpCl<G> = m![G % 2];
    type QPackSl<O> = m![
        O / 256,
        Row128 % 64 / 8,
        Row128 % 4 / 2,
        Row128 / 64,
        Row128 % 8 / 4
    ];
    type ScS1<O> = m![O / 256, Row128 % 64 / 8, O % 256 / 128, Row128 / 64, 1 # 2];
    type ScBurst<O> = m![O / 256, 1 # 8, O % 256 / 128, Row128 / 64, 1 # 2];

    let sc_row: DmTensor<f32, Chips, GrpCl<Groups>, GrpOutSl<Out>, m![Row128 % 4, 1 # 8]> = d
        .main
        .begin(y_sum.view())
        .fetch::<m![Row128 % 4, Out % 128 / 8], m![Out % 8]>()
        .collect::<m![Row128 % 4, Out % 128 / 8], m![Out % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAG_MASK)
        .vector_narrow_split::<m![Row128 % 4, Out % 128 / 4], m![Out % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), INV_FP8_MAX)
        .vector_intra_slice_reduce::<Out, m![Row128 % 4], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, SCALE_FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();

    let sc_flat: DmTensor<f32, Chips, GrpCl<Groups>, GrpOutSl<Out>, m![Row128 % 4]> = d
        .main
        .begin(sc_row.view())
        .fetch::<m![Row128 % 4], m![1 # 8]>()
        .collect::<m![Row128 % 4], m![1 # 8]>()
        .transpose::<m![Row128 % 4 / 2], m![Row128 % 2 # 8]>()
        .commit_trim::<m![Row128 % 2]>()
        .commit();
    let sc_s1: DmTensor<f32, Chips, GrpCl<Groups>, ScS1<Out>, m![Row128 % 8]> = d
        .sub
        .begin(sc_flat.view())
        .fetch::<m![1], m![Row128 % 4 # 8]>()
        .switch::<ScS1<Out>, m![Row128 % 8 / 4]>(SwitchConfig::Broadcast1 {
            slice1: 2,
            slice0: 1,
        })
        .collect::<m![Row128 % 8 / 4], m![Row128 % 4 # 8]>()
        .commit_trim::<m![Row128 % 4]>()
        .commit();
    drop(sc_flat);
    let sc_burst: DmTensor<f32, Chips, GrpCl<Groups>, ScBurst<Out>, m![Row128 % 64]> = d
        .sub
        .begin(sc_s1.view())
        .fetch::<m![1], m![Row128 % 8]>()
        .switch::<ScBurst<Out>, m![Row128 % 64 / 8]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 8,
        })
        .collect::<m![Row128 % 64 / 8], m![Row128 % 8]>()
        .commit_trim::<m![Row128 % 8]>()
        .commit();
    drop(sc_s1);
    let s_dst = unsafe {
        so.view_mut().reshape::<Chips, m![
            MaxRows / 128,
            Row128 / 64,
            Groups / 2,
            Groups % 2,
            Out / 128,
            Row128 % 64
        ]>()
    }
    .tile::<m![MaxRows / 128], 1, m![
        MaxRows / 128 = 1 #{!} (MaxRows / 128),
        Row128 / 64,
        Groups / 2,
        Groups % 2,
        Out / 128,
        Row128 % 64
    ]>(wave)
    .tile::<m![Groups / 2], 1, m![
        MaxRows / 128 = 1 #{!} (MaxRows / 128),
        Row128 / 64,
        Groups / 2 = 1 #{!} (Groups / 2),
        Groups % 2,
        Out / 128,
        Row128 % 64
    ]>(gp);
    sc_burst.view().to_hbm_view(&mut d.tdma, s_dst);
    drop(sc_burst);

    let inv_sc: DmTensor<f32, Chips, GrpCl<Groups>, GrpOutSl<Out>, m![Row128 % 4, 1 # 8]> = d
        .main
        .begin(sc_row.view())
        .fetch::<m![Row128 % 4], m![1 # 8]>()
        .collect::<m![Row128 % 4], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(sc_row);
    let inv_vrf: VrfTensor<f32, Chips, GrpCl<Groups>, GrpOutSl<Out>, m![Row128 % 4, 1 # 8]> = d
        .sub
        .begin(inv_sc.view())
        .fetch::<m![Row128 % 4], m![1 # 8]>()
        .collect::<m![Row128 % 4], m![1 # 8]>()
        .to_vrf();
    drop(inv_sc);

    let q_dm: DmTensor<f8e4m3, Chips, GrpCl<Groups>, GrpOutSl<Out>, m![Row128 % 4, Out % 128]> = d
        .main
        .begin(y_sum.view())
        .fetch::<m![Row128 % 4, Out % 128 / 8], m![Out % 8]>()
        .collect::<m![Row128 % 4, Out % 128 / 8], m![Out % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Row128 % 4, Out % 128 / 4], m![Out % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_vrf)
        .vector_widen_concat::<m![Row128 % 4, Out % 128 / 8], m![Out % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
        .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
        .vector_final()
        .cast::<f8e4m3, m![Out % 8 # 32]>()
        .commit_trim::<m![Out % 8]>()
        .commit();
    drop(y_sum);
    drop(inv_vrf);

    let q_burst: DmTensor<f8e4m3, Chips, GrpCl<Groups>, QPackSl<Out>, m![Row128 % 2, Out % 256]> =
        d.sub
            .begin(q_dm.view())
            .fetch::<m![Row128 % 2, Row128 % 4 / 2, Out % 128 / 64], m![Out % 64]>()
            .switch::<QPackSl<Out>, m![Row128 % 2, Out % 128 / 64, Out % 256 / 128]>(
                SwitchConfig::InterTranspose {
                    slice1: 2,
                    slice0: 4,
                    time0: 2,
                },
            )
            .collect::<m![Row128 % 2, Out % 128 / 64, Out % 256 / 128, Out % 64 / 32], m![
                Out % 32
            ]>()
            .commit_trim::<m![Out % 32]>()
            .commit();
    drop(q_dm);
    let q_dst = unsafe {
        qo.view_mut()
            .reshape::<Chips, m![MaxRows / 128, Row128, Groups / 2, Groups % 2, Out]>()
    }
    .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Groups / 2, Groups % 2, Out]>(wave)
    .tile::<m![Groups / 2], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Groups / 2 = 1 #{!} (Groups / 2), Groups % 2, Out]>(gp);
    q_burst.view().to_hbm_view(&mut d.tdma, q_dst);
}
