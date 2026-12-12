//! Burst-aligned (`256-B`) dynamic `128`-block FP8 quantizer ([`BlockQuant`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::batched::{Bf16Rows, Fp8Rows};
use super::block_linear::{BlkRow, BlockScales, Cl};
use crate::load::Load;
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

const INV_FP8_MAX: f32 = 1.0 / f8e4m3::LARGEST;
const SCALE_FLOOR: f32 = f32::from_bits((127 - 22) << 23);
const MAG_MASK: f32 = f32::from_bits(0x7fff_ffff);

/// Unpadded `BlkRow % 64 / 8` + `Width / 128` innermost for VRU inter-slice reduction (`RmsQuant`).
pub(super) type QSl<W> = m![1 # (32 / (W / 128)), BlkRow % 64 / 8, W / 128];
/// Low-ring slice layout for [`BlockQuant`]: `Broadcast1(8, 2)` scales + `ring = 2` code packing.
pub(super) type BSl<W> = m![1 # (32 / (W / 128)), W / 256, BlkRow % 64 / 8, W % 256 / 128];
type QBurstSl<W> = m![1 # (32 / (W / 128)), BlkRow % 64 / 8, W / 256, BlkRow % 8 / 4];
type BBurstSl<W> = m![1 # (32 / (W / 128)), W / 256, BlkRow % 64 / 8, BlkRow % 8 / 4];
type ScBurstSl<W> = m![1 # (32 / (W / 128)), 1 # 8, W / 128];
type BScBurstSl<W> = m![1 # (32 / (W / 128)), W / 256, 1 # 8, W % 256 / 128];

fn store_scales<Width: AxisName, Chips: M, SDst: M>(
    device: &mut Device,
    sc_row: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, 1 # 8]>,
    s_dst: HbmTensorViewMut<'_, f32, Chips, SDst>,
) -> VrfTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, 1 # 8]> {
    let sc_flat: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8]> = device
        .main
        .begin(sc_row.view())
        .fetch::<m![BlkRow % 8], m![1 # 8]>()
        .collect::<m![BlkRow % 8], m![1 # 8]>()
        .transpose::<m![BlkRow % 8 / 2], m![BlkRow % 2 # 8]>()
        .commit_trim::<m![BlkRow % 2]>()
        .commit();
    let sc_burst: DmTensor<f32, Chips, Cl, ScBurstSl<Width>, m![BlkRow % 64]> = device
        .sub
        .begin(sc_flat.view())
        .fetch::<m![1], m![BlkRow % 8]>()
        .switch::<ScBurstSl<Width>, m![BlkRow % 64 / 8]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: const { Width::SIZE / 128 },
        })
        .collect::<m![BlkRow % 64 / 8], m![BlkRow % 8]>()
        .commit_trim::<m![BlkRow % 8]>()
        .commit();
    drop(sc_flat);
    sc_burst.view().to_hbm_view(&mut device.tdma, s_dst);
    drop(sc_burst);
    let sc_vrf: VrfTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, 1 # 8]> = device
        .sub
        .begin(sc_row.view())
        .fetch::<m![BlkRow % 8], m![1 # 8]>()
        .collect::<m![BlkRow % 8], m![1 # 8]>()
        .to_vrf();
    drop(sc_row);
    sc_vrf
}

fn store_codes<Width: AxisName, Chips: M, QDst: M>(
    device: &mut Device,
    q_dm: DmTensor<f8e4m3, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]>,
    q_dst: HbmTensorViewMut<'_, f8e4m3, Chips, QDst>,
) {
    let q_burst: DmTensor<f8e4m3, Chips, Cl, QBurstSl<Width>, m![BlkRow % 4, Width % 256]> = device
        .sub
        .begin(q_dm.view())
        .fetch::<m![BlkRow % 4, BlkRow % 8 / 4, Width % 128 / 64], m![Width % 64]>()
        .switch::<QBurstSl<Width>, m![BlkRow % 4, Width % 128 / 64, Width % 256 / 128]>(
            SwitchConfig::InterTranspose {
                slice1: 2,
                slice0: 1,
                time0: 2,
            },
        )
        .collect::<m![
            BlkRow % 4,
            Width % 128 / 64,
            Width % 256 / 128,
            Width % 64 / 32
        ], m![Width % 32]>()
        .commit_trim::<m![Width % 32]>()
        .commit();
    drop(q_dm);
    q_burst.view().to_hbm_view(&mut device.tdma, q_dst);
}

/// Quantizes `x_f32` (`QSl<W>`) into `256-B` burst `Fp8Rows` and `256-B` burst `BlockScales`.
pub(super) fn quantize_burst<Width: AxisName, Chips: M, QDst: M, SDst: M>(
    device: &mut Device,
    x_f32: &DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]>,
    q_dst: HbmTensorViewMut<'_, f8e4m3, Chips, QDst>,
    s_dst: HbmTensorViewMut<'_, f32, Chips, SDst>,
) {
    let sc_row: DmTensor<f32, Chips, Cl, QSl<Width>, m![BlkRow % 8, 1 # 8]> = device
        .main
        .begin(x_f32.view())
        .fetch::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
        .collect::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAG_MASK)
        .vector_narrow_split::<m![BlkRow % 8, Width % 128 / 4], m![Width % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), INV_FP8_MAX)
        .vector_intra_slice_reduce::<Width, m![BlkRow % 8], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, SCALE_FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let sc_vrf = store_scales::<Width, Chips, _>(device, sc_row, s_dst);
    let q_dm: DmTensor<f8e4m3, Chips, Cl, QSl<Width>, m![BlkRow % 8, Width % 128]> = device
        .main
        .begin(x_f32.view())
        .fetch::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
        .collect::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![BlkRow % 8, Width % 128 / 4], m![Width % 4]>()
        .vector_fp_div(&sc_vrf)
        .vector_widen_concat::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
        .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
        .vector_final()
        .cast::<f8e4m3, m![Width % 8 # 32]>()
        .commit_trim::<m![Width % 8]>()
        .commit();
    drop(sc_vrf);
    store_codes::<Width, Chips, _>(device, q_dm, q_dst);
}

pub(super) fn quantize_bf16<Width: AxisName, Chips: M, QDst: M, SDst: M>(
    device: &mut Device,
    x_bf16: &DmTensor<bf16, Chips, Cl, BSl<Width>, m![BlkRow % 8, Width % 128]>,
    q_dst: HbmTensorViewMut<'_, f8e4m3, Chips, QDst>,
    s_dst: HbmTensorViewMut<'_, f32, Chips, SDst>,
) {
    let sc_row: DmTensor<f32, Chips, Cl, BSl<Width>, m![BlkRow % 8, 1 # 8]> = device
        .main
        .begin(x_bf16.view())
        .fetch::<m![BlkRow % 8, Width % 128 / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAG_MASK)
        .vector_narrow_split::<m![BlkRow % 8, Width % 128 / 4], m![Width % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), INV_FP8_MAX)
        .vector_intra_slice_reduce::<Width, m![BlkRow % 8], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, SCALE_FLOOR)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let sc_flat: DmTensor<f32, Chips, Cl, BSl<Width>, m![BlkRow % 8]> = device
        .main
        .begin(sc_row.view())
        .fetch::<m![BlkRow % 8], m![1 # 8]>()
        .collect::<m![BlkRow % 8], m![1 # 8]>()
        .transpose::<m![BlkRow % 8 / 2], m![BlkRow % 2 # 8]>()
        .commit_trim::<m![BlkRow % 2]>()
        .commit();
    let sc_burst: DmTensor<f32, Chips, Cl, BScBurstSl<Width>, m![BlkRow % 64]> = device
        .sub
        .begin(sc_flat.view())
        .fetch::<m![1], m![BlkRow % 8]>()
        .switch::<BScBurstSl<Width>, m![BlkRow % 64 / 8]>(SwitchConfig::Broadcast1 {
            slice1: 8,
            slice0: 2,
        })
        .collect::<m![BlkRow % 64 / 8], m![BlkRow % 8]>()
        .commit_trim::<m![BlkRow % 8]>()
        .commit();
    drop(sc_flat);
    sc_burst.view().to_hbm_view(&mut device.tdma, s_dst);
    drop(sc_burst);
    let sc_vrf: VrfTensor<f32, Chips, Cl, BSl<Width>, m![BlkRow % 8, 1 # 8]> = device
        .sub
        .begin(sc_row.view())
        .fetch::<m![BlkRow % 8], m![1 # 8]>()
        .collect::<m![BlkRow % 8], m![1 # 8]>()
        .to_vrf();
    drop(sc_row);
    let q_dm: DmTensor<f8e4m3, Chips, Cl, BSl<Width>, m![BlkRow % 8, Width % 128]> = device
        .main
        .begin(x_bf16.view())
        .fetch::<m![BlkRow % 8, Width % 128 / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![BlkRow % 8, Width % 128 / 4], m![Width % 4]>()
        .vector_fp_div(&sc_vrf)
        .vector_widen_concat::<m![BlkRow % 8, Width % 128 / 8], m![Width % 8]>()
        .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
        .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
        .vector_final()
        .cast::<f8e4m3, m![Width % 8 # 32]>()
        .commit_trim::<m![Width % 8]>()
        .commit();
    drop(sc_vrf);
    let q_burst: DmTensor<f8e4m3, Chips, Cl, BBurstSl<Width>, m![BlkRow % 4, Width % 256]> = device
        .sub
        .begin(q_dm.view())
        .fetch::<m![BlkRow % 4, BlkRow % 8 / 4, Width % 128 / 64], m![Width % 64]>()
        .switch::<BBurstSl<Width>, m![BlkRow % 4, Width % 128 / 64, Width % 256 / 128]>(
            SwitchConfig::InterTranspose {
                slice1: 2,
                slice0: 1,
                time0: 2,
            },
        )
        .collect::<m![
            BlkRow % 4,
            Width % 128 / 64,
            Width % 256 / 128,
            Width % 64 / 32
        ], m![Width % 32]>()
        .commit_trim::<m![Width % 32]>()
        .commit();
    drop(q_dm);
    q_burst.view().to_hbm_view(&mut device.tdma, q_dst);
}

/// Dynamic 128-block FP8 quantizer emitting `256-B` burst codes & `256-B` burst scales.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct BlockQuant<MaxRows: AxisName, Width: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (MaxRows, Width, Chips)>,
);

impl<MaxRows: AxisName, Width: AxisName, Chips: M> BlockQuant<MaxRows, Width, Chips> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Quantizes `x` (`Width` multiple of `256`, `<= 4096`) into `(q_out, s_out)`.
    pub fn forward(
        &self,
        device: &mut Device,
        x: &Bf16Rows<MaxRows, Width, Chips>,
        live: &Value<Chips>,
        q_out: &mut Fp8Rows<MaxRows, Width, Chips>,
        s_out: &mut BlockScales<MaxRows, Width, Chips>,
    ) {
        const {
            assert!(
                Width::SIZE >= 512 && Width::SIZE <= 32 * 128 && Width::SIZE.is_multiple_of(256)
            );
            assert!(MaxRows::SIZE >= BlkRow::SIZE && MaxRows::SIZE.is_multiple_of(BlkRow::SIZE));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + BlkRow::SIZE - 1) / BlkRow::SIZE;
        if waves == 0 {
            return;
        }
        type XTile<W, C> = DmTensor<bf16, C, Cl, BSl<W>, m![BlkRow % 8, W % 128]>;
        let x_w = unsafe {
            x.view()
                .reshape::<Chips, m![MaxRows / 128, BlkRow, Width]>()
        };
        let (mut x_a, mut x_b) = (XTile::<Width, Chips>::new(), XTile::<Width, Chips>::new());
        let load_x = |dev: &mut Device, w: usize, dst: &mut XTile<Width, Chips>| {
            x_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), BlkRow, Width]>(w)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_q = |dev: &mut Device,
                     w: usize,
                     src: &XTile<Width, Chips>,
                     qo: &mut Fp8Rows<MaxRows, Width, Chips>,
                     so: &mut BlockScales<MaxRows, Width, Chips>| {
            let q_dst = unsafe {
                qo.view_mut()
                    .reshape::<Chips, m![MaxRows / 128, BlkRow, Width]>()
            }
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), BlkRow, Width]>(w);
            let s_dst = so.view_mut().tile::<m![MaxRows / 128], 1, m![
                MaxRows / 128 = 1 #{!} (MaxRows / 128),
                BlkRow / 64,
                Width / 128,
                BlkRow % 64
            ]>(w);
            quantize_bf16::<Width, Chips, _, _>(dev, src, q_dst, s_dst);
        };
        load_x(device, 0, &mut x_a);
        for pair in 0..(waves / 2) {
            let (w0, w1) = (pair * 2, pair * 2 + 1);
            load_x(device, w1, &mut x_b);
            run_q(device, w0, &x_a, q_out, s_out);
            if w1 + 1 < waves {
                load_x(device, w1 + 1, &mut x_a);
            }
            run_q(device, w1, &x_b, q_out, s_out);
        }
        if waves % 2 == 1 {
            run_q(device, waves - 1, &x_a, q_out, s_out);
        }
    }
}
