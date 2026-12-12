//! 512-slice double-buffered weighted slot combine into FP8.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Cl, CombBlk, Sl};
use crate::load::Load;
use crate::ops::collective::ChipMap;
use crate::tensor::{memory::residency::Residency, scalar::Value};

/// 512-slice weighted slot combine (`128`-row blocks, `1,024-B` FP8 bursts).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct FastEpSlotCombine<
    SlotRows: AxisName,
    SlotsPerRow: AxisName,
    Hidden: AxisName,
    Chips: M = ChipMap<4>,
>(PhantomData<fn() -> (SlotRows, SlotsPerRow, Hidden, Chips)>);

impl<SlotRows: AxisName, SlotsPerRow: AxisName, Hidden: AxisName, Chips: M>
    FastEpSlotCombine<SlotRows, SlotsPerRow, Hidden, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    pub fn combine_fp8<OutRows: AxisName>(
        &self,
        device: &mut Device,
        slots: &HbmTensor<bf16, Chips, m![SlotRows, SlotsPerRow, Hidden]>,
        weights: &HbmTensor<f32, Chips, m![SlotRows, 16]>,
        live_global: &Value<Chips>,
        inv_scale: f32,
        out_fp8: &mut HbmTensor<f8e4m3, Chips, m![OutRows, Hidden]>,
    ) {
        const {
            assert!(SlotRows::SIZE >= OutRows::SIZE);
            assert!(OutRows::SIZE >= CombBlk::SIZE && OutRows::SIZE.is_multiple_of(CombBlk::SIZE));
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
            assert!(SlotsPerRow::SIZE > 0 && SlotsPerRow::SIZE <= 16);
        }
        let n_rows = live_global.extent::<m![SlotRows]>();
        let blocks = (n_rows + CombBlk::SIZE - 1) / CombBlk::SIZE;
        if blocks == 0 {
            return;
        }
        let s_pad: HbmTensor<bf16, Chips, m![OutRows # SlotRows, SlotsPerRow, Hidden]> =
            unsafe { slots.view().alias() };
        let s_act: HbmTensor<bf16, Chips, m![OutRows, SlotsPerRow, Hidden]> =
            unsafe { s_pad.view().alias() };
        let s_blk = unsafe {
            s_act
                .view()
                .reshape::<Chips, m![OutRows / 128, CombBlk, SlotsPerRow, Hidden]>()
        };
        let w_pad: HbmTensor<f32, Chips, m![OutRows # SlotRows, 16]> =
            unsafe { weights.view().alias() };
        let w_act: HbmTensor<f32, Chips, m![OutRows, 16]> = unsafe { w_pad.view().alias() };
        let w_blk = unsafe {
            w_act
                .view()
                .reshape::<Chips, m![OutRows / 128, CombBlk, 16]>()
        };

        let mut x_cur: DmTensor<
            bf16,
            Chips,
            Cl,
            Sl<Hidden>,
            m![SlotsPerRow, Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let mut w_cur: DmTensor<f32, Chips, Cl, Sl<Hidden>, m![16]> = DmTensor::new();
        s_blk
            .clone()
            .tile::<m![OutRows / 128], 1, m![OutRows / 128 = 1 # (OutRows / 128), CombBlk, SlotsPerRow, Hidden]>(0)
            .to_dm_view(&mut device.tdma, x_cur.view_mut());
        w_blk
            .clone()
            .tile::<m![OutRows / 128], 1, m![OutRows / 128 = 1 # (OutRows / 128), CombBlk, 16]>(0)
            .to_dm_view(&mut device.tdma, w_cur.view_mut());

        let mut prev_y: DmTensor<f8e4m3, Chips, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
            DmTensor::new();
        for blk in 0..blocks {
            let mut x_next: DmTensor<
                bf16,
                Chips,
                Cl,
                Sl<Hidden>,
                m![SlotsPerRow, Hidden % (Hidden / 4)],
            > = DmTensor::new();
            let mut w_next: DmTensor<f32, Chips, Cl, Sl<Hidden>, m![16]> = DmTensor::new();
            if blk + 1 < blocks {
                s_blk
                    .clone()
                    .tile::<m![OutRows / 128], 1, m![OutRows / 128 = 1 # (OutRows / 128), CombBlk, SlotsPerRow, Hidden]>(blk + 1)
                    .to_dm_view(&mut device.tdma, x_next.view_mut());
                w_blk
                    .clone()
                    .tile::<m![OutRows / 128], 1, m![OutRows / 128 = 1 # (OutRows / 128), CombBlk, 16]>(blk + 1)
                    .to_dm_view(&mut device.tdma, w_next.view_mut());
            }

            let w_vrf: VrfTensor<f32, Chips, Cl, Sl<Hidden>, m![SlotsPerRow, 1 # 8]> = device
                .sub
                .begin(unsafe {
                    w_cur
                        .view()
                        .reshape::<Chips, Cl, Sl<Hidden>, m![SlotsPerRow # 16]>()
                })
                .fetch::<m![SlotsPerRow], m![1 # 8]>()
                .collect::<m![SlotsPerRow], m![1 # 8]>()
                .to_vrf();
            let y_dm: DmTensor<f8e4m3, Chips, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = device
                .main
                .begin(x_cur.view())
                .fetch::<m![Hidden % (Hidden / 4) / 8, SlotsPerRow], m![Hidden % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Hidden % (Hidden / 4) / 8, SlotsPerRow], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Hidden % (Hidden / 4) / 8, SlotsPerRow, Hidden % 8 / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), inv_scale)
                .vector_intra_slice_reduce::<
                    SlotsPerRow,
                    m![Hidden % (Hidden / 4) / 8, Hidden % 8 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            if blk > 0 {
                prev_y.view().to_hbm_view(
                    &mut device.tdma,
                    unsafe {
                        out_fp8
                            .view_mut()
                            .reshape::<Chips, m![OutRows / 128, CombBlk, Hidden]>()
                    }
                    .tile::<
                        m![OutRows / 128],
                        1,
                        m![OutRows / 128 = 1 #{!} (OutRows / 128), CombBlk, Hidden],
                    >(blk - 1),
                );
            }
            prev_y = y_dm;
            x_cur = x_next;
            w_cur = w_next;
        }
        prev_y.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                out_fp8
                    .view_mut()
                    .reshape::<Chips, m![OutRows / 128, CombBlk, Hidden]>()
            }
            .tile::<
                m![OutRows / 128],
                1,
                m![OutRows / 128 = 1 #{!} (OutRows / 128), CombBlk, Hidden],
            >(blocks - 1),
        );
    }
}
