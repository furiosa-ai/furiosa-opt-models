//! Fast 1-shot prefix 4-chip FP8 AllReduce (`Broadcast<4>` + 512-slice FP32 sum).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Cl, CombBlk, Ep4TokenDispatch, Peers4, Sl};
use crate::load::Load;
use crate::ops::collective::{ChipMap, Pieces};
use crate::tensor::{memory::residency::Residency, scalar::Value};

/// Fast 1-shot prefix 4-chip FP8 AllReduce (`Broadcast<4>` + 512-slice FP32 sum -> FP8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct FastAllReduceFp8<MaxLocal: AxisName, Hidden: AxisName>(
    PhantomData<fn() -> (MaxLocal, Hidden)>,
);

impl<MaxLocal: AxisName, Hidden: AxisName> FastAllReduceFp8<MaxLocal, Hidden> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    pub fn reduce_into(
        &self,
        device: &mut Device,
        local_fp8: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        fp8_scale: f32,
        gathered: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
        out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
    ) {
        self.reduce_overlap(
            device,
            local_fp8,
            live_local,
            fp8_scale,
            gathered,
            out_fp8,
            |_| {},
        );
    }

    pub fn reduce_overlap<F: FnMut(&mut Device)>(
        &self,
        device: &mut Device,
        local_fp8: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        fp8_scale: f32,
        gathered: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
        out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        work: F,
    ) {
        Ep4TokenDispatch::<MaxLocal, Hidden>::new()
            .dispatch_overlap(device, local_fp8, live_local, gathered, work);
        let n_local = live_local.extent::<m![MaxLocal]>();
        let comb_blocks = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        if comb_blocks == 0 {
            return;
        }
        let g_view = unsafe {
            gathered
                .view()
                .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden]>()
        };
        let load_p = |dev: &mut Device,
                      b: usize,
                      dst: &mut DmTensor<
            f8e4m3,
            ChipMap<4>,
            Cl,
            Sl<Hidden>,
            m![Peers4, Hidden % (Hidden / 4)],
        >| {
            g_view
                .clone()
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![Peers4, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
                >(b)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_p =
            |dev: &mut Device,
             b: usize,
             peers_dm: &DmTensor<
                f8e4m3,
                ChipMap<4>,
                Cl,
                Sl<Hidden>,
                m![Peers4, Hidden % (Hidden / 4)],
            >,
             out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>| {
                let sum_dm: DmTensor<f8e4m3, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
                dev.main
                    .begin(peers_dm.view())
                    .fetch::<m![Hidden % (Hidden / 4) / 32, Peers4], m![Hidden % 32]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Hidden % (Hidden / 4) / 32, Peers4, Hidden % 32 / 8], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![Hidden % (Hidden / 4) / 32, Peers4, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), fp8_scale)
                    .vector_intra_slice_reduce::<
                        Peers4,
                        m![Hidden % (Hidden / 4) / 32, Hidden % 32 / 4],
                        m![Hidden % 4],
                    >(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
                    .vector_clip(ClipBinaryOpF32::Max, -448.0f32)
                    .vector_clip(ClipBinaryOpF32::Min, 448.0f32)
                    .vector_final()
                    .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                sum_dm.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    out_fp8
                        .view_mut()
                        .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
                }
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden],
                >(b),
            );
            };
        let mut p_a: DmTensor<
            f8e4m3,
            ChipMap<4>,
            Cl,
            Sl<Hidden>,
            m![Peers4, Hidden % (Hidden / 4)],
        > = DmTensor::new();
        let mut p_b: DmTensor<
            f8e4m3,
            ChipMap<4>,
            Cl,
            Sl<Hidden>,
            m![Peers4, Hidden % (Hidden / 4)],
        > = DmTensor::new();
        load_p(device, 0, &mut p_a);
        let pairs = comb_blocks / 2;
        for pair in 0..pairs {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            load_p(device, b1, &mut p_b);
            run_p(device, b0, &p_a, out_fp8);
            if b1 + 1 < comb_blocks {
                load_p(device, b1 + 1, &mut p_a);
            }
            run_p(device, b1, &p_b, out_fp8);
        }
        if comb_blocks % 2 == 1 {
            run_p(device, comb_blocks - 1, &p_a, out_fp8);
        }
    }
}
