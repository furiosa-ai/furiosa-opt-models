//! 1-shot prefix 4-chip FP8 `AllToAll` exchange + 512-slice owner FP32 sum + residual add.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Cl, CombBlk, HalfLocal, HalfPrefix, Peers4, Pref128, Sl};
use crate::load::Load;
use crate::ops::collective::{ChipMap, O, Pieces};
use crate::tensor::{memory::residency::Residency, parallel::Shard, scalar::Value};

fn alltoall_prefix<S: AxisName, MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_global_fp8: &HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden]>,
    exchanged: &mut HbmTensor<f8e4m3, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>,
) {
    let src = unsafe {
        local_global_fp8
            .view()
            .reshape::<ChipMap<4>, m![{ O<4> }, S # MaxLocal, Hidden]>()
    };
    let dst = unsafe {
        exchanged
            .view_mut()
            .reshape::<m![{ O<4> }], m![{ Symbol<Shard<4>> }, S # MaxLocal, Hidden]>()
    };
    src.to_hbm_view(&mut device.tdma, dst);
}

fn sum_shared<MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    exchanged: &HbmTensor<f8e4m3, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>,
    shared_bf16: &HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
    comb_blocks: usize,
    fp8_scale: f32,
    out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
) {
    let ex_view = unsafe {
        exchanged
            .view()
            .reshape::<ChipMap<4>, m![Peers4, MaxLocal / 128, CombBlk, Hidden]>()
    };
    let sh_view = unsafe {
        shared_bf16
            .view()
            .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
    };
    for blk in 0..comb_blocks {
        let peers_dm: DmTensor<
            f8e4m3,
            ChipMap<4>,
            Cl,
            Sl<Hidden>,
            m![Peers4, Hidden % (Hidden / 4)],
        > = ex_view
            .clone()
            .tile::<
                m![MaxLocal / 128],
                1,
                m![Peers4, MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
            >(blk)
            .to_dm(&mut device.tdma);
        let sh_dm: DmTensor<bf16, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = sh_view
            .clone()
            .tile::<m![MaxLocal / 128], 1, m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden]>(blk)
            .to_dm(&mut device.tdma);
        let sh_vrf: VrfTensor<f32, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = device
            .sub
            .begin(sh_dm.view())
            .fetch::<m![Hidden % (Hidden / 4) / 16], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
            .to_vrf();
        let peers_sum: DmTensor<f32, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> =
            device
                .main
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
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
        let sum_dm: DmTensor<bf16, ChipMap<4>, Cl, Sl<Hidden>, m![Hidden % (Hidden / 4)]> = device
            .main
            .begin(peers_sum.view())
            .fetch::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
            .collect::<m![Hidden % (Hidden / 4) / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Add, &sh_vrf)
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit();
        sum_dm.view().to_hbm_view(
            &mut device.tdma,
            unsafe {
                out_bf16
                    .view_mut()
                    .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
            }
            .tile::<
                m![MaxLocal / 128],
                1,
                m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden],
            >(blk),
        );
    }
}

/// 1-shot prefix 4-chip FP8 `AllToAll` + 512-slice owner FP32 sum + fused residual add.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct Ep4AllToAllReduce<MaxLocal: AxisName, Hidden: AxisName>(
    PhantomData<fn() -> (MaxLocal, Hidden)>,
);

impl<MaxLocal: AxisName, Hidden: AxisName> Ep4AllToAllReduce<MaxLocal, Hidden> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exchange_overlap(
        &self,
        device: &mut Device,
        local_global_fp8: &HbmTensor<
            f8e4m3,
            ChipMap<4>,
            m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden],
        >,
        shared_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        fp8_scale: f32,
        exchanged: &mut HbmTensor<f8e4m3, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>,
        out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        mut work: impl FnMut(&mut Device, &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>),
    ) {
        const {
            assert!(MaxLocal::SIZE >= 256 && MaxLocal::SIZE.is_multiple_of(256));
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        if n_local <= Pref128::SIZE {
            alltoall_prefix::<Pref128, MaxLocal, Hidden>(device, local_global_fp8, exchanged);
            work(device, shared_bf16);
        } else if n_local <= HalfPrefix::<MaxLocal>::SIZE {
            alltoall_prefix::<HalfLocal<MaxLocal>, MaxLocal, Hidden>(
                device,
                local_global_fp8,
                exchanged,
            );
            work(device, shared_bf16);
        } else {
            let src = unsafe {
                local_global_fp8
                    .view()
                    .reshape::<ChipMap<4>, m![{ O<4> }, MaxLocal, Hidden]>()
            };
            src.to_hbm_view(&mut device.tdma, exchanged.view_mut());
            work(device, shared_bf16);
        }

        let comb_blocks = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        sum_shared::<MaxLocal, Hidden>(
            device,
            exchanged,
            shared_bf16,
            comb_blocks,
            fp8_scale,
            out_bf16,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exchange_add(
        &self,
        device: &mut Device,
        local_global_fp8: &HbmTensor<
            f8e4m3,
            ChipMap<4>,
            m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden],
        >,
        shared_bf16: &HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        fp8_scale: f32,
        exchanged: &mut HbmTensor<f8e4m3, m![{ O<4> }], m![{ Symbol<Shard<4>> }, MaxLocal, Hidden]>,
        out_bf16: &mut HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
    ) {
        const {
            assert!(MaxLocal::SIZE >= 256 && MaxLocal::SIZE.is_multiple_of(256));
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        if n_local <= Pref128::SIZE {
            alltoall_prefix::<Pref128, MaxLocal, Hidden>(device, local_global_fp8, exchanged);
        } else if n_local <= HalfPrefix::<MaxLocal>::SIZE {
            alltoall_prefix::<HalfLocal<MaxLocal>, MaxLocal, Hidden>(
                device,
                local_global_fp8,
                exchanged,
            );
        } else {
            let src = unsafe {
                local_global_fp8
                    .view()
                    .reshape::<ChipMap<4>, m![{ O<4> }, MaxLocal, Hidden]>()
            };
            src.to_hbm_view(&mut device.tdma, exchanged.view_mut());
        }

        let comb_blocks = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        sum_shared::<MaxLocal, Hidden>(
            device,
            exchanged,
            shared_bf16,
            comb_blocks,
            fp8_scale,
            out_bf16,
        );
    }
}
