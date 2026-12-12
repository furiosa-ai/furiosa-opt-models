//! Runtime-count 2xTP2 FP8 pair broadcast, scaled FP8 quantization, and INT8+scale pair `AllToAll`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    Chunk64, Cl256, Comb256, PairBroadcast, PairI8, PairOwner, PairPeer, PairScale, Sl256,
};
use crate::load::Load;
use crate::ops::collective::{ChipMap, Pieces};
use crate::ops::pointwise::cast::Finite;
use crate::tensor::{memory::residency::Residency, parallel::Shard, scalar::Value};

/// Runtime-count 8-bit FP8 broadcast across two independent 2-chip pairs `(0,1)` and `(2,3)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct Tp2PairDispatch<MaxLocal: AxisName, Hidden: AxisName>(
    PhantomData<fn() -> (MaxLocal, Hidden)>,
);

impl<MaxLocal: AxisName, Hidden: AxisName> Tp2PairDispatch<MaxLocal, Hidden> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Streams runtime-count `64`-row `Broadcast<2>` chunks on `tdma` and runs `work` concurrently.
    pub fn dispatch_with_overlap(
        &self,
        device: &mut Device,
        local_x: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        pair_x: &mut HbmTensor<f8e4m3, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 2>> }, Hidden]>,
        mut work: impl FnMut(&mut Device),
    ) {
        const {
            assert!(
                MaxLocal::SIZE >= Chunk64::SIZE && MaxLocal::SIZE.is_multiple_of(Chunk64::SIZE)
            );
            assert!(Hidden::SIZE >= 256 && Hidden::SIZE.is_multiple_of(256));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        let chunks = (n_local + Chunk64::SIZE - 1) / Chunk64::SIZE;
        let src_c = unsafe {
            local_x
                .view()
                .reshape::<ChipMap<4>, m![MaxLocal / 64, Chunk64, Hidden]>()
        };
        for c in 0..chunks {
            let src = src_c.clone().tile::<
                m![MaxLocal / 64],
                1,
                m![MaxLocal / 64 = 1 # (MaxLocal / 64), Chunk64, Hidden],
            >(c);
            let dst = unsafe {
                pair_x.view_mut().reshape::<
                    PairBroadcast,
                    m![{ Symbol<Shard<4>> } % 2, MaxLocal / 64, Chunk64, Hidden],
                >()
            }
            .tile::<
                m![MaxLocal / 64],
                1,
                m![{ Symbol<Shard<4>> } % 2, MaxLocal / 64 = 1 #{!} (MaxLocal / 64), Chunk64, Hidden],
            >(c);
            src.to_hbm_view(&mut device.tdma, dst);
        }
        work(device);
    }
}

/// Scales BF16 `[MaxLocal, Hidden]` by `scale` and quantizes to `f8e4m3` clamped to `f8e4m3::LARGEST`.
pub fn quantize_scaled_fp8<MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    x_bf16: &HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
    live_local: &Value<ChipMap<4>>,
    scale: f32,
    out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
) {
    type RowDm<D, H> = DmTensor<D, ChipMap<4>, Cl256, Sl256<H>, m![Comb256 % 4, H % (H / 8)]>;
    const {
        assert!(MaxLocal::SIZE >= Comb256::SIZE && MaxLocal::SIZE.is_multiple_of(Comb256::SIZE));
        assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
    }
    let n_local = live_local.extent::<m![MaxLocal]>();
    let blocks = (n_local + Comb256::SIZE - 1) / Comb256::SIZE;
    if blocks == 0 {
        return;
    }
    let src_blk = unsafe {
        x_bf16
            .view()
            .reshape::<ChipMap<4>, m![MaxLocal / 256, Comb256, Hidden]>()
    };
    let mut x_a: RowDm<bf16, Hidden> = DmTensor::new();
    let mut x_b: RowDm<bf16, Hidden> = DmTensor::new();
    let load_x = |dev: &mut Device, blk: usize, dst: &mut RowDm<bf16, Hidden>| {
        src_blk
            .clone()
            .tile::<
                m![MaxLocal / 256],
                1,
                m![MaxLocal / 256 = 1 # (MaxLocal / 256), Comb256, Hidden],
            >(blk)
            .to_dm_view(&mut dev.tdma, dst.view_mut());
    };
    let run_x =
        |dev: &mut Device,
         blk: usize,
         src: &RowDm<bf16, Hidden>,
         out_fp8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>| {
            let q: RowDm<f8e4m3, Hidden> = dev
                .main
                .begin(src.view())
                .fetch::<m![Comb256 % 4, Hidden % (Hidden / 8) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Comb256 % 4, Hidden % (Hidden / 8) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Comb256 % 4, Hidden % (Hidden / 8) / 4], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_concat::<m![Comb256 % 4, Hidden % (Hidden / 8) / 8], m![Hidden % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            q.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out_fp8
                    .view_mut()
                    .reshape::<ChipMap<4>, m![MaxLocal / 256, Comb256, Hidden]>()
            }
            .tile::<
                m![MaxLocal / 256],
                1,
                m![MaxLocal / 256 = 1 #{!} (MaxLocal / 256), Comb256, Hidden],
            >(blk),
        );
        };
    load_x(device, 0, &mut x_a);
    let pairs = blocks / 2;
    for pair in 0..pairs {
        let b0 = pair * 2;
        let b1 = b0 + 1;
        load_x(device, b1, &mut x_b);
        run_x(device, b0, &x_a, out_fp8);
        if b1 + 1 < blocks {
            load_x(device, b1 + 1, &mut x_a);
        }
        run_x(device, b1, &x_b, out_fp8);
    }
    if blocks % 2 == 1 {
        run_x(device, blocks - 1, &x_a, out_fp8);
    }
}

/// Streams runtime-count `64`-row `i8 + f32 scale` pair-local `AllToAll<2>` on `tdma` overlapped with `work`.
pub fn exchange_pair_i8<MaxLocal: AxisName, Hidden: AxisName>(
    device: &mut Device,
    local_i8: &PairI8<MaxLocal, Hidden>,
    local_sc: &PairScale<MaxLocal, Hidden>,
    live_local: &Value<ChipMap<4>>,
    exchanged_i8: &mut PairI8<MaxLocal, Hidden>,
    exchanged_sc: &mut PairScale<MaxLocal, Hidden>,
    mut work: impl FnMut(&mut Device),
) {
    const {
        assert!(MaxLocal::SIZE >= Chunk64::SIZE && MaxLocal::SIZE.is_multiple_of(Chunk64::SIZE));
        assert!(Hidden::SIZE >= 256 && Hidden::SIZE.is_multiple_of(256));
    }
    let n_local = live_local.extent::<m![MaxLocal]>();
    if n_local == 0 {
        return;
    }
    let chunks = (n_local + Chunk64::SIZE - 1) / Chunk64::SIZE;
    let src_i8 = unsafe {
        local_i8
            .view()
            .reshape::<ChipMap<4>, m![PairPeer, MaxLocal / 64, Chunk64, Hidden]>()
    };
    let src_sc = unsafe {
        local_sc
            .view()
            .reshape::<ChipMap<4>, m![PairPeer, MaxLocal / 64, Chunk64, Hidden / 256]>()
    };
    for c in 0..chunks {
        src_i8
            .clone()
            .tile::<
                m![MaxLocal / 64],
                1,
                m![PairPeer, MaxLocal / 64 = 1 # (MaxLocal / 64), Chunk64, Hidden],
            >(c)
            .to_hbm_view(
                &mut device.tdma,
                unsafe {
                    exchanged_i8.view_mut().reshape::<
                        PairOwner,
                        m![{ Symbol<Shard<4>> } % 2, MaxLocal / 64, Chunk64, Hidden],
                    >()
                }
                .tile::<
                    m![MaxLocal / 64],
                    1,
                    m![
                        { Symbol<Shard<4>> } % 2,
                        MaxLocal / 64 = 1 #{!} (MaxLocal / 64),
                        Chunk64,
                        Hidden
                    ],
                >(c),
            );
        src_sc
            .clone()
            .tile::<
                m![MaxLocal / 64],
                1,
                m![PairPeer, MaxLocal / 64 = 1 # (MaxLocal / 64), Chunk64, Hidden / 256],
            >(c)
            .to_hbm_view(
                &mut device.tdma,
                unsafe {
                    exchanged_sc.view_mut().reshape::<
                        PairOwner,
                        m![{ Symbol<Shard<4>> } % 2, MaxLocal / 64, Chunk64, Hidden / 256],
                    >()
                }
                .tile::<
                    m![MaxLocal / 64],
                    1,
                    m![
                        { Symbol<Shard<4>> } % 2,
                        MaxLocal / 64 = 1 #{!} (MaxLocal / 64),
                        Chunk64,
                        Hidden / 256
                    ],
                >(c),
            );
    }
    work(device);
}
