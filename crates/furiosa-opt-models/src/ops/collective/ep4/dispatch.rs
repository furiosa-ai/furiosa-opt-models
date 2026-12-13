//! Runtime-count lossless FP8 4-chip `Broadcast<4>` overlapped on `pdma`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Chunk64, Cl, CombBlk, FastSl, GlobalRows};
use crate::load::Load;
use crate::ops::collective::ChipMap;
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::{parallel::Shard, scalar::Value};

/// Runtime-count 4-chip FP8 token broadcast (`[MaxLocal, Hidden] -> [4 * MaxLocal, Hidden]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct TokenDispatch<MaxLocal: AxisName, Hidden: AxisName>(
    PhantomData<fn() -> (MaxLocal, Hidden)>,
);

impl<MaxLocal: AxisName, Hidden: AxisName> TokenDispatch<MaxLocal, Hidden> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Quantizes BF16 `x_bf16` (scaled by `scale`) into `local_x8`, then broadcasts active rows
    /// via a single runtime-length `pdma` prefix transfer overlapped with `work0` and `work1`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_split(
        &self,
        device: &mut Device,
        x_bf16: &HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        scale: f32,
        local_x8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        global_x8: &mut GlobalRows<f8e4m3, MaxLocal, Hidden>,
        mut work0: impl FnMut(&mut Device),
        mut work1: impl FnMut(&mut Device),
    ) {
        self.scale_quant(device, x_bf16, live_local, scale, local_x8);
        self.dispatch_prefix(device, local_x8, live_local, global_x8, |dev| {
            work0(dev);
            work1(dev);
        });
    }

    pub fn dispatch_prefix_n(
        &self,
        device: &mut Device,
        local_x8: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        n_local: usize,
        global_x8: &mut GlobalRows<f8e4m3, MaxLocal, Hidden>,
        mut work: impl FnMut(&mut Device),
    ) {
        const {
            assert!(
                MaxLocal::SIZE >= CombBlk::SIZE && MaxLocal::SIZE.is_multiple_of(CombBlk::SIZE)
            );
            assert!(Hidden::SIZE >= 256 && Hidden::SIZE.is_multiple_of(256));
        }
        if n_local == 0 {
            return;
        }
        let chunks = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        let src_c = unsafe {
            local_x8
                .view()
                .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
        };
        for c in 0..chunks {
            let src = src_c.clone().tile::<
                m![MaxLocal / 128],
                1,
                m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
            >(c);
            let dst = unsafe {
                global_x8.view_mut().reshape::<
                    Broadcast<4>,
                    m![{ Symbol<Shard<4>> }, MaxLocal / 128, CombBlk, Hidden],
                >()
            }
            .tile::<
                m![MaxLocal / 128],
                1,
                m![{ Symbol<Shard<4>> }, MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden],
            >(c);
            src.to_hbm_view(&mut device.pdma, dst);
        }
        work(device);
    }

    /// Broadcasts `n_local` active FP8 rows from `local_x8` into `global_x8` in `128`-row
    /// `pdma` chunks, overlapping `work` on `tdma`/`main`/`sub`.
    pub fn dispatch_prefix(
        &self,
        device: &mut Device,
        local_x8: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        global_x8: &mut GlobalRows<f8e4m3, MaxLocal, Hidden>,
        work: impl FnMut(&mut Device),
    ) {
        let n_local = live_local.extent::<m![MaxLocal]>();
        self.dispatch_prefix_n(device, local_x8, n_local, global_x8, work);
    }

    fn scale_quant(
        &self,
        device: &mut Device,
        x_bf16: &HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        scale: f32,
        local_x8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
    ) {
        const {
            assert!(
                MaxLocal::SIZE >= CombBlk::SIZE && MaxLocal::SIZE.is_multiple_of(CombBlk::SIZE)
            );
            assert!(Hidden::SIZE >= 256 && Hidden::SIZE.is_multiple_of(256));
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        let waves = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        let x_w = unsafe {
            x_bf16
                .view()
                .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
        };
        let mut x_a: DmTensor<
            bf16,
            ChipMap<4>,
            Cl,
            FastSl<Hidden>,
            m![CombBlk % 4, Hidden % (Hidden / 16)],
        > = DmTensor::new();
        let mut x_b: DmTensor<
            bf16,
            ChipMap<4>,
            Cl,
            FastSl<Hidden>,
            m![CombBlk % 4, Hidden % (Hidden / 16)],
        > = DmTensor::new();

        let load_x = |dev: &mut Device,
                      w: usize,
                      dst: &mut DmTensor<
            bf16,
            ChipMap<4>,
            Cl,
            FastSl<Hidden>,
            m![CombBlk % 4, Hidden % (Hidden / 16)],
        >| {
            x_w.clone()
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![MaxLocal / 128 = 1 # (MaxLocal / 128), CombBlk, Hidden],
                >(w)
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_q =
            |dev: &mut Device,
             w: usize,
             src: &DmTensor<
                bf16,
                ChipMap<4>,
                Cl,
                FastSl<Hidden>,
                m![CombBlk % 4, Hidden % (Hidden / 16)],
            >,
             out: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>| {
                let q_dm: DmTensor<
                f8e4m3,
                ChipMap<4>,
                Cl,
                FastSl<Hidden>,
                m![CombBlk % 4, Hidden % (Hidden / 16)],
            > = dev
                .main
                .begin(src.view())
                .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 16], m![Hidden % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![CombBlk % 4, Hidden % (Hidden / 16) / 4], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_concat::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
                q_dm.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    out.view_mut()
                        .reshape::<ChipMap<4>, m![MaxLocal / 128, CombBlk, Hidden]>()
                }
                .tile::<
                    m![MaxLocal / 128],
                    1,
                    m![MaxLocal / 128 = 1 #{!} (MaxLocal / 128), CombBlk, Hidden],
                >(w),
            );
            };

        load_x(device, 0, &mut x_a);
        let pairs = waves / 2;
        for pair in 0..pairs {
            let w0 = pair * 2;
            let w1 = w0 + 1;
            load_x(device, w1, &mut x_b);
            run_q(device, w0, &x_a, local_x8);
            if w1 + 1 < waves {
                load_x(device, w1 + 1, &mut x_a);
            }
            run_q(device, w1, &x_b, local_x8);
        }
        if waves % 2 == 1 {
            run_q(device, waves - 1, &x_a, local_x8);
        }
    }

    /// Quantizes BF16 `x_bf16` into `local_x8`, then broadcasts active chunks overlapped with `work`.
    #[allow(clippy::too_many_arguments)]
    pub fn scale_dispatch(
        &self,
        device: &mut Device,
        x_bf16: &HbmTensor<bf16, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        scale: f32,
        local_x8: &mut HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        global_x8: &mut GlobalRows<f8e4m3, MaxLocal, Hidden>,
        work: impl FnMut(&mut Device),
    ) {
        self.scale_quant(device, x_bf16, live_local, scale, local_x8);
        self.forward(device, local_x8, live_local, global_x8, work);
    }

    /// Broadcasts active `64`-row chunks from `local_x8` into `global_x8` on `pdma`,
    /// running `work` concurrently on `tdma`/`main`/`sub`.
    pub fn forward(
        &self,
        device: &mut Device,
        local_x8: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        global_x8: &mut GlobalRows<f8e4m3, MaxLocal, Hidden>,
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
            local_x8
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
                global_x8.view_mut().reshape::<
                    Broadcast<4>,
                    m![{ Symbol<Shard<4>> }, MaxLocal / 64, Chunk64, Hidden],
                >()
            }
            .tile::<
                m![MaxLocal / 64],
                1,
                m![{ Symbol<Shard<4>> }, MaxLocal / 64 = 1 #{!} (MaxLocal / 64), Chunk64, Hidden],
            >(c);
            src.to_hbm_view(&mut device.pdma, dst);
        }
        work(device);
    }

    /// Streams active `64`-row `Broadcast<4>` chunks on `pdma`, invoking `on_chunk(dev, c, chunks)`
    /// after each chunk so caller work overlaps in-flight transfers.
    pub fn dispatch_chunks(
        &self,
        device: &mut Device,
        local_x8: &HbmTensor<f8e4m3, ChipMap<4>, m![MaxLocal, Hidden]>,
        live_local: &Value<ChipMap<4>>,
        global_x8: &mut GlobalRows<f8e4m3, MaxLocal, Hidden>,
        mut on_chunk: impl FnMut(&mut Device, usize, usize),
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
            local_x8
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
                global_x8.view_mut().reshape::<
                    Broadcast<4>,
                    m![{ Symbol<Shard<4>> }, MaxLocal / 64, Chunk64, Hidden],
                >()
            }
            .tile::<
                m![MaxLocal / 64],
                1,
                m![{ Symbol<Shard<4>> }, MaxLocal / 64 = 1 #{!} (MaxLocal / 64), Chunk64, Hidden],
            >(c);
            src.to_hbm_view(&mut device.pdma, dst);
            on_chunk(device, c, chunks);
        }
    }
}
