//! Single-pass double-buffered 512-slice weighted FP8 slot combine -> FP8 (`FastSl` `256-B` bursts).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Cl, CombBlk, FastSl, GlobalRows};
use crate::load::Load;
use crate::ops::collective::{ChipMap, Pieces};
use crate::ops::pointwise::cast::Finite;
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;

/// Weighted sum over `TopK` FP8 expert slots emitting scaled FP8 rows for `AllToAll<4>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct SlotCombine<
    SlotRows: AxisName,
    TopK: AxisName,
    Hidden: AxisName,
    MaxLocal: AxisName,
    Chips: M = ChipMap<4>,
>(PhantomData<fn() -> (SlotRows, TopK, Hidden, MaxLocal, Chips)>);

impl<SlotRows: AxisName, TopK: AxisName, Hidden: AxisName, MaxLocal: AxisName, Chips: M>
    SlotCombine<SlotRows, TopK, Hidden, MaxLocal, Chips>
{
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Combines `TopK` FP8 slots in FP32, scales by `scale_ratio` (`a2a_scale / slot_scale`),
    /// and stores FP8 rows in `256-B` bursts in one `main` pass per wave.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_to_fp8(
        &self,
        device: &mut Device,
        slots: &HbmTensor<f8e4m3, ChipMap<4>, m![SlotRows, TopK, Hidden]>,
        weights: &HbmTensor<f32, ChipMap<4>, m![SlotRows, 16]>,
        live_local: &Value<ChipMap<4>>,
        scale_ratio: f32,
        out_fp8: &mut GlobalRows<f8e4m3, MaxLocal, Hidden>,
    ) {
        self.fp8_rows::<SlotRows>(device, slots, weights, live_local, scale_ratio, out_fp8);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fp8_rows<WeightRows: AxisName>(
        &self,
        device: &mut Device,
        slots: &HbmTensor<f8e4m3, ChipMap<4>, m![SlotRows, TopK, Hidden]>,
        weights: &HbmTensor<f32, ChipMap<4>, m![WeightRows, 16]>,
        live_local: &Value<ChipMap<4>>,
        scale_ratio: f32,
        out_fp8: &mut GlobalRows<f8e4m3, MaxLocal, Hidden>,
    ) {
        let n_local = live_local.extent::<m![MaxLocal]>();
        self.fp8_rows_n::<WeightRows>(device, slots, weights, n_local, scale_ratio, out_fp8);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fp8_rows_n<WeightRows: AxisName>(
        &self,
        device: &mut Device,
        slots: &HbmTensor<f8e4m3, ChipMap<4>, m![SlotRows, TopK, Hidden]>,
        weights: &HbmTensor<f32, ChipMap<4>, m![WeightRows, 16]>,
        n_local: usize,
        scale_ratio: f32,
        out_fp8: &mut GlobalRows<f8e4m3, MaxLocal, Hidden>,
    ) {
        type Global<M> = Symbol<Pieces<M, 4>>;
        type TileS<T, H> =
            DmTensor<f8e4m3, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, T, H % (H / 16)]>;
        type TileW<H> = DmTensor<f32, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, 16]>;
        const {
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
            assert!(
                MaxLocal::SIZE >= CombBlk::SIZE && MaxLocal::SIZE.is_multiple_of(CombBlk::SIZE)
            );
            assert!(SlotRows::SIZE >= Pieces::<MaxLocal, 4>::SIZE);
            assert!(WeightRows::SIZE >= Pieces::<MaxLocal, 4>::SIZE);
            assert!(TopK::SIZE >= 1 && TopK::SIZE <= 16);
        }
        if n_local == 0 {
            return;
        }
        let waves = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        let stride = MaxLocal::SIZE / CombBlk::SIZE;

        let s_pad: HbmTensor<
            f8e4m3,
            ChipMap<4>,
            m![{ Global<MaxLocal> } # SlotRows, TopK, Hidden],
        > = unsafe { slots.view().alias() };
        let s_live: HbmTensor<f8e4m3, ChipMap<4>, m![{ Global<MaxLocal> }, TopK, Hidden]> =
            unsafe { s_pad.view().alias() };
        let s_blk = unsafe {
            s_live
                .view()
                .reshape::<ChipMap<4>, m![{ Global<MaxLocal> } / 128, CombBlk, TopK, Hidden]>()
        };
        let w_pad: HbmTensor<f32, ChipMap<4>, m![{ Global<MaxLocal> } # WeightRows, 16]> =
            unsafe { weights.view().alias() };
        let w_live: HbmTensor<f32, ChipMap<4>, m![{ Global<MaxLocal> }, 16]> =
            unsafe { w_pad.view().alias() };
        let w_blk = unsafe {
            w_live
                .view()
                .reshape::<ChipMap<4>, m![{ Global<MaxLocal> } / 128, CombBlk, 16]>()
        };

        let (mut s_a, mut s_b) = (TileS::<TopK, Hidden>::new(), TileS::<TopK, Hidden>::new());
        let (mut wt_a, mut wt_b) = (TileW::<Hidden>::new(), TileW::<Hidden>::new());

        let load_sw = |dev: &mut Device,
                       blk: usize,
                       sd: &mut TileS<TopK, Hidden>,
                       wd: &mut TileW<Hidden>| {
            w_blk
                .clone()
                .tile::<
                    m![{ Global<MaxLocal> } / 128],
                    1,
                    m![{ Global<MaxLocal> } / 128 = 1 # ({ Global<MaxLocal> } / 128), CombBlk, 16],
                >(blk)
                .to_dm_view(&mut dev.tdma, wd.view_mut());
            s_blk
                .clone()
                .tile::<
                    m![{ Global<MaxLocal> } / 128],
                    1,
                    m![{ Global<MaxLocal> } / 128 = 1 # ({ Global<MaxLocal> } / 128), CombBlk, TopK, Hidden],
                >(blk)
                .to_dm_view(&mut dev.tdma, sd.view_mut());
        };

        let run_sw = |dev: &mut Device,
                      blk: usize,
                      sd: &TileS<TopK, Hidden>,
                      wd: &TileW<Hidden>,
                      of: &mut GlobalRows<f8e4m3, MaxLocal, Hidden>| {
            let wt_vrf: VrfTensor<
                f32,
                ChipMap<4>,
                Cl,
                FastSl<Hidden>,
                m![CombBlk % 4, TopK, 1 # 8],
            > = dev
                .sub
                .begin(unsafe {
                    wd.view()
                        .reshape::<ChipMap<4>, Cl, FastSl<Hidden>, m![CombBlk % 4, TopK # 16]>()
                })
                .fetch::<m![CombBlk % 4, TopK], m![1 # 8]>()
                .collect::<m![CombBlk % 4, TopK], m![1 # 8]>()
                .to_vrf();

            let q_fp8: DmTensor<
                f8e4m3,
                ChipMap<4>,
                Cl,
                FastSl<Hidden>,
                m![CombBlk % 4, Hidden % (Hidden / 16)],
            > = dev
                .main
                .begin(sd.view())
                .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32, TopK], m![Hidden % 32]>()
                .fetch_cast::<f32>()
                .collect::<
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32, TopK, Hidden % 32 / 8],
                    m![Hidden % 8],
                >()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32, TopK, Hidden % 32 / 4],
                    m![Hidden % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), scale_ratio)
                .vector_intra_slice_reduce::<
                    TopK,
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Hidden % 32 / 4],
                    m![Hidden % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                .vector_clip(ClipBinaryOpF32::Max, -f8e4m3::LARGEST)
                .vector_clip(ClipBinaryOpF32::Min, f8e4m3::LARGEST)
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            drop(wt_vrf);

            q_fp8.view().to_hbm_view(
                &mut dev.tdma,
                unsafe {
                    of.view_mut()
                        .reshape::<ChipMap<4>, m![{ Global<MaxLocal> } / 128, CombBlk, Hidden]>()
                }
                .tile::<
                    m![{ Global<MaxLocal> } / 128],
                    1,
                    m![{ Global<MaxLocal> } / 128 = 1 #{!} ({ Global<MaxLocal> } / 128), CombBlk, Hidden],
                >(blk),
            );
        };

        load_sw(device, 0, &mut s_a, &mut wt_a);
        #[unroll]
        for peer in 0..4 {
            let base = peer * stride;
            let p_off = peer * waves;
            for w in 0..waves {
                let cur_blk = base + w;
                let has_next = w + 1 < waves || peer + 1 < 4;
                let nxt_blk = if w + 1 < waves {
                    cur_blk + 1
                } else {
                    (peer + 1) * stride
                };
                if (p_off + w) % 2 == 0 {
                    if has_next {
                        load_sw(device, nxt_blk, &mut s_b, &mut wt_b);
                    }
                    run_sw(device, cur_blk, &s_a, &wt_a, out_fp8);
                } else {
                    if has_next {
                        load_sw(device, nxt_blk, &mut s_a, &mut wt_a);
                    }
                    run_sw(device, cur_blk, &s_b, &wt_b, out_fp8);
                }
            }
        }
    }
}
