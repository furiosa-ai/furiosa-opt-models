//! Double-buffered 512-slice weighted slot combine onto 16-channel `FastSl` bursts (INT8+scale).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Blk32, Cl, CombBlk, FastSl, GlobalRows, Sl4};
use crate::load::Load;
use crate::ops::collective::{ChipMap, Pieces};
use crate::tensor::memory::residency::Residency;
use crate::tensor::scalar::Value;

const I8_FLOOR: f32 = 4.768_371_6e-7;
const INV_127: f32 = 1.0 / 127.0;
const MAG_MASK: f32 = f32::from_bits(0x7fff_ffff);

/// Weighted sum over `TopK` expert slots with lossless INT8+scale or FP8 output.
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

    /// Combines `TopK` BF16 slots in FP32 and quantizes each 32-channel block to `(i8, f32 scale)`.
    #[allow(clippy::too_many_arguments)]
    pub fn to_int8(
        &self,
        device: &mut Device,
        slots: &HbmTensor<bf16, ChipMap<4>, m![SlotRows, TopK, Hidden]>,
        weights: &HbmTensor<f32, ChipMap<4>, m![SlotRows, 16]>,
        live_local: &Value<ChipMap<4>>,
        out_i8: &mut GlobalRows<i8, MaxLocal, Hidden>,
        out_sc: &mut HbmTensor<f32, ChipMap<4>, m![{ Symbol<Pieces<MaxLocal, 4>> }, Hidden / 32]>,
    ) {
        type Global<M> = Symbol<Pieces<M, 4>>;
        type TileS<T, H> =
            DmTensor<bf16, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, T, H % (H / 16)]>;
        type TileW<H> = DmTensor<f32, ChipMap<4>, Cl, FastSl<H>, m![CombBlk % 4, 16]>;
        const {
            assert!(Hidden::SIZE >= 512 && Hidden::SIZE.is_multiple_of(512));
            assert!(
                MaxLocal::SIZE >= CombBlk::SIZE && MaxLocal::SIZE.is_multiple_of(CombBlk::SIZE)
            );
            assert!(SlotRows::SIZE >= Pieces::<MaxLocal, 4>::SIZE);
            assert!(TopK::SIZE >= 1 && TopK::SIZE <= 16);
        }
        let n_local = live_local.extent::<m![MaxLocal]>();
        if n_local == 0 {
            return;
        }
        let waves = (n_local + CombBlk::SIZE - 1) / CombBlk::SIZE;
        let stride = MaxLocal::SIZE / CombBlk::SIZE;

        let s_pad: HbmTensor<bf16, ChipMap<4>, m![{ Global<MaxLocal> } # SlotRows, TopK, Hidden]> =
            unsafe { slots.view().alias() };
        let s_live: HbmTensor<bf16, ChipMap<4>, m![{ Global<MaxLocal> }, TopK, Hidden]> =
            unsafe { s_pad.view().alias() };
        let s_blk = unsafe {
            s_live
                .view()
                .reshape::<ChipMap<4>, m![{ Global<MaxLocal> } / 128, CombBlk, TopK, Hidden]>()
        };
        let w_pad: HbmTensor<f32, ChipMap<4>, m![{ Global<MaxLocal> } # SlotRows, 16]> =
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
            s_blk
                .clone()
                .tile::<
                    m![{ Global<MaxLocal> } / 128],
                    1,
                    m![{ Global<MaxLocal> } / 128 = 1 # ({ Global<MaxLocal> } / 128), CombBlk, TopK, Hidden],
                >(blk)
                .to_dm_view(&mut dev.tdma, sd.view_mut());
            w_blk
                .clone()
                .tile::<
                    m![{ Global<MaxLocal> } / 128],
                    1,
                    m![{ Global<MaxLocal> } / 128 = 1 # ({ Global<MaxLocal> } / 128), CombBlk, 16],
                >(blk)
                .to_dm_view(&mut dev.tdma, wd.view_mut());
        };

        let run_sw = |dev: &mut Device,
                      blk: usize,
                      sd: &TileS<TopK, Hidden>,
                      wd: &TileW<Hidden>,
                      oi: &mut GlobalRows<i8, MaxLocal, Hidden>,
                      os: &mut HbmTensor<
            f32,
            ChipMap<4>,
            m![{ Global<MaxLocal> }, Hidden / 32],
        >| {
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

            let sum_dm: DmTensor<
                    f32,
                    ChipMap<4>,
                    Cl,
                    FastSl<Hidden>,
                    m![CombBlk % 4, Hidden % (Hidden / 16)],
                > = dev
                    .main
                    .begin(sd.view())
                    .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 16, TopK], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 16, TopK, Hidden % 16 / 8],
                        m![Hidden % 8],
                    >()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 16, TopK, Hidden % 16 / 4],
                        m![Hidden % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wt_vrf)
                    .vector_intra_slice_reduce::<
                        TopK,
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 16, Hidden % 16 / 4],
                        m![Hidden % 4],
                    >(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<m![CombBlk % 4, Hidden % (Hidden / 16) / 8], m![Hidden % 8]>()
                    .vector_final()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
            drop(wt_vrf);

            let sum_b = unsafe {
                sum_dm.view().reshape::<
                        ChipMap<4>,
                        Cl,
                        FastSl<Hidden>,
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32],
                    >()
            };
            let sc_row: DmTensor<
                    f32,
                    ChipMap<4>,
                    Cl,
                    FastSl<Hidden>,
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32, 1 # 8],
                > = dev
                    .main
                    .begin(sum_b.clone())
                    .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 8], m![Blk32 % 8]>()
                    .collect::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 8], m![Blk32 % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpF32::BitAnd, MAG_MASK)
                    .vector_narrow_split::<
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 4],
                        m![Blk32 % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), INV_127)
                    .vector_intra_slice_reduce::<
                        Blk32,
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32],
                        m![1 # 4],
                    >(IntraSliceReduceOpF32::Max)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_clip(ClipBinaryOpF32::Max, I8_FLOOR)
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();

            let sc_flat: DmTensor<
                    f32,
                    ChipMap<4>,
                    Cl,
                    FastSl<Hidden>,
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32],
                > = dev
                    .main
                    .begin(sc_row.view())
                    .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32], m![1 # 8]>()
                    .collect::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32], m![1 # 8]>()
                    .transpose::<
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32 / 2],
                        m![Hidden % (Hidden / 16) / 32 % 2 # 8],
                    >()
                    .commit_trim::<m![Hidden % (Hidden / 16) / 32 % 2]>()
                    .commit();
            // Repack 4 adjacent slices into 128-B scale bursts with slice0=1 ring=4.
            let sc_burst: DmTensor<
                f32,
                ChipMap<4>,
                Cl,
                Sl4<Hidden>,
                m![Hidden % (Hidden / 4) / 32],
            > = dev
                .sub
                .begin(sc_flat.view())
                .fetch::<m![CombBlk % 4], m![Hidden % (Hidden / 16) / 32]>()
                .switch::<Sl4<Hidden>, m![Hidden % (Hidden / 4) / (Hidden / 16)]>(
                    SwitchConfig::InterTranspose {
                        slice1: 4,
                        slice0: 1,
                        time0: 1,
                    },
                )
                .collect::<m![Hidden % (Hidden / 4) / 32 / 8], m![Hidden % (Hidden / 4) / 32 % 8]>()
                .commit_trim::<m![Hidden % (Hidden / 4) / 32 % 8]>()
                .commit();
            drop(sc_flat);
            sc_burst.view().to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        os.view_mut()
                            .reshape::<ChipMap<4>, m![{ Global<MaxLocal> } / 128, CombBlk, Hidden / 32]>()
                    }
                    .tile::<
                        m![{ Global<MaxLocal> } / 128],
                        1,
                        m![{ Global<MaxLocal> } / 128 = 1 #{!} ({ Global<MaxLocal> } / 128), CombBlk, Hidden / 32],
                    >(blk),
                );
            drop(sc_burst);

            let sc_vrf: VrfTensor<
                f32,
                ChipMap<4>,
                Cl,
                FastSl<Hidden>,
                m![CombBlk % 4, Hidden % (Hidden / 16) / 32, 1 # 8],
            > = dev
                .sub
                .begin(sc_row.view())
                .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32], m![1 # 8]>()
                .collect::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32], m![1 # 8]>()
                .to_vrf();
            drop(sc_row);

            let q_i8: DmTensor<
                    i8,
                    ChipMap<4>,
                    Cl,
                    FastSl<Hidden>,
                    m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32],
                > = dev
                    .main
                    .begin(sum_b)
                    .fetch::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 8], m![Blk32 % 8]>()
                    .collect::<m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 8], m![Blk32 % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 4],
                        m![Blk32 % 4],
                    >()
                    .vector_fp_div(&sc_vrf)
                    .vector_widen_concat::<
                        m![CombBlk % 4, Hidden % (Hidden / 16) / 32, Blk32 / 8],
                        m![Blk32 % 8],
                    >()
                    .vector_fp_to_fxp(31)
                    .vector_clip(ClipBinaryOpI32::Max, -127i32)
                    .vector_clip(ClipBinaryOpI32::Min, 127i32)
                    .vector_final()
                    .cast::<i8, m![Blk32 % 8 # 32]>()
                    .commit_trim::<m![Blk32 % 8]>()
                    .commit();
            drop(sum_dm);
            drop(sc_vrf);

            unsafe {
                    q_i8.view().reshape::<
                        ChipMap<4>,
                        Cl,
                        FastSl<Hidden>,
                        m![CombBlk % 4, Hidden % (Hidden / 16)],
                    >()
                }
                .to_hbm_view(
                    &mut dev.tdma,
                    unsafe {
                        oi.view_mut()
                            .reshape::<ChipMap<4>, m![{ Global<MaxLocal> } / 128, CombBlk, Hidden]>()
                    }
                    .tile::<
                        m![{ Global<MaxLocal> } / 128],
                        1,
                        m![{ Global<MaxLocal> } / 128 = 1 #{!} ({ Global<MaxLocal> } / 128), CombBlk, Hidden],
                    >(blk),
                );
        };

        for peer in 0..4 {
            let base = peer * stride;
            load_sw(device, base, &mut s_a, &mut wt_a);
            let pairs = waves / 2;
            for pair in 0..pairs {
                let w0 = base + pair * 2;
                let w1 = w0 + 1;
                load_sw(device, w1, &mut s_b, &mut wt_b);
                run_sw(device, w0, &s_a, &wt_a, out_i8, out_sc);
                if pair * 2 + 2 < waves {
                    load_sw(device, w1 + 1, &mut s_a, &mut wt_a);
                }
                run_sw(device, w1, &s_b, &wt_b, out_i8, out_sc);
            }
            if waves % 2 == 1 {
                run_sw(device, base + waves - 1, &s_a, &wt_a, out_i8, out_sc);
            }
        }
    }
}
