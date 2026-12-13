//! Low-multicast 512-slice BF16 batched linear (`1x` `W` for wide `Out`, `1x` `X` for narrow `Out`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::batched::Bf16Rows;
use super::block_linear::{Row128, WideRow};
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;

/// Per-layer 512-slice BF16 weight `[Layers, In / 32, Out, In % 32]`.
pub type Bf16Weight<Layers, In, Out, Chips = Chip> =
    HbmTensor<bf16, Chips, m![Layers, In / 32, Out, In % 32]>;

#[derive(Clone, Copy, Debug)]
struct WideQuarter<Out>(PhantomData<Out>);

impl<Out: AxisName> AxisName for WideQuarter<Out> {
    const NAME: Ident = Ident::new("WideQuarter");
    const SIZE: usize = if Out::SIZE >= 512 {
        Out::SIZE / 4
    } else {
        Out::SIZE / 2
    };
}

#[derive(Clone, Copy, Debug)]
struct WideChunk<Out>(PhantomData<Out>);

impl<Out: AxisName> AxisName for WideChunk<Out> {
    const NAME: Ident = Ident::new("WideChunk");
    const SIZE: usize = if Out::SIZE >= 512 { 64 } else { Out::SIZE / 2 };
}

#[derive(Clone, Copy, Debug)]
struct WidePad<Out>(PhantomData<Out>);

impl<Out: AxisName> AxisName for WidePad<Out> {
    const NAME: Ident = Ident::new("WidePad");
    const SIZE: usize = if Out::SIZE >= 512 {
        8 / (Out::SIZE / 256)
    } else {
        8
    };
}

type OCl<O> = m![O / (O / 2)];
type OSl<I, O> = m![O % (O / 2) / ({ Symbol<WideQuarter<O>> }) # 2, I / 32 # 128];
type ORedSl<O> = m![
    O % (O / 2) / ({ Symbol<WideQuarter<O>> }) # 2,
    1 # ({ Symbol<WidePad<O>> }),
    O % ({ Symbol<WideQuarter<O>> }) / ({ Symbol<WideChunk<O>> }),
    Row128 / 64,
    Row128 % 64 / 8
];
type WideWdm<I, O, C> =
    DmTensor<bf16, C, OCl<O>, OSl<I, O>, m![O % ({ Symbol<WideQuarter<O>> }), I % 32]>;
type WideXTile<I, O, C> = DmTensor<bf16, C, OCl<O>, OSl<I, O>, m![Row128, I % 32]>;
type WideXTrf<I, O, C> =
    TrfTensor<bf16, C, OCl<O>, OSl<I, O>, m![Row128 % 8], m![Row128 / 64, Row128 % 64 / 8, I % 32]>;

/// Model-agnostic 512-slice weight-stationary BF16 batched linear (`In <= 4096`, `Out` multiple of `64`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct Bf16Linear<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M = Chip>(
    PhantomData<fn() -> (In, Out, MaxRows, Chips)>,
);

impl<In: AxisName, Out: AxisName, MaxRows: AxisName, Chips: M> Bf16Linear<In, Out, MaxRows, Chips> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    fn load_wide_w<Layers: AxisName>(
        dev: &mut Device,
        weight: &Bf16Weight<Layers, In, Out, Chips>,
        layer: usize,
    ) -> WideWdm<In, Out, Chips> {
        type Wq<O> = Symbol<WideQuarter<O>>;
        unsafe {
            weight
                .view()
                .tile::<m![Layers], 1, m![Layers = 1 # Layers, In / 32, Out, In % 32]>(layer)
                .reshape::<Chips, m![
                    Layers = 1 # Layers,
                    In / 32,
                    Out / (Out / 2),
                    Out % (Out / 2) / ({ Wq<Out> }),
                    Out % ({ Wq<Out> }),
                    In % 32
                ]>()
        }
        .to_dm(&mut dev.tdma)
    }

    fn load_wide_trf(dev: &mut Device, xd: &WideXTile<In, Out, Chips>) -> WideXTrf<In, Out, Chips> {
        dev.sub
            .begin(xd.view())
            .fetch::<m![Row128 % 8, Row128 / 64, Row128 % 64 / 8, In % 32 / 16], m![In % 16]>()
            .collect::<m![Row128 % 8, Row128 / 64, Row128 % 64 / 8, In % 32 / 16], m![In % 16]>()
            .to_trf()
    }

    fn contract_wide(
        dev: &mut Device,
        wave: usize,
        wd: &WideWdm<In, Out, Chips>,
        x_trf: &WideXTrf<In, Out, Chips>,
        scale: f32,
        out: &mut HbmTensor<f32, Chips, m![MaxRows, Out]>,
    ) {
        type Wq<O> = Symbol<WideQuarter<O>>;
        let red = dev
            .main
            .begin(wd.view())
            .fetch::<m![Out % ({ Wq<Out> }), In % 32 / 16], m![In % 16]>()
            .collect::<m![Out % ({ Wq<Out> }), In % 32 / 16], m![In % 16]>()
            .contract_outer::<
                m![Out % ({ Wq<Out> }), Row128 / 64, Row128 % 64 / 8],
                m![In % 32],
                _,
                _,
                _,
            >(x_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![Out % ({ Wq<Out> }), Row128 / 64, Row128 % 64 / 8]>()
            .contract_lane::<m![Out % ({ Wq<Out> }), Row128 / 64, Row128 % 64 / 8], m![Row128 % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<ORedSl<Out>, m![Out % 64]>(InterSliceReduceOpF32::Add);
        let y_dm: DmTensor<f32, Chips, OCl<Out>, ORedSl<Out>, m![Row128 % 8, Out % 64]> =
            if scale == 1.0 {
                red.vector_final()
                    .transpose::<m![Out % 64 / 2, Row128 % 8], m![Out % 2 # 8]>()
                    .commit_trim::<m![Out % 2]>()
                    .commit()
            } else {
                red.vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Out % 64, Row128 % 8 / 4], m![Row128 % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                    .vector_widen_concat::<m![Out % 64], m![Row128 % 8]>()
                    .vector_final()
                    .transpose::<m![Out % 64 / 2, Row128 % 8], m![Out % 2 # 8]>()
                    .commit_trim::<m![Out % 2]>()
                    .commit()
            };
        y_dm.view().to_hbm_view(
            &mut dev.tdma,
            unsafe {
                out.view_mut()
                    .reshape::<Chips, m![MaxRows / 128, Row128, Out]>()
            }
            .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 #{!} (MaxRows / 128), Row128, Out]>(
                wave,
            ),
        );
    }

    fn run_wide_waves<OutCarry>(
        device: &mut Device,
        x: &Bf16Rows<MaxRows, In, Chips>,
        waves: usize,
        carry: &mut OutCarry,
        mut body: impl FnMut(&mut Device, usize, &WideXTrf<In, Out, Chips>, &mut OutCarry),
    ) {
        let x_w = unsafe { x.view().reshape::<Chips, m![MaxRows / 128, Row128, In]>() };
        let (mut x_a, mut x_b) = (
            WideXTile::<In, Out, Chips>::new(),
            WideXTile::<In, Out, Chips>::new(),
        );
        let load_x = |dev: &mut Device, wave: usize, dst: &mut WideXTile<In, Out, Chips>| {
            x_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, In]>(
                    wave,
                )
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        load_x(device, 0, &mut x_a);
        for w in 0..waves {
            let t = if w % 2 == 0 {
                if w + 1 < waves {
                    load_x(device, w + 1, &mut x_b);
                }
                Self::load_wide_trf(device, &x_a)
            } else {
                if w + 1 < waves {
                    load_x(device, w + 1, &mut x_a);
                }
                Self::load_wide_trf(device, &x_b)
            };
            body(device, w, &t, carry);
            drop(t);
        }
    }

    /// Runs `out_f32 = (x @ weight^T) * scale` with `256-B` bursts and minimum `W+X` dest SRAM traffic.
    #[allow(clippy::too_many_arguments)]
    pub fn forward<Layers: AxisName>(
        &self,
        device: &mut Device,
        weight: &Bf16Weight<Layers, In, Out, Chips>,
        layer: usize,
        x: &Bf16Rows<MaxRows, In, Chips>,
        live: &Value<Chips>,
        scale: f32,
        out: &mut HbmTensor<f32, Chips, m![MaxRows, Out]>,
    ) {
        const {
            assert!(In::SIZE >= 1024 && In::SIZE <= 128 * 32 && In::SIZE.is_multiple_of(1024));
            assert!(Out::SIZE >= 64 && Out::SIZE <= 1024 && Out::SIZE.is_multiple_of(64));
            assert!(MaxRows::SIZE >= WideRow::SIZE && MaxRows::SIZE.is_multiple_of(WideRow::SIZE));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        if n_rows == 0 {
            return;
        }
        if const { Out::SIZE >= 512 } {
            let waves = (n_rows + Row128::SIZE - 1) / Row128::SIZE;
            let w_dm = Self::load_wide_w(device, weight, layer);
            Self::run_wide_waves(device, x, waves, out, |dev, wave, x_trf, o| {
                Self::contract_wide(dev, wave, &w_dm, x_trf, scale, o);
            });
            drop(w_dm);
            return;
        }
        type BCl = m![WideRow / 128];
        type Sl<I> = m![WideRow % 128 / 64, I / 32 # 128];
        type RedSl<O> = m![WideRow % 128 / 64, 1 # (16 / (O / 64)), O / 64, WideRow % 64 / 8];
        type XTile<I, C> = DmTensor<bf16, C, BCl, Sl<I>, m![WideRow % 64, I % 32]>;
        let waves = (n_rows + WideRow::SIZE - 1) / WideRow::SIZE;
        let w_dm: DmTensor<bf16, Chips, BCl, Sl<In>, m![Out, In % 32]> = weight
            .view()
            .tile::<m![Layers], 1, m![Layers = 1 # Layers, In / 32, Out, In % 32]>(layer)
            .to_dm(&mut device.tdma);
        let x_w = unsafe { x.view().reshape::<Chips, m![MaxRows / 256, WideRow, In]>() };
        let (mut x_a, mut x_b) = (XTile::<In, Chips>::new(), XTile::<In, Chips>::new());
        let load_x = |dev: &mut Device, wave: usize, dst: &mut XTile<In, Chips>| {
            x_w.clone()
                .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 # (MaxRows / 256), WideRow, In]>(
                    wave,
                )
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        let run_w = |dev: &mut Device,
                     wave: usize,
                     xd: &XTile<In, Chips>,
                     out: &mut HbmTensor<f32, Chips, m![MaxRows, Out]>| {
            let x_trf: TrfTensor<
                bf16,
                Chips,
                BCl,
                Sl<In>,
                m![WideRow % 8],
                m![WideRow % 64 / 8, In % 32],
            > = dev
                .sub
                .begin(xd.view())
                .fetch::<m![WideRow % 8, WideRow % 64 / 8, In % 32 / 16], m![In % 16]>()
                .collect::<m![WideRow % 8, WideRow % 64 / 8, In % 32 / 16], m![In % 16]>()
                .to_trf();
            let y_dm: DmTensor<f32, Chips, BCl, RedSl<Out>, m![WideRow % 8, Out % 64]> = dev
                .main
                .begin(w_dm.view())
                .fetch::<m![Out, In % 32 / 16], m![In % 16]>()
                .collect::<m![Out, In % 32 / 16], m![In % 16]>()
                .contract_outer::<m![Out, WideRow % 64 / 8], m![In % 32], _, _, _>(&x_trf)
                .contract_packet::<m![1]>()
                .contract_time::<m![Out, WideRow % 64 / 8]>()
                .contract_lane::<m![Out, WideRow % 64 / 8], m![WideRow % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<RedSl<Out>, m![Out % 64]>(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Out % 64, WideRow % 8 / 4], m![WideRow % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
                .vector_widen_concat::<m![Out % 64], m![WideRow % 8]>()
                .vector_final()
                .transpose::<m![Out % 64 / 2, WideRow % 8], m![Out % 2 # 8]>()
                .commit_trim::<m![Out % 2]>()
                .commit();
            drop(x_trf);
            y_dm.view().to_hbm_view(
                &mut dev.tdma,
                unsafe { out.view_mut().reshape::<Chips, m![MaxRows / 256, WideRow, Out]>() }
                    .tile::<m![MaxRows / 256], 1, m![MaxRows / 256 = 1 #{!} (MaxRows / 256), WideRow, Out]>(
                        wave,
                    ),
            );
        };
        load_x(device, 0, &mut x_a);
        for pair in 0..(waves / 2) {
            let (w0, w1) = (pair * 2, pair * 2 + 1);
            load_x(device, w1, &mut x_b);
            run_w(device, w0, &x_a, out);
            if w1 + 1 < waves {
                load_x(device, w1 + 1, &mut x_a);
            }
            run_w(device, w1, &x_b, out);
        }
        if waves % 2 == 1 {
            run_w(device, waves - 1, &x_a, out);
        }
        drop(w_dm);
    }

    /// Runs two wide (`Out >= 512`) BF16 projections sharing one `(x_a, x_b)` load and `x_trf` fill.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_pair<Layers: AxisName>(
        &self,
        device: &mut Device,
        w1: &Bf16Weight<Layers, In, Out, Chips>,
        w2: &Bf16Weight<Layers, In, Out, Chips>,
        layer: usize,
        x: &Bf16Rows<MaxRows, In, Chips>,
        live: &Value<Chips>,
        scale1: f32,
        scale2: f32,
        out1: &mut HbmTensor<f32, Chips, m![MaxRows, Out]>,
        out2: &mut HbmTensor<f32, Chips, m![MaxRows, Out]>,
    ) {
        const {
            assert!(In::SIZE >= 1024 && In::SIZE <= 128 * 32 && In::SIZE.is_multiple_of(1024));
            assert!(Out::SIZE >= 512 && Out::SIZE <= 1024 && Out::SIZE.is_multiple_of(64));
            assert!(MaxRows::SIZE >= Row128::SIZE && MaxRows::SIZE.is_multiple_of(Row128::SIZE));
        }
        let n_rows = live.extent::<m![MaxRows]>();
        let waves = (n_rows + Row128::SIZE - 1) / Row128::SIZE;
        if waves == 0 {
            return;
        }
        let x_w = unsafe { x.view().reshape::<Chips, m![MaxRows / 128, Row128, In]>() };
        let (mut x_a, mut x_b) = (
            WideXTile::<In, Out, Chips>::new(),
            WideXTile::<In, Out, Chips>::new(),
        );
        let load_x = |dev: &mut Device, wave: usize, dst: &mut WideXTile<In, Out, Chips>| {
            x_w.clone()
                .tile::<m![MaxRows / 128], 1, m![MaxRows / 128 = 1 # (MaxRows / 128), Row128, In]>(
                    wave,
                )
                .to_dm_view(&mut dev.tdma, dst.view_mut());
        };
        load_x(device, 0, &mut x_a);
        let t0 = Self::load_wide_trf(device, &x_a);
        let w1_dm = Self::load_wide_w(device, w1, layer);
        let w2_dm = Self::load_wide_w(device, w2, layer);
        Self::contract_wide(device, 0, &w1_dm, &t0, scale1, out1);
        if waves > 1 {
            load_x(device, 1, &mut x_b);
        }
        Self::contract_wide(device, 0, &w2_dm, &t0, scale2, out2);
        drop(t0);
        for w in 1..waves {
            let cur = if w % 2 == 1 {
                if w + 1 < waves {
                    load_x(device, w + 1, &mut x_a);
                }
                Self::load_wide_trf(device, &x_b)
            } else {
                if w + 1 < waves {
                    load_x(device, w + 1, &mut x_b);
                }
                Self::load_wide_trf(device, &x_a)
            };
            Self::contract_wide(device, w, &w1_dm, &cur, scale1, out1);
            Self::contract_wide(device, w, &w2_dm, &cur, scale2, out2);
            drop(cur);
        }
        drop(w1_dm);
        drop(w2_dm);
    }
}
