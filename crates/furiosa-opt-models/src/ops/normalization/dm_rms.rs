//! Zero-TDMA-contention DM-resident RMSNorm + FP8 quantize (`entry_norm`, `post_norm`, `next_norm`).
//! - `Begin<()>` pre-loads the 8 KB norm gain BEFORE the following weight slab enters TDMA so
//!   `post_norm` runs 100% in parallel with `gu_slab` on `main`+`sub` with ZERO TDMA!
//! - `C0 = 8` uses ALL `256/256` slices (`1` row/slice, `1 # 8` scales = 32 B aligned).
//! - `live > 128` (`P1024`) uses R2's fast HBM `quantize_residual_2cl_kchunk` (zero `ParallelMemSet`).

use furiosa_opt_std::prelude::*;

use super::rms_norm::{
    Lanes, RmsNorm, Root, Squares, quantize_norm_tiles, quantize_residual_2cl_kchunk,
};
use crate::ops::linear::rows::dm::{DmHalf2, DmLane8, DmParts, DmQuantized, DmRowGrp8, DmRows};
use crate::ops::linear::rows::{KChunk, Quantized, QuantizedRows};
use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::form::Weight;
use crate::tensor::memory::Dm;
use crate::{Begin, Module, Op};

#[derive(Clone, Debug)]
struct NormC0Rows<const N: usize>;

impl<const N: usize> AxisName for NormC0Rows<N> {
    const NAME: Ident = Ident::new("DmNormC0Rows");
    const SIZE: usize = N;
}

#[derive(Clone, Debug)]
struct NormC0Halves<const N: usize>;

impl<const N: usize> AxisName for NormC0Halves<N> {
    const NAME: Ident = Ident::new("DmNormC0Halves");
    const SIZE: usize = if N >= 128 { 2 } else { 1 };
}

#[derive(Clone, Debug)]
struct NormC0Span<const N: usize>;

impl<const N: usize> AxisName for NormC0Span<N> {
    const NAME: Ident = Ident::new("DmNormC0Span");
    const SIZE: usize = if N >= 64 { 64 } else { N };
}

/// Pre-loaded 8 KB norm gain (`256 B/slice`) loaded before the following weight slab enters TDMA.
pub struct NormGainDm<Width: AxisName, const P: usize, Chips: M = m![1]>(
    pub  DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, Width / ({ Symbol<KChunk<Width, P>> })],
        m![Width % ({ Symbol<KChunk<Width, P>> })],
    >,
);

impl<Width: AxisName, const EPSILON: usize, const P: usize, Chips: M> !Op<Begin<()>>
    for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>, P>
{
}

impl<
    Width: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<Begin<()>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>, P>
{
    type Output = (NormGainDm<Width, P, Chips>, ());

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        _: Begin<()>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Tdma | Context::Main | Context::Sub),
                "NormGainDm prefetch executes on Tdma, Main, or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "NormGainDm prefetch requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "NormGainDm prefetch requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
        }
        type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
        let w_dm: DmTensor<
            bf16,
            Chips,
            m![2],
            m![DmRowGrp8, Width / ({ Kc<Width, P> })],
            m![Width % ({ Kc<Width, P> })],
        > = self.0.weight().tensor().to_dm(&mut device.tdma);
        (NormGainDm(w_dm), ())
    }
}

impl<Width: AxisName, const EPSILON: usize, const P: usize, Chips: M, PlainEnvArg: PlainEnv>
    Module<Begin<()>, PlainEnvArg, &mut ()>
    for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>, P>
{
    type Output = (NormGainDm<Width, P, Chips>, ());

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Begin<()>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Tdma }, { Transfer::Tdma }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

pub struct EntryStaged<R: AxisName, Width: AxisName, const P: usize, Chips: M = m![1]> {
    res: DmRows<R, Width, P, Chips>,
    w: NormGainDm<Width, P, Chips>,
}

impl<'a, Width: AxisName, R: AxisName, const EPSILON: usize, const P: usize, Chips: M>
    !Op<Begin<(&'a HbmTensor<bf16, Chips, m![R, Width]>, usize)>>
    for Quantized<Dm<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>>, P>
{
}

impl<
    'a,
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        Begin<(&'a HbmTensor<bf16, Chips, m![R, Width]>, usize)>,
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Quantized<Dm<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>>, P>
{
    type Output = (EntryStaged<R, Width, P, Chips>, ());

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        Begin((x, live)): Begin<(&'a HbmTensor<bf16, Chips, m![R, Width]>, usize)>,
    ) -> Self::Output {
        type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
        const {
            assert!(
                matches!(CONTEXT, Context::Tdma | Context::Main | Context::Sub),
                "Quantized<Dm<RmsNorm>> staging executes on Tdma, Main, or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Quantized<Dm<RmsNorm>> staging requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "Quantized<Dm<RmsNorm>> staging requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
            assert!(P == 32);
            assert!(R::SIZE.is_multiple_of(256));
            assert!(Width::SIZE.is_multiple_of(P));
            assert!(KChunk::<Width, P>::SIZE.is_multiple_of(16));
        }
        let w_hbm = self.0.0.weight().tensor();
        let w_dm = NormGainDm(w_hbm.to_dm(&mut device.tdma));
        let mut hbm: HbmTensor<bf16, Chips, m![R, Width]> = HbmTensor::new();
        let dm: DmTensor<
            bf16,
            Chips,
            m![2],
            m![DmRowGrp8, Width / ({ Kc<Width, P> })],
            m![DmHalf2, DmLane8, Width % ({ Kc<Width, P> })],
        > = if live <= 8 {
            type Cr = Symbol<NormC0Rows<8>>;
            let mut d: DmTensor<
                bf16,
                Chips,
                m![2],
                m![DmRowGrp8, Width / ({ Kc<Width, P> })],
                m![DmHalf2, DmLane8, Width % ({ Kc<Width, P> })],
            > = DmTensor::new();
            // SAFETY: `8 # R` loads rows `0..8` into `DmRowGrp8` (1 row/slice = 256/256 slices).
            let dst = unsafe {
                d.view_mut()
                    .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, Width % ({ Kc<Width, P> })]>(0)
                    .reshape::<Chips, m![2], m![{ Cr }, Width / ({ Kc<Width, P> })], m![DmHalf2 = 1 #{!} DmHalf2, 1 # DmLane8, Width % ({ Kc<Width, P> })]>()
            };
            unsafe { x.view().reshape::<Chips, m![{ Cr } # R, Width]>() }
                .to_dm_view(&mut device.tdma, dst);
            d
        } else if live <= 32 {
            type Cr = Symbol<NormC0Rows<32>>;
            type Cs = Symbol<NormC0Span<32>>;
            let mut d: DmTensor<
                bf16,
                Chips,
                m![2],
                m![DmRowGrp8, Width / ({ Kc<Width, P> })],
                m![DmHalf2, DmLane8, Width % ({ Kc<Width, P> })],
            > = DmTensor::new();
            let dst = unsafe {
                d.view_mut().reshape::<
                    Chips,
                    m![2],
                    m![{ Cr } % ({ Cs }) / 8 # DmRowGrp8, Width / ({ Kc<Width, P> })],
                    m![{ Cr } / ({ Cs }) # DmHalf2, { Cr } % 8, Width % ({ Kc<Width, P> })],
                >()
            };
            unsafe { x.view().reshape::<Chips, m![{ Cr } # R, Width]>() }
                .to_dm_view(&mut device.tdma, dst);
            d
        } else if live <= 64 {
            type Cr = Symbol<NormC0Rows<64>>;
            type Cs = Symbol<NormC0Span<64>>;
            let mut d: DmTensor<
                bf16,
                Chips,
                m![2],
                m![DmRowGrp8, Width / ({ Kc<Width, P> })],
                m![DmHalf2, DmLane8, Width % ({ Kc<Width, P> })],
            > = DmTensor::new();
            let dst = unsafe {
                d.view_mut().reshape::<
                    Chips,
                    m![2],
                    m![{ Cr } % ({ Cs }) / 8 # DmRowGrp8, Width / ({ Kc<Width, P> })],
                    m![{ Cr } / ({ Cs }) # DmHalf2, { Cr } % 8, Width % ({ Kc<Width, P> })],
                >()
            };
            unsafe { x.view().reshape::<Chips, m![{ Cr } # R, Width]>() }
                .to_dm_view(&mut device.tdma, dst);
            d
        } else if live <= 128 {
            type Cr = Symbol<NormC0Rows<128>>;
            type Cs = Symbol<NormC0Span<128>>;
            let loaded: DmTensor<
                bf16,
                Chips,
                m![2],
                m![{ Cr } % ({ Cs }) / 8, Width / ({ Kc<Width, P> })],
                m![{ Cr } / ({ Cs }), { Cr } % 8, Width % ({ Kc<Width, P> })],
            > = unsafe { x.view().reshape::<Chips, m![{ Cr } # R, Width]>() }
                .to_dm(&mut device.tdma);
            unsafe { loaded.reshape() }
        } else {
            x.view().to_hbm_view(&mut device.tdma, hbm.view_mut());
            DmTensor::new()
        };
        (
            EntryStaged {
                res: DmRows { dm, hbm },
                w: w_dm,
            },
            (),
        )
    }
}

impl<
    'a,
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    PlainEnvArg: PlainEnv,
> Module<Begin<(&'a HbmTensor<bf16, Chips, m![R, Width]>, usize)>, PlainEnvArg, &mut ()>
    for Quantized<Dm<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>>, P>
{
    type Output = (EntryStaged<R, Width, P, Chips>, ());

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Begin<(&'a HbmTensor<bf16, Chips, m![R, Width]>, usize)>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Tdma }, { Transfer::Tdma }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}

impl<'a, Width: AxisName, R: AxisName, const EPSILON: usize, const P: usize, Chips: M>
    !Op<(
        &'a HbmTensor<bf16, Chips, m![R, Width]>,
        EntryStaged<R, Width, P, Chips>,
        usize,
    )> for Quantized<Dm<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>>, P>
{
}

impl<
    'a,
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &'a HbmTensor<bf16, Chips, m![R, Width]>,
            EntryStaged<R, Width, P, Chips>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Quantized<Dm<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>>, P>
{
    type Output = (DmRows<R, Width, P, Chips>, DmQuantized<R, Width, P, Chips>);

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (x, staged, live): (
            &'a HbmTensor<bf16, Chips, m![R, Width]>,
            EntryStaged<R, Width, P, Chips>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Quantized<Dm<RmsNorm>> executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Quantized<Dm<RmsNorm>> requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "Quantized<Dm<RmsNorm>> requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
        }
        let mut out_q = DmQuantized::<R, Width, P, Chips> {
            codes: DmTensor::new(),
            scales: DmTensor::new(),
            hbm: QuantizedRows {
                codes: HbmTensor::new(),
                scales: HbmTensor::new(),
            },
        };
        if live <= 8 {
            norm_quant_c0_8::<Width, R, EPSILON, P, Chips>(
                device,
                &staged.res.dm,
                &staged.w,
                &mut out_q,
            );
        } else if live <= 32 {
            norm_quant_c0::<Width, R, EPSILON, P, Chips, 32>(
                device,
                &staged.res.dm,
                &staged.w,
                &mut out_q,
            );
        } else if live <= 64 {
            norm_quant_c0::<Width, R, EPSILON, P, Chips, 64>(
                device,
                &staged.res.dm,
                &staged.w,
                &mut out_q,
            );
        } else if live <= 128 {
            norm_quant_c0::<Width, R, EPSILON, P, Chips, 128>(
                device,
                &staged.res.dm,
                &staged.w,
                &mut out_q,
            );
        } else {
            let live_tiles = (live + 127) / 128;
            let q = quantize_norm_tiles::<bf16, Width, R, EPSILON, P, Chips>(
                device,
                self.0.0.weight().tensor(),
                x,
                Some(live_tiles),
            );
            q.codes
                .view()
                .to_hbm_view(&mut device.tdma, out_q.hbm.codes.view_mut());
            q.scales
                .view()
                .to_hbm_view(&mut device.tdma, out_q.hbm.scales.view_mut());
        }
        (staged.res, out_q)
    }
}

impl<
    'a,
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &'a HbmTensor<bf16, Chips, m![R, Width]>,
            EntryStaged<R, Width, P, Chips>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for Quantized<Dm<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>>, P>
{
    type Output = (DmRows<R, Width, P, Chips>, DmQuantized<R, Width, P, Chips>);

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &'a HbmTensor<bf16, Chips, m![R, Width]>,
            EntryStaged<R, Width, P, Chips>,
            usize,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

/// Entry norm: loads `x` into DM (`live <= 128`) or runs fast HBM tiles (`live > 128`).
impl<Width: AxisName, R: AxisName, const EPSILON: usize, const P: usize, Chips: M>
    !Op<(&HbmTensor<bf16, Chips, m![R, Width]>, usize)>
    for Quantized<Dm<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>>, P>
{
}

impl<
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<(&HbmTensor<bf16, Chips, m![R, Width]>, usize), Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for Quantized<Dm<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>>, P>
{
    type Output = (DmRows<R, Width, P, Chips>, DmQuantized<R, Width, P, Chips>);

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (x, live): (&HbmTensor<bf16, Chips, m![R, Width]>, usize),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Quantized<Dm<RmsNorm>> executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Quantized<Dm<RmsNorm>> requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "Quantized<Dm<RmsNorm>> requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
        }
        let (staged, ()) = Module::forward(
            self,
            device,
            <Method<{ Context::Tdma }, { Transfer::Tdma }, { Quant::Inherit }>>::default(),
            &mut *state,
            Begin((x, live)),
        );
        Module::forward(self, device, method, state, (x, staged, live))
    }
}

impl<
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    PlainEnvArg: PlainEnv,
> Module<(&HbmTensor<bf16, Chips, m![R, Width]>, usize), PlainEnvArg, &mut ()>
    for Quantized<Dm<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>>, P>
{
    type Output = (DmRows<R, Width, P, Chips>, DmQuantized<R, Width, P, Chips>);

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (&HbmTensor<bf16, Chips, m![R, Width]>, usize),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

/// Zero-TDMA residual add + RMSNorm + FP8 quantize using pre-loaded `NormGainDm` (`post_norm`).
impl<Width: AxisName, R: AxisName, const EPSILON: usize, const P: usize, Chips: M>
    !Op<(
        &DmRows<R, Width, P, Chips>,
        &DmRows<R, Width, P, Chips>,
        &NormGainDm<Width, P, Chips>,
        usize,
    )> for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>, P>
{
}

impl<
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &DmRows<R, Width, P, Chips>,
            &DmRows<R, Width, P, Chips>,
            &NormGainDm<Width, P, Chips>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>, P>
{
    type Output = (DmRows<R, Width, P, Chips>, DmQuantized<R, Width, P, Chips>);

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (residual, branch, w_dm, live): (
            &DmRows<R, Width, P, Chips>,
            &DmRows<R, Width, P, Chips>,
            &NormGainDm<Width, P, Chips>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Quantized<RmsNorm> DM residual executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Quantized<RmsNorm> DM residual requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "Quantized<RmsNorm> DM residual requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
            assert!(P == 32);
            assert!(R::SIZE.is_multiple_of(256));
            assert!(Width::SIZE.is_multiple_of(P));
            assert!(KChunk::<Width, P>::SIZE.is_multiple_of(16));
        }
        let mut updated = DmRows::<R, Width, P, Chips> {
            dm: DmTensor::new(),
            hbm: HbmTensor::new(),
        };
        let mut out_q = DmQuantized::<R, Width, P, Chips> {
            codes: DmTensor::new(),
            scales: DmTensor::new(),
            hbm: QuantizedRows {
                codes: HbmTensor::new(),
                scales: HbmTensor::new(),
            },
        };
        if live <= 8 {
            residual_add_c0_8::<Width, P, Chips>(device, &residual.dm, &branch.dm, &mut updated.dm);
            norm_quant_c0_8::<Width, R, EPSILON, P, Chips>(device, &updated.dm, w_dm, &mut out_q);
        } else if live <= 32 {
            residual_add_c0::<Width, P, Chips, 32>(
                device,
                &residual.dm,
                &branch.dm,
                &mut updated.dm,
            );
            norm_quant_c0::<Width, R, EPSILON, P, Chips, 32>(device, &updated.dm, w_dm, &mut out_q);
        } else if live <= 64 {
            residual_add_c0::<Width, P, Chips, 64>(
                device,
                &residual.dm,
                &branch.dm,
                &mut updated.dm,
            );
            norm_quant_c0::<Width, R, EPSILON, P, Chips, 64>(device, &updated.dm, w_dm, &mut out_q);
        } else if live <= 128 {
            residual_add_c0::<Width, P, Chips, 128>(
                device,
                &residual.dm,
                &branch.dm,
                &mut updated.dm,
            );
            norm_quant_c0::<Width, R, EPSILON, P, Chips, 128>(
                device,
                &updated.dm,
                w_dm,
                &mut out_q,
            );
        } else {
            let live_tiles256 = (live + 255) / 256;
            quantize_residual_2cl_kchunk::<Width, R, EPSILON, P, Chips>(
                device,
                self.0.weight().tensor(),
                &residual.hbm,
                &branch.hbm,
                live_tiles256,
                &mut updated.hbm,
                &mut out_q.hbm.codes,
                &mut out_q.hbm.scales,
            );
        }
        (updated, out_q)
    }
}

impl<
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &DmRows<R, Width, P, Chips>,
            &DmRows<R, Width, P, Chips>,
            &NormGainDm<Width, P, Chips>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>, P>
{
    type Output = (DmRows<R, Width, P, Chips>, DmQuantized<R, Width, P, Chips>);

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &DmRows<R, Width, P, Chips>,
            &DmRows<R, Width, P, Chips>,
            &NormGainDm<Width, P, Chips>,
            usize,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Noop }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

/// Convenience overload for `next_norm` (loads `w_dm` internally).
impl<Width: AxisName, R: AxisName, const EPSILON: usize, const P: usize, Chips: M>
    !Op<(
        &DmRows<R, Width, P, Chips>,
        &DmRows<R, Width, P, Chips>,
        usize,
    )> for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>, P>
{
}

impl<
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &DmRows<R, Width, P, Chips>,
            &DmRows<R, Width, P, Chips>,
            usize,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>, P>
{
    type Output = (DmRows<R, Width, P, Chips>, DmQuantized<R, Width, P, Chips>);

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (residual, branch, live): (
            &DmRows<R, Width, P, Chips>,
            &DmRows<R, Width, P, Chips>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Quantized<RmsNorm> DM residual executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Quantized<RmsNorm> DM residual requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16 | Quant::Fp8),
                "Quantized<RmsNorm> DM residual requires Quant::Inherit, Quant::Bf16, or Quant::Fp8"
            );
        }
        let (w_dm, ()) = Module::forward(
            self,
            device,
            <Method<{ Context::Tdma }, { Transfer::Tdma }, { Quant::Inherit }>>::default(),
            &mut *state,
            Begin(()),
        );
        Module::forward(self, device, method, state, (residual, branch, &w_dm, live))
    }
}

impl<
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    PlainEnvArg: PlainEnv,
>
    Module<
        (
            &DmRows<R, Width, P, Chips>,
            &DmRows<R, Width, P, Chips>,
            usize,
        ),
        PlainEnvArg,
        &mut (),
    > for Quantized<RmsNorm<Width, EPSILON, Chips, Weight<m![Width], Chips>>, P>
{
    type Output = (DmRows<R, Width, P, Chips>, DmQuantized<R, Width, P, Chips>);

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &DmRows<R, Width, P, Chips>,
            &DmRows<R, Width, P, Chips>,
            usize,
        ),
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
    }
}

fn gain_vrf<Width: AxisName, const P: usize, Chips: M, Sl: M>(
    device: &mut Device,
    w_dm: &NormGainDm<Width, P, Chips>,
) -> (
    VrfTensor<f32, Chips, m![2], Sl, m![Width % ({ Symbol<KChunk<Width, P>> })]>,
    VrfTensor<f32, Chips, m![2], Sl, m![Width % ({ Symbol<KChunk<Width, P>> })]>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    // SAFETY: `w_dm` is broadcast across `DmRowGrp8` so any `Sl` with `<= 8` row groups matches.
    let w_v = unsafe {
        w_dm.0
            .view()
            .reshape::<Chips, m![2], Sl, m![Width % ({ Kc<Width, P> })]>()
    };
    let weight = device
        .sub
        .begin(w_v.clone())
        .fetch::<m![Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .to_vrf();
    let abs_weight = device
        .sub
        .begin(w_v)
        .fetch::<m![Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
        .vector_final()
        .to_vrf();
    (weight, abs_weight)
}

fn norm_quant_c0_8<Width: AxisName, R: AxisName, const EPSILON: usize, const P: usize, Chips: M>(
    device: &mut Device,
    sum_dm: &DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, Width / ({ Symbol<KChunk<Width, P>> })],
        m![DmHalf2, DmLane8, Width % ({ Symbol<KChunk<Width, P>> })],
    >,
    w_dm: &NormGainDm<Width, P, Chips>,
    out_q: &mut DmQuantized<R, Width, P, Chips>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Sl<W0, const P0: usize> = m![DmRowGrp8, W0 / ({ Kc<W0, P0> })];
    type CpSl<const P0: usize> = m![DmRowGrp8, { Symbol<DmParts<P0>> }];
    type L8<W0, const P0: usize> = Lanes<
        m![1, W0 % ({ Kc<W0, P0> }) / 8],
        m![W0 % 8],
        m![1, W0 % ({ Kc<W0, P0> }) / 4],
        m![W0 % 4],
        m![1, W0 % ({ Kc<W0, P0> }) / 16],
        m![W0 % 16],
        m![W0 % 8 # 16],
    >;
    let (weight, abs_weight) = gain_vrf::<Width, P, Chips, Sl<Width, P>>(device, w_dm);
    // SAFETY: half 0, lane 0 (`1 # 8`) holds 1 row/slice across all 256/256 slices.
    let sum_v = unsafe {
        sum_dm
            .view()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8, Width % ({ Kc<Width, P> })]>(
                0,
            )
            .reshape::<
                Chips,
                m![2],
                Sl<Width, P>,
                m![DmHalf2 = 1 # DmHalf2, 1 # DmLane8, Width % ({ Kc<Width, P> })],
            >()
    };
    let mean: DmTensor<f32, Chips, m![2], CpSl<P>, m![1, 1 # 8]> =
        Squares::<L8<Width, P>, Width, m![1], m![Width / ({ Kc<Width, P> })], EPSILON>::of(
            &mut device.main,
            sum_v.clone(),
        )
        .vector_inter_slice_reduce::<CpSl<P>, m![1]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: every KChunk slice holds identical mean square per row.
    let mean_tile: DmTensor<f32, Chips, m![2], Sl<Width, P>, m![1, 1 # 8]> =
        unsafe { mean.reshape() };
    let inverse = Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean_tile.view(), |sq| sq)
        .to_vrf::<m![1, 1 # 8]>();
    drop(mean_tile);

    let max_xw: DmTensor<f32, Chips, m![2], CpSl<P>, m![1, 1 # 8]> = device
        .main
        .begin(sum_v.clone())
        .fetch::<m![1, Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![1, Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
        .vector_narrow_split::<m![1, Width % ({ Kc<Width, P> }) / 4], m![Width % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &abs_weight)
        .vector_intra_slice_reduce::<Width, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<CpSl<P>, m![1]>(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: every KChunk slice holds identical max weighted magnitude per row.
    let max_xw_tile: DmTensor<f32, Chips, m![2], Sl<Width, P>, m![1, 1 # 8]> =
        unsafe { max_xw.reshape() };
    let sc_dst = unsafe {
        out_q
            .scales
            .view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8]>(0)
            .reshape::<Chips, m![2], Sl<Width, P>, m![DmHalf2 = 1 #{!} DmHalf2, 1 # 8]>()
    };
    device
        .main
        .begin(max_xw_tile.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_div(448.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit_view(sc_dst);
    drop(max_xw_tile);
    let sc_read = unsafe {
        out_q
            .scales
            .view()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8]>(0)
            .reshape::<Chips, m![2], Sl<Width, P>, m![DmHalf2 = 1 # DmHalf2, 1 # 8]>()
    };
    let combined_vrf: VrfTensor<f32, Chips, m![2], Sl<Width, P>, m![1, 1 # 8]> = device
        .sub
        .begin(sc_read)
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, &inverse)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    drop(inverse);
    let codes_dst = unsafe {
        out_q
            .codes
            .view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, Width % ({ Kc<Width, P> })]>(
                0,
            )
            .reshape::<
                Chips,
                m![2],
                Sl<Width, P>,
                m![DmHalf2 = 1 #{!} DmHalf2, 1 # DmLane8, Width % ({ Kc<Width, P> })],
            >()
    };
    device
        .main
        .begin(sum_v)
        .fetch::<m![1, Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![1, Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![1, Width % ({ Kc<Width, P> }) / 4], m![Width % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weight)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &combined_vrf)
        .vector_widen_concat::<m![1, Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![Width % 8 # 32]>()
        .commit_trim::<m![Width % 8]>()
        .commit_view(codes_dst);
}

fn norm_quant_c0<
    Width: AxisName,
    R: AxisName,
    const EPSILON: usize,
    const P: usize,
    Chips: M,
    const C0: usize,
>(
    device: &mut Device,
    sum_dm: &DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, Width / ({ Symbol<KChunk<Width, P>> })],
        m![DmHalf2, DmLane8, Width % ({ Symbol<KChunk<Width, P>> })],
    >,
    w_dm: &NormGainDm<Width, P, Chips>,
    out_q: &mut DmQuantized<R, Width, P, Chips>,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Cr<const N: usize> = Symbol<NormC0Rows<N>>;
    type Ch<const N: usize> = Symbol<NormC0Halves<N>>;
    type Cs<const N: usize> = Symbol<NormC0Span<N>>;
    type Sl<W0, const N: usize, const P0: usize> =
        m![{ Cr<N> } % ({ Cs<N> }) / 8 # DmRowGrp8, W0 / ({ Kc<W0, P0> })];
    type CpSl<const N: usize, const P0: usize> =
        m![{ Cr<N> } % ({ Cs<N> }) / 8 # DmRowGrp8, { Symbol<DmParts<P0>> }];
    type RowE<const N: usize> = m![{ Ch<N> }, DmLane8];
    type L<const N: usize, W0, const P0: usize> = Lanes<
        m![{ Ch<N> }, DmLane8, W0 % ({ Kc<W0, P0> }) / 8],
        m![W0 % 8],
        m![{ Ch<N> }, DmLane8, W0 % ({ Kc<W0, P0> }) / 4],
        m![W0 % 4],
        m![{ Ch<N> }, DmLane8, W0 % ({ Kc<W0, P0> }) / 16],
        m![W0 % 16],
        m![W0 % 8 # 16],
    >;
    let (weight, abs_weight) = gain_vrf::<Width, P, Chips, Sl<Width, C0, P>>(device, w_dm);
    // SAFETY: `sum_dm` holds `C0` rows laid out as `[C0Halves # 2, C0 % C0Span / 8 # 8, 8, W]`.
    let sum_v = unsafe {
        sum_dm.view().reshape::<
            Chips,
            m![2],
            Sl<Width, C0, P>,
            m![{ Ch<C0> } # DmHalf2, DmLane8, Width % ({ Kc<Width, P> })],
        >()
    };
    let mean: DmTensor<f32, Chips, m![2], CpSl<C0, P>, m![{ Ch<C0> }, DmLane8, 1 # 8]> =
        Squares::<L<C0, Width, P>, Width, RowE<C0>, m![Width / ({ Kc<Width, P> })], EPSILON>::of(
            &mut device.main,
            sum_v.clone(),
        )
        .vector_inter_slice_reduce::<CpSl<C0, P>, RowE<C0>>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: every KChunk slice holds identical mean square per row.
    let mean_tile: DmTensor<f32, Chips, m![2], Sl<Width, C0, P>, m![{ Ch<C0> }, DmLane8, 1 # 8]> =
        unsafe { mean.reshape() };
    let inverse = Root::<RowE<C0>, m![1 # 8]>::of(&mut device.sub, mean_tile.view(), |sq| sq)
        .to_vrf::<m![{ Ch<C0> }, DmLane8, 1 # 8]>();
    drop(mean_tile);

    let max_xw: DmTensor<f32, Chips, m![2], CpSl<C0, P>, m![{ Ch<C0> }, DmLane8, 1 # 8]> = device
        .main
        .begin(sum_v.clone())
        .fetch::<m![{ Ch<C0> }, DmLane8, Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Ch<C0> }, DmLane8, Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
        .vector_narrow_split::<m![{ Ch<C0> }, DmLane8, Width % ({ Kc<Width, P> }) / 4], m![Width % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &abs_weight)
        .vector_intra_slice_reduce::<Width, RowE<C0>, m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<CpSl<C0, P>, RowE<C0>>(InterSliceReduceOpF32::Max)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: every KChunk slice holds identical max weighted magnitude per row.
    let max_xw_tile: DmTensor<f32, Chips, m![2], Sl<Width, C0, P>, m![{ Ch<C0> }, DmLane8, 1 # 8]> =
        unsafe { max_xw.reshape() };
    let row_scale_dm: DmTensor<
        f32,
        Chips,
        m![2],
        Sl<Width, C0, P>,
        m![{ Ch<C0> }, DmLane8, 1 # 8],
    > = device
        .main
        .begin(max_xw_tile.view())
        .fetch::<RowE<C0>, m![1 # 8]>()
        .collect::<RowE<C0>, m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_div(448.0_f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    drop(max_xw_tile);
    let combined_vrf: VrfTensor<
        f32,
        Chips,
        m![2],
        Sl<Width, C0, P>,
        m![{ Ch<C0> }, DmLane8, 1 # 8],
    > = device
        .sub
        .begin(row_scale_dm.view())
        .fetch::<RowE<C0>, m![1 # 8]>()
        .collect::<RowE<C0>, m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div_with_mode(BinaryArgMode::Mode10, &inverse)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    drop(inverse);
    let codes_dst = unsafe {
        out_q.codes.view_mut().reshape::<
            Chips,
            m![2],
            Sl<Width, C0, P>,
            m![{ Ch<C0> } # DmHalf2, DmLane8, Width % ({ Kc<Width, P> })],
        >()
    };
    device
        .main
        .begin(sum_v)
        .fetch::<m![{ Ch<C0> }, DmLane8, Width % ({ Kc<Width, P> }) / 16], m![Width % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Ch<C0> }, DmLane8, Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Ch<C0> }, DmLane8, Width % ({ Kc<Width, P> }) / 4], m![Width % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weight)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &combined_vrf)
        .vector_widen_concat::<m![{ Ch<C0> }, DmLane8, Width % ({ Kc<Width, P> }) / 8], m![Width % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![Width % 8 # 32]>()
        .commit_trim::<m![Width % 8]>()
        .commit_view(codes_dst);
    drop(combined_vrf);
    // SAFETY: `Sl` and `CpSl` share the same 256 slices per cluster.
    let sc_cp: DmTensor<f32, Chips, m![2], CpSl<C0, P>, m![{ Ch<C0> }, DmLane8, 1 # 8]> =
        unsafe { row_scale_dm.reshape() };
    let scales_dst = unsafe {
        out_q
            .scales
            .view_mut()
            .reshape::<Chips, m![2], CpSl<C0, P>, m![{ Ch<C0> } # DmHalf2, DmLane8]>()
    };
    device
        .main
        .begin(sc_cp.view())
        .fetch::<RowE<C0>, m![1 # 8]>()
        .collect::<RowE<C0>, m![1 # 8]>()
        .transpose::<m![{ Ch<C0> }, DmLane8 / 2], m![DmLane8 % 2 # 8]>()
        .commit_trim::<m![DmLane8 % 2]>()
        .commit_view(scales_dst);
}

pub(crate) fn residual_add_c0_8<Width: AxisName, const P: usize, Chips: M>(
    device: &mut Device,
    res_dm: &DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, Width / ({ Symbol<KChunk<Width, P>> })],
        m![DmHalf2, DmLane8, Width % ({ Symbol<KChunk<Width, P>> })],
    >,
    br_dm: &DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, Width / ({ Symbol<KChunk<Width, P>> })],
        m![DmHalf2, DmLane8, Width % ({ Symbol<KChunk<Width, P>> })],
    >,
    upd_dm: &mut DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, Width / ({ Symbol<KChunk<Width, P>> })],
        m![DmHalf2, DmLane8, Width % ({ Symbol<KChunk<Width, P>> })],
    >,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Sl<W0, const P0: usize> = m![DmRowGrp8, W0 / ({ Kc<W0, P0> })];
    axes![Summand = 2];
    // SAFETY: half 0, lane 0 (`1 # 8`) holds 1 row/slice across all 256/256 slices.
    let lhs = unsafe {
        res_dm
            .view()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8, Width % ({ Kc<Width, P> })]>(
                0,
            )
            .reshape::<Chips, m![2], Sl<Width, P>, m![DmHalf2 = 1 # DmHalf2, 1 # DmLane8, Width % ({ Kc<Width, P> })]>()
    };
    let rhs = unsafe {
        br_dm
            .view()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 # DmHalf2, DmLane8, Width % ({ Kc<Width, P> })]>(
                0,
            )
            .reshape::<Chips, m![2], Sl<Width, P>, m![DmHalf2 = 1 # DmHalf2, 1 # DmLane8, Width % ({ Kc<Width, P> })]>()
    };
    let dst = unsafe {
        upd_dm
            .view_mut()
            .tile::<m![DmHalf2], 1, m![DmHalf2 = 1 #{!} DmHalf2, DmLane8, Width % ({ Kc<Width, P> })]>(
                0,
            )
            .reshape::<Chips, m![2], Sl<Width, P>, m![DmHalf2 = 1 #{!} DmHalf2, 1 # DmLane8, Width % ({ Kc<Width, P> })]>()
    };
    crate::ops::pointwise::add::Add::stream::<
        bf16,
        m![1, Width % ({ Kc<Width, P> }) / 8, Summand],
        m![1, Width % ({ Kc<Width, P> }) / 8],
        m![Width % 8],
        Summand,
        _,
        _,
        _,
        _,
    >(device, (lhs, rhs))
    .cast::<bf16, m![Width % 8 # 16]>()
    .commit_trim::<m![Width % 8]>()
    .commit_view(dst);
}

pub(crate) fn residual_add_c0<Width: AxisName, const P: usize, Chips: M, const C0: usize>(
    device: &mut Device,
    res_dm: &DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, Width / ({ Symbol<KChunk<Width, P>> })],
        m![DmHalf2, DmLane8, Width % ({ Symbol<KChunk<Width, P>> })],
    >,
    br_dm: &DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, Width / ({ Symbol<KChunk<Width, P>> })],
        m![DmHalf2, DmLane8, Width % ({ Symbol<KChunk<Width, P>> })],
    >,
    upd_dm: &mut DmTensor<
        bf16,
        Chips,
        m![2],
        m![DmRowGrp8, Width / ({ Symbol<KChunk<Width, P>> })],
        m![DmHalf2, DmLane8, Width % ({ Symbol<KChunk<Width, P>> })],
    >,
) {
    type Kc<W0, const P0: usize> = Symbol<KChunk<W0, P0>>;
    type Cr<const N: usize> = Symbol<NormC0Rows<N>>;
    type Ch<const N: usize> = Symbol<NormC0Halves<N>>;
    type Cs<const N: usize> = Symbol<NormC0Span<N>>;
    type Sl<W0, const N: usize, const P0: usize> =
        m![{ Cr<N> } % ({ Cs<N> }) / 8 # DmRowGrp8, W0 / ({ Kc<W0, P0> })];
    axes![Summand = 2];
    let lhs = unsafe {
        res_dm.view().reshape::<
            Chips,
            m![2],
            Sl<Width, C0, P>,
            m![{ Ch<C0> } # DmHalf2, DmLane8, Width % ({ Kc<Width, P> })],
        >()
    };
    let rhs = unsafe {
        br_dm.view().reshape::<
            Chips,
            m![2],
            Sl<Width, C0, P>,
            m![{ Ch<C0> } # DmHalf2, DmLane8, Width % ({ Kc<Width, P> })],
        >()
    };
    let dst = unsafe {
        upd_dm.view_mut().reshape::<
            Chips,
            m![2],
            Sl<Width, C0, P>,
            m![{ Ch<C0> } # DmHalf2, DmLane8, Width % ({ Kc<Width, P> })],
        >()
    };
    crate::ops::pointwise::add::Add::stream::<
        bf16,
        m![{ Ch<C0> }, DmLane8, Width % ({ Kc<Width, P> }) / 8, Summand],
        m![{ Ch<C0> }, DmLane8, Width % ({ Kc<Width, P> }) / 8],
        m![Width % 8],
        Summand,
        _,
        _,
        _,
        _,
    >(device, (lhs, rhs))
    .cast::<bf16, m![Width % 8 # 16]>()
    .commit_trim::<m![Width % 8]>()
    .commit_view(dst);
}
