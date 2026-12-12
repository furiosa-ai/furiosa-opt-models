//! Convert tensor elements while preserving their logical row and feature axes.

use crate::load::Load;
use crate::schedule::algebra::{Context, Method, Quant, Transfer, is_legal_mapping};
use crate::tensor::mapping;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// A narrow float format, by the largest finite magnitude its quantizers scale a group to.
pub(crate) trait Finite {
    const LARGEST: f32;
}

impl Finite for f8e4m3 {
    const LARGEST: f32 = 448.0;
}

impl Finite for f4e2m1 {
    const LARGEST: f32 = 6.0;
}

/// Convert elements to `D` while retaining every logical and physical axis.
#[derive(DeviceSend, Load)]
pub struct Convert<D>(PhantomData<D>);

impl<D> Default for Convert<D> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<D, I> !Op<I> for Convert<D> {}

impl<
    In: Scalar,
    Out: Scalar,
    Width: AxisName,
    Rows: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&HbmTensor<In, m![1], m![Rows, Width]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for Convert<Out>
{
    type Output = HbmTensor<Out, m![1], m![Rows, Width]>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        _: &HbmTensor<In, m![1], m![Rows, Width]>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Convert executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "Convert on HBM requires Transfer::Noop or Transfer::Tdma"
            );
        }
        todo!("NPU element conversion, with identity conversion elided")
    }
}

impl<
    In: Scalar,
    Out: Scalar,
    Width: AxisName,
    Rows: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
> crate::Module<&HbmTensor<In, m![1], m![Rows, Width]>, PlainEnvArg, &mut ()> for Convert<Out>
{
    type Output = HbmTensor<Out, m![1], m![Rows, Width]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &HbmTensor<In, m![1], m![Rows, Width]>,
    ) -> HbmTensor<Out, m![1], m![Rows, Width]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D: Scalar,
    Chips: M,
    K: M,
    S: M,
    E: M,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<DmTensor<D, Chips, K, S, E>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()> for Convert<D>
{
    type Output = DmTensor<D, Chips, K, S, E>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Convert executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "Convert on DM preserves mapping and requires Transfer::Noop"
            );
        }
        input
    }
}

impl<D: Scalar, Chips: M, K: M, S: M, E: M, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<DmTensor<D, Chips, K, S, E>, PlainEnvArg, &mut ()> for Convert<D>
{
    type Output = DmTensor<D, Chips, K, S, E>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: DmTensor<D, Chips, K, S, E>,
    ) -> DmTensor<D, Chips, K, S, E> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    Chips: M,
    K: M,
    S: M,
    E: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<DmTensor<f8e4m3, Chips, K, S, E>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for Convert<bf16>
{
    type Output = DmTensor<bf16, Chips, K, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: DmTensor<f8e4m3, Chips, K, S, E>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Convert executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "Convert on DM preserves mapping and requires Transfer::Noop"
            );
            assert!(
                is_legal_mapping::<DmTensor<f8e4m3, Chips, K, S, E>>(),
                "Convert DM input must satisfy five-level Mapping bounds"
            );
        }
        if const { matches!(CONTEXT, Context::Sub) } {
            convert_on(&mut device.sub, input.view())
        } else {
            convert_on(&mut device.main, input.view())
        }
    }
}

impl<Chips: M, K: M, S: M, E: M + 'static, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<DmTensor<f8e4m3, Chips, K, S, E>, PlainEnvArg, &mut ()> for Convert<bf16>
{
    type Output = DmTensor<bf16, Chips, K, S, E>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: DmTensor<f8e4m3, Chips, K, S, E>,
    ) -> DmTensor<bf16, Chips, K, S, E> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    Chips: M,
    K: M,
    S: M,
    E: M + 'static,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<DmTensor<bf16, Chips, K, S, E>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for Convert<f8e4m3>
{
    type Output = DmTensor<f8e4m3, Chips, K, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: DmTensor<bf16, Chips, K, S, E>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "Convert executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop),
                "Convert on DM preserves mapping and requires Transfer::Noop"
            );
            assert!(
                is_legal_mapping::<DmTensor<bf16, Chips, K, S, E>>(),
                "Convert DM input must satisfy five-level Mapping bounds"
            );
        }
        if const { matches!(CONTEXT, Context::Sub) } {
            convert_on(&mut device.sub, input.view())
        } else {
            convert_on(&mut device.main, input.view())
        }
    }
}

impl<Chips: M, K: M, S: M, E: M + 'static, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<DmTensor<bf16, Chips, K, S, E>, PlainEnvArg, &mut ()> for Convert<f8e4m3>
{
    type Output = DmTensor<f8e4m3, Chips, K, S, E>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: DmTensor<bf16, Chips, K, S, E>,
    ) -> DmTensor<f8e4m3, Chips, K, S, E> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

pub(crate) fn convert_on<const U: Tu, In, Out, Chips: M, K: M, S: M, E: M + 'static>(
    tu: &mut TuContext<U>,
    input: DmTensorView<'_, In, Chips, K, S, E>,
) -> DmTensor<Out, Chips, K, S, E>
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: MaterializableScalar,
    f32: CastEngineCast<Out>,
{
    type Width<E> = Symbol<super::Flat<E>>;
    type Packet<D> = Symbol<mapping::Packet<D>>;
    // SAFETY: flatten the physical element order within each unchanged DM slice.
    let input = unsafe { input.reshape::<Chips, K, S, m![{ Width<E> }]>() };
    let output: DmTensor<Out, Chips, K, S, m![{ Width<E> }]> = tu
        .begin(input)
        .fetch::<m![{ Width<E> } / ({ Packet<In> })], m![{ Width<E> } % ({ Packet<In> })]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Width<E> } / 8], m![{ Width<E> } % 8]>()
        .cast::<Out, m![{ Width<E> } % 8 # ({ Packet<Out> })]>()
        .commit_trim::<m![{ Width<E> } % 8]>()
        .commit();
    // SAFETY: conversion preserves each element's physical position; restore its labels.
    unsafe { output.reshape() }
}

pub(crate) fn convert<In, Out, Chips: M, K: M, S: M, E: M + 'static>(
    device: &mut Device,
    input: DmTensor<In, Chips, K, S, E>,
) -> DmTensor<Out, Chips, K, S, E>
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: MaterializableScalar,
    f32: CastEngineCast<Out>,
{
    convert_on(&mut device.main, input.view())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cast::Convert` honors `Method<{ Context::Main | Sub }>` over arbitrary legal DM layouts.
    #[test]
    fn cast_convert_honors_method_main_and_sub() {
        axes![DmSlice = 16, DmElem = 64];
        type Bf16Dm = DmTensor<bf16, m![1], m![1 # 2], m![DmSlice # 256], m![DmElem]>;
        type Fp8Dm = DmTensor<f8e4m3, m![1], m![1 # 2], m![DmSlice # 256], m![DmElem]>;
        let _check: fn(&mut Device, Bf16Dm) -> Bf16Dm = |device, x| {
            let x = Module::forward(
                &Convert::<bf16>::default(),
                device,
                Method::<{ Context::Sub }>,
                &mut (),
                x,
            );
            let fp8: Fp8Dm = Module::forward(
                &Convert::<f8e4m3>::default(),
                device,
                Method::<{ Context::Main }>,
                &mut (),
                x,
            );
            Module::forward(
                &Convert::<bf16>::default(),
                device,
                Method::<{ Context::Sub }>,
                &mut (),
                fp8,
            )
        };
    }
}
