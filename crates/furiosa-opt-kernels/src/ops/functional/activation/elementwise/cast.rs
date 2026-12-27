//! Convert tensor elements while preserving their logical row and feature axes.

use super::{Flat, Float};
use crate::Module;
use crate::ops::primitives::method::Main;
use crate::ops::primitives::{Map, Packets};
use crate::tensor::mapping;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub(crate) use crate::ops::primitives::Finite;

/// Convert elements to `D` while retaining every logical and physical axis.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct Convert<D>(pub PhantomData<D>);

impl<D> Convert<D> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<D> Default for Convert<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<In: Scalar, Out: Scalar, Width: AxisName, Rows: AxisName>
    Module<&HbmTensor<In, m![1], m![Rows, Width]>> for Convert<Out>
{
    type Output = HbmTensor<Out, m![1], m![Rows, Width]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<In, m![1], m![Rows, Width]>) -> Self::Output {
        todo!("NPU element conversion, with identity conversion elided")
    }
}

// An owned identity cast forwards the allocation, without a device instruction or copy.
impl<D: Scalar, Chips: M, K: M, S: M, E: M> Module<DmTensor<D, Chips, K, S, E>> for Convert<D> {
    type Output = DmTensor<D, Chips, K, S, E>;

    fn forward(&self, _: &mut Device, input: Self::Output) -> Self::Output {
        input
    }
}

impl<Chips: M, K: M, S: M, E: M + 'static> Module<DmTensor<f8e4m3, Chips, K, S, E>>
    for Convert<bf16>
{
    type Output = DmTensor<bf16, Chips, K, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensor<f8e4m3, Chips, K, S, E>,
    ) -> Self::Output {
        convert(device, input)
    }
}

impl<Chips: M, K: M, S: M, E: M + 'static> Module<DmTensor<bf16, Chips, K, S, E>>
    for Convert<f8e4m3>
{
    type Output = DmTensor<f8e4m3, Chips, K, S, E>;

    fn forward(&self, device: &mut Device, input: DmTensor<bf16, Chips, K, S, E>) -> Self::Output {
        convert(device, input)
    }
}

/// How the flattened elements move: fetched as wide as `D` packs them.
type Order<D, E> = Packets<
    m![{ Symbol<Flat<E>> } / 8],
    m![{ Symbol<Flat<E>> } % 8],
    m![{ Symbol<Flat<E>> } % 8],
    m![{ Symbol<Flat<E>> } / ({ Symbol<mapping::Packet<D>> })],
    m![{ Symbol<Flat<E>> } % ({ Symbol<mapping::Packet<D>> })],
>;

impl<'a, In: Float, Out: Float, X: M, C: M, S: M, E: M + 'static>
    Module<&'a DmTensor<In, X, C, S, E>> for Convert<Out>
{
    type Output = DmTensor<Out, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<In, X, C, S, E>) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let input = unsafe { input.view().reshape::<X, C, S, m![{ Symbol<Flat<E>> }]>() };
        let output =
            Map::<DmTensor<Out, X, C, S, m![{ Symbol<Flat<E>> }]>, Order<In, E>>::on(Main, |x| x)
                .forward(device, input);
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }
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
    // SAFETY: flatten the physical element order within each unchanged DM slice.
    let input = unsafe { input.reshape::<Chips, K, S, m![{ Symbol<Flat<E>> }]>() };
    let output =
        Map::<DmTensor<Out, Chips, K, S, m![{ Symbol<Flat<E>> }]>, Order<In, E>>::cast(Main)
            .forward(device, input.view());
    // SAFETY: conversion preserves each element's physical position; restore its labels.
    unsafe { output.reshape() }
}
