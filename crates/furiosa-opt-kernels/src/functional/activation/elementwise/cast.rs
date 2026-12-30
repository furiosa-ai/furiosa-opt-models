//! Convert tensor elements while preserving their logical row and feature axes.

use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Flat;
use crate::Module;
use crate::primitives::hardware::layout;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::{Map, map};
use crate::tensor::memory::Transfer;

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
#[derive(Clone, Copy, Debug, DeviceSend, Transfer)]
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
    m![{ Symbol<Flat<E>> } / ({ Symbol<layout::Packet<D>> })],
    m![{ Symbol<Flat<E>> } % ({ Symbol<layout::Packet<D>> })],
>;

impl<
    'a,
    In: CommitScalar<Lane = f32> + FetchCast<f32>,
    Out: CommitScalar<Lane = f32> + FetchCast<f32>,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
> Module<&'a DmTensor<In, X, C, S, E>> for Convert<Out>
{
    type Output = DmTensor<Out, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<In, X, C, S, E>) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let input = unsafe { input.view().reshape::<X, C, S, m![{ Symbol<Flat<E>> }]>() };
        let output = map(
            device,
            Map::<DmTensor<Out, X, C, S, m![{ Symbol<Flat<E>> }]>, Order<In, E>>::on(|x| x),
            input,
        );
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
    let output = map(
        device,
        Map::<DmTensor<Out, Chips, K, S, m![{ Symbol<Flat<E>> }]>, Order<In, E>>::cast(),
        input.view(),
    );
    // SAFETY: conversion preserves each element's physical position; restore its labels.
    unsafe { output.reshape() }
}
