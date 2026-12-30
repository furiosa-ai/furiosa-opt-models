//! Convert tensor elements while preserving their logical row and feature axes.

use super::Flat;
use crate::primitives::hardware::layout;
use crate::primitives::hardware::ve::Packets;
use crate::primitives::{Map, map};
use furiosa_opt_std::prelude::*;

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

// An owned identity cast forwards the allocation, without a device instruction or copy.
/// How the flattened elements move: fetched as wide as `D` packs them.
type Order<D, E> = Packets<
    m![{ Symbol<Flat<E>> } / 8],
    m![{ Symbol<Flat<E>> } % 8],
    m![{ Symbol<Flat<E>> } % 8],
    m![{ Symbol<Flat<E>> } / ({ Symbol<layout::Packet<D>> })],
    m![{ Symbol<Flat<E>> } % ({ Symbol<layout::Packet<D>> })],
>;

/// Every element converted to `Out`, in the slices and order of the input.
pub fn convert_rows<
    In: CommitScalar<Lane = f32> + FetchCast<f32>,
    Out: CommitScalar<Lane = f32> + FetchCast<f32>,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
>(
    device: &mut Device,
    input: &DmTensor<In, X, C, S, E>,
) -> DmTensor<Out, X, C, S, E> {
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

/// A scalar a data-memory tile converts to `Out`; converting to itself moves nothing.
pub(crate) trait ConvertTo<Out: Scalar>: Scalar {
    fn convert_to<Chips: M, K: M, S: M, E: M + 'static>(
        device: &mut Device,
        input: DmTensor<Self, Chips, K, S, E>,
    ) -> DmTensor<Out, Chips, K, S, E>;
}

impl<D: Scalar> ConvertTo<D> for D {
    fn convert_to<Chips: M, K: M, S: M, E: M + 'static>(
        _: &mut Device,
        input: DmTensor<D, Chips, K, S, E>,
    ) -> DmTensor<D, Chips, K, S, E> {
        input
    }
}

impl ConvertTo<bf16> for f8e4m3 {
    fn convert_to<Chips: M, K: M, S: M, E: M + 'static>(
        device: &mut Device,
        input: DmTensor<f8e4m3, Chips, K, S, E>,
    ) -> DmTensor<bf16, Chips, K, S, E> {
        convert(device, input)
    }
}

impl ConvertTo<f8e4m3> for bf16 {
    fn convert_to<Chips: M, K: M, S: M, E: M + 'static>(
        device: &mut Device,
        input: DmTensor<bf16, Chips, K, S, E>,
    ) -> DmTensor<f8e4m3, Chips, K, S, E> {
        convert(device, input)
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
