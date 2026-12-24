//! Convert tensor elements while preserving their logical row and feature axes.

use crate::Module;
use crate::ops::describe::{ComputeUnit, Describe, MethodSpec, OpDesc, Param};
use crate::tensor::describe::ScalarTag;
use crate::tensor::mapping;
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

trait CastIn: MaterializableScalar + FetchCast<f32> {
    const ALIGN: usize;

    fn fetch_f32<'l, X: M, C: M, S: M, E: M + 'static>(
        main: &'l mut TuContext<{ Tu::Main }>,
        input: DmTensorView<'l, Self, X, C, S, m![{ Symbol<super::Flat<E>> }]>,
    ) -> VectorInitTensor<
        'l,
        { Tu::Main },
        f32,
        X,
        C,
        S,
        m![{ Symbol<super::Flat<E>> } / 8],
        m![{ Symbol<super::Flat<E>> } % 8],
    > {
        main.begin(input)
            .fetch::<m![{ Symbol<super::Flat<E>> } / 8], m![{ Symbol<super::Flat<E>> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<super::Flat<E>> } / 8], m![{ Symbol<super::Flat<E>> } % 8]>()
            .vector_init()
    }
}

impl CastIn for bf16 {
    const ALIGN: usize = 8;
}

impl CastIn for f32 {
    const ALIGN: usize = 8;
}

impl CastIn for f8e4m3 {
    const ALIGN: usize = 32;

    fn fetch_f32<'l, X: M, C: M, S: M, E: M + 'static>(
        main: &'l mut TuContext<{ Tu::Main }>,
        input: DmTensorView<'l, Self, X, C, S, m![{ Symbol<super::Flat<E>> }]>,
    ) -> VectorInitTensor<
        'l,
        { Tu::Main },
        f32,
        X,
        C,
        S,
        m![{ Symbol<super::Flat<E>> } / 8],
        m![{ Symbol<super::Flat<E>> } % 8],
    > {
        main.begin(input)
            .fetch::<m![{ Symbol<super::Flat<E>> } / 32], m![{ Symbol<super::Flat<E>> } % 32]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Symbol<super::Flat<E>> } / 8], m![{ Symbol<super::Flat<E>> } % 8]>()
            .vector_init()
    }
}

trait CastOut: MaterializableScalar {
    fn commit_f32<'l, X: M, C: M, S: M, Time: M, Packet: M, Output: M>(
        stream: VectorFinalTensor<'l, { Tu::Main }, f32, X, C, S, Time, Packet>,
    ) -> DmTensor<Self, X, C, S, Output>;
}

impl CastOut for f32 {
    fn commit_f32<'l, X: M, C: M, S: M, Time: M, Packet: M, Output: M>(
        stream: VectorFinalTensor<'l, { Tu::Main }, f32, X, C, S, Time, Packet>,
    ) -> DmTensor<Self, X, C, S, Output> {
        stream.commit_trim::<Packet>().commit()
    }
}

impl CastOut for bf16 {
    fn commit_f32<'l, X: M, C: M, S: M, Time: M, Packet: M, Output: M>(
        stream: VectorFinalTensor<'l, { Tu::Main }, f32, X, C, S, Time, Packet>,
    ) -> DmTensor<Self, X, C, S, Output> {
        stream
            .cast::<bf16, m![{ Packet } # 16]>()
            .commit_trim::<Packet>()
            .commit()
    }
}

impl CastOut for f8e4m3 {
    fn commit_f32<'l, X: M, C: M, S: M, Time: M, Packet: M, Output: M>(
        stream: VectorFinalTensor<'l, { Tu::Main }, f32, X, C, S, Time, Packet>,
    ) -> DmTensor<Self, X, C, S, Output> {
        stream
            .cast::<f8e4m3, m![{ Packet } # 32]>()
            .commit_trim::<Packet>()
            .commit()
    }
}

impl<'a, In: CastIn, Out: CastOut, X: M, C: M, S: M, E: M + 'static>
    Module<&'a DmTensor<In, X, C, S, E>> for Convert<Out>
{
    type Output = DmTensor<Out, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<In, X, C, S, E>) -> Self::Output {
        const {
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(In::ALIGN));
        }
        type FlatE<E> = m![{ Symbol<super::Flat<E>> }];
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let flat = unsafe { input.view().reshape::<X, C, S, FlatE<E>>() };
        let out: DmTensor<Out, X, C, S, FlatE<E>> = Out::commit_f32(
            In::fetch_f32::<X, C, S, E>(&mut device.main, flat)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final(),
        );
        // SAFETY: inverse of the local flattening above.
        unsafe { out.reshape() }
    }
}

impl<Out: ScalarTag, A> Describe<A> for Convert<Out> {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Convert",
            params: vec![Param::Scalar { scalar: Out::TAG }],
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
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
    type Width<E> = Symbol<super::Flat<E>>;
    type Packet<D> = Symbol<mapping::Packet<D>>;
    // SAFETY: flatten the physical element order within each unchanged DM slice.
    let input = unsafe { input.reshape::<Chips, K, S, m![{ Width<E> }]>() };
    let output: DmTensor<Out, Chips, K, S, m![{ Width<E> }]> = device
        .main
        .begin(input.view())
        .fetch::<m![{ Width<E> } / ({ Packet<In> })], m![{ Width<E> } % ({ Packet<In> })]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Width<E> } / 8], m![{ Width<E> } % 8]>()
        .cast::<Out, m![{ Width<E> } % 8 # ({ Packet<Out> })]>()
        .commit_trim::<m![{ Width<E> } % 8]>()
        .commit();
    // SAFETY: conversion preserves each element's physical position; restore its labels.
    unsafe { output.reshape() }
}
