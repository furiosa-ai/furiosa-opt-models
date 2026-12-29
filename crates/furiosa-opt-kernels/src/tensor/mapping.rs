//! Explicit copies between device tensor mappings.

use crate::tensor::memory::Transfer;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::live::Live;
use crate::Module;

pub(crate) type BroadcastClusters = m![1 # 2];
pub(crate) type BroadcastSlices = m![1 # 256];

/// Generic DM copy into the mapping selected by the consumer; unlike embedding Reorder,
/// the destination cluster, slice and element mappings are all caller-selected.
pub struct Reorder<C, S, E>(PhantomData<(C, S, E)>);

impl<C, S, E> Default for Reorder<C, S, E> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<D: Scalar, Chip: M, InputCluster: M, InputSlices: M, InputElements: M, Chips: M, S: M, E: M>
    Module<DmTensor<D, Chip, InputCluster, InputSlices, InputElements>> for Reorder<Chips, S, E>
{
    type Output = DmTensor<D, Chip, Chips, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensor<D, Chip, InputCluster, InputSlices, InputElements>,
    ) -> Self::Output {
        let mut output = DmTensor::new();
        input.view().to_dm_view(&mut device.tdma, output.view_mut());
        output
    }
}

/// Reinterpret contiguous axes as Output: by value shares storage, by reference copies HBM.
#[derive(DeviceSend, Transfer)]
pub struct Reshape<Output>(PhantomData<Output>);

impl<Output> Default for Reshape<Output> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Output> Reshape<Output> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<D: Scalar, Chips: M, Input: M, Output: M> Module<HbmTensor<D, Chips, Input>>
    for Reshape<Output>
{
    type Output = HbmTensor<D, Chips, Output>;

    fn forward(&self, _: &mut Device, input: HbmTensor<D, Chips, Input>) -> Self::Output {
        // SAFETY: only contiguous element coordinates change; reshape checks the size.
        unsafe { input.reshape() }
    }
}

impl<D: Scalar, Chips: M, R: AxisName, T: AxisName, O: AxisName, Heads: AxisName, Head: AxisName>
    Module<Live<HbmTensor<D, Chips, m![R, O]>, R, T>> for Reshape<m![Heads, Head]>
{
    type Output = Live<HbmTensor<D, Chips, m![R, Heads, Head]>, R, T>;

    fn forward(
        &self,
        _: &mut Device,
        input: Live<HbmTensor<D, Chips, m![R, O]>, R, T>,
    ) -> Self::Output {
        const { assert!(O::SIZE == Heads::SIZE * Head::SIZE) };
        let work = input.with(());
        // SAFETY: O == Heads * Head splits each row's contiguous channels into heads.
        work.with(unsafe { input.into_value().reshape() })
    }
}

impl<D: MaterializableScalar, Chip: M, Input: M, Output: M> Module<&HbmTensor<D, Chip, Input>>
    for Reshape<Output>
{
    type Output = HbmTensor<D, Chip, Output>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chip, Input>) -> Self::Output {
        let mut output = HbmTensor::new();
        // SAFETY: contiguous coordinates change without changing size or chip placement.
        unsafe { input.view().reshape::<Chip, Output>() }
            .to_hbm_view(&mut device.tdma, output.view_mut());
        output
    }
}

/// Elements in a 256-bit DMA packet.
#[derive(Clone, Debug)]
pub(crate) struct Packet<D>(PhantomData<D>);

impl<D: Scalar> AxisName for Packet<D> {
    const NAME: Ident = Ident::new("Packet");
    const SIZE: usize = 256 / D::BITS;
}

/// Split each row's consecutive feature columns into two owned tensors.
#[doc(hidden)]
#[derive(DeviceSend, Transfer)]
pub struct Split<Left, Right>(PhantomData<(Left, Right)>);

impl<Left, Right> Default for Split<Left, Right> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Left, Right> Split<Left, Right> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<
    D: Scalar,
    Rows: AxisName,
    Width: AxisName,
    Left: AxisName,
    Right: AxisName,
    Chips: M + 'static,
> Module<&HbmTensor<D, Chips, m![Rows, Width]>> for Split<Left, Right>
{
    type Output = (
        HbmTensor<D, Chips, m![Rows, Left]>,
        HbmTensor<D, Chips, m![Rows, Right]>,
    );

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, m![Rows, Width]>) -> Self::Output {
        const { assert!(Width::SIZE == Left::SIZE + Right::SIZE) };
        todo!("NPU split of each row into its first L and remaining R feature columns")
    }
}
