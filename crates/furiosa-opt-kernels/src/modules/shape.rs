//! Layers that rename, join or split axes.

use crate::Module;
use crate::functional::linear::panels::FeaturePanels;
use crate::functional::normalization::Chunk;
use crate::functional::normalization::panels::ProjectedHeads;
use crate::functional::shape;
use crate::tensor::{live::Live, memory::Transfer, prelude::*, view};
use core::marker::PhantomData;

/// Reinterpret contiguous axes as Output: by value shares storage, by reference copies HBM.
#[derive(DeviceSend, Transfer)]
pub struct Reshape<Output>(PhantomData<Output>);

impl<Output> Clone for Reshape<Output> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Output> Copy for Reshape<Output> {}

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

/// Split each row's consecutive feature columns into two owned tensors.
#[doc(hidden)]
#[derive(DeviceSend, Transfer)]
pub struct Split<Left, Right>(PhantomData<(Left, Right)>);

impl<Left, Right> Clone for Split<Left, Right> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Left, Right> Copy for Split<Left, Right> {}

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

impl<D, SX, SC, SS, SE, DX, DC, DS, DE> Module<DmTensor<D, SX, SC, SS, SE>>
    for Reshape<DmTensor<D, DX, DC, DS, DE>>
where
    D: Scalar,
    SX: M,
    SC: M,
    SS: Cells,
    SE: Cells,
    DX: M,
    DC: M,
    DS: Cells,
    DE: Cells,
{
    type Output = DmTensor<D, DX, DC, DS, DE>;

    fn forward(&self, device: &mut Device, input: DmTensor<D, SX, SC, SS, SE>) -> Self::Output {
        shape::reshape(device, input)
    }
}

impl<D: Scalar, Chips: M, Input: Cells, Output: Cells> Module<HbmTensor<D, Chips, Input>>
    for Reshape<Output>
{
    type Output = HbmTensor<D, Chips, Output>;

    fn forward(&self, device: &mut Device, input: HbmTensor<D, Chips, Input>) -> Self::Output {
        shape::reshape(device, input)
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
        work.with(view::relabel(input.into_value()))
    }
}

impl<D: MaterializableScalar, Chip: M, Input: Cells, Output: Cells>
    Module<&HbmTensor<D, Chip, Input>> for Reshape<Output>
{
    type Output = HbmTensor<D, Chip, Output>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chip, Input>) -> Self::Output {
        shape::reshape(device, input)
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

impl<O, Heads, Head, R, T, C> Module<Live<FeaturePanels<O, Chunk<Head>, R, T, C>, R, T>>
    for Reshape<m![Heads, Head]>
where
    O: AxisName,
    Heads: AxisName,
    Head: AxisName,
    R: AxisName,
    T: AxisName,
    C: M,
{
    type Output = Live<ProjectedHeads<R, Heads, Head, T, C>, R, T>;

    fn forward(
        &self,
        _: &mut Device,
        input: Live<FeaturePanels<O, Chunk<Head>, R, T, C>, R, T>,
    ) -> Self::Output {
        const {
            assert!(O::SIZE == Heads::SIZE * Head::SIZE);
            assert!(Head::SIZE.is_multiple_of(Chunk::<Head>::SIZE));
        }
        let work = input.with(());
        work.with(ProjectedHeads(view::relabel(
            input.into_value().into_tensor(),
        )))
    }
}
