//! Tensors under other axes: reshaped, split into columns, or renamed where they hold copies.

use crate::Module;
use crate::primitives::hardware::layout::{ConstMapping, Hbm};

use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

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

impl<D, SX, SC, SS, SE, DX, DC, DS, DE> Module<DmTensor<D, SX, SC, SS, SE>>
    for Reshape<DmTensor<D, DX, DC, DS, DE>>
where
    D: Scalar,
    SX: M,
    SC: M,
    SS: M,
    SE: M,
    DX: M,
    DC: M,
    DS: M,
    DE: M,
{
    type Output = DmTensor<D, DX, DC, DS, DE>;

    fn forward(&self, _: &mut Device, input: DmTensor<D, SX, SC, SS, SE>) -> Self::Output {
        const {
            assert!(
                SX::SIZE == DX::SIZE
                    && SC::SIZE == DC::SIZE
                    && SS::SIZE == DS::SIZE
                    && SE::SIZE == DE::SIZE,
                "DM Reshape must preserve chip, cluster, slice, and element counts"
            );
        }
        // SAFETY: chip, cluster, slice, and element sizes match; storage layout is unchanged.
        unsafe { input.reshape() }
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
        work.with(Hbm::<_, _>::regroup(input.into_value()))
    }
}

impl<D: MaterializableScalar, Chip: M, Input: M, Output: M> Module<&HbmTensor<D, Chip, Input>>
    for Reshape<Output>
{
    type Output = HbmTensor<D, Chip, Output>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chip, Input>) -> Self::Output {
        let mut output = HbmTensor::new();
        // SAFETY: contiguous coordinates change without changing size or chip placement.
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                unsafe { input.view().reshape::<Chip, Output>() },
                output.view_mut(),
            ),
        );
        output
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

/// Names the copies of a broadcast: a slice then stands for any index of an axis its values do not
/// depend on. Moves nothing.
pub fn name_copies<D: Scalar, X: M, C, S, E, C2, S2>(
    copies: DmTensor<D, X, C, S, E>,
) -> DmTensor<D, X, C2, S2, E>
where
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    C2: ConstMapping,
    S2: ConstMapping,
{
    const {
        assert!(
            C::MAP.names_copies(C2::MAP, S::MAP.concat(E::MAP))
                && S::MAP.names_copies(S2::MAP, C::MAP.concat(E::MAP)),
            "only the copies of a broadcast take a new name"
        );
    }
    // SAFETY: the assertion leaves every named digit in place and names only equal copies.
    unsafe { copies.reshape() }
}
