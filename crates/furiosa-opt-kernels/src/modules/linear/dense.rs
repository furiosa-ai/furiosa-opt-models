//! A projection by the contiguous weight its checkpoint holds, without a bias.

use super::Affine;
use crate::Module;
use crate::functional::linear::{Matrix, Projected, kernel, rows};
use crate::primitives::hardware::layout;
use crate::tensor::Parameter;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Multiply BF16 input rows by retained [Out, In] coefficients transposed: its checkpoint's
/// `weight`, held as `T`, a weight form or the ordinary HBM tensor, owned or borrowed.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Linear<
    In: AxisName,
    Out: AxisName,
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![Out, In]>,
> {
    pub affine: Affine<T, ()>,
    pub shape: PhantomData<fn() -> (In, Out, Chips)>,
}

impl<In: AxisName, Out: AxisName, Chips: M, T> Linear<In, Out, Chips, T> {
    /// Retain the BF16 [Out, In] coefficients in their storage form without copying them.
    pub fn new(weight: Parameter<m![Out, In], Chips, T>) -> Self {
        Self {
            affine: Affine::new(weight.into_tensor(), ()),
            shape: PhantomData,
        }
    }
}

impl<In: AxisName, Out: AxisName, Chips: M, T> Linear<In, Out, Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Out, In]>>,
{
    /// Borrow the contiguous [Out, In] weight matrix on each chip, owned or borrowed by the tree.
    pub fn tensor(&self) -> &HbmTensor<bf16, Chips, m![Out, In]> {
        self.affine.weight.borrow()
    }
}

impl<'x, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M, S: M, F: M, T>
    Module<&'x DmTensor<bf16, m![1], Chips, S, m![Rows, { F }]>> for Linear<In, Out, m![1], T>
where
    T: Matrix<In = In, Out = Out>,
{
    type Output = Projected<In, Out, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x DmTensor<bf16, m![1], Chips, S, m![Rows, { F }]>,
    ) -> Projected<In, Out, Rows> {
        self.affine.forward(
            device,
            (Live::all().with(PhantomData), input.view(), |at| {
                layout::RowGroups::<Rows>::group(input.view(), at)
            }),
        )
    }
}

impl<'x, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M, S: M, F: M, T>
    Module<(
        Live<(), Rows>,
        &'x DmTensor<bf16, m![1], Chips, S, m![Rows, { F }]>,
    )> for Linear<In, Out, m![1], T>
where
    T: Matrix<In = In, Out = Out>,
{
    type Output = Projected<In, Out, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        (live, input): (
            Live<(), Rows>,
            &'x DmTensor<bf16, m![1], Chips, S, m![Rows, { F }]>,
        ),
    ) -> Projected<In, Out, Rows> {
        self.affine.forward(
            device,
            (live.with(PhantomData), input.view(), |at| {
                layout::RowGroups::<Rows>::group(input.view(), at)
            }),
        )
    }
}

/// Rows in HBM, too many for data memory, project block by block into the caller's rows.
impl<'x, 'o, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M, T>
    Module<(
        &'x HbmTensor<bf16, Chips, m![Rows, In]>,
        &'o mut HbmTensor<bf16, Chips, m![Rows, Out]>,
    )> for Linear<In, Out, Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Out, In]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'x HbmTensor<bf16, Chips, m![Rows, In]>,
            &'o mut HbmTensor<bf16, Chips, m![Rows, Out]>,
        ),
    ) {
        rows::project(device, (self.tensor(), &()), input, output);
    }
}

/// Rows a composition moves in project as borrowed rows do.
impl<'o, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M, T>
    Module<(
        HbmTensor<bf16, Chips, m![Rows, In]>,
        &'o mut HbmTensor<bf16, Chips, m![Rows, Out]>,
    )> for Linear<In, Out, Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Out, In]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            HbmTensor<bf16, Chips, m![Rows, In]>,
            &'o mut HbmTensor<bf16, Chips, m![Rows, Out]>,
        ),
    ) {
        self.forward(device, (&input, output));
    }
}

/// Rows in HBM project into new rows.
impl<'x, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M, T>
    Module<&'x HbmTensor<bf16, Chips, m![Rows, In]>> for Linear<In, Out, Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Out, In]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![Rows, In]>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Out]> {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output));
        output
    }
}

impl<In: AxisName, Out: AxisName, Rows: AxisName, Chips: M, S: M, F: M, T>
    Module<DmTensor<bf16, m![1], Chips, S, m![Rows, { F }]>> for Linear<In, Out, m![1], T>
where
    T: Matrix<In = In, Out = Out>,
{
    type Output = Projected<In, Out, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensor<bf16, m![1], Chips, S, m![Rows, { F }]>,
    ) -> Projected<In, Out, Rows> {
        self.affine.forward(
            device,
            (Live::all().with(PhantomData), input.view(), |at| {
                layout::RowGroups::<Rows>::group(input.view(), at)
            }),
        )
    }
}

impl<'i, 'o, In: AxisName, Out: AxisName, Chips: M, Rows: AxisName, T>
    Module<(
        &'i HbmTensor<bf16, Chips, m![Rows, In]>,
        &'o mut HbmTensor<f32, Chips, m![Rows, Out]>,
    )> for Linear<In, Out, Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Out, In]>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'i HbmTensor<bf16, Chips, m![Rows, In]>,
            &'o mut HbmTensor<f32, Chips, m![Rows, Out]>,
        ),
    ) {
        kernel::project_sums(device, input, output, self.tensor())
    }
}
