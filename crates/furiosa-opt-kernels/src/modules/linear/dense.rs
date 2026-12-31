//! A projection by the contiguous weight its checkpoint holds, without a bias.

use super::Affine;
use crate::Module;
use crate::functional::linear::linear;
use crate::functional::linear::{Matrix, Projected};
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
            affine: Affine::new(weight.tensor, ()),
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

/// Rows on chip, all of them live.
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
        self.affine.forward(device, Live::all().with(input))
    }
}

/// Rows into the caller's.
impl<'o, X, Y, In: AxisName, Out: AxisName, Chips: M, T, O> Module<(X, &'o mut O)>
    for Linear<In, Out, Chips, T>
where
    Affine<T, ()>: Module<(X, &'o mut O), Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, args: (X, &'o mut O)) -> Y {
        self.affine.forward(device, args)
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
        linear(device, (input, self.tensor(), &(), &mut output));
        output
    }
}
