//! A weight with its optional bias, which every form of weight projects by.

use crate::Module;
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::functional::linear::{self, linear};
use crate::tensor::memory::Transfer;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Projection coefficients in the device form a projection computes with.
#[derive(Clone, DeviceSend, Transfer)]
pub struct Affine<Weight, Bias = ()> {
    /// Projection weights in [output, input] order, or a quantized form of them.
    pub weight: Weight,
    /// Per-output offsets, `()` for none.
    pub bias: Bias,
}

impl<Weight, Bias> Affine<Weight, Bias> {
    /// Retain the weight and bias representations for the selected projection form.
    pub fn new(weight: Weight, bias: Bias) -> Self {
        Self { weight, bias }
    }
}

/// The output features of `Heads` heads of `Head` features, as the contraction's one output axis.
#[derive(Clone, Debug)]
pub struct HeadWidth<Heads, Head>(PhantomData<(Heads, Head)>);

impl<Heads: AxisName, Head: AxisName> AxisName for HeadWidth<Heads, Head> {
    const NAME: Ident = Ident::new("HeadWidth");
    const SIZE: usize = Heads::SIZE * Head::SIZE;
}

impl<X, Y, Weight, Bias> Module<X> for Affine<Weight, Bias>
where
    for<'a> (X, &'a Weight, &'a Bias): linear::Linear<Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: X) -> Y {
        linear(device, (input, &self.weight, &self.bias))
    }
}

/// Rows by coefficients that no function projects yet, with zero or one bias tensor.
impl<D: Scalar, W: Scalar, In: AxisName, Out: AxisName, Rows: AxisName, const BIAS: usize>
    Module<&HbmTensor<D, m![1], m![Rows, In]>>
    for Affine<HbmTensor<W, m![1], m![Out, In]>, [HbmTensor<W, m![1], m![Out]>; BIAS]>
{
    type Output = HbmTensor<D, m![1], m![Rows, Out]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, m![1], m![Rows, In]>) -> Self::Output {
        const { assert!(BIAS <= 1) };
        todo!("NPU affine projection over contiguous rows")
    }
}

/// The same coefficients where one axis may be both the input's and the output's.
impl<D: Scalar, W: Scalar, In: AxisName, Out: AxisName, Rows: AxisName, const BIAS: usize>
    Module<&HbmTensor<D, m![1], m![Rows, In]>>
    for Affine<
        HbmTensor<W, m![1], m![{ Symbol<Outputs<Out>> }, { Symbol<Inputs<In>> }]>,
        [HbmTensor<W, m![1], m![{ Symbol<Outputs<Out>> }]>; BIAS],
    >
{
    type Output = HbmTensor<D, m![1], m![Rows, Out]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, m![1], m![Rows, In]>) -> Self::Output {
        const { assert!(BIAS <= 1) };
        todo!("NPU affine projection over contiguous rows")
    }
}
