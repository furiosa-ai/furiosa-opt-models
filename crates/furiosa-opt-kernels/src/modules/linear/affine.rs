//! A weight with its optional bias, and the projection that every form of weight runs.

use crate::Module;
use crate::functional::linear::affine::{Bias, Context, Inputs, Outputs, Weights};
use crate::functional::linear::argmax::Candidates;
use crate::functional::linear::kernel::{Result, Source, Stored};
use crate::functional::linear::projection::Vector;
use crate::functional::linear::stream::Columns;
use crate::functional::linear::{Matrix, affine, kernel, projection, stream};
use crate::functional::normalization::Spread;
use crate::primitives::hardware::layout;
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Projection coefficients in the device form a projection computes with.
#[derive(Clone, DeviceSend, Transfer)]
pub struct Affine<Matrix, Offset> {
    /// Projection weights in [output, input] order, or a quantized weight/scale tuple.
    pub weight: Matrix,
    /// Per-output offsets; the chosen weight form determines the no-bias representation.
    pub bias: Offset,
}

impl<Matrix, Offset> Affine<Matrix, Offset> {
    /// Retain the weight and bias representations for the selected projection form.
    pub fn new(weight: Matrix, bias: Offset) -> Self {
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

/// Dense [output, input] coefficients with zero or one per-output bias tensor.
pub(crate) type Coefficients<D, In, Out, const BIAS: usize> = Affine<
    HbmTensor<D, m![1], m![{ Symbol<Outputs<Out>> }, { Symbol<Inputs<In>> }]>,
    [HbmTensor<D, m![1], m![{ Symbol<Outputs<Out>> }]>; BIAS],
>;

impl<D: Scalar, W: Scalar, In: AxisName, Out: AxisName, Rows: AxisName, const BIAS: usize>
    Module<&HbmTensor<D, m![1], m![Rows, In]>> for Coefficients<W, In, Out, BIAS>
{
    type Output = HbmTensor<D, m![1], m![Rows, Out]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, m![1], m![Rows, In]>) -> Self::Output {
        const { assert!(BIAS <= 1) };
        todo!("NPU affine projection over contiguous rows")
    }
}

impl<D: Scalar, W: Scalar, In: AxisName, Out: AxisName, Rows: AxisName, const BIAS: usize>
    Module<HbmTensor<D, m![1], m![Rows, In]>> for Coefficients<W, In, Out, BIAS>
{
    type Output = HbmTensor<D, m![1], m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensor<D, m![1], m![Rows, In]>,
    ) -> Self::Output {
        self.forward(device, &input)
    }
}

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

impl<X: MaterializableScalar + FetchCast<f32>, In: AxisName, Rows: AxisName>
    Module<(
        &HbmTensor<X, m![1], m![Rows, In]>,
        &mut HbmTensor<f32, m![1], m![Rows, { Symbol<affine::Columns> }]>,
    )> for Affine<Weights<In>, Bias>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &HbmTensor<X, m![1], m![Rows, In]>,
            &mut HbmTensor<f32, m![1], m![Rows, { Symbol<affine::Columns> }]>,
        ),
    ) {
        affine::linear(device, input, output, &self.weight, &self.bias)
    }
}

impl<X: MaterializableScalar + FetchCast<f32>, In: AxisName, Rows: AxisName>
    Module<&mut Context<'_, X, In, Rows>> for Affine<Weights<In>, Bias>
{
    type Output = ();

    fn forward(&self, device: &mut Device, context: &mut Context<'_, X, In, Rows>) {
        let (input, _) = context.input.stage(device);
        self.forward(device, (&input, &mut context.output));
    }
}

impl<D: Scalar, W: Scalar, In: AxisName, Out: AxisName, Rows: AxisName, const BIAS: usize>
    Module<HbmTensor<D, m![1], m![Rows, In]>>
    for Affine<HbmTensor<W, m![1], m![Out, In]>, [HbmTensor<W, m![1], m![Out]>; BIAS]>
{
    type Output = HbmTensor<D, m![1], m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensor<D, m![1], m![Rows, In]>,
    ) -> Self::Output {
        self.forward(device, &input)
    }
}

/// The live row groups of a launch's rows projected by the dense contraction, in the feature
/// slices the next projection reads; the projected rows keep the launch's live rows.
impl<'x, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M, S: M, F: M, W>
    Module<&'x Live<DmTensor<bf16, m![1], Chips, S, m![Rows, { F }]>, Rows>> for Affine<W, ()>
where
    W: Matrix<In = In, Out = Out>,
{
    type Output = Live<Spread<Out, Rows>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<DmTensor<bf16, m![1], Chips, S, m![Rows, { F }]>, Rows>,
    ) -> Self::Output {
        let mut output = DmTensor::new();
        let projected = self.forward(
            &mut *device,
            (
                input.with(PhantomData::<Rows>),
                input.value().view(),
                |at| layout::RowGroups::<Rows>::group(input.value().view(), at),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view(), output.view_mut()));
        input.with(output)
    }
}

impl<In, Out, Rows, V, U, W, Group> Module<(Live<PhantomData<Rows>, Rows>, V, Group)>
    for Affine<W, ()>
where
    In: AxisName,
    Out: AxisName,
    Rows: AxisName,
    V: Source<Chips = m![1]>,
    U: Source<Chips = m![1]>,
    W: Matrix<In = In, Out = Out>,
    Group: Fn(usize) -> U,
{
    type Output = Result<In, Out, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        (live, input, group): (Live<PhantomData<Rows>, Rows>, V, Group),
    ) -> Self::Output {
        kernel::linear_groups::<In, Out, Rows, V, U, W, Group>(
            device,
            live,
            input,
            group,
            &self.weight,
        )
    }
}

impl<'i, 'o, In, Out, Rows, Window, S, O, W> Module<(Live<(), Rows>, &'i S, &'o mut O)>
    for Affine<W, ()>
where
    In: AxisName,
    Out: AxisName,
    Rows: AxisName,
    Window: AxisName,
    S: Stored<Rows = Rows>,
    O: Stored<Rows = Window>,
    W: Matrix<In = In, Out = Out>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (live, input, output): (Live<(), Rows>, &'i S, &'o mut O),
    ) {
        kernel::linear_bands(device, live, input, output, &self.weight)
    }
}

impl<I: AxisName, O: AxisName, Chip: M, W: Matrix<Chip, In = I, Out = O>>
    Module<HbmTensorView<'_, bf16, Chip, m![I]>> for Affine<W, ()>
{
    type Output = Vector<O, Chip>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensorView<'_, bf16, Chip, m![I]>,
    ) -> Self::Output {
        projection::linear::<I, O, Chip, W>(device, input, &self.weight)
    }
}

/// Every weight form projects a row through its view.
impl<I: AxisName, O: AxisName, Chip: M, W: Matrix<Chip, In = I, Out = O>> Module<&Vector<I, Chip>>
    for Affine<W, ()>
{
    type Output = Vector<O, Chip>;

    fn forward(&self, device: &mut Device, input: &Vector<I, Chip>) -> Self::Output {
        self.forward(device, input.view())
    }
}

/// A row read as its heads in order.
impl<I: AxisName, O: AxisName, Heads: AxisName, Head: AxisName, Chip: M, W>
    Module<&HbmTensor<bf16, Chip, m![Heads, Head]>> for Affine<W, ()>
where
    W: Matrix<Chip, In = I, Out = O>,
{
    type Output = Vector<O, Chip>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chip, m![Heads, Head]>,
    ) -> Self::Output {
        const { assert!(I::SIZE == Heads::SIZE * Head::SIZE) };
        let input: HbmTensorView<'_, bf16, Chip, m![I]> = input.view().relabel();
        self.forward(device, input)
    }
}

impl<'c, Hidden, V, Rows, Matrix, Offset, Chips: M + 'static>
    Module<(
        &Spread<Hidden, Rows, Chips>,
        &mut Candidates<'c, Hidden, V, Rows, Chips>,
    )> for Affine<Matrix, Offset>
where
    Hidden: AxisName,
    V: AxisName,
    Rows: AxisName,
    Matrix: Borrow<HbmTensor<bf16, Chips, m![V, Hidden]>>,
    Offset: Borrow<Columns<Hidden, V, f32, Chips>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, candidates): (
            &Spread<Hidden, Rows, Chips>,
            &mut Candidates<'c, Hidden, V, Rows, Chips>,
        ),
    ) {
        stream::linear_argmax(device, input, candidates, &self.weight, &self.bias)
    }
}

impl<Hidden, V, Rows, Matrix, Offset, Chips: M + 'static>
    Module<(
        &Spread<Hidden, Rows, Chips>,
        &mut HbmTensor<f32, Chips, m![Rows, V]>,
    )> for Affine<Matrix, Offset>
where
    Hidden: AxisName,
    V: AxisName,
    Rows: AxisName,
    Matrix: Borrow<HbmTensor<bf16, Chips, m![V, Hidden]>>,
    Offset: Borrow<Columns<Hidden, V, f32, Chips>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, scores): (
            &Spread<Hidden, Rows, Chips>,
            &mut HbmTensor<f32, Chips, m![Rows, V]>,
        ),
    ) {
        stream::linear(device, input, scores, &self.weight, &self.bias)
    }
}
