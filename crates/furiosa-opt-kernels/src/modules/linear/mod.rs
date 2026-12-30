//! Linear layers: a weight in the form a projection computes with, its optional bias, and the
//! functions each runs over rows on chip or in HBM.

use crate::Module;
use crate::functional::attention::gqa;
use crate::functional::attention::output::project_dense;
use crate::functional::embedding::gather;
use crate::functional::linear;
use crate::functional::linear::affine::{Bias, Context, Inputs, Outputs, Weights};
use crate::functional::linear::argmax::Candidates;
use crate::functional::linear::grouped::{Grouped, Layout};
use crate::functional::linear::kernel::{Result, Source, Stored};
use crate::functional::linear::panels::FeaturePanels;
use crate::functional::linear::projection::Vector;
use crate::functional::linear::rows::panels;
use crate::functional::linear::rows::panels::{PromptRows, blocked, linear_from};
use crate::functional::linear::sharded::Sharded;
use crate::functional::linear::stream::Columns;
use crate::functional::linear::{
    Matrix, Projected, affine, grouped, kernel, projection, rows, stream,
};
use crate::functional::normalization::Spread;
use crate::primitives::hardware::layout;
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::memory::{Memory, Transfer};
use crate::tensor::{Chip, Parameter};
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

pub mod joint;
mod quantized;
pub mod scaled;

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
        affine::columns(device, input, output, &self.weight, &self.bias)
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
        rows::Projection::new(self.tensor(), &()).forward(device, (input, output));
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

/// BF16 coefficients with an FP32 bias whose FP32 sums come out unrounded: its checkpoint's
/// `weight` and `bias`, held as `W` and `B`, the HBM tensors or borrows of them.
#[derive(DeviceSend)]
pub struct Unrounded<
    In: AxisName,
    Out: AxisName,
    Chips: M = m![1],
    W = HbmTensor<bf16, Chips, m![Out, In]>,
    B = HbmTensor<f32, Chips, m![Out]>,
>(pub Affine<W, B>, pub PhantomData<fn() -> (In, Out, Chips)>);

/// Rows in HBM project block by block into FP32 rows in HBM, each output's bias added to its sum.
impl<'x, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M, W, B>
    Module<&'x HbmTensor<bf16, Chips, m![Rows, In]>> for Unrounded<In, Out, Chips, W, B>
where
    W: Borrow<HbmTensor<bf16, Chips, m![Out, In]>>,
    B: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<f32, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![Rows, In]>,
    ) -> HbmTensor<f32, Chips, m![Rows, Out]> {
        let mut output = HbmTensor::new();
        let (weight, bias): (
            &HbmTensor<bf16, Chips, m![Out, In]>,
            &HbmTensor<f32, Chips, m![Out]>,
        ) = (self.0.weight.borrow(), self.0.bias.borrow());
        rows::Projection::new(weight, bias).forward(device, (input, &mut output));
        output
    }
}

/// A biased projection whose output rows come out head-major, each head's `H` features in order,
/// from its checkpoint's `weight` and `bias` held as `W` and `B`, owned or borrowed.
#[derive(DeviceSend, Transfer)]
pub struct PerHead<
    In: AxisName,
    Out: AxisName,
    H: AxisName,
    Chips: M = m![1],
    W = HbmTensor<bf16, Chips, m![Out, In]>,
    B = HbmTensor<f32, Chips, m![Out]>,
>(
    pub Affine<W, B>,
    pub PhantomData<fn() -> (In, Out, H, Chips)>,
);

/// Rows in HBM project block by block into head-major rows in HBM.
impl<'x, In: AxisName, Out: AxisName, H: AxisName, Rows: AxisName, Chips: M, W, B>
    Module<&'x HbmTensor<bf16, Chips, m![Rows, In]>> for PerHead<In, Out, H, Chips, W, B>
where
    W: Borrow<HbmTensor<bf16, Chips, m![Out, In]>>,
    B: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Out / ({ Symbol<H> }), Rows, Out % ({ Symbol<H> })]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![Rows, In]>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        let (weight, bias): (
            &HbmTensor<bf16, Chips, m![Out, In]>,
            &HbmTensor<f32, Chips, m![Out]>,
        ) = (self.0.weight.borrow(), self.0.bias.borrow());
        rows::Projection::new(weight, bias).forward(device, (input, &mut output));
        output
    }
}

/// Head-major rows in HBM, each head's rows in order, project block by block into HBM; the owned
/// projection runs as its borrowed view.
impl<'x, In: AxisName, Out: AxisName, H: AxisName, Rows: AxisName, Chips: M>
    Module<&'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), Rows, In % ({ Symbol<H> })]>>
    for Biased<In, Out, Chips>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), Rows, In % ({ Symbol<H> })]>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Out]> {
        Affine::new(&self.weight, &self.bias).forward(device, input)
    }
}

impl<'x, 'w, In: AxisName, Out: AxisName, H: AxisName, Rows: AxisName, Chips: M>
    Module<&'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), Rows, In % ({ Symbol<H> })]>>
    for Affine<&'w HbmTensor<bf16, Chips, m![Out, In]>, &'w HbmTensor<f32, Chips, m![Out]>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), Rows, In % ({ Symbol<H> })]>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Out]> {
        let mut output = HbmTensor::new();
        rows::Projection::new(self.weight, self.bias).forward(device, (input, &mut output));
        output
    }
}

/// BF16 coefficients with an FP32 bias.
pub type Biased<In, Out, Chips = m![1]> =
    Affine<HbmTensor<bf16, Chips, m![Out, In]>, HbmTensor<f32, Chips, m![Out]>>;

/// Rows in HBM project block by block into HBM, each output's bias added to its FP32 sum before
/// the one rounding; the owned projection runs as its borrowed view.
impl<'x, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M>
    Module<&'x HbmTensor<bf16, Chips, m![Rows, In]>> for Biased<In, Out, Chips>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![Rows, In]>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Out]> {
        Affine::new(&self.weight, &self.bias).forward(device, input)
    }
}

impl<'x, 'w, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M>
    Module<&'x HbmTensor<bf16, Chips, m![Rows, In]>>
    for Affine<&'w HbmTensor<bf16, Chips, m![Out, In]>, &'w HbmTensor<f32, Chips, m![Out]>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![Rows, In]>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Out]> {
        let mut output = HbmTensor::new();
        rows::Projection::new(self.weight, self.bias).forward(device, (input, &mut output));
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
        kernel::project_groups::<In, Out, Rows, V, U, W, Group>(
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
        kernel::project_bands(device, live, input, output, &self.weight)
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

impl<I: AxisName, O: AxisName, Chip: M, W: Matrix<Chip, In = I, Out = O>>
    Module<HbmTensorView<'_, bf16, Chip, m![I]>> for Affine<W, ()>
{
    type Output = Vector<O, Chip>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensorView<'_, bf16, Chip, m![I]>,
    ) -> Self::Output {
        projection::project_row::<I, O, Chip, W>(device, input, &self.weight)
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

#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Blocked<L, Block> {
    pub operation: L,
    pub block: PhantomData<fn() -> Block>,
}

impl<I, O, WholeI, WholeO, H, R, T, C, X> Module<&Live<FeaturePanels<I, H, R, T, C>, R, T>>
    for Affine<Sharded<I, O, WholeI, WholeO, C, X>, ()>
where
    I: AxisName,
    O: AxisName,
    WholeI: AxisName,
    WholeO: AxisName,
    H: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
    X: Memory,
    X::Tensor<bf16, C, m![O, I]>: Borrow<HbmTensor<bf16, C, m![O, I]>>,
{
    type Output = Live<PromptRows<R, O, C>, R, T>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<FeaturePanels<I, H, R, T, C>, R, T>,
    ) -> Self::Output {
        input.with(linear_from(
            device,
            self.weight.tensor(),
            input.value(),
            &input.with(()),
        ))
    }
}

impl<I, O, WholeI, WholeO, Heads, Head, R, T, C, X>
    Module<&Live<HbmTensor<bf16, C, m![R, Heads, Head]>, R, T>>
    for Affine<Sharded<I, O, WholeI, WholeO, C, X>, ()>
where
    I: AxisName,
    O: AxisName,
    WholeI: AxisName,
    WholeO: AxisName,
    Heads: AxisName,
    Head: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
    X: Memory,
    X::Tensor<bf16, C, m![O, I]>: Borrow<HbmTensor<bf16, C, m![O, I]>>,
{
    type Output = Live<PromptRows<R, O, C>, R, T>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<HbmTensor<bf16, C, m![R, Heads, Head]>, R, T>,
    ) -> Self::Output {
        panels::project_heads(device, input, self.weight.tensor())
    }
}

impl<I, O, WholeI, WholeO, H, OutBlock, R, T, C, X>
    Module<&Live<FeaturePanels<I, H, R, T, C>, R, T>>
    for Blocked<Affine<Sharded<I, O, WholeI, WholeO, C, X>, ()>, OutBlock>
where
    I: AxisName,
    O: AxisName,
    WholeI: AxisName,
    WholeO: AxisName,
    H: AxisName,
    OutBlock: AxisName,
    R: AxisName,
    T: AxisName,
    C: M + 'static,
    X: Memory,
    X::Tensor<bf16, C, m![O, I]>: Borrow<HbmTensor<bf16, C, m![O, I]>>,
{
    type Output = Live<FeaturePanels<O, OutBlock, R, T, C>, R, T>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Live<FeaturePanels<I, H, R, T, C>, R, T>,
    ) -> Self::Output {
        input.with(blocked(
            device,
            self.operation.weight.tensor(),
            input.value(),
            &input.with(()),
        ))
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
        stream::rank(device, input, candidates, &self.weight, &self.bias)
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
        stream::score(device, input, scores, &self.weight, &self.bias)
    }
}

impl<'w, H: AxisName, V: AxisName, R: AxisName> Module<&mut gather::Rows<'_, bf16, H, R>>
    for Affine<&'w HbmTensor<bf16, Chip, m![V, H]>, &'w HbmTensor<f32, Chip, m![V]>>
{
    type Output = HbmTensor<f32, Chip, m![R, V]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &mut gather::Rows<'_, bf16, H, R>,
    ) -> Self::Output {
        stream::score_rows(device, input, self.weight, self.bias)
    }
}

impl<'x, 'o, In: AxisName, Out: AxisName, R: AxisName, Chips: M + 'static, X: Memory>
    Module<(
        &'x HbmTensor<bf16, Chips, m![R, In]>,
        &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
    )> for Linear<In, Out, Chips, Grouped<In, Out, Chips, X>>
where
    X::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'x HbmTensor<bf16, Chips, m![R, In]>,
            &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
        ),
    ) {
        grouped::project(device, input, output, &self.affine.weight)
    }
}

impl<'x, In: AxisName, Out: AxisName, R: AxisName, Chips: M + 'static, X: Memory>
    Module<&'x HbmTensor<bf16, Chips, m![R, In]>>
    for Linear<In, Out, Chips, Grouped<In, Out, Chips, X>>
where
    X::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, In]>,
    ) -> HbmTensor<bf16, Chips, m![R, Out]> {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output));
        output
    }
}

impl<
    'x,
    'r,
    'o,
    In: AxisName,
    Out: AxisName,
    R: AxisName,
    B: AxisName,
    Chips: M + 'static,
    X: Memory,
>
    Module<(
        &'r Live<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
        &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
    )> for Linear<In, Out, Chips, Grouped<In, Out, Chips, X>>
where
    X::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = Live<(), R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'r Live<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
            &'o mut HbmTensor<bf16, Chips, m![R, Out]>,
        ),
    ) -> Self::Output {
        grouped::project_prefix(device, input, output, &self.affine.weight)
    }
}

/// Allocate the usual row envelope and initialize only its checked work prefix. The owned result
/// carries that interval; allocation rows outside it are not initialized or exposed as work.
impl<'x, 'r, In: AxisName, Out: AxisName, R: AxisName, B: AxisName, Chips: M + 'static, X: Memory>
    Module<&'r Live<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>>
    for Linear<In, Out, Chips, Grouped<In, Out, Chips, X>>
where
    X::Tensor<bf16, Chips, Layout<In, Out>>: Borrow<HbmTensor<bf16, Chips, Layout<In, Out>>>,
{
    type Output = Live<HbmTensor<bf16, Chips, m![R, Out]>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'r Live<&'x HbmTensor<bf16, Chips, m![R, In]>, R, B>,
    ) -> Live<HbmTensor<bf16, Chips, m![R, Out]>, R> {
        let mut output = HbmTensor::new();
        self.forward(device, (input, &mut output)).with(output)
    }
}

impl<
    'x,
    Hidden: AxisName,
    QWidth: AxisName,
    Rows: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Matrix,
> Module<&'x Live<gqa::Attended<Rows, KvHeads, Groups, Head>, Rows>> for Affine<Matrix, ()>
where
    Matrix: linear::Matrix<Chip, In = QWidth, Out = Hidden>
        + Borrow<HbmTensor<bf16, Chip, m![Hidden, QWidth]>>,
{
    type Output = Live<Spread<Hidden, Rows>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<gqa::Attended<Rows, KvHeads, Groups, Head>, Rows>,
    ) -> Self::Output {
        project_dense(device, input, &self.weight)
    }
}
