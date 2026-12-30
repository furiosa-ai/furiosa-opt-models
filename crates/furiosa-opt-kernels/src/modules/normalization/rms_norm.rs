//! Norms by a root mean square, over rows on chip or in HBM.

use crate::Module;
use crate::functional::linear::panels::FeaturePanels;
use crate::functional::normalization::gain::{Epsilon, Gain};
use crate::functional::normalization::panels::{Rows, normalize};
use crate::functional::normalization::rms_norm::kernel::{by_part, whole};
use crate::functional::normalization::rms_norm::rows::{Parts, Wholes, norm_rows};
use crate::functional::normalization::rms_norm::{EPSILON, SliceReduce, spread};
use crate::functional::normalization::span::{FEW, Owned, Scale, Span, normalize_span, reach};
use crate::functional::normalization::{Chunk, Learned, Spread, gain};
use crate::modules::normalization::head::DeferredHeadNorm;
use crate::primitives::hardware::layout::Single;
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use crate::tensor::{Chip, Parameter};
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// BF16 rows times learned weights, divided by sqrt(mean(x²) + epsilon).
/// EPSILON stores the FP32 bit pattern in a usize const parameter.
#[derive(DeviceSend, Transfer)]
pub struct RmsNorm<
    Width: AxisName,
    const EPSILON: usize = { self::EPSILON },
    Chips: M = m![1],
    P = Parameter<m![Width], Chips>,
> {
    pub weight: P,
    pub features: PhantomData<(Width, Chips)>,
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, P> RmsNorm<Width, EPSILON, Chips, P> {
    /// Retain one learned BF16 scale per feature on the same chip mapping as the input.
    pub const fn new(weight: P) -> Self {
        Self {
            weight,
            features: PhantomData,
        }
    }

    /// Borrow the retained per-feature scale.
    pub fn weight(&self) -> &P {
        &self.weight
    }
}

/// A copy reading the same scale; written out, as device code cannot clone a `PhantomData`.
impl<Width: AxisName, const EPSILON: usize, Chips: M, P: Clone> Clone
    for RmsNorm<Width, EPSILON, Chips, P>
{
    fn clone(&self) -> Self {
        Self::new(self.weight.clone())
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M> Default
    for RmsNorm<Width, EPSILON, Chips, ()>
{
    fn default() -> Self {
        Self::new(())
    }
}

/// An [`RmsNorm`] of unit gain, whose checkpoint stores no weight: it multiplies by a vector of
/// ones a load places, held as `T`, so it runs the learned norm's kernel.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct UnitRmsNorm<
    Width: AxisName,
    const EPSILON: usize = { self::EPSILON },
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![Width]>,
>(pub RmsNorm<Width, EPSILON, Chips, Parameter<m![Width], Chips, T>>);

impl<Width: AxisName, const EPSILON: usize, Chips: M> UnitRmsNorm<Width, EPSILON, Chips> {
    /// The norm multiplying by `ones`, which must hold one in every feature.
    pub const fn new(ones: Parameter<m![Width], Chips>) -> Self {
        Self(RmsNorm::new(ones))
    }
}

/// The learned norm a unit norm runs.
type Unit<Width, const EPSILON: usize, Chips, T> =
    RmsNorm<Width, EPSILON, Chips, Parameter<m![Width], Chips, T>>;

/// Typed RMS contract with runtime epsilon, FP32 statistics and source-dtype output.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Rms<Weight, Epsilon> {
    /// Per-feature gain: a learned scale, a [`Centered`](super::Centered) offset from one, or `()`
    /// for unit gain.
    pub weight: Weight,
    /// Device-resident scalar added to the mean square.
    pub epsilon: Epsilon,
}

impl<Weight, Epsilon> Rms<Weight, Epsilon> {
    pub fn new(weight: Weight, epsilon: Epsilon) -> Self {
        Self { weight, epsilon }
    }
}

impl<I, Width: AxisName, const EPSILON: usize, Chips: M, T> crate::Module<I>
    for UnitRmsNorm<Width, EPSILON, Chips, T>
where
    Unit<Width, EPSILON, Chips, T>: crate::Module<I>,
{
    type Output = <Unit<Width, EPSILON, Chips, T> as crate::Module<I>>::Output;

    fn forward(&self, device: &mut Device, input: I) -> Self::Output {
        Module::forward(&self.0, device, input)
    }
}

impl<D: Scalar, Source: Scalar, Width: AxisName, Count: AxisName, Chips: M + 'static>
    Module<&HbmTensor<Source, Chips, m![Count, Width]>>
    for Rms<HbmTensor<D, Chips, m![Width]>, HbmTensor<f32, Chips, m![1]>>
{
    type Output = HbmTensor<Source, Chips, m![Count, Width]>;

    fn forward(
        &self,
        _: &mut Device,
        _: &HbmTensor<Source, Chips, m![Count, Width]>,
    ) -> Self::Output {
        todo!("NPU RMS normalization with FP32 statistics and source-dtype output")
    }
}

/// Read BF16 rows into the normalizer's ordinary feature slices, then store its BF16 result.
/// This selects that kernel for short row sets, such as a decoder's query or key heads, without
/// requiring the whole row tiles of the HBM streaming implementation. The child owns the
/// normalizer's unchanged parameters; loading, borrowing and residency retain their names.
#[derive(DeviceSend, Transfer)]
pub struct PerRow<Norm>(pub Norm);

impl<R: AxisName, W: AxisName, C: M, Norm> Module<&HbmTensor<bf16, C, m![R, W]>> for PerRow<Norm>
where
    Norm: for<'x> Module<&'x Spread<W, R, C>, Output = Spread<W, R, C>>,
{
    type Output = HbmTensor<bf16, C, m![R, W]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<bf16, C, m![R, W]>) -> Self::Output {
        let input = contramap::<Spread<W, R, C>, { Transport::Tdma }, (), _>(device, input);
        let output = self.0.forward(&mut *device, &input);
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &output)
    }
}

impl<X, R: AxisName, T: AxisName, Norm: Clone> Module<Live<X, R, T>> for PerRow<Norm> {
    type Output = DeferredHeadNorm<X, R, T, Norm>;

    fn forward(&self, _: &mut Device, input: Live<X, R, T>) -> Self::Output {
        DeferredHeadNorm::new(input, self.0.clone())
    }
}

impl<Width: AxisName, Chips: M, Weight: Gain<Width, Chips>>
    Module<&HbmTensor<bf16, Chips, m![Width]>> for Rms<Weight, Epsilon<Chips>>
{
    type Output = HbmTensor<bf16, Chips, m![Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Width]>,
    ) -> Self::Output {
        let input =
            contramap::<Spread<Width, Single, Chips>, { Transport::Tdma }, (), _>(device, input);
        let normalized = self.weight.normalize(&mut *device, &input, &self.epsilon);
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &normalized)
    }
}

impl<Width: AxisName, Rows: AxisName, Chips: M, Weight: Gain<Width, Chips>>
    Module<&HbmTensor<bf16, Chips, m![Rows, Width]>> for Rms<Weight, Epsilon<Chips>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Rows, Width]>,
    ) -> Self::Output {
        gain::normalize_rows(device, input, &self.weight, &self.epsilon)
    }
}

impl<W: AxisName, const EPSILON: usize, C: M, P, R: AxisName, T: AxisName>
    Module<&Live<Rows<R, W, C>, R, T>> for RmsNorm<W, EPSILON, C, P>
where
    P: Learned<W, C>,
{
    type Output = Live<FeaturePanels<W, Chunk<W>, R, T, C>, R, T>;

    fn forward(&self, device: &mut Device, input: &Live<Rows<R, W, C>, R, T>) -> Self::Output {
        input.with(normalize(device, self, input.value(), &input.with(())))
    }
}

impl<
    'a,
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    const EPSILON: usize,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
    Part: Count + 'static,
    Gain: Learned<Width, X, C, S, Part>,
> Module<&'a Parts<D, X, C, S, Rows, Width, Part>> for RmsNorm<Width, EPSILON, X, Gain>
{
    type Output = Parts<bf16, X, C, S, Rows, Width, Part>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'a Parts<D, X, C, S, Rows, Width, Part>,
    ) -> Self::Output {
        by_part::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _>(device, rows, &self.weight)
    }
}

impl<
    'a,
    Width: AxisName,
    const EPSILON: usize,
    X: M,
    C: M,
    S: M,
    Rows: M + 'static,
    Gain: Borrow<DmTensor<bf16, X, C, S, m![Width]>>,
> Module<&'a Wholes<X, C, S, Rows, Width>> for RmsNorm<Width, EPSILON, X, Gain>
{
    type Output = Wholes<X, C, S, Rows, Width>;

    fn forward(&self, device: &mut Device, rows: &'a Wholes<X, C, S, Rows, Width>) -> Self::Output {
        whole::<{ Tu::Main }, EPSILON, _, _, _, _, _>(device, rows, self.weight.borrow())
    }
}

impl<'a, Width: AxisName, const EPSILON: usize, X: M, C: M, S: M, Rows: M + 'static>
    Module<(
        &'a Wholes<X, C, S, Rows, Width>,
        &'a DmTensor<bf16, X, C, S, m![Width]>,
    )> for RmsNorm<Width, EPSILON, X, ()>
{
    type Output = Wholes<X, C, S, Rows, Width>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, gain): (
            &'a Wholes<X, C, S, Rows, Width>,
            &'a DmTensor<bf16, X, C, S, m![Width]>,
        ),
    ) -> Self::Output {
        norm_rows::<{ Tu::Main }, EPSILON, _, _, _, _, _>(device, rows, gain)
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, Table>
    Module<&HbmTensor<bf16, Chips, m![Width]>> for RmsNorm<Width, EPSILON, Chips, Table>
where
    Table: Learned<Width, Chips>,
{
    type Output = HbmTensor<bf16, Chips, m![Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Width]>,
    ) -> Self::Output {
        let input =
            contramap::<Spread<Width, Single, Chips>, { Transport::Tdma }, (), _>(device, input);
        let normalized = self.forward(&mut *device, &input);
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &normalized)
    }
}

impl<D, Width: AxisName, R: AxisName, const EPSILON: usize, Chips: M, T>
    Module<&HbmTensor<D, Chips, m![R, Width]>>
    for RmsNorm<Width, EPSILON, Chips, Parameter<m![Width], Chips, T>>
where
    D: MaterializableScalar + FetchCast<f32>,
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, Chips, m![R, Width]>,
    ) -> Self::Output {
        spread::rms_norm::<D, Width, R, EPSILON, Chips, T>(device, input, self.weight.tensor())
    }
}

/// A norm whose gain is in HBM writes it to DM for each span it normalizes.
impl<Width: AxisName, R: AxisName, const EPSILON: usize> Module<&Live<Owned<Width, Span>, R>>
    for super::RmsNorm<Width, EPSILON, Chip>
{
    type Output = Live<Owned<Width, Span>, R>;

    fn forward(&self, context: &mut Device, rows: &Live<Owned<Width, Span>, R>) -> Self::Output {
        let staged = stage_gain(context, self);
        staged.forward(context, rows)
    }
}

/// The live rows of each cluster's half of a span, capped at the half; the norm keeps them.
impl<Width: AxisName, R: AxisName, const EPSILON: usize> Module<&Live<Owned<Width, Span>, R>>
    for super::RmsNorm<Width, EPSILON, Chip, Scale<Width, Span>>
{
    type Output = Live<Owned<Width, Span>, R>;

    fn forward(&self, context: &mut Device, rows: &Live<Owned<Width, Span>, R>) -> Self::Output {
        normalize_span::<_, EPSILON, _>(
            context,
            rows,
            reach::<Span>(rows.rows()) <= FEW,
            self.weight(),
        )
    }
}

/// A norm with its retained gain written once in DM, where its forward on a span's rows reads it.
pub(crate) fn stage_gain<Width: AxisName, const EPSILON: usize>(
    device: &mut Device,
    norm: &RmsNorm<Width, EPSILON, Chip>,
) -> RmsNorm<Width, EPSILON, Chip, Scale<Width, Span>> {
    RmsNorm::new(contramap::<
        DmTensor<_, _, _, _, _>,
        { Transport::Tdma },
        (),
        _,
    >(device, norm.weight().tensor()))
}
