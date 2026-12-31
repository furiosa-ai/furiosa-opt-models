//! Norms by a root mean square, over rows on chip or in HBM.

use crate::Module;
use crate::functional::linear::panels::FeaturePanels;
use crate::functional::normalization;
use crate::functional::normalization::panels::Rows;
use crate::functional::normalization::rms_norm::EPSILON;
use crate::functional::normalization::rms_norm::kernel::{Parts, Wholes};
use crate::functional::normalization::{Chunk, Epsilon, Spread, rms_norm};
use crate::modules::normalization::head::DeferredHeadNorm;
use crate::primitives::{Transport, contramap};
use crate::tensor::Parameter;
use crate::tensor::layout::Single;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use crate::tensor::scalar::F32;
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
    /// Per-feature gain: a learned scale, a [`Centered`](crate::functional::normalization::Centered) offset from one, or `()`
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

impl<Width: AxisName, Chips: M, Weight> Module<&HbmTensor<bf16, Chips, m![Width]>>
    for Rms<Weight, Epsilon<Chips>>
where
    for<'r> (
        &'r Spread<Width, Single, Chips>,
        &'r Weight,
        &'r Epsilon<Chips>,
    ): normalization::RmsNorm<Output = Spread<Width, Single, Chips>>,
{
    type Output = HbmTensor<bf16, Chips, m![Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Width]>,
    ) -> Self::Output {
        let input =
            contramap::<Spread<Width, Single, Chips>, { Transport::Tdma }, (), _>(device, input);
        let normalized = rms_norm(&mut *device, (&input, &self.weight, &self.epsilon));
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &normalized)
    }
}

impl<Width: AxisName, Rows: AxisName, Chips: M, Weight>
    Module<&HbmTensor<bf16, Chips, m![Rows, Width]>> for Rms<Weight, Epsilon<Chips>>
where
    for<'r> (
        &'r HbmTensor<bf16, Chips, m![Rows, Width]>,
        &'r Weight,
        &'r Epsilon<Chips>,
    ): normalization::RmsNorm<Output = HbmTensor<bf16, Chips, m![Rows, Width]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Rows, Width]>,
    ) -> Self::Output {
        rms_norm(device, (input, &self.weight, &self.epsilon))
    }
}

impl<W: AxisName, const EPSILON: usize, C: M, P, R: AxisName, T: AxisName>
    Module<&Live<Rows<R, W, C>, R, T>> for RmsNorm<W, EPSILON, C, P>
where
    for<'r> (&'r Spread<W, T, C>, &'r P, F32<EPSILON>):
        normalization::RmsNorm<Output = Spread<W, T, C>>,
{
    type Output = Live<FeaturePanels<W, Chunk<W>, R, T, C>, R, T>;

    fn forward(&self, device: &mut Device, input: &Live<Rows<R, W, C>, R, T>) -> Self::Output {
        input.with(FeaturePanels::normalize(
            device,
            |device, rows| self.forward(device, rows),
            input.value(),
            &input.with(()),
        ))
    }
}

impl<
    'a,
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    const EPSILON: usize,
    X: M,
    C: M,
    S: M,
    Rows: M + 'static,
    Part: Count + 'static,
    Gain,
> Module<&'a Parts<D, X, C, S, Rows, Width, Part>> for RmsNorm<Width, EPSILON, X, Gain>
where
    for<'r> (
        &'r Parts<D, X, C, S, Rows, Width, Part>,
        &'r Gain,
        F32<EPSILON>,
    ): normalization::RmsNorm<Output = Parts<bf16, X, C, S, Rows, Width, Part>>,
{
    type Output = Parts<bf16, X, C, S, Rows, Width, Part>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'a Parts<D, X, C, S, Rows, Width, Part>,
    ) -> Self::Output {
        rms_norm(device, (rows, &self.weight, F32::<EPSILON>))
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
        rms_norm(device, (rows, self.weight.borrow(), F32::<EPSILON>))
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
        rms_norm(device, (rows, gain, F32::<EPSILON>))
    }
}

impl<Width: AxisName, const EPSILON: usize, Chips: M, Table>
    Module<&HbmTensor<bf16, Chips, m![Width]>> for RmsNorm<Width, EPSILON, Chips, Table>
where
    for<'r> (&'r Spread<Width, Single, Chips>, &'r Table, F32<EPSILON>):
        normalization::RmsNorm<Output = Spread<Width, Single, Chips>>,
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

    // The rows' chip mapping decides how many chips a launch of the norm runs on.
    const TOPOLOGY: Topology = Topology {
        chips: Chips::SIZE as u8,
        pes: 8,
    };

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, Chips, m![R, Width]>,
    ) -> Self::Output {
        rms_norm(device, (input, self.weight.tensor(), F32::<EPSILON>))
    }
}
