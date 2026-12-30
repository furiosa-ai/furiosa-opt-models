//! Norms of each attention head alone: its gain and epsilon over head rows in HBM or on chip.

use crate::Module;
use crate::functional::attention::Rows;
use crate::functional::attention::full::head::{Replicated, Scale};
use crate::functional::attention::full::heads::tiles;
use crate::functional::attention::full::heads::tiles::Major;
use crate::functional::attention::full::{head, heads};
use crate::functional::normalization::Scaled;
use crate::functional::{Begin, F32, normalization};
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use crate::tensor::{Chip, Parameter};
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Each head normalized alone over flattened feature columns, its `weight` gain in the order the
/// `Rotated` rotation pairs the features; `EPSILON` holds epsilon's FP32 bits, which a load places.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct HeadNorm<
    Head: AxisName,
    Chips: M = m![1],
    Parameter = HbmTensor<f32, Chips, m![Head]>,
    Epsilon = HbmTensor<f32, Chips, m![1]>,
    const EPSILON: usize = { normalization::EPSILON },
    Rotated = Head,
> {
    pub weight: Parameter,
    pub epsilon: Epsilon,
    pub head: PhantomData<(Head, Chips, Rotated)>,
}

/// Head-major RMS normalization with a fixed epsilon and no stored gain.
#[derive(DeviceSend, Transfer)]
pub struct UnitDivision<Head: AxisName, const EPSILON: usize>(pub PhantomData<fn() -> Head>);

impl<Head: AxisName, const EPSILON: usize> Clone for UnitDivision<Head, EPSILON> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Head: AxisName, const EPSILON: usize> core::marker::Copy for UnitDivision<Head, EPSILON> {}

/// [`HeadNorm`] over rows that come in no whole norm tile, such as one decoded row: a typed
/// contract without a kernel.
#[derive(DeviceSend)]
pub struct Untiled<Head: AxisName>(pub HeadNorm<Head>);

impl<Head: AxisName, Width: AxisName, Count: AxisName> Module<&Rows<f32, Count, Width>>
    for HeadNorm<Head>
{
    type Output = Rows<f32, Count, Width>;

    fn forward(&self, _: &mut Device, _: &Rows<f32, Count, Width>) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Width::SIZE % Head::SIZE == 0) };
        todo!("NPU per-head RMS normalization with shared head-width weight and FP32 statistics")
    }
}

impl<D: Scalar, Head: AxisName, Width: AxisName, Count: AxisName> Module<&Rows<D, Count, Width>>
    for Untiled<Head>
{
    type Output = Rows<D, Count, Width>;

    fn forward(&self, _: &mut Device, _: &Rows<D, Count, Width>) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Width::SIZE % Head::SIZE == 0) };
        todo!("NPU per-head RMS normalization of rows that come in no whole norm tile")
    }
}

impl<
    Head: AxisName,
    Width: AxisName,
    Count: AxisName,
    Chips: M,
    Parameter,
    Epsilon,
    const EPSILON: usize,
    Rotated,
> crate::Module<&HbmTensor<bf16, Chips, m![Count, Width]>>
    for HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
where
    Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
    Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Count, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Count, Width]>,
    ) -> Self::Output {
        heads::normalize::<Head, Width, Count, Chips, Parameter, Epsilon>(
            device,
            input,
            &self.weight,
            &self.epsilon,
        )
    }
}

impl<
    Head: AxisName,
    Width: AxisName,
    Count: AxisName,
    Chips: M,
    Parameter,
    Epsilon,
    const EPSILON: usize,
    Rotated,
> crate::Module<Live<&HbmTensor<bf16, Chips, m![Count, Width]>, Count>>
    for HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
where
    Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
    Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
{
    type Output = Live<HbmTensor<bf16, Chips, m![Count, Width]>, Count>;

    fn forward(
        &self,
        device: &mut Device,
        input: Live<&HbmTensor<bf16, Chips, m![Count, Width]>, Count>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        heads::normalize_live(
            device,
            input.with(*input.value()),
            &mut output,
            self.weight.borrow(),
            self.epsilon.borrow(),
        );
        input.with(output)
    }
}

impl<
    Head: AxisName,
    Width: AxisName,
    Count: AxisName,
    Chips: M,
    Parameter,
    Epsilon,
    const EPSILON: usize,
    Rotated,
> crate::Module<&Major<Count, Width, Head, Chips>>
    for HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
where
    Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
    Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
{
    type Output = Major<Count, Width, Head, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Major<Count, Width, Head, Chips>,
    ) -> Self::Output {
        tiles::normalize(device, input, &self.weight, &self.epsilon)
    }
}

impl<Head: AxisName, Width: AxisName, Count: AxisName, Chips: M, const EPSILON: usize>
    crate::Module<&Major<Count, Width, Head, Chips>> for UnitDivision<Head, EPSILON>
{
    type Output = Major<Count, Width, Head, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Major<Count, Width, Head, Chips>,
    ) -> Self::Output {
        tiles::divide::<Head, Width, Count, Chips, EPSILON>(device, input)
    }
}

/// A head norm whose gain the checkpoint stores, and the same norm with the gain written.
pub(crate) type Stored<Head, const EPSILON: usize> =
    HeadNorm<Head, Chip, Parameter<Replicated<Head>, Chip>, F32<EPSILON>>;

pub(crate) type Staged<Head, const EPSILON: usize> =
    HeadNorm<Head, Chip, Scale<Head>, F32<EPSILON>>;

/// The head norm's gain written, as a front's norm writes it before any rows arrive.
impl<Head: AxisName, Cap: AxisName, const EPSILON: usize> Module<(Begin<()>, Live<(), Cap>)>
    for Stored<Head, EPSILON>
{
    type Output = Staged<Head, EPSILON>;

    fn forward(&self, device: &mut Device, _: (Begin<()>, Live<(), Cap>)) -> Self::Output {
        head_pass(device, self)
    }
}

/// An absent head norm, `()`, writes nothing before the rows arrive...
impl<Cap: AxisName> Module<(Begin<()>, Live<(), Cap>)> for () {
    type Output = ();

    fn forward(&self, _: &mut Device, _: (Begin<()>, Live<(), Cap>)) {}
}

/// ...and leaves the head rows of a group's tiles as projected.
impl<C: M, P: M, R: M, Cap: AxisName> Module<(DmTensor<bf16, Chip, C, P, R>, Live<(), Cap>)>
    for ()
{
    type Output = DmTensor<bf16, Chip, C, P, R>;

    fn forward(
        &self,
        _: &mut Device,
        (rows, _): (DmTensor<bf16, Chip, C, P, R>, Live<(), Cap>),
    ) -> Self::Output {
        rows
    }
}

impl<Head: AxisName, L: M, K: M, C: M, P: M, const EPSILON: usize>
    Module<DmTensor<bf16, Chip, C, P, m![{ L }, { K }, Head]>> for Staged<Head, EPSILON>
{
    type Output = DmTensor<bf16, Chip, C, P, m![{ L }, { K }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: DmTensor<bf16, Chip, C, P, m![{ L }, { K }, Head]>,
    ) -> Self::Output {
        head::normalize_heads(device, rows, &self.weight, &self.epsilon)
    }
}

impl<Head: AxisName, L: M, K: M, C: M, P: M, Cap: AxisName, const EPSILON: usize>
    Module<(
        DmTensor<bf16, Chip, C, P, m![{ L }, { K }, Head]>,
        Live<(), Cap>,
    )> for Staged<Head, EPSILON>
{
    type Output = DmTensor<bf16, Chip, C, P, m![{ L }, { K }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, _): (
            DmTensor<bf16, Chip, C, P, m![{ L }, { K }, Head]>,
            Live<(), Cap>,
        ),
    ) -> Self::Output {
        self.forward(device, rows)
    }
}

/// Rows of `L` heads of `K` rows each known up to a factor of each row and head, normalized as
/// they are stored: the factor cancels but in epsilon.
impl<Head: AxisName, L: M, K: M, C: M, P: M, Cap: AxisName, const EPSILON: usize>
    Module<(
        Scaled<DmTensor<bf16, Chip, C, P, m![{ L }, { K }, Head]>>,
        Live<(), Cap>,
    )> for Staged<Head, EPSILON>
{
    type Output = DmTensor<bf16, Chip, C, P, m![{ L }, { K }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, _): (
            Scaled<DmTensor<bf16, Chip, C, P, m![{ L }, { K }, Head]>>,
            Live<(), Cap>,
        ),
    ) -> Self::Output {
        self.forward(device, rows.cancel())
    }
}

/// A head norm with its replicated gain written once in DM, where its forward reads it.
pub(crate) fn head_pass<Head: AxisName, const EPSILON: usize>(
    device: &mut Device,
    norm: &Stored<Head, EPSILON>,
) -> Staged<Head, EPSILON> {
    HeadNorm {
        weight: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
            device,
            norm.weight.tensor(),
        ),
        epsilon: F32,
        head: PhantomData,
    }
}

/// Panel-resident heads awaiting per-panel normalization and rotation in SRAM.
pub struct DeferredHeadNorm<X, R: AxisName, T: AxisName, Norm> {
    rows: Live<X, R, T>,
    norm: Norm,
}

impl<X, R: AxisName, T: AxisName, Norm> DeferredHeadNorm<X, R, T, Norm> {
    pub(crate) fn new(rows: Live<X, R, T>, norm: Norm) -> Self {
        Self { rows, norm }
    }

    pub(crate) fn work(&self) -> Live<(), R, T> {
        self.rows.with(())
    }

    pub(crate) fn value(&self) -> &X {
        self.rows.value()
    }

    pub(crate) fn norm(&self) -> &Norm {
        &self.norm
    }
}
