//! Norms by a root mean square, over rows on chip or in HBM.

use crate::Module;
use crate::functional::attention::full::heads::tiles::Major;
use crate::functional::normalization;
use crate::functional::normalization::rms_norm::EPSILON;
use crate::functional::normalization::rms_norm::kernel::{Parts, Wholes};
use crate::functional::normalization::{Epsilon, Spread, rms_norm};
use crate::primitives::{Transport, contramap};
use crate::tensor::scalar::{F32, Readable};
use crate::tensor::{Parameter, hbm, layout::Single, live::Live, memory::Transfer, prelude::*};
use core::borrow::Borrow;
use core::marker::PhantomData;

/// Rows or heads divided by sqrt(mean(x²) + epsilon) and multiplied by a gain, with FP32
/// statistics. `Rotated` marks a per-head gain reordered with rotary pairs (`()` for unpermuted).
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct RmsNorm<
    Width: AxisName,
    E = F32<{ self::EPSILON }>,
    P: M = m![1],
    G = Parameter<m![Width], P>,
    const EPSILON: usize = { self::EPSILON },
    Rotated = (),
> {
    /// Per-feature gain: a learned scale, [`Ones`](crate::tensor::parameter::Ones) that no
    /// checkpoint stores, or `()` for unit gain.
    pub weight: G,
    /// Added to the mean square: an [`F32`] fixed when the kernel compiles, or a scalar on device.
    pub epsilon: E,
    pub features: PhantomData<(Width, P, Rotated)>,
}

impl<Width: AxisName, const E: usize, P: M, G, const EPSILON: usize, Rotated>
    RmsNorm<Width, F32<E>, P, G, EPSILON, Rotated>
{
    /// Retain one learned BF16 scale per feature on the same chip mapping as the input.
    pub const fn new(weight: G) -> Self {
        Self {
            weight,
            epsilon: F32,
            features: PhantomData,
        }
    }
}

/// A copy reading the same scale; written out, as device code cannot clone a `PhantomData`.
impl<Width: AxisName, const E: usize, P: M, G: Clone, const EPSILON: usize, Rotated> Clone
    for RmsNorm<Width, F32<E>, P, G, EPSILON, Rotated>
{
    fn clone(&self) -> Self {
        Self::new(self.weight.clone())
    }
}

impl<Width: AxisName, const E: usize, P: M, const EPSILON: usize, Rotated> Default
    for RmsNorm<Width, F32<E>, P, (), EPSILON, Rotated>
{
    fn default() -> Self {
        Self::new(())
    }
}

/// FP32 rows or head-flattened rows with FP32 gain and scalar epsilon.
impl<
    Head: AxisName,
    Width: AxisName,
    Count: AxisName,
    P: M + 'static,
    const EPSILON: usize,
    Rotated,
> Module<&HbmTensor<f32, P, m![Count, Width]>>
    for RmsNorm<Head, HbmTensor<f32, P, m![1]>, P, HbmTensor<f32, P, m![Head]>, EPSILON, Rotated>
{
    type Output = HbmTensor<f32, P, m![Count, Width]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, P, m![Count, Width]>) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Width::SIZE % Head::SIZE == 0) };
        todo!("NPU RMS normalization with FP32 statistics and source-dtype output")
    }
}

/// BF16 rows with BF16 gain and unpadded scalar epsilon.
impl<Width: AxisName, Count: AxisName, P: M + 'static, const EPSILON: usize, Rotated>
    Module<&HbmTensor<bf16, P, m![Count, Width]>>
    for RmsNorm<Width, HbmTensor<f32, P, m![1]>, P, HbmTensor<bf16, P, m![Width]>, EPSILON, Rotated>
{
    type Output = HbmTensor<bf16, P, m![Count, Width]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<bf16, P, m![Count, Width]>) -> Self::Output {
        todo!("NPU RMS normalization with FP32 statistics and source-dtype output")
    }
}

/// BF16 head-flattened rows with owned FP32 gain and scalar epsilon.
impl<Head: AxisName, Width: AxisName, Count: AxisName, P: M, const EPSILON: usize, Rotated>
    Module<&HbmTensor<bf16, P, m![Count, Width]>>
    for RmsNorm<Head, HbmTensor<f32, P, m![1]>, P, HbmTensor<f32, P, m![Head]>, EPSILON, Rotated>
{
    type Output = HbmTensor<bf16, P, m![Count, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, P, m![Count, Width]>,
    ) -> Self::Output {
        rms_norm(device, (input, &self.weight, &self.epsilon))
    }
}

/// BF16 head-flattened rows with borrowed FP32 gain and scalar epsilon.
impl<'w, Head: AxisName, Width: AxisName, Count: AxisName, P: M, const EPSILON: usize, Rotated>
    Module<&HbmTensor<bf16, P, m![Count, Width]>>
    for RmsNorm<
        Head,
        &'w HbmTensor<f32, P, m![1]>,
        P,
        &'w HbmTensor<f32, P, m![Head]>,
        EPSILON,
        Rotated,
    >
{
    type Output = HbmTensor<bf16, P, m![Count, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, P, m![Count, Width]>,
    ) -> Self::Output {
        rms_norm(device, (input, self.weight, self.epsilon))
    }
}

/// Live BF16 head-flattened rows with owned FP32 gain and scalar epsilon.
impl<Head: AxisName, Width: AxisName, Count: AxisName, P: M, const EPSILON: usize, Rotated>
    Module<Live<&HbmTensor<bf16, P, m![Count, Width]>, Count>>
    for RmsNorm<Head, HbmTensor<f32, P, m![1]>, P, HbmTensor<f32, P, m![Head]>, EPSILON, Rotated>
{
    type Output = Live<HbmTensor<bf16, P, m![Count, Width]>, Count>;

    fn forward(
        &self,
        device: &mut Device,
        input: Live<&HbmTensor<bf16, P, m![Count, Width]>, Count>,
    ) -> Self::Output {
        let mut output = hbm();
        rms_norm(
            device,
            (
                input.with(*input.value()),
                &mut output,
                &self.weight,
                &self.epsilon,
            ),
        );
        input.with(output)
    }
}

/// Live BF16 head-flattened rows with borrowed FP32 gain and scalar epsilon.
impl<'w, Head: AxisName, Width: AxisName, Count: AxisName, P: M, const EPSILON: usize, Rotated>
    Module<Live<&HbmTensor<bf16, P, m![Count, Width]>, Count>>
    for RmsNorm<
        Head,
        &'w HbmTensor<f32, P, m![1]>,
        P,
        &'w HbmTensor<f32, P, m![Head]>,
        EPSILON,
        Rotated,
    >
{
    type Output = Live<HbmTensor<bf16, P, m![Count, Width]>, Count>;

    fn forward(
        &self,
        device: &mut Device,
        input: Live<&HbmTensor<bf16, P, m![Count, Width]>, Count>,
    ) -> Self::Output {
        let mut output = hbm();
        rms_norm(
            device,
            (
                input.with(*input.value()),
                &mut output,
                self.weight,
                self.epsilon,
            ),
        );
        input.with(output)
    }
}

impl<Width: AxisName, P: M, Weight, const EPSILON: usize, Rotated>
    Module<&HbmTensor<bf16, P, m![Width]>>
    for RmsNorm<Width, Epsilon<P>, P, Weight, EPSILON, Rotated>
where
    for<'r> (&'r Spread<Width, Single, P>, &'r Weight, &'r Epsilon<P>):
        normalization::RmsNorm<Output = Spread<Width, Single, P>>,
{
    type Output = HbmTensor<bf16, P, m![Width]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<bf16, P, m![Width]>) -> Self::Output {
        let input =
            contramap::<Spread<Width, Single, P>, { Transport::Tdma }, (), _>(device, input);
        let normalized = rms_norm(&mut *device, (&input, &self.weight, &self.epsilon));
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &normalized)
    }
}

impl<Width: AxisName, R: AxisName, P: M, Weight, const EPSILON: usize, Rotated>
    Module<&HbmTensor<bf16, P, m![R, Width]>>
    for RmsNorm<Width, Epsilon<P>, P, Weight, EPSILON, Rotated>
where
    for<'r> (
        &'r HbmTensor<bf16, P, m![R, Width]>,
        &'r Weight,
        &'r Epsilon<P>,
    ): normalization::RmsNorm<Output = HbmTensor<bf16, P, m![R, Width]>>,
{
    type Output = HbmTensor<bf16, P, m![R, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, P, m![R, Width]>,
    ) -> Self::Output {
        rms_norm(device, (input, &self.weight, &self.epsilon))
    }
}

/// Head-major rows, each head of `Head` features divided by its own root mean square.
impl<
    Head: AxisName,
    Width: AxisName,
    Count: AxisName,
    P: M,
    const E: usize,
    const EPSILON: usize,
    Rotated,
> Module<&Major<Count, Width, Head, P>> for RmsNorm<Head, F32<E>, P, (), EPSILON, Rotated>
{
    type Output = Major<Count, Width, Head, P>;

    fn forward(&self, device: &mut Device, input: &Major<Count, Width, Head, P>) -> Self::Output {
        rms_norm(device, (input, F32::<E>))
    }
}

impl<
    'a,
    D: Readable,
    Width: AxisName,
    const E: usize,
    P: M,
    C: M,
    S: M,
    R: M + 'static,
    Part: Count + 'static,
    Gain,
    const EPSILON: usize,
    Rotated,
> Module<&'a Parts<D, P, C, S, R, Width, Part>>
    for RmsNorm<Width, F32<E>, P, Gain, EPSILON, Rotated>
where
    for<'r> (&'r Parts<D, P, C, S, R, Width, Part>, &'r Gain, F32<E>):
        normalization::RmsNorm<Output = Parts<bf16, P, C, S, R, Width, Part>>,
{
    type Output = Parts<bf16, P, C, S, R, Width, Part>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'a Parts<D, P, C, S, R, Width, Part>,
    ) -> Self::Output {
        rms_norm(device, (rows, &self.weight, F32::<E>))
    }
}

impl<
    'a,
    Width: AxisName,
    const E: usize,
    P: M,
    C: M,
    S: Cells,
    R: Cells,
    Gain: Borrow<DmTensor<bf16, P, C, S, m![Width]>>,
    const EPSILON: usize,
    Rotated,
> Module<&'a Wholes<P, C, S, R, Width>> for RmsNorm<Width, F32<E>, P, Gain, EPSILON, Rotated>
{
    type Output = Wholes<P, C, S, R, Width>;

    fn forward(&self, device: &mut Device, rows: &'a Wholes<P, C, S, R, Width>) -> Self::Output {
        rms_norm(device, (rows, self.weight.borrow(), F32::<E>))
    }
}

impl<
    'a,
    Width: AxisName,
    const E: usize,
    P: M,
    C: M,
    S: Cells,
    R: Cells,
    const EPSILON: usize,
    Rotated,
>
    Module<(
        &'a Wholes<P, C, S, R, Width>,
        &'a DmTensor<bf16, P, C, S, m![Width]>,
    )> for RmsNorm<Width, F32<E>, P, (), EPSILON, Rotated>
{
    type Output = Wholes<P, C, S, R, Width>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, gain): (
            &'a Wholes<P, C, S, R, Width>,
            &'a DmTensor<bf16, P, C, S, m![Width]>,
        ),
    ) -> Self::Output {
        rms_norm(device, (rows, gain, F32::<E>))
    }
}

impl<Width: AxisName, const E: usize, P: M, Table, const EPSILON: usize, Rotated>
    Module<&HbmTensor<bf16, P, m![Width]>> for RmsNorm<Width, F32<E>, P, Table, EPSILON, Rotated>
where
    for<'r> (&'r Spread<Width, Single, P>, &'r Table, F32<E>):
        normalization::RmsNorm<Output = Spread<Width, Single, P>>,
{
    type Output = HbmTensor<bf16, P, m![Width]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<bf16, P, m![Width]>) -> Self::Output {
        let input =
            contramap::<Spread<Width, Single, P>, { Transport::Tdma }, (), _>(device, input);
        let normalized = self.forward(&mut *device, &input);
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &normalized)
    }
}

impl<D, Width: AxisName, R: AxisName, const E: usize, P: M, G, const EPSILON: usize, Rotated>
    Module<&HbmTensor<D, P, m![R, Width]>> for RmsNorm<Width, F32<E>, P, G, EPSILON, Rotated>
where
    D: Readable,
    for<'r> (&'r HbmTensor<D, P, m![R, Width]>, &'r G, F32<E>):
        normalization::RmsNorm<Output = HbmTensor<bf16, P, m![R, Width]>>,
{
    type Output = HbmTensor<bf16, P, m![R, Width]>;

    // The rows' chip mapping decides how many chips a launch of the norm runs on.
    const TOPOLOGY: Topology = Topology {
        chips: P::SIZE as u8,
        pes: 8,
    };

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, P, m![R, Width]>) -> Self::Output {
        rms_norm(device, (input, &self.weight, F32::<E>))
    }
}
