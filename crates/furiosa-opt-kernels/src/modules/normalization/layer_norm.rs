//! Norms by a mean and a variance, or by a Euclidean length.

use crate::Module;
use crate::functional::convolution::image::Image;
use crate::functional::normalization::layer_norm;
use crate::functional::normalization::layer_norm::EPSILON;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Per-row mean/variance normalization, then the checkpoint's `weight` scale and `bias`; `EPSILON`
/// holds epsilon's FP32 bits, which a load places in the `Epsilon` leaf.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct LayerNorm<Weight, Epsilon, const EPSILON: usize = { self::EPSILON }> {
    /// Learned scale per feature.
    pub weight: Weight,
    /// Learned offset per feature.
    pub bias: Weight,
    /// Scalar added to the variance before taking its square root.
    pub epsilon: Epsilon,
}

impl<Weight, Epsilon, const EPSILON: usize> LayerNorm<Weight, Epsilon, EPSILON> {
    pub fn new(weight: Weight, bias: Weight, epsilon: Epsilon) -> Self {
        Self {
            weight,
            bias,
            epsilon,
        }
    }
}

impl<Width: AxisName, Rows: AxisName, const EPSILON: usize>
    Module<&HbmTensor<f32, m![1], m![Rows, Width]>>
    for LayerNorm<HbmTensor<f32, m![1], m![Width]>, HbmTensor<f32, m![1], m![1]>, EPSILON>
{
    type Output = HbmTensor<f32, m![1], m![Rows, Width]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], m![Rows, Width]>) -> Self::Output {
        todo!("NPU layer normalization of FP32 rows with FP32 parameters")
    }
}

/// The owned norm runs as its borrowed view.
impl<D, W: AxisName, R: AxisName, Chips: M, const EPSILON: usize>
    Module<&HbmTensor<D, Chips, m![R, W]>>
    for LayerNorm<HbmTensor<bf16, Chips, m![W]>, HbmTensor<f32, Chips, m![1]>, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, m![R, W]>) -> Self::Output {
        let view: LayerNorm<_, _, EPSILON> =
            LayerNorm::new(&self.weight, &self.bias, &self.epsilon);
        view.forward(device, input)
    }
}

impl<'w, D, W: AxisName, R: AxisName, Chips: M, const EPSILON: usize>
    Module<&HbmTensor<D, Chips, m![R, W]>>
    for LayerNorm<&'w HbmTensor<bf16, Chips, m![W]>, &'w HbmTensor<f32, Chips, m![1]>, EPSILON>
where
    D: MaterializableScalar + FetchCast<f32>,
{
    type Output = HbmTensor<bf16, Chips, m![R, W]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, m![R, W]>) -> Self::Output {
        layer_norm::layer_norm(device, input, self.weight, self.bias, self.epsilon)
    }
}

/// Normalize each channel group over its channels and spatial extent with FP32 statistics.
#[derive(DeviceSend)]
pub struct GroupNorm<Channels: AxisName, Groups: AxisName> {
    /// Learned scale per channel.
    pub weight: HbmTensor<f32, m![1], m![Channels]>,
    /// Learned offset per channel.
    pub bias: HbmTensor<f32, m![1], m![Channels]>,
    /// Device-resident scalar added to each group's variance.
    pub epsilon: HbmTensor<f32, m![1], m![1]>,
    /// Compile-time channel group count; Channels must divide evenly into Groups.
    pub groups: PhantomData<Groups>,
}

impl<Channels: AxisName, Groups: AxisName, H: AxisName, W: AxisName> Module<&Image<Channels, H, W>>
    for GroupNorm<Channels, Groups>
{
    type Output = Image<Channels, H, W>;

    fn forward(&self, _: &mut Device, _: &Image<Channels, H, W>) -> Self::Output {
        const { assert!(Groups::SIZE > 0 && Channels::SIZE % Groups::SIZE == 0) };
        todo!(
            "NPU group normalization with FP32 statistics over each channel group and its spatial extent"
        )
    }
}

/// Divide each row by max(its Euclidean norm, epsilon); zero preserves unclamped division.
/// The caller supplies a finite, nonnegative epsilon scalar.
#[derive(DeviceSend)]
pub struct Normalize {
    /// Default lower bound for the row norm; an explicit input epsilon overrides it.
    pub epsilon: HbmTensor<f32, m![1], m![1]>,
}

impl<W: AxisName, N: AxisName>
    Module<(
        &HbmTensor<f32, m![1], m![N, W]>,
        &HbmTensor<f32, m![1], m![1]>,
    )> for Normalize
{
    type Output = HbmTensor<f32, m![1], m![N, W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<f32, m![1], m![N, W]>,
            &HbmTensor<f32, m![1], m![1]>,
        ),
    ) -> Self::Output {
        todo!("NPU row-wise L2 normalization with a caller-provided nonnegative epsilon")
    }
}

impl<W: AxisName, N: AxisName> Module<&HbmTensor<f32, m![1], m![N, W]>> for Normalize {
    type Output = HbmTensor<f32, m![1], m![N, W]>;

    fn forward(&self, device: &mut Device, rows: &HbmTensor<f32, m![1], m![N, W]>) -> Self::Output {
        self.forward(device, (rows, &self.epsilon))
    }
}

impl<W: AxisName, N: AxisName> Module<&mut HbmTensor<f32, m![1], m![N, W]>> for Normalize {
    type Output = HbmTensor<f32, m![1], m![N, W]>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &mut HbmTensor<f32, m![1], m![N, W]>,
    ) -> Self::Output {
        self.forward(device, &*rows)
    }
}

impl<W: AxisName, N: AxisName>
    Module<&mut (
        HbmTensor<f32, m![1], m![N, W]>,
        HbmTensor<f32, m![1], m![1]>,
    )> for Normalize
{
    type Output = HbmTensor<f32, m![1], m![N, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, epsilon): &mut (
            HbmTensor<f32, m![1], m![N, W]>,
            HbmTensor<f32, m![1], m![1]>,
        ),
    ) -> Self::Output {
        self.forward(device, (&*rows, &*epsilon))
    }
}
