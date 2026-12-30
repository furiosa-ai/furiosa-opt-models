//! Activations, each elementwise over rows, as `torch.nn` names them.

use crate::Module;
use crate::functional::activation;
use crate::functional::activation::softplus;
use crate::functional::activation::swiglu::{GateUp, rows, swiglu};
use crate::functional::attention::packed::Timestep;
use crate::functional::normalization::Spread;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// `silu(gate) * up` of rows packed as their gate features followed by their up features.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct SwiGlu;

/// max(x, 0) on a single-chip tensor or arbitrary DM layout.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Relu;

/// x * sigmoid(1.702 * x) on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct QuickGelu;

/// Exact x * Phi(x) on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct Gelu;

/// Tanh GELU approximation on a single-chip tensor, with coefficient 0.044715.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct NewGelu;

/// x * sigmoid(x), preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Silu;

/// 1 / (1 + exp(-x)), preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Sigmoid;

/// Hyperbolic tangent on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct Tanh;

impl<D: Scalar, S: M, Chips: M + 'static> Module<&HbmTensor<D, Chips, S>> for Relu {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, S>) -> Self::Output {
        todo!("NPU rectified linear unit")
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for QuickGelu
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        activation::quick_gelu(device, input)
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for Gelu
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        activation::gelu(device, input)
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for NewGelu
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        activation::new_gelu(device, input)
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<&HbmTensor<D, Chips, S>> for Silu
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        activation::silu(device, input)
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<&HbmTensor<D, Chips, S>> for Sigmoid
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        activation::sigmoid(device, input)
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for Tanh
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        activation::tanh(device, input)
    }
}

impl<'x, W: AxisName, R: AxisName, Chips: M + 'static> Module<&'x Live<Spread<W, R, Chips>, R>>
    for Silu
{
    type Output = Live<Spread<W, R, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<Spread<W, R, Chips>, R>,
    ) -> Self::Output {
        activation::silu_rows(device, input)
    }
}

impl<In: AxisName, Chips: M> Module<HbmTensorView<'_, f32, Chips, m![Timestep, In]>> for Silu {
    type Output = DmTensor<bf16, Chips, m![2], m![1 # 256], m![Timestep, In]>;

    fn forward(
        &self,
        device: &mut Device,
        time: HbmTensorView<'_, f32, Chips, m![Timestep, In]>,
    ) -> Self::Output {
        activation::silu_time(device, time)
    }
}

/// `log(1 + exp(x))` for `x <= 20` and `x` above, preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Softplus;

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<&HbmTensor<D, Chips, S>> for Softplus
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        softplus::softplus(device, input)
    }
}

/// Rows in HBM, a tile of rows at a time; as for rows on chip, the SiLU of the gate rounds to
/// BF16 before it multiplies the up half.
impl<'x, I: AxisName, R: AxisName, Chips: M>
    Module<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>> for SwiGlu
{
    type Output = HbmTensor<bf16, Chips, m![R, I]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
    ) -> HbmTensor<bf16, Chips, m![R, I]> {
        let mut output = HbmTensor::new();
        Module::forward(&SwiGlu, device, (input, &mut output));
        output
    }
}

impl<
    'a,
    'b,
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    Chips: M,
    Cluster: M,
    Slice: M,
    Elem: M + 'static,
>
    Module<(
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        &'b DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for SwiGlu
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (gate, up): (
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
            &'b DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        swiglu::<{ Tu::Main }, _, _, _, _, _>(device, gate, up)
    }
}

impl<'x, 'y, I: AxisName, R: AxisName, Chips: M>
    Module<(
        &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
        &'y mut HbmTensor<bf16, Chips, m![R, I]>,
    )> for SwiGlu
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
            &'y mut HbmTensor<bf16, Chips, m![R, I]>,
        ),
    ) {
        rows::gate_rows(device, input, output)
    }
}

impl<'x, 'y, I: AxisName, R: AxisName, Chips: M, Capacity: AxisName>
    Module<(
        &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
        &'y mut HbmTensor<bf16, Chips, m![R, I]>,
        Live<(), Capacity>,
    )> for SwiGlu
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output, live): (
            &'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
            &'y mut HbmTensor<bf16, Chips, m![R, I]>,
            Live<(), Capacity>,
        ),
    ) {
        rows::gate_live_rows(device, input, output, live)
    }
}

impl<'x, 'r, 'y, I: AxisName, R: AxisName, B: AxisName, Chips: M>
    Module<(
        &'r Live<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>, R, B>,
        &'y mut HbmTensor<bf16, Chips, m![R, I]>,
    )> for SwiGlu
{
    type Output = Live<(), R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'r Live<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>, R, B>,
            &'y mut HbmTensor<bf16, Chips, m![R, I]>,
        ),
    ) -> Self::Output {
        rows::gate_prefix(device, input, output)
    }
}

/// The owned result carries only the work initialized by the checked prefix.
impl<'x, 'r, I: AxisName, R: AxisName, B: AxisName, Chips: M>
    Module<&'r Live<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>, R, B>> for SwiGlu
{
    type Output = Live<HbmTensor<bf16, Chips, m![R, I]>, R>;
    fn forward(
        &self,
        device: &mut Device,
        input: &'r Live<&'x HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>, R, B>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        Module::forward(self, device, (input, &mut output)).with(output)
    }
}
