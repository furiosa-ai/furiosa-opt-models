//! Activations, each elementwise over rows, as `torch.nn` names them.

use crate::Module;
use crate::functional::activation::{self, swiglu, swiglu::GateUp};
use crate::functional::elementwise;
use crate::functional::normalization::Spread;
use crate::functional::shape::packed::Timestep;
use crate::tensor::{
    hbm,
    layout::Cells,
    live::Live,
    memory::Transfer,
    prelude::*,
    scalar::{F32, Float},
};

/// `silu(gate) * up` of rows packed as their gate features followed by their up features.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct SwiGlu;

/// Exact x * Phi(x) on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct Gelu;

/// Tanh GELU approximation on a single-chip tensor, with coefficient 0.044715.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct NewGelu;

/// x * sigmoid(x), preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Silu;

/// Hyperbolic tangent on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct Tanh;

impl<D: Float, S: Cells, P: M + 'static> Module<&HbmTensor<D, P, S>> for Gelu {
    type Output = HbmTensor<D, P, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, P, S>) -> Self::Output {
        activation::gelu(device, input)
    }
}

impl<D: Float, S: Cells, P: M + 'static> Module<&HbmTensor<D, P, S>> for NewGelu {
    type Output = HbmTensor<D, P, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, P, S>) -> Self::Output {
        activation::gelu_tanh(device, input)
    }
}

impl<D: Float, S: Cells, P: M> Module<&HbmTensor<D, P, S>> for Silu {
    type Output = HbmTensor<D, P, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, P, S>) -> Self::Output {
        activation::silu(device, input)
    }
}

impl<D: Float, S: Cells, P: M + 'static> Module<&HbmTensor<D, P, S>> for Tanh {
    type Output = HbmTensor<D, P, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, P, S>) -> Self::Output {
        activation::tanh(device, input)
    }
}

impl<'x, W: AxisName, R: AxisName, P: M + 'static> Module<&'x Live<Spread<W, R, P>, R>> for Silu {
    type Output = Live<Spread<W, R, P>, R>;

    fn forward(&self, device: &mut Device, input: &'x Live<Spread<W, R, P>, R>) -> Self::Output {
        activation::silu(device, input)
    }
}

impl<I: AxisName, P: M> Module<HbmTensorView<'_, f32, P, m![Timestep, I]>> for Silu {
    type Output = DmTensor<bf16, P, m![2], m![1 # 256], m![Timestep, I]>;

    fn forward(
        &self,
        device: &mut Device,
        time: HbmTensorView<'_, f32, P, m![Timestep, I]>,
    ) -> Self::Output {
        activation::silu(device, time)
    }
}

/// `log(1 + exp(x))` for `x <= 20` and `x` above, preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Softplus;

impl<D: Float, S: Cells, P: M> Module<&HbmTensor<D, P, S>> for Softplus {
    type Output = HbmTensor<D, P, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, P, S>) -> Self::Output {
        activation::softplus(device, input)
    }
}

/// Rows in HBM, a tile of rows at a time; as for rows on chip, the SiLU of the gate rounds to
/// BF16 before it multiplies the up half.
impl<'x, I: AxisName, R: AxisName, P: M>
    Module<&'x HbmTensor<bf16, P, m![R, { Symbol<GateUp<I>> }]>> for SwiGlu
{
    type Output = HbmTensor<bf16, P, m![R, I]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, P, m![R, { Symbol<GateUp<I>> }]>,
    ) -> HbmTensor<bf16, P, m![R, I]> {
        let mut output = hbm();
        Module::forward(&SwiGlu, device, (input, &mut output));
        output
    }
}

impl<'a, 'b, D: Float, P: M, C: M, S: Cells, E: Cells>
    Module<(&'a DmTensor<D, P, C, S, E>, &'b DmTensor<D, P, C, S, E>)> for SwiGlu
{
    type Output = DmTensor<D, P, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (gate, up): (&'a DmTensor<D, P, C, S, E>, &'b DmTensor<D, P, C, S, E>),
    ) -> Self::Output {
        swiglu(device, (gate, up))
    }
}

impl<'x, 'y, I: AxisName, R: AxisName, P: M>
    Module<(
        &'x HbmTensor<bf16, P, m![R, { Symbol<GateUp<I>> }]>,
        &'y mut HbmTensor<bf16, P, m![R, I]>,
    )> for SwiGlu
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'x HbmTensor<bf16, P, m![R, { Symbol<GateUp<I>> }]>,
            &'y mut HbmTensor<bf16, P, m![R, I]>,
        ),
    ) {
        swiglu(device, (input, output))
    }
}

impl<'x, 'y, I: AxisName, R: AxisName, P: M, Capacity: AxisName>
    Module<(
        &'x HbmTensor<bf16, P, m![R, { Symbol<GateUp<I>> }]>,
        &'y mut HbmTensor<bf16, P, m![R, I]>,
        Live<(), Capacity>,
    )> for SwiGlu
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, output, live): (
            &'x HbmTensor<bf16, P, m![R, { Symbol<GateUp<I>> }]>,
            &'y mut HbmTensor<bf16, P, m![R, I]>,
            Live<(), Capacity>,
        ),
    ) {
        swiglu(device, (input, output, live))
    }
}

impl<'x, 'r, 'y, I: AxisName, R: AxisName, B: AxisName, P: M>
    Module<(
        &'r Live<&'x HbmTensor<bf16, P, m![R, { Symbol<GateUp<I>> }]>, R, B>,
        &'y mut HbmTensor<bf16, P, m![R, I]>,
    )> for SwiGlu
{
    type Output = Live<(), R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, output): (
            &'r Live<&'x HbmTensor<bf16, P, m![R, { Symbol<GateUp<I>> }]>, R, B>,
            &'y mut HbmTensor<bf16, P, m![R, I]>,
        ),
    ) -> Self::Output {
        swiglu(device, (input, output))
    }
}

/// The owned result carries only the work initialized by the checked prefix.
impl<'x, 'r, I: AxisName, R: AxisName, B: AxisName, P: M>
    Module<&'r Live<&'x HbmTensor<bf16, P, m![R, { Symbol<GateUp<I>> }]>, R, B>> for SwiGlu
{
    type Output = Live<HbmTensor<bf16, P, m![R, I]>, R>;
    fn forward(
        &self,
        device: &mut Device,
        input: &'r Live<&'x HbmTensor<bf16, P, m![R, { Symbol<GateUp<I>> }]>, R, B>,
    ) -> Self::Output {
        let mut output = hbm();
        Module::forward(self, device, (input, &mut output)).with(output)
    }
}

/// Asymmetric clamped SwiGLU: `silu(min(gate, upper)) * clamp(up, lower, upper)`.
impl<D: Float, S: Cells, Chips: M, const LOWER: usize, const UPPER: usize>
    Module<(
        &HbmTensor<D, Chips, S>,
        &HbmTensor<D, Chips, S>,
        F32<LOWER>,
        F32<UPPER>,
    )> for SwiGlu
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (gate, up, lower, upper): (
            &HbmTensor<D, Chips, S>,
            &HbmTensor<D, Chips, S>,
            F32<LOWER>,
            F32<UPPER>,
        ),
    ) -> Self::Output {
        const NEG_INF: usize = f32::NEG_INFINITY.to_bits() as usize;
        let gate = elementwise::clamp(&mut *device, (gate, F32::<NEG_INF>, upper));
        let up = elementwise::clamp(&mut *device, (up, lower, upper));
        let act = activation::silu(&mut *device, &gate);
        elementwise::mul(device, (&act, &up))
    }
}
