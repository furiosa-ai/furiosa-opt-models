//! Activation functions, each one function of one element, the gated MLP's SwiGLU, and the
//! elementwise arithmetic they share.

use crate::Module;
use crate::functional::attention::packed::Timestep;
use crate::functional::normalization::Spread;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use elementwise::{Flat, Registers, Rows, Window};
use furiosa_opt_std::prelude::*;
pub use softplus::Softplus;

pub mod elementwise;
pub mod softplus;
pub mod swiglu;

/// `silu(gate) * up` of rows packed as their gate features followed by their up features.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct SwiGlu;

/// Elementwise activation selected by a model's configuration.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// max(x, 0).
    Relu,
    /// x * Phi(x), using the normal cumulative distribution.
    Gelu,
    /// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
    NewGelu,
    /// x * sigmoid(x).
    Silu,
    /// x * sigmoid(1.702 * x).
    QuickGelu,
}

type FlatE<E> = m![{ Symbol<Flat<E>> }];

/// max(x, 0) on a single-chip tensor or arbitrary DM layout.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Relu;

impl<D: Scalar, S: M, Chips: M + 'static> Module<&HbmTensor<D, Chips, S>> for Relu {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, S>) -> Self::Output {
        todo!("NPU rectified linear unit")
    }
}

/// x * sigmoid(1.702 * x) on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct QuickGelu;

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for QuickGelu
{
    type Output = HbmTensor<D, Chips, S>;

    /// Each window's `x * sigmoid(1.702 x)` in FP32, `x` held in the stash.
    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            map(
                device,
                Map::<Rows<f32, S, Chips>>::on(|x| x.stash().mul(1.702_f32).sigmoid().mul1(Stash)),
                input.view(),
            )
        })
    }
}

/// Exact x * Phi(x) on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct Gelu;

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for Gelu
{
    type Output = HbmTensor<D, Chips, S>;

    /// Each window's `x / 2 * (1 + erf(x / sqrt(2)))` in FP32, in two DM round trips: the error
    /// function, then its product with `x`.
    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            let source = contramap::<Registers<S, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
                &mut *device,
                input.view(),
            );
            let erf = map(
                &mut *device,
                Map::<Rows<f32, S, Chips>>::on(|x| x.mul(core::f32::consts::FRAC_1_SQRT_2).erf()),
                input.view(),
            );
            zip_with(
                device,
                ZipWith::<Rows<f32, S, Chips>>::on(|erf, x| erf.add(1_f32).mul(x).mul1(0.5_f32)),
                (erf.view(), &source),
            )
        })
    }
}

/// Tanh GELU approximation on a single-chip tensor, with coefficient 0.044715.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct NewGelu;

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for NewGelu
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| new_gelu_rows(device, &input))
    }
}

/// x * sigmoid(x), preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Silu;

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<&HbmTensor<D, Chips, S>> for Silu
{
    type Output = HbmTensor<D, Chips, S>;

    /// Each window's `x * sigmoid(x)` in FP32, `x` held in the stash.
    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            map(
                device,
                Map::<Rows<f32, S, Chips>>::on(|x| x.stash().sigmoid().mul(Stash)),
                input.view(),
            )
        })
    }
}

/// 1 / (1 + exp(-x)), preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Sigmoid;

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<&HbmTensor<D, Chips, S>> for Sigmoid
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            map(
                device,
                Map::<Rows<f32, S, Chips>>::on(|x| x.sigmoid()),
                input.view(),
            )
        })
    }
}

/// Hyperbolic tangent on a single-chip tensor.
#[derive(Default, Clone, Copy, DeviceSend, Transfer)]
pub struct Tanh;

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for Tanh
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            map(
                device,
                Map::<Rows<f32, S, Chips>>::on(|x| x.tanh()),
                input.view(),
            )
        })
    }
}

/// `x * sigmoid(x)` of every row of one launch in feature slices, in FP32, rounded to BF16 once;
/// the result keeps their live rows.
impl<'x, W: AxisName, R: AxisName, Chips: M + 'static> Module<&'x Live<Spread<W, R, Chips>, R>>
    for Silu
{
    type Output = Live<Spread<W, R, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Live<Spread<W, R, Chips>, R>,
    ) -> Self::Output {
        let value = map(
            device,
            Map::<Spread<W, R, Chips>>::on(|x| x.stash().sigmoid().mul(Stash)),
            input.value().view(),
        );
        input.with(value)
    }
}

/// `bf16(silu(t))` of each timestep's time embedding, FP32 inside and rounded once.
impl<In: AxisName, Chips: M> Module<HbmTensorView<'_, f32, Chips, m![Timestep, In]>> for Silu {
    type Output = DmTensor<bf16, Chips, m![2], m![1 # 256], m![Timestep, In]>;

    fn forward(
        &self,
        device: &mut Device,
        time: HbmTensorView<'_, f32, Chips, m![Timestep, In]>,
    ) -> Self::Output {
        let in_dm = contramap::<
            DmTensor<f32, Chips, m![2], m![1 # 256], m![Timestep, In]>,
            { Transport::Tdma },
            (),
            _,
        >(device, time);
        map(
            device,
            Map::<Self::Output>::on(|x| x.stash().sigmoid().mul(Stash)),
            in_dm.view(),
        )
    }
}

/// `x / 2 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))` in FP32 over three DM round trips:
/// `1 + 0.044715 x^2`, the tanh of it times `sqrt(2/pi) x`, the product.
fn new_gelu_rows<D: CommitScalar<Lane = f32> + FetchCast<f32>, X: M, C: M, S: M, E: M + 'static>(
    device: &mut Device,
    input: &DmTensor<D, X, C, S, E>,
) -> DmTensor<f32, X, C, S, E> {
    const {
        assert!(
            E::SIZE.is_multiple_of(8)
                && E::SIZE * size_of::<f32>() <= crate::primitives::hardware::engine::VRF,
            "NewGelu keeps a slice's inputs in one register"
        );
    }
    type Values<D, X, C, S, E> = DmTensor<D, X, C, S, FlatE<E>>;
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let input = unsafe { input.view().reshape::<X, C, S, FlatE<E>>() };
    let source =
        contramap::<VrfTensor<f32, X, C, S, FlatE<E>>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            input.clone(),
        );
    let square = zip_with(
        &mut *device,
        ZipWith::<Values<f32, X, C, S, E>>::on(|x, source| {
            x.mul(source).mul1(0.044715_f32).add(1_f32)
        }),
        (input, &source),
    );
    let tanh = zip_with(
        &mut *device,
        ZipWith::<Values<f32, X, C, S, E>>::on(|x, source| {
            x.mul(source).mul1(0.79788456_f32).tanh()
        }),
        (square.view(), &source),
    );
    let output = zip_with(
        device,
        ZipWith::<Values<f32, X, C, S, E>>::on(|x, source| x.add(1_f32).mul(source).mul1(0.5_f32)),
        (tanh.view(), &source),
    );
    // SAFETY: inverse of the local flattening above.
    unsafe { output.reshape() }
}

#[cfg(test)]
mod tests {
    use super::{Gelu, NewGelu, QuickGelu, Sigmoid, Tanh};
    use crate::Module;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![Gates = 4096, Rows = 8, Expanded = 15360];

    #[device(chip = 1)]
    fn sigmoid(
        device: &mut Device,
        input: &HbmTensor<bf16, m![1], m![Gates]>,
    ) -> HbmTensor<bf16, m![1], m![Gates]> {
        Sigmoid.forward(device, input)
    }

    /// The logistic function of each BF16 gate is its FP32 value rounded once, saturating at
    /// both ends.
    #[tokio::test(flavor = "current_thread")]
    async fn sigmoid_rounds_once() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(sigmoid.topology());
        let gates: Vec<bf16> = (0..Gates::SIZE)
            .map(|at| bf16::from_f32((at as f32 - 2048.0) / 50.0))
            .collect();
        let input = HostTensor::<bf16, m![Gates]>::from_vec(gates.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(sigmoid, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![Gates]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (gate, output) in gates.iter().zip(output) {
            let expected = bf16::from_f32(1.0 / (1.0 + (-gate.to_f32()).exp()));
            let gate = gate.to_f32();
            assert_eq!(output.to_bits(), expected.to_bits(), "sigmoid({gate})");
        }
    }

    #[device(chip = 1)]
    fn tanh<S: M + 'static>(
        device: &mut Device,
        input: &HbmTensor<f32, m![1], S>,
    ) -> HbmTensor<f32, m![1], S> {
        Tanh.forward(device, input)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn scalar_tanh() {
        let mut device = crate::tests::open(tanh.topology());
        for value in [-3.0_f32, -0.25, 0.0, 0.25, 3.0] {
            let input: HbmTensor<f32, m![1], m![1]> =
                HostTensor::<f32, m![1]>::from_vec(vec![value])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let output = launch(tanh, (&mut device, &input)).await.unwrap();
            let output = output
                .to_host::<m![1]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            assert_eq!(output.len(), 1);
            assert!(
                (output[0] - value.tanh()).abs() <= 1e-5,
                "tanh({value}) = {}",
                output[0]
            );
        }
    }

    #[device(chip = 1)]
    fn activated<A, S: M + 'static>(
        device: &mut Device,
        activation: &A,
        input: &HbmTensor<bf16, m![1], S>,
    ) -> HbmTensor<bf16, m![1], S>
    where
        A: DeviceSend
            + for<'x> Module<&'x HbmTensor<bf16, m![1], S>, Output = HbmTensor<bf16, m![1], S>>,
    {
        activation.forward(device, input)
    }

    /// `activation` of each BF16 input of shape `S`, cycling over [-8, 8), on the device, within
    /// one BF16 step of `definition` in FP64, and within 2^-16 of it near zero.
    async fn matches<A, S: M + 'static>(activation: A, definition: fn(f64) -> f64)
    where
        A: DeviceSend
            + for<'x> Module<&'x HbmTensor<bf16, m![1], S>, Output = HbmTensor<bf16, m![1], S>>,
    {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let inputs: Vec<bf16> = (0..S::SIZE)
            .map(|at| bf16::from_f32((at % 4096) as f32 / 256.0 - 8.0))
            .collect();
        let input = HostTensor::<bf16, S>::from_vec(inputs.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(activated, (&mut device, &activation, &input))
            .await
            .unwrap()
            .to_host::<S>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (x, got) in inputs.iter().zip(output) {
            let (x, got) = (f64::from(x.to_f32()), f64::from(got.to_f32()));
            let want = definition(x);
            let step = (want.abs().log2().floor() - 7.0).exp2();
            assert!(
                (got - want).abs() <= step.max(2f64.powi(-16)),
                "{x}: {got} vs {want}"
            );
        }
    }

    /// GELU is `x Phi(x)` through the error function, not its tanh approximation.
    #[tokio::test(flavor = "current_thread")]
    async fn gelu_is_exact() {
        matches::<_, m![Gates]>(Gelu, |x| x / 2.0 * (1.0 + (x / 2f64.sqrt()).erf())).await;
    }

    /// Quick GELU is `x sigmoid(1.702 x)`.
    #[tokio::test(flavor = "current_thread")]
    async fn quick_gelu_is_a_scaled_sigmoid() {
        matches::<_, m![Gates]>(QuickGelu, |x| x / (1.0 + (-1.702 * x).exp())).await;
    }

    /// New GELU is the tanh approximation `x / 2 * (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`, also
    /// over rows of a width no power of two divides.
    #[tokio::test(flavor = "current_thread")]
    async fn new_gelu_is_the_tanh_approximation() {
        let definition = |x: f64| {
            x / 2.0
                * (1.0 + ((2.0 / core::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
        };
        matches::<_, m![Gates]>(NewGelu, definition).await;
        matches::<_, m![Rows, Expanded]>(NewGelu, definition).await;
    }
}
