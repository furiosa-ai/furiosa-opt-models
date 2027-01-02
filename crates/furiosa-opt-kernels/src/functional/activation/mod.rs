//! Activation functions, each one function of one element, the gated MLP's SwiGLU, and the
//! elementwise arithmetic they share.

use crate::functional::elementwise::{Elements, Registers, Rows, Slices, Window};
use crate::functional::normalization::Spread;
use crate::functional::shape::packed::Timestep;
use crate::primitives::hardware::engine::VRF;
use crate::primitives::order::{Lanes as _, Own, Packets};
use crate::primitives::stage::Stash;
use crate::primitives::tag::{self, Guard};
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::{
    hbm,
    layout::{BroadcastClusters, Flat},
    live::Live,
    prelude::*,
    scalar::{F32, Float},
    view,
};

pub mod swiglu;

/// Above it torch's `softplus` returns its argument.
const THRESHOLD: f32 = 20.0;

/// The logistic function, optionally over signed `sqrt(max(|x|, CLAMP))`: [`sigmoid`].
pub trait Sigmoid {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

impl<D: Float, S: Cells, P: M> Sigmoid for &HbmTensor<D, P, S> {
    type Output = HbmTensor<D, P, S>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        Window::<S>::map(device, self, |device, input| {
            map(
                device,
                Map::<Rows<f32, S, P>>::on(|x| x.sigmoid()),
                input.view(),
            )
        })
    }
}

/// `sigmoid(copysign(sqrt(max(|x|, CLAMP)), x))` over `[R, W]` FP32 gates.
impl<R: AxisName, W: AxisName, P: M, const CLAMP: usize> Sigmoid
    for (&HbmTensor<f32, P, m![R, W]>, F32<CLAMP>)
{
    type Output = HbmTensor<f32, P, m![R, W]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const { assert!(R::SIZE <= 256) };
        type RowTile<R, W, P> = DmTensor<f32, P, BroadcastClusters, m![R # 256], m![W]>;
        type PaddedTile<R, W, P> = DmTensor<f32, P, BroadcastClusters, m![R # 256], m![W # 8]>;
        type RowOrder<W> = Packets<m![1], m![W # 8]>;
        let (input, floor) = self;
        let min_abs = f32::from(floor);
        let x_dm = contramap::<RowTile<R, W, P>, { Transport::Tdma }, (), _>(&mut *device, input);
        let x_pad = view::pad::<m![W # 8], _>(x_dm.view());
        let sign: PaddedTile<R, W, P> = map(
            &mut *device,
            Map::<PaddedTile<R, W, P>, RowOrder<W>>::tagged(
                [Cmp::Less(0.0f32), Cmp::False, Cmp::False, Cmp::False],
                |v| {
                    v.bits()
                        .and(0)
                        .or(tag::imm(Guard::set(0), (-1.0f32).to_bits() as i32)
                            .imm(Guard::all().into(), 1.0f32.to_bits() as i32))
                        .floats()
                },
            ),
            x_pad.clone(),
        );
        let clamped: PaddedTile<R, W, P> = map(
            &mut *device,
            Map::<PaddedTile<R, W, P>, RowOrder<W>>::on(|v| v.abs().max(min_abs)),
            x_pad,
        );
        let mag: PaddedTile<R, W, P> = map(
            &mut *device,
            Map::<PaddedTile<R, W, P>, RowOrder<W>>::on(|v| v.fp(|v| v.sqrt())),
            clamped.view(),
        );
        let sign_vrf = contramap::<
            VrfTensor<f32, P, BroadcastClusters, m![R # 256], m![W # 8]>,
            { Transport::Direct(Tu::Sub) },
            RowOrder<W>,
            _,
        >(&mut *device, sign.view());
        let signed = zip_with(
            &mut *device,
            ZipWith::<PaddedTile<R, W, P>>::on(|m, s| m.mul(s)),
            (mag.view(), &sign_vrf),
        );
        let gated: PaddedTile<R, W, P> = map(
            &mut *device,
            Map::<PaddedTile<R, W, P>>::on(|v| v.sigmoid()),
            signed.view(),
        );
        let mut res: HbmTensor<f32, P, m![R, W]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (gated.view().unpad::<m![W]>(), res.view_mut()),
        );
        res
    }
}

/// The rows of an activation, by where they lie: [`silu`].
pub trait Silu {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// The gate and the up projection of a gated MLP, by how they lie: [`swiglu()`].
pub trait Swiglu {
    type Output;

    fn forward(self, device: &mut Device) -> Self::Output;
}

/// `x * sigmoid(x)`.
impl<D: Float, S: Cells, P: M> Silu for &HbmTensor<D, P, S> {
    type Output = HbmTensor<D, P, S>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let input = self;
        Window::<S>::map(device, input, |device, input| {
            map(
                device,
                Map::<Rows<f32, S, P>>::on(|x| x.stash().sigmoid().mul(Stash)),
                input.view(),
            )
        })
    }
}

/// `x * sigmoid(x)` of every row of one launch in feature slices, in FP32, rounded to BF16 once;
/// the result keeps their live rows.
impl<W: AxisName, R: AxisName, P: M + 'static> Silu for &Live<Spread<W, R, P>, R> {
    type Output = Live<Spread<W, R, P>, R>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let input = self;
        let value = map(
            device,
            Map::<Spread<W, R, P>>::on(|x| x.stash().sigmoid().mul(Stash)),
            input.value().view(),
        );
        input.with(value)
    }
}

/// `bf16(silu(t))` of each timestep's time embedding, FP32 inside and rounded once.
impl<I: AxisName, P: M> Silu for HbmTensorView<'_, f32, P, m![Timestep, I]> {
    type Output = DmTensor<bf16, P, m![2], m![1 # 256], m![Timestep, I]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let time = self;
        let in_dm = contramap::<
            DmTensor<f32, P, m![2], m![1 # 256], m![Timestep, I]>,
            { Transport::Tdma },
            (),
            _,
        >(device, time);
        map(
            device,
            Map::<DmTensor<bf16, P, m![2], m![1 # 256], m![Timestep, I]>>::on(|x| {
                x.stash().sigmoid().mul(Stash)
            }),
            in_dm.view(),
        )
    }
}

/// `x * sigmoid(1.702 * x)`.
#[inline(always)]
pub fn quick_gelu<D: Float, S: Cells, P: M + 'static>(
    device: &mut Device,
    input: &HbmTensor<D, P, S>,
) -> HbmTensor<D, P, S> {
    Window::<S>::map(device, input, |device, input| {
        map(
            device,
            Map::<Rows<f32, S, P>>::on(|x| x.stash().mul(1.702_f32).sigmoid().mul1(Stash)),
            input.view(),
        )
    })
}

/// The Gaussian error linear unit.
#[inline(always)]
pub fn gelu<D: Float, S: Cells, P: M + 'static>(
    device: &mut Device,
    input: &HbmTensor<D, P, S>,
) -> HbmTensor<D, P, S> {
    Window::<S>::map(device, input, |device, input| {
        let source = contramap::<Registers<S, P>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            input.view(),
        );
        let erf = map(
            &mut *device,
            Map::<Rows<f32, S, P>>::on(|x| x.mul(core::f32::consts::FRAC_1_SQRT_2).erf()),
            input.view(),
        );
        zip_with(
            device,
            ZipWith::<Rows<f32, S, P>>::on(|erf, x| erf.add(1_f32).mul(x).mul1(0.5_f32)),
            (erf.view(), &source),
        )
    })
}

/// `x / 2 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))`, the tanh approximation of GELU, in FP32 over
/// three passes.
#[inline(always)]
pub fn gelu_tanh<D: Float, S: Cells, P: M + 'static>(
    device: &mut Device,
    input: &HbmTensor<D, P, S>,
) -> HbmTensor<D, P, S> {
    const {
        assert!(
            <Elements<S> as M>::SIZE.is_multiple_of(8)
                && <Elements<S> as M>::SIZE * size_of::<f32>() <= VRF,
            "the tanh GELU keeps a slice's inputs in one register"
        );
    }
    type FlatE<S> = m![{ Symbol<Flat<Elements<S>>> }];
    // `1 + 0.044715 x^2`, the tanh of it times `sqrt(2/pi) x`, then the product.
    Window::<S>::map(device, input, |device, input| {
        let input = view::flatten(input.view());
        let source = contramap::<
            VrfTensor<f32, P, m![1 # 2], Slices<S>, FlatE<S>>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(&mut *device, input.clone());
        let square = zip_with(
            &mut *device,
            ZipWith::<DmTensor<f32, P, m![1 # 2], Slices<S>, FlatE<S>>>::on(|x, source| {
                x.mul(source).mul1(0.044715_f32).add(1_f32)
            }),
            (input, &source),
        );
        let tanh = zip_with(
            &mut *device,
            ZipWith::<DmTensor<f32, P, m![1 # 2], Slices<S>, FlatE<S>>>::on(|x, source| {
                x.mul(source).mul1(0.797_884_6_f32).tanh()
            }),
            (square.view(), &source),
        );
        let output = zip_with(
            device,
            ZipWith::<DmTensor<f32, P, m![1 # 2], Slices<S>, FlatE<S>>>::on(|x, source| {
                x.add(1_f32).mul(source).mul1(0.5_f32)
            }),
            (tanh.view(), &source),
        );
        view::unflatten(output)
    })
}

/// The logistic function.
#[inline(always)]
pub fn sigmoid<A: Sigmoid>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}

/// The hyperbolic tangent.
#[inline(always)]
pub fn tanh<D: Float, S: Cells, P: M + 'static>(
    device: &mut Device,
    input: &HbmTensor<D, P, S>,
) -> HbmTensor<D, P, S> {
    Window::<S>::map(device, input, |device, input| {
        map(
            device,
            Map::<Rows<f32, S, P>>::on(|x| x.tanh()),
            input.view(),
        )
    })
}

/// `x * sigmoid(x)` in FP32, rounded once.
#[inline(always)]
pub fn silu<A: Silu>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}

/// `silu(gate) * up`.
#[inline(always)]
pub fn swiglu<A: Swiglu>(device: &mut Device, args: A) -> A::Output {
    args.forward(device)
}

/// `ln(1 + exp(x))`, and `x` itself above the threshold, as torch computes it.
#[inline(always)]
pub fn softplus<D: Float, S: Cells, P: M>(
    device: &mut Device,
    input: &HbmTensor<D, P, S>,
) -> HbmTensor<D, P, S> {
    Window::<S>::map(device, input, |device, input| {
        let source = contramap::<Registers<S, P>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            input.view(),
        );
        let held = map(
            &mut *device,
            Map::<Rows<f32, S, P>, Own<Elements<S>>>::on(|x| x.min(THRESHOLD)),
            input.view(),
        );
        let grown = map(
            &mut *device,
            Map::<Rows<f32, S, P>>::on(|x| x.exp().add(1_f32)),
            held.view(),
        );
        map(
            device,
            Map::<Rows<f32, S, P>, Own<Elements<S>>>::on(|x| x.fp(|x| x.ln()).max(&source)),
            grown.view(),
        )
    })
}

#[cfg(test)]
mod tests {
    use crate::Module;
    use crate::models::decoder::muse_glimmer::Sigmoid;
    use crate::models::encoder::clip::QuickGelu;
    use crate::modules::activation::{Gelu, NewGelu, Softplus, Tanh};
    use crate::tensor::layout::Cells;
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
    fn tanh<S: Cells>(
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

    axes![Steps = 4096];

    #[device(chip = 1)]
    fn softplus(
        device: &mut Device,
        input: &HbmTensor<f32, m![1], m![Steps]>,
    ) -> HbmTensor<f32, m![1], m![Steps]> {
        Softplus.forward(device, input)
    }

    /// Every element is torch's `softplus(x)` to FP32 precision, `x` itself above the threshold.
    #[tokio::test(flavor = "current_thread")]
    async fn softplus_matches_definition() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(softplus.topology());
        let values: Vec<f32> = (0..Steps::SIZE)
            .map(|at| (at as f32 - 2048.0) / 64.0)
            .collect();
        let input = HostTensor::<f32, m![Steps]>::from_vec(values.iter().copied())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(softplus, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![Steps]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (&x, &y) in values.iter().zip(&output) {
            let expected = if x > 20.0 {
                x
            } else {
                f64::from(x).exp().ln_1p() as f32
            };
            assert!(
                (y - expected).abs() <= 1e-5 * expected.max(1.0),
                "softplus({x}) = {y}, expected {expected}"
            );
        }
    }
}
