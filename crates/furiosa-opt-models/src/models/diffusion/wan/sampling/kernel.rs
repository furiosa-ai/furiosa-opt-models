use super::super::Chips;
use super::super::denoiser::readout::{HeadRows, PatchValues};
use super::{Latent, schedule::Step};
use crate::Op;
use crate::tensor::scalar;
use furiosa_opt_std::prelude::*;

/// Ten tiles per chip at 9 frames, and 64 at 81 frames.
pub(super) const TILE_ROWS: usize = 128;
const CLUSTER_ROWS: usize = TILE_ROWS / 2;

axes![Coefficients = 9];

type ScalarImage = m![Coefficients, 1 # 8];
/// One step's scalar packets, replicated across all four chips.
pub type Scalars = HbmTensor<f32, Chips, ScalarImage>;

type Rows<R> = m![R % { TILE_ROWS }];
type Clusters<R> = m![{ Rows<R> } / { CLUSTER_ROWS }];
type Slices<R> = m![{ Rows<R> } % { CLUSTER_ROWS } # 256];
type Tile<D, R> = DmTensor<D, Chips, Clusters<R>, Slices<R>, m![PatchValues]>;
type Register<R> = VrfTensor<f32, Chips, Clusters<R>, Slices<R>, m![PatchValues]>;
type Factor<R> = VrfTensor<f32, Chips, Clusters<R>, Slices<R>, m![1 # 8]>;
type Ways8 = m![PatchValues / 8];
type Lanes8 = m![PatchValues % 8];
type Ways4 = m![PatchValues / 4];
type Lanes4 = m![PatchValues % 4];

type Narrow<'a, R> = VectorNarrowTensor<
    'a,
    { Tu::Main },
    f32,
    Chips,
    Clusters<R>,
    Slices<R>,
    Ways4,
    Lanes4,
    Fresh,
    { stage::VeOrder::IntraFirst },
>;
type Computed<'a, R> = VectorFpTensor<
    'a,
    { Tu::Main },
    f32,
    Chips,
    Clusters<R>,
    Slices<R>,
    Ways4,
    Lanes4,
    Fresh,
    { stage::VeOrder::IntraFirst },
>;

type EstimateInputs<'a, R> = (&'a Latent<R>, &'a HeadRows<R>, &'a HeadRows<R>, &'a Scalars);

/// Combine both predictions at the step's guidance scale, rounding each arithmetic
/// operation to BF16. Subtract the BF16 velocity times sigma from the FP32 latent.
#[derive(DeviceSend)]
pub struct Estimate;

impl<'a, R: AxisName> Op<EstimateInputs<'a, R>> for Estimate {
    type Output = Latent<R>;

    fn forward(
        &self,
        device: &mut Device,
        (sample, positive, negative, coefficients): EstimateInputs<'a, R>,
    ) -> Self::Output {
        const { super::validate_rows::<R>() };
        estimate(device, sample, positive, negative, coefficients)
    }
}

struct Factors<R: AxisName> {
    sample: Factor<R>,
    model: Factor<R>,
    earlier: Factor<R>,
}

type StepInputs<'a, R> = (&'a Latent<R>, &'a Latent<R>, &'a Latent<R>, &'a Latent<R>);

/// Apply the UniPC corrector and then the predictor in FP32.
/// Return the prediction and the corrected base retained by the next UniC.
#[derive(DeviceSend)]
pub struct Advance;

impl<'a, R: AxisName> Op<(StepInputs<'a, R>, &'a Scalars)> for Advance {
    type Output = (Latent<R>, Latent<R>);

    fn forward(
        &self,
        device: &mut Device,
        (input, coefficients): (StepInputs<'a, R>, &'a Scalars),
    ) -> Self::Output {
        const { super::validate_rows::<R>() };
        advance(device, input, coefficients)
    }
}

/// Each coefficient is in lane zero of an eight-lane broadcast packet.
/// The host uploads one image, replicated on all four chips. Packet order
/// is sigma, the four UniC coefficients, the three UniP coefficients and guidance.
pub fn coefficients(step: &Step) -> HostTensor<f32, ScalarImage> {
    let values = [
        // In Diffusers the scalar is the left operand of sigma * velocity.
        // Cast that scalar to the BF16 model-output dtype before the product.
        bf16::from_f32(step.sigma).to_f32(),
        step.correct.sample,
        step.correct.model,
        step.correct.earlier,
        step.correct.current,
        step.predict.sample,
        step.predict.model,
        step.predict.earlier,
        step.guidance(),
    ];
    let packets = values
        .into_iter()
        .flat_map(|value| [value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    HostTensor::from_vec(packets)
}

fn tile<D: MaterializableScalar, R: AxisName>(
    device: &mut Device,
    values: &HbmTensor<D, Chips, m![R, PatchValues]>,
    at: usize,
) -> Tile<D, R> {
    values
        .view()
        .tile::<m![R / { TILE_ROWS }], 1, m![
            R / { TILE_ROWS } = 1 # (R / { TILE_ROWS }), { Rows<R> }, PatchValues
        ]>(at)
        .to_dm(&mut device.tdma)
}

fn store<R: AxisName>(device: &mut Device, part: &Tile<f32, R>, out: &mut Latent<R>, at: usize) {
    part.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![R / { TILE_ROWS }], 1, m![
            R / { TILE_ROWS } = 1 #{!} (R / { TILE_ROWS }), { Rows<R> }, PatchValues
        ]>(at),
    );
}

fn factor<R: AxisName>(device: &mut Device, coefficients: &Scalars, index: usize) -> Factor<R> {
    let packet: DmTensor<f32, Chips, Clusters<R>, Slices<R>, m![1 # 8]> = coefficients
        .view()
        .tile::<m![Coefficients], 1, m![Coefficients = 1 # Coefficients, 1 # 8]>(index)
        .to_dm(&mut device.tdma);
    scalar::register(device, &packet)
}

fn register<D: MaterializableScalar + FetchCast<f32>, R: AxisName>(
    device: &mut Device,
    value: &Tile<D, R>,
) -> Register<R> {
    device
        .sub
        .begin(value.view())
        .fetch::<Ways8, Lanes8>()
        .fetch_cast::<f32>()
        .collect::<Ways8, Lanes8>()
        .to_vrf()
}

fn stream<'a, D: MaterializableScalar + FetchCast<f32>, R: AxisName>(
    main: &'a mut TuContext<{ Tu::Main }>,
    value: &'a Tile<D, R>,
) -> Narrow<'a, R> {
    main.begin(value.view())
        .fetch::<Ways8, Lanes8>()
        .fetch_cast::<f32>()
        .collect::<Ways8, Lanes8>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Ways4, Lanes4>()
}

fn commit<R: AxisName>(value: Computed<'_, R>) -> Tile<f32, R> {
    value
        .vector_widen_concat::<Ways8, Lanes8>()
        .vector_final()
        .commit_trim::<Lanes8>()
        .commit()
}

fn round<R: AxisName>(value: Computed<'_, R>) -> Tile<bf16, R> {
    value
        .vector_widen_concat::<Ways8, Lanes8>()
        .vector_final()
        .cast::<bf16, m![PatchValues % 8 # 16]>()
        .commit_trim::<Lanes8>()
        .commit()
}

// The three CFG operations each round to BF16. Multiply the guided velocity
// by BF16 sigma and subtract the rounded product from the FP32 latent.
fn estimate<R: AxisName>(
    device: &mut Device,
    sample: &Latent<R>,
    positive: &HeadRows<R>,
    negative: &HeadRows<R>,
    coefficients: &Scalars,
) -> Latent<R> {
    let sigma = factor::<R>(device, coefficients, 0);
    let guidance = factor::<R>(device, coefficients, 8);
    let mut result = HbmTensor::new();
    for at in 0..R::SIZE / TILE_ROWS {
        let positive = tile(device, positive, at);
        let negative = tile(device, negative, at);
        let negative = register(device, &negative);
        let diff = round(
            stream(&mut device.main, &positive).vector_fp_binary(FpBinaryOp::SubF, &negative),
        );
        let scaled = round(
            stream(&mut device.main, &diff)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &guidance),
        );
        let guided =
            round(stream(&mut device.main, &scaled).vector_fp_binary(FpBinaryOp::AddF, &negative));
        let velocity = round(
            stream(&mut device.main, &guided)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sigma),
        );
        let velocity = register(device, &velocity);
        let sample = tile(device, sample, at);
        let clean =
            commit(stream(&mut device.main, &sample).vector_fp_binary(FpBinaryOp::SubF, &velocity));
        store(device, &clean, &mut result, at);
    }
    result
}

fn factors<R: AxisName>(device: &mut Device, coefficients: &Scalars, start: usize) -> Factors<R> {
    Factors {
        sample: factor(device, coefficients, start),
        model: factor(device, coefficients, start + 1),
        earlier: factor(device, coefficients, start + 2),
    }
}

/// Apply a bh2 update to one FP32 tile. UniP omits the current-estimate
/// difference. The host has folded the earlier interval divisor into its
/// FP32 slope.
fn update<R: AxisName>(
    device: &mut Device,
    base: &Tile<f32, R>,
    model: &Tile<f32, R>,
    earlier: &Tile<f32, R>,
    current: Option<(&Tile<f32, R>, &Factor<R>)>,
    factors: &Factors<R>,
) -> Tile<f32, R> {
    let model_register = register(device, model);
    let earlier = commit(
        stream(&mut device.main, earlier)
            .vector_fp_binary(FpBinaryOp::SubF, &model_register)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &factors.earlier),
    );
    let difference = match current {
        Some((current, slope)) => {
            let earlier = register(device, &earlier);
            stream(&mut device.main, current)
                .vector_fp_binary(FpBinaryOp::SubF, &model_register)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), slope)
                .vector_widen_concat::<Ways8, Lanes8>()
                .vector_clip(ClipBinaryOpF32::Add, &earlier)
                .vector_final()
                .commit_trim::<Lanes8>()
                .commit()
        }
        None => earlier,
    };
    let correction = commit(
        stream(&mut device.main, &difference)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &factors.model),
    );
    let anchor = commit(
        stream(&mut device.main, model)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &factors.model),
    );
    let correction = register(device, &correction);
    let anchor = register(device, &anchor);
    stream(&mut device.main, base)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &factors.sample)
        .vector_fp_binary(FpBinaryOp::AddF, &anchor)
        .vector_widen_concat::<Ways8, Lanes8>()
        .vector_clip(ClipBinaryOpF32::Add, &correction)
        .vector_final()
        .commit_trim::<Lanes8>()
        .commit()
}

fn advance<R: AxisName>(
    device: &mut Device,
    (base, previous, earlier, model): StepInputs<'_, R>,
    coefficients: &Scalars,
) -> (Latent<R>, Latent<R>) {
    let correct = factors(device, coefficients, 1);
    let current_slope = factor(device, coefficients, 4);
    let predict = factors(device, coefficients, 5);
    let mut corrected = HbmTensor::new();
    let mut next = HbmTensor::new();
    for at in 0..R::SIZE / TILE_ROWS {
        let base = tile(device, base, at);
        let previous = tile(device, previous, at);
        let earlier = tile(device, earlier, at);
        let model = tile(device, model, at);
        let base = update(
            device,
            &base,
            &previous,
            &earlier,
            Some((&model, &current_slope)),
            &correct,
        );
        let predicted = update(device, &base, &model, &previous, None, &predict);
        store(device, &base, &mut corrected, at);
        store(device, &predicted, &mut next, at);
    }
    (next, corrected)
}

#[cfg(test)]
mod tests {
    use super::super::{Profile, Steps, wan21};
    use super::*;
    use crate::tests::{DEVICE, four};

    axes![Patches = 256];
    type Image = m![{ Chips }, Patches, PatchValues];

    #[tokio::test(flavor = "current_thread")]
    async fn guided_estimate_and_second_order_update_follow_the_flow_grid() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        let single = wan21(Steps::try_from(6).unwrap());
        check(&mut device, &single, 3, 5.0).await;
        let dual = Profile::Wan22.schedule(Steps::try_from(40).unwrap());
        // Last high-noise and first low-noise predictions share one history.
        check(&mut device, &dual, 25, 4.0).await;
        check(&mut device, &dual, 26, 3.0).await;
    }

    async fn check(device: &mut Device, steps: &[Step], at: usize, guidance: f32) {
        let scalars: Scalars = coefficients(&steps[at])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        fn phase(i: usize) -> f32 {
            (i % 239) as f32 / 183.0 - 0.5
        }
        let pos = |i| bf16::from_f32(phase(i + 7));
        let neg = |i| bf16::from_f32(phase(i + 19));
        let image =
            |f: fn(usize) -> bf16| HostTensor::<bf16, Image>::from_vec((0..Image::SIZE).map(f));
        let positive: HeadRows<Patches> = image(pos).to_hbm(&mut device.pdma).await.unwrap();
        let negative: HeadRows<Patches> = image(neg).to_hbm(&mut device.pdma).await.unwrap();
        let base: Latent<Patches> = HostTensor::<f32, Image>::from_vec((0..Image::SIZE).map(phase))
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let input = (&base, &positive, &negative, &scalars);
        let model = device
            .launch(four, (&Estimate, (), &mut (), input))
            .await
            .unwrap();
        let clean = model
            .to_host::<Image>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let round = |x| bf16::from_f32(x).to_f32();
        for (i, &got) in clean.iter().enumerate() {
            let n = neg(i).to_f32();
            let velocity = round(n + round(guidance * round(pos(i).to_f32() - n)));
            assert_eq!(
                got,
                phase(i) - round(round(steps[at].sigma) * velocity),
                "estimate {i}"
            );
        }

        // A quadratic in log SNR exercises both history terms. Integrate it
        // directly instead of solving the sampler's system for its coefficients.
        let sigma = |i: usize| f64::from(steps[i].sigma);
        let lambda = |i| (1.0 / sigma(i) - 1.0).ln();
        let history = |i| {
            let delta = (lambda(at) - lambda(i)).powi(2);
            HostTensor::<f32, Image>::from_vec(clean.iter().map(|&x| (f64::from(x) + delta) as f32))
        };
        let previous: Latent<Patches> = history(at - 1).to_hbm(&mut device.pdma).await.unwrap();
        let older: Latent<Patches> = history(at - 2).to_hbm(&mut device.pdma).await.unwrap();
        let input = ((&base, &previous, &older, &model), &scalars);
        let (next, corrected) = device
            .launch(four, (&Advance, (), &mut (), input))
            .await
            .unwrap();
        let corrected = corrected
            .to_host::<Image>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let next = next
            .to_host::<Image>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let h = lambda(at) - lambda(at - 1);
        // Integral of exp(-x) * x² from 0 to h.
        let integral = 2.0 - (h * h + 2.0 * h + 2.0) * (-h).exp();
        let a = sigma(at) / sigma(at - 1);
        let b = sigma(at + 1) / sigma(at);
        for (i, &x) in clean.iter().enumerate() {
            let x = f64::from(x);
            let expected = a * f64::from(phase(i)) + (1.0 - a) * x + (1.0 - sigma(at)) * integral;
            // UniP predicts from the secant extrapolated to the next midpoint.
            let midpoint = x - 0.5 * h * (lambda(at + 1) - lambda(at));
            let predicted = b * expected + (1.0 - b) * midpoint;
            for (stage, actual, value) in [
                ("corrector", corrected[i], expected),
                ("predictor", next[i], predicted),
            ] {
                let tolerance = 32.0 * f64::from(f32::EPSILON) * (1.0 + value.abs());
                assert!(
                    (f64::from(actual) - value).abs() <= tolerance,
                    "{stage} {i}: {actual} vs {value}"
                );
            }
        }
    }
}
