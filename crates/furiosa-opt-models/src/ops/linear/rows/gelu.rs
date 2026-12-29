//! Rows projected and activated before they leave data memory.

use super::{B, Nr, Projection, Result, Rows, Sink};
use crate::Op;
use crate::ops::pointwise::add::Term;
use furiosa_opt_std::prelude::*;

/// `2 sqrt(2 / pi)`, the slope of the gate's argument at zero.
const SLOPE: f32 = 1.595_769_1;

/// The cubic coefficient of the approximate GELU.
const CUBIC: f32 = 0.044_715;

/// A block's eight rows a slice, eight features a packet.
type Time<I, O, R> = m![{ B<R> } % 8, O % ({ Nr<I, O, R> }) / 8];
type Narrow<I, O, R> = m![{ B<R> } % 8, O % ({ Nr<I, O, R> }) / 4];

/// Rows stored through the approximate GELU.
struct Gelu<'a, T>(&'a mut T);

/// `x / 2 * (1 + tanh(c (x + a x³)))` is `x * sigmoid(2 c x (1 + a x²))`: the sigmoid first, `x`
/// held in the stash, then its product with the sums.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M> Sink<f32, I, O, R, Chips>
    for Gelu<'_, HbmTensor<bf16, Chips, m![R, O]>>
{
    type Envelope = R;
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        sums: &Result<f32, I, O, R, Chips, Self::Order>,
        at: (usize, usize),
    ) {
        let gate: Result<f32, I, O, R, Chips, Rows<I, O, R>> = device
            .main
            .begin(sums.view())
            .fetch::<Time<I, O, R>, m![O % 8]>()
            .collect::<Time<I, O, R>, m![O % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Narrow<I, O, R>, m![O % 4]>()
            .vector_stash()
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0_f32,
            )
            .vector_fp_ternary(FpTernaryOp::FmaF, (SLOPE * CUBIC, SLOPE))
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), Stash)
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_concat::<Time<I, O, R>, m![O % 8]>()
            .vector_final()
            .commit_trim::<m![O % 8]>()
            .commit();
        let active: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(sums.view(), gate.view())
            .fetch::<m![{ Time<I, O, R> }, Term], m![O % 8]>()
            .collect::<m![{ Time<I, O, R> }, Term], m![O % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, Time<I, O, R>>()
            .vector_narrow_split::<Narrow<I, O, R>, m![O % 4]>()
            .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_widen_concat::<Time<I, O, R>, m![O % 8]>()
            .vector_final()
            .cast::<bf16, m![O % 8 # 16]>()
            .commit_trim::<m![O % 8]>()
            .commit();
        <HbmTensor<bf16, Chips, m![R, O]> as Sink<bf16, I, O, R, Chips>>::store(
            self.0, device, &active, at,
        );
    }
}

/// `gelu(weight * x + bias)` of each row under the tanh approximation, in FP32 and rounded once to
/// BF16.
pub(crate) fn gelu<I: AxisName, O: AxisName, R: AxisName, Chips: M>(
    device: &mut Device,
    (weight, bias): (
        &HbmTensor<bf16, Chips, m![O, I]>,
        &HbmTensor<f32, Chips, m![O]>,
    ),
    rows: &HbmTensor<bf16, Chips, m![R, I]>,
) -> HbmTensor<bf16, Chips, m![R, O]> {
    let mut output = HbmTensor::new();
    Projection::<I, O, R, Chips, _, f32>::new(weight, bias)
        .forward(device, (rows, &mut Gelu(&mut output)));
    output
}

#[cfg(test)]
mod tests {
    use crate::ops::normalization::tests::random;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![Input = 1024, Output = 4096, Count = 512, Short = 128];

    type Rows<R, W> = HbmTensor<bf16, m![1], m![R, W]>;

    #[device(chip = 1)]
    fn activated<R: AxisName>(
        device: &mut Device,
        weight: &HbmTensor<bf16, m![1], m![Output, Input]>,
        bias: &HbmTensor<f32, m![1], m![Output]>,
        rows: &Rows<R, Input>,
    ) -> Rows<R, Output> {
        super::gelu(device, (weight, bias), rows)
    }

    /// Each output is the GELU of its row's FP64 sum. Output `o` reads two inputs, so the sums
    /// cover both tails and the bend between them.
    async fn activates<R: AxisName>() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let input = random(R::SIZE * Input::SIZE, 0x2545_f491_4f6c_dd1d);
        let bias: Vec<f32> = (0..Output::SIZE)
            .map(|at| (at % 33) as f32 / 8.0 - 2.0)
            .collect();
        let read = |output: usize| [output % Input::SIZE, (output * 7 + 3) % Input::SIZE];
        let mut weight = vec![bf16::from_f32(0.0); Output::SIZE * Input::SIZE];
        for output in 0..Output::SIZE {
            let [first, second] = read(output);
            weight[output * Input::SIZE + first] = bf16::from_f32(2.0);
            if second != first {
                weight[output * Input::SIZE + second] = bf16::from_f32(-0.75);
            }
        }
        let on_device = (
            HostTensor::<bf16, m![Output, Input]>::from_vec(weight)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<f32, m![Output]>::from_vec(bias.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<bf16, m![R, Input]>::from_vec(input.clone())
                .to_hbm::<m![1], m![R, Input]>(&mut device.pdma)
                .await
                .unwrap(),
        );
        let got = launch(
            activated,
            (&mut device, &on_device.0, &on_device.1, &on_device.2),
        )
        .await
        .unwrap()
        .to_host::<m![R, Output]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
        for (row, values) in input.chunks_exact(Input::SIZE).enumerate() {
            for output in 0..Output::SIZE {
                let [first, second] = read(output);
                let mut x = f64::from(bias[output]) + 2.0 * f64::from(values[first].to_f32());
                if second != first {
                    x -= 0.75 * f64::from(values[second].to_f32());
                }
                let cubic = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x.powi(3));
                let expected = x / 2.0 * (1.0 + cubic.tanh());
                let got = f64::from(got[row * Output::SIZE + output].to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 200.0 + 1e-4,
                    "row {row} output {output}: gelu({x}) = {got}, expected {expected}"
                );
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn activates_projected_rows() {
        activates::<Count>().await;
        activates::<Short>().await;
    }
}
