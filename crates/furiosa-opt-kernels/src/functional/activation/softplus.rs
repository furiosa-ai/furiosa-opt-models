//! torch's `softplus` with its default beta and threshold: `log(1 + exp(x))`, and `x` above 20.

use crate::functional::elementwise::{Elements, Registers, Rows, Window};
use crate::primitives::order::Own;
use crate::primitives::{Map, Transport, contramap, map};
use furiosa_opt_std::prelude::*;

/// Above it torch's `softplus` returns its argument.
const THRESHOLD: f32 = 20.0;

/// `ln(1 + exp(x))`, and `x` itself above the threshold, as torch computes it.
#[inline(always)]
pub fn softplus<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>(
    device: &mut Device,
    input: &HbmTensor<D, Chips, S>,
) -> HbmTensor<D, Chips, S> {
    Window::<S>::map(device, input, |device, input| {
        let source = contramap::<Registers<S, Chips>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            input.view(),
        );
        let held = map(
            &mut *device,
            Map::<Rows<f32, S, Chips>, Own<Elements<S>>>::on(|x| x.min(THRESHOLD)),
            input.view(),
        );
        let grown = map(
            &mut *device,
            Map::<Rows<f32, S, Chips>>::on(|x| x.exp().add(1_f32)),
            held.view(),
        );
        map(
            device,
            Map::<Rows<f32, S, Chips>, Own<Elements<S>>>::on(|x| {
                x.narrow().ln().widen().max(&source)
            }),
            grown.view(),
        )
    })
}

#[cfg(test)]
mod tests {
    use crate::Module;
    use crate::modules::activation::Softplus;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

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
    async fn matches_definition() {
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
