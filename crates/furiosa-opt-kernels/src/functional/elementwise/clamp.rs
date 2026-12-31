//! torch's `clamp`: every element held between two bounds fixed when the kernel compiles.

use super::{Elements, Rows, Window};
use crate::primitives::order::Own;
use crate::primitives::{Map, map};
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;

/// `min(max(x, LOWER), UPPER)` of every element, the bounds given as FP32 bits.
#[inline(always)]
pub fn clamp<
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    S: M + 'static,
    Chips: M,
    const LOWER: usize,
    const UPPER: usize,
>(
    device: &mut Device,
    (input, lower, upper): (&HbmTensor<D, Chips, S>, F32<LOWER>, F32<UPPER>),
) -> HbmTensor<D, Chips, S> {
    Window::<S>::map(device, input, |device, input| {
        map(
            device,
            Map::<Rows<f32, S, Chips>, Own<Elements<S>>>::on(|x| {
                x.max(f32::from(lower)).min(f32::from(upper))
            }),
            input.view(),
        )
    })
}

#[cfg(test)]
mod tests {
    use crate::Module;
    use crate::models::decoder::mamba2::Clamp;
    use crate::tensor::scalar::F32;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    axes![Features = 4096];
    type Unit = Clamp<F32<{ (-1.0f32).to_bits() as usize }>, F32<{ 1.0f32.to_bits() as usize }>>;

    #[device(chip = 1)]
    fn clamp(
        device: &mut Device,
        input: &HbmTensor<f32, m![1], m![Features]>,
    ) -> HbmTensor<f32, m![1], m![Features]> {
        Unit::default().forward(device, input)
    }

    /// Every element equals torch's `clamp(x, -1, 1)`, bit for bit.
    #[tokio::test(flavor = "current_thread")]
    async fn matches_definition() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(clamp.topology());
        let values: Vec<f32> = (0..4096).map(|i| (i as f32 - 2048.0) / 512.0).collect();
        let input = HostTensor::<f32, m![Features]>::from_vec(values.iter().copied())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(clamp, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![Features]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (x, y) in values.iter().zip(&output) {
            assert_eq!(y.to_bits(), x.clamp(-1.0, 1.0).to_bits(), "clamp({x})");
        }
    }
}
