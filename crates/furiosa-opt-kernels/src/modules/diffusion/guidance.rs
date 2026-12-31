//! Classifier-free guidance over complete predictions or the channels preceding learned
//! variance.

use crate::Module;
use crate::functional::elementwise::{lerp, lerp::Weight};
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::marker::PhantomData;

/// FP32 values of a sample or a prediction.
type Values<S> = HbmTensor<f32, m![1], S>;

/// The guidance scale, padded to eight cells.
pub type Factor = Weight;

#[derive(DeviceSend)]
pub struct Combine<Prediction, Sample>(PhantomData<(Prediction, Sample)>);

impl<Prediction, Sample> Clone for Combine<Prediction, Sample> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Prediction, Sample> Copy for Combine<Prediction, Sample> {}

impl<Prediction, Sample> Default for Combine<Prediction, Sample> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<Prediction: M + 'static, Sample: M + 'static, G: Borrow<Factor>>
    Module<(&[Values<Prediction>; 2], G)> for Combine<Prediction, Sample>
{
    type Output = Values<Sample>;

    fn forward(
        &self,
        device: &mut Device,
        (predictions, scale): (&[Values<Prediction>; 2], G),
    ) -> Self::Output {
        lerp(device, (predictions, scale.borrow()))
    }
}

impl<Sample: M, G> Module<([Values<Sample>; 1], G)> for Combine<Sample, Sample> {
    type Output = Values<Sample>;

    fn forward(
        &self,
        _: &mut Device,
        ([prediction], _): ([Values<Sample>; 1], G),
    ) -> Values<Sample> {
        prediction
    }
}

impl<Prediction: M + 'static, Sample: M + 'static, G: Borrow<Factor>>
    Module<([Values<Prediction>; 2], G)> for Combine<Prediction, Sample>
{
    type Output = Values<Sample>;

    fn forward(
        &self,
        device: &mut Device,
        (predictions, scale): ([Values<Prediction>; 2], G),
    ) -> Values<Sample> {
        self.forward(device, (&predictions, scale))
    }
}

#[derive(DeviceSend)]
pub struct Context<P: M> {
    pub predictions: [Values<P>; 2],
    pub scale: Factor,
}

/// The predictions and the scale a launch's context holds.
impl<Prediction: M + 'static, Sample: M + 'static> Module<&mut Context<Prediction>>
    for Combine<Prediction, Sample>
{
    type Output = Values<Sample>;

    fn forward(&self, device: &mut Device, context: &mut Context<Prediction>) -> Values<Sample> {
        self.forward(device, (&context.predictions, &context.scale))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{DEVICE, forward};
    use furiosa_opt_std::runtime::launch;

    /// Guidance reads only the sample channels of a prediction that also holds learned variance
    /// channels.
    #[tokio::test(flavor = "current_thread")]
    async fn ignores_learned_variance_channels() {
        assert_guidance::<m![8192]>().await;
    }

    /// Guidance combines the unconditional and conditional predictions as `u + scale * (c - u)` at
    /// each scale.
    #[tokio::test(flavor = "current_thread")]
    async fn combines_complete_predictions() {
        assert_guidance::<m![4096]>().await;
    }

    async fn assert_guidance<Prediction: M + 'static>() {
        type Sample = m![4096];
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(forward.topology());
        let model = Combine::<Prediction, Sample>::default();
        for scale in [1.0_f32, 4.0] {
            let conditional: Vec<f32> = (0..Prediction::SIZE)
                .map(|i| {
                    if i < Sample::SIZE {
                        i as f32 / 1024.0
                    } else {
                        999.0
                    }
                })
                .collect();
            let unconditional: Vec<f32> = (0..Prediction::SIZE)
                .map(|i| if i < Sample::SIZE { -1.0 } else { -999.0 })
                .collect();
            let mut context = Context {
                predictions: [
                    HostTensor::<f32, Prediction>::from_vec(conditional)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                    HostTensor::<f32, Prediction>::from_vec(unconditional)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                ],
                scale: HostTensor::<f32, m![1 # 8]>::from_vec(vec![scale; 8])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            };
            let output = launch(forward, (&mut device, &model, &mut context))
                .await
                .unwrap();
            let actual = output.to_host::<Sample>(&mut device.pdma).await.unwrap();
            for (index, &actual) in actual.into_vec().iter().enumerate() {
                let expected = -1.0 + scale * (index as f32 / 1024.0 + 1.0);
                assert!(
                    (actual - expected).abs() < 1e-5,
                    "{index}: {actual} != {expected}"
                );
            }
        }
    }
}
