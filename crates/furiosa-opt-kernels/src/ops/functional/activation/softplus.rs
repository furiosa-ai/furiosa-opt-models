//! torch's `softplus` with its default beta and threshold: `log(1 + exp(x))`, and `x` above 20.

use super::elementwise::{Elements, Flat, Float, Registers, Rows, Window};
use crate::Module;
use crate::ops::primitives::method::{Direct, Main, Sub, Target};
use crate::ops::primitives::{Contramap, InOrder, Interleave, Map, ZipWith};
use furiosa_opt_std::prelude::*;

/// Above it torch's `softplus` returns its argument.
const THRESHOLD: f32 = 20.0;
const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// `log(1 + exp(x))` for `x <= 20` and `x` above, preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Softplus;

impl<D: Float, S: M + 'static, Chips: M> Module<&HbmTensor<D, Chips, S>> for Softplus {
    type Output = HbmTensor<D, Chips, S>;

    /// Each window's `max(log(1 + exp(min(x, 20))), x)` in FP32, in three DM round trips; the log
    /// exceeds `x` exactly where `x` is at most the threshold.
    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            let source = Contramap::<Registers<S, Chips>, Direct<Sub>>::new()
                .forward(&mut *device, input.view());
            let held =
                Map::<Rows<f32, S, Chips>, InOrder<D, Elements<S>>>::on(Main, |x| x.min(THRESHOLD))
                    .forward(&mut *device, input.view());
            let grown = Map::<Rows<f32, S, Chips>>::on(Main, |x| x.exp().add(1_f32))
                .forward(&mut *device, held.view());
            Map::<Rows<f32, S, Chips>, InOrder<f32, Elements<S>>>::on(Main, |x| {
                x.narrow().ln().widen().max(&source)
            })
            .forward(device, grown.view())
        })
    }
}

impl<'a, X: M, C: M, S: M, E: M + 'static> Module<&'a DmTensor<f32, X, C, S, E>>
    for Target<Softplus, DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<f32, X, C, S, E>) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        type FlatE<E> = m![{ Symbol<Flat<E>> }];
        type Values<X, C, S, E> = DmTensor<f32, X, C, S, FlatE<E>>;
        type Eights<E> = InOrder<f32, FlatE<E>>;
        type Pair<E> = Interleave<m![{ FlatE<E> } / 8]>;
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let x = unsafe { input.view().reshape::<X, C, S, FlatE<E>>() };
        let bounded = Map::<Values<X, C, S, E>, Eights<E>>::on(Main, |x| x.min(THRESHOLD))
            .forward(&mut *device, x.clone());
        let exp =
            Map::<Values<X, C, S, E>>::on(Main, |x| x.exp()).forward(&mut *device, bounded.view());
        // What `1 + exp` rounds away comes back as the first term of the logarithm around it.
        let sum = Map::<Values<X, C, S, E>>::on(Main, |x| x.add(1.0_f32))
            .forward(&mut *device, exp.view());
        let kept = Map::<Values<X, C, S, E>>::on(Main, |x| x.sub(1.0_f32))
            .forward(&mut *device, sum.view());
        let error = ZipWith::<Values<X, C, S, E>, Pair<E>>::on(Main, |pair, ()| pair.zip_sub())
            .forward(&mut *device, (kept.view(), exp.view(), ()));
        let correction =
            ZipWith::<Values<X, C, S, E>, Pair<E>>::on(Main, |pair, ()| pair.zip_div())
                .forward(&mut *device, (error.view(), sum.view(), ()));
        let softened =
            ZipWith::<Values<X, C, S, E>, Pair<E>>::on(Main, |pair, ()| pair.ln_first().zip_sub())
                .forward(&mut *device, (sum.view(), correction.view(), ()));
        // All bits of the values that `guard` admits, and none of the others.
        let mask = |device: &mut Device, guard: TagGuard| -> Values<X, C, S, E> {
            Map::<Values<X, C, S, E>, Eights<E>>::tagged(Main, [Cmp::Greater(THRESHOLD); 4], |x| {
                x.bits().and(0).or(Branched::imm(guard, -1)).floats()
            })
            .forward(device, x.clone())
        };
        let above = mask(&mut *device, BIT0_ONE);
        let below = mask(&mut *device, BIT0_ZERO);
        let masked = ZipWith::<Values<X, C, S, E>, Pair<E>>::eights(Main, |pair, ()| {
            pair.bits().zip_and().floats()
        });
        let high = masked.forward(&mut *device, (x.clone(), above.view(), ()));
        let low = masked.forward(&mut *device, (softened.view(), below.view(), ()));
        let output = ZipWith::<Values<X, C, S, E>, Pair<E>>::eights(Main, |pair, ()| {
            pair.bits().zip_or().floats()
        })
        .forward(device, (high.view(), low.view(), ()));
        // SAFETY: inverse of the local flattening above.
        unsafe { output.reshape() }
    }
}

#[cfg(test)]
mod tests {
    use super::Softplus;
    use crate::Module;
    use crate::tests::DEVICE;
    use furiosa_opt_std::{prelude::*, runtime::launch};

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
