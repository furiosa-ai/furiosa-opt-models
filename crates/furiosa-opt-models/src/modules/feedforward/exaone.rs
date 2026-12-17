//! K-EXAONE routes every replicated input to the same eight experts on all four chips.

use crate::Op;
use crate::load::Load;
use crate::ops::linear::exaone::{Logits, Router, Tokens};
use crate::tensor::axis::{Eight, Sixteen};
use crate::tensor::form::exaone::Experts;
use crate::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;

/// Every chip's weighted sum of its eight routed down-projection partials, rounded to BF16.
/// Add the shared expert's local output before reducing the combined sum across chips.
#[derive(DeviceSend, Load)]
pub struct Routed<H: AxisName, X: Memory = Hbm> {
    #[load(rename = "")]
    pub router: Router<H, X>,
    pub experts: Experts<H, X>,
}

impl<H: AxisName, R: AxisName> Op<&Tokens<R, H>> for Routed<H> {
    type Output = Tokens<R, H>;
    fn forward(&self, device: &mut Device, input: &Tokens<R, H>) -> Self::Output {
        if const { R::SIZE == 512 } {
            self.wide_prefill(device, input)
        } else {
            self.with_prefetch(
                device,
                input,
                None,
                |_| |_: &mut Device| |_: &mut Device| (),
                |_| (),
            )
            .0
        }
    }
}

impl<H: AxisName> Routed<H> {
    /// Evaluate grouped rows with the decode coefficient rounding order.
    /// The grouped layout shares each restoration across its chosen
    /// tokens, but the global reciprocal precedes the BF16 conversion.
    pub fn verify<R: AxisName>(&self, device: &mut Device, input: &Tokens<R, H>) -> Tokens<R, H> {
        const {
            assert!(matches!(R::SIZE, 32 | 64 | 128));
        }
        if const { R::SIZE == 128 } {
            self.verify_groups::<R, Sixteen>(device, input)
        } else {
            self.verify_groups::<R, Eight>(device, input)
        }
    }

    fn verify_groups<R: AxisName, Group: AxisName>(
        &self,
        device: &mut Device,
        input: &Tokens<R, H>,
    ) -> Tokens<R, H> {
        let (ids, weights, ()) = self.router.route(device, input, None, |_| ());
        self.experts
            .grouped::<R, Group, _, _, true>(
                device,
                input,
                &ids,
                &self.router.order.ranks,
                &weights,
                |_| (),
                |_| (),
            )
            .0
    }

    /// Read the shared expert weights during routing. The first closure
    /// forms the shared activation and returns the down projection.
    /// Direct decode delays that projection until the last routed step,
    /// when its contraction can overlap the next layer's query transfer.
    pub(crate) fn with_prefetch<
        R: AxisName,
        T,
        S,
        F: FnOnce(&mut Device) -> G,
        G: FnOnce(&mut Device) -> T,
    >(
        &self,
        device: &mut Device,
        input: &Tokens<R, H>,
        logits: Option<Logits<R>>,
        prefetch: impl FnOnce(&mut Device) -> F,
        next: impl FnOnce(&mut Device) -> S,
    ) -> (Tokens<R, H>, T, S) {
        let (indices, weights, project_shared) = self.router.route(device, input, logits, prefetch);
        if const { R::SIZE >= 64 } {
            self.experts.grouped::<R, Sixteen, _, _, false>(
                device,
                input,
                &indices,
                &self.router.order.ranks,
                &weights,
                |device| project_shared(device)(device),
                next,
            )
        } else if const { matches!(R::SIZE, 8 | 16) } {
            self.experts.grouped::<R, Eight, _, _, true>(
                device,
                input,
                &indices,
                &self.router.order.ranks,
                &weights,
                |device| project_shared(device)(device),
                next,
            )
        } else {
            let (routed, shared, next) =
                self.experts
                    .weighted(device, input, &indices, &weights, project_shared, next);
            (routed.to_hbm(&mut device.tdma), shared, next)
        }
    }
}
