//! Expert routing: the selected experts and their weights.

use crate::Module;
use crate::functional::linear::experts::Indices;
use crate::functional::routing;
use crate::functional::routing::Probabilities;
use crate::tensor::{Chip, memory::Transfer, prelude::*, scalar::F32};
use std::marker::PhantomData;

/// Softmax of each row's BF16 logits over `Experts` experts in FP32, and its `Selected` largest
/// probabilities without renormalizing.
///
/// A key packs a logit's order-preserving bits above the expert's rank `Experts - 1 - expert`,
/// so one integer maximum finds the largest logit and the lower of equal ones.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct TopK<Experts, Selected, P = Chip, Ranks = HbmTensor<i32, P, m![Experts]>> {
    /// `Experts - 1 - expert` for every expert, on every chip.
    pub ranks: Ranks,
    pub experts: PhantomData<fn() -> (Experts, Selected, P)>,
}

impl<Experts, Selected, P, Ranks> TopK<Experts, Selected, P, Ranks> {
    pub const fn new(ranks: Ranks) -> Self {
        Self {
            ranks,
            experts: PhantomData,
        }
    }
}

impl<Experts: AxisName, Selected: AxisName, R: AxisName, P: M>
    Module<&HbmTensor<bf16, P, m![R, Experts]>> for TopK<Experts, Selected, P>
{
    type Output = (Indices<R, Selected, P>, Probabilities<R, Selected, P>);

    fn forward(
        &self,
        device: &mut Device,
        logits: &HbmTensor<bf16, P, m![R, Experts]>,
    ) -> Self::Output {
        let (values, indices) = routing::topk::<Selected, _>(&mut *device, (logits, &self.ranks));
        let weights = routing::normalize(device, (&values, logits));
        (indices, weights)
    }
}

/// Bias-guided `noaux_tc` routing over FP32 scores, returning selected expert indices and scaled
/// unbiased weights.
impl<Experts: AxisName, Selected: AxisName, R: AxisName, P: M, const SCALE: usize>
    Module<(
        &HbmTensor<f32, P, m![R, Experts]>,
        &HbmTensor<f32, P, m![Experts]>,
        F32<SCALE>,
    )> for TopK<Experts, Selected, P>
{
    type Output = (Indices<R, Selected, P>, Probabilities<R, Selected, P>);

    fn forward(
        &self,
        device: &mut Device,
        (scores, bias, scale): (
            &HbmTensor<f32, P, m![R, Experts]>,
            &HbmTensor<f32, P, m![Experts]>,
            F32<SCALE>,
        ),
    ) -> Self::Output {
        routing::topk::<Selected, _>(device, (scores, bias, &self.ranks, scale))
    }
}
