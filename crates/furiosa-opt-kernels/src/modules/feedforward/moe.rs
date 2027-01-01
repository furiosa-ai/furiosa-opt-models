//! Expert routing: the selected experts and their weights.

use crate::Module;
use crate::functional::linear::experts::Indices;
use crate::functional::routing;
use crate::functional::routing::Probabilities;
use crate::tensor::{Chip, memory::Transfer, prelude::*};
use std::marker::PhantomData;

/// Softmax of each row's BF16 logits over `Experts` experts in FP32, and its `Selected` largest
/// probabilities without renormalizing.
///
/// A key packs a logit's order-preserving bits above the expert's rank `Experts - 1 - expert`,
/// so one integer maximum finds the largest logit and the lower of equal ones.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct TopK<Experts, Selected, C = Chip, Ranks = HbmTensor<i32, C, m![Experts]>> {
    /// `Experts - 1 - expert` for every expert, on every chip.
    pub ranks: Ranks,
    pub experts: PhantomData<fn() -> (Experts, Selected, C)>,
}

impl<Experts, Selected, C, Ranks> TopK<Experts, Selected, C, Ranks> {
    pub const fn new(ranks: Ranks) -> Self {
        Self {
            ranks,
            experts: PhantomData,
        }
    }
}

impl<Experts: AxisName, Selected: AxisName, R: AxisName, C: M>
    Module<&HbmTensor<bf16, C, m![R, Experts]>> for TopK<Experts, Selected, C>
{
    type Output = (Indices<R, Selected, C>, Probabilities<R, Selected, C>);

    fn forward(
        &self,
        device: &mut Device,
        logits: &HbmTensor<bf16, C, m![R, Experts]>,
    ) -> Self::Output {
        routing::topk::<Experts, Selected, R, C>(device, logits, &self.ranks)
    }
}
