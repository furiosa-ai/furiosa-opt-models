//! Expert routing: the selected experts, their weights and their weighted sum.

use crate::Module;
use crate::functional::collective::{ChipMap, all_reduce};
use crate::functional::linear::experts::{Indices, Rows};
use crate::functional::linear::linear;
use crate::functional::routing;
use crate::functional::routing::Probabilities;
use crate::tensor::Chip;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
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

/// Divide each row's selected probabilities by their FP32 sum.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct Renormalize;

/// Sum each row's selected expert rows weighted by their FP32 probabilities, in FP32 in choice
/// order, rounded once to BF16. The selections spread over `N` chips, each chip's rows -0 for
/// the others' experts: the chips' rows add first, exactly, so every chip folds one chip's rows.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Reduce<const N: usize = 1>;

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

impl<R: AxisName, K: AxisName, C: M> Module<Probabilities<R, K, C>> for Renormalize {
    type Output = Probabilities<R, K, C>;

    fn forward(&self, device: &mut Device, probabilities: Probabilities<R, K, C>) -> Self::Output {
        routing::normalize(device, probabilities)
    }
}

impl<R: AxisName, K: AxisName, W: AxisName>
    Module<(&Rows<R, K, W, m![1]>, &Probabilities<R, K, m![1]>)> for Reduce<1>
{
    type Output = HbmTensor<bf16, m![1], m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, probabilities): (&Rows<R, K, W, m![1]>, &Probabilities<R, K, m![1]>),
    ) -> Self::Output {
        linear(device, (rows, probabilities))
    }
}

impl<R: AxisName, K: AxisName, W: AxisName, const N: usize>
    Module<(&Rows<R, K, W, ChipMap<N>>, &Probabilities<R, K, ChipMap<N>>)> for Reduce<N>
{
    type Output = HbmTensor<bf16, ChipMap<N>, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, probabilities): (&Rows<R, K, W, ChipMap<N>>, &Probabilities<R, K, ChipMap<N>>),
    ) -> Self::Output {
        let rows = all_reduce(&mut *device, rows);
        linear(device, (&rows, probabilities))
    }
}
