//! The expert matrices of a routed feed-forward, evaluated at the router's indices.

use crate::Module;
use crate::functional::linear::experts::{Indices, Rows};
use crate::functional::linear::linear;
use crate::tensor::Chip;
use furiosa_opt_std::prelude::*;

/// `output[r][k] = weights[indices[r][k] - first] @ input[r]`, or `@ input[r][k]`; -0 for an
/// index outside `first..first + COUNT`.
#[derive(DeviceSend)]
pub struct Experts<In: AxisName, Out: AxisName, const COUNT: usize, C: M = Chip> {
    /// Expert matrices in [Out, In] order.
    pub weights: [HbmTensor<bf16, C, m![Out, In]>; COUNT],
    /// The router's index of the first expert, in the first lane of eight.
    pub first: HbmTensor<i32, C, m![1 # 8]>,
}

impl<I: AxisName, Out: AxisName, R: AxisName, K: AxisName, const N: usize, C: M>
    Module<(&HbmTensor<bf16, C, m![R, I]>, &Indices<R, K, C>)> for Experts<I, Out, N, C>
{
    type Output = Rows<R, K, Out, C>;

    fn forward(
        &self,
        device: &mut Device,
        (input, indices): (&HbmTensor<bf16, C, m![R, I]>, &Indices<R, K, C>),
    ) -> Self::Output {
        linear(
            device,
            (
                (
                    |r, _| input.view().tile::<m![R], 1, m![R = 1 # R, I]>(r),
                    indices,
                    &self.first,
                ),
                &self.weights,
                &(),
            ),
        )
    }
}

impl<I: AxisName, Out: AxisName, R: AxisName, K: AxisName, const N: usize, C: M>
    Module<(&Rows<R, K, I, C>, &Indices<R, K, C>)> for Experts<I, Out, N, C>
{
    type Output = Rows<R, K, Out, C>;

    fn forward(
        &self,
        device: &mut Device,
        (input, indices): (&Rows<R, K, I, C>, &Indices<R, K, C>),
    ) -> Self::Output {
        linear(
            device,
            (
                (
                    |r, k| {
                        input
                            .view()
                            .tile::<m![R], 1, m![R = 1 # R, K, I]>(r)
                            .tile::<m![K], 1, m![R = 1 # R, K = 1 # K, I]>(k)
                    },
                    indices,
                    &self.first,
                ),
                &self.weights,
                &(),
            ),
        )
    }
}
