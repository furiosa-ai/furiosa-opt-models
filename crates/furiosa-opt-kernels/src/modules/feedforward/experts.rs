//! The expert matrices of a routed feed-forward, evaluated at the router's indices.

use crate::Module;
use crate::functional::linear::experts::{Indices, Rows};
use crate::functional::linear::linear;
use crate::tensor::{Chip, prelude::*, view};

/// `output[r][k] = weights[indices[r][k] - first] @ input[r]`, or `@ input[r][k]`; -0 for an
/// index outside `first..first + COUNT`.
#[derive(DeviceSend)]
pub struct Experts<I: AxisName, O: AxisName, const COUNT: usize, P: M = Chip> {
    /// Expert matrices in [Out, In] order.
    pub weights: [HbmTensor<bf16, P, m![O, I]>; COUNT],
    /// The router's index of the first expert, in the first lane of eight.
    pub first: HbmTensor<i32, P, m![1 # 8]>,
}

impl<I: AxisName, O: AxisName, R: AxisName, K: AxisName, const N: usize, P: M>
    Module<(&HbmTensor<bf16, P, m![R, I]>, &Indices<R, K, P>)> for Experts<I, O, N, P>
{
    type Output = Rows<R, K, O, P>;

    fn forward(
        &self,
        device: &mut Device,
        (input, indices): (&HbmTensor<bf16, P, m![R, I]>, &Indices<R, K, P>),
    ) -> Self::Output {
        linear(
            device,
            (
                (
                    |r, _| view::tile::<m![R], 1, m![R = 1 # R, I], _>(input.view(), r),
                    indices,
                    &self.first,
                ),
                &self.weights,
                &(),
            ),
        )
    }
}

impl<I: AxisName, O: AxisName, R: AxisName, K: AxisName, const N: usize, P: M>
    Module<(&Rows<R, K, I, P>, &Indices<R, K, P>)> for Experts<I, O, N, P>
{
    type Output = Rows<R, K, O, P>;

    fn forward(
        &self,
        device: &mut Device,
        (input, indices): (&Rows<R, K, I, P>, &Indices<R, K, P>),
    ) -> Self::Output {
        linear(
            device,
            (
                (
                    |r, k| {
                        view::tile::<m![K], 1, m![R = 1 # R, K = 1 # K, I], _>(
                            view::tile::<m![R], 1, m![R = 1 # R, K, I], _>(input.view(), r),
                            k,
                        )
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
