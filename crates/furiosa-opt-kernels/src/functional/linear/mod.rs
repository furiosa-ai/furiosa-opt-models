//! Rows times a transposed weight, and the first maximum of scores.

use crate::tensor::{layout::Lanes, prelude::*};
pub use affine::Bias;
use argmax::Argmax;

pub mod affine;
pub mod argmax;
mod dense;
pub(crate) mod experts;
pub mod fp8;
pub mod nvfp4;
pub mod restore;

/// Features, the weight that projects them, its bias or `()`, and the output when the caller holds
/// it, in this order, by how each lies: [`linear`].
pub trait Linear {
    type Output;

    fn execute(self, device: &mut Device) -> Self::Output;
}

/// A module's caller hands the output over beside the features.
impl<'w, 'b, 'o, X, W, B, O> Linear for ((X, &'o mut O), &'w W, &'b B)
where
    (X, &'w W, &'b B, &'o mut O): Linear,
{
    type Output = <(X, &'w W, &'b B, &'o mut O) as Linear>::Output;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let ((input, output), weight, bias) = self;
        linear(device, (input, weight, bias, output))
    }
}

/// The lane groups of `Rows`, spelled as a mapping so that a row type naming them names `Rows`.
pub(crate) type Groups<Rows> = m![Rows / ({ Symbol<Lanes<Rows>> })];

/// The first token of the highest score, in every row.
#[inline(always)]
pub fn argmax<A: Argmax>(device: &mut Device, args: A) -> A::Output {
    args.execute(device)
}

/// `x @ weightᵀ + bias`, over `(input, weight, bias)` and the output when the caller holds it.
#[inline(always)]
pub fn linear<A: Linear>(device: &mut Device, args: A) -> A::Output {
    args.execute(device)
}
