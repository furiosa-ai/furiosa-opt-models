//! Device quantization forms and numerical contracts: how quantized weights and activations are
//! stored and restored to the values an op computes with.

use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Chip;

pub mod fp8;
pub mod nvfp4;
pub mod rounded;
pub mod scaled;
pub mod split;

/// Codes of `E` in mapping `W` (default `[Out, In]`) with one `S` scale for each block of them
/// in mapping `B`, restored to the values a linear multiplies under contract `C`, held in memory
/// `Space`.
#[derive(DeviceSend)]
pub struct BlockScaled<
    In: AxisName,
    Out: AxisName,
    E: MaterializableScalar,
    S: MaterializableScalar,
    B: M + 'static,
    C,
    Chips: M + 'static = Chip,
    Space: Memory = Hbm,
    W: M + 'static = m![Out, In],
> {
    /// Codes in mapping `W`.
    pub weight: Space::Tensor<E, Chips, W>,
    /// The scale of each block of codes.
    pub weight_scale: Space::Tensor<S, Chips, B>,
    /// The operands of the contract.
    pub contract: C,
    shape: PhantomData<fn() -> (In, Out, E, S, B, Chips, W)>,
}

impl<
    In: AxisName,
    Out: AxisName,
    E: MaterializableScalar,
    S: MaterializableScalar,
    B: M + 'static,
    C,
    Chips: M + 'static,
    Space: Memory,
    W: M + 'static,
> BlockScaled<In, Out, E, S, B, C, Chips, Space, W>
{
    /// Holds `weight` codes and their scales with the `contract` that restores them.
    pub const fn new(
        weight: Space::Tensor<E, Chips, W>,
        weight_scale: Space::Tensor<S, Chips, B>,
        contract: C,
    ) -> Self {
        Self {
            weight,
            weight_scale,
            contract,
            shape: PhantomData,
        }
    }

    pub fn codes(&self) -> &HbmTensor<E, Chips, W>
    where
        Space::Tensor<E, Chips, W>: Borrow<HbmTensor<E, Chips, W>>,
    {
        self.weight.borrow()
    }

    pub fn scales(&self) -> &HbmTensor<S, Chips, B>
    where
        Space::Tensor<S, Chips, B>: Borrow<HbmTensor<S, Chips, B>>,
    {
        self.weight_scale.borrow()
    }
}

impl<In, Out, E, S, B, C, Chips, Space, W> fmt::Debug
    for BlockScaled<In, Out, E, S, B, C, Chips, Space, W>
where
    In: AxisName,
    Out: AxisName,
    E: MaterializableScalar,
    S: MaterializableScalar,
    B: M + 'static,
    C: fmt::Debug,
    Chips: M + 'static,
    Space: Memory,
    W: M + 'static,
    Space::Tensor<E, Chips, W>: fmt::Debug,
    Space::Tensor<S, Chips, B>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockScaled")
            .field("weight", &self.weight)
            .field("weight_scale", &self.weight_scale)
            .field("contract", &self.contract)
            .finish()
    }
}

/// The output rows of one of the `N` projections a weight of `Out` rows holds in order.
pub struct ProjectionPart<Out, const N: usize>(PhantomData<Out>);

marker!([Out, const N: usize] ProjectionPart<Out, N>);

impl<Out: AxisName, const N: usize> AxisName for ProjectionPart<Out, N> {
    const NAME: Ident = Ident::new("Part");
    const SIZE: usize = {
        assert!(Out::SIZE.is_multiple_of(N));
        Out::SIZE / N
    };
}

/// Another handle to the same codes and scales, so a module's copy can outlive the borrow of the
/// tree.
impl<In, Out, E, S, B, C, Chips, W> Clone for BlockScaled<In, Out, E, S, B, C, Chips, Hbm, W>
where
    In: AxisName,
    Out: AxisName,
    E: MaterializableScalar,
    S: MaterializableScalar,
    B: M + 'static,
    C: Copy,
    Chips: M + 'static,
    W: M + 'static,
{
    fn clone(&self) -> Self {
        // SAFETY: parameters are read-only; each alias names the same cells in the same order.
        let (weight, weight_scale) =
            unsafe { (self.weight.view().alias(), self.weight_scale.view().alias()) };
        Self::new(weight, weight_scale, self.contract)
    }
}
