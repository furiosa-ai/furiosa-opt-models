//! Weight and activation forms: how a tensor's values are stored and the numerical contract that
//! returns them to the values an op computes with.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::parallel::Chip;

pub mod fp8;
pub mod grouped;
pub mod nvfp4;
pub mod rounded;
pub mod sharded;
pub mod split;

/// Codes of `E` in [output, input] order with one `S` scale for each block of them, the scales
/// stored in mapping `B`, which returns them to the values a linear multiplies under contract `C`;
/// the codes are held as `W` and the scales as `T`, owned or borrowed.
#[derive(DeviceSend)]
pub struct BlockScaled<
    In: AxisName,
    Out: AxisName,
    E: Scalar,
    S: Scalar,
    B: M,
    C,
    Chips: M = Chip,
    W = HbmTensor<E, Chips, m![Out, In]>,
    T = HbmTensor<S, Chips, B>,
> {
    /// Codes in [output, input] order.
    pub weight: W,
    /// The scale of each block of codes.
    pub weight_scale: T,
    /// The operands of the contract.
    pub contract: C,
    pub shape: PhantomData<fn() -> (In, Out, E, S, B, Chips)>,
}

impl<In: AxisName, Out: AxisName, E: Scalar, S: Scalar, B: M, C, Chips: M, W, T>
    BlockScaled<In, Out, E, S, B, C, Chips, W, T>
{
    pub fn new(weight: W, weight_scale: T, contract: C) -> Self {
        Self {
            weight,
            weight_scale,
            contract,
            shape: PhantomData,
        }
    }

    pub fn codes(&self) -> &HbmTensor<E, Chips, m![Out, In]>
    where
        W: Borrow<HbmTensor<E, Chips, m![Out, In]>>,
    {
        self.weight.borrow()
    }

    pub fn scales(&self) -> &HbmTensor<S, Chips, B>
    where
        T: Borrow<HbmTensor<S, Chips, B>>,
    {
        self.weight_scale.borrow()
    }
}

/// The output rows of one of the `N` projections a weight of `Out` rows holds in order.
#[derive(Clone, Debug)]
pub struct Part<Out, const N: usize>(PhantomData<Out>);

impl<Out: AxisName, const N: usize> AxisName for Part<Out, N> {
    const NAME: Ident = Ident::new("Part");
    const SIZE: usize = {
        assert!(Out::SIZE.is_multiple_of(N));
        Out::SIZE / N
    };
}

/// Another handle to the same codes and scales, so a module's copy can outlive the borrow of the
/// tree.
impl<In, Out, E, S, B, C, Chips> Clone for BlockScaled<In, Out, E, S, B, C, Chips>
where
    In: AxisName,
    Out: AxisName,
    E: MaterializableScalar,
    S: MaterializableScalar,
    B: M,
    C: Copy,
    Chips: M,
{
    fn clone(&self) -> Self {
        // SAFETY: parameters are read-only; each alias names the same cells in the same order.
        let (weight, weight_scale) =
            unsafe { (self.weight.view().alias(), self.weight_scale.view().alias()) };
        Self::new(weight, weight_scale, self.contract)
    }
}

/// Retained parameter of shape `S` on chips `Chips`, held as `T`: its BF16 HBM tensor, a borrow
/// of it in a borrowed tree, or the codes and scales of a quantized form.
#[derive(DeviceSend)]
pub struct Weight<S: M, Chips: M = m![1], T = HbmTensor<bf16, Chips, S>> {
    pub tensor: T,
    pub shape: PhantomData<fn() -> (S, Chips)>,
}

impl<S: M, Chips: M, T> Weight<S, Chips, T> {
    /// Retain the tensor, owned or borrowed, without copying or adding layout constraints.
    pub const fn new(tensor: T) -> Self {
        Self {
            tensor,
            shape: PhantomData,
        }
    }

    /// The retained tensor itself, for a parameter form that holds it directly.
    pub fn into_tensor(self) -> T {
        self.tensor
    }

    /// The form the parameter is held in.
    pub fn held(&self) -> &T {
        &self.tensor
    }

    /// Borrow the retained BF16 tensor, owned or borrowed by the tree.
    pub fn tensor(&self) -> &HbmTensor<bf16, Chips, S>
    where
        T: Borrow<HbmTensor<bf16, Chips, S>>,
    {
        self.tensor.borrow()
    }
}

/// The parameter reads as the tensor it holds, as an op that takes any held form borrows it.
impl<S: M, Chips: M, T: Borrow<HbmTensor<bf16, Chips, S>>> Borrow<HbmTensor<bf16, Chips, S>>
    for Weight<S, Chips, T>
{
    fn borrow(&self) -> &HbmTensor<bf16, Chips, S> {
        self.tensor.borrow()
    }
}

/// Another handle to the same parameter, so a module's copy can outlive the borrow of the tree.
impl<S: M, Chips: M> Clone for Weight<S, Chips> {
    fn clone(&self) -> Self {
        // SAFETY: parameters are read-only; the alias names the same cells in the same order.
        Self::new(unsafe { self.tensor.view().alias() })
    }
}

impl<S: M, Chips: M, T> Clone for Weight<S, Chips, &T> {
    fn clone(&self) -> Self {
        Self::new(self.tensor)
    }
}
