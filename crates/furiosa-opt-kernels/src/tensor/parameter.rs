//! Retained parameter tensors.

use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

/// `[Out, In]` coefficients on chips `Chips`, held as `T`.
pub type Weight<In, Out, Chips = m![1], T = HbmTensor<bf16, Chips, m![Out, In]>> =
    Parameter<m![Out, In], Chips, T>;

/// Retained parameter of shape `S` on chips `Chips`, held as `T`: its BF16 HBM tensor, a borrow
/// of it in a borrowed tree, or the codes and scales of a quantized form.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Parameter<S: M, Chips: M = m![1], T = HbmTensor<bf16, Chips, S>> {
    pub tensor: T,
    shape: PhantomData<fn() -> (S, Chips)>,
}

impl<S: M, Chips: M, T> Parameter<S, Chips, T> {
    /// Retain the tensor, owned or borrowed, without copying or adding layout constraints.
    pub const fn new(tensor: T) -> Self {
        Self {
            tensor,
            shape: PhantomData,
        }
    }

    /// Borrow the retained BF16 tensor, owned or borrowed by the tree.
    pub fn tensor(&self) -> &HbmTensor<bf16, Chips, S>
    where
        T: Borrow<HbmTensor<bf16, Chips, S>>,
    {
        self.tensor.borrow()
    }
}

impl<S: M, Chips: M, T: fmt::Debug> fmt::Debug for Parameter<S, Chips, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Parameter")
            .field("tensor", &self.tensor)
            .finish()
    }
}

/// A parameter of ones, which a load places and no checkpoint stores: a unit gain that runs the
/// kernel of a learned one.
#[derive(Clone, Debug, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Ones<P>(pub P);

/// The parameter reads as the tensor it holds, as an op that takes any held form borrows it.
impl<S: M, Chips: M, T: Borrow<HbmTensor<bf16, Chips, S>>> Borrow<HbmTensor<bf16, Chips, S>>
    for Parameter<S, Chips, T>
{
    fn borrow(&self) -> &HbmTensor<bf16, Chips, S> {
        self.tensor.borrow()
    }
}

/// Another handle to the same parameter, so a module's copy can outlive the borrow of the tree.
impl<S: M, Chips: M> Clone for Parameter<S, Chips> {
    fn clone(&self) -> Self {
        // SAFETY: parameters are read-only; the alias names the same cells in the same order.
        Self::new(unsafe { self.tensor.view().alias() })
    }
}

impl<S: M, Chips: M, T> Clone for Parameter<S, Chips, &T> {
    fn clone(&self) -> Self {
        Self::new(self.tensor)
    }
}
