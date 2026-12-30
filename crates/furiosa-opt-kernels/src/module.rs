//! The `Module` trait every model piece implements.

use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::{Device, DeviceSend, Topology};

// --8<-- [start:module]
/// A parameterized computation on the device, over its arguments.
pub trait Module<Args> {
    /// Result of the computation for this argument type.
    type Output;

    /// Chips and processing elements per chip that a launch of this module runs on.
    const TOPOLOGY: Topology = Topology { chips: 1, pes: 8 };

    /// Computes the output from the arguments.
    fn forward(&self, device: &mut Device, args: Args) -> Self::Output;
}

impl<Args, M: Module<Args> + ?Sized> Module<Args> for &M {
    type Output = M::Output;

    const TOPOLOGY: Topology = M::TOPOLOGY;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        (**self).forward(device, args)
    }
}
// --8<-- [end:module]

/// The model `M`, launched as the one device kernel that is compiled for all of it.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, DeviceSend, Transfer)]
pub struct Scheduled<M>(pub M);

impl<M> Scheduled<M> {
    /// The model in place, over the weights it already holds.
    #[inline]
    pub fn of(model: &M) -> &Self {
        // SAFETY: `Self` is transparent over `M`.
        unsafe { &*std::ptr::from_ref(model).cast() }
    }
}

/// The model `M`, launched as a walk of its tree: each module's whole output before the next.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, DeviceSend, Transfer)]
pub struct Sequential<M>(pub M);

impl<M> Sequential<M> {
    /// The model in place, over the weights it already holds.
    #[inline]
    pub fn of(model: &M) -> &Self {
        // SAFETY: `Self` is transparent over `M`.
        unsafe { &*std::ptr::from_ref(model).cast() }
    }
}

impl<Args, M: Module<Args>> Module<Args> for Sequential<M> {
    type Output = M::Output;

    const TOPOLOGY: Topology = M::TOPOLOGY;

    #[inline]
    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        self.0.forward(device, args)
    }
}
