//! The `Module` trait every model piece implements, and `Begin`, the input of a module's first
//! phase.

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

/// `M` under the checkpoint and tree segment `NAME`; it computes and launches as `M`.
#[derive(Clone, DeviceSend)]
pub struct Named<const NAME: &'static str, M>(pub M);

impl<const NAME: &'static str, Args, M: Module<Args>> Module<Args> for Named<NAME, M> {
    type Output = M::Output;

    const TOPOLOGY: Topology = M::TOPOLOGY;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        self.0.forward(device, args)
    }
}

/// A module's input taken up to its first boundary, where it returns its state; given back, the
/// state runs the next step, and the state types refuse any other order at compile time.
pub(crate) struct Begin<T>(pub(crate) T);
