//! The `Module` trait every model piece implements.

use furiosa_opt_std::prelude::{Device, Topology};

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
