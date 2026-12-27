//! The `Module` trait every model piece implements.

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
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct Optimized<M>(pub M);

/// A choice of value or module; a module choice is fixed when its parameters load.
#[derive(Clone)]
pub enum Either<A, B> {
    /// Selects the first alternative.
    Left(A),
    /// Selects the second alternative.
    Right(B),
}

/// A module's input taken up to its first boundary, where it returns its state; given back, the
/// state runs the next step, and the state types refuse any other order at compile time.
pub(crate) struct Begin<T>(pub(crate) T);
