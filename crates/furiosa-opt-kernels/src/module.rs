//! The `Module` trait every model piece implements, and `Begin`, the input of a module's first
//! phase.

use furiosa_opt_std::prelude::Device;

// --8<-- [start:module]
/// A parameterized computation on the device, over its arguments.
pub trait Module<Args> {
    /// Result of the computation for this argument type.
    type Output;

    /// Computes the output from the arguments.
    fn forward(&self, device: &mut Device, args: Args) -> Self::Output;
}

impl<Args, M: Module<Args> + ?Sized> Module<Args> for &M {
    type Output = M::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        (**self).forward(device, args)
    }
}
// --8<-- [end:module]

/// A module's input taken up to its first boundary, where it returns its state; given back, the
/// state runs the next step, and the state types refuse any other order at compile time.
pub(crate) struct Begin<T>(pub(crate) T);
