//! Heads that read a body's output: readouts, poolers and classifiers.

use crate::Module;
use crate::tensor::{memory::Transfer, prelude::*};
pub use classifier::Classifier;
pub use pooled::Pooler;
pub use readout::Selected;

mod classifier;
mod pooled;
mod readout;

/// Applies a head to borrowed body output and returns only the head output, or pairs a vocabulary
/// projection with its token ranks for greedy readout.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Readout<Body, Head>(pub Body, pub Head);

impl<Body, Head> Readout<Body, Head> {
    /// The body whose output the head reads, so a family names it through its binding.
    pub type Body = Body;

    /// The head that reads the body's output, so a family names it through its binding.
    pub type Head = Head;

    pub const fn body(&self) -> &Body {
        &self.0
    }

    pub const fn head(&self) -> &Head {
        &self.1
    }
}

impl<Args, Y, Z, Body, Head> Module<Args> for Readout<Body, Head>
where
    Body: Module<Args, Output = Y>,
    Head: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, args: Args) -> Z {
        let hidden = self.0.forward(&mut *device, args);
        self.1.forward(device, &hidden)
    }
}
