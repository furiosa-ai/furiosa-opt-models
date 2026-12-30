//! Heads that read a body's output: readouts, poolers, and retrieval, sparse and masked heads.

use crate::Module;
use crate::tensor::memory::Transfer;
pub use classifier::Classifier;
use furiosa_opt_std::prelude::*;
pub use greedy::Greedy;
pub use pooled::{FeatureHead, MaskedHead, Pooler, SelectRow, SequenceHead};
pub use readout::Selected;

pub(super) mod argmax;
mod classifier;
mod greedy;
mod pooled;
mod readout;

/// Applies a head to borrowed body output and returns only the head output; the body and the head
/// read under the names their family gives them.
#[derive(Clone, DeviceSend, Transfer)]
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
