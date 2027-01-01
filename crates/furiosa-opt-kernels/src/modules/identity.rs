//! Layers that compute nothing.

use crate::Module;
use crate::tensor::{memory::Transfer, prelude::*};

/// Returns its input, where a model leaves out a layer that its family has.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Identity;

impl<I> Module<I> for Identity {
    type Output = I;

    fn forward(&self, _: &mut Device, input: I) -> I {
        input
    }
}
