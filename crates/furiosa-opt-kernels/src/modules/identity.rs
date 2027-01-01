//! Layers that compute nothing.

use crate::Module;
use crate::tensor::{memory::Transfer, prelude::*};

/// Returns its input, where a model leaves out a layer that its family has.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Identity;

impl<X> Module<X> for Identity {
    type Output = X;

    fn forward(&self, _: &mut Device, input: X) -> X {
        input
    }
}
