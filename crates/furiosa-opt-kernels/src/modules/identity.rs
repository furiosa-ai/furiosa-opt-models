//! Layers that compute nothing.

use crate::Module;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// Returns its input, where a model leaves out a layer that its family has.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Identity;

impl<X> Module<X> for Identity {
    type Output = X;

    fn forward(&self, _: &mut Device, input: X) -> X {
        input
    }
}

/// Returns the first of its two inputs, where nothing reads the other: heads that no position turns.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct First;

impl<X, Y> Module<(X, Y)> for First {
    type Output = X;

    fn forward(&self, _: &mut Device, (first, _): (X, Y)) -> X {
        first
    }
}
