//! Bind a request's checked block prefix to a leaf while preserving owned live results.

use crate::Module;
use crate::modules::feedforward;
use crate::tensor::live::{BlockPrefix, Live};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::{AxisName, Device, DeviceSend};

/// Project `&Live<T, R>` to borrowed checked-prefix operands for an MLP's leaves.
///
/// The input is `(&live, (&prefix, env))`. Each child receives `&prefix.with(hidden.value())`
/// and returns an owned [`Live`] value directly; no tensor allocation, copy, repacking or
/// metadata read is added.
///
/// **Same-interval precondition:** request preparation must derive `prefix` and the input's
/// initialized live interval from the same checked work geometry. The input must start at zero
/// and have exactly `prefix.rows()` initialized rows; each child must preserve that interval.
/// This adapter does not round, truncate or extend arbitrary live ranges. It does not check or
/// assert the precondition on the device. Derive both readers once at the checked request
/// boundary and preserve the interval through the composition.
///
/// Loading and residency preserve the wrapped child's existing names and leaf identities.
#[derive(Clone, Copy, Debug, DeviceSend, Transfer)]
pub struct Prefix<M>(pub M);

impl<'i, 'p, T, Y, Z, O, R: AxisName, B: AxisName, Up, Activation, Down, E>
    Module<(&'i Live<T, R>, (&'p BlockPrefix<(), R, B>, E))>
    for Prefix<feedforward::Mlp<Up, Activation, Down>>
where
    Up: for<'v> Module<&'v BlockPrefix<&'i T, R, B>, Output = Live<Y, R>>,
    Activation: for<'y, 'v> Module<&'v BlockPrefix<&'y Y, R, B>, Output = Live<Z, R>>,
    Down: for<'z, 'v> Module<&'v BlockPrefix<&'z Z, R, B>, Output = Live<O, R>>,
{
    type Output = Live<O, R>;

    fn forward(
        &self,
        device: &mut Device,
        (input, (prefix, _)): (&'i Live<T, R>, (&'p BlockPrefix<(), R, B>, E)),
    ) -> Self::Output {
        let hidden = self.0.up.forward(&mut *device, &prefix.with(input.value()));
        let hidden = self
            .0
            .activation
            .forward(&mut *device, &prefix.with(hidden.value()));
        self.0.down.forward(device, &prefix.with(hidden.value()))
    }
}
