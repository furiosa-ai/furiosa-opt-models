//! Waveform readouts from spectral features and caller-owned history.

use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Converts projected spectral features to a waveform using history, then trims to the extent.
#[derive(DeviceSend)]
pub struct Waveform<Projection, Spectrum, Inverse, Trim> {
    pub projection: Projection,
    pub spectrum: Spectrum,
    pub inverse: Inverse,
    pub trim: Trim,
}

/// The extent accompanies the features; the history is lent to the inverse transform.
impl<'s, X, P, S, W, O, H, T, Projection, Spectrum, Inverse, Trim> Module<((&X, T), &'s mut H)>
    for Waveform<Projection, Spectrum, Inverse, Trim>
where
    Projection: for<'x> Module<&'x X, Output = P>,
    Spectrum: for<'x> Module<&'x P, Output = S>,
    Inverse: for<'x> Module<(&'x S, &'s mut H), Output = W>,
    Trim: Module<(W, T), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, ((hidden, extent), history): ((&X, T), &'s mut H)) -> O {
        let projected = self.projection.forward(&mut *device, hidden);
        let spectrum = self.spectrum.forward(&mut *device, &projected);
        let waveform = self.inverse.forward(&mut *device, (&spectrum, history));
        self.trim.forward(device, (waveform, extent))
    }
}
