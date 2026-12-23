//! Lossless transfers between memory tiers (`Storage`, `Host`, and `Hbm`).
//!
//! - [`Transfer`] moves already-laid-out storage to target tier `To` on a device.

use furiosa_opt_models::tensor::memory::Tensor;
pub use furiosa_opt_models::tensor::memory::{Hbm, Host, Storage};
use furiosa_opt_std::prelude::Device;
use std::io;

/// Lossless transfer of already-laid-out storage to target memory tier `To`.
pub trait Transfer<To> {
    /// Transferred storage or runtime handle returned on completion.
    type Output;
    /// Failure reported when the transfer cannot complete.
    type Error;

    /// Transfer storage to tier `To` on `device`.
    fn transfer(&self, device: &mut Device, to: To) -> Result<Self::Output, Self::Error>;
}

impl Transfer<Hbm> for Tensor<Host> {
    type Output = Tensor<Hbm>;
    type Error = io::Error;

    fn transfer(&self, device: &mut Device, _: Hbm) -> io::Result<Tensor<Hbm>> {
        self.to_hbm(device)
    }
}

impl Transfer<Host> for Tensor<Hbm> {
    type Output = Tensor<Host>;
    type Error = io::Error;

    fn transfer(&self, device: &mut Device, _: Host) -> io::Result<Tensor<Host>> {
        self.to_host(device)
    }
}

#[cfg(test)]
mod tests {
    use super::{Hbm, Host, Transfer};
    use crate::Tensor;
    use crate::decoder::{Adapter, CausalLM, Classifier, Decoder};
    use crate::encoder::{Audio, Vision};
    use furiosa_opt_models::load::LoadError;
    use furiosa_opt_std::prelude::Device;
    use std::io;

    fn move_to_host<T: Transfer<Host>>(
        item: &T,
        device: &mut Device,
    ) -> Result<T::Output, T::Error> {
        item.transfer(device, Host)
    }

    fn move_to_hbm<T: Transfer<Hbm>>(item: &T, device: &mut Device) -> Result<T::Output, T::Error> {
        item.transfer(device, Hbm)
    }

    /// Every Host/HBM tensor and model handle implements `Transfer` with lossless error types.
    #[test]
    fn implements_transfer_for_tensors_and_models() {
        let _: fn(&Tensor<Host>, &mut Device) -> io::Result<Tensor<Hbm>> =
            move_to_hbm::<Tensor<Host>>;
        let _: fn(&Tensor<Hbm>, &mut Device) -> io::Result<Tensor<Host>> =
            move_to_host::<Tensor<Hbm>>;
        let _: fn(&Decoder<Host>, &mut Device) -> Result<Decoder<Hbm>, LoadError> =
            move_to_hbm::<Decoder<Host>>;
        let _: fn(&Decoder<Hbm>, &mut Device) -> Result<Decoder<Host>, LoadError> =
            move_to_host::<Decoder<Hbm>>;
        let _: fn(&CausalLM<Host>, &mut Device) -> Result<CausalLM<Hbm>, LoadError> =
            move_to_hbm::<CausalLM<Host>>;
        let _: fn(&CausalLM<Hbm>, &mut Device) -> Result<CausalLM<Host>, LoadError> =
            move_to_host::<CausalLM<Hbm>>;
        let _: fn(&Classifier<Host>, &mut Device) -> Result<Classifier<Hbm>, LoadError> =
            move_to_hbm::<Classifier<Host>>;
        let _: fn(&Classifier<Hbm>, &mut Device) -> Result<Classifier<Host>, LoadError> =
            move_to_host::<Classifier<Hbm>>;
        let _: fn(&Vision<Host>, &mut Device) -> Result<Vision<Hbm>, LoadError> =
            move_to_hbm::<Vision<Host>>;
        let _: fn(&Vision<Hbm>, &mut Device) -> Result<Vision<Host>, LoadError> =
            move_to_host::<Vision<Hbm>>;
        let _: fn(&Audio<Host>, &mut Device) -> Result<Audio<Hbm>, LoadError> =
            move_to_hbm::<Audio<Host>>;
        let _: fn(&Audio<Hbm>, &mut Device) -> Result<Audio<Host>, LoadError> =
            move_to_host::<Audio<Hbm>>;
        let _: fn(&Adapter<Host>, &mut Device) -> Result<Adapter<Hbm>, LoadError> =
            move_to_hbm::<Adapter<Host>>;
        let _: fn(&Adapter<Hbm>, &mut Device) -> Result<Adapter<Host>, LoadError> =
            move_to_host::<Adapter<Hbm>>;
    }
}
