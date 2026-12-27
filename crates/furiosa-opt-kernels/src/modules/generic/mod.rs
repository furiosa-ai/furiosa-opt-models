//! Generic module wrappers: they route operands and outputs between child modules and hold no
//! model constants.

pub use choice::Either;
pub use interleave::{Branch, Interleave};
pub(crate) use layers::Collection;
pub use layers::{Layers, Repeat, Rolled, Unrolled};
pub(crate) use order::Order;

use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend, Topology};

mod choice;

mod layers;

mod interleave;

mod order;

/// `M` under the checkpoint and tree segment `NAME`; it computes and launches as `M`.
#[derive(Clone, DeviceSend)]
pub struct Named<const NAME: &'static str, M>(pub M);

impl<const NAME: &'static str, Args, M: Module<Args>> Module<Args> for Named<NAME, M> {
    type Output = M::Output;

    const TOPOLOGY: Topology = M::TOPOLOGY;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        self.0.forward(device, args)
    }
}
