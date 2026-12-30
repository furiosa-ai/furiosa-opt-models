//! Serve loaded trees: decoders, media encoders and pipelines, each launching its modules through
//! one compiled entry.
//!
//! - `launch(forward, (device, &module, args))` runs any module on the chips and processing
//!   elements its `Module::TOPOLOGY` declares.
//! - A call returns once the runtime accepted its launch. A refusal at submission is the call's
//!   error; a failure after that surfaces where a result is read, which waits for the launch.
//! - Nothing loads an entry before a call, so loading a tree compiles and binds none; a binary that
//!   opens roots through the registry contains the kernels of every listed model.
//! - A [`Model`] is a root of any kind: it moves between memories and takes updates of its weights,
//!   and each kind adds `new` and the calls it serves.
//! - [`Parameters`] are a root's [`Weights`], wherever they lie; they move between memories and refuse
//!   writes to shared or torn ones. [`Options`] is what every root takes when it opens.
//! - [`Metadata`] is what a call reads beside its input: a root packs it on the host without the
//!   device, so a framework prepares a call while the one before it runs.

pub mod decoder;
pub mod diffusion;
pub mod encoder;
mod metadata;
mod model;
mod parameters;
mod updates;

pub use metadata::Metadata;
pub(crate) use metadata::viewed;
pub use model::Model;
pub(crate) use parameters::{Parameters, Scoped, Update, Weights};
pub use updates::HostTensors;

use crate::Error;
use furiosa_opt_kernels::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend, device, launch};
use furiosa_opt_std::runtime::DeviceOutput;
use model::Moves;
use parameters::SHARED;

// --8<-- [start:entry]
/// Runs a module on the topology it declares, on the arguments its launch passes.
#[device(
    chip = <M as Module<Args>>::TOPOLOGY.chips as usize,
    pe = <M as Module<Args>>::TOPOLOGY.pes as usize,
)]
pub(crate) fn forward<M, Args, O>(device: &mut Device, module: &M, args: Args) -> O
where
    M: DeviceSend + Module<Args, Output = O>,
    Args: DeviceSend,
    O: DeviceOutput,
{
    module.forward(device, args)
}
// --8<-- [end:entry]

/// Launches `module` on `args`, which writes `output`, and returns once the device accepted it.
pub(crate) fn submit<M, Args, O>(
    device: &mut Device,
    module: &M,
    args: Args,
    output: &mut O,
) -> Result<(), Error>
where
    M: DeviceSend + Module<Args, Output = O>,
    Args: DeviceSend,
    O: DeviceOutput,
{
    launch(forward, (device, module, args))
        .output(output)
        .submit()
        .accepted()
        .map(drop)?;
    Ok(())
}

/// Choices for opening a root, which every kind of model takes; a choice the registry refuses is
/// reported before any weight is read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub(crate) chips: Option<usize>,
    pub(crate) architecture: Option<String>,
}

impl Options {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run onto `chips` chips instead of the one count the selected model allows; opening refuses
    /// zero.
    pub fn chips(self, chips: usize) -> Self {
        Self {
            chips: Some(chips),
            ..self
        }
    }

    /// Select the architecture `name` instead of the one the checkpoint names; opening refuses a
    /// name the registry does not list.
    pub fn architecture(self, name: impl Into<String>) -> Self {
        Self {
            architecture: Some(name.into()),
            ..self
        }
    }
}

impl AsRef<Self> for Options {
    fn as_ref(&self) -> &Self {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::forward;
    use furiosa_opt_kernels::Module;
    use furiosa_opt_kernels::primitives::{Transport, contramap};
    use furiosa_opt_std::prelude::*;

    type Scalar = HbmTensor<f32, m![1], m![1]>;

    /// Returns a copy of its input; its call also reads an env and borrows a state.
    #[derive(DeviceSend)]
    struct Echo;

    impl<'a> Module<(&'a Scalar, &'a Scalar, &'a mut Scalar)> for Echo {
        type Output = Scalar;

        fn forward(
            &self,
            device: &mut Device,
            (input, _, _): (&'a Scalar, &'a Scalar, &'a mut Scalar),
        ) -> Scalar {
            contramap::<Self::Output, { Transport::Tdma }, (), _>(device, input)
        }
    }

    /// A module that declares a four-chip launch.
    #[derive(DeviceSend)]
    struct Sharded;

    impl Module<()> for Sharded {
        type Output = ();

        const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

        fn forward(&self, _: &mut Device, (): ()) {}
    }

    /// A launch runs on the topology its module declares, also behind a reference.
    #[test]
    fn topology_follows_module() {
        fn topology<F: DeviceFn<A>, A: DeviceSend>(_: F) -> Topology {
            F::TOPOLOGY
        }

        let one = Topology { chips: 1, pes: 8 };
        let four = Topology { chips: 4, pes: 8 };
        assert_eq!(
            topology::<_, (&mut Device, &Echo, (&Scalar, &Scalar, &mut Scalar))>(forward),
            one
        );
        assert_eq!(topology::<_, (&mut Device, &Sharded, ())>(forward), four);
        assert_eq!(topology::<_, (&mut Device, &&Sharded, ())>(forward), four);
    }
}
