//! Serve loaded trees: decoders, media encoders and pipelines, each launching its modules through
//! one compiled entry.
//!
//! - `launch(forward, (device, &module, args))` runs any module on the chips and processing
//!   elements its `Module::TOPOLOGY` declares.
//! - A call returns once the runtime accepted its launch. A refusal at submission is the call's
//!   error; a failure after that surfaces where a result is read, which waits for the launch.
//! - Nothing loads an entry before a call, so loading a tree compiles and binds none; a binary that
//!   opens roots through the registry contains the kernels of every listed model.
//! - [`Weights`] is where a root's weight tree lies; it moves the tree between memories and refuses
//!   writes to shared or torn weights. [`Options`] is what every root takes when it opens.

pub mod decoder;
pub mod diffusion;
pub mod encoder;

use crate::Error;
use crate::checkpoint::{Checkpoint, Delta, Host, Storage, Transfer, transfer};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::{Device, DeviceSend, device};
use furiosa_opt_std::runtime::DeviceOutput;
use std::sync::Arc;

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

/// Weights on a device, which other roots may alias leaf by leaf.
pub(crate) struct Loaded<T> {
    tree: T,
    /// Shared by every root whose tree aliases a leaf of this one.
    ownership: Arc<()>,
    /// Whether a failed overwrite may have torn the tree.
    poisoned: bool,
}

impl<T> Loaded<T> {
    /// Weights that no other root aliases.
    pub(crate) fn new(tree: T) -> Self {
        Self {
            tree,
            ownership: Arc::default(),
            poisoned: false,
        }
    }

    /// The weights, refused once a failed overwrite may have torn them.
    pub(crate) fn get(&self) -> Result<&T, Error> {
        match self.poisoned {
            true => Err(Error::Device(furiosa_opt_std::Error::Poisoned)),
            false => Ok(&self.tree),
        }
    }

    /// The weights `build` makes of these, whose leaves they may alias.
    pub(crate) fn replace(
        &self,
        build: impl FnOnce(&T) -> Result<T, Error>,
    ) -> Result<Self, Error> {
        Ok(Self {
            tree: build(self.get()?)?,
            ownership: Arc::clone(&self.ownership),
            poisoned: false,
        })
    }

    /// Runs `write` with the update `read` gives, refused before the read while another root
    /// aliases these weights.
    ///
    /// They stay poisoned unless every write succeeds, so an error or an unwind leaves none to serve
    /// torn.
    pub(crate) fn overwrite<U>(
        &mut self,
        read: impl FnOnce(&T) -> Result<U, Error>,
        write: impl FnOnce(&mut T, &U) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.get()?;
        if Arc::strong_count(&self.ownership) > 1 {
            return Err(Error::InvalidInput(SHARED.into()));
        }
        let update = read(&self.tree)?;
        self.poisoned = true;
        write(&mut self.tree, &update)?;
        self.poisoned = false;
        Ok(())
    }
}

/// The weights `T` of a root in the memory it is in.
pub(crate) enum Weights<T: Transfer> {
    /// A checkpoint none of them is read from yet.
    Storage(Arc<Checkpoint>),
    Host(T::In<Host>),
    Dram(Loaded<T>),
}

impl<T: Transfer<In<Dram> = T>> Weights<T> {
    /// The loaded weights, refused once a failed overwrite may have torn them.
    pub(crate) fn loaded(&self) -> Result<&T, Error> {
        match self {
            Self::Dram(loaded) => loaded.get(),
            Self::Storage(_) | Self::Host(_) => unreachable!("a root on a device holds its tree"),
        }
    }

    /// The weights staged in host memory: as `read` finds them in the checkpoint, or downloaded
    /// from `device`.
    pub(crate) fn to_host(
        &self,
        device: Option<&mut Device>,
        read: impl FnOnce(&Checkpoint) -> Result<T::In<Storage>, Error>,
    ) -> Result<Self, Error> {
        let staged = match (self, device) {
            (Self::Storage(checkpoint), None) => transfer::stage::<T>(&read(checkpoint)?)?,
            (Self::Dram(loaded), Some(device)) => transfer::download::<T>(loaded.get()?, device)?,
            _ => unreachable!("Storage stages without a device and Dram downloads with one"),
        };
        Ok(Self::Host(staged))
    }

    /// The weights on `device`: as `read` finds them in the checkpoint, or uploaded.
    pub(crate) fn to_device(
        &self,
        device: &mut Device,
        read: impl FnOnce(&Checkpoint) -> Result<T::In<Storage>, Error>,
    ) -> Result<Self, Error> {
        let tree = match self {
            Self::Storage(checkpoint) => transfer::load::<T>(&read(checkpoint)?, device)?,
            Self::Host(staged) => transfer::upload::<T>(staged, device)?,
            Self::Dram(_) => unreachable!("the weights are on a device already"),
        };
        Ok(Self::Dram(Loaded::new(tree)))
    }

    /// New weights that hold the leaves of the update `read` gives and share every other leaf.
    pub(crate) fn replace(
        &self,
        device: Option<&mut Device>,
        read: impl FnOnce() -> Result<T::In<Delta>, Error>,
    ) -> Result<Self, Error> {
        Ok(match (self, device) {
            (Self::Host(staged), None) => {
                Self::Host(transfer::replace_host::<T>(staged, &read()?)?)
            }
            (Self::Dram(loaded), Some(device)) => {
                Self::Dram(loaded.replace(|tree| transfer::replace::<T>(tree, &read()?, device))?)
            }
            _ => unreachable!("Host updates without a device and Dram with one"),
        })
    }

    /// Writes the leaves of the update `read` gives in place, all of them or, in host memory, none;
    /// loaded weights as [`Loaded::overwrite`] does.
    pub(crate) fn overwrite(
        &mut self,
        device: Option<&mut Device>,
        read: impl FnOnce() -> Result<T::In<Delta>, Error>,
    ) -> Result<(), Error> {
        match (self, device) {
            (Self::Host(staged), None) => {
                *staged = transfer::replace_host::<T>(staged, &read()?)?;
                Ok(())
            }
            (Self::Dram(loaded), Some(device)) => loaded.overwrite(
                |_| read(),
                |tree, update| transfer::overwrite::<T>(tree, update, device),
            ),
            _ => unreachable!("Host updates without a device and Dram with one"),
        }
    }
}

/// The refusal of an overwrite of weights that another handle shares.
pub(crate) const SHARED: &str =
    "device weights are shared with another handle; use replace instead";

#[cfg(test)]
mod tests {
    use super::{Loaded, SHARED, forward};
    use crate::Error;
    use furiosa_opt_kernels::Module;
    use furiosa_opt_std::prelude::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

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
            input.to_hbm(&mut device.tdma)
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

    fn count(writes: &mut usize, (): &()) -> Result<(), Error> {
        *writes += 1;
        Ok(())
    }

    /// Weights a replaced root still aliases are refused before the update is read, by either
    /// root, and take writes again once the other is gone.
    #[test]
    fn refuses_to_overwrite_shared_weights() -> Result<(), Error> {
        let mut parent = Loaded::new(0);
        parent.overwrite(|_| Ok(()), count)?;
        assert_eq!(*parent.get()?, 1);

        let mut child = parent.replace(|&writes| Ok(writes))?;
        for root in [&mut parent, &mut child] {
            let refused = root.overwrite(|_| unreachable!("no read"), count);
            assert!(matches!(refused, Err(Error::InvalidInput(reason)) if reason == SHARED));
        }
        drop(parent);
        child.overwrite(|_| Ok(()), count)?;
        assert_eq!(*child.get()?, 2);
        Ok(())
    }

    /// An error or a panic of a write poisons every later use of the weights, so torn ones are never
    /// served; a refused update leaves them as they were.
    #[test]
    fn poisons_weights_on_any_failed_write() {
        let torn = |weights: &mut Loaded<usize>| {
            let poisoned = |result: Result<(), Error>| {
                assert!(matches!(
                    result,
                    Err(Error::Device(furiosa_opt_std::Error::Poisoned))
                ));
            };
            poisoned(weights.get().map(drop));
            poisoned(weights.overwrite(|_| Ok(()), count));
        };
        let mut weights = Loaded::new(0);
        let refused = weights.overwrite(|_| Err::<(), _>(Error::Missing(Vec::new())), count);
        assert!(matches!(refused, Err(Error::Missing(_))));
        assert!(weights.get().is_ok());

        let failed = weights.overwrite(|_| Ok(()), |_, ()| Err(Error::Unexpected(Vec::new())));
        assert!(matches!(failed, Err(Error::Unexpected(_))));
        torn(&mut weights);

        let mut weights = Loaded::new(0);
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            weights.overwrite(|_| Ok(()), |_, ()| panic!("controlled writer panic"))
        }));
        assert!(unwound.is_err());
        torn(&mut weights);
    }
}
