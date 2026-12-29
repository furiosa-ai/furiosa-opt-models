//! Serve loaded trees: decoders, media encoders and pipelines, each launching its modules through
//! one compiled entry.
//!
//! - `launch(forward, (device, &module, args))` runs any module on the chips and processing
//!   elements its `Module::TOPOLOGY` declares.
//! - A call returns once the runtime accepted its launch. A refusal at submission is the call's
//!   error; a failure after that surfaces where a result is read, which waits for the launch.
//! - Nothing loads an entry before a call, so loading a tree compiles and binds none; a binary that
//!   opens roots through the registry contains the kernels of every listed model.
//! - [`Parameters`] are a root's, wherever they lie; they move between memories and refuse writes
//!   to shared or torn ones. [`Options`] is what every root takes when it opens.
//! - [`Metadata`] is what a call reads beside its input: a root packs it on the host without the
//!   device, so a framework prepares a call while the one before it runs.

pub mod decoder;
pub mod diffusion;
pub mod encoder;
mod metadata;

pub(crate) use metadata::viewed;
pub use metadata::{Metadata, Place};

use crate::Error;
use crate::checkpoint::{
    self, Checkpoint, Delta, Host, Load, Quantization, Storage, Transfer, transfer,
};
use crate::registry::erased::HostTensors;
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

impl AsRef<Self> for Options {
    fn as_ref(&self) -> &Self {
        self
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

/// Reads every parameter of a model from a checkpoint, under a prefix and quantized as asked.
type Read<M> = fn(
    &Checkpoint,
    &'static str,
    Option<Quantization>,
) -> Result<<M as Transfer>::In<Storage>, Error>;

/// The parameters of a model `M` in the memory they are in, and how a checkpoint stores them.
pub(crate) struct Parameters<M: Transfer> {
    state: State<M>,
    /// The prefix a checkpoint stores them under.
    scope: &'static str,
    /// What a load quantizes the projections of a BF16 checkpoint to.
    quantization: Option<Quantization>,
    read: Read<M>,
}

enum State<M: Transfer> {
    /// A checkpoint none of them is read from yet.
    Storage(Arc<Checkpoint>),
    Host(M::In<Host>),
    Dram(Loaded<M>),
}

impl<M: Transfer> Parameters<M> {
    /// The parameters `checkpoint` stores under `scope`, none of them read yet.
    pub(crate) fn new(
        checkpoint: Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Self
    where
        M::In<Storage>: Load,
    {
        Self {
            state: State::Storage(checkpoint.into()),
            scope,
            quantization,
            read: |checkpoint, scope, quantization| {
                checkpoint::read_quantized(checkpoint.view(), quantization, |source| {
                    checkpoint::load_at(source, scope)
                })
            },
        }
    }

    /// The parameters `read` finds under `scope`, for a checkpoint of another form than `new`
    /// reads.
    pub(crate) fn read_by(checkpoint: Checkpoint, scope: &'static str, read: Read<M>) -> Self {
        Self {
            state: State::Storage(checkpoint.into()),
            scope,
            quantization: None,
            read,
        }
    }

    /// Loaded parameters, for tests that read no checkpoint.
    #[cfg(test)]
    pub(crate) fn placed(tree: M) -> Self {
        Self {
            state: State::Dram(Loaded::new(tree)),
            scope: "",
            quantization: None,
            read: |_, _, _| unreachable!("the parameters are loaded"),
        }
    }

    fn with(&self, state: State<M>) -> Self {
        Self {
            state,
            scope: self.scope,
            quantization: self.quantization,
            read: self.read,
        }
    }
}

impl<M: Transfer<In<Dram> = M>> Parameters<M> {
    /// The loaded parameters, refused once a failed overwrite may have torn them.
    pub(crate) fn loaded(&self) -> Result<&M, Error> {
        match &self.state {
            State::Dram(loaded) => loaded.get(),
            State::Storage(_) | State::Host(_) => {
                unreachable!("a root on a device holds its parameters there")
            }
        }
    }

    /// The parameters staged in host memory: read from the checkpoint, or downloaded from `device`.
    pub(crate) fn to_host(&self, device: Option<&mut Device>) -> Result<Self, Error> {
        let staged = match (&self.state, device) {
            (State::Storage(checkpoint), None) => {
                let stored = (self.read)(checkpoint, self.scope, self.quantization)?;
                transfer::stage::<M>(&stored)?
            }
            (State::Dram(loaded), Some(device)) => transfer::download::<M>(loaded.get()?, device)?,
            _ => unreachable!("Storage stages without a device and Dram downloads with one"),
        };
        Ok(self.with(State::Host(staged)))
    }

    /// The parameters on `device`: read from the checkpoint, or uploaded.
    pub(crate) fn to_device(&self, device: &mut Device) -> Result<Self, Error> {
        let tree = match &self.state {
            State::Storage(checkpoint) => {
                let stored = (self.read)(checkpoint, self.scope, self.quantization)?;
                transfer::load::<M>(&stored, device)?
            }
            State::Host(staged) => transfer::upload::<M>(staged, device)?,
            State::Dram(_) => unreachable!("the parameters are on a device already"),
        };
        Ok(self.with(State::Dram(Loaded::new(tree))))
    }

    /// New parameters that hold the leaves of `updates` and share every other leaf.
    pub(crate) fn replace(
        &self,
        device: Option<&mut Device>,
        updates: HostTensors<'_>,
    ) -> Result<Self, Error>
    where
        M::In<Delta>: Load,
    {
        let read = || delta::<M::In<Delta>>(updates, self.scope, self.quantization);
        Ok(self.with(match (&self.state, device) {
            (State::Host(staged), None) => {
                State::Host(transfer::replace_host::<M>(staged, &read()?)?)
            }
            (State::Dram(loaded), Some(device)) => {
                State::Dram(loaded.replace(|tree| transfer::replace::<M>(tree, &read()?, device))?)
            }
            _ => unreachable!("Host updates without a device and Dram with one"),
        }))
    }

    /// Writes the leaves of `updates` in place, all of them or, in host memory, none; loaded
    /// parameters as [`Loaded::overwrite`] does.
    pub(crate) fn overwrite(
        &mut self,
        device: Option<&mut Device>,
        updates: HostTensors<'_>,
    ) -> Result<(), Error>
    where
        M::In<Delta>: Load,
    {
        let (scope, quantization) = (self.scope, self.quantization);
        match (&mut self.state, device) {
            (State::Host(staged), None) => {
                let update = delta::<M::In<Delta>>(updates, scope, quantization)?;
                *staged = transfer::replace_host::<M>(staged, &update)?;
                Ok(())
            }
            (State::Dram(loaded), Some(device)) => loaded.overwrite(
                |_| delta::<M::In<Delta>>(updates, scope, quantization),
                |tree, update| transfer::overwrite::<M>(tree, update, device),
            ),
            _ => unreachable!("Host updates without a device and Dram with one"),
        }
    }
}

/// The part of a model that `updates` hold under `scope`, quantized as its load was.
fn delta<T: Load>(
    updates: HostTensors<'_>,
    scope: &str,
    quantization: Option<Quantization>,
) -> Result<T, Error> {
    updates.read(|source| {
        checkpoint::read_quantized(source, quantization, |source| {
            checkpoint::load_delta_at(source, scope)
        })
    })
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
