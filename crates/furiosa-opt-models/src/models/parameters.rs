//! The parameters of a root in whichever memory they are in.
//!
//! - A [`Tree`] is what a device holds of a model, and says how it moves to and from the other
//!   memories; every weight tree is one, as is the partly streamed H3 pipeline.
//! - An [`Update`] is a `Tree` that takes new values of some of its leaves.
//! - [`Parameters`] refuse a write to weights that another root aliases or that a failed write may
//!   have torn.

use crate::Error;
use crate::checkpoint::{
    self, Checkpoint, Delta, Host, Load, Quantization, Storage, Transfer, transfer,
};
use crate::registry::erased::HostTensors;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::Device;
use std::sync::Arc;

/// The refusal of an overwrite of weights that another handle shares.
pub(super) const SHARED: &str =
    "device weights are shared with another handle; use replace instead";

/// The parameters of a model `M` in the memory they are in, and how a checkpoint stores them.
pub(crate) struct Parameters<M: Tree> {
    state: State<M>,
    /// Shared by all parameters that may alias a leaf of these on a device.
    ownership: Arc<()>,
    /// Whether a failed overwrite may have torn the loaded ones.
    poisoned: bool,
    /// The prefix a checkpoint stores them under.
    scope: &'static str,
    /// What a load quantizes the projections of a BF16 checkpoint to.
    quantization: Option<Quantization>,
    read: Read<M>,
}

enum State<M: Tree> {
    /// A checkpoint none of them is read from yet.
    Storage(Arc<Checkpoint>),
    Host(M::Staged),
    Dram(M),
}

/// Reads every parameter of a model from a checkpoint, under a prefix and quantized as asked.
type Read<M> =
    fn(&Checkpoint, &'static str, Option<Quantization>) -> Result<<M as Tree>::Stored, Error>;

impl<M> Parameters<M>
where
    M: Transfer<In<Dram> = M>,
    M::In<Storage>: Load,
{
    /// The parameters `checkpoint` stores under `scope`, none of them read yet.
    pub(crate) fn new(
        checkpoint: Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Self {
        Self {
            quantization,
            ..Self::read_by(checkpoint, scope, |checkpoint, scope, quantization| {
                checkpoint::read_quantized(checkpoint.view(), quantization, |source| {
                    checkpoint::load_at(source, scope)
                })
            })
        }
    }
}

impl<M: Tree> Parameters<M> {
    /// The parameters `read` finds under `scope`, for a checkpoint of another form than `new`
    /// reads.
    pub(crate) fn read_by(checkpoint: Checkpoint, scope: &'static str, read: Read<M>) -> Self {
        Self {
            state: State::Storage(checkpoint.into()),
            ownership: Arc::default(),
            poisoned: false,
            scope,
            quantization: None,
            read,
        }
    }

    /// Loaded parameters, for tests that read no checkpoint.
    #[cfg(test)]
    pub(crate) fn placed(tree: M) -> Self {
        Self {
            state: State::Dram(tree),
            ..Self::read_by(Checkpoint::default(), "", |_, _, _| {
                unreachable!("the parameters are loaded")
            })
        }
    }

    /// The loaded parameters, refused once a failed overwrite may have torn them.
    pub(crate) fn loaded(&self) -> Result<&M, Error> {
        match &self.state {
            State::Dram(_) if self.poisoned => Err(Error::Device(furiosa_opt_std::Error::Poisoned)),
            State::Dram(tree) => Ok(tree),
            State::Storage(_) | State::Host(_) => {
                unreachable!("a root on a device holds its parameters there")
            }
        }
    }

    /// The parameters staged in host memory: read from the checkpoint, or downloaded from `device`.
    pub(crate) fn to_host(&self, device: Option<&mut Device>) -> Result<Self, Error> {
        let staged = match (&self.state, device) {
            (State::Storage(checkpoint), None) => M::stage(self.stored(checkpoint)?)?,
            (State::Dram(_), Some(device)) => self.loaded()?.download(device)?,
            _ => unreachable!("Storage stages without a device and Dram downloads with one"),
        };
        Ok(self.with(State::Host(staged)))
    }

    /// The parameters on `device`: read from the checkpoint, or uploaded.
    pub(crate) fn to_device(&self, device: &mut Device) -> Result<Self, Error> {
        let tree = match &self.state {
            State::Storage(checkpoint) => M::load(self.stored(checkpoint)?, device)?,
            State::Host(staged) => M::upload(staged, device)?,
            State::Dram(_) => unreachable!("the parameters are on a device already"),
        };
        Ok(self.with(State::Dram(tree)))
    }

    fn stored(&self, checkpoint: &Checkpoint) -> Result<M::Stored, Error> {
        (self.read)(checkpoint, self.scope, self.quantization)
    }

    /// These parameters held as `state`, which aliases no leaf of theirs on a device.
    fn with(&self, state: State<M>) -> Self {
        Self {
            state,
            ownership: Arc::default(),
            poisoned: false,
            scope: self.scope,
            quantization: self.quantization,
            read: self.read,
        }
    }
}

impl<M: Update> Parameters<M> {
    /// New parameters that hold the leaves of `updates` and share every other leaf.
    pub(crate) fn replace(
        &self,
        device: Option<&mut Device>,
        updates: HostTensors<'_>,
    ) -> Result<Self, Error> {
        match (&self.state, device) {
            (State::Host(staged), None) => {
                let staged = M::restage(staged, updates, self.scope, self.quantization)?;
                Ok(self.with(State::Host(staged)))
            }
            (State::Dram(_), Some(device)) => {
                let tree = self.loaded()?;
                let delta = tree.delta(updates, self.scope, self.quantization)?;
                Ok(Self {
                    ownership: Arc::clone(&self.ownership),
                    ..self.with(State::Dram(tree.replace(&delta, device)?))
                })
            }
            _ => unreachable!("Host updates without a device and Dram with one"),
        }
    }

    /// Writes the leaves of `updates` into the loaded parameters in place, refused before a read of
    /// them while other parameters may alias these.
    ///
    /// These stay poisoned unless every write succeeds, so an error or an unwind leaves none to
    /// serve torn.
    pub(crate) fn overwrite(
        &mut self,
        device: &mut Device,
        updates: HostTensors<'_>,
    ) -> Result<(), Error> {
        let tree = self.loaded()?;
        if Arc::strong_count(&self.ownership) > 1 {
            return Err(Error::InvalidInput(SHARED.into()));
        }
        let delta = tree.delta(updates, self.scope, self.quantization)?;
        let State::Dram(tree) = &mut self.state else {
            unreachable!("loaded parameters are on a device")
        };
        self.poisoned = true;
        tree.overwrite(&delta, device)?;
        self.poisoned = false;
        Ok(())
    }
}

/// What a device holds of a model, and how it moves to and from the other memories.
pub(crate) trait Tree: Sized {
    /// What a read of a checkpoint gives.
    type Stored;
    /// What host memory holds.
    type Staged;

    fn stage(stored: Self::Stored) -> Result<Self::Staged, Error>;

    fn load(stored: Self::Stored, device: &mut Device) -> Result<Self, Error>;

    fn upload(staged: &Self::Staged, device: &mut Device) -> Result<Self, Error>;

    fn download(&self, device: &mut Device) -> Result<Self::Staged, Error>;
}

/// A [`Tree`] that takes the tensors of a part of its checkpoint as new values.
pub(crate) trait Update: Tree {
    /// The new values, checked against the tree and not written yet.
    type Delta;

    /// A staged tree that holds `updates` and shares every other leaf of `staged`.
    fn restage(
        staged: &Self::Staged,
        updates: HostTensors<'_>,
        scope: &str,
        quantization: Option<Quantization>,
    ) -> Result<Self::Staged, Error>;

    fn delta(
        &self,
        updates: HostTensors<'_>,
        scope: &str,
        quantization: Option<Quantization>,
    ) -> Result<Self::Delta, Error>;

    /// A tree that holds `delta` and aliases every other leaf of this one.
    fn replace(&self, delta: &Self::Delta, device: &mut Device) -> Result<Self, Error>;

    fn overwrite(&mut self, delta: &Self::Delta, device: &mut Device) -> Result<(), Error>;
}

impl<M: Transfer<In<Dram> = M>> Tree for M {
    type Stored = M::In<Storage>;
    type Staged = M::In<Host>;

    fn stage(stored: M::In<Storage>) -> Result<M::In<Host>, Error> {
        transfer::stage::<M>(&stored)
    }

    fn load(stored: M::In<Storage>, device: &mut Device) -> Result<Self, Error> {
        transfer::load::<M>(&stored, device)
    }

    fn upload(staged: &M::In<Host>, device: &mut Device) -> Result<Self, Error> {
        transfer::upload::<M>(staged, device)
    }

    fn download(&self, device: &mut Device) -> Result<M::In<Host>, Error> {
        transfer::download::<M>(self, device)
    }
}

impl<M> Update for M
where
    M: Transfer<In<Dram> = M>,
    M::In<Delta>: Load,
{
    type Delta = M::In<Delta>;

    fn restage(
        staged: &M::In<Host>,
        updates: HostTensors<'_>,
        scope: &str,
        quantization: Option<Quantization>,
    ) -> Result<M::In<Host>, Error> {
        transfer::replace_host::<M>(staged, &delta(updates, scope, quantization)?)
    }

    fn delta(
        &self,
        updates: HostTensors<'_>,
        scope: &str,
        quantization: Option<Quantization>,
    ) -> Result<M::In<Delta>, Error> {
        delta(updates, scope, quantization)
    }

    fn replace(&self, delta: &M::In<Delta>, device: &mut Device) -> Result<Self, Error> {
        transfer::replace::<M>(self, delta, device)
    }

    fn overwrite(&mut self, delta: &M::In<Delta>, device: &mut Device) -> Result<(), Error> {
        transfer::overwrite::<M>(self, delta, device)
    }
}

/// The part of a tree that `updates` hold under `scope`, quantized as its load was.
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
