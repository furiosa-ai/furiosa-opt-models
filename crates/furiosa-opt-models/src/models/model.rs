//! The root of every kind of model: its life across the memories, and the weights it takes.

use crate::registry::erased::HostTensors;
use crate::{Error, device, host};
use furiosa_opt_std::prelude::Device;
use std::fmt;
use std::marker::PhantomData;

/// A model root in memory `X`, whose kind is told by the `State` it holds.
pub struct Model<State, X = device::Dram> {
    pub(super) state: State,
    pub(super) _memory: PhantomData<X>,
}

impl<State, X> Model<State, X> {
    pub(super) fn from_state(state: State) -> Self {
        Self {
            state,
            _memory: PhantomData,
        }
    }
}

impl<State: Lifecycle, X> Model<State, X> {
    /// Capabilities, topology and compiled limits of this model.
    pub fn spec(&self) -> &State::Spec {
        self.state.spec()
    }
}

impl<State: Lifecycle> Model<State, host::Storage> {
    /// Stage this model's weights from its checkpoint into host memory, opening no device.
    pub fn to_host(&self) -> Result<Model<State, host::Dram>, Error> {
        self.state.to_host(None).map(Model::from_state)
    }

    /// Load this model's weights from its checkpoint into the memory of `device`; refuses a device
    /// of a topology the model does not run on before a weight is read.
    pub fn to_device(&self, device: &mut Device) -> Result<Model<State, device::Dram>, Error> {
        self.state.to_device(device).map(Model::from_state)
    }
}

impl<State: Lifecycle> Model<State, host::Dram> {
    /// Upload this model's host-staged weights into the memory of `device`; refuses a device of a
    /// topology the model does not run on.
    pub fn to_device(&self, device: &mut Device) -> Result<Model<State, device::Dram>, Error> {
        self.state.to_device(device).map(Model::from_state)
    }

    /// Build a new host model from the tensors of `updates`, by their checkpoint names, sharing
    /// every other leaf zero-copy.
    pub fn replace<'a>(&self, updates: impl Into<HostTensors<'a>>) -> Result<Self, Error> {
        (self.state.replace(None, updates.into())).map(Self::from_state)
    }

    /// Overwrite this host model atomically with the tensors of `updates`.
    pub fn overwrite<'a>(&mut self, updates: impl Into<HostTensors<'a>>) -> Result<(), Error> {
        *self = self.replace(updates)?;
        Ok(())
    }
}

impl<State: Lifecycle> Model<State, device::Dram> {
    /// Download this model's weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Model<State, host::Dram>, Error> {
        self.state.to_host(Some(device)).map(Model::from_state)
    }

    /// Build a new device model from the tensors of `updates`, by their checkpoint names, aliasing
    /// every other leaf zero-copy.
    pub fn replace<'a>(
        &self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<Self, Error> {
        (self.state.replace(Some(device), updates.into())).map(Self::from_state)
    }

    /// Overwrite this device model in place with the tensors of `updates`, refusing weights that
    /// another handle shares: a replaced model, or a component view or metadata of a pipeline.
    pub fn overwrite<'a>(
        &mut self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<(), Error> {
        self.state.overwrite(device, updates.into())
    }
}

impl<State: Lifecycle, X> fmt::Debug for Model<State, X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Model")
            .field("memory", &self._memory)
            .field("spec", self.spec())
            .finish_non_exhaustive()
    }
}

/// What a root of one kind holds in every memory, and how it moves between them and takes updates.
///
/// [`Model`] knows the memory, so it passes a device exactly when the root lies on one.
pub trait Lifecycle: Sized {
    type Spec: fmt::Debug;

    fn spec(&self) -> &Self::Spec;

    fn to_host(&self, device: Option<&mut Device>) -> Result<Self, Error>;

    fn to_device(&self, device: &mut Device) -> Result<Self, Error>;

    fn replace(&self, device: Option<&mut Device>, updates: HostTensors<'_>)
    -> Result<Self, Error>;

    fn overwrite(&mut self, device: &mut Device, updates: HostTensors<'_>) -> Result<(), Error>;
}
