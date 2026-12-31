//! The root of every kind of model: its life across the memories, and the weights it takes.

use crate::registry::erased::HostTensors;
use crate::{Error, device, host};
use furiosa_opt_std::prelude::Device;
use std::fmt;
use std::marker::PhantomData;

/// A model root of kind `K` in memory `X`.
pub struct Model<K, X = device::Dram> {
    pub(super) kind: K,
    moves: Moves<K>,
    _memory: PhantomData<X>,
}

/// How what a root of one kind holds moves between memories and takes updates. [`Model`] knows the
/// memory, so it passes a device exactly when the root lies on one.
pub(super) struct Moves<K> {
    /// What `Debug` shows of the root.
    pub(super) spec: fn(&K) -> &dyn fmt::Debug,
    pub(super) to_host: fn(&K, Option<&mut Device>) -> Result<K, Error>,
    pub(super) to_device: fn(&K, &mut Device) -> Result<K, Error>,
    pub(super) replace: fn(&K, Option<&mut Device>, HostTensors<'_>) -> Result<K, Error>,
    pub(super) overwrite: fn(&mut K, &mut Device, HostTensors<'_>) -> Result<(), Error>,
}

impl<K> Clone for Moves<K> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<K> Copy for Moves<K> {}

impl<K, X> Model<K, X> {
    pub(super) fn from_kind(kind: K, moves: Moves<K>) -> Self {
        Self {
            kind,
            moves,
            _memory: PhantomData,
        }
    }

    /// The root that holds `kind` in memory `Y`.
    fn with<Y>(&self, kind: K) -> Model<K, Y> {
        Model::from_kind(kind, self.moves)
    }
}

impl<K> Model<K, host::Storage> {
    /// Stage this model's weights from its checkpoint into host memory, opening no device.
    pub fn to_host(&self) -> Result<Model<K, host::Dram>, Error> {
        Ok(self.with((self.moves.to_host)(&self.kind, None)?))
    }

    /// Load this model's weights from its checkpoint into the memory of `device`; refuses a device
    /// of a topology the model does not run on before a weight is read.
    pub fn to_device(&self, device: &mut Device) -> Result<Model<K, device::Dram>, Error> {
        Ok(self.with((self.moves.to_device)(&self.kind, device)?))
    }
}

impl<K> Model<K, host::Dram> {
    /// Upload this model's host-staged weights into the memory of `device`; refuses a device of a
    /// topology the model does not run on.
    pub fn to_device(&self, device: &mut Device) -> Result<Model<K, device::Dram>, Error> {
        Ok(self.with((self.moves.to_device)(&self.kind, device)?))
    }

    /// Build a new host model from the tensors of `updates`, by their checkpoint names, sharing
    /// every other leaf zero-copy.
    pub fn replace<'a>(&self, updates: impl Into<HostTensors<'a>>) -> Result<Self, Error> {
        Ok(self.with((self.moves.replace)(&self.kind, None, updates.into())?))
    }

    /// Overwrite this host model atomically with the tensors of `updates`.
    pub fn overwrite<'a>(&mut self, updates: impl Into<HostTensors<'a>>) -> Result<(), Error> {
        *self = self.replace(updates)?;
        Ok(())
    }
}

impl<K> Model<K, device::Dram> {
    /// Download this model's weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Model<K, host::Dram>, Error> {
        Ok(self.with((self.moves.to_host)(&self.kind, Some(device))?))
    }

    /// Build a new device model from the tensors of `updates`, by their checkpoint names, aliasing
    /// every other leaf zero-copy.
    pub fn replace<'a>(
        &self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<Self, Error> {
        let kind = (self.moves.replace)(&self.kind, Some(device), updates.into())?;
        Ok(self.with(kind))
    }

    /// Overwrite this device model in place with the tensors of `updates`, refusing weights that
    /// another handle shares: a replaced model, or a component view or metadata of a pipeline.
    pub fn overwrite<'a>(
        &mut self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<(), Error> {
        (self.moves.overwrite)(&mut self.kind, device, updates.into())
    }
}

impl<K, X> fmt::Debug for Model<K, X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Model")
            .field("memory", &self._memory)
            .field("spec", (self.moves.spec)(&self.kind))
            .finish_non_exhaustive()
    }
}
