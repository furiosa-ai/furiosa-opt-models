//! The root of every kind of model: its life across the memories, and the parameters it takes.

use super::parameters::{HostTensors, Parameters, SHARED};
use crate::{Error, Memory, device, host};
use furiosa_opt_std::prelude::Device;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

/// A model root of kind `K` in memory `X`.
pub struct Model<K, X: Memory = device::Dram> {
    pub(super) kind: K,
    pub(super) parameters: Arc<Parameters<X>>,
    /// The kind once an update replaced parameters that it describes; refuses the update otherwise.
    updated: Option<fn(&K, HostTensors<'_>) -> Result<K, Error>>,
}

impl<K, X: Memory> Model<K, X> {
    pub(super) fn from_kind(
        kind: K,
        parameters: Parameters<X>,
        updated: Option<fn(&K, HostTensors<'_>) -> Result<K, Error>>,
    ) -> Self {
        Self {
            kind,
            parameters: Arc::new(parameters),
            updated,
        }
    }
}

impl<K: Clone, X: Memory> Model<K, X> {
    /// The root that holds `parameters` in memory `Y`.
    fn with<Y: Memory>(&self, parameters: Parameters<Y>) -> Model<K, Y> {
        Model::from_kind(self.kind.clone(), parameters, self.updated)
    }

    /// The kind of this root once it takes `updates`.
    fn updated(&self, updates: HostTensors<'_>) -> Result<K, Error> {
        match self.updated {
            Some(updated) => updated(&self.kind, updates),
            None => Ok(self.kind.clone()),
        }
    }
}

impl<K: Clone> Model<K, host::Storage> {
    /// Stage this model's parameters from its checkpoint into host memory, opening no device.
    pub fn to_host(&self) -> Result<Model<K, host::Dram>, Error> {
        Ok(self.with(self.parameters.to_host()?))
    }

    /// Load this model's parameters from its checkpoint into the memory of `device`; refuses a
    /// device of a topology the model does not run on before a parameter is read.
    pub fn to_device(&self, device: &mut Device) -> Result<Model<K, device::Dram>, Error> {
        Ok(self.with(self.parameters.to_device(device)?))
    }
}

impl<K: Clone> Model<K, host::Dram> {
    /// Upload this model's host-staged parameters into the memory of `device`; refuses a device of
    /// a topology the model does not run on.
    pub fn to_device(&self, device: &mut Device) -> Result<Model<K, device::Dram>, Error> {
        Ok(self.with(self.parameters.to_device(device)?))
    }

    /// Build a new host model from the tensors of `updates`, by their checkpoint names, sharing
    /// every other leaf zero-copy.
    pub fn replace<'a>(&self, updates: impl Into<HostTensors<'a>>) -> Result<Self, Error> {
        let updates = updates.into();
        let kind = self.updated(updates)?;
        let parameters = self.parameters.replace(updates)?;
        Ok(Self::from_kind(kind, parameters, self.updated))
    }

    /// Overwrite this host model atomically with the tensors of `updates`.
    pub fn overwrite<'a>(&mut self, updates: impl Into<HostTensors<'a>>) -> Result<(), Error> {
        *self = self.replace(updates)?;
        Ok(())
    }
}

impl<K: Clone> Model<K, device::Dram> {
    /// Download this model's parameters into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Model<K, host::Dram>, Error> {
        Ok(self.with(self.parameters.to_host(device)?))
    }

    /// Build a new device model from the tensors of `updates`, by their checkpoint names, aliasing
    /// every other leaf zero-copy.
    pub fn replace<'a>(
        &self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<Self, Error> {
        let updates = updates.into();
        let kind = self.updated(updates)?;
        let parameters = self.parameters.replace(device, updates)?;
        Ok(Self::from_kind(kind, parameters, self.updated))
    }

    /// Overwrite this device model in place with the tensors of `updates`, refusing parameters that
    /// another handle shares: a replaced model, or a component view or metadata of a pipeline.
    pub fn overwrite<'a>(
        &mut self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<(), Error> {
        let updates = updates.into();
        let kind = self.updated(updates)?;
        let Some(parameters) = Arc::get_mut(&mut self.parameters) else {
            return Err(Error::invalid(SHARED));
        };
        parameters.overwrite(device, updates)?;
        self.kind = kind;
        Ok(())
    }
}

impl<K: fmt::Debug, X: Memory> fmt::Debug for Model<K, X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Model")
            .field("memory", &PhantomData::<X>)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}
