use crate::Error;
use crate::checkpoint::{
    self, Checkpoint, Delta, Host, Load, Quantization, Storage, Transfer, transfer,
};
use crate::registry::erased::HostTensors;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::Device;
use std::sync::Arc;

pub(super) const SHARED: &str =
    "device weights are shared with another handle; use replace instead";

pub(crate) struct Parameters<M: Transfer> {
    weights: Weights<M>,
    ownership: Arc<()>,
    poisoned: bool,
    scope: &'static str,
    quantization: Option<Quantization>,
    read: Read<M>,
}

enum Weights<M: Transfer> {
    Storage(Arc<Checkpoint>),
    Host(M::In<Host>),
    Dram(M),
}

type Read<M> = fn(
    &Checkpoint,
    &'static str,
    Option<Quantization>,
) -> Result<<M as Transfer>::In<Storage>, Error>;

impl<M: Transfer<In<Dram> = M>> Parameters<M> {
    pub(crate) fn new(
        checkpoint: Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Self
    where
        M::In<Storage>: Load,
    {
        Self {
            quantization,
            ..Self::read_by(checkpoint, scope, |checkpoint, scope, quantization| {
                checkpoint::read_quantized(checkpoint.view(), quantization, |source| {
                    checkpoint::load_at(source, scope)
                })
            })
        }
    }

    pub(crate) fn read_by(checkpoint: Checkpoint, scope: &'static str, read: Read<M>) -> Self {
        Self {
            weights: Weights::Storage(checkpoint.into()),
            ownership: Arc::default(),
            poisoned: false,
            scope,
            quantization: None,
            read,
        }
    }

    #[cfg(test)]
    pub(crate) fn placed(tree: M) -> Self {
        Self {
            weights: Weights::Dram(tree),
            ..Self::read_by(Checkpoint::default(), "", |_, _, _| {
                unreachable!("the parameters are loaded")
            })
        }
    }

    pub(crate) fn loaded(&self) -> Result<&M, Error> {
        match &self.weights {
            Weights::Dram(_) if self.poisoned => {
                Err(Error::Device(furiosa_opt_std::Error::Poisoned))
            }
            Weights::Dram(tree) => Ok(tree),
            Weights::Storage(_) | Weights::Host(_) => {
                unreachable!("a root on a device holds its parameters there")
            }
        }
    }

    pub(crate) fn to_host(&self, device: Option<&mut Device>) -> Result<Self, Error> {
        let host = match (&self.weights, device) {
            (Weights::Storage(checkpoint), None) => {
                transfer::stage::<M>(&self.stored(checkpoint)?)?
            }
            (Weights::Dram(_), Some(device)) => transfer::download::<M>(self.loaded()?, device)?,
            _ => unreachable!("only a download needs a device"),
        };
        Ok(self.with(Weights::Host(host)))
    }

    pub(crate) fn to_device(&self, device: &mut Device) -> Result<Self, Error> {
        let tree = match &self.weights {
            Weights::Storage(checkpoint) => transfer::load::<M>(&self.stored(checkpoint)?, device)?,
            Weights::Host(host) => transfer::upload::<M>(host, device)?,
            Weights::Dram(_) => unreachable!("the parameters are on a device already"),
        };
        Ok(self.with(Weights::Dram(tree)))
    }

    fn stored(&self, checkpoint: &Checkpoint) -> Result<M::In<Storage>, Error> {
        (self.read)(checkpoint, self.scope, self.quantization)
    }

    fn with(&self, weights: Weights<M>) -> Self {
        Self {
            weights,
            ownership: Arc::default(),
            poisoned: false,
            scope: self.scope,
            quantization: self.quantization,
            read: self.read,
        }
    }
}

impl<M> Parameters<M>
where
    M: Transfer<In<Dram> = M>,
    M::In<Delta>: Load,
{
    pub(crate) fn replace(
        &self,
        device: Option<&mut Device>,
        updates: HostTensors<'_>,
    ) -> Result<Self, Error> {
        match (&self.weights, device) {
            (Weights::Host(host), None) => {
                let host = transfer::replace_host::<M>(host, &self.delta(updates)?)?;
                Ok(self.with(Weights::Host(host)))
            }
            (Weights::Dram(_), Some(device)) => {
                let tree = transfer::replace::<M>(self.loaded()?, &self.delta(updates)?, device)?;
                Ok(Self {
                    ownership: Arc::clone(&self.ownership),
                    ..self.with(Weights::Dram(tree))
                })
            }
            _ => unreachable!("only a device update needs a device"),
        }
    }

    pub(crate) fn overwrite(
        &mut self,
        device: &mut Device,
        updates: HostTensors<'_>,
    ) -> Result<(), Error> {
        self.loaded()?;
        if Arc::strong_count(&self.ownership) > 1 {
            return Err(Error::InvalidInput(SHARED.into()));
        }
        let delta = self.delta(updates)?;
        let Weights::Dram(tree) = &mut self.weights else {
            unreachable!("loaded parameters are on a device")
        };
        // A rejected delta leaves weights intact, but a failed write or unwind can tear them.
        self.poisoned = true;
        transfer::overwrite::<M>(tree, &delta, device)?;
        self.poisoned = false;
        Ok(())
    }

    fn delta(&self, updates: HostTensors<'_>) -> Result<M::In<Delta>, Error> {
        updates.read(|source| {
            checkpoint::read_quantized(source, self.quantization, |source| {
                checkpoint::load_delta_at(source, self.scope)
            })
        })
    }
}
