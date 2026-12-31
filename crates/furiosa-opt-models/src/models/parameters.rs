//! The weights of a root, wherever they lie, and when they take an update.

use super::updates::HostTensors;
use crate::checkpoint::{Checkpoint, Load, Loader, Quantization, Transfer, View, tree};
use crate::{Error, host};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::Device;
use std::sync::Arc;

pub(super) const SHARED: &str =
    "device weights are shared with another handle; use replace instead";

/// Weights on a device, and how they come there from a checkpoint and back into host memory.
pub(crate) trait Weights: Sized {
    /// What a checkpoint is read by, the same for all of it and for an update.
    type Opening: Clone + Send + Sync;
    /// The same weights in host memory, laid out for the device.
    type Staged: Send + Sync + 'static;

    fn stage(checkpoint: &Checkpoint, opening: &Self::Opening) -> Result<Self::Staged, Error>;

    fn load(
        checkpoint: &Checkpoint,
        opening: &Self::Opening,
        device: &mut Device,
    ) -> Result<Self, Error>;

    fn upload(
        staged: &Self::Staged,
        opening: &Self::Opening,
        device: &mut Device,
    ) -> Result<Self, Error>;

    fn download(&self, device: &mut Device) -> Result<Self::Staged, Error>;
}

/// Weights that take new values of some of their leaves.
pub(crate) trait Update: Weights {
    type Delta;

    /// The leaves of `updates`, refused before any weight changes unless each is one of these.
    fn delta(updates: View<'_>, opening: &Self::Opening) -> Result<Self::Delta, Error>;

    /// Staged weights that share every leaf `delta` lacks with `staged`.
    fn restage(staged: &Self::Staged, delta: &Self::Delta) -> Result<Self::Staged, Error>;

    /// Weights that alias every leaf `delta` lacks.
    fn replace(&self, delta: &Self::Delta, device: &mut Device) -> Result<Self, Error>;

    /// Writes `delta` in place; a failure may leave only some of it written.
    fn overwrite(&mut self, delta: &Self::Delta, device: &mut Device) -> Result<(), Error>;
}

/// What the load of a tree reads: the weights under `prefix`, quantized as asked.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scoped {
    prefix: &'static str,
    quantization: Option<Quantization>,
}

impl Scoped {
    pub(crate) fn new(prefix: &'static str, quantization: Option<Quantization>) -> Self {
        Self {
            prefix,
            quantization,
        }
    }
}

impl<M> Weights for M
where
    M: Transfer<In<Dram> = M>,
    M::In<host::Storage>: Load,
    M::In<host::Dram>: Send + Sync + 'static,
{
    type Opening = Scoped;
    type Staged = M::In<host::Dram>;

    fn stage(checkpoint: &Checkpoint, opening: &Scoped) -> Result<Self::Staged, Error> {
        tree::stage::<M>(&stored::<M>(checkpoint, opening)?)
    }

    fn load(checkpoint: &Checkpoint, opening: &Scoped, device: &mut Device) -> Result<Self, Error> {
        tree::load::<M>(&stored::<M>(checkpoint, opening)?, device)
    }

    fn upload(staged: &Self::Staged, _: &Scoped, device: &mut Device) -> Result<Self, Error> {
        tree::upload::<M>(staged, device)
    }

    fn download(&self, device: &mut Device) -> Result<Self::Staged, Error> {
        tree::download::<M>(self, device)
    }
}

/// The tree `checkpoint` stores for `opening`.
fn stored<M: Transfer<In<host::Storage>: Load>>(
    checkpoint: &Checkpoint,
    opening: &Scoped,
) -> Result<M::In<host::Storage>, Error> {
    let source = checkpoint.view().quantized(opening.quantization)?;
    Loader::new(source).load_at(opening.prefix)
}

impl<M> Update for M
where
    M: Weights<Opening = Scoped, Staged = <M as Transfer>::In<host::Dram>> + Transfer<In<Dram> = M>,
    M::In<host::Storage>: Load,
{
    type Delta = M::In<host::Storage>;

    fn delta(updates: View<'_>, opening: &Scoped) -> Result<Self::Delta, Error> {
        Loader::delta(updates.quantized(opening.quantization)?).load_at(opening.prefix)
    }

    fn restage(staged: &Self::Staged, delta: &Self::Delta) -> Result<Self::Staged, Error> {
        tree::replace_host::<M>(staged, delta)
    }

    fn replace(&self, delta: &Self::Delta, device: &mut Device) -> Result<Self, Error> {
        tree::replace::<M>(self, delta, device)
    }

    fn overwrite(&mut self, delta: &Self::Delta, device: &mut Device) -> Result<(), Error> {
        tree::overwrite::<M>(self, delta, device)
    }
}

/// The weights `W` of a root in the memory they lie in.
pub(crate) struct Parameters<W: Weights> {
    residency: Residency<W>,
    opening: W::Opening,
    /// Held by every handle whose device weights alias these.
    ownership: Arc<()>,
    /// Whether a failed write may have torn the device weights.
    poisoned: bool,
}

enum Residency<W: Weights> {
    Storage(Arc<Checkpoint>),
    Host(W::Staged),
    Dram(W),
}

impl<W: Weights> Parameters<W> {
    /// The weights `checkpoint` stores, none of them read yet.
    pub(crate) fn new(checkpoint: Checkpoint, opening: W::Opening) -> Self {
        Self::hold(Residency::Storage(checkpoint.into()), opening)
    }

    #[cfg(test)]
    pub(crate) fn placed(weights: W, opening: W::Opening) -> Self {
        Self::hold(Residency::Dram(weights), opening)
    }

    fn hold(residency: Residency<W>, opening: W::Opening) -> Self {
        Self {
            residency,
            opening,
            ownership: Arc::default(),
            poisoned: false,
        }
    }

    pub(crate) fn loaded(&self) -> Result<&W, Error> {
        match &self.residency {
            Residency::Dram(_) if self.poisoned => {
                Err(Error::Device(furiosa_opt_std::Error::Poisoned))
            }
            Residency::Dram(weights) => Ok(weights),
            Residency::Storage(_) | Residency::Host(_) => {
                unreachable!("a root on a device holds its parameters there")
            }
        }
    }

    pub(crate) fn to_host(&self, device: Option<&mut Device>) -> Result<Self, Error> {
        let staged = match (&self.residency, device) {
            (Residency::Storage(checkpoint), None) => W::stage(checkpoint, &self.opening)?,
            (Residency::Dram(_), Some(device)) => self.loaded()?.download(device)?,
            _ => unreachable!("only a download needs a device"),
        };
        Ok(self.with(Residency::Host(staged)))
    }

    pub(crate) fn to_device(&self, device: &mut Device) -> Result<Self, Error> {
        let weights = match &self.residency {
            Residency::Storage(checkpoint) => W::load(checkpoint, &self.opening, device)?,
            Residency::Host(staged) => W::upload(staged, &self.opening, device)?,
            Residency::Dram(_) => unreachable!("the parameters are on a device already"),
        };
        Ok(self.with(Residency::Dram(weights)))
    }

    fn with(&self, residency: Residency<W>) -> Self {
        Self::hold(residency, self.opening.clone())
    }
}

impl<W: Update> Parameters<W> {
    pub(crate) fn replace(
        &self,
        device: Option<&mut Device>,
        updates: HostTensors<'_>,
    ) -> Result<Self, Error> {
        match (&self.residency, device) {
            (Residency::Host(staged), None) => {
                let staged = W::restage(staged, &self.delta(updates)?)?;
                Ok(self.with(Residency::Host(staged)))
            }
            (Residency::Dram(_), Some(device)) => {
                let weights = self.loaded()?.replace(&self.delta(updates)?, device)?;
                Ok(Self {
                    ownership: Arc::clone(&self.ownership),
                    ..self.with(Residency::Dram(weights))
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
            return Err(Error::invalid(SHARED));
        }
        let delta = self.delta(updates)?;
        let Residency::Dram(weights) = &mut self.residency else {
            unreachable!("loaded parameters are on a device")
        };
        // A rejected delta leaves weights intact, but a failed write or unwind can tear them.
        self.poisoned = true;
        weights.overwrite(&delta, device)?;
        self.poisoned = false;
        Ok(())
    }

    fn delta(&self, updates: HostTensors<'_>) -> Result<W::Delta, Error> {
        updates.read(|source| W::delta(source, &self.opening))
    }
}
