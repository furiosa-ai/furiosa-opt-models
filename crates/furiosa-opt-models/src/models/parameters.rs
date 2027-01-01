//! The parameters of a root in the memory they lie in, their type erased, and when they take an
//! update.

use crate::checkpoint::{Checkpoint, Load, Loader, Quantization, Transfer, transfer};
use crate::{Error, Memory, Tensor, device, host};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::Device;
use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

pub(super) const SHARED: &str =
    "device parameters are shared with another handle; use replace instead";

/// The parameters of one model in the type that its [`Ops`] name.
pub(crate) type Erased = Box<dyn Any + Send + Sync>;

/// `value` as the type its [`Ops`] erased.
pub(crate) fn typed<T: 'static>(value: &dyn Any) -> &T {
    (value.downcast_ref()).unwrap_or_else(|| unreachable!("a model's parameters keep their type"))
}

/// What the launches of a model share, placed on a device beside its parameters: values that each
/// reads alike, or the memory that they take in turn.
pub(crate) trait Constants: Sized + Send + Sync + 'static {
    fn place(device: &mut Device) -> Result<Self, Error>;
}

impl Constants for () {
    fn place(_: &mut Device) -> Result<Self, Error> {
        Ok(())
    }
}

/// How the parameters of one model move between memories. Each takes what the checkpoint is read by
/// last but for the device, and names the parameters in host memory and on a device by types of its
/// own.
#[derive(Debug)]
pub(crate) struct Ops {
    pub(crate) stage: fn(&Checkpoint, &dyn Any) -> Result<Erased, Error>,
    pub(crate) load: fn(&Checkpoint, &dyn Any, &mut Device) -> Result<Erased, Error>,
    pub(crate) upload: fn(&dyn Any, &dyn Any, &mut Device) -> Result<Erased, Error>,
    pub(crate) download: fn(&dyn Any, &mut Device) -> Result<Erased, Error>,
    /// How the parameters take new values of some of their leaves; none for parameters that take no
    /// update.
    pub(crate) update: Option<(
        // The leaves of an update, refused before any parameter changes unless each is the model's.
        fn(&Checkpoint, &dyn Any) -> Result<Box<dyn Any>, Error>,
        // Host parameters that share every leaf the update lacks.
        fn(&dyn Any, &dyn Any) -> Result<Erased, Error>,
        // Device parameters that alias every leaf the update lacks.
        fn(&dyn Any, &dyn Any, &mut Device) -> Result<Erased, Error>,
        // Writes the leaves in place; a failure may leave only some of them written.
        fn(&mut dyn Any, &dyn Any, &mut Device) -> Result<(), Error>,
    )>,
}

/// What a tree is read by: the prefix it is stored under and how its load quantizes it.
type Opening = (&'static str, Option<Quantization>);

impl Ops {
    /// Those of the tree `M`, which lies on a device as `(M, Arc<C>)`.
    pub(crate) const fn tree<M, C: Constants>() -> Self
    where
        M: Transfer<In<Dram> = M> + Send + Sync + 'static,
        M::In<host::Storage>: Load + 'static,
        M::In<host::Dram>: Send + Sync + 'static,
    {
        fn stored<T: Load>(checkpoint: &Checkpoint, opening: &dyn Any) -> Result<T, Error> {
            let &(prefix, quantization) = typed::<Opening>(opening);
            (Loader::new(checkpoint).quantizing(quantization)?).load_at(prefix)
        }
        Self {
            stage: |checkpoint, opening| {
                let staged = transfer::stage::<M>(&stored(checkpoint, opening)?)?;
                Ok(Box::new(staged))
            },
            load: |checkpoint, opening, device| {
                let constants = C::place(device)?;
                let loaded = transfer::load::<M>(&stored(checkpoint, opening)?, device)?;
                Ok(Box::new((loaded, Arc::new(constants))))
            },
            upload: |staged, _, device| {
                let constants = C::place(device)?;
                let loaded = transfer::upload::<M>(typed(staged), device)?;
                Ok(Box::new((loaded, Arc::new(constants))))
            },
            download: |parameters, device| {
                let (loaded, _) = typed::<(M, Arc<C>)>(parameters);
                Ok(Box::new(transfer::download::<M>(loaded, device)?))
            },
            update: Some((
                |updates, opening| {
                    let &(prefix, quantization) = typed::<Opening>(opening);
                    let delta: M::In<host::Storage> =
                        (Loader::delta(updates).quantizing(quantization)?).load_at(prefix)?;
                    Ok(Box::new(delta))
                },
                |staged, delta| {
                    let staged = transfer::restage::<M>(typed(staged), typed(delta))?;
                    Ok(Box::new(staged))
                },
                |parameters, delta, device| {
                    let (loaded, constants) = typed::<(M, Arc<C>)>(parameters);
                    let loaded = transfer::replace::<M>(loaded, typed(delta), device)?;
                    Ok(Box::new((loaded, Arc::clone(constants))))
                },
                |parameters, delta, device| {
                    let Some((loaded, _)) = parameters.downcast_mut::<(M, Arc<C>)>() else {
                        unreachable!("a model's parameters keep their type")
                    };
                    transfer::overwrite::<M>(loaded, typed(delta), device)
                },
            )),
        }
    }
}

/// The parameters of a root in memory `X`.
pub(crate) struct Parameters<X: Memory = device::Dram> {
    held: X::Parameters,
    /// What the checkpoint is read by, the same for all of it and for an update.
    opening: Arc<dyn Any + Send + Sync>,
    ops: &'static Ops,
    /// Held by every root whose device parameters alias these.
    ownership: Arc<()>,
    /// Whether a failed write to a device may have torn them.
    poisoned: bool,
}

impl<X: Memory> fmt::Debug for Parameters<X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Parameters")
            .field("memory", &PhantomData::<X>)
            .finish_non_exhaustive()
    }
}

impl<X: Memory> Parameters<X> {
    /// These parameters where memory `Y` holds them as `held`, which no other root aliases.
    fn with<Y: Memory>(&self, held: Y::Parameters) -> Parameters<Y> {
        Parameters {
            held,
            opening: Arc::clone(&self.opening),
            ops: self.ops,
            ownership: Arc::default(),
            poisoned: false,
        }
    }

    /// The refusal of an update by parameters that take none.
    fn fixed() -> Error {
        Error::Unsupported {
            name: "updates".into(),
            reason: "the parameters take none".into(),
        }
    }
}

impl Parameters<host::Storage> {
    /// The parameters `checkpoint` stores, none of them read yet, which `ops` read by `opening`.
    pub(crate) fn new(
        checkpoint: Checkpoint,
        opening: impl Any + Send + Sync,
        ops: &'static Ops,
    ) -> Self {
        Self {
            held: checkpoint,
            opening: Arc::new(opening),
            ops,
            ownership: Arc::default(),
            poisoned: false,
        }
    }

    pub(crate) fn to_host(&self) -> Result<Parameters<host::Dram>, Error> {
        Ok(self.with((self.ops.stage)(&self.held, &*self.opening)?))
    }

    pub(crate) fn to_device(&self, device: &mut Device) -> Result<Parameters, Error> {
        Ok(self.with((self.ops.load)(&self.held, &*self.opening, device)?))
    }
}

impl Parameters<host::Dram> {
    pub(crate) fn to_device(&self, device: &mut Device) -> Result<Parameters, Error> {
        Ok(self.with((self.ops.upload)(&*self.held, &*self.opening, device)?))
    }

    pub(crate) fn replace(&self, updates: HostTensors<'_>) -> Result<Self, Error> {
        let (read, restage, ..) = self.ops.update.ok_or_else(Self::fixed)?;
        let delta = read(&updates.checkpoint()?, &*self.opening)?;
        Ok(self.with(restage(&*self.held, &*delta)?))
    }
}

impl Parameters {
    /// The device parameters, refused once a failed write may have torn them.
    pub(crate) fn loaded(&self) -> Result<&dyn Any, Error> {
        match self.poisoned {
            true => Err(Error::Device(furiosa_opt_std::Error::Poisoned)),
            false => Ok(&*self.held),
        }
    }

    pub(crate) fn to_host(&self, device: &mut Device) -> Result<Parameters<host::Dram>, Error> {
        Ok(self.with((self.ops.download)(self.loaded()?, device)?))
    }

    pub(crate) fn replace(
        &self,
        device: &mut Device,
        updates: HostTensors<'_>,
    ) -> Result<Self, Error> {
        let loaded = self.loaded()?;
        let (read, _, replace, _) = self.ops.update.ok_or_else(Self::fixed)?;
        let delta = read(&updates.checkpoint()?, &*self.opening)?;
        Ok(Self {
            ownership: Arc::clone(&self.ownership),
            ..self.with(replace(loaded, &*delta, device)?)
        })
    }

    pub(crate) fn overwrite(
        &mut self,
        device: &mut Device,
        updates: HostTensors<'_>,
    ) -> Result<(), Error> {
        self.loaded()?;
        let (read, .., overwrite) = self.ops.update.ok_or_else(Self::fixed)?;
        if Arc::strong_count(&self.ownership) > 1 {
            return Err(Error::invalid(SHARED));
        }
        let delta = read(&updates.checkpoint()?, &*self.opening)?;
        // A rejected delta leaves parameters intact, but a failed write or unwind can tear them.
        self.poisoned = true;
        overwrite(&mut *self.held, &*delta, device)?;
        self.poisoned = false;
        Ok(())
    }

    /// Loaded `parameters` that `ops` move, for tests that load no checkpoint.
    #[cfg(test)]
    pub(crate) fn hold(parameters: impl Any + Send + Sync, ops: &'static Ops) -> Self {
        let held: Erased = Box::new(parameters);
        Parameters::new(Checkpoint::default(), (), ops).with(held)
    }
}

/// The tensors of a `replace` or an `overwrite` by their checkpoint names, in either host memory.
#[derive(Clone, Copy, Debug)]
pub enum HostTensors<'a> {
    Storage(&'a BTreeMap<String, Tensor<host::Storage>>),
    Dram(&'a BTreeMap<String, Tensor<host::Dram>>),
}

impl HostTensors<'_> {
    /// A checkpoint of these tensors alone, sharing their memory.
    pub(crate) fn checkpoint(self) -> Result<Checkpoint, Error> {
        let tensors = match self {
            Self::Storage(tensors) => tensors.clone(),
            Self::Dram(tensors) => (tensors.iter())
                .map(|(name, tensor)| Ok((name.clone(), tensor.to_storage()?)))
                .collect::<Result<_, Error>>()?,
        };
        Ok(Checkpoint::from_tensors(tensors))
    }
}

impl<'a> From<&'a BTreeMap<String, Tensor<host::Storage>>> for HostTensors<'a> {
    fn from(tensors: &'a BTreeMap<String, Tensor<host::Storage>>) -> Self {
        Self::Storage(tensors)
    }
}

impl<'a> From<&'a BTreeMap<String, Tensor<host::Dram>>> for HostTensors<'a> {
    fn from(tensors: &'a BTreeMap<String, Tensor<host::Dram>>) -> Self {
        Self::Dram(tensors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dtype, Error, Tensor};
    use furiosa_opt_kernels::tensor::quantization::{Scaled, WeightShape};
    use furiosa_opt_std::prelude::*;

    axes![Width = 8, Height = 8];
    type Leaf = HbmTensor<f32, m![1], m![Width]>;

    /// An overwrite refused for its delta, or while a replaced model aliases the parameters, leaves
    /// them readable and writable, from tensors of either host memory.
    #[test]
    fn keeps_refused_parameters() -> Result<(), Error> {
        let tensors = |tensors: &[(&str, usize)]| {
            let tensors = tensors.iter().map(|&(name, len)| {
                let bytes = vec![0; len * size_of::<f32>()];
                let stored = Tensor::<host::Storage>::from_bytes(bytes, vec![len], Dtype::F32)?;
                Ok((name.to_owned(), stored))
            });
            tensors.collect::<Result<BTreeMap<_, _>, Error>>()
        };
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let valid = tensors(&[("weight", Width::SIZE)])?;
        let checkpoint = Checkpoint {
            tensors: valid.clone(),
            ..Default::default()
        };
        let ops = const { &Ops::tree::<Leaf, ()>() };
        let opening: Opening = ("weight", None);
        let mut model = Parameters::new(checkpoint, opening, ops).to_device(&mut device)?;

        let misshapen = tensors(&[("weight", Width::SIZE / 2)])?;
        assert!(matches!(
            model.overwrite(&mut device, (&misshapen).into()),
            Err(Error::InvalidData { name, .. }) if name == "weight"
        ));
        model.to_host(&mut device)?;

        let unread = tensors(&[("weight", Width::SIZE), ("weight.extra", 1)])?;
        assert!(matches!(
            model.overwrite(&mut device, (&unread).into()),
            Err(Error::Unexpected(names)) if names == ["weight.extra"]
        ));
        model.to_host(&mut device)?;

        model.overwrite(&mut device, (&valid).into())?;
        let staged = (valid.iter())
            .map(|(name, stored)| Ok((name.clone(), stored.to_host()?)))
            .collect::<Result<BTreeMap<_, _>, Error>>()?;
        let next = model.replace(&mut device, (&staged).into())?;
        assert!(matches!(
            model.overwrite(&mut device, (&staged).into()),
            Err(Error::InvalidInput(_))
        ));
        drop(next);
        model.overwrite(&mut device, (&staged).into())
    }

    /// A write that fails tears the parameters, which then refuse every use; a replacement that
    /// fails leaves the parameters it was built from as they were.
    #[test]
    fn refuses_parameters_a_failed_write_tore() -> Result<(), Error> {
        type Channels = Scaled<
            HbmTensor<f8e4m3, m![1], m![Height, Width]>,
            HbmTensor<f32, m![1], m![Height]>,
            { Quantization::Fp8Channel },
            WeightShape<m![Width], m![Height]>,
        >;
        let stored = |bytes: Vec<u8>, shape: [usize; 2], dtype| {
            Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), dtype)
        };
        let scales =
            |scale: f32| stored(scale.to_le_bytes().repeat(Height::SIZE), [8, 1], Dtype::F32);
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let tensors = BTreeMap::from([
            (
                "weight".to_owned(),
                stored(vec![1; 64], [8, 8], Dtype::F8E4M3)?,
            ),
            ("weight_scale".to_owned(), scales(1.0)?),
        ]);
        let checkpoint = Checkpoint {
            tensors: tensors.clone(),
            ..Default::default()
        };
        let ops = const { &Ops::tree::<Channels, ()>() };
        let opening: Opening = ("", None);
        let mut parameters = Parameters::new(checkpoint, opening, ops).to_device(&mut device)?;
        let mut refused = tensors.clone();
        refused.insert("weight_scale".into(), scales(0.0)?);
        assert!(matches!(
            parameters.replace(&mut device, (&refused).into()),
            Err(Error::InvalidData { name, .. }) if name == "weight_scale"
        ));
        parameters.loaded()?;
        assert!(matches!(
            parameters.overwrite(&mut device, (&refused).into()),
            Err(Error::InvalidData { name, .. }) if name == "weight_scale"
        ));
        let torn = |error: Option<Error>| {
            matches!(error, Some(Error::Device(furiosa_opt_std::Error::Poisoned)))
        };
        assert!(torn(parameters.loaded().err()));
        assert!(torn(parameters.to_host(&mut device).err()));
        assert!(torn(
            parameters.replace(&mut device, (&tensors).into()).err()
        ));
        assert!(torn(
            parameters.overwrite(&mut device, (&tensors).into()).err()
        ));
        Ok(())
    }
}
