//! The weights of a root in the memory they lie in, their type erased, and when they take an update.

use crate::checkpoint::{Checkpoint, Load, Loader, Quantization, Transfer, View, tree};
use crate::tensor::DeviceWeights;
use crate::{Error, Memory, Tensor, device, host};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::Device;
use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

pub(super) const SHARED: &str =
    "device weights are shared with another handle; use replace instead";

/// Weights in the type that one model's [`WeightOps`] name.
pub(crate) type Erased = Box<dyn Any + Send + Sync>;

/// `value` as the type its [`WeightOps`] erased.
pub(crate) fn typed<T: 'static>(value: &dyn Any) -> &T {
    (value.downcast_ref()).unwrap_or_else(|| unreachable!("a model's weights keep their type"))
}

/// What every launch of a model reads alike, placed on a device beside its weights.
pub(crate) trait Constants: Sized + Send + Sync + 'static {
    fn place(device: &mut Device) -> Result<Self, Error>;
}

impl Constants for () {
    fn place(_: &mut Device) -> Result<Self, Error> {
        Ok(())
    }
}

/// How the weights of one model move between memories. Each takes what the checkpoint is read by last
/// but for the device, and names the weights in host memory and on a device by types of its own.
#[derive(Debug)]
pub(crate) struct WeightOps {
    pub(crate) stage: fn(&Checkpoint, &dyn Any) -> Result<Erased, Error>,
    pub(crate) load: fn(&Checkpoint, &dyn Any, &mut Device) -> Result<Erased, Error>,
    pub(crate) upload: fn(&dyn Any, &dyn Any, &mut Device) -> Result<Erased, Error>,
    pub(crate) download: fn(&dyn Any, &mut Device) -> Result<Erased, Error>,
    /// None for weights that take no update.
    pub(crate) update: Option<UpdateOps>,
}

/// How the weights of one model take new values of some of their leaves.
#[derive(Debug)]
pub(crate) struct UpdateOps {
    /// The leaves of an update, refused before any weight changes unless each is one of the model's.
    pub(crate) delta: fn(View<'_>, &dyn Any) -> Result<Box<dyn Any>, Error>,
    /// Host weights that share every leaf the delta lacks.
    pub(crate) restage: fn(&dyn Any, &dyn Any) -> Result<Erased, Error>,
    /// Device weights that alias every leaf the delta lacks.
    pub(crate) replace: fn(&dyn Any, &dyn Any, &mut Device) -> Result<Erased, Error>,
    /// Writes the delta in place; a failure may leave only some of it written.
    pub(crate) overwrite: fn(&mut dyn Any, &dyn Any, &mut Device) -> Result<(), Error>,
}

/// What a tree is read by: the prefix it is stored under and how its load quantizes it.
type Opening = (&'static str, Option<Quantization>);

impl WeightOps {
    /// Those of the tree `M`, which lies on a device as `(M, Arc<C>)`.
    pub(crate) const fn tree<M, C: Constants>() -> Self
    where
        M: Transfer<In<Dram> = M> + Send + Sync + 'static,
        M::In<host::Storage>: Load + 'static,
        M::In<host::Dram>: Send + Sync + 'static,
    {
        fn stored<T: Load>(checkpoint: &Checkpoint, opening: &dyn Any) -> Result<T, Error> {
            let &(prefix, quantization) = typed::<Opening>(opening);
            Loader::new(checkpoint.view().quantized(quantization)?).load_at(prefix)
        }
        Self {
            stage: |checkpoint, opening| {
                let staged = tree::stage::<M>(&stored(checkpoint, opening)?)?;
                Ok(Box::new(staged))
            },
            load: |checkpoint, opening, device| {
                let constants = C::place(device)?;
                let loaded = tree::load::<M>(&stored(checkpoint, opening)?, device)?;
                Ok(Box::new((loaded, Arc::new(constants))))
            },
            upload: |staged, _, device| {
                let constants = C::place(device)?;
                let loaded = tree::upload::<M>(typed(staged), device)?;
                Ok(Box::new((loaded, Arc::new(constants))))
            },
            download: |weights, device| {
                let (loaded, _) = typed::<(M, Arc<C>)>(weights);
                Ok(Box::new(tree::download::<M>(loaded, device)?))
            },
            update: Some(UpdateOps {
                delta: |updates, opening| {
                    let &(prefix, quantization) = typed::<Opening>(opening);
                    let delta: M::In<host::Storage> =
                        Loader::delta(updates.quantized(quantization)?).load_at(prefix)?;
                    Ok(Box::new(delta))
                },
                restage: |staged, delta| {
                    let staged = tree::replace_host::<M>(typed(staged), typed(delta))?;
                    Ok(Box::new(staged))
                },
                replace: |weights, delta, device| {
                    let (loaded, constants) = typed::<(M, Arc<C>)>(weights);
                    let loaded = tree::replace::<M>(loaded, typed(delta), device)?;
                    Ok(Box::new((loaded, Arc::clone(constants))))
                },
                overwrite: |weights, delta, device| {
                    let Some((loaded, _)) = weights.downcast_mut::<(M, Arc<C>)>() else {
                        unreachable!("a model's weights keep their type")
                    };
                    tree::overwrite::<M>(loaded, typed(delta), device)
                },
            }),
        }
    }
}

/// The weights of a root in memory `X`.
pub(crate) struct Parameters<X: Memory = device::Dram> {
    weights: X::Weights,
    /// What the checkpoint is read by, the same for all of it and for an update.
    opening: Arc<dyn Any + Send + Sync>,
    ops: &'static WeightOps,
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
    /// The parameters whose weights are `weights` in memory `Y`.
    fn with<Y: Memory>(&self, weights: Y::Weights) -> Parameters<Y> {
        Parameters {
            weights,
            opening: Arc::clone(&self.opening),
            ops: self.ops,
        }
    }

    /// New device weights, which no other root aliases.
    fn placed(&self, weights: Erased) -> Parameters {
        self.with(DeviceWeights {
            weights,
            ownership: Arc::default(),
            poisoned: false,
        })
    }

    fn updates(&self) -> Result<&'static UpdateOps, Error> {
        (self.ops.update.as_ref()).ok_or_else(|| Error::Unsupported {
            name: "updates".into(),
            reason: "the weights take none".into(),
        })
    }
}

impl Parameters<host::Storage> {
    /// The weights `checkpoint` stores, none of them read yet, which `ops` read by `opening`.
    pub(crate) fn new(
        checkpoint: Checkpoint,
        opening: impl Any + Send + Sync,
        ops: &'static WeightOps,
    ) -> Self {
        Self {
            weights: checkpoint,
            opening: Arc::new(opening),
            ops,
        }
    }

    pub(crate) fn to_host(&self) -> Result<Parameters<host::Dram>, Error> {
        Ok(self.with((self.ops.stage)(&self.weights, &*self.opening)?))
    }

    pub(crate) fn to_device(&self, device: &mut Device) -> Result<Parameters, Error> {
        Ok(self.placed((self.ops.load)(&self.weights, &*self.opening, device)?))
    }
}

impl Parameters<host::Dram> {
    pub(crate) fn to_device(&self, device: &mut Device) -> Result<Parameters, Error> {
        Ok(self.placed((self.ops.upload)(&*self.weights, &*self.opening, device)?))
    }

    pub(crate) fn replace(&self, updates: HostTensors<'_>) -> Result<Self, Error> {
        let ops = self.updates()?;
        let delta = updates.read(|source| (ops.delta)(source, &*self.opening))?;
        Ok(self.with((ops.restage)(&*self.weights, &*delta)?))
    }
}

impl Parameters {
    /// The device weights, refused once a failed write may have torn them.
    pub(crate) fn loaded(&self) -> Result<&dyn Any, Error> {
        match self.weights.poisoned {
            true => Err(Error::Device(furiosa_opt_std::Error::Poisoned)),
            false => Ok(&*self.weights.weights),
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
        let (loaded, ops) = (self.loaded()?, self.updates()?);
        let delta = updates.read(|source| (ops.delta)(source, &*self.opening))?;
        let mut replaced = self.placed((ops.replace)(loaded, &*delta, device)?);
        replaced.weights.ownership = Arc::clone(&self.weights.ownership);
        Ok(replaced)
    }

    pub(crate) fn overwrite(
        &mut self,
        device: &mut Device,
        updates: HostTensors<'_>,
    ) -> Result<(), Error> {
        self.loaded()?;
        let ops = self.updates()?;
        let held = &mut self.weights;
        if Arc::strong_count(&held.ownership) > 1 {
            return Err(Error::invalid(SHARED));
        }
        let delta = updates.read(|source| (ops.delta)(source, &*self.opening))?;
        // A rejected delta leaves weights intact, but a failed write or unwind can tear them.
        held.poisoned = true;
        (ops.overwrite)(&mut *held.weights, &*delta, device)?;
        held.poisoned = false;
        Ok(())
    }

    /// Loaded `weights` that `ops` move, for tests that load no checkpoint.
    #[cfg(test)]
    pub(crate) fn hold(weights: impl Any + Send + Sync, ops: &'static WeightOps) -> Self {
        Parameters::new(Checkpoint::default(), (), ops).placed(Box::new(weights))
    }
}

/// The tensors of a `replace` or an `overwrite` by their checkpoint names, in either host memory.
#[derive(Clone, Copy, Debug)]
pub enum HostTensors<'a> {
    Storage(&'a BTreeMap<String, Tensor<host::Storage>>),
    Dram(&'a BTreeMap<String, Tensor<host::Dram>>),
}

impl HostTensors<'_> {
    /// Reads the tensors as a checkpoint's, sharing their memory.
    pub(crate) fn read<T>(
        self,
        read: impl FnOnce(View<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        match self {
            Self::Storage(tensors) => read(View::from_tensors(tensors)),
            Self::Dram(tensors) => {
                let stored = (tensors.iter())
                    .map(|(name, tensor)| Ok((name.clone(), tensor.to_storage()?)))
                    .collect::<Result<BTreeMap<_, _>, Error>>()?;
                read(View::from_tensors(&stored))
            }
        }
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

    /// An overwrite refused for its delta, or while a replaced model aliases the weights, leaves them
    /// readable and writable, from tensors of either host memory.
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
        let ops = const { &WeightOps::tree::<Leaf, ()>() };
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

    /// A write that fails tears the weights, which then refuse every use; a replacement that fails
    /// leaves the weights it was built from as they were.
    #[test]
    fn refuses_weights_a_failed_write_tore() -> Result<(), Error> {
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
        let ops = const { &WeightOps::tree::<Channels, ()>() };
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
