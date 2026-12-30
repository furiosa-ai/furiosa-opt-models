//! The boundary between a root and the type of the model it holds: a root keeps an [`Erased`] model
//! and names only what its calls take and return.

use crate::Error;
use crate::checkpoint::{Delta, Load, Staged, Stored, Transfer, View};
use crate::models::Parameters;
use crate::tensor::{Tensor, host};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::Device;
use std::collections::BTreeMap;

/// The arguments of a model's calls, borrowed for one call.
pub trait Arguments {
    type Of<'a>;
}

/// A model whose type is erased, in the memory its parameters are in.
pub(crate) trait Erased<Args: Arguments, Output>: Send + Sync {
    /// The model staged in host memory: read from its checkpoint, or downloaded from `device`.
    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn Erased<Args, Output>>, Error>;

    fn to_device(&self, device: &mut Device) -> Result<Box<dyn Erased<Args, Output>>, Error>;

    /// A model that holds the leaves of `updates` and shares every other one.
    fn replace(
        &self,
        device: Option<&mut Device>,
        updates: HostTensors<'_>,
    ) -> Result<Box<dyn Erased<Args, Output>>, Error>;

    /// Writes the leaves of `updates` into the weights on `device` in place.
    fn overwrite(&mut self, device: &mut Device, updates: HostTensors<'_>) -> Result<(), Error>;

    /// Submits a call and returns once the device accepted its launches.
    fn forward<'a>(&'a self, device: &'a mut Device, args: Args::Of<'a>) -> Result<Output, Error>;
}

/// A model `M` and the function that runs its calls.
pub(crate) struct Model<M: Transfer, F> {
    pub(crate) parameters: Parameters<M>,
    pub(crate) forward: F,
}

impl<M, F, Args, Output> Erased<Args, Output> for Model<M, F>
where
    M: Transfer<In<Dram> = M> + Send + Sync + 'static,
    M::In<Stored>: Load,
    M::In<Delta>: Load,
    M::In<Staged>: Send + Sync + 'static,
    Args: Arguments,
    F: for<'a> Fn(&'a M, &'a mut Device, Args::Of<'a>) -> Result<Output, Error>
        + Copy
        + Send
        + Sync
        + 'static,
{
    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn Erased<Args, Output>>, Error> {
        Ok(Box::new(Self {
            parameters: self.parameters.to_host(device)?,
            forward: self.forward,
        }))
    }

    fn to_device(&self, device: &mut Device) -> Result<Box<dyn Erased<Args, Output>>, Error> {
        Ok(Box::new(Self {
            parameters: self.parameters.to_device(device)?,
            forward: self.forward,
        }))
    }

    fn replace(
        &self,
        device: Option<&mut Device>,
        updates: HostTensors<'_>,
    ) -> Result<Box<dyn Erased<Args, Output>>, Error> {
        Ok(Box::new(Self {
            parameters: self.parameters.replace(device, updates)?,
            forward: self.forward,
        }))
    }

    fn overwrite(&mut self, device: &mut Device, updates: HostTensors<'_>) -> Result<(), Error> {
        self.parameters.overwrite(device, updates)
    }

    fn forward<'a>(&'a self, device: &'a mut Device, args: Args::Of<'a>) -> Result<Output, Error> {
        (self.forward)(self.parameters.loaded()?, device, args)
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
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::tensor::{Dtype, Tensor};
    use furiosa_opt_kernels::tensor::quantization::{Quantization, Scaled, Shape};
    use furiosa_opt_std::prelude::*;

    axes![Width = 8, Height = 8];
    type Leaf = HbmTensor<f32, m![1], m![Width]>;

    impl Arguments for () {
        type Of<'a> = ();
    }

    fn forward(_: &Leaf, _: &mut Device, (): ()) -> Result<(), Error> {
        unreachable!("no call is launched")
    }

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
        let stored: Box<dyn Erased<(), ()>> = Box::new(Model {
            parameters: Parameters::<Leaf>::new(checkpoint, "weight", None),
            forward,
        });
        let mut model = stored.to_device(&mut device)?;

        let misshapen = tensors(&[("weight", Width::SIZE / 2)])?;
        assert!(matches!(
            model.overwrite(&mut device, (&misshapen).into()),
            Err(Error::InvalidData { name, .. }) if name == "weight"
        ));
        model.to_host(Some(&mut device))?;

        let unread = tensors(&[("weight", Width::SIZE), ("weight.extra", 1)])?;
        assert!(matches!(
            model.overwrite(&mut device, (&unread).into()),
            Err(Error::Unexpected(names)) if names == ["weight.extra"]
        ));
        model.to_host(Some(&mut device))?;

        model.overwrite(&mut device, (&valid).into())?;
        let staged = (valid.iter())
            .map(|(name, stored)| Ok((name.clone(), stored.to_host()?)))
            .collect::<Result<BTreeMap<_, _>, Error>>()?;
        let next = model.replace(Some(&mut device), (&staged).into())?;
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
            Shape<m![Width], m![Height]>,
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
        let mut parameters =
            Parameters::<Channels>::new(checkpoint, "", None).to_device(&mut device)?;
        let mut refused = tensors.clone();
        refused.insert("weight_scale".into(), scales(0.0)?);
        assert!(matches!(
            parameters.replace(Some(&mut device), (&refused).into()),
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
        assert!(torn(parameters.to_host(Some(&mut device)).err()));
        assert!(torn(
            parameters
                .replace(Some(&mut device), (&tensors).into())
                .err()
        ));
        assert!(torn(
            parameters.overwrite(&mut device, (&tensors).into()).err()
        ));
        Ok(())
    }
}
