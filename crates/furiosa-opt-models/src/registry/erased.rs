//! Type-erased runtime traits stored in the registry for decoders and media encoders.

use std::io;
use std::pin::Pin;

use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_std::prelude::Device;

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::model::decoder::{self, Adapter, Batch, Cache, Limits, Output};
use crate::tensor::{Storage, Tensor};

pub(crate) trait Decoder: Send + Sync {
    fn limits(&self) -> Limits;

    fn output(&self) -> Output;

    fn adapters(&self) -> Option<decoder::Loader>;

    fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, Error>;

    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn Decoder>, Error>;

    fn to_hbm(&self, device: &mut Device) -> Result<Box<dyn Decoder>, Error>;

    fn replace(
        &self,
        device: Option<&mut Device>,
        delta: &Checkpoint,
    ) -> Result<Box<dyn Decoder>, Error>;

    fn overwrite(&mut self, device: Option<&mut Device>, delta: &Checkpoint) -> Result<(), Error>;

    fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        cache: &'a Cache,
        batch: &'a Batch,
    ) -> Pin<Box<dyn Future<Output = io::Result<Tensor<Hbm>>> + Send + 'a>>;
}

pub(crate) trait Encoder<I>: Send + Sync {
    fn input_width(&self) -> usize;

    fn output_width(&self) -> usize;

    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn Encoder<I>>, Error>;

    fn to_hbm(&self, device: &mut Device) -> Result<Box<dyn Encoder<I>>, Error>;

    fn replace(
        &self,
        device: Option<&mut Device>,
        delta: &Checkpoint,
    ) -> Result<Box<dyn Encoder<I>>, Error>;

    fn overwrite(&mut self, device: Option<&mut Device>, delta: &Checkpoint) -> Result<(), Error>;

    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        inputs: &'a [I],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Tensor<Hbm>>>> + Send + 'a>>;
}
