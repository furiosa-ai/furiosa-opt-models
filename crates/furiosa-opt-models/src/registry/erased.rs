//! Type-erased runtime traits stored in the registry for decoders and media encoders.

use std::io;
use std::pin::Pin;

use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_std::prelude::Device;

use crate::checkpoint::Quantization;
use crate::checkpoint::{Checkpoint, LoadError};
use crate::model::decoder::{self, Adapter, Batch, Cache, Limits, Output};
use crate::tensor::{Storage, Tensor};

pub(crate) trait Decoder: Send + Sync {
    fn limits(&self) -> Limits;

    fn output(&self) -> Output;

    fn adapters(&self) -> Option<decoder::Loader>;

    fn open_adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<Storage>, LoadError>;

    fn load_host(
        &self,
        checkpoint: &Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Result<Box<dyn Decoder>, LoadError>;

    fn load_hbm(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &'static str,
        quantization: Option<Quantization>,
    ) -> Result<Box<dyn Decoder>, LoadError>;

    fn to_hbm(&self, device: &mut Device) -> Result<Box<dyn Decoder>, LoadError>;

    fn to_host(&self, device: &mut Device) -> Result<Box<dyn Decoder>, LoadError>;

    fn replace_host(&self, delta: &Checkpoint) -> Result<Box<dyn Decoder>, LoadError>;

    fn replace_hbm(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Box<dyn Decoder>, LoadError>;

    fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError>;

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

    fn load_host(
        &self,
        checkpoint: &Checkpoint,
        scope: &'static str,
    ) -> Result<Box<dyn Encoder<I>>, LoadError>;

    fn load_hbm(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &'static str,
    ) -> Result<Box<dyn Encoder<I>>, LoadError>;

    fn to_hbm(&self, device: &mut Device) -> Result<Box<dyn Encoder<I>>, LoadError>;

    fn to_host(&self, device: &mut Device) -> Result<Box<dyn Encoder<I>>, LoadError>;

    fn replace_host(&self, delta: &Checkpoint) -> Result<Box<dyn Encoder<I>>, LoadError>;

    fn replace_hbm(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Box<dyn Encoder<I>>, LoadError>;

    fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError>;

    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        inputs: &'a [I],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Tensor<Hbm>>>> + Send + 'a>>;
}
