//! Type-erased runtime traits stored in the registry for decoders and media encoders.

use std::pin::Pin;

use furiosa_opt_std::prelude::Device;

use crate::Error;
use crate::checkpoint::{Checkpoint, View};
use crate::model::decoder::{Adapter, Batch, Cache, Limits, Output};
use crate::tensor::{Tensor, host};

pub(crate) trait Decoder: Send + Sync {
    fn limits(&self) -> Limits;

    fn output(&self) -> Output;

    fn adapter(&self, checkpoint: &Checkpoint) -> Result<Adapter<host::Storage>, Error>;

    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn Decoder>, Error>;

    fn to_device(&self, device: &mut Device) -> Result<Box<dyn Decoder>, Error>;

    fn replace(
        &self,
        device: Option<&mut Device>,
        updates: View<'_>,
    ) -> Result<Box<dyn Decoder>, Error>;

    fn overwrite(&mut self, device: Option<&mut Device>, updates: View<'_>) -> Result<(), Error>;

    fn forward<'a>(
        &'a self,
        device: &'a mut Device,
        caches: &'a [&'a Cache],
        batch: &'a Batch,
    ) -> Pin<Box<dyn Future<Output = Result<Tensor, Error>> + Send + 'a>>;
}

pub(crate) trait Encoder<Input>: Send + Sync {
    fn input_width(&self) -> usize;

    fn output_width(&self) -> usize;

    fn to_host(&self, device: Option<&mut Device>) -> Result<Box<dyn Encoder<Input>>, Error>;

    fn to_device(&self, device: &mut Device) -> Result<Box<dyn Encoder<Input>>, Error>;

    fn replace(
        &self,
        device: Option<&mut Device>,
        updates: View<'_>,
    ) -> Result<Box<dyn Encoder<Input>>, Error>;

    fn overwrite(&mut self, device: Option<&mut Device>, updates: View<'_>) -> Result<(), Error>;

    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        inputs: &'a [Input],
    ) -> Pin<Box<dyn Future<Output = Result<Vec<Tensor>, Error>> + Send + 'a>>;
}
