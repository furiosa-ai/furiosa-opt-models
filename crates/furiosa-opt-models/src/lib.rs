//! Build model roots from checkpoint configs in [`Storage`], load their weight trees into [`Hbm`]
//! on a device, and run them for a serving framework.
//!
//! - `Checkpoint` maps a checkpoint directory; a weight tree loads from it into HBM tensor by
//!   tensor.
//! - The `registry` lists every upstream architecture name with the decoders, media encoders, and
//!   pipelines that implement it. `from_checkpoint` of [`Decoder`], [`CausalLM`], [`Classifier`],
//!   [`Vision`], [`Audio`] and [`Diffusion`] validates config in `Storage` before any weight is
//!   read or device opened.
//! - The first three share one engine and differ in what a call returns: hidden values, token IDs
//!   or scores. Each refuses a checkpoint of another.
//! - Calling `to_hbm` on a `Storage` root loads its weights into HBM and returns an `Hbm` root
//!   whose `forward` calls launch compiled device work and return once the runtime accepted it.
//!   A component of a [`Diffusion`] pipeline instead returns finished values in host memory.
//! - A `decoder` root serves requests on a `decoder::Cache`: a call validates and plans them, then
//!   launches on the views the decoder keeps of the cache.
//! - Every load, transfer and call fails with [`Error`], so one `?` chains them.
//!   [`Error::InvalidInput`] refuses a shape, index, range or option the caller passed, and
//!   [`Error::Unsupported`] refuses a well-formed request that nothing implements.
//!   [`Error::Device`] is a failure of the device, [`Error::OutOfMemory`] host memory or an
//!   allocation budget that does not suffice, [`Error::Internal`] a broken invariant of the engine,
//!   and [`Error::Io`] a failed file or other operating system call.
//! - [`Vision`] and [`Audio`] turn images, video frames, and audio clips into rows of their
//!   language model's width.
//! - The package `furiosa-opt-python` binds this API to Python, as the extension module of the
//!   `furiosa_opt_models` wheel.
//! - Scheduling, cache block assignment and sampling stay in the framework.

#![feature(adt_const_params, register_tool, unsized_const_params)]
#![register_tool(furiosa_opt)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(unreachable_pub)]

pub(crate) mod checkpoint;
mod error;
pub(crate) mod model;
pub(crate) mod registry;
pub(crate) mod tensor;

#[doc(hidden)]
pub use checkpoint::config;

pub use checkpoint::Checkpoint;
pub use error::Error;
pub use furiosa_opt_std::prelude::{HbmBuffer, HostBuffer};
pub use model::decoder::{CausalLM, Classifier, Decoder};
pub use model::diffusion::Diffusion;
pub use model::encoder::{Audio, Vision};
pub use model::{decoder, diffusion, encoder};
pub use tensor::{Dtype, Hbm, Host, Storage, StorageBytes, Tensor, TensorMeta};
