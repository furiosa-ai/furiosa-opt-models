//! Build model roots from checkpoint configs in [`Storage`], load their weight trees into [`Hbm`]
//! on a device, and run them for a serving framework.
//!
//! - `Checkpoint` maps a checkpoint directory; a weight tree loads from it into HBM tensor by
//!   tensor.
//! - The `registry` lists every upstream architecture name with the decoders, media encoders, and
//!   pipelines that implement it. [`Decoder::open`], [`Vision::open`], [`Audio::open`], and
//!   [`Diffusion::open`] validate config in `Storage` before any weight is read or device opened.
//! - Calling `to_hbm` on a `Storage` root loads its weights into HBM and returns an `Hbm` root
//!   whose calls run against those weights.
//! - [`AsyncModule`] launches compiled device work and returns once the runtime accepted it.
//! - A `decoder` root serves requests on a `decoder::Cache`: a call validates and plans them, then
//!   launches on the views the decoder keeps of the cache.
//! - A load refuses with a `LoadError` and a call with an `io::Error`, the error the runtime's
//!   calls fail with: each tells invalid data or input (`InvalidData`, `InvalidInput`) apart from
//!   what no implementation serves (`Unsupported`).
//! - [`Vision`] and [`Audio`] turn images, video frames, and audio clips into rows of their
//!   language model's width.
//! - The package `furiosa-opt-python` binds this API to Python, as the extension module of the
//!   `furiosa_opt_engine` wheel.
//! - Scheduling, cache block assignment and sampling stay in the framework.

#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod decoder;
pub mod diffusion;
pub mod encoder;
pub mod inventory;
pub mod load;
pub mod module;
pub mod registry;
pub mod residency;
pub mod transfer;

pub use decoder::{CausalLM, Classifier, Decoder};
pub use diffusion::Diffusion;
pub use encoder::{Audio, Vision};
pub use furiosa_opt_models::load::{Checkpoint, Load, LoadError};
pub use furiosa_opt_models::ops::attention::full::paged::Tiling;
pub use furiosa_opt_models::tensor::memory::{Tensor, Tier};
pub use furiosa_opt_std::runtime::{Prepared, Submitted, Work};
pub use load::Quantization;
pub use module::AsyncModule;
pub(crate) use module::entry::one as forward;
pub(crate) use module::{Function, entry};
pub use transfer::{Hbm, Host, Storage, Transfer};
