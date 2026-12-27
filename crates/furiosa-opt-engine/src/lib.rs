//! Build stateless model executables from checkpoint configs, load `furiosa-opt-models` weight
//! trees onto the device as first-class [`Weights`], and run them for a serving framework.
//!
//! - `Checkpoint` maps a checkpoint directory; a weight tree loads from it into HBM tensor by
//!   tensor.
//! - The `registry` lists every upstream architecture name with the decoders, media encoders, and
//!   pipelines that implement it. [`Decoder::new`] and [`Encoder::new`] select and validate a
//!   stateless executable from config alone; a choice the registry refuses is reported before any
//!   weight is read or device is opened.
//! - Calling `load` on a [`Decoder`] or [`Encoder`] loads weights into HBM and returns caller-owned
//!   [`Weights`]; each forward call borrows those weights.
//! - A `Function` runs a module of a loaded tree through a compiled entry, as an `AsyncModule`.
//! - A `decoder` root serves requests on a `decoder::Cache`: a call validates and plans them, then
//!   launches on the views the decoder keeps of the cache.
//! - A load refuses with a `LoadError` and a call with an `io::Error`, the error the runtime's
//!   calls fail with: each tells invalid data or input (`InvalidData`, `InvalidInput`) apart from
//!   what no implementation serves (`Unsupported`).
//! - An [`Encoder`] turns images, video frames and audio into rows of its language model's width.
//! - The package `furiosa-opt-python` binds this API to Python, as the extension module of the
//!   `furiosa_opt_engine` wheel.
//! - Scheduling, cache block assignment and sampling stay in the framework.

#![feature(register_tool)]
#![register_tool(furiosa_opt)]

mod function;
mod weights;

pub mod decoder;
pub mod diffusion;
pub mod encoder;
pub mod inventory;
pub mod load;
pub mod registry;
pub mod residency;
pub mod speech;
pub mod vision_language;

pub use decoder::Decoder;
pub use encoder::Encoder;
pub use function::{AsyncModule, Function, forward, forward_four, forward_pe4};
pub use furiosa_opt_models::load::{Checkpoint, Load, LoadError};
pub use furiosa_opt_models::ops::attention::full::paged::Tiling;
pub use furiosa_opt_models::tensor::memory::Hbm;
pub use load::Quantization;
pub use speech::Vocoder;
pub use weights::Weights;
