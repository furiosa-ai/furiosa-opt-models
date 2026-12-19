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

mod weights;

pub mod decoder;
pub mod diffusion;
pub mod encoder;
pub mod load;
pub mod module;
pub mod registry;
pub mod residency;
pub mod transfer;

pub use decoder::{ClassifierConfig, Decoder, DecoderConfig};
pub use encoder::{Encoder, EncoderConfig};
pub use furiosa_opt_models::load::{Checkpoint, Load, LoadError};
pub use furiosa_opt_models::ops::attention::full::paged::Tiling;
pub use load::Quantization;
pub use module::{AsyncModule, Completion, Function, Submission, forward, forward_four};
pub use registry::ModelKind;
pub use transfer::{Hbm, Host, Pending, Priority, Storage, Transfer};
pub use weights::Weights;
