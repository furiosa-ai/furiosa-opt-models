//! Load `furiosa-opt-models` weight trees onto the device and run them for a serving frontend.
//!
//! - `Checkpoint` maps a checkpoint directory; a weight tree loads from it into HBM tensor by
//!   tensor.
//! - The `registry` lists every upstream architecture name with the decoders and media encoders
//!   that implement it. `LoadOptions` chooses the one a checkpoint loads as and loads it as a
//!   `registry::Model`, a `decoder::Served` or a `vision_language::Encoder`; a choice the registry
//!   refuses is reported before any weight is read.
//! - A `Function` runs a module of a loaded tree through a compiled entry, as an `AsyncModule`.
//! - A `decoder` root serves requests on a `decoder::Cache`: a call validates and plans them, then
//!   launches on the views the decoder keeps of the cache.
//! - A load refuses with a `LoadError` and a call with an `io::Error`, the error the runtime's
//!   calls fail with: each tells invalid data or input (`InvalidData`, `InvalidInput`) apart from
//!   what no implementation serves (`Unsupported`).
//! - A `vision_language` encoder turns images, video frames and audio into rows of its language
//!   model's width.
//! - The package `furiosa-opt-python` binds this API to Python, as the extension module of the
//!   `furiosa_opt_engine` wheel.
//! - `embedding` validates and finalizes pooled output shared by frontend adapters.
//! - Scheduling and cache block assignment stay in the frontend; shared sampling applies its policy.

#![feature(register_tool)]
#![register_tool(furiosa_opt)]

mod function;

pub mod decoder;
pub mod diffusion;
pub mod embedding;
pub mod load;
pub mod registry;
pub mod residency;
pub mod sampling;
pub mod vision_language;

pub use function::{AsyncModule, Function, forward, forward_four};
pub use furiosa_opt_models::load::{Checkpoint, Load, LoadError};
pub use furiosa_opt_models::ops::attention::full::paged::Tiling;
pub use furiosa_opt_models::tensor::memory::Hbm;
pub use load::{Config, LoadOptions, Quantization};
pub use residency::Completion;

/// Device result plus lifetime token for accepted asynchronous work.
pub struct Submission<T> {
    pub output: T,
    pub completion: Completion,
}

impl<T> Submission<T> {
    pub fn new(output: T, completion: Completion) -> Self {
        Self { output, completion }
    }
}
