//! Build model roots from checkpoint configs in [`host::Storage`], load their parameters into
//! [`device::Dram`], and run them for a serving framework.
//!
//! - A [`Checkpoint`] is JSON documents and tensors by name, given in memory or opened from a
//!   directory, where [`checkpoint::configs`] reads the first without any file of tensors; a tree
//!   of parameters loads from it onto a device tensor by tensor.
//! - A [`Memory`] is a place and its medium. A [`Tensor`] or model root in [`host::Storage`] reads
//!   its checkpoint, in [`host::Dram`] is staged for upload, and in [`device::Dram`] runs.
//! - The `registry` lists every upstream architecture name with the decoders, media encoders, and
//!   pipelines that implement it. `new` of [`Decoder`], [`CausalLM`], [`Classifier`], [`Vision`],
//!   [`Audio`] and [`Diffusion`] validates a checkpoint's documents before any parameter is read or
//!   device opened, and `spec` describes what the root serves.
//! - The first three share one engine and differ in what a call returns: hidden values, token IDs
//!   or scores. Each refuses a checkpoint of another.
//! - Every root is a [`Model`] of its kind. Its `to_device` loads the parameters onto a device and
//!   returns a root whose `forward` calls run compiled device work over [`device::Dram`] tensors.
//! - A [`Tensor`]'s `to_device`, and its `to_host` from a device, return [`Prepared`] work:
//!   `.await` runs it, `.submit()` starts it and returns [`Submitted`], and
//!   [`output`](Prepared::output) writes it into an existing tensor.
//! - A [`Tensor`] on a device names where its elements lie with [`Mapping`]s, as `mapping` returns
//!   them.
//! - [`to_device`], [`to_host`] and [`copy`] move the bytes of many tensors in one batch: from host
//!   memory, to it, and between tensors of one device without the host.
//! - `replace` and `overwrite` update a loaded root's parameters from [`HostTensors`] by name,
//!   without a config.
//! - [`VisibleChips`] numbers the chips a process sees as a framework does.
//! - A call of a root takes `Metadata` beside its input: `metadata` packs it on the host alone, its
//!   `to_device` places it, and `forward` runs on it. A framework prepares a call's while the
//!   device runs the call before.
//! - A `decoder` root serves requests on a `decoder::Cache`: a call launches on the views the
//!   decoder keeps of the cache.
//! - Every load, transfer and call fails with [`Error`], or with a runtime error that `?` converts
//!   to it, so one `?` chains them.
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
#![expect(incomplete_features, reason = "const &str field names on Mlp")]
#![register_tool(furiosa_opt)]
#![deny(rustdoc::broken_intra_doc_links)]
#![warn(unreachable_pub)]

pub mod checkpoint;
mod error;
pub(crate) mod models;
pub(crate) mod registry;
mod rotary;
pub(crate) mod tensor;

pub use checkpoint::Checkpoint;
pub use error::Error;
pub use furiosa_opt_kernels::tensor::quantization::Quantization;
pub use furiosa_opt_std::prelude::Mapping;
pub use furiosa_opt_std::runtime::{Prepared, Submitted};
pub use models::decoder::{Adapter, CausalLM, Classifier, Decoder};
pub use models::diffusion::Diffusion;
pub use models::encoder::{Audio, Vision};
pub use models::{HostTensors, Model, decoder, diffusion, encoder};
pub use tensor::{
    Dtype, Memory, Tensor, ToDevice, ToHost, VisibleChips, copy, device, host, to_device, to_host,
};
