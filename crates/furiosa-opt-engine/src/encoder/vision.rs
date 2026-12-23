//! Three-tier vision encoder root: `Vision<Storage>` validates config and holds a checkpoint
//! reference without opening a device; `Vision<Host>` stages kernel-layout weights in host memory;
//! `Vision<Hbm>` holds HBM weights and implements [`AsyncModule`] over [`Image`] slices.

use super::{Config, Image, Options};
use crate::Tensor;
use crate::module::AsyncModule;
use crate::registry::Implementation;
use crate::transfer::{Hbm, Host, Storage, Transfer};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_std::prelude::Device;
use std::io;

define_encoder! {
    name: Vision,
    modality: "vision",
    input: Image,
    param: images,
    serve: Implementation::serve_vision,
}
