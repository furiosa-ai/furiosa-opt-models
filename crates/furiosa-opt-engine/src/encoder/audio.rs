//! Three-tier audio encoder root: `Audio<Storage>` validates config and holds a checkpoint
//! reference without opening a device; `Audio<Host>` stages kernel-layout weights in host memory;
//! `Audio<Hbm>` holds HBM weights and implements [`AsyncModule`] over [`Clip`] slices.

use super::{Clip, Config, Options};
use crate::Tensor;
use crate::module::AsyncModule;
use crate::registry::Implementation;
use crate::transfer::{Hbm, Host, Storage, Transfer};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_std::prelude::Device;
use std::io;

define_encoder! {
    name: Audio,
    modality: "audio",
    input: Clip,
    param: clips,
    serve: Implementation::serve_audio,
}
