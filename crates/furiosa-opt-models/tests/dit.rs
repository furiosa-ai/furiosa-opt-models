//! The model list refuses DiT's published transformer until a type serves its architecture.

mod common;

use furiosa_opt_models::{Decoder, Error, decoder, host};

use common::Published;

/// The DiT-XL-2-256 pipeline's transformer, at the revision that stores its weights as safetensors.
const DIT_XL_2_256: Published = Published::new(
    "facebook/DiT-XL-2-256",
    "32d0e3550d47bdf75c5092db378c0f32cd12e100",
)
.folder("transformer");

// # The published transformer

/// DiT-XL-2-256's transformer config names `Transformer2DModel`, which the model list refuses: no
/// type serves the name yet.
#[test]
fn dit_is_refused_until_its_root_exists() {
    match Decoder::<host::Storage>::from_checkpoint(
        &DIT_XL_2_256.checkpoint(),
        decoder::Options::new(),
    ) {
        Err(Error::Unsupported { name, reason }) => {
            assert_eq!(name, "Transformer2DModel");
            assert_eq!(reason, "no model type is implemented");
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("expected unsupported architecture"),
    }
}
