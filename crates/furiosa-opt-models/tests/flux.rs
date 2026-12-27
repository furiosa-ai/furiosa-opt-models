//! The model list refuses FLUX.1's published transformer until a type serves its architecture.

mod common;

use furiosa_opt_models::{Decoder, Error, decoder, host};

use common::Published;

/// The transformer of a copy of the FLUX.1-schnell pipeline, whose own repository is gated.
const FLUX_1_SCHNELL: Published = Published::new(
    "frankjoshua/FLUX.1-schnell",
    "741f7c3ce8b383c54771c7003378a50191e9efe9",
)
.folder("transformer");

// # The published transformer

/// FLUX.1-schnell's transformer config names `FluxTransformer2DModel`, which the model list
/// refuses: no type serves the name yet.
#[test]
fn flux_is_refused_until_its_root_exists() {
    match Decoder::<host::Storage>::from_checkpoint(
        &FLUX_1_SCHNELL.checkpoint(),
        decoder::Options::new(),
    ) {
        Err(Error::Unsupported { name, reason }) => {
            assert_eq!(name, "FluxTransformer2DModel");
            assert_eq!(reason, "no model type is implemented");
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("expected unsupported architecture"),
    }
}
