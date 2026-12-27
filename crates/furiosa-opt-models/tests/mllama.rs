//! The model list refuses Mllama's published checkpoint until a type serves its architecture.

mod common;

use furiosa_opt_models::{Decoder, Error, decoder, host};

use common::Published;

const MLLAMA_11B: Published = Published::new(
    "unsloth/Llama-3.2-11B-Vision-Instruct",
    "677b0c1b7008230a0fb88708c5550748e72b9a83",
);

// # The published checkpoint

/// Llama 3.2 11B Vision's config names `MllamaForConditionalGeneration`, which the model list
/// refuses: no type serves the name yet.
#[test]
fn mllama_is_refused_until_its_root_exists() {
    match Decoder::<host::Storage>::from_checkpoint(
        &MLLAMA_11B.checkpoint(),
        decoder::Options::new(),
    ) {
        Err(Error::Unsupported { name, reason }) => {
            assert_eq!(name, "MllamaForConditionalGeneration");
            assert_eq!(reason, "no model type is implemented");
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("expected unsupported architecture"),
    }
}
