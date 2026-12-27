//! The model list refuses LLaVA's published checkpoint until a type serves its architecture.

mod common;

use furiosa_opt_models::{Decoder, Error, decoder, host};

use common::Published;

const LLAVA_1_5_7B: Published = Published::new(
    "llava-hf/llava-1.5-7b-hf",
    "b234b804b114d9e37bb655e11cbbb5f5e971b7a9",
);

// # The published checkpoint

/// LLaVA-1.5-7B's config names `LlavaForConditionalGeneration`, which the model list refuses: no
/// type serves the name yet.
#[test]
fn llava_is_refused_until_its_root_exists() {
    match Decoder::<host::Storage>::from_checkpoint(
        &LLAVA_1_5_7B.checkpoint(),
        decoder::Options::new(),
    ) {
        Err(Error::Unsupported { name, reason }) => {
            assert_eq!(name, "LlavaForConditionalGeneration");
            assert_eq!(reason, "no model type is implemented");
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("expected unsupported architecture"),
    }
}
