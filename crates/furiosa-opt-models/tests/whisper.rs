//! The model list refuses Whisper's published checkpoint until a type serves its architecture.

mod common;

use furiosa_opt_models::{Decoder, Error, decoder, host};

use common::Published;

const WHISPER_TINY: Published = Published::new(
    "openai/whisper-tiny",
    "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
);

// # The published checkpoint

/// Whisper-tiny's config names `WhisperForConditionalGeneration`, which the model list refuses: no
/// type serves the name yet.
#[test]
fn whisper_is_refused_until_its_root_exists() {
    match Decoder::<host::Storage>::from_checkpoint(
        &WHISPER_TINY.checkpoint(),
        decoder::Options::new(),
    ) {
        Err(Error::Unsupported { name, reason }) => {
            assert_eq!(name, "WhisperForConditionalGeneration");
            assert_eq!(reason, "no model type is implemented");
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("expected unsupported architecture"),
    }
}
