//! The model list refuses the published T5 and mT5 checkpoints until a type serves their
//! architectures.

mod common;

use furiosa_opt_models::{Decoder, Error, decoder, host};

use common::Published;

const T5_SMALL: Published = Published::new(
    "google-t5/t5-small",
    "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
);
const T5_V1_1_SMALL: Published = Published::new(
    "google/t5-v1_1-small",
    "8a88af75516269158a3aa488d1abdfd3d5e4ee49",
);
const MT5_SMALL: Published = Published::new(
    "google/mt5-small",
    "73fb5dbe4756edadc8fbe8c769b0a109493acf7a",
);

// # The published checkpoints

/// Assert that `parsed` is the model list's refusal of `architecture`, a name no type serves yet.
fn assert_refused(parsed: Result<Decoder<host::Storage>, Error>, architecture: &str) {
    match parsed {
        Err(Error::Unsupported { name, reason }) => {
            assert_eq!(name, architecture);
            assert_eq!(reason, "no model type is implemented");
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("expected unsupported architecture"),
    }
}

/// T5-small (v1.0) and T5 v1.1-small name `T5ForConditionalGeneration`, which the model list
/// refuses: no type serves the name yet.
#[test]
fn t5_is_refused_until_its_root_exists() {
    for published in [T5_SMALL, T5_V1_1_SMALL] {
        let parsed = Decoder::<host::Storage>::from_checkpoint(
            &published.checkpoint(),
            decoder::Options::new(),
        );
        assert_refused(parsed, "T5ForConditionalGeneration");
    }
}

/// mT5-small names `MT5ForConditionalGeneration`, which the model list refuses: no type serves the
/// name yet.
#[test]
fn mt5_is_refused_until_its_root_exists() {
    let parsed =
        Decoder::<host::Storage>::from_checkpoint(&MT5_SMALL.checkpoint(), decoder::Options::new());
    assert_refused(parsed, "MT5ForConditionalGeneration");
}

/// Choosing `T5EncoderModel` for a conditional checkpoint's encoder is refused: no type serves the
/// name yet.
#[test]
fn t5_encoder_is_refused_until_its_root_exists() {
    let options = decoder::Options::new().architecture("T5EncoderModel");
    let parsed = Decoder::<host::Storage>::from_checkpoint(&T5_V1_1_SMALL.checkpoint(), options);
    assert_refused(parsed, "T5EncoderModel");
}
