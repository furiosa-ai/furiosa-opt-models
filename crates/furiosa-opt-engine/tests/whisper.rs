//! The model list refuses Whisper's published checkpoint until a type serves its architecture.
//! Each size reads its own published config alone.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::io;

use furiosa_opt_engine::{LoadError, LoadOptions};
use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::encoder_decoder::whisper;
use serde_json::{Value, json};

use common::{Published, parse, refuses_by_difference};

const WHISPER_TINY: Published = Published::new(
    "openai/whisper-tiny",
    "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
);
const WHISPER_TINY_EN: Published = Published::new(
    "openai/whisper-tiny.en",
    "87c7102498dcde7456f24cfd30239ca606ed9063",
);

// # The published checkpoint

/// Whisper-tiny's config names `WhisperForConditionalGeneration`, which the model list refuses: no
/// type serves the name yet.
#[test]
fn whisper_is_refused_until_its_root_exists() {
    match LoadOptions::new().parse(&WHISPER_TINY.checkpoint()) {
        Err(LoadError::Unsupported { name, reason }) => {
            assert_eq!(name, "WhisperForConditionalGeneration");
            assert_eq!(reason, "no model type is implemented");
        }
        other => panic!("{other:?}"),
    }
}

// # Sizes by their published configs

/// Every published size: its checkpoint and its parser.
const SIZES: [(Published, fn(&Value) -> io::Result<()>); 2] = [
    (WHISPER_TINY, parse::<whisper::Size<"tiny">>),
    (WHISPER_TINY_EN, parse::<whisper::Size<"tiny.en">>),
];

/// Each size parses its published checkpoint's config, and the other size refuses it by a field
/// they differ in, with both values: one size serves each published checkpoint.
#[test]
fn each_size_reads_its_published_config_alone() {
    let configs: Vec<Value> = SIZES
        .iter()
        .map(|(published, _)| published.config())
        .collect();
    for (served, document) in configs.iter().enumerate() {
        for (size, (published, parse)) in SIZES.iter().enumerate() {
            match (size == served, parse(document)) {
                (true, Ok(())) => {}
                (false, Err(error)) if error.kind() == io::ErrorKind::Unsupported => {
                    refuses_by_difference(&error, document, &configs[size]);
                }
                (_, parsed) => panic!("{published:?}'s size on config {served}: {parsed:?}"),
            }
        }
    }
}

/// A config the tiny size does not serve is refused, each case by its kind and reason.
#[test]
fn refuses_what_the_size_does_not_hold() {
    use io::ErrorKind::Unsupported;
    let published = WHISPER_TINY.config();
    let cases = [
        (
            "model_type",
            json!("t5"),
            Unsupported,
            r#"model_type: found "t5", compiled "whisper""#,
        ),
        (
            "d_model",
            json!(512),
            Unsupported,
            "d_model: found 512, compiled 384",
        ),
        (
            "encoder_layers",
            json!(6),
            Unsupported,
            "encoder_layers: found 6, compiled 4",
        ),
        (
            "decoder_layers",
            json!(6),
            Unsupported,
            "decoder_layers: found 6, compiled 4",
        ),
        (
            "encoder_attention_heads",
            json!(8),
            Unsupported,
            "encoder_attention_heads: found 8, compiled 6",
        ),
        (
            "decoder_attention_heads",
            json!(8),
            Unsupported,
            "decoder_attention_heads: found 8, compiled 6",
        ),
        (
            "encoder_ffn_dim",
            json!(2048),
            Unsupported,
            "encoder_ffn_dim: found 2048, compiled 1536",
        ),
        (
            "decoder_ffn_dim",
            json!(2048),
            Unsupported,
            "decoder_ffn_dim: found 2048, compiled 1536",
        ),
        (
            "num_mel_bins",
            json!(128),
            Unsupported,
            "num_mel_bins: found 128, compiled 80",
        ),
        (
            "max_source_positions",
            json!(3000),
            Unsupported,
            "max_source_positions: found 3000, compiled 1500",
        ),
        (
            "max_target_positions",
            json!(896),
            Unsupported,
            "max_target_positions: found 896, compiled 448",
        ),
        (
            "vocab_size",
            json!(51866),
            Unsupported,
            "vocab_size: found 51866, compiled 51865",
        ),
        (
            "tie_word_embeddings",
            json!(false),
            Unsupported,
            "tie_word_embeddings: found false, compiled true",
        ),
        (
            "activation_function",
            json!("relu"),
            Unsupported,
            r#"activation_function: found "relu", compiled "gelu""#,
        ),
        (
            "scale_embedding",
            json!(true),
            Unsupported,
            "scale_embedding: found true, compiled false",
        ),
    ];
    for (key, value, kind, reason) in cases {
        let mut document = published.clone();
        document[key] = value;
        let error = whisper::Size::<"tiny">::parse(&document)
            .map(drop)
            .unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{key}");
    }
}
