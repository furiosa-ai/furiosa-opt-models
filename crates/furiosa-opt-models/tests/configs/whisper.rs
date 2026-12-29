//! Each Whisper model parses its own published config alone.

use std::io;

use furiosa_opt_kernels::models::encoder_decoder::whisper::Model;
use furiosa_opt_kernels::ops::attention::geometry::{Heads, Hidden, Vocabulary};
use furiosa_opt_kernels::ops::pointwise::activation::Gelu;
use furiosa_opt_kernels::ops::swiglu::Intermediate;
use furiosa_opt_std::prelude::*;
use serde_json::{Value, json};

use super::{Published, accepts, refuses_by_difference};

const WHISPER_TINY: Published = Published::new(
    "openai/whisper-tiny",
    "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
);
const WHISPER_TINY_EN: Published = Published::new(
    "openai/whisper-tiny.en",
    "87c7102498dcde7456f24cfd30239ca606ed9063",
);

axes![Mels = 80, Frames = 1500, Positions = 448];

/// The published model over `V` tokens.
type Tiny<const V: usize> = Model<
    Vocabulary<V>,
    Hidden<384>,
    Mels,
    Frames,
    Positions,
    Intermediate<1536>,
    Intermediate<1536>,
    Heads<6>,
    Heads<6>,
    Gelu,
    4,
    4,
>;

/// Every published checkpoint and the parser of its model.
const MODELS: [(Published, fn(&Value) -> io::Result<()>); 2] = [
    (WHISPER_TINY, accepts::<Tiny<51865>>),
    (WHISPER_TINY_EN, accepts::<Tiny<51864>>),
];

/// Each model parses its published checkpoint's config, and the other refuses it by a field they
/// differ in, with both values: one model serves each published checkpoint.
#[test]
fn each_model_reads_its_published_config_alone() {
    let configs: Vec<Value> = MODELS
        .iter()
        .map(|(published, _)| published.config())
        .collect();
    for (served, document) in configs.iter().enumerate() {
        for (model, (published, parse)) in MODELS.iter().enumerate() {
            match (model == served, parse(document)) {
                (true, Ok(())) => {}
                (false, Err(error)) if error.kind() == io::ErrorKind::InvalidData => {
                    refuses_by_difference(&error, document, &configs[model]);
                }
                (_, parsed) => panic!("{published:?}'s model on config {served}: {parsed:?}"),
            }
        }
    }
}

/// A config the model does not serve is refused, each case by its kind and reason.
#[test]
fn refuses_what_the_model_does_not_hold() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = WHISPER_TINY.config();
    let cases = [
        (
            "model_type",
            json!("t5"),
            InvalidData,
            "model_type: t5, the model is whisper",
        ),
        (
            "d_model",
            json!(512),
            InvalidData,
            "d_model: 512, the model holds 384",
        ),
        (
            "encoder_layers",
            json!(6),
            InvalidData,
            "encoder_layers: 6, the model holds 4",
        ),
        (
            "decoder_layers",
            json!(6),
            InvalidData,
            "decoder_layers: 6, the model holds 4",
        ),
        (
            "encoder_attention_heads",
            json!(8),
            InvalidData,
            "encoder_attention_heads: 8, the model holds 6",
        ),
        (
            "decoder_attention_heads",
            json!(8),
            InvalidData,
            "decoder_attention_heads: 8, the model holds 6",
        ),
        (
            "encoder_ffn_dim",
            json!(2048),
            InvalidData,
            "encoder_ffn_dim: 2048, the model holds 1536",
        ),
        (
            "decoder_ffn_dim",
            json!(2048),
            InvalidData,
            "decoder_ffn_dim: 2048, the model holds 1536",
        ),
        (
            "num_mel_bins",
            json!(128),
            InvalidData,
            "num_mel_bins: 128, the model holds 80",
        ),
        (
            "max_source_positions",
            json!(3000),
            InvalidData,
            "max_source_positions: 3000, the model holds 1500",
        ),
        (
            "max_target_positions",
            json!(896),
            InvalidData,
            "max_target_positions: 896, the model holds 448",
        ),
        (
            "vocab_size",
            json!(51866),
            InvalidData,
            "vocab_size: 51866, the model holds 51865",
        ),
        (
            "tie_word_embeddings",
            json!(false),
            InvalidData,
            "tie_word_embeddings: false, the model ties: true",
        ),
        (
            "activation_function",
            json!("relu"),
            Unsupported,
            "activation_function: Whisper's feed-forward is GELU",
        ),
        (
            "scale_embedding",
            json!(true),
            Unsupported,
            "scale_embedding: Whisper embeds tokens unscaled",
        ),
    ];
    for (key, value, kind, reason) in cases {
        let mut document = published.clone();
        document[key] = value;
        let error = accepts::<Tiny<51865>>(&document).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{key}");
    }
}
