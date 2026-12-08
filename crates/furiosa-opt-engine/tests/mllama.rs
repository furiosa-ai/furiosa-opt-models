//! The model list refuses Mllama's published checkpoint until a type serves its architecture. The
//! size reads its published config and refuses what it does not hold.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::io;

use furiosa_opt_engine::{LoadError, LoadOptions};
use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::vision_language::mllama;
use serde_json::{Value, json};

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
    match LoadOptions::new().parse(&MLLAMA_11B.checkpoint()) {
        Err(LoadError::Unsupported { name, reason }) => {
            assert_eq!(name, "MllamaForConditionalGeneration");
            assert_eq!(reason, "no model type is implemented");
        }
        other => panic!("{other:?}"),
    }
}

// # The size by its published config

/// The size parses its published checkpoint's config.
#[test]
fn size_reads_its_published_config() {
    mllama::Size::<"11B">::parse(&MLLAMA_11B.config()).unwrap();
}

/// A config the size does not serve is refused, each case by its kind and reason, which names a
/// nested key by its dotted path.
#[test]
fn refuses_what_the_size_does_not_hold() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = MLLAMA_11B.config();
    let cases: [(&[&str], Value, io::ErrorKind, &str); 37] = [
        (
            &["model_type"],
            json!("llava"),
            Unsupported,
            r#"model_type: found "llava", compiled "mllama""#,
        ),
        (
            &["image_token_index"],
            json!(128257),
            Unsupported,
            "image_token_index: found 128257, compiled 128256",
        ),
        (
            &["text_config", "model_type"],
            json!("llama"),
            Unsupported,
            r#"text_config.model_type: found "llama", compiled "mllama_text_model""#,
        ),
        (
            &["text_config", "hidden_size"],
            json!(8192),
            Unsupported,
            "text_config.hidden_size: found 8192, compiled 4096",
        ),
        (
            &["text_config", "intermediate_size"],
            json!(28672),
            Unsupported,
            "text_config.intermediate_size: found 28672, compiled 14336",
        ),
        (
            &["text_config", "num_hidden_layers"],
            json!(100),
            Unsupported,
            "text_config.num_hidden_layers: found 100, compiled 40",
        ),
        (
            &["text_config", "num_attention_heads"],
            json!(64),
            Unsupported,
            "text_config.num_attention_heads: found 64, compiled 32",
        ),
        (
            &["text_config", "num_key_value_heads"],
            json!(16),
            Unsupported,
            "text_config.num_key_value_heads: found 16, compiled 8",
        ),
        (
            &["text_config", "vocab_size"],
            json!(128264),
            Unsupported,
            "text_config.vocab_size: found 128264, compiled 128256",
        ),
        (
            &["text_config", "cross_attention_layers"],
            json!([3, 8, 13, 18]),
            Unsupported,
            "text_config.cross_attention_layers: found [3, 8, 13, 18], \
             compiled [3, 8, 13, 18, 23, 28, 33, 38]",
        ),
        (
            &["text_config", "rms_norm_eps"],
            json!(1e-6),
            Unsupported,
            "text_config.rms_norm_eps: found 1e-6, compiled 1e-5",
        ),
        (
            &["text_config", "rope_theta"],
            json!(10000.0),
            Unsupported,
            "text_config.rope_theta: found 10000.0, compiled 500000.0",
        ),
        (
            &["text_config", "rope_scaling", "factor"],
            json!(16.0),
            Unsupported,
            "text_config.rope_scaling.factor: found 16.0, compiled 8.0",
        ),
        (
            &["text_config", "rope_scaling", "rope_type"],
            json!("linear"),
            Unsupported,
            "text_config.rope_scaling: the text model rotates with Llama 3's frequencies",
        ),
        (
            &["text_config", "tie_word_embeddings"],
            json!(true),
            Unsupported,
            "text_config.tie_word_embeddings: found true, compiled false",
        ),
        (
            &["text_config", "max_position_embeddings"],
            json!(262144),
            Unsupported,
            "text_config.max_position_embeddings: found 262144, compiled maximum 131072",
        ),
        (
            &["text_config", "hidden_act"],
            json!("gelu"),
            Unsupported,
            r#"text_config.hidden_act: found "gelu", compiled "silu""#,
        ),
        (
            &["text_config", "rope_scaling", "high_freq_factor"],
            json!(2.0),
            Unsupported,
            "text_config.rope_scaling.high_freq_factor: found 2.0, compiled 4.0",
        ),
        (
            &["text_config", "rope_scaling", "low_freq_factor"],
            json!(2.0),
            Unsupported,
            "text_config.rope_scaling.low_freq_factor: found 2.0, compiled 1.0",
        ),
        (
            &[
                "text_config",
                "rope_scaling",
                "original_max_position_embeddings",
            ],
            json!(4096),
            Unsupported,
            "text_config.rope_scaling.original_max_position_embeddings: found 4096, compiled 8192",
        ),
        (
            &["text_config", "rope_scaling"],
            json!(null),
            Unsupported,
            "text_config.rope_scaling: the text model rotates with Llama 3's frequencies",
        ),
        (
            &["text_config", "rope_parameters"],
            json!({"rope_type": "linear"}),
            InvalidData,
            "text_config: missing field `factor`",
        ),
        (
            &["vision_config", "model_type"],
            json!("clip_vision_model"),
            Unsupported,
            "vision_config.model_type: found \"clip_vision_model\", \
             compiled \"mllama_vision_model\"",
        ),
        (
            &["vision_config", "hidden_size"],
            json!(1024),
            Unsupported,
            "vision_config.hidden_size: found 1024, compiled 1280",
        ),
        (
            &["vision_config", "intermediate_size"],
            json!(4096),
            Unsupported,
            "vision_config.intermediate_size: found 4096, compiled 5120",
        ),
        (
            &["vision_config", "attention_heads"],
            json!(8),
            Unsupported,
            "vision_config.attention_heads: found 8, compiled 16",
        ),
        (
            &["vision_config", "num_hidden_layers"],
            json!(24),
            Unsupported,
            "vision_config.num_hidden_layers: found 24, compiled 32",
        ),
        (
            &["vision_config", "num_global_layers"],
            json!(4),
            Unsupported,
            "vision_config.num_global_layers: found 4, compiled 8",
        ),
        (
            &["vision_config", "image_size"],
            json!(448),
            Unsupported,
            "vision_config.image_size: found 448, compiled 560",
        ),
        (
            &["vision_config", "patch_size"],
            json!(16),
            Unsupported,
            "vision_config.patch_size: found 16, compiled 14",
        ),
        (
            &["vision_config", "num_channels"],
            json!(1),
            Unsupported,
            "vision_config.num_channels: found 1, compiled 3",
        ),
        (
            &["vision_config", "max_num_tiles"],
            json!(8),
            Unsupported,
            "vision_config.max_num_tiles: found 8, compiled 4",
        ),
        (
            &["vision_config", "vision_output_dim"],
            json!(5120),
            Unsupported,
            "vision_config.vision_output_dim: found 5120, compiled 7680",
        ),
        (
            &["vision_config", "norm_eps"],
            json!(1e-6),
            Unsupported,
            "vision_config.norm_eps: found 1e-6, compiled 1e-5",
        ),
        (
            &["vision_config", "intermediate_layers_indices"],
            json!([3, 7, 15, 23]),
            Unsupported,
            "vision_config.intermediate_layers_indices: found [3, 7, 15, 23], \
             compiled [3, 7, 15, 23, 30]",
        ),
        (
            &["vision_config", "supported_aspect_ratios"],
            json!([[1, 1], [2, 2]]),
            Unsupported,
            "vision_config.supported_aspect_ratios: found [[1, 1], [2, 2]], \
             compiled [[1, 1], [1, 2], [1, 3], [1, 4], [2, 1], [2, 2], [3, 1], [4, 1]]",
        ),
        (
            &["vision_config", "hidden_act"],
            json!("quick_gelu"),
            Unsupported,
            r#"vision_config.hidden_act: found "quick_gelu", compiled "gelu""#,
        ),
    ];
    for (path, value, kind, reason) in cases {
        let mut document = published.clone();
        let (key, parents) = path.split_last().unwrap();
        let parent = parents
            .iter()
            .fold(&mut document, |part, key| &mut part[*key]);
        parent[*key] = value;
        let name = path.join(".");
        let error = mllama::Size::<"11B">::parse(&document)
            .map(drop)
            .unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{name}");
    }
}
