//! The model list refuses LLaVA's published checkpoint until a type serves its architecture. The
//! size reads its published config and refuses what it does not hold.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::io;

use furiosa_opt_engine::{LoadError, LoadOptions};
use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::vision_language::llava;
use serde_json::{Value, json};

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
    match LoadOptions::new().parse(&LLAVA_1_5_7B.checkpoint()) {
        Err(LoadError::Unsupported { name, reason }) => {
            assert_eq!(name, "LlavaForConditionalGeneration");
            assert_eq!(reason, "no model type is implemented");
        }
        other => panic!("{other:?}"),
    }
}

// # The size by its published config

/// The size parses its published checkpoint's config.
#[test]
fn size_reads_its_published_config() {
    llava::Size::<"1.5-7b">::parse(&LLAVA_1_5_7B.config()).unwrap();
}

/// A config the size does not serve is refused, each case by its kind and reason, which names a
/// nested key by its dotted path.
#[test]
fn refuses_what_the_size_does_not_hold() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = LLAVA_1_5_7B.config();
    let cases: [(&[&str], Value, io::ErrorKind, &str); 35] = [
        (
            &["model_type"],
            json!("llava_next"),
            Unsupported,
            r#"model_type: found "llava_next", compiled "llava""#,
        ),
        (
            &["image_token_index"],
            json!(32001),
            Unsupported,
            "image_token_index: found 32001, compiled 32000",
        ),
        (
            &["vision_feature_layer"],
            json!(-1),
            Unsupported,
            "vision_feature_layer: found -1, compiled -2",
        ),
        (
            &["vision_feature_select_strategy"],
            json!("full"),
            Unsupported,
            r#"vision_feature_select_strategy: found "full", compiled "default""#,
        ),
        (
            &["projector_hidden_act"],
            json!("silu"),
            Unsupported,
            r#"projector_hidden_act: found "silu", compiled "gelu""#,
        ),
        (
            &["multimodal_projector_bias"],
            json!(false),
            Unsupported,
            "multimodal_projector_bias: found false, compiled true",
        ),
        (
            &["tie_word_embeddings"],
            json!(true),
            Unsupported,
            "tie_word_embeddings: found true, compiled false",
        ),
        (
            &["text_config", "model_type"],
            json!("mistral"),
            Unsupported,
            r#"text_config.model_type: found "mistral", compiled "llama""#,
        ),
        (
            &["text_config", "hidden_size"],
            json!(5120),
            Unsupported,
            "text_config.hidden_size: found 5120, compiled 4096",
        ),
        (
            &["text_config", "intermediate_size"],
            json!(13824),
            Unsupported,
            "text_config.intermediate_size: found 13824, compiled 11008",
        ),
        (
            &["text_config", "num_hidden_layers"],
            json!(40),
            Unsupported,
            "text_config.num_hidden_layers: found 40, compiled 32",
        ),
        (
            &["text_config", "num_attention_heads"],
            json!(40),
            Unsupported,
            "text_config.num_attention_heads: found 40, compiled 32",
        ),
        (
            &["text_config", "num_key_value_heads"],
            json!(8),
            Unsupported,
            "text_config.num_key_value_heads: found 8, compiled 32",
        ),
        (
            &["text_config", "head_dim"],
            json!(64),
            Unsupported,
            "text_config.head_dim: found 64, compiled 128",
        ),
        (
            &["text_config", "vocab_size"],
            json!(32128),
            Unsupported,
            "text_config.vocab_size: found 32128, compiled maximum 32064",
        ),
        (
            &["text_config", "vocab_size"],
            json!(0),
            InvalidData,
            "text_config.vocab_size: invalid value: integer `0`, expected a nonzero usize",
        ),
        (
            &["text_config", "rope_parameters"],
            json!({"rope_type": "linear"}),
            Unsupported,
            r#"text_config.rope_parameters.rope_type: found "linear", compiled "default""#,
        ),
        (
            &["text_config", "rms_norm_eps"],
            json!(1e-6),
            Unsupported,
            "text_config.rms_norm_eps: found 1e-6, compiled 1e-5",
        ),
        (
            &["text_config", "rope_theta"],
            json!(1000000.0),
            Unsupported,
            "text_config.rope_theta: found 1000000.0, compiled 10000.0",
        ),
        (
            &["text_config", "tie_word_embeddings"],
            json!(true),
            Unsupported,
            "text_config.tie_word_embeddings: found true, compiled false",
        ),
        (
            &["text_config", "max_position_embeddings"],
            json!(8192),
            Unsupported,
            "text_config.max_position_embeddings: found 8192, compiled maximum 4096",
        ),
        (
            &["text_config", "rope_scaling"],
            json!({"rope_type": "linear", "factor": 2.0}),
            Unsupported,
            "text_config.rope_scaling: found a value, compiled none",
        ),
        (
            &["text_config", "hidden_act"],
            json!("gelu"),
            Unsupported,
            r#"text_config.hidden_act: found "gelu", compiled "silu""#,
        ),
        (
            &["text_config", "attention_bias"],
            json!(true),
            Unsupported,
            "text_config.attention_bias: found true, compiled false",
        ),
        (
            &["text_config", "mlp_bias"],
            json!(true),
            Unsupported,
            "text_config.mlp_bias: found true, compiled false",
        ),
        (
            &["vision_config", "model_type"],
            json!("siglip_vision_model"),
            Unsupported,
            "vision_config.model_type: found \"siglip_vision_model\", \
             compiled \"clip_vision_model\"",
        ),
        (
            &["vision_config", "hidden_size"],
            json!(768),
            Unsupported,
            "vision_config.hidden_size: found 768, compiled 1024",
        ),
        (
            &["vision_config", "intermediate_size"],
            json!(3072),
            Unsupported,
            "vision_config.intermediate_size: found 3072, compiled 4096",
        ),
        (
            &["vision_config", "num_hidden_layers"],
            json!(12),
            Unsupported,
            "vision_config.num_hidden_layers: found 12, compiled 24",
        ),
        (
            &["vision_config", "num_attention_heads"],
            json!(12),
            Unsupported,
            "vision_config.num_attention_heads: found 12, compiled 16",
        ),
        (
            &["vision_config", "image_size"],
            json!(224),
            Unsupported,
            "vision_config.image_size: found 224, compiled 336",
        ),
        (
            &["vision_config", "patch_size"],
            json!(32),
            Unsupported,
            "vision_config.patch_size: found 32, compiled 14",
        ),
        (
            &["vision_config", "num_channels"],
            json!(1),
            Unsupported,
            "vision_config.num_channels: found 1, compiled 3",
        ),
        (
            &["vision_config", "layer_norm_eps"],
            json!(1e-6),
            Unsupported,
            "vision_config.layer_norm_eps: found 1e-6, compiled 1e-5",
        ),
        (
            &["vision_config", "hidden_act"],
            json!("gelu"),
            Unsupported,
            r#"vision_config.hidden_act: found "gelu", compiled "quick_gelu""#,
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
        let error = llava::Size::<"1.5-7b">::parse(&document)
            .map(drop)
            .unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{name}");
    }
}

/// An absent key of the text half holds `LlamaConfig`'s default: without `rms_norm_eps` the text
/// config declares 1e-6, which the size does not hold.
#[test]
fn absent_text_key_holds_llama_default() {
    let mut document = LLAVA_1_5_7B.config();
    let text = document["text_config"].as_object_mut().unwrap();
    text.remove("rms_norm_eps");
    let error = llava::Size::<"1.5-7b">::parse(&document)
        .map(drop)
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::Unsupported, "{error}");
    let reason = "text_config.rms_norm_eps: found 1e-6, compiled 1e-5";
    assert_eq!(error.to_string(), reason);
}
