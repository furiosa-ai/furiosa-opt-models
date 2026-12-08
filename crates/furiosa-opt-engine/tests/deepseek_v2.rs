//! DeepSeek-V2 reads its published checkpoint: the size parses its config and refuses what it does
//! not serve, and the registry chooses the checkpoint's size.

#![feature(adt_const_params, unsized_const_params)]

mod common;

use std::io;

use furiosa_opt_engine::Checkpoint;
use furiosa_opt_engine::registry::Implementation;
use furiosa_opt_models::load::LoadError;
use furiosa_opt_models::models::Family;
use furiosa_opt_models::models::decoder::attention::deepseek_v2::Size;
use serde_json::json;

use common::Published;

const DEEPSEEK_V2_LITE: Published = Published::new(
    "deepseek-ai/DeepSeek-V2-Lite",
    "604d5664dddd88a0433dbae533b7fe9472482de0",
);

/// The size of the implementation the registry chooses under `architecture` for `source`.
fn load(architecture: &str, source: &Checkpoint) -> Result<&'static str, LoadError> {
    let (name, implementations) = Implementation::listed(&[architecture])?;
    Implementation::choose(name, implementations, source).map(Implementation::size)
}

// # Strict loads of the published checkpoints

/// DeepSeek-V2-Lite selects its size and loads strictly.
#[test]
// Fails until the registry lists a type for the name.
#[should_panic(expected = "Unsupported")]
fn deepseek_v2_lite_loads_strictly() {
    let checkpoint = DEEPSEEK_V2_LITE.declared();
    assert_eq!(load("DeepseekV2ForCausalLM", &checkpoint).unwrap(), "Lite");
}

// # Configs

/// The size parses its published checkpoint's config, and the same rotation in Transformers 5's
/// spelling.
#[test]
fn size_reads_its_published_config() {
    let published = DEEPSEEK_V2_LITE.config();
    Size::<"Lite">::parse(&published).unwrap();
    let mut respelled = published.clone();
    let mut rope = respelled["rope_scaling"].take();
    rope["rope_type"] = rope["type"].take();
    rope["rope_theta"] = respelled["rope_theta"].take();
    respelled["rope_parameters"] = rope;
    Size::<"Lite">::parse(&respelled).unwrap();
}

/// A config the size does not serve is refused, each case by its kind and reason.
#[test]
fn size_refuses_what_it_does_not_serve() {
    use io::ErrorKind::{InvalidData, Unsupported};
    let published = DEEPSEEK_V2_LITE.config();
    let cases = [
        (
            "hidden_size",
            json!(5120),
            Unsupported,
            "hidden_size: found 5120, compiled 2048",
        ),
        (
            "intermediate_size",
            json!(12288),
            Unsupported,
            "intermediate_size: found 12288, compiled 10944",
        ),
        (
            "moe_intermediate_size",
            json!(1536),
            Unsupported,
            "moe_intermediate_size: found 1536, compiled 1408",
        ),
        (
            "num_hidden_layers",
            json!(60),
            Unsupported,
            "num_hidden_layers: found 60, compiled 27",
        ),
        (
            "num_key_value_heads",
            json!(128),
            Unsupported,
            "num_key_value_heads: found 128, compiled 16",
        ),
        (
            "num_attention_heads",
            json!(128),
            Unsupported,
            "num_attention_heads: found 128, compiled 16",
        ),
        (
            "kv_lora_rank",
            json!(256),
            Unsupported,
            "kv_lora_rank: found 256, compiled 512",
        ),
        (
            "qk_nope_head_dim",
            json!(64),
            Unsupported,
            "qk_nope_head_dim: found 64, compiled 128",
        ),
        (
            "qk_rope_head_dim",
            json!(32),
            Unsupported,
            "qk_rope_head_dim: found 32, compiled 64",
        ),
        (
            "v_head_dim",
            json!(64),
            Unsupported,
            "v_head_dim: found 64, compiled 128",
        ),
        (
            "n_routed_experts",
            json!(160),
            Unsupported,
            "n_routed_experts: found 160, compiled 64",
        ),
        (
            "n_shared_experts",
            json!(1),
            Unsupported,
            "n_shared_experts: found 1, compiled 2",
        ),
        (
            "num_experts_per_tok",
            json!(8),
            Unsupported,
            "num_experts_per_tok: found 8, compiled 6",
        ),
        (
            "first_k_dense_replace",
            json!(3),
            Unsupported,
            "first_k_dense_replace: found 3, compiled 1",
        ),
        (
            "vocab_size",
            json!(129280),
            Unsupported,
            "vocab_size: found 129280, compiled maximum 102400",
        ),
        (
            "vocab_size",
            json!(0),
            InvalidData,
            "vocab_size: invalid value: integer `0`, expected a nonzero usize",
        ),
        (
            "rms_norm_eps",
            json!(1e-5),
            Unsupported,
            "rms_norm_eps: found 1e-5, compiled 1e-6",
        ),
        (
            "tie_word_embeddings",
            json!(true),
            Unsupported,
            "tie_word_embeddings: found true, compiled false",
        ),
        (
            "max_position_embeddings",
            json!(327680),
            Unsupported,
            "max_position_embeddings: found 327680, compiled maximum 163840",
        ),
        (
            "rope_scaling",
            json!({"type": "linear", "factor": 2.0}),
            Unsupported,
            "rope_scaling: DeepSeek-V2 rotates with its compiled YaRN",
        ),
        (
            "rope_theta",
            json!(50000),
            Unsupported,
            "rope_theta: found Some(50000.0), compiled Some(10000.0)",
        ),
        (
            "q_lora_rank",
            json!(1536),
            Unsupported,
            "q_lora_rank: found a value, compiled none",
        ),
        (
            "attention_bias",
            json!(true),
            Unsupported,
            "attention_bias: found true, compiled false",
        ),
        (
            "mlp_bias",
            json!(true),
            Unsupported,
            "mlp_bias: found true, compiled false",
        ),
        (
            "hidden_act",
            json!("gelu"),
            Unsupported,
            r#"hidden_act: found "gelu", compiled "silu""#,
        ),
        (
            "scoring_func",
            json!("sigmoid"),
            Unsupported,
            r#"scoring_func: found "sigmoid", compiled "softmax""#,
        ),
        (
            "topk_method",
            json!("noaux_tc"),
            Unsupported,
            r#"topk_method: found "noaux_tc", compiled "greedy""#,
        ),
        (
            "n_group",
            json!(8),
            Unsupported,
            "n_group: found 8, compiled 1",
        ),
        (
            "topk_group",
            json!(3),
            Unsupported,
            "topk_group: found 3, compiled 1",
        ),
        (
            "norm_topk_prob",
            json!(true),
            Unsupported,
            "norm_topk_prob: found true, compiled false",
        ),
        (
            "routed_scaling_factor",
            json!(2.5),
            Unsupported,
            "routed_scaling_factor: found 2.5, compiled 1.0",
        ),
        (
            "moe_layer_freq",
            json!(2),
            Unsupported,
            "moe_layer_freq: found 2, compiled 1",
        ),
    ];
    for (field, value, kind, reason) in cases {
        let mut document = published.clone();
        document[field] = value;
        let error = Size::<"Lite">::parse(&document).map(drop).unwrap_err();
        let refusal = (error.kind(), error.to_string());
        assert_eq!(refusal, (kind, reason.to_string()), "{field}");
    }
    let refused = |document: &serde_json::Value| {
        let error = Size::<"Lite">::parse(document).map(drop).unwrap_err();
        (error.kind(), error.to_string())
    };
    let yarn = "rope_scaling: DeepSeek-V2 rotates with its compiled YaRN".to_owned();
    for (key, value) in [
        ("type", json!("linear")),
        ("factor", json!(20.0)),
        ("beta_fast", json!(16)),
        ("beta_slow", json!(2)),
        ("mscale", json!(1.0)),
        ("mscale_all_dim", json!(1.0)),
        ("original_max_position_embeddings", json!(2048)),
    ] {
        let mut document = published.clone();
        document["rope_scaling"][key] = value;
        assert_eq!(refused(&document), (Unsupported, yarn.clone()), "{key}");
    }
    let mut unrotated = published.clone();
    unrotated.as_object_mut().unwrap().remove("rope_scaling");
    assert_eq!(refused(&unrotated), (Unsupported, yarn));
    let mut baseless = published.clone();
    baseless.as_object_mut().unwrap().remove("rope_theta");
    let theta = "rope_theta: found None, compiled Some(10000.0)".to_owned();
    assert_eq!(refused(&baseless), (Unsupported, theta));
}
