//! Check the served geometry, attention pattern and the compressed-tensors encoding.

use crate::config::{Family, compiled};
use furiosa_opt_kernels::models::decoder::exaone_moe::{DEPTH, EPSILON, THETA, WINDOW};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io;

/// The four-chip 236B-A23B composition.
pub struct Size;

impl Family for Size {
    type Hf = Config;
    fn narrow(config: Config) -> io::Result<Self> {
        Self::try_from(config)
    }
}

#[derive(Deserialize)]
pub struct Config {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    hidden_act: String,
    tie_word_embeddings: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    sliding_window: usize,
    sliding_window_pattern: String,
    layer_types: Vec<String>,
    max_position_embeddings: usize,
    rope_parameters: Rope,
    is_moe_layer: Vec<bool>,
    first_k_dense_replace: usize,
    num_shared_experts: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    n_group: usize,
    topk_group: usize,
    scoring_func: String,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    quantization_config: Value,
}

#[derive(Deserialize)]
struct Rope {
    rope_type: String,
    rope_theta: f32,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
}

impl TryFrom<Config> for Size {
    type Error = io::Error;
    fn try_from(c: Config) -> io::Result<Self> {
        for (name, actual, expected) in [
            ("hidden_size", c.hidden_size, 6144),
            ("intermediate_size", c.intermediate_size, 18432),
            ("num_hidden_layers", c.num_hidden_layers, DEPTH),
            ("num_attention_heads", c.num_attention_heads, 64),
            ("num_key_value_heads", c.num_key_value_heads, 8),
            ("head_dim", c.head_dim, 128),
            ("vocab_size", c.vocab_size, 153600),
            ("max_position_embeddings", c.max_position_embeddings, 262144),
            ("sliding_window", c.sliding_window, WINDOW),
            ("first_k_dense_replace", c.first_k_dense_replace, 1),
            ("num_shared_experts", c.num_shared_experts, 1),
            ("num_experts", c.num_experts, 128),
            ("num_experts_per_tok", c.num_experts_per_tok, 8),
            ("moe_intermediate_size", c.moe_intermediate_size, 2048),
            ("n_group", c.n_group, 1),
            ("topk_group", c.topk_group, 1),
        ] {
            compiled(name, actual, expected)?;
        }
        for (name, actual, expected) in [
            ("model_type", c.model_type.as_str(), "exaone_moe"),
            ("hidden_act", &c.hidden_act, "silu"),
            ("scoring_func", &c.scoring_func, "sigmoid"),
            ("sliding_window_pattern", &c.sliding_window_pattern, "LLLG"),
            ("rope_type", &c.rope_parameters.rope_type, "default"),
        ] {
            compiled(name, actual, expected)?;
        }
        compiled("rope_theta", c.rope_parameters.rope_theta, THETA)?;
        compiled(
            "partial_rotary_factor",
            c.rope_parameters.partial_rotary_factor.unwrap_or(1.),
            1.,
        )?;
        compiled(
            "rms_norm_eps",
            c.rms_norm_eps,
            f32::from_bits(EPSILON as u32),
        )?;
        compiled("routed_scaling_factor", c.routed_scaling_factor, 2.5)?;
        compiled("norm_topk_prob", c.norm_topk_prob, true)?;
        compiled("tie_word_embeddings", c.tie_word_embeddings, false)?;
        compiled("attention_bias", c.attention_bias, false)?;
        compiled("mlp_bias", c.mlp_bias, false)?;
        compiled(
            "layer_types",
            c.layer_types,
            (0..DEPTH)
                .map(|i| {
                    if i % 4 == 3 {
                        "full_attention".into()
                    } else {
                        "sliding_attention".into()
                    }
                })
                .collect(),
        )?;
        compiled(
            "is_moe_layer",
            c.is_moe_layer,
            (0..DEPTH).map(|i| i != 0).collect(),
        )?;
        let q = &c.quantization_config;
        let group = &q["config_groups"]["group_0"];
        let weight = &group["weights"];
        for (field, value, expected) in [
            (
                "quant_method",
                &q["quant_method"],
                json!("compressed-tensors"),
            ),
            ("format", &q["format"], json!("nvfp4-pack-quantized")),
            (
                "quantization_status",
                &q["quantization_status"],
                json!("compressed"),
            ),
            ("kv_cache_scheme", &q["kv_cache_scheme"], Value::Null),
            (
                "ignore",
                &q["ignore"],
                json!([
                    "lm_head",
                    "re:.*mlp.gate$",
                    "re:.*self_attn.*",
                    "re:.*shared_experts.*",
                    r"re:^mtp\.",
                    "re:.*embed.*",
                    "model.layers.0.mlp.gate_proj",
                    "model.layers.0.mlp.up_proj",
                    "model.layers.0.mlp.down_proj"
                ]),
            ),
            (
                "config_groups.group_0.format",
                &group["format"],
                json!("nvfp4-pack-quantized"),
            ),
            (
                "targets",
                &group["targets"],
                json!(["Linear", "ExaoneMoeExperts"]),
            ),
            (
                "input_activations",
                &group["input_activations"],
                Value::Null,
            ),
            (
                "output_activations",
                &group["output_activations"],
                Value::Null,
            ),
            ("group_size", &weight["group_size"], json!(16)),
            ("num_bits", &weight["num_bits"], json!(4)),
            ("strategy", &weight["strategy"], json!("tensor_group")),
            ("symmetric", &weight["symmetric"], json!(true)),
            ("dynamic", &weight["dynamic"], json!(false)),
            ("type", &weight["type"], json!("float")),
            ("actorder", &weight["actorder"], Value::Null),
            ("block_structure", &weight["block_structure"], Value::Null),
        ] {
            compiled(field, value, &expected)?;
        }
        compiled(
            "config_groups",
            q["config_groups"].as_object().map(|g| g.len()),
            Some(1),
        )?;
        Ok(Size)
    }
}
