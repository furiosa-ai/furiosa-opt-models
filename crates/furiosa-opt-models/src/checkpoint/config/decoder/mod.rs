//! What the config of each decoder must declare.
//!
//! - A decoder whose layers all attend alike checks a [`dense::Config`] of its own.
//! - Those of a sliding and a full attention group share the fields and the rotations here.

pub(crate) mod deepseek_v41;
mod dense;
pub(crate) mod gemma4;
pub(crate) mod llama;
pub(crate) mod mistral;
pub(crate) mod mistral3;
pub(crate) mod mistral_nemo;
pub(crate) mod muse_glimmer;
pub(crate) mod qwen3;

use super::{Refusal, fixed};
use serde::Deserialize;

const LAYERS: [&str; 2] = ["sliding_attention", "full_attention"];

/// The fields that decoders of two attention groups read.
#[derive(Deserialize)]
struct Fields {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    rms_norm_eps: f64,
    hidden_activation: String,
    attention_bias: bool,
    tie_word_embeddings: bool,
    layer_types: Vec<String>,
    sliding_window: usize,
    max_position_embeddings: usize,
}

/// What a decoder compiles of [`Fields`].
struct Compiled {
    /// Hidden, intermediate, query, key/value and head sizes, then the vocabulary.
    sizes: [usize; 6],
    layers: usize,
    /// Every how many layers one attends all positions.
    period: usize,
    window: usize,
    positions: usize,
    epsilon: f32,
    activation: &'static str,
    tied: bool,
}

impl Fields {
    fn check(&self, compiled: &Compiled) -> Result<(), Refusal> {
        let [hidden, intermediate, queries, heads, head, vocabulary] = compiled.sizes;
        for (field, found, compiled) in [
            ("hidden_size", self.hidden_size, hidden),
            ("intermediate_size", self.intermediate_size, intermediate),
            ("num_hidden_layers", self.num_hidden_layers, compiled.layers),
            ("num_attention_heads", self.num_attention_heads, queries),
            ("num_key_value_heads", self.num_key_value_heads, heads),
            ("head_dim", self.head_dim, head),
            ("vocab_size", self.vocab_size, vocabulary),
            ("sliding_window", self.sliding_window, compiled.window),
        ] {
            fixed(field, found, compiled)?;
        }
        fixed("rms_norm_eps", self.rms_norm_eps as f32, compiled.epsilon)?;
        let activation = self.hidden_activation.as_str();
        fixed("hidden_activation", activation, compiled.activation)?;
        fixed("attention_bias", self.attention_bias, false)?;
        let tied = self.tie_word_embeddings;
        fixed("tie_word_embeddings", tied, compiled.tied)?;
        let types: Vec<_> = self.layer_types.iter().map(String::as_str).collect();
        let order: Vec<_> = (1..=compiled.layers)
            .map(|layer| LAYERS[usize::from(layer.is_multiple_of(compiled.period))])
            .collect();
        fixed("layer_types", types, order)?;
        match self.max_position_embeddings <= compiled.positions {
            true => Ok(()),
            false => Err(Refusal::Unsupported(format!(
                "max_position_embeddings: found {}, compiled {} at most",
                self.max_position_embeddings, compiled.positions
            ))),
        }
    }
}

/// One group's rotation; a proportional one turns the leading `partial_rotary_factor` of a head by
/// the frequencies of the whole head.
#[derive(Debug, Deserialize, PartialEq)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
    partial_rotary_factor: Option<f64>,
    factor: Option<f64>,
}

impl Rope {
    fn new(kind: &str, theta: f32, fraction: Option<f64>) -> Self {
        Self {
            rope_type: kind.into(),
            rope_theta: f64::from(theta),
            partial_rotary_factor: fraction,
            factor: None,
        }
    }
}

/// What the config of a DeepSeek-V4-Flash checkpoint must declare.
pub(crate) mod deepseek_v4 {
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::checkpoint::config::{Refusal, fixed, parse};
    use furiosa_opt_kernels::models::decoder::deepseek_v4::FLASH;
    use serde::Deserialize;
    use serde_json::Value;

    /// The fields that the decoder compiles.
    #[derive(Deserialize)]
    struct Fields {
        num_hidden_layers: usize,
        num_hash_layers: usize,
        hidden_size: usize,
        num_attention_heads: usize,
        head_dim: usize,
        q_lora_rank: usize,
        o_lora_rank: usize,
        o_groups: usize,
        moe_intermediate_size: usize,
        index_head_dim: usize,
        index_topk: usize,
        num_experts_per_tok: usize,
        n_routed_experts: usize,
        hc_mult: usize,
        sliding_window: usize,
        vocab_size: usize,
        compress_ratios: Vec<usize>,
        expert_dtype: String,
        quantization_config: ExpertBlocks,
    }

    #[derive(Deserialize)]
    struct ExpertBlocks {
        quant_method: String,
        weight_block_size: Option<[usize; 2]>,
    }

    impl Fields {
        /// Refuses a document that does not match the compiled geometry.
        fn check(document: &Value) -> Result<(), Refusal> {
            let fields: Self = parse(document)?;
            for (field, found, compiled) in [
                ("num_hidden_layers", fields.num_hidden_layers, FLASH.layers),
                ("num_hash_layers", fields.num_hash_layers, FLASH.hash_layers),
                ("hidden_size", fields.hidden_size, FLASH.hidden),
                (
                    "num_attention_heads",
                    fields.num_attention_heads,
                    FLASH.heads,
                ),
                ("head_dim", fields.head_dim, FLASH.head_dim),
                ("q_lora_rank", fields.q_lora_rank, FLASH.q_lora),
                ("o_lora_rank", fields.o_lora_rank, FLASH.o_lora),
                ("o_groups", fields.o_groups, FLASH.o_groups),
                (
                    "moe_intermediate_size",
                    fields.moe_intermediate_size,
                    FLASH.moe_inter,
                ),
                (
                    "index_head_dim",
                    fields.index_head_dim,
                    FLASH.index_head_dim,
                ),
                ("index_topk", fields.index_topk, FLASH.index_topk),
                (
                    "num_experts_per_tok",
                    fields.num_experts_per_tok,
                    FLASH.experts_per_tok,
                ),
                ("n_routed_experts", fields.n_routed_experts, FLASH.experts),
                ("hc_mult", fields.hc_mult, FLASH.streams),
                (
                    "sliding_window",
                    fields.sliding_window,
                    FLASH.sliding_window,
                ),
                ("vocab_size", fields.vocab_size, FLASH.vocab),
            ] {
                fixed(field, found, compiled)?;
            }
            let ratios = &fields.compress_ratios;
            if ratios.len() < FLASH.layers {
                return Err(Refusal::Unsupported(format!(
                    "compress_ratios: found {} entries, expected at least {}",
                    ratios.len(),
                    FLASH.layers
                )));
            }
            for (layer, &ratio) in ratios.iter().take(FLASH.layers).enumerate() {
                let compiled = match layer {
                    0 | 1 => 0,
                    _ if layer.is_multiple_of(2) => 4,
                    _ => 128,
                };
                fixed(&format!("compress_ratios[{layer}]"), ratio, compiled)?;
            }
            fixed("expert_dtype", fields.expert_dtype.as_str(), "fp4")?;
            let blocks = &fields.quantization_config;
            let method = blocks.quant_method.as_str();
            fixed("quantization_config.quant_method", method, "fp8")?;
            if let Some(block) = blocks.weight_block_size {
                fixed("quantization_config.weight_block_size", block, [128, 128])?;
            }
            Ok(())
        }
    }

    pub(crate) fn check(source: &Checkpoint) -> Result<(), Error> {
        Fields::check(source.config()).map_err(|refusal| refusal.at(Checkpoint::CONFIG))
    }

    #[cfg(test)]
    pub(crate) mod tests {
        use super::*;
        use serde_json::json;

        /// The published fields that the decoder checks.
        pub(crate) fn published() -> Value {
            const DRAFT: usize = FLASH.layers;
            let ratios: Vec<usize> = (0..FLASH.layers + 1)
                .map(|layer| match layer {
                    0 | 1 | DRAFT => 0,
                    _ if layer.is_multiple_of(2) => 4,
                    _ => 128,
                })
                .collect();
            json!({
                "num_hidden_layers": 43,
                "num_hash_layers": 3,
                "hidden_size": 4096,
                "num_attention_heads": 64,
                "head_dim": 512,
                "q_lora_rank": 1024,
                "o_lora_rank": 1024,
                "o_groups": 8,
                "moe_intermediate_size": 2048,
                "index_head_dim": 128,
                "index_topk": 512,
                "num_experts_per_tok": 6,
                "n_routed_experts": 256,
                "hc_mult": 4,
                "sliding_window": 128,
                "vocab_size": 129_280,
                "compress_ratios": ratios,
                "expert_dtype": "fp4",
                "quantization_config": {
                    "activation_scheme": "dynamic",
                    "fmt": "e4m3",
                    "quant_method": "fp8",
                    "scale_fmt": "ue8m0",
                    "weight_block_size": [128, 128],
                },
            })
        }

        /// Accepts the published config and refuses each mismatched field by name.
        #[test]
        fn checks_every_field() {
            Fields::check(&published()).unwrap();

            for (pointer, value, field) in [
                ("/num_hidden_layers", json!(61), "num_hidden_layers"),
                ("/n_routed_experts", json!(128), "n_routed_experts"),
                ("/index_topk", json!(1024), "index_topk"),
                ("/compress_ratios/2", json!(128), "compress_ratios[2]"),
                ("/expert_dtype", json!("bf16"), "expert_dtype"),
                (
                    "/quantization_config/quant_method",
                    json!("int8"),
                    "quantization_config.quant_method",
                ),
                (
                    "/quantization_config/weight_block_size",
                    json!([64, 64]),
                    "quantization_config.weight_block_size",
                ),
            ] {
                let mut mutated = published();
                *mutated.pointer_mut(pointer).unwrap() = value;
                match Fields::check(&mutated) {
                    Err(Refusal::Unsupported(reason)) => {
                        assert!(reason.starts_with(field), "{pointer}: {reason}")
                    }
                    other => panic!("{pointer}: expected Unsupported, got {other:?}"),
                }
            }
        }

        /// Refuses malformed types or short `compress_ratios` as invalid or unsupported.
        #[test]
        fn refuses_malformed_fields() {
            let mut wrong_type = published();
            wrong_type["hidden_size"] = json!("4096");
            assert!(matches!(
                Fields::check(&wrong_type),
                Err(Refusal::Invalid(_))
            ));

            let mut short_ratios = published();
            short_ratios["compress_ratios"] = json!([0, 0, 4]);
            assert!(matches!(
                Fields::check(&short_ratios),
                Err(Refusal::Unsupported(_))
            ));
        }
    }
}
