//! What the config of a DeepSeek-V4.1 checkpoint must declare.

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::common::quantization::QuantConfig;
use crate::checkpoint::config::{Refusal, fixed, parse};
use furiosa_opt_kernels::tensor::quantization::Quantization;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
struct Root {
    model_type: String,
    text_config: TextConfig,
}

#[derive(Debug, Deserialize, PartialEq)]
struct RopeScaling {
    rope_type: String,
    factor: usize,
    beta_fast: usize,
    beta_slow: usize,
    original_max_position_embeddings: usize,
}

#[derive(Deserialize)]
struct TextConfig {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    moe_intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    q_lora_rank: usize,
    o_lora_rank: usize,
    o_groups: usize,
    hidden_act: String,
    swiglu_limit: f64,
    rms_norm_eps: f64,
    attention_bias: bool,
    tie_word_embeddings: bool,
    rope_theta: f64,
    compress_rope_theta: f64,
    rope_scaling: RopeScaling,
    n_routed_experts: usize,
    n_shared_experts: usize,
    num_experts_per_tok: usize,
    scoring_func: String,
    topk_method: String,
    norm_topk_prob: bool,
    routed_scaling_factor: f64,
    sliding_window: usize,
    compress_ratios: Vec<usize>,
    kv_source_layer_ids: Vec<usize>,
    index_source_layer_ids: Vec<usize>,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    candidate_source_layer_id: usize,
    candidate_topk_blocks: usize,
    candidate_block_size: usize,
    hc_mult: usize,
    hc_sinkhorn_iters: usize,
    hc_eps: f64,
    engram_layer_ids: Vec<usize>,
    engram_num_embeddings: Vec<usize>,
    engram_max_ngram_size: usize,
    engram_vocab_size: usize,
    engram_n_heads: usize,
    engram_head_dim: usize,
    engram_pad_token_id: usize,
    engram_compressed_vocab_size: usize,
}

const LAYERS: usize = 40;
const KV_SOURCES: [usize; 4] = [2, 8, 14, 20];
const INDEX_SOURCES: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
const ENGRAM_LAYERS: [usize; 2] = [1, 14];
const ENGRAM_ROWS: [usize; 2] = [384_006_168, 384_016_682];

/// Refuses a checkpoint other than the 40-layer DeepSeek-V4.1 text backbone (with MXFP8 dense and
/// MXFP4 routed experts).
pub(crate) fn check(source: &Checkpoint) -> Result<(), Error> {
    let text = source.config();
    validate(text).map_err(|refusal| refusal.at(Checkpoint::CONFIG))?;
    let declared = source
        .declaration()?
        .map(QuantConfig::parse)
        .transpose()
        .map_err(|refusal| refusal.at("config.json:quantization_config"))?;
    match declared {
        Some(quant) if quant.quantization == Quantization::MXFP8 => Ok(()),
        other => Err(Error::Unsupported {
            name: "config.json:quantization_config".into(),
            reason: format!("expected MXFP8 (32x32 ue8m0), found {other:?}"),
        }),
    }
}

fn validate(document: &Value) -> Result<(), Refusal> {
    let root: Root = parse(document)?;
    fixed("model_type", root.model_type.as_str(), "deepseek_v41")?;
    let c = &root.text_config;
    fixed(
        "text_config.model_type",
        c.model_type.as_str(),
        "deepseek_v41_text",
    )?;
    for (field, found, expected) in [
        ("vocab_size", c.vocab_size, 129_280),
        ("hidden_size", c.hidden_size, 5120),
        ("moe_intermediate_size", c.moe_intermediate_size, 2304),
        ("num_hidden_layers", c.num_hidden_layers, LAYERS),
        ("num_attention_heads", c.num_attention_heads, 64),
        ("num_key_value_heads", c.num_key_value_heads, 1),
        ("head_dim", c.head_dim, 512),
        ("qk_rope_head_dim", c.qk_rope_head_dim, 64),
        ("q_lora_rank", c.q_lora_rank, 1280),
        ("o_lora_rank", c.o_lora_rank, 1024),
        ("o_groups", c.o_groups, 8),
        ("n_routed_experts", c.n_routed_experts, 384),
        ("n_shared_experts", c.n_shared_experts, 1),
        ("num_experts_per_tok", c.num_experts_per_tok, 6),
        ("sliding_window", c.sliding_window, 128),
        ("index_n_heads", c.index_n_heads, 32),
        ("index_head_dim", c.index_head_dim, 128),
        ("index_topk", c.index_topk, 512),
        ("candidate_source_layer_id", c.candidate_source_layer_id, 20),
        ("candidate_topk_blocks", c.candidate_topk_blocks, 2048),
        ("candidate_block_size", c.candidate_block_size, 8),
        ("hc_mult", c.hc_mult, 4),
        ("hc_sinkhorn_iters", c.hc_sinkhorn_iters, 20),
        ("engram_max_ngram_size", c.engram_max_ngram_size, 4),
        ("engram_vocab_size", c.engram_vocab_size, 16_000_000),
        ("engram_n_heads", c.engram_n_heads, 8),
        ("engram_head_dim", c.engram_head_dim, 256),
        ("engram_pad_token_id", c.engram_pad_token_id, 2),
        (
            "engram_compressed_vocab_size",
            c.engram_compressed_vocab_size,
            99_092,
        ),
    ] {
        fixed(field, found, expected)?;
    }
    fixed("hidden_act", c.hidden_act.as_str(), "silu")?;
    fixed("swiglu_limit", c.swiglu_limit as f32, 10.0_f32)?;
    fixed("rms_norm_eps", c.rms_norm_eps as f32, 1e-20_f32)?;
    fixed("attention_bias", c.attention_bias, false)?;
    fixed("tie_word_embeddings", c.tie_word_embeddings, false)?;
    fixed("rope_theta", c.rope_theta as f32, 10_000.0_f32)?;
    fixed(
        "compress_rope_theta",
        c.compress_rope_theta as f32,
        160_000.0_f32,
    )?;
    fixed("scoring_func", c.scoring_func.as_str(), "sqrtsoftplus")?;
    fixed("topk_method", c.topk_method.as_str(), "noaux_tc")?;
    fixed("norm_topk_prob", c.norm_topk_prob, true)?;
    fixed(
        "routed_scaling_factor",
        c.routed_scaling_factor as f32,
        1.5_f32,
    )?;
    fixed("hc_eps", c.hc_eps as f32, 1e-6_f32)?;
    fixed(
        "rope_scaling",
        &c.rope_scaling,
        &RopeScaling {
            rope_type: "yarn".into(),
            factor: 16,
            beta_fast: 32,
            beta_slow: 1,
            original_max_position_embeddings: 65_536,
        },
    )?;
    if c.compress_ratios.len() < LAYERS {
        return Err(Refusal::Invalid(format!(
            "compress_ratios: expected at least {LAYERS} entries, found {}",
            c.compress_ratios.len()
        )));
    }
    let expected_ratios: Vec<usize> = [0, 0]
        .into_iter()
        .chain(std::iter::repeat_n(2, 18))
        .chain(std::iter::repeat_n(1, 20))
        .collect();
    fixed(
        "compress_ratios[..40]",
        &c.compress_ratios[..LAYERS],
        expected_ratios.as_slice(),
    )?;
    fixed(
        "kv_source_layer_ids",
        c.kv_source_layer_ids.as_slice(),
        KV_SOURCES.as_slice(),
    )?;
    fixed(
        "index_source_layer_ids",
        c.index_source_layer_ids.as_slice(),
        INDEX_SOURCES.as_slice(),
    )?;
    fixed(
        "engram_layer_ids",
        c.engram_layer_ids.as_slice(),
        ENGRAM_LAYERS.as_slice(),
    )?;
    fixed(
        "engram_num_embeddings",
        c.engram_num_embeddings.as_slice(),
        ENGRAM_ROWS.as_slice(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Accepts the published DeepSeek-V4.1-Flash-1214 config and rejects mismatched block sizes.
    #[test]
    fn validates_published_v41_config() {
        let doc: Value = serde_json::from_str(
            r#"{
              "architectures": ["DeepseekV41ForCausalLM"],
              "model_type": "deepseek_v41",
              "quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4"
              },
              "text_config": {
                "model_type": "deepseek_v41_text",
                "vocab_size": 129280,
                "hidden_size": 5120,
                "moe_intermediate_size": 2304,
                "num_hidden_layers": 40,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 1280,
                "o_lora_rank": 1024,
                "o_groups": 8,
                "hidden_act": "silu",
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "attention_bias": false,
                "tie_word_embeddings": false,
                "rope_theta": 10000,
                "compress_rope_theta": 160000,
                "rope_scaling": {
                  "rope_type": "yarn",
                  "factor": 16,
                  "beta_fast": 32,
                  "beta_slow": 1,
                  "original_max_position_embeddings": 65536
                },
                "n_routed_experts": 384,
                "n_shared_experts": 1,
                "num_experts_per_tok": 6,
                "scoring_func": "sqrtsoftplus",
                "topk_method": "noaux_tc",
                "norm_topk_prob": true,
                "routed_scaling_factor": 1.5,
                "sliding_window": 128,
                "compress_ratios": [0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0],
                "kv_source_layer_ids": [2,8,14,20],
                "index_source_layer_ids": [2,8,14,20,24,28,32,36],
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 512,
                "candidate_source_layer_id": 20,
                "candidate_topk_blocks": 2048,
                "candidate_block_size": 8,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-6,
                "engram_layer_ids": [1,14],
                "engram_num_embeddings": [384006168,384016682],
                "engram_max_ngram_size": 4,
                "engram_vocab_size": 16000000,
                "engram_n_heads": 8,
                "engram_head_dim": 256,
                "engram_pad_token_id": 2,
                "engram_compressed_vocab_size": 99092
              }
            }"#,
        )
        .unwrap();
        let checkpoint = Checkpoint {
            configs: BTreeMap::from([(Checkpoint::CONFIG.into(), doc)]),
            tensors: BTreeMap::new(),
        };
        check(&checkpoint).unwrap();
    }
}
