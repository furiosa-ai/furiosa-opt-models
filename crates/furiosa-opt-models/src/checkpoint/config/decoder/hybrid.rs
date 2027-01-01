//! Admission of the hybrid decoders: gated-delta recurrent layers, with an attention layer closing
//! every period of four.
//!
//! - The language model's fields lie in a nested `text_config`, or in the document itself.
//! - A field of another size than the kernels compile is unsupported; one that is missing or
//!   malformed is invalid.

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::common::quantization::QuantConfig;
use crate::checkpoint::config::{Refusal, fixed, parse};
use furiosa_opt_kernels::tensor::quantization::Quantization;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::fmt::Debug;

/// Leading coordinates of an attention head that turn with the row's position.
pub(crate) const ROTATED: usize = 64;

/// Base of the rotary spectrum over those coordinates.
pub(crate) const THETA: f64 = 1e7;

/// Coordinates of an attention head.
const HEAD: usize = 256;

/// Layers of a period, whose last one attends.
const PERIOD: usize = 4;

/// The sizes every hybrid decoder shares.
const SHARED: &[(&str, usize)] = &[
    ("vocab_size", 248_320),
    ("head_dim", HEAD),
    ("linear_conv_kernel_dim", 4),
    ("linear_key_head_dim", 128),
    ("linear_value_head_dim", 128),
    ("linear_num_key_heads", 16),
];

/// The projections of the recurrent and the attention layers.
const MIXERS: &[&str] = &[
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
];

/// A hybrid decoder the kernels compile.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Hybrid {
    /// The document's `model_type`; its language part's ends in `_text`.
    kind: &'static str,
    layers: usize,
    sizes: &'static [(&'static str, usize)],
    /// What the recurrent layers put a row's output gates through.
    gate: &'static str,
    /// The layers that a lookup of the row's own tokens feeds, counted from one.
    lookups: &'static [usize],
    /// The projections of the mixers the kernels read as FP8.
    mixers: &'static [&'static str],
    /// The feed-forward projections the kernels read as FP8, `*` for an index.
    feedforward: &'static [&'static str],
}

pub(crate) const QWEN3_5: Hybrid = Hybrid {
    kind: "qwen3_5",
    layers: 64,
    sizes: &[
        ("hidden_size", 5120),
        ("intermediate_size", 17_408),
        ("num_attention_heads", 24),
        ("num_key_value_heads", 4),
        ("linear_num_value_heads", 48),
    ],
    gate: "silu",
    lookups: &[],
    mixers: MIXERS,
    feedforward: &["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
};

pub(crate) const QWEN3_5_MOE: Hybrid = Hybrid {
    kind: "qwen3_5_moe",
    layers: 40,
    sizes: &[
        ("hidden_size", 2048),
        ("moe_intermediate_size", 512),
        ("shared_expert_intermediate_size", 512),
        ("num_experts", 256),
        ("num_experts_per_tok", 8),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 2),
        ("linear_num_value_heads", 32),
    ],
    gate: "silu",
    lookups: &[],
    mixers: MIXERS,
    feedforward: &[
        "mlp.experts.*.gate_proj",
        "mlp.experts.*.up_proj",
        "mlp.experts.*.down_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    ],
};

/// FP8 in its routed experts alone.
pub(crate) const QWEN4_EXP: Hybrid = Hybrid {
    kind: "qwen4_exp",
    layers: 48,
    sizes: &[
        ("hidden_size", 2560),
        ("moe_intermediate_size", 640),
        ("shared_expert_intermediate_size", 640),
        ("num_experts", 512),
        ("num_experts_per_tok", 10),
        ("num_attention_heads", 24),
        ("num_key_value_heads", 2),
        ("linear_num_value_heads", 48),
        ("hc_count", 4),
        ("hc_lowrank", 320),
        ("indexer_n_heads", 4),
        ("indexer_kv_heads", 1),
        ("indexer_head_dim", 128),
        ("indexer_budget", 2048),
        ("indexer_compress_ratio", 4),
        ("ple_conv_kernel_size", 4),
        ("ple_embed_dim", 2560),
        ("ngram_size", 3),
    ],
    gate: "sigmoid",
    lookups: &[2],
    mixers: &[],
    feedforward: &[
        "mlp.experts.*.gate_proj",
        "mlp.experts.*.up_proj",
        "mlp.experts.*.down_proj",
    ],
};

impl Hybrid {
    /// Refuses a checkpoint this decoder does not serve.
    pub(crate) fn admit(&self, source: &Checkpoint) -> Result<(), Error> {
        self.check(source.config())
            .map_err(|refusal| refusal.at(Checkpoint::CONFIG))?;
        const DECLARED: &str = "config.json:quantization_config";
        let declared = (source.declaration()?.map(QuantConfig::parse).transpose())
            .map_err(|refusal| refusal.at(DECLARED))?;
        self.quantized(declared)
            .map_err(|refusal| refusal.at(DECLARED))
    }

    fn sizes(&self) -> impl Iterator<Item = (&'static str, usize)> {
        [("num_hidden_layers", self.layers)]
            .into_iter()
            .chain(SHARED.iter().chain(self.sizes).copied())
    }

    fn check(&self, document: &Value) -> Result<(), Refusal> {
        let nested = document.get("text_config").filter(|text| !text.is_null());
        if nested.is_some() {
            required(document, "model_type", self.kind.to_owned())?;
        }
        declared(document, "tie_word_embeddings", false)?;
        let text = nested.unwrap_or(document);
        required(text, "model_type", format!("{}_text", self.kind))?;
        for (name, size) in self.sizes() {
            required(text, name, size)?;
        }
        declared(text, "full_attention_interval", PERIOD)?;
        let order = (1..=self.layers).map(|layer| match layer % PERIOD {
            0 => "full_attention".to_owned(),
            _ => "linear_attention".to_owned(),
        });
        required(text, "layer_types", order.collect::<Vec<_>>())?;
        required(text, "rms_norm_eps", 1e-6)?;
        required(text, "hidden_act", "silu".to_owned())?;
        for (name, value) in [
            ("tie_word_embeddings", false),
            ("attention_bias", false),
            ("attn_output_gate", true),
            ("norm_topk_prob", true),
        ] {
            declared(text, name, value)?;
        }
        let gate: Option<String> = field(text, "output_gate_type")?;
        // "swish" is another name of the same function.
        let gate = gate.filter(|gate| gate != "swish");
        let gate = gate.unwrap_or_else(|| "silu".to_owned());
        fixed("output_gate_type", gate, self.gate.to_owned())?;
        let lookups: Vec<usize> = field(text, "ple_layer_ids")?.unwrap_or_default();
        fixed("ple_layer_ids", lookups, self.lookups.to_vec())?;
        let rope = &text["rope_parameters"];
        let nested = |refusal: Refusal| refusal.under("rope_parameters");
        required(rope, "rope_type", "default".to_owned()).map_err(nested)?;
        required(rope, "rope_theta", THETA).map_err(nested)?;
        required(rope, "partial_rotary_factor", ROTATED as f64 / HEAD as f64).map_err(nested)
    }

    /// Refuses a declaration under which a projection the kernels read as FP8 is stored otherwise.
    fn quantized(&self, declared: Option<QuantConfig>) -> Result<(), Refusal> {
        let served = Some((Quantization::FP8_BLOCK, false));
        let found = declared.as_ref().map(|d| (d.quantization, d.kv_cache));
        fixed("quantization", found, served)?;
        let excluded = declared.map_or_else(Vec::new, |declared| declared.excluded);
        let read = self.mixers.iter().chain(self.feedforward);
        match (excluded.iter()).find(|name| read.clone().any(|part| covers(name, part))) {
            None => Ok(()),
            Some(name) => Err(Refusal::Unsupported(format!(
                "{name} is left unquantized, the decoder reads it as FP8"
            ))),
        }
    }
}

/// Whether module `name` is the language model's `projection` of some layer, or holds it.
fn covers(name: &str, projection: &str) -> bool {
    let name: Vec<&str> = name.split('.').collect();
    let same = |part: &[&str]| {
        (part.iter().zip(&name)).all(|(part, name)| {
            part == name || (*part == "*" && name.bytes().all(|byte| byte.is_ascii_digit()))
        })
    };
    ["model.language_model", "model"].into_iter().any(|root| {
        let module = format!("{root}.layers.*.{projection}");
        let module: Vec<&str> = module.split('.').collect();
        (module.len().checked_sub(name.len()))
            .is_some_and(|rest| same(&module[..name.len()]) || same(&module[rest..]))
    })
}

/// The value of `name`, or none where the document omits it or holds null.
fn field<T: DeserializeOwned>(document: &Value, name: &str) -> Result<Option<T>, Refusal> {
    let value = document.get(name).filter(|value| !value.is_null());
    (value.map(parse).transpose()).map_err(|refusal| match refusal {
        Refusal::Unsupported(reason) => Refusal::Unsupported(format!("{name}: {reason}")),
        Refusal::Invalid(reason) => Refusal::Invalid(format!("{name}: {reason}")),
    })
}

/// Refuses a document that omits `name` or declares another value than the compiled one.
fn required<T: DeserializeOwned + Debug + PartialEq>(
    document: &Value,
    name: &str,
    compiled: T,
) -> Result<(), Refusal> {
    let found = field(document, name)?;
    let found = found.ok_or_else(|| Refusal::Invalid(format!("{name}: missing field")))?;
    fixed(name, found, compiled)
}

/// Refuses a document that declares another value of `name` than `default`, which it may omit.
fn declared<T: DeserializeOwned + Debug + PartialEq>(
    document: &Value,
    name: &str,
    default: T,
) -> Result<(), Refusal> {
    field(document, name)?.map_or(Ok(()), |found| fixed(name, found, default))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const MODELS: [Hybrid; 3] = [QWEN3_5, QWEN3_5_MOE, QWEN4_EXP];

    fn document(model: &Hybrid) -> Value {
        let mut order = ["linear_attention"; PERIOD];
        order[PERIOD - 1] = "full_attention";
        let mut text = json!({
            "model_type": format!("{}_text", model.kind),
            "layer_types": order.repeat(model.layers / PERIOD), "full_attention_interval": 4,
            "rms_norm_eps": 1e-6, "hidden_act": "silu", "attention_bias": false,
            "rope_parameters": {
                "rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25,
            },
        });
        for (name, size) in model.sizes() {
            text[name] = size.into();
        }
        if !model.lookups.is_empty() {
            text["ple_layer_ids"] = json!(model.lookups);
            text["output_gate_type"] = json!(model.gate);
        }
        json!({
            "model_type": model.kind, "text_config": text, "tie_word_embeddings": false,
            "quantization_config": {
                "quant_method": "fp8", "activation_scheme": "dynamic",
                "weight_block_size": [128, 128],
                "modules_to_not_convert": [
                    "lm_head", "visual.blocks.0.mlp", "model.language_model.layers.0.mlp.gate",
                    "mtp.layers.0.self_attn.q_proj",
                ],
            },
        })
    }

    fn admit(model: &Hybrid, config: Value) -> Result<(), Error> {
        let checkpoint = Checkpoint {
            configs: [("config.json".into(), config)].into(),
            ..Default::default()
        };
        model.admit(&checkpoint)
    }

    /// Each config names one decoder, nested or flat.
    #[test]
    fn accepts_only_its_own_model() {
        for model in MODELS {
            let nested = document(&model);
            let mut flat = nested["text_config"].clone();
            flat["quantization_config"] = nested["quantization_config"].clone();
            for config in [nested, flat] {
                for other in MODELS {
                    let admitted = admit(&other, config.clone());
                    assert_eq!(admitted.is_ok(), other == model, "{admitted:?}");
                }
            }
        }
    }

    /// A refusal names its field and tells a malformed config from an unserved one.
    #[test]
    fn refuses_each_field_by_name() {
        for model in MODELS {
            let refused = |at: &str, value: Value, malformed: bool| {
                let mut config = document(&model);
                let (parent, field) = at.rsplit_once('/').unwrap();
                config.pointer_mut(parent).unwrap()[field] = value;
                let error = admit(&model, config).expect_err(at);
                let invalid = matches!(error, Error::InvalidData { .. });
                assert_eq!(invalid, malformed, "{at}: {error}");
                let field = at.rsplit('/').next().unwrap();
                assert!(error.to_string().contains(field), "{at}: {error}");
            };
            for (name, size) in model.sizes() {
                let at = format!("/text_config/{name}");
                refused(&at, (size + 1).into(), false);
                refused(&at, "many".into(), true);
                refused(&at, Value::Null, true);
            }
            for (at, value) in [
                ("/model_type", json!("qwen3")),
                ("/tie_word_embeddings", json!(true)),
                ("/quantization_config", Value::Null),
                ("/text_config/full_attention_interval", json!(2)),
                ("/text_config/layer_types", json!(["full_attention"])),
                ("/text_config/hidden_act", json!("gelu")),
                ("/text_config/output_gate_type", json!("tanh")),
                ("/text_config/ple_layer_ids", json!([7])),
                ("/text_config/attention_bias", json!(true)),
                ("/text_config/rope_parameters/rope_theta", json!(1e6)),
                ("/quantization_config/weight_block_size", json!([64, 64])),
            ] {
                refused(at, value, false);
            }
            for part in model.mixers.iter().chain(model.feedforward) {
                let part = part.replace('*', "7");
                let mut config = document(&model);
                config["quantization_config"]["modules_to_not_convert"] =
                    json!([format!("model.language_model.layers.9.{part}")]);
                let error = admit(&model, config).expect_err(&part).to_string();
                assert!(error.contains(&part), "{error}");
            }
        }
    }
}
