//! What the config of a decoder whose layers all attend alike must declare.

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::common::{projections::Projections, rotary::Rotary};
use crate::checkpoint::config::{Refusal, fixed, parse};
use furiosa_opt_kernels::models::decoder::{self, Head};
use serde::Deserialize;
use serde_json::Value;

/// What a model compiles beside its dimensions.
pub(super) struct Config {
    /// The FP32 bits of its norms' epsilon.
    pub(super) epsilon: usize,
    pub(super) tied: bool,
    pub(super) window: Window,
    pub(super) rotary: Spectrum,
}

/// How a config says that no layer attends a sliding window.
pub(super) enum Window {
    Disabled,
    Absent,
}

pub(super) enum Spectrum {
    Unscaled,
    Configured,
}

#[derive(Deserialize)]
struct Fields {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: Option<usize>,
    vocab_size: usize,
    rms_norm_eps: f64,
    hidden_act: Option<String>,
    hidden_activation: Option<String>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    use_sliding_window: bool,
    sliding_window: Option<usize>,
}

impl Config {
    /// Refuses `source` unless its config declares this one of dimensions `C` and it stores
    /// `projections`, but for the modules `excluded` names.
    pub(super) fn check<const C: decoder::Config>(
        &self,
        source: &Checkpoint,
        projections: Projections,
        excluded: &[&str],
    ) -> Result<(), Error> {
        self.fields::<C>(source.config())
            .map_err(|refusal| refusal.at(Checkpoint::CONFIG))?;
        projections.admits(source, excluded)
    }

    /// Refuses a language model's fields other than these of dimensions `C`.
    pub(super) fn fields<const C: decoder::Config>(&self, document: &Value) -> Result<(), Refusal> {
        let fields: Fields = parse(document)?;
        // Transformers derives an absent `head_dim` from the hidden width.
        let head = fields
            .head_dim
            .unwrap_or_else(|| fields.hidden_size / fields.num_attention_heads.max(1));
        for (field, found, compiled) in [
            ("hidden_size", fields.hidden_size, C.hidden),
            (
                "intermediate_size",
                fields.intermediate_size,
                C.intermediate,
            ),
            ("num_hidden_layers", fields.num_hidden_layers, C.layers),
            (
                "num_key_value_heads",
                fields.num_key_value_heads,
                C.kv_heads,
            ),
            (
                "num_attention_heads",
                fields.num_attention_heads,
                C.query_heads(),
            ),
            ("head_dim", head, C.head_dim),
        ] {
            fixed(field, found, compiled)?;
        }
        let rows = C.compiled_vocabulary;
        if !(1..=rows).contains(&fields.vocab_size) {
            return Err(Refusal::Unsupported(format!(
                "vocab_size: found {}, compiled {rows} rows at most",
                fields.vocab_size
            )));
        }
        let epsilon = f32::from_bits(self.epsilon as u32);
        fixed("rms_norm_eps", fields.rms_norm_eps as f32, epsilon)?;
        // Transformers names the activation either way, and defaults an absent one to SiLU.
        for (field, found) in [
            ("hidden_act", &fields.hidden_act),
            ("hidden_activation", &fields.hidden_activation),
        ] {
            fixed(field, found.as_deref().unwrap_or("silu"), "silu")?;
        }
        fixed("tie_word_embeddings", fields.tie_word_embeddings, self.tied)?;
        fixed("attention_bias", fields.attention_bias, false)?;
        fixed("mlp_bias", fields.mlp_bias, false)?;
        match self.window {
            Window::Disabled => fixed("use_sliding_window", fields.use_sliding_window, false)?,
            Window::Absent => fixed("sliding_window", fields.sliding_window, None)?,
        }
        let spectrum = Rotary::read(document)?;
        spectrum.bind::<Head>()?;
        let tempered = spectrum.temperature().is_some();
        fixed("llama_4_scaling_beta", tempered, C.tempered)?;
        match self.rotary {
            Spectrum::Unscaled => spectrum.unscaled().map(drop),
            Spectrum::Configured => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_kernels::models::decoder::llama::{CONFIG, EPSILON};
    use serde_json::json;

    fn published() -> Value {
        json!({
            "model_type": "llama", "hidden_size": 4096, "intermediate_size": 14336,
            "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
            "vocab_size": 128256, "hidden_act": "silu", "rms_norm_eps": 1e-5,
            "max_position_embeddings": 8192, "rope_theta": 500000.0, "rope_scaling": null,
            "tie_word_embeddings": false, "attention_bias": false, "mlp_bias": false,
        })
    }

    /// The checkpoint may omit an implied head width but must match every compiled field.
    #[test]
    fn checks_decoder_fields() {
        let compiled = Config {
            epsilon: EPSILON,
            tied: false,
            window: Window::Absent,
            rotary: Spectrum::Unscaled,
        };
        let check = |config: &Value| compiled.fields::<CONFIG>(config);
        check(&published()).unwrap();
        for (field, value) in [
            ("hidden_size", json!(2048)),
            ("intermediate_size", json!(12288)),
            ("num_hidden_layers", json!(31)),
            ("num_attention_heads", json!(16)),
            ("num_key_value_heads", json!(4)),
            ("head_dim", json!(64)),
            ("vocab_size", json!(1 << 20)),
            ("rms_norm_eps", json!(1e-6)),
            ("hidden_act", json!("gelu")),
            ("hidden_activation", json!("gelu")),
            ("tie_word_embeddings", json!(true)),
            ("attention_bias", json!(true)),
            ("mlp_bias", json!(true)),
            ("sliding_window", json!(4096)),
            (
                "rope_scaling",
                json!({"rope_type": "linear", "factor": 2.0}),
            ),
        ] {
            let mut config = published();
            config[field] = value;
            match check(&config) {
                Err(Refusal::Unsupported(reason)) => {
                    assert!(reason.starts_with(field), "{field}: {reason}")
                }
                other => panic!("{field}: {other:?}"),
            }
        }
    }
}
