//! Decoder admission checks the checkpoint against the compiled shape and attention policy.

use super::quantization::QuantConfig;
use super::{Refusal, fixed, parse, rotary::Rotary};
use crate::Error;
use crate::checkpoint::{Checkpoint, View};
use furiosa_opt_kernels::models::decoder::{self, Head};
use furiosa_opt_kernels::tensor::quantization::Quantization;
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;

pub(crate) struct Config {
    pub(crate) epsilon: usize,
    pub(crate) tied: bool,
    pub(crate) window: Window,
    pub(crate) rotary: Spectrum,
}

pub(crate) enum Window {
    Disabled,
    Absent,
}

pub(crate) enum Spectrum {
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
    pub(crate) fn check<const C: decoder::Config>(&self, document: &Value) -> Result<(), Refusal> {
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

/// The weights a decoder's projections read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Projections {
    /// BF16 weights as stored.
    Dense,
    /// BF16 weights that the load quantizes.
    AtLoad,
    /// Weights the checkpoint stores quantized.
    Stored(Quantization),
}

impl Projections {
    /// Refuses `source` unless it holds these weights and its load quantizes them as they need.
    pub(crate) fn admits(self, source: View<'_>) -> Result<(), Error> {
        const DECLARED: &str = "config.json:quantization_config";
        let declared = source
            .declaration()?
            .map(QuantConfig::parse)
            .transpose()
            .map_err(|refusal| refusal.at(DECLARED))?;
        let unsupported = |name: &str, reason: String| {
            Err(Error::Unsupported {
                name: name.into(),
                reason,
            })
        };
        let stored = declared.as_ref().map(|declared| declared.quantization);
        match (self, stored, source.quantization()) {
            (Self::Dense, None, None) | (Self::AtLoad, None, Some(_)) => return Ok(()),
            (Self::Stored(compiled), Some(found), None) if compiled == found => {}
            (_, Some(found), _) => {
                return unsupported(DECLARED, format!("found {found:?}, compiled {self:?}"));
            }
            (Self::Stored(_), None, None) => {
                return unsupported(DECLARED, format!("found none, compiled {self:?}"));
            }
            (_, None, Some(_)) => {
                return unsupported(
                    "quantization",
                    format!("the load quantizes the checkpoint, compiled {self:?}"),
                );
            }
            (Self::AtLoad, None, None) => {
                return unsupported(
                    "quantization",
                    format!("the load reads the checkpoint as stored, compiled {self:?}"),
                );
            }
        }
        let Some(declared) = declared else {
            return Ok(());
        };
        // A block-scaled head is quantized too; the other forms leave it in BF16.
        let (excluded, kv_cache): (&[&str], _) = match declared.quantization {
            Quantization::Fp8Block { .. } => (&[], false),
            Quantization::Fp8Tensor | Quantization::Fp8Channel => (&["lm_head"], false),
            Quantization::Nvfp4 { .. } => (&["lm_head"], true),
        };
        let found: Vec<_> = declared.excluded.iter().map(String::as_str).collect();
        fixed("excluded modules", found.as_slice(), excluded)
            .and_then(|()| fixed("kv_cache_scheme", declared.kv_cache, kv_cache))
            .map_err(|refusal| refusal.at(DECLARED))
    }
}

/// The language model's fields: a nested `text_config`, which takes the whole model's quantization
/// and tying where it names none, else the document.
pub(crate) fn language(document: &Value) -> Result<Cow<'_, Value>, Refusal> {
    let mut text = match document.get("text_config") {
        None | Some(Value::Null) => return Ok(Cow::Borrowed(document)),
        Some(Value::Object(text)) => text.clone(),
        Some(other) => {
            return Err(Refusal::Invalid(format!(
                "text_config: expected an object, found {other}"
            )));
        }
    };
    for field in ["quantization_config", "tie_word_embeddings"] {
        let outer = document.get(field).filter(|value| !value.is_null());
        let inner = text.get(field).filter(|value| !value.is_null());
        if let (Some(outer), None) = (outer, inner) {
            text.insert(field.to_owned(), outer.clone());
        }
    }
    Ok(Cow::Owned(Value::Object(text)))
}

/// `checkpoint` with its [`language`] fields as its config: untied where a nested one declares no
/// tying, as its class defaults.
pub(crate) fn nested(mut checkpoint: Checkpoint) -> Result<Checkpoint, Error> {
    const NAME: &str = "config.json";
    let Some(config) = checkpoint.configs.get_mut(NAME) else {
        return Ok(checkpoint);
    };
    let text = match language(config).map_err(|refusal| refusal.at(NAME))? {
        Cow::Borrowed(_) => return Ok(checkpoint),
        Cow::Owned(mut text) => {
            if let Some(fields) = text.as_object_mut() {
                fields.entry("tie_word_embeddings").or_insert(false.into());
            }
            text
        }
    };
    *config = text;
    Ok(checkpoint)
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
        let check = |config: &Value| compiled.check::<CONFIG>(config);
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
