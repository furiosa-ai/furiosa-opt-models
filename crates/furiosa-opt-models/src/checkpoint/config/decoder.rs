//! What each served decoder's config must declare.
//!
//! A size fixes its widths, its norm epsilon and its tying; a feature its kernels do not compute is
//! refused. A longer declared context is served up to the compiled one.

use super::quantization::QuantConfig;
use super::{Refusal, fixed, parse, rotary::Rotary};
use crate::Error;
use crate::checkpoint::View;
use furiosa_opt_kernels::models::decoder::{Attention, Shape, llama, qwen3};
use furiosa_opt_kernels::tensor::quantization::Quantization;
use furiosa_opt_std::prelude::AxisName;
use serde::Deserialize;
use serde_json::Value;

/// The fields every served decoder reads.
#[derive(Deserialize)]
struct Config {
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
    /// Checks the fields that `N` layers over axes `S` fix, whose norms add the epsilon of bits
    /// `epsilon` and whose head reads the embedding's table when `tied`.
    fn check<S: Shape, const N: usize>(&self, epsilon: usize, tied: bool) -> Result<(), Refusal> {
        let heads = <S::First as Attention>::Heads::SIZE;
        // Transformers derives an absent `head_dim` from the hidden width.
        let head = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads.max(1));
        for (field, found, compiled) in [
            ("hidden_size", self.hidden_size, S::Hidden::SIZE),
            (
                "intermediate_size",
                self.intermediate_size,
                S::Intermediate::SIZE,
            ),
            ("num_hidden_layers", self.num_hidden_layers, N),
            ("num_key_value_heads", self.num_key_value_heads, heads),
            (
                "num_attention_heads",
                self.num_attention_heads,
                S::Queries::SIZE,
            ),
            ("head_dim", head, <S::First as Attention>::Head::SIZE),
        ] {
            fixed(field, found, compiled)?;
        }
        let rows = S::Compiled::SIZE;
        if !(1..=rows).contains(&self.vocab_size) {
            return Err(Refusal::Unsupported(format!(
                "vocab_size: found {}, compiled {rows} rows at most",
                self.vocab_size
            )));
        }
        let epsilon = f32::from_bits(epsilon as u32);
        fixed("rms_norm_eps", self.rms_norm_eps as f32, epsilon)?;
        // Transformers names the activation either way, and defaults an absent one to SiLU.
        for (field, found) in [
            ("hidden_act", &self.hidden_act),
            ("hidden_activation", &self.hidden_activation),
        ] {
            fixed(field, found.as_deref().unwrap_or("silu"), "silu")?;
        }
        fixed("tie_word_embeddings", self.tie_word_embeddings, tied)?;
        fixed("attention_bias", self.attention_bias, false)?;
        fixed("mlp_bias", self.mlp_bias, false)
    }
}

/// Checks the config of a Qwen3 of `N` layers over axes `S`. Its `sliding_window` applies only
/// where `use_sliding_window` turns it on.
pub(crate) fn qwen3<S: Shape, const N: usize, const TIED: bool>(
    config: &Value,
) -> Result<(), Refusal> {
    let read: Config = parse(config)?;
    read.check::<S, N>(qwen3::EPSILON, TIED)?;
    fixed("use_sliding_window", read.use_sliding_window, false)?;
    // The load binds this spectrum, so one it cannot bind is refused before a weight is read.
    let spectrum = Rotary::read(config)?;
    spectrum.bind::<<S::First as Attention>::Head>().map(drop)
}

/// Checks the config of a model of Llama's tree, of `N` layers over axes `S`.
pub(crate) fn llama<S: Shape, const N: usize>(config: &Value) -> Result<(), Refusal> {
    let read: Config = parse(config)?;
    read.check::<S, N>(llama::EPSILON, false)?;
    fixed("sliding_window", read.sliding_window, None)?;
    let spectrum = Rotary::read(config)?;
    spectrum.bind::<<S::First as Attention>::Head>().map(drop)
}

/// Refuses a rescaled rotary spectrum, which a model whose rotary table is unscaled cannot hold.
pub(crate) fn unscaled(config: &Value) -> Result<(), Refusal> {
    Rotary::read(config)?.unscaled().map(drop)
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

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_kernels::models::decoder::llama::{DEPTH, Dimensions};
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

    /// The published config of a size, whose head width the hidden one implies, is served, and one
    /// whose value the size fixes otherwise is unsupported by that field.
    #[test]
    fn refuses_each_value_the_size_fixes() {
        llama::<Dimensions, DEPTH>(&published()).unwrap();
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
        ] {
            let mut config = published();
            config[field] = value;
            match llama::<Dimensions, DEPTH>(&config) {
                Err(Refusal::Unsupported(reason)) => {
                    assert!(reason.starts_with(field), "{field}: {reason}")
                }
                other => panic!("{field}: {other:?}"),
            }
        }
        let mut config = published();
        config["rope_theta"] = json!("500000");
        let malformed = llama::<Dimensions, DEPTH>(&config);
        assert!(
            matches!(malformed, Err(Refusal::Invalid(_))),
            "{malformed:?}"
        );
    }
}
