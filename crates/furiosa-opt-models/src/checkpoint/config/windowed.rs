//! What the config of a decoder of a sliding and a full attention group must declare.

use super::decoder::language;
use super::quantization::QuantConfig;
use super::{Refusal, fixed, parse};
use crate::Error;
use crate::checkpoint::View;
use furiosa_opt_kernels::functional::attention::geometry::QueryWidth;
use furiosa_opt_kernels::models::decoder::gemma4::{self, windowed};
use furiosa_opt_kernels::models::decoder::muse_glimmer;
use furiosa_opt_kernels::tensor::quantization::Quantization;
use furiosa_opt_std::prelude::AxisName;
use serde::Deserialize;
use serde_json::Value;

const LAYERS: [&str; 2] = ["sliding_attention", "full_attention"];

/// The fields both decoders read.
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

/// Refuses `source` unless `check` accepts its language config and its projections are stored as
/// `quantization`, but for the modules `excluded` names.
fn admit(
    source: View<'_>,
    check: impl FnOnce(&Value) -> Result<(), Refusal>,
    (quantization, kv_cache): (Quantization, bool),
    mut excluded: Vec<String>,
) -> Result<(), Error> {
    language(source.config())
        .and_then(|text| check(&text))
        .map_err(|refusal| refusal.at(source.config_name()))?;
    if let Some(asked) = source.quantization() {
        return Err(Error::Unsupported {
            name: "quantization".into(),
            reason: format!("the load quantizes to {asked}, compiled {quantization}"),
        });
    }
    let declared = source.declaration()?;
    let declared = declared.ok_or_else(|| Refusal::Unsupported("found none".into()));
    let declared = declared.and_then(QuantConfig::parse).and_then(|mut found| {
        fixed("quantization", found.quantization, quantization)?;
        found.excluded.sort_unstable();
        excluded.sort_unstable();
        fixed("excluded modules", found.excluded, excluded)?;
        fixed("kv_cache_scheme", found.kv_cache, kv_cache)
    });
    declared.map_err(|refusal| refusal.at("config.json:quantization_config"))
}

pub(crate) fn muse_glimmer(source: View<'_>) -> Result<(), Error> {
    use muse_glimmer::{
        EPSILON, FULL, FullWindows, Head, Hidden, Intermediate, KvHeads, PERIOD, Queries, SLIDING,
        THETA, Vocabulary, WINDOW,
    };

    #[derive(Deserialize)]
    struct Own {
        layer_rope_theta: Vec<f64>,
        rope_parameters: Rope,
    }

    const {
        assert!(QueryWidth::<4096>::SIZE == Queries::SIZE * Head::SIZE);
    }
    let excluded = ["re:.*vision.*", "lm_head", "re:.*embed_tokens.*"];
    let check = |text: &Value| {
        parse::<Fields>(text)?.check(&Compiled {
            sizes: [
                Hidden::SIZE,
                Intermediate::SIZE,
                Queries::SIZE,
                KvHeads::SIZE,
                Head::SIZE,
                Vocabulary::SIZE,
            ],
            layers: SLIDING + FULL,
            period: PERIOD,
            window: WINDOW,
            positions: FullWindows::SIZE * KEYS,
            epsilon: f32::from_bits(EPSILON as u32),
            activation: "silu",
            tied: false,
        })?;
        let own: Own = parse(text)?;
        let bases: Vec<_> = (1..=SLIDING + FULL)
            .map(|layer| match layer.is_multiple_of(PERIOD) {
                true => 0.0,
                false => f64::from(THETA),
            })
            .collect();
        fixed("layer_rope_theta", own.layer_rope_theta, bases)?;
        let compiled = Rope::new("default", THETA, None);
        fixed("rope_parameters", own.rope_parameters, compiled)
    };
    let stored = (Quantization::FP8_BLOCK, false);
    admit(source, check, stored, excluded.map(str::to_owned).into())
}

/// Gemma 4's language model beside its vision tower, which the load leaves unread.
pub(crate) fn gemma4(source: View<'_>) -> Result<(), Error> {
    use windowed::{
        FEED_FORWARD, FULL, Hidden, Intermediate, Queries, SLIDING, THETA, Vocabulary, WINDOW,
        full, sliding,
    };

    #[derive(Deserialize)]
    struct Own {
        num_global_key_value_heads: usize,
        global_head_dim: usize,
        attention_k_eq_v: bool,
        #[serde(default)]
        enable_moe_block: bool,
        #[serde(default)]
        use_double_wide_mlp: bool,
        #[serde(default)]
        num_kv_shared_layers: usize,
        #[serde(default)]
        hidden_size_per_layer_input: usize,
        rope_parameters: Ropes,
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct Ropes {
        sliding_attention: Rope,
        full_attention: Rope,
    }

    let attentions =
        (0..SLIDING + FULL).map(|layer| format!("model.language_model.layers.{layer}.self_attn*"));
    let excluded = (["lm_head", "model.embed_vision*", "model.vision_tower*"].into_iter())
        .map(str::to_owned)
        .chain(attentions)
        .collect();
    let check = |text: &Value| {
        parse::<Fields>(text)?.check(&Compiled {
            sizes: [
                Hidden::SIZE,
                Intermediate::SIZE,
                Queries::SIZE,
                sliding::Heads::SIZE,
                sliding::Head::SIZE,
                Vocabulary::SIZE,
            ],
            layers: SLIDING + FULL,
            period: gemma4::PERIOD,
            window: WINDOW,
            positions: full::Windows::SIZE * KEYS,
            epsilon: 1e-6,
            activation: "gelu_pytorch_tanh",
            tied: true,
        })?;
        let own: Own = parse(text)?;
        let heads = own.num_global_key_value_heads;
        fixed("num_global_key_value_heads", heads, full::Heads::SIZE)?;
        fixed("global_head_dim", own.global_head_dim, full::Head::SIZE)?;
        fixed("attention_k_eq_v", own.attention_k_eq_v, true)?;
        fixed("enable_moe_block", own.enable_moe_block, false)?;
        fixed("use_double_wide_mlp", own.use_double_wide_mlp, false)?;
        fixed("num_kv_shared_layers", own.num_kv_shared_layers, 0)?;
        let inputs = own.hidden_size_per_layer_input;
        fixed("hidden_size_per_layer_input", inputs, 0)?;
        let fraction = full::Rotated::SIZE as f64 / full::Head::SIZE as f64;
        let compiled = Ropes {
            sliding_attention: Rope::new("default", THETA[0], None),
            full_attention: Rope::new("proportional", THETA[1], Some(fraction)),
        };
        fixed("rope_parameters", own.rope_parameters, compiled)
    };
    admit(source, check, (FEED_FORWARD, true), excluded)
}

/// The keys one cache window holds.
const KEYS: usize = furiosa_opt_kernels::functional::attention::gqa::Cache::SIZE;
