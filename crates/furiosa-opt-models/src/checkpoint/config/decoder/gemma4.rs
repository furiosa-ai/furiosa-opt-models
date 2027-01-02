//! What the config of a Gemma 4 checkpoint must declare.

use super::{Compiled, Fields, Rope};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::checkpoint::config::common::{language::language, projections::Projections};
use crate::checkpoint::config::{fixed, parse};
use furiosa_opt_kernels::models::decoder::gemma4::{
    FEED_FORWARD, FULL, Hidden, Intermediate, Keys, PERIOD, Queries, SLIDING, THETA, Vocabulary,
    WINDOW, full, sliding,
};
use furiosa_opt_std::prelude::AxisName;
use serde::Deserialize;
use serde_json::Value;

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

/// Refuses a checkpoint other than of Gemma 4's language model; its vision tower, which the load
/// leaves unread, may lie beside it.
pub(crate) fn check(source: &Checkpoint) -> Result<(), Error> {
    let fields = |text: &Value| {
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
            period: PERIOD,
            window: WINDOW,
            positions: full::Windows::SIZE * Keys::SIZE,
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
    language(source.config())
        .and_then(|text| fields(&text))
        .map_err(|refusal| refusal.at(Checkpoint::CONFIG))?;
    let attentions: Vec<_> = (0..SLIDING + FULL)
        .map(|layer| format!("model.language_model.layers.{layer}.self_attn*"))
        .collect();
    let excluded: Vec<_> = (attentions.iter().map(String::as_str))
        .chain(["lm_head", "model.embed_vision*", "model.vision_tower*"])
        .collect();
    Projections::Stored(FEED_FORWARD).admits(source, &excluded)
}
