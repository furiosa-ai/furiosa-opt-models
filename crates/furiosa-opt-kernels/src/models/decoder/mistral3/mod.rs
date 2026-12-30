//! Mistral 3's language model, Ministral 3 14B in BF16: Llama's layer over Mistral NeMo's width, each
//! query scaled by its position's temperature.

use crate::models::decoder::{self, Config, llama, mistral};

mod schedule;

/// The model's dimensions.
pub const CONFIG: Config = Config {
    intermediate: 16384,
    // Half the declared 262144 positions, the longest context another decoder of this attention
    // compiles; more windows take more tiles a row.
    windows: 256,
    tempered: true,
    ..mistral::CONFIG
};

/// `num_hidden_layers`.
pub const DEPTH: usize = CONFIG.layers;

/// `rms_norm_eps`, Mistral NeMo's.
pub const EPSILON: usize = mistral::NORM_EPSILON;

/// The layer of BF16 weights, Llama's.
pub type Dense = llama::Dense<CONFIG>;

/// The causal model: the text half of `Mistral3ForConditionalGeneration`.
pub type Mistral3ForCausalLM = decoder::Model<CONFIG, Dense, DEPTH, EPSILON>;
