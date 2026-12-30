//! Ministral 3's language model in BF16, over the decoder family's loop.

use crate::models::decoder::{self, Config, llama};

/// The model's dimensions.
pub const CONFIG: Config = Config {
    intermediate: 16384,
    // Half the declared 262144 positions, the longest context another decoder of this attention
    // compiles; more windows take more tiles a row.
    windows: 256,
    tempered: true,
    ..super::CONFIG
};

/// `num_hidden_layers`.
pub const DEPTH: usize = CONFIG.layers;

pub type ForCausalLM = decoder::Model<CONFIG, llama::Dense<CONFIG>, DEPTH, { super::NORM_EPSILON }>;
