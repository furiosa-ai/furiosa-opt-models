//! mT5: the T5 model over a 250112-token vocabulary.
//!
//! - Its checkpoints hold a head of their own, and its decoder's rows are never scaled before it.

use super::t5;
use furiosa_opt_std::prelude::*;

axes![Vocabulary = 250112];

/// The model of `E` encoder and `D` decoder layers whose feed-forward is `F`.
pub type Model<Width, KvWidth, Heads, F, const E: usize, const D: usize> =
    t5::Model<Vocabulary, Width, KvWidth, Heads, F, (), E, D>;
