//! The rows of a request that the kernels are compiled for.

use super::embeddings::Chips;
use crate::functional::shape::packed::Span;
use furiosa_opt_std::prelude::{M, Symbol};

pub const DEFAULT_MAX_TEXT: usize = 2048;
/// The rows of the longest prompt, all of them work.
pub type PromptRows = Symbol<Span<DEFAULT_MAX_TEXT, DEFAULT_MAX_TEXT>>;
pub const PARTS: usize = Chips::SIZE;
pub const AUDIO_ROWS: usize = 112;
pub const VIDEO_ROWS: usize = 9_328;
