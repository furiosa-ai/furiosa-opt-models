//! Geometry shared by request packing.

use super::super::embeddings::Chips;
use furiosa_opt_std::prelude::M;

pub const DEFAULT_MAX_TEXT: usize = 2048;
pub const PARTS: usize = Chips::SIZE;
pub const TEXT_STRIP: usize = 16;
pub const ROW_BLOCK: usize = 256;
pub const AUDIO_ROWS: usize = 112;
pub const VIDEO_ROWS: usize = 9_328;
