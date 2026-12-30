//! Leaves that stream a block of queries past a resident span of keys and values.
//!
//! A span has 2048 keys and a block 1024 rows; a slice holds 64 keys of two key-value heads, one
//! head in registers at a time. Value channels are followed by ones, whose sums are the mass.

use super::shared::{self, ValueChannels};
pub use super::shared::{
    LOWEST, add_products, keep_product, load_peaks, mass, normalize_coded, regroup_rows,
};
use super::{BlockTable, HeadSpill, Reach};

use crate::kernels::attention::full::Pieces;
use crate::tensor::cache::{Block, KeyValue};
pub use decode::{decode_keys, decode_values, transpose_values};
use furiosa_opt_std::prelude::*;
pub use land::{land_queries, land_span};
pub use layout::*;
pub use mask::{bound_rows, hidden_tags, key_grid, past_bound, position_operand, shift_positions};
pub use product::held_product;
pub use sample::{register_sample, sample_peak, sample_score};
pub use score::{register_keys, register_values, score, score_exponents, score_shifted};
pub use state::{clear_hidden, held_peak, keep_peak, span_peak, visible_exponents, visible_peak};
pub use weigh::weigh;

mod decode;
mod land;
mod layout;
mod mask;
mod product;
mod sample;
mod score;
mod state;
mod weigh;

axes![Keys = 2048, Queries = 1024];

pub const TILE_ROWS: usize = 128;
pub const SLICE_KEYS: usize = 64;
pub const KEY_SLICE_LEVELS: usize = 5;
pub const CEILING: f32 = 2.5e30;

pub const ABSENT: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

pub const CLEARED: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

pub const SECOND_CLEARED: TagGuard =
    TagGuard::matches([BitReq::Ignore, BitReq::Zero, BitReq::Ignore, BitReq::Ignore]);

pub type Channel<Head> = ValueChannels<Head, 16>;

pub type QueryBlocks<All> = Pieces<All, Queries>;
pub type Spans<W> = Pieces<Reach<W>, Keys>;

pub fn store_rows<
    Chips: M + 'static,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
>(
    device: &mut Device,
    rows: &Grouped<Chips, KvHeads, Groups, Head>,
    spill: &mut HeadSpill<Chips, All, KvHeads, Groups, Head>,
    block: usize,
) {
    shared::store_rows::<_, _, _, _, _, _, _, _, QueryBlocks<All>, Queries>(
        device, rows, spill, block,
    );
}
