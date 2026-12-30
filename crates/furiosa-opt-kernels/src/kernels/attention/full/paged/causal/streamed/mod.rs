//! Leaves that stream a span of keys and values past a resident block of queries.
//!
//! A block has `4 * HeadSlices` rows and a span as many keys, so each slice holds four rows of one
//! key-value head. Value channels are followed by ones, whose products carry the softmax mass.

use super::shared::{self, ValueChannels};
pub use super::shared::{
    LOWEST, add_products, keep_product, load_peaks, mass, normalize_coded, regroup_rows,
};
use super::{BlockTable, HeadSpill, Reach};

use crate::kernels::attention::full::Pieces;
use crate::kernels::attention::full::paged::gqa::items::LocalHeads;
use crate::tensor::cache::{Block, KeyValue};
use furiosa_opt_std::prelude::*;
pub use land::{decode_keys, decode_live_values, decode_values, land_queries, land_span};
pub use layout::*;
pub use mask::{
    bound_rows, dead_distance, dead_grid, dead_tags, hide_beyond, limit_at, limit_none,
    spread_positions,
};
pub use score::{register_queries, score, visible_peaks};
pub use state::{decay_peak, decay_product, held_peak, keep_peak, raise_peak, share_operand};
use std::marker::PhantomData;
pub use weigh::{exponents, register_weights, weigh};

mod land;
mod layout;
mod mask;
mod score;
mod state;
mod weigh;

axes![Limits = 3];

pub const NONE: usize = 0;
pub const DIAGONAL: usize = 1;

pub const HIDDEN: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

pub type ClusterHeads<KvHeads> = LocalHeads<KvHeads>;
pub type PerCluster<KvHeads> = Symbol<ClusterHeads<KvHeads>>;

#[derive(Clone, Debug)]
pub struct HeadSlices<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for HeadSlices<KvHeads> {
    const NAME: Ident = Ident::new("ChunkHeadSlices");
    const SIZE: usize = 256 / ClusterHeads::<KvHeads>::SIZE;
}

#[derive(Clone, Debug)]
pub struct Queries<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for Queries<KvHeads> {
    const NAME: Ident = Ident::new("ChunkBlockRows");
    const SIZE: usize = 4 * HeadSlices::<KvHeads>::SIZE;
}

#[derive(Clone, Debug)]
pub struct Keys<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for Keys<KvHeads> {
    const NAME: Ident = Ident::new("ChunkSpanKeys");
    const SIZE: usize = Queries::<KvHeads>::SIZE;
}

pub type QueryBlocks<Q, KvHeads> = Pieces<Q, Queries<KvHeads>>;
pub type Spans<KvHeads, W> = Pieces<Reach<W>, Keys<KvHeads>>;

pub type Channels<Head> = ValueChannels<Head, 32>;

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
    shared::store_rows::<_, _, _, _, _, _, _, _, QueryBlocks<All, KvHeads>, Queries<KvHeads>>(
        device, rows, spill, block,
    );
}
