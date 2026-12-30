//! Leaves that stream a span of keys and values past a resident block of queries.
//!
//! A block has `4 * HeadSlices` rows and a span as many keys, so each slice holds four rows of one
//! key-value head. Value channels are followed by ones, whose products carry the softmax mass.

use super::shared::{self, ValueChannels};
pub use super::shared::{add_products, keep_product, load_peaks, mass, normalize_coded};
use super::{BlockTable, HeadSpill, Reach};

use crate::primitives::{Transport, contramap};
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
pub const LOWEST: u32 = 0xff7f_0000;

#[derive(Clone, Debug)]
pub struct ClusterHeads<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for ClusterHeads<KvHeads> {
    const NAME: Ident = Ident::new("ChunkClusterHeads");
    const SIZE: usize = {
        let half = KvHeads::SIZE.div_ceil(2);
        if half < 4 { half } else { 4 }
    };
}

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

#[derive(Clone, Debug)]
pub struct QueryBlocks<Q, KvHeads>(PhantomData<(Q, KvHeads)>);

impl<Q: AxisName, KvHeads: AxisName> AxisName for QueryBlocks<Q, KvHeads> {
    const NAME: Ident = Ident::new("ChunkQueryBlocks");
    const SIZE: usize = {
        assert!(Q::SIZE.is_multiple_of(Queries::<KvHeads>::SIZE));
        Q::SIZE / Queries::<KvHeads>::SIZE
    };
}

#[derive(Clone, Debug)]
pub struct Spans<KvHeads, W>(PhantomData<(KvHeads, W)>);

impl<KvHeads: AxisName, W: AxisName> AxisName for Spans<KvHeads, W> {
    const NAME: Ident = Ident::new("ChunkSpans");
    const SIZE: usize = {
        let keys = Reach::<W>::SIZE;
        assert!(keys.is_multiple_of(Keys::<KvHeads>::SIZE));
        keys / Keys::<KvHeads>::SIZE
    };
}

pub type Channels<Head> = ValueChannels<Head, 32>;

pub fn regroup_rows<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    device: &mut Device,
    coded: &Coded<Chips, KvHeads, Groups, Head>,
) -> Grouped<Chips, KvHeads, Groups, Head> {
    contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Main) }, (), _>(
        device,
        coded.view(),
    )
}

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
