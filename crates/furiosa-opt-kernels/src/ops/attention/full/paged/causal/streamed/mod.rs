//! Leaves that stream a span of keys and values past a resident block of queries.
//!
//! A block has `4 * HeadSlices` rows and a span as many keys, so each slice holds four rows of one
//! key-value head. Value channels are followed by ones, whose products carry the softmax mass.

use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{BlockTable, HeadSpill, Reach};
use crate::tensor::cache::{Block, KeyValue};

mod land;
mod layout;
mod mask;
mod normalize;
mod score;
mod state;
mod weigh;

pub use land::{DecodeKeys, DecodeLiveValues, DecodeValues, LandQueries, LandSpan};
pub use layout::*;
pub use mask::{
    BoundRows, DeadDistance, DeadGrid, DeadTags, HideBeyond, LimitAt, LimitNone, SpreadPositions,
};
pub use normalize::{Mass, NormalizeCoded, RegroupRows, StoreRows};
pub use score::{Peaks as VisiblePeaks, RegisterQueries, Score};
pub use state::{
    AddProducts, DecayPeak, DecayProduct, HeldPeak, KeepPeak, KeepProduct, PeakOperand, RaisePeak,
    ShareOperand,
};
pub use weigh::{Exponents, RegisterWeights, Weigh};

axes![Limits = 3, Summand = 2];

pub const NONE: usize = 0;
pub const DIAGONAL: usize = 1;
pub const NEXT: usize = 2;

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

#[derive(Clone, Debug)]
pub struct Channels<Head>(PhantomData<Head>);

impl<Head: AxisName> AxisName for Channels<Head> {
    const NAME: Ident = Ident::new("ChunkChannels");
    const SIZE: usize = Head::SIZE + 32;
}

/// `1` when `value < bound`, else `0`, as a loop count.
pub fn below(value: usize, bound: usize) -> usize {
    (bound - value.min(bound)).min(1)
}
