//! Leaves that stream a block of queries past a resident span of keys and values.
//!
//! A span has 2048 keys and a block 1024 rows; a slice holds 64 keys of two key-value heads, one
//! head in registers at a time. Value channels are followed by ones, whose sums are the mass.

use std::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{BlockTable, HeadSpill, Reach};
use crate::tensor::cache::{Block, KeyValue};

mod decode;
mod land;
mod layout;
mod mask;
mod normalize;
mod product;
mod sample;
mod score;
mod state;
mod weigh;

pub use decode::{DecodeKeys, DecodeValues, TransposeValues};
pub use land::{LandQueries, LandSpan};
pub use layout::*;
pub use mask::{BoundRows, HiddenTags, KeyGrid, PastBound, PositionOperand, ShiftPositions};
pub use normalize::{Mass, NormalizeCoded, RegroupRows, StoreRows};
pub use product::{AddProducts, HeldProduct, KeepProduct};
pub use sample::{RegisterSample, SamplePeak, SampleScore};
pub use score::{RegisterKeys, RegisterValues, Score, ScoreExponents, ScoreShifted};
pub use state::{
    ClearHidden, HeldPeak, KeepPeak, PeakOperand, SpanPeak, VisibleExponents, VisiblePeak,
};
pub use weigh::Weigh;

axes![Keys = 2048, Queries = 1024, Summand = 2];

pub const TILE_ROWS: usize = 128;
pub const SLICE_KEYS: usize = 64;
pub const KEY_SLICE_LEVELS: usize = 5;
pub const SPAN_BLOCKS: usize = Keys::SIZE / Queries::SIZE;
pub const CEILING: f32 = 2.5e30;
pub const LOWEST: u32 = 0xff7f_0000;

pub const ABSENT: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
pub const CLEARED: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
pub const SECOND_CLEARED: TagGuard =
    TagGuard::matches([BitReq::Ignore, BitReq::Zero, BitReq::Ignore, BitReq::Ignore]);

#[derive(Clone, Debug)]
pub struct Channel<Head>(PhantomData<Head>);

impl<Head: AxisName> AxisName for Channel<Head> {
    const NAME: Ident = Ident::new("ValueAndOnes");
    const SIZE: usize = Head::SIZE + 16;
}

#[derive(Clone, Debug)]
pub struct QueryBlocks<All>(PhantomData<All>);

impl<All: AxisName> AxisName for QueryBlocks<All> {
    const NAME: Ident = Ident::new("QueryBlocks");
    const SIZE: usize = {
        assert!(All::SIZE.is_multiple_of(Queries::SIZE));
        All::SIZE / Queries::SIZE
    };
}

#[derive(Clone, Debug)]
pub struct Spans<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Spans<W> {
    const NAME: Ident = Ident::new("KeySpans");
    const SIZE: usize = {
        let keys = Reach::<W>::SIZE;
        assert!(keys.is_multiple_of(Keys::SIZE));
        keys / Keys::SIZE
    };
}
