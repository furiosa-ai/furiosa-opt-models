//! Leaves that stream a block of queries past a resident span of keys and values.
//!
//! A span has 2048 keys and a block 1024 rows; a slice holds 64 keys of two key-value heads, one
//! head in registers at a time. Value channels are followed by ones, whose sums are the mass.

pub use super::shared::{AddProducts, KeepProduct, Mass, NormalizeCoded, PeakOperand};
use super::shared::{ValueChannels, store_rows};
use super::{BlockTable, HeadSpill, Reach};
use crate::Module;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Main};
use crate::tensor::cache::{Block, KeyValue};
pub use decode::{DecodeKeys, DecodeValues, TransposeValues};
use furiosa_opt_std::prelude::*;
pub use land::{LandQueries, LandSpan};
pub use layout::*;
pub use mask::{BoundRows, HiddenTags, KeyGrid, PastBound, PositionOperand, ShiftPositions};
pub use product::HeldProduct;
pub use sample::{RegisterSample, SamplePeak, SampleScore};
pub use score::{RegisterKeys, RegisterValues, Score, ScoreExponents, ScoreShifted};
pub use state::{ClearHidden, HeldPeak, KeepPeak, SpanPeak, VisibleExponents, VisiblePeak};
use std::marker::PhantomData;
pub use weigh::Weigh;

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
pub const LOWEST: u32 = 0xff7f_0000;

pub const ABSENT: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

pub const CLEARED: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

pub const SECOND_CLEARED: TagGuard =
    TagGuard::matches([BitReq::Ignore, BitReq::Zero, BitReq::Ignore, BitReq::Ignore]);

pub type Channel<Head> = ValueChannels<Head, 16>;

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct RegroupRows;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName>
    Module<&Coded<Chips, KvHeads, Groups, Head>> for RegroupRows
{
    type Output = Grouped<Chips, KvHeads, Groups, Head>;

    fn forward(
        &self,
        device: &mut Device,
        coded: &Coded<Chips, KvHeads, Groups, Head>,
    ) -> Self::Output {
        Contramap::<_, Direct<Main>>::new().forward(device, coded.view())
    }
}

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct StoreRows;

impl<Chips: M + 'static, KvHeads: AxisName, Groups: AxisName, Head: AxisName, All: AxisName>
    Module<(
        &Grouped<Chips, KvHeads, Groups, Head>,
        &mut HeadSpill<Chips, All, KvHeads, Groups, Head>,
        usize,
    )> for StoreRows
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (rows, spill, block): (
            &Grouped<Chips, KvHeads, Groups, Head>,
            &mut HeadSpill<Chips, All, KvHeads, Groups, Head>,
            usize,
        ),
    ) -> Self::Output {
        store_rows::<_, _, _, _, _, _, _, _, QueryBlocks<All>, Queries>(device, rows, spill, block);
    }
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
