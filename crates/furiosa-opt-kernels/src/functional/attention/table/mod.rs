//! Index operands: byte offsets of indexed rows and the block tables, extents and visibility of
//! a paged history, which a gather or scatter and the attention over the history read.

use crate::functional::attention::gqa::Cache;
use crate::functional::embedding::gather::RowStorage;
use crate::functional::linear::Groups;
use crate::primitives;
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::Chip;
use crate::tensor::cache::Block;
use crate::tensor::layout::{
    BroadcastClusters as Cluster, BroadcastSlices, Packets, RowGroups as Layout, Single,
};
use crate::tensor::scalar::Packet;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

const _: () = assert!(Cache::SIZE.is_power_of_two());

/// A value repeated over one packet.
type OfValue = primitives::order::Packets<m![1], m![1 # 8]>;

/// Byte offset from the source allocation or tensor base.
pub type Offset<Chips = m![1]> = HbmTensor<i32, Chips, m![Single]>;

pub type KeyValue<T> = (T, T);

pub(crate) type Offsets<Count, Chips = Chip> = KeyValue<HbmTensor<i32, Chips, m![Count]>>;

pub(crate) type Length<Chips = Chip> = HbmTensor<i32, Chips, m![1]>;

pub(crate) type Access<Width, Rows, D = f32, Chips = Chip> = (
    KeyValue<RowStorage<Width, D, Chips>>,
    (Offsets<Rows, Chips>, Length<Chips>),
);

/// Physical key/value byte offsets and additive visibility for an indexed attention read,
/// borrowed from wherever the call keeps them, so layers can read one count or bias.
pub struct Read<'a, Chips: M = Chip> {
    /// Number of logical rows to read from each offset list.
    pub count: &'a Length<Chips>,
    /// Key and value byte offsets in logical row order.
    pub offsets: &'a Selection<Chips>,
    /// Query-major additive mask over the selected rows.
    pub bias: &'a Slice<HbmTensor<f32, Chips, m![1]>>,
}

/// Key and value byte offsets of selected rows, one scalar per row.
pub type Selection<Chips = Chip> = KeyValue<Slice<HbmTensor<i32, Chips, m![1]>>>;

#[derive(Clone, Debug)]
pub struct BlockIndex;

impl AxisName for BlockIndex {
    const NAME: Ident = Ident::new("BlockIndex");
    const SIZE: usize = Cache::SIZE / Block::SIZE;
}

#[cfg(test)]
pub(crate) const TEST_TOKENS: usize = 8192;

/// Number of blocks each query reads in each statically sized attention window.
pub type BlockCounts<Rows, Windows, Chips = Chip> = HbmTensor<i32, Chips, m![Windows, Rows]>;

/// Marks a token outside the visible history; masked attention assigns it zero mass.
/// Kernels compare a staged bias with zero, so it masks as the device's own `-inf` masks do.
pub const PADDING_BIAS: f32 = -1e30;

/// The segment words: first row, rows, cached tokens, first block ID and block IDs.
pub(crate) const START: usize = 0;
pub(crate) const LEN: usize = 1;
pub(crate) const CACHED: usize = 2;
pub(crate) const TABLE: usize = 3;
/// The words of a segment.
pub const FIELDS: usize = 5;

axes![Fields = 5];
const _: () = assert!(Fields::SIZE == FIELDS);

/// The bytes from one row to the next of a table whose rows are the elements `S` of `D`.
pub struct Pitch<D, S>(PhantomData<(D, S)>);

impl<D: Scalar, S: M> Pitch<D, S> {
    /// The byte offset of one row index.
    #[inline(always)]
    pub fn of<O: M, Chips: M>(
        device: &mut Device,
        input: &HbmTensor<i32, Chips, m![1]>,
    ) -> HbmTensor<i32, Chips, O> {
        let packed = contramap::<HbmTensor<i32, Chips, m![1 # 8]>, { Transport::Tdma }, (), _>(
            device, input,
        );
        let input = contramap::<Packet<i32, Chips>, { Transport::Tdma }, (), _>(device, &packed);
        let offset = map(
            &mut *device,
            Map::<Packet<i32, Chips>, OfValue>::words(|index| {
                index.mul(const { (S::SIZE * D::BITS / 8) as i32 })
            }),
            input.view(),
        );
        contramap::<HbmTensor<i32, Chips, O>, { Transport::Tdma }, (), _>(device, &offset)
    }

    /// The byte offset of each token's row, a packet of eight per row group.
    #[inline(always)]
    pub fn each<O: M, Rows: AxisName, Chips: M>(
        device: &mut Device,
        ids: &HbmTensor<i32, Chips, Packets<Rows>>,
    ) -> HbmTensor<i32, Chips, O> {
        let ids = contramap::<
            DmTensor<i32, Chips, Cluster, BroadcastSlices, Packets<Rows>>,
            { Transport::Tdma },
            (),
            _,
        >(device, ids);
        let offsets = map(
            &mut *device,
            Map::<
                DmTensor<i32, Chips, Cluster, BroadcastSlices, Packets<Rows>>,
                primitives::order::Packets<m![{ Groups<Rows> }], m![{ Layout<Rows>::Lanes } # 8]>,
            >::words(|id| id.mul(const { (S::SIZE * D::BITS / 8) as i32 })),
            ids.view(),
        );
        contramap::<HbmTensor<i32, Chips, O>, { Transport::Tdma }, (), _>(device, &offsets)
    }
}

#[cfg(test)]
pub(crate) fn block_counts<Rows: AxisName, Windows: AxisName>(
    lengths: impl IntoIterator<Item = i32>,
) -> HostTensor<i32, m![Windows, Rows]> {
    let lengths: Vec<_> = lengths.into_iter().collect();
    assert_eq!(lengths.len(), Rows::SIZE);
    HostTensor::from_vec((0..Windows::SIZE).flat_map(|window| {
        lengths.iter().map(move |&length| {
            (length.max(0) as usize)
                .saturating_sub(window * Cache::SIZE)
                .min(Cache::SIZE)
                .div_ceil(Block::SIZE) as i32
        })
    }))
}
