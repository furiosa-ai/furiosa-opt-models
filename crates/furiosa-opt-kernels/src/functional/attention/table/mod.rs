//! Index operands: byte offsets of indexed rows and the blocks and visibility of a paged history,
//! which a gather or scatter and the attention over the history read.

use crate::functional::embedding::gather::RowStorage;
use crate::tensor::layout::Single;
use crate::tensor::{Chip, cache::Block, prelude::*};

/// Byte offset from the source allocation or tensor base.
pub type Offset<Chips = m![1]> = HbmTensor<i32, Chips, m![Single]>;

pub type KeyValue<T> = (T, T);

pub(crate) type Offsets<Count, Chips = Chip> = KeyValue<HbmTensor<i32, Chips, m![Count]>>;

pub(crate) type Length<Chips = Chip> = HbmTensor<i32, Chips, m![1]>;

pub(crate) type Access<Width, Rows, D = f32, Chips = Chip> = (
    KeyValue<RowStorage<Width, D, Chips>>,
    (Offsets<Rows, Chips>, Length<Chips>),
);

/// What an indexed attention read takes, borrowed from wherever the call keeps it, so layers can read
/// one count or bias: the rows to read, their key and value byte offsets in logical row order, and
/// the query-major additive mask over them.
pub type Read<'a, Chips = Chip> = (
    &'a Length<Chips>,
    &'a Selection<Chips>,
    &'a Slice<HbmTensor<f32, Chips, m![1]>>,
);

/// Key and value byte offsets of selected rows, one scalar per row.
pub type Selection<Chips = Chip> = KeyValue<Slice<HbmTensor<i32, Chips, m![1]>>>;

/// The cache blocks of a 512-token window.
#[derive(Clone, Debug)]
pub struct BlockIndex;

impl AxisName for BlockIndex {
    const NAME: Ident = Ident::new("BlockIndex");
    const SIZE: usize = 512 / Block::SIZE;
}

/// Marks a token outside the visible history; masked attention assigns it zero mass.
/// Kernels compare a staged bias with zero, so it masks as the device's own `-inf` masks do.
pub const PADDING_BIAS: f32 = -1e30;

/// The words of a segment: first row, rows, cached tokens, first block ID and block IDs.
pub const FIELDS: usize = 5;

axes![Fields = 5];
const _: () = assert!(Fields::SIZE == FIELDS);
