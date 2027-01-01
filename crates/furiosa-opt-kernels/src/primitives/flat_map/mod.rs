//! [`flat_map`]: the rows that indices name at run time, read or written.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Command;
use super::hardware::engine::Prefix;
use crate::tensor::cache::{Blocks, KeyValue, Layer, Pool};

pub(crate) use passing::Passing;

mod gather;
mod part;
mod passing;
mod scatter;
mod stack;

/// Tables of one layout, each its own allocation.
type Stack<D, Chip, Table> = Slice<HbmTensor<D, Chip, Table>>;

/// The transfer of [`flat_map`].
pub struct FlatMap<Dst, Order>(PhantomData<fn() -> (Dst, Order)>);

/// The part `Row` of a table's mapping that an offset picks, and the `Width` it moves for each.
pub struct Keyed<Row, Width>(PhantomData<fn() -> (Row, Width)>);

/// One entry of the KV cache, borrowed to read rows from it on, or mutably to write them. No kernel
/// checks an offset looked up in it: whoever [made the cache](Blocks::from_buffers) answers for all.
pub struct Entry<S> {
    stack: S,
    at: usize,
}

impl Entry<()> {
    /// The first entry of a layer of the KV cache.
    #[inline(always)]
    pub fn from_layer<Heads: AxisName, Head: AxisName, Block: AxisName, D: Scalar, Chip: M>(
        layer: Layer<&Blocks<Heads, Head, Block, D, Chip>>,
    ) -> Entry<&Stack<D, Chip, m![Block, KeyValue, Heads, Head]>> {
        Entry {
            stack: &layer.blocks.tokens,
            at: layer.entry,
        }
    }

    /// [`from_layer`](Self::from_layer), to write.
    #[inline(always)]
    pub fn from_layer_mut<Heads: AxisName, Head: AxisName, Block: AxisName, D: Scalar, Chip: M>(
        layer: Layer<&mut Blocks<Heads, Head, Block, D, Chip>>,
    ) -> Entry<&mut Stack<D, Chip, m![Block, KeyValue, Heads, Head]>> {
        Entry {
            stack: &mut layer.blocks.tokens,
            at: layer.entry,
        }
    }

    /// Table `first` of a pool.
    #[inline(always)]
    pub fn from_pool<D: Scalar, Chip: M, Table: M>(
        pool: &Pool<D, Chip, Table>,
        first: usize,
    ) -> Entry<&Stack<D, Chip, Table>> {
        Entry {
            stack: &pool.tables,
            at: first,
        }
    }

    /// [`from_pool`](Self::from_pool), to write.
    #[inline(always)]
    pub fn from_pool_mut<D: Scalar, Chip: M, Table: M>(
        pool: &mut Pool<D, Chip, Table>,
        first: usize,
    ) -> Entry<&mut Stack<D, Chip, Table>> {
        Entry {
            stack: &mut pool.tables,
            at: first,
        }
    }
}

/// How many of the `Row`s of each batch are read: its own of `counts`, less the `skip` before them.
///
/// With `OVERFETCH` a batch is read as far as the longest, and holds anything past its own count.
pub struct Lengths<'a, Row, Counts, const OVERFETCH: bool = false> {
    counts: &'a Counts,
    skip: i32,
    row: PhantomData<fn() -> Row>,
}

impl<'a, Row, Counts, const OVERFETCH: bool> Lengths<'a, Row, Counts, OVERFETCH> {
    pub const fn new(counts: &'a Counts, skip: i32) -> Self {
        Self {
            counts,
            skip,
            row: PhantomData,
        }
    }
}

/// The rows of a table that indices name at run time. An index is the byte offset of its row.
///
/// - Into data memory it gathers `(table, offsets)`: `Dst` holds the named rows one after another.
///   With a [`Prefix`] it gathers those of the first offsets alone, and with the part of a tensor to
///   take them, it returns nothing.
/// - Into HBM it scatters `(table, offsets, updates)`: the rows of the updates go where the offsets
///   name, and the rest of the table stays.
/// - A stack of tables, or one [`Entry`] of it, stands where a table does.
/// - [`Lengths`] stands where a [`Prefix`] does, for a number of rows of each batch.
///
/// An expert's rows gathered before its projection and scattered after it are the two halves of a
/// dispatch.
///
/// `Order` is a [`Keyed`] of a table, whose mapping may hold its rows anywhere. Where a table of a
/// stack is itself what an offset picks, it is `()`.
///
/// `flat_map::<Dst, Keyed<Row, Width>, _>(device, (&table, &offsets))`
pub fn flat_map<Dst, Order, Args>(
    device: &mut Device,
    args: Args,
) -> <FlatMap<Dst, Order> as Command<Args>>::Output
where
    FlatMap<Dst, Order>: Command<Args>,
{
    FlatMap(PhantomData).execute(device, args)
}
