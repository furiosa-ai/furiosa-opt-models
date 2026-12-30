//! [`flat_map`]: the rows that indices name at run time, read or written.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Command;
use super::hardware::engine::Prefix;

mod gather;
mod scatter;
mod stack;

/// Tables of one layout, each its own allocation.
type Stack<D, Chip, Table> = Slice<HbmTensor<D, Chip, Table>>;

/// The transfer of [`flat_map`].
pub struct FlatMap<Dst, Order>(PhantomData<fn() -> (Dst, Order)>);

/// The part `Row` of a table's mapping that an offset picks, and the `Width` it moves for each.
pub struct Keyed<Row, Width>(PhantomData<fn() -> (Row, Width)>);

/// One entry of a stack of tables, to read rows of.
pub struct Entry<'a, D: MaterializableScalar, Chip: M, Table: M> {
    stack: &'a Stack<D, Chip, Table>,
    at: usize,
}

impl<'a, D: MaterializableScalar, Chip: M, Table: M> Entry<'a, D, Chip, Table> {
    /// # Safety
    ///
    /// The stack's tables follow one another in memory, and every offset looked up in the entry
    /// names a row of it: the hardware steps from table to table and checks no offset.
    pub const unsafe fn unchecked(stack: &'a Stack<D, Chip, Table>, at: usize) -> Self {
        Self { stack, at }
    }
}

/// One entry of a stack of tables, to write rows of.
pub struct EntryMut<'a, D: MaterializableScalar, Chip: M, Table: M> {
    stack: &'a mut Stack<D, Chip, Table>,
    at: usize,
}

impl<'a, D: MaterializableScalar, Chip: M, Table: M> EntryMut<'a, D, Chip, Table> {
    /// # Safety
    ///
    /// As for [`Entry::unchecked`].
    pub const unsafe fn unchecked(stack: &'a mut Stack<D, Chip, Table>, at: usize) -> Self {
        Self { stack, at }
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
