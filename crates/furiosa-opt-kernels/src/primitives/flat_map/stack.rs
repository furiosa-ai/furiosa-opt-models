//! Rows of a stack of tables read into data memory, or those of one entry of it.

use furiosa_opt_std::prelude::*;

use super::{Command, Entry, FlatMap, Keyed, Lengths, Stack};
use crate::primitives::Prefix;

/// The rows of a stack whose tables are the rows, or of all of its tables.
impl<'a, D, Chip, Table, Index, Cluster, Slice, Elem>
    Command<(&'a Stack<D, Chip, Table>, &'a HbmTensor<i32, Chip, Index>)>
    for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, ()>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (stack, offsets): (&'a Stack<D, Chip, Table>, &'a HbmTensor<i32, Chip, Index>),
    ) -> Self::Output {
        stack
            .gather::<m![1], Table>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma)
    }
}

/// [`Lengths`] of the rows of a stack.
impl<'a, D, Chip, Table, Row, Counts, Index, Cluster, Slice, Elem, const OVERFETCH: bool>
    Command<(
        &'a Stack<D, Chip, Table>,
        &'a HbmTensor<i32, Chip, Index>,
        Lengths<'a, Row, HbmTensor<i32, Chip, Counts>, OVERFETCH>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, ()>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
    Row: M,
    Counts: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (stack, offsets, lengths): (
            &'a Stack<D, Chip, Table>,
            &'a HbmTensor<i32, Chip, Index>,
            Lengths<'a, Row, HbmTensor<i32, Chip, Counts>, OVERFETCH>,
        ),
    ) -> Self::Output {
        if const { OVERFETCH } {
            stack
                .gather::<m![1], Table>()
                .by_byte_offsets(offsets)
                .prefix::<Row, Counts>(lengths.counts, lengths.skip)
                .overfetch()
                .to_dm(&mut device.tdma)
        } else {
            stack
                .gather::<m![1], Table>()
                .by_byte_offsets(offsets)
                .prefix::<Row, Counts>(lengths.counts, lengths.skip)
                .to_dm(&mut device.tdma)
        }
    }
}

/// The rows of one entry.
impl<'a, D, Chip, Table, Index, Cluster, Slice, Elem>
    Command<(
        Entry<&'a Stack<D, Chip, Table>>,
        &'a HbmTensor<i32, Chip, Index>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, ()>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (entry, offsets): (
            Entry<&'a Stack<D, Chip, Table>>,
            &'a HbmTensor<i32, Chip, Index>,
        ),
    ) -> Self::Output {
        // SAFETY: the maker of the cache answers for every offset looked up in it.
        unsafe {
            (entry.stack)
                .gather::<m![1], Table>()
                .by_byte_offsets(offsets)
                .entry(entry.at)
                .unchecked()
        }
        .to_dm(&mut device.tdma)
    }
}

/// Gathers rows of a stack by byte offsets from one of its entries.
impl<'a, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        Entry<&'a Stack<D, Chip, Table>>,
        &'a HbmTensor<i32, Chip, Index>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, Keyed<Row, Width>>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Row: M,
    Width: M,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (entry, offsets): (
            Entry<&'a Stack<D, Chip, Table>>,
            &'a HbmTensor<i32, Chip, Index>,
        ),
    ) -> Self::Output {
        // SAFETY: the entry's maker answers for every offset.
        unsafe {
            (entry.stack)
                .gather::<Row, Width>()
                .by_byte_offsets(offsets)
                .entry(entry.at)
                .unchecked()
        }
        .to_dm(&mut device.tdma)
    }
}

/// As above, for the first of the offsets alone, a number known at run time.
impl<'a, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        Entry<&'a Stack<D, Chip, Table>>,
        &'a HbmTensor<i32, Chip, Index>,
        Prefix<Index>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, Keyed<Row, Width>>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Row: M,
    Width: M,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (entry, offsets, live): (
            Entry<&'a Stack<D, Chip, Table>>,
            &'a HbmTensor<i32, Chip, Index>,
            Prefix<Index>,
        ),
    ) -> Self::Output {
        // SAFETY: the entry's maker answers for every offset.
        unsafe {
            (entry.stack)
                .gather::<Row, Width>()
                .by_byte_offsets(offsets)
                .entry(entry.at)
                .unchecked()
        }
        .sparse_prefix(live.0 as i32)
        .to_dm(&mut device.tdma)
    }
}

/// The rows of one entry, into a part of a tensor.
impl<'a, 'b, D, Chip, Table, Index, Cluster, Slice, Elem>
    Command<(
        Entry<&'a Stack<D, Chip, Table>>,
        &'a HbmTensor<i32, Chip, Index>,
        DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, ()>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (entry, offsets, into): (
            Entry<&'a Stack<D, Chip, Table>>,
            &'a HbmTensor<i32, Chip, Index>,
            DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        // SAFETY: the maker of the cache answers for every offset looked up in it.
        unsafe {
            (entry.stack)
                .gather::<m![1], Table>()
                .by_byte_offsets(offsets)
                .entry(entry.at)
                .unchecked()
        }
        .to_dm_view(&mut device.tdma, into);
    }
}

/// [`Lengths`] of the rows of one entry.
impl<'a, D, Chip, Table, Row, Counts, Index, Cluster, Slice, Elem>
    Command<(
        Entry<&'a Stack<D, Chip, Table>>,
        &'a HbmTensor<i32, Chip, Index>,
        Lengths<'a, Row, HbmTensor<i32, Chip, Counts>, true>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, ()>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
    Row: M,
    Counts: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (entry, offsets, lengths): (
            Entry<&'a Stack<D, Chip, Table>>,
            &'a HbmTensor<i32, Chip, Index>,
            Lengths<'a, Row, HbmTensor<i32, Chip, Counts>, true>,
        ),
    ) -> Self::Output {
        // SAFETY: the maker of the cache answers for every offset looked up in it.
        unsafe {
            (entry.stack)
                .gather::<m![1], Table>()
                .by_byte_offsets(offsets)
                .prefix::<Row, Counts>(lengths.counts, lengths.skip)
                .overfetch()
                .entry(entry.at)
                .unchecked()
        }
        .to_dm(&mut device.tdma)
    }
}

/// [`Lengths`] of the rows of one entry, into a part of a tensor.
impl<'a, 'b, D, Chip, Table, Row, Counts, Index, Cluster, Slice, Elem>
    Command<(
        Entry<&'a Stack<D, Chip, Table>>,
        &'a HbmTensor<i32, Chip, Index>,
        Lengths<'a, Row, HbmTensor<i32, Chip, Counts>, true>,
        DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, ()>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
    Row: M,
    Counts: M,
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (entry, offsets, lengths, into): (
            Entry<&'a Stack<D, Chip, Table>>,
            &'a HbmTensor<i32, Chip, Index>,
            Lengths<'a, Row, HbmTensor<i32, Chip, Counts>, true>,
            DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        // SAFETY: the maker of the cache answers for every offset looked up in it.
        unsafe {
            (entry.stack)
                .gather::<m![1], Table>()
                .by_byte_offsets(offsets)
                .prefix::<Row, Counts>(lengths.counts, lengths.skip)
                .overfetch()
                .entry(entry.at)
                .unchecked()
        }
        .to_dm_view(&mut device.tdma, into)
    }
}

/// [`Lengths`] of the rows of one entry, which scratchpad memory holds.
impl<'a, D, Chip, Table, Row, Counts, CountCluster, CountPe, Index, Cluster, Slice, Elem>
    Command<(
        Entry<&'a Stack<D, Chip, Table>>,
        &'a HbmTensor<i32, Chip, Index>,
        Lengths<'a, Row, SpmTensor<i32, Chip, CountCluster, CountPe, Counts>, true>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, ()>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
    Row: M,
    Counts: M,
    CountCluster: M,
    CountPe: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (entry, offsets, lengths): (
            Entry<&'a Stack<D, Chip, Table>>,
            &'a HbmTensor<i32, Chip, Index>,
            Lengths<'a, Row, SpmTensor<i32, Chip, CountCluster, CountPe, Counts>, true>,
        ),
    ) -> Self::Output {
        // SAFETY: the maker of the cache answers for every offset looked up in it.
        unsafe {
            (entry.stack)
                .gather::<m![1], Table>()
                .by_byte_offsets(offsets)
                .prefix_spm::<Row, CountCluster, CountPe, Counts>(lengths.counts, lengths.skip)
                .overfetch()
                .entry(entry.at)
                .unchecked()
        }
        .to_dm(&mut device.tdma)
    }
}
