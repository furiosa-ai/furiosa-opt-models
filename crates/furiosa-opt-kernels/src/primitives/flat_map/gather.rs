//! Rows of a table read into data memory.

use furiosa_opt_std::prelude::*;

use super::{Command, FlatMap, Keyed, Lengths, Prefix};

impl<'a, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        &'a HbmTensor<D, Chip, Table>,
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
        (table, offsets): (
            &'a HbmTensor<D, Chip, Table>,
            &'a HbmTensor<i32, Chip, Index>,
        ),
    ) -> Self::Output {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma)
    }
}

/// Gathers the first rows of the offsets, a number known at run time. The rows past it are not
/// written, but their offsets must still lie in the table.
impl<'a, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        &'a HbmTensor<D, Chip, Table>,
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
        (table, offsets, count): (
            &'a HbmTensor<D, Chip, Table>,
            &'a HbmTensor<i32, Chip, Index>,
            Prefix<Index>,
        ),
    ) -> Self::Output {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets)
            .sparse_prefix(count.0 as i32)
            .to_dm(&mut device.tdma)
    }
}

/// Gathers into a part of a tensor.
impl<'a, 'b, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        &'a HbmTensor<D, Chip, Table>,
        &'a HbmTensor<i32, Chip, Index>,
        DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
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
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, into): (
            &'a HbmTensor<D, Chip, Table>,
            &'a HbmTensor<i32, Chip, Index>,
            DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets)
            .to_dm_view(&mut device.tdma, into);
    }
}

/// Gathers the first rows of the offsets into a part of a tensor. What the part holds past them is
/// unspecified.
impl<'a, 'b, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        &'a HbmTensor<D, Chip, Table>,
        &'a HbmTensor<i32, Chip, Index>,
        Prefix<Index>,
        DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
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
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, count, into): (
            &'a HbmTensor<D, Chip, Table>,
            &'a HbmTensor<i32, Chip, Index>,
            Prefix<Index>,
            DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets)
            .sparse_prefix(count.0 as i32)
            .to_dm_view(&mut device.tdma, into);
    }
}

/// [`Lengths`] of the rows of a table.
impl<'a, D, Chip, Table, Row, Width, Part, Counts, Index, Cluster, Slice, Elem>
    Command<(
        &'a HbmTensor<D, Chip, Table>,
        &'a HbmTensor<i32, Chip, Index>,
        Lengths<'a, Part, HbmTensor<i32, Chip, Counts>>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, Keyed<Row, Width>>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Row: M,
    Width: M,
    Part: M,
    Counts: M,
    Index: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, lengths): (
            &'a HbmTensor<D, Chip, Table>,
            &'a HbmTensor<i32, Chip, Index>,
            Lengths<'a, Part, HbmTensor<i32, Chip, Counts>>,
        ),
    ) -> Self::Output {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets)
            .prefix::<Part, Counts>(lengths.counts, lengths.skip)
            .to_dm(&mut device.tdma)
    }
}

/// The rows of a part of a table.
impl<'a, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        HbmTensorView<'a, D, Chip, Table>,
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
        (table, offsets): (
            HbmTensorView<'a, D, Chip, Table>,
            &'a HbmTensor<i32, Chip, Index>,
        ),
    ) -> Self::Output {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma)
    }
}
