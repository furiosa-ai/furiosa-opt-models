//! Rows written in place: into a table, a stack of tables or one entry of it.

use furiosa_opt_std::prelude::*;

use super::{Command, Entry, FlatMap, Keyed, Stack};

/// Scatters `updates`, a row for every offset, into the table in place. Two offsets that name one
/// row leave either row's values.
impl<'a, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        HbmTensorViewMut<'a, D, Chip, Table>,
        &'a HbmTensor<i32, Chip, Index>,
        DmTensorView<'a, D, Chip, Cluster, Slice, Elem>,
    )> for FlatMap<HbmTensor<D, Chip, Table>, Keyed<Row, Width>>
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
        (table, offsets, updates): (
            HbmTensorViewMut<'a, D, Chip, Table>,
            &'a HbmTensor<i32, Chip, Index>,
            DmTensorView<'a, D, Chip, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        table
            .scatter::<Row, Width>()
            .by_byte_offsets::<Index>(offsets.view())
            .from_dm_view(&mut device.tdma, updates);
    }
}

/// Scatters where a part of the offsets names.
impl<'a, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        HbmTensorViewMut<'a, D, Chip, Table>,
        HbmTensorView<'a, i32, Chip, Index>,
        DmTensorView<'a, D, Chip, Cluster, Slice, Elem>,
    )> for FlatMap<HbmTensor<D, Chip, Table>, Keyed<Row, Width>>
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
        (table, offsets, updates): (
            HbmTensorViewMut<'a, D, Chip, Table>,
            HbmTensorView<'a, i32, Chip, Index>,
            DmTensorView<'a, D, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        table
            .scatter::<Row, Width>()
            .by_byte_offsets::<Index>(offsets)
            .from_dm_view(&mut device.tdma, updates);
    }
}

/// Scatters into every table of a stack.
impl<'a, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        &'a mut Stack<D, Chip, Table>,
        &'a HbmTensor<i32, Chip, Index>,
        DmTensorView<'a, D, Chip, Cluster, Slice, Elem>,
    )> for FlatMap<HbmTensor<D, Chip, Table>, Keyed<Row, Width>>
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
        (stack, offsets, updates): (
            &'a mut Stack<D, Chip, Table>,
            &'a HbmTensor<i32, Chip, Index>,
            DmTensorView<'a, D, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        stack
            .scatter::<Row, Width>()
            .by_byte_offsets::<Index>(offsets.view())
            .from_dm_view(&mut device.tdma, updates);
    }
}

/// Scatters into one entry of a stack.
impl<'a, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        Entry<&'a mut Stack<D, Chip, Table>>,
        &'a HbmTensor<i32, Chip, Index>,
        DmTensorView<'a, D, Chip, Cluster, Slice, Elem>,
    )> for FlatMap<HbmTensor<D, Chip, Table>, Keyed<Row, Width>>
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
        (entry, offsets, updates): (
            Entry<&'a mut Stack<D, Chip, Table>>,
            &'a HbmTensor<i32, Chip, Index>,
            DmTensorView<'a, D, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        // SAFETY: the maker of the cache answers for every offset looked up in it.
        let rows = unsafe {
            (entry.stack)
                .scatter::<Row, Width>()
                .entry(entry.at)
                .by_byte_offsets::<Index>(offsets.view())
                .unchecked()
        };
        rows.from_dm_view(&mut device.tdma, updates);
    }
}
