//! Rows of a table read into data memory.

use furiosa_opt_std::prelude::*;

use super::{Command, FlatMap, Keyed, Lengths, Prefix};

impl<'a, D: MaterializableScalar, X: M, Table: M, Row: M, Width: M, Index: M, C: M, S: M, Elem: M>
    Command<(&'a HbmTensor<D, X, Table>, &'a HbmTensor<i32, X, Index>)>
    for FlatMap<DmTensor<D, X, C, S, Elem>, Keyed<Row, Width>>
{
    type Output = DmTensor<D, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (table, offsets): (&'a HbmTensor<D, X, Table>, &'a HbmTensor<i32, X, Index>),
    ) -> Self::Output {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma)
    }
}

/// Gathers the first rows of the offsets, a number known at run time. The rows past it are not
/// written, but their offsets must still lie in the table.
impl<'a, D: MaterializableScalar, X: M, Table: M, Row: M, Width: M, Index: M, C: M, S: M, Elem: M>
    Command<(
        &'a HbmTensor<D, X, Table>,
        &'a HbmTensor<i32, X, Index>,
        Prefix<Index>,
    )> for FlatMap<DmTensor<D, X, C, S, Elem>, Keyed<Row, Width>>
{
    type Output = DmTensor<D, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, count): (
            &'a HbmTensor<D, X, Table>,
            &'a HbmTensor<i32, X, Index>,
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
impl<'a, D: MaterializableScalar, X: M, Table: M, Row: M, Width: M, Index: M, C: M, S: M, Elem: M>
    Command<(
        &'a HbmTensor<D, X, Table>,
        &'a HbmTensor<i32, X, Index>,
        DmTensorViewMut<'a, D, X, C, S, Elem>,
    )> for FlatMap<DmTensor<D, X, C, S, Elem>, Keyed<Row, Width>>
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, into): (
            &'a HbmTensor<D, X, Table>,
            &'a HbmTensor<i32, X, Index>,
            DmTensorViewMut<'a, D, X, C, S, Elem>,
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
impl<'a, D: MaterializableScalar, X: M, Table: M, Row: M, Width: M, Index: M, C: M, S: M, Elem: M>
    Command<(
        &'a HbmTensor<D, X, Table>,
        &'a HbmTensor<i32, X, Index>,
        Prefix<Index>,
        DmTensorViewMut<'a, D, X, C, S, Elem>,
    )> for FlatMap<DmTensor<D, X, C, S, Elem>, Keyed<Row, Width>>
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, count, into): (
            &'a HbmTensor<D, X, Table>,
            &'a HbmTensor<i32, X, Index>,
            Prefix<Index>,
            DmTensorViewMut<'a, D, X, C, S, Elem>,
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
impl<
    'a,
    D: MaterializableScalar,
    X: M,
    Table: M,
    Row: M,
    Width: M,
    Part: M,
    Counts: M,
    Index: M,
    C: M,
    S: M,
    Elem: M,
>
    Command<(
        &'a HbmTensor<D, X, Table>,
        &'a HbmTensor<i32, X, Index>,
        Lengths<'a, Part, HbmTensor<i32, X, Counts>>,
    )> for FlatMap<DmTensor<D, X, C, S, Elem>, Keyed<Row, Width>>
{
    type Output = DmTensor<D, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, lengths): (
            &'a HbmTensor<D, X, Table>,
            &'a HbmTensor<i32, X, Index>,
            Lengths<'a, Part, HbmTensor<i32, X, Counts>>,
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
impl<'a, D: MaterializableScalar, X: M, Table: M, Row: M, Width: M, Index: M, C: M, S: M, Elem: M>
    Command<(HbmTensorView<'a, D, X, Table>, &'a HbmTensor<i32, X, Index>)>
    for FlatMap<DmTensor<D, X, C, S, Elem>, Keyed<Row, Width>>
{
    type Output = DmTensor<D, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (table, offsets): (HbmTensorView<'a, D, X, Table>, &'a HbmTensor<i32, X, Index>),
    ) -> Self::Output {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets)
            .to_dm(&mut device.tdma)
    }
}
