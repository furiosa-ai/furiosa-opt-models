//! Rows of a table read into data memory.

use core::borrow::Borrow;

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
impl<'a, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(HbmTensorView<'a, D, Chip, Table>, Index)>
    for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, Keyed<Row, Width>>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Row: M,
    Width: M,
    Index: Offsets<Chip>,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn execute(
        self,
        device: &mut Device,
        (table, offsets): (HbmTensorView<'a, D, Chip, Table>, Index),
    ) -> Self::Output {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets.whole().borrow())
            .to_dm(&mut device.tdma)
    }
}

/// The rows of a part of a table, into a part of a tensor.
impl<'a, 'b, D, Chip, Table, Row, Width, Index, Cluster, Slice, Elem>
    Command<(
        HbmTensorView<'a, D, Chip, Table>,
        Index,
        DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, Keyed<Row, Width>>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Row: M,
    Width: M,
    Index: Offsets<Chip>,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, into): (
            HbmTensorView<'a, D, Chip, Table>,
            Index,
            DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets.whole().borrow())
            .to_dm_view(&mut device.tdma, into);
    }
}

/// [`Lengths`] of the rows of a part of a table, into a part of a tensor.
impl<'a, 'b, D, Chip, Table, Row, Width, Part, Counts, Index, Cluster, Slice, Elem>
    Command<(
        HbmTensorView<'a, D, Chip, Table>,
        Index,
        Lengths<'a, Part, HbmTensor<i32, Chip, Counts>>,
        DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
    )> for FlatMap<DmTensor<D, Chip, Cluster, Slice, Elem>, Keyed<Row, Width>>
where
    D: MaterializableScalar,
    Chip: M,
    Table: M,
    Row: M,
    Width: M,
    Part: M,
    Counts: M,
    Index: Offsets<Chip>,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, lengths, into): (
            HbmTensorView<'a, D, Chip, Table>,
            Index,
            Lengths<'a, Part, HbmTensor<i32, Chip, Counts>>,
            DmTensorViewMut<'b, D, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        table
            .gather::<Row, Width>()
            .by_byte_offsets(offsets.whole().borrow())
            .prefix::<Part, Counts>(lengths.counts, lengths.skip)
            .to_dm_view(&mut device.tdma, into);
    }
}

/// Offsets as the tensor that a gather reads them from.
trait Offsets<Chip: M> {
    type Index: M;
    type Whole: Borrow<HbmTensor<i32, Chip, Self::Index>>;

    fn whole(self) -> Self::Whole;
}

impl<Chip: M, Index: M> Offsets<Chip> for &HbmTensor<i32, Chip, Index> {
    type Index = Index;
    type Whole = Self;

    fn whole(self) -> Self {
        self
    }
}

impl<Chip: M, Index: Tiled> Offsets<Chip> for HbmTensorView<'_, i32, Chip, Index> {
    type Index = Index::Part;
    type Whole = HbmTensor<i32, Chip, Index::Part>;

    fn whole(self) -> Self::Whole {
        const {
            assert!(
                Index::TOGETHER,
                "the offsets of a part lie one after another"
            )
        };
        // SAFETY: the part is contiguous, and a gather only reads it.
        unsafe { self.alias() }
    }
}

/// The mapping of a tile, with and without the padding that stands for the rest of its tensor.
trait Tiled: M {
    type Part: M;
    /// Whether the elements of the part lie one after another.
    const TOGETHER: bool;
}

impl<Axis: AxisName> Tiled for Symbol<Axis> {
    type Part = Self;
    const TOGETHER: bool = true;
}

impl<const SIZE: usize> Tiled for Broadcast<SIZE> {
    type Part = Self;
    const TOGETHER: bool = true;
}

impl<Inner: M, By: Count> Tiled for Stride<Inner, By>
where
    Self: M,
{
    type Part = Self;
    const TOGETHER: bool = true;
}

impl<Inner: M, By: Count> Tiled for Modulo<Inner, By>
where
    Self: M,
{
    type Part = Self;
    const TOGETHER: bool = true;
}

impl<Inner: M, By: Count> Tiled for Resize<Inner, By>
where
    Self: M,
{
    type Part = Self;
    const TOGETHER: bool = true;
}

impl<Inner: M, By, const KIND: PaddingKind> Tiled for Padding<Inner, By, KIND>
where
    Self: M,
{
    type Part = Inner;
    const TOGETHER: bool = true;
}

impl<Outer: Tiled, Inner: Tiled> Tiled for Pair<Outer, Inner>
where
    Self: M,
    Pair<Outer::Part, Inner::Part>: M,
{
    type Part = Pair<Outer::Part, Inner::Part>;
    const TOGETHER: bool = Outer::TOGETHER
        && Inner::TOGETHER
        && (Outer::Part::SIZE == 1 || Inner::Part::SIZE == Inner::SIZE);
}
