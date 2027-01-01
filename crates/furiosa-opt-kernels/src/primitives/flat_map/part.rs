//! Rows of a part of a table, by a part of the offsets or by places in scratchpad memory.

use furiosa_opt_std::prelude::*;

use super::{Command, FlatMap, Keyed};

/// Places in scratchpad memory, alike for every slice.
type Places<X, L> = SpmTensor<i32, X, m![2], m![1 # 4], L>;

impl<'a, 'b, D: MaterializableScalar, X: M, Table: M, Row: M, Width: M, L: M, C: M, S: M, E: M>
    Command<(HbmTensorView<'a, D, X, Table>, HbmTensorView<'b, i32, X, L>)>
    for FlatMap<DmTensor<D, X, C, S, E>, Keyed<Row, Width>>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn execute(
        self,
        device: &mut Device,
        (table, offsets): (HbmTensorView<'a, D, X, Table>, HbmTensorView<'b, i32, X, L>),
    ) -> Self::Output {
        const { check_table::<D, Row, Width>() };
        // SAFETY: read only, within this call.
        let offsets: HbmTensor<i32, X, L> = unsafe { offsets.alias() };
        table
            .gather::<Row, Width>()
            .by_byte_offsets(&offsets)
            .to_dm(&mut device.tdma)
    }
}

/// Into the part of a tensor that a view selects; the rest keeps its values.
impl<'a, 'b, 'c, D, X: M, Table: M, Row: M, Width: M, L: M, C: M, S: M, E: M>
    Command<(
        HbmTensorView<'a, D, X, Table>,
        HbmTensorView<'b, i32, X, L>,
        DmTensorViewMut<'c, D, X, C, S, E>,
    )> for FlatMap<DmTensor<D, X, C, S, E>, Keyed<Row, Width>>
where
    D: MaterializableScalar,
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, into): (
            HbmTensorView<'a, D, X, Table>,
            HbmTensorView<'b, i32, X, L>,
            DmTensorViewMut<'c, D, X, C, S, E>,
        ),
    ) {
        const { check_table::<D, Row, Width>() };
        // SAFETY: read only, within this call.
        let offsets: HbmTensor<i32, X, L> = unsafe { offsets.alias() };
        table
            .gather::<Row, Width>()
            .by_byte_offsets(&offsets)
            .to_dm_view(&mut device.tdma, into);
    }
}

/// The first rows of every lane's offsets, as many as the lane's length: what lies past them is
/// unspecified.
impl<'a, 'b, D, X: M, Table: M, Row: M, Width: M, Lane: M, Runs: M, C: M, S: M, E: M>
    Command<(
        HbmTensorView<'a, D, X, Table>,
        HbmTensorView<'b, i32, X, Pair<Lane, Runs>>,
        HbmTensorView<'b, i32, X, Lane>,
    )> for FlatMap<DmTensor<D, X, C, S, E>, Keyed<Row, Width>>
where
    D: MaterializableScalar,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, lengths): (
            HbmTensorView<'a, D, X, Table>,
            HbmTensorView<'b, i32, X, Pair<Lane, Runs>>,
            HbmTensorView<'b, i32, X, Lane>,
        ),
    ) -> Self::Output {
        const { check_table::<D, Row, Width>() };
        // SAFETY: both aliases are read only, within this call.
        let (offsets, lengths): (HbmTensor<i32, X, Pair<Lane, Runs>>, HbmTensor<i32, X, Lane>) =
            unsafe { (offsets.alias(), lengths.alias()) };
        table
            .gather::<Row, Width>()
            .by_byte_offsets(&offsets)
            .prefix::<Runs, _>(&lengths, 0)
            .overfetch()
            .to_dm(&mut device.tdma)
    }
}

/// Writes the rows that a part of the offsets names.
impl<'a, 'b, 'c, D, X: M, Table: M, Row: M, Width: M, L: M, C: M, S: M, E: M>
    Command<(
        HbmTensorViewMut<'a, D, X, Table>,
        HbmTensorView<'b, i32, X, L>,
        DmTensorView<'c, D, X, C, S, E>,
    )> for FlatMap<HbmTensor<D, X, Table>, Keyed<Row, Width>>
where
    D: MaterializableScalar,
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (table, offsets, updates): (
            HbmTensorViewMut<'a, D, X, Table>,
            HbmTensorView<'b, i32, X, L>,
            DmTensorView<'c, D, X, C, S, E>,
        ),
    ) {
        const { check_table::<D, Row, Width>() };
        table
            .scatter::<Row, Width>()
            .by_byte_offsets(offsets)
            .from_dm_view(&mut device.tdma, updates);
    }
}

/// The rows whose places every slice reads alike.
impl<'a, 'b, D: MaterializableScalar, X: M, Table: M, Row: M, Width: M, L: M, C: M, S: M, E: M>
    Command<(&'a HbmTensor<D, X, Table>, &'b Places<X, L>)>
    for FlatMap<DmTensor<D, X, C, S, E>, Keyed<Row, Width>>
{
    type Output = DmTensor<D, X, C, S, E>;

    fn execute(
        self,
        device: &mut Device,
        (table, places): (&'a HbmTensor<D, X, Table>, &'b Places<X, L>),
    ) -> Self::Output {
        const { check_table::<D, Row, Width>() };
        table
            .gather::<Row, Width>()
            .by_positions::<L>(places)
            .to_dm(&mut device.tdma)
    }
}

/// The first rows of every lane's places, as many as the lane's length: what lies past them is
/// unspecified.
impl<'a, 'b, D, X: M, Table: M, Row: M, Width: M, Lane: M, Runs: M, Counts: M, C: M, S: M, E: M>
    Command<(
        &'a HbmTensor<D, X, Table>,
        &'b Places<X, Pair<Lane, Runs>>,
        HbmTensorView<'b, i32, X, Counts>,
    )> for FlatMap<DmTensor<D, X, C, S, E>, Keyed<Row, Width>>
where
    D: MaterializableScalar,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn execute(
        self,
        device: &mut Device,
        (table, places, lengths): (
            &'a HbmTensor<D, X, Table>,
            &'b Places<X, Pair<Lane, Runs>>,
            HbmTensorView<'b, i32, X, Counts>,
        ),
    ) -> Self::Output {
        const { check_table::<D, Row, Width>() };
        // SAFETY: read only, within this call.
        let lengths: HbmTensor<i32, X, Lane> = unsafe { lengths.alias() };
        table
            .gather::<Row, Width>()
            .by_positions::<Pair<Lane, Runs>>(places)
            .prefix::<Runs, _>(&lengths, 0)
            .overfetch()
            .to_dm(&mut device.tdma)
    }
}

/// Offsets of a table are signed 32-bit bytes, a multiple of four each.
const fn check_table<D: Scalar, Row: M, Width: M>() {
    let stride = Width::SIZE * D::BITS / 8;
    assert!(
        stride > 0 && stride.is_multiple_of(4),
        "an indexed row must be a multiple of four bytes"
    );
    assert!(
        matches!(Row::SIZE.checked_mul(stride), Some(bytes) if bytes <= i32::MAX as usize),
        "an indexed table exceeds the signed 32-bit offsets"
    );
}
