//! How a pass lays its packets in its destination: a part of each, or all of them another way.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::engine::Prefix;

/// The first value of every packet, one after another.
pub struct Dense;

/// The packets turned: `Kept` of those of each lane beside each other, in `Time` packets.
pub struct Turned<Time, Kept>(PhantomData<fn() -> (Time, Kept)>);

/// `Kept` of every packet, rounded as they are stored, which leaves the cast engine free.
pub(crate) struct Narrowed<Kept>(PhantomData<fn() -> Kept>);

/// Where a pass ends in slices `To`: `()` for a tensor of `Elem`, a view, which keeps its own
/// elements whatever `Elem` the pass reads its order from, or a view and the [`Prefix`] of its rows to
/// write, past which it keeps its values.
pub(crate) trait Sink<D: MaterializableScalar, Chip: M, Cluster: M, To: M, Elem: M> {
    type Output;

    fn commit<const T: Tu, P: CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, T, P, D, Chip, Cluster, To, Time, Packet>,
    ) -> Self::Output;
}

impl<D: MaterializableScalar, Chip: M, Cluster: M, To: M, Elem: M> Sink<D, Chip, Cluster, To, Elem>
    for ()
{
    type Output = DmTensor<D, Chip, Cluster, To, Elem>;

    fn commit<const T: Tu, P: CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, T, P, D, Chip, Cluster, To, Time, Packet>,
    ) -> Self::Output {
        stream.commit()
    }
}

impl<D: MaterializableScalar, Chip: M, Cluster: M, To: M, Slice: M, Element: M, Elem: M>
    Sink<D, Chip, Cluster, To, Elem> for DmTensorViewMut<'_, D, Chip, Cluster, Slice, Element>
{
    type Output = ();

    fn commit<const T: Tu, P: CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, T, P, D, Chip, Cluster, To, Time, Packet>,
    ) {
        stream.commit_view(self);
    }
}

impl<D: MaterializableScalar, Chip: M, Cluster: M, To: M, Slice: M, Element: M, Row: M, Elem: M>
    Sink<D, Chip, Cluster, To, Elem>
    for (
        DmTensorViewMut<'_, D, Chip, Cluster, Slice, Element>,
        Prefix<Row>,
    )
{
    type Output = ();

    fn commit<const T: Tu, P: CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, T, P, D, Chip, Cluster, To, Time, Packet>,
    ) {
        let (view, rows) = self;
        stream.commit_to((view, Leading::<Row>::new(rows.0)));
    }
}

/// A layout of packets of `Packet` in a tensor of `D`.
pub(crate) trait Lays<D: CommitScalar, Packet: M> {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, Packet>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: Sink<D, Chip, Cluster, Slice, Elem>;
}

impl<D: CommitScalar, Packet: M, Kept: M> Lays<D, Packet> for Kept {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, Packet>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: Sink<D, Chip, Cluster, Slice, Elem>,
    {
        sink.commit(stream.trim_as::<D, Kept>())
    }
}

impl<D: CommitScalar> Lays<D, m![1 # 8]> for Dense {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, m![1 # 8]>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: Sink<D, Chip, Cluster, Slice, Elem>,
    {
        sink.commit(stream.pack_as::<D>())
    }
}

impl<D: CommitScalar, Packet: M, Turn: M, Kept: M> Lays<D, Packet> for Turned<Turn, Kept> {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, Packet>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: Sink<D, Chip, Cluster, Slice, Elem>,
    {
        sink.commit(stream.turn_as::<D, Turn, Kept>())
    }
}

impl<D: CommitScalar, Packet: M, Kept: M> Lays<D, Packet> for Narrowed<Kept>
where
    D::Lane: CommitCast<D>,
{
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, Packet>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: Sink<D, Chip, Cluster, Slice, Elem>,
    {
        sink.commit(stream.commit_trim::<Kept>().commit_cast::<D>())
    }
}
