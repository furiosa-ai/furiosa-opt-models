//! How a pass lays its packets in its destination: a part of each, or all of them another way.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Sink, Stored};

/// The first value of every packet, one after another.
pub struct Dense;

/// The packets turned: `Kept` of those of each lane beside each other, in `Time` packets.
pub struct Turned<Time, Kept>(PhantomData<fn() -> (Time, Kept)>);

/// `Kept` of every packet, rounded as they are stored, which leaves the cast engine free.
pub(crate) struct Narrowed<Kept>(PhantomData<fn() -> Kept>);

/// A layout of packets of `Packet` in a tensor of `D`.
pub(crate) trait Lays<D: Stored, Packet: M> {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, Packet>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: Sink<D, Chip, Cluster, Slice, Elem>;
}

impl<D: Stored, Packet: M, Kept: M> Lays<D, Packet> for Kept {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, Packet>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: Sink<D, Chip, Cluster, Slice, Elem>,
    {
        sink.store(D::trim::<_, _, _, _, _, _, _, Kept>(stream))
    }
}

impl<D: Stored> Lays<D, m![1 # 8]> for Dense {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, m![1 # 8]>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: Sink<D, Chip, Cluster, Slice, Elem>,
    {
        sink.store(D::pack(stream))
    }
}

impl<D: Stored, Packet: M, Turn: M, Kept: M> Lays<D, Packet> for Turned<Turn, Kept> {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, Packet>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: Sink<D, Chip, Cluster, Slice, Elem>,
    {
        sink.store(D::turn::<_, _, _, _, _, _, _, Turn, Kept>(stream))
    }
}

impl<D: Stored, Packet: M, Kept: M> Lays<D, Packet> for Narrowed<Kept>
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
        sink.store(stream.commit_trim::<Kept>().commit_cast::<D>())
    }
}
