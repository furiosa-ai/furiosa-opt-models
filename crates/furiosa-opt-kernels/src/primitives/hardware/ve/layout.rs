//! How a pass lays its packets in its destination: a part of each, or all of them another way.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

/// The first value of every packet, one after another.
pub struct Dense;

/// The packets turned: `Kept` of those of each lane beside each other, in `Time` packets.
pub struct Turned<Time, Kept>(PhantomData<fn() -> (Time, Kept)>);

/// `Kept` of every packet, rounded as they are stored, which leaves the cast engine free.
pub(crate) struct Narrowed<Kept>(PhantomData<fn() -> Kept>);

/// Where a pass ends: a view keeps its own element, whatever `Elem` the pass reads its order from.
pub(crate) trait VeOutput<Elem> {
    type Element: M;
}

impl<Elem: M> VeOutput<Elem> for () {
    type Element = Elem;
}

impl<D: Scalar, Chip: M, Cluster: M, Slice: M, Element: M, Elem> VeOutput<Elem>
    for DmTensorViewMut<'_, D, Chip, Cluster, Slice, Element>
{
    type Element = Element;
}

impl<Place: VeOutput<Elem>, Row: M, Elem> VeOutput<Elem> for (Place, Leading<Row>) {
    type Element = Place::Element;
}

/// A layout of packets of `Packet` in a tensor of `D`.
pub(crate) trait Lays<D: CommitScalar, Packet: M> {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, Packet>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: VeOutput<Elem> + CommitTarget<D, Chip, Cluster, Slice, <S as VeOutput<Elem>>::Element>;
}

impl<D: CommitScalar, Packet: M, Kept: M> Lays<D, Packet> for Kept {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, Packet>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: VeOutput<Elem> + CommitTarget<D, Chip, Cluster, Slice, <S as VeOutput<Elem>>::Element>,
    {
        stream.trim_as::<D, Kept>().commit_to(sink)
    }
}

impl<D: CommitScalar> Lays<D, m![1 # 8]> for Dense {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, m![1 # 8]>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: VeOutput<Elem> + CommitTarget<D, Chip, Cluster, Slice, <S as VeOutput<Elem>>::Element>,
    {
        stream.pack_as::<D>().commit_to(sink)
    }
}

impl<D: CommitScalar, Packet: M, Turn: M, Kept: M> Lays<D, Packet> for Turned<Turn, Kept> {
    fn lay<const T: Tu, P, Chip: M, Cluster: M, Slice: M, Time: M, Elem: M, S>(
        stream: TuTensor<'_, { T }, P, D::Lane, Chip, Cluster, Slice, Time, Packet>,
        sink: S,
    ) -> S::Output
    where
        P: CanApplyCast + CanApplyCommitTrim + CanApplyTranspose,
        S: VeOutput<Elem> + CommitTarget<D, Chip, Cluster, Slice, <S as VeOutput<Elem>>::Element>,
    {
        stream.turn_as::<D, Turn, Kept>().commit_to(sink)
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
        S: VeOutput<Elem> + CommitTarget<D, Chip, Cluster, Slice, <S as VeOutput<Elem>>::Element>,
    {
        stream
            .commit_trim::<Kept>()
            .commit_cast::<D>()
            .commit_to(sink)
    }
}
