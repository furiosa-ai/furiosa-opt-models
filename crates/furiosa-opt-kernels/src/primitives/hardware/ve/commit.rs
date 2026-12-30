//! Where a pass ends: the scalar it rounds its lanes to, and the place it writes them.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Reduced;
use crate::primitives::hardware::engine::Prefix;

/// Values of `D` in eight bytes, the least that data memory writes at once.
#[derive(Clone, Debug)]
pub(crate) struct Word<D>(PhantomData<D>);

impl<D: MaterializableScalar> AxisName for Word<D> {
    const NAME: Ident = Ident::new("Word");
    const SIZE: usize = 64 / D::BITS;
}

type Words<D, Rows> = m![{ Rows } / ({ Symbol<Word<D>> })];
type OfWord<D, Rows> = m![{ Rows } % ({ Symbol<Word<D>> })];

/// A scalar that a pass ends in: FP32 or what its lanes round to, or I32.
pub(crate) trait Stored: MaterializableScalar + FetchCast<<Self as Stored>::Lane> {
    /// What the lanes of the pass hold.
    type Lane: Reduced;

    const ZERO: Self;

    /// The values `Kept` of every packet, rounded.
    fn trim<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Pkt: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, Self::Lane, X, C, S, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim;

    /// Rounded, and turned: `Kept` of the packets of each lane beside each other.
    fn turn<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Pkt: M, Turned: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, Self::Lane, X, C, S, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Turned, Kept>
    where
        P: CanApplyCast + CanApplyTranspose;

    /// The first value of every packet, packed eight bytes together.
    fn pack<'l, const T: Tu, P, X: M, C: M, S: M, Rows: M>(
        stream: TuTensor<'l, { T }, P, Self::Lane, X, C, S, Rows, m![1 # 8]>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Words<Self, Rows>, OfWord<Self, Rows>>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        Self::turn(stream)
    }

    /// `input` in this type, `Elements` in packets of eight.
    fn narrow<X: M, C: M, S: M, Elements: M>(
        device: &mut Device,
        input: DmTensor<Self::Lane, X, C, S, Elements>,
    ) -> DmTensor<Self, X, C, S, Elements> {
        let stream = device
            .main
            .begin(input.view())
            .fetch::<m![{ Elements } / 8], m![{ Elements } % 8]>()
            .collect::<m![{ Elements } / 8], m![{ Elements } % 8]>();
        Self::trim::<_, _, _, _, _, _, _, m![{ Elements } % 8]>(stream).commit()
    }
}

impl Stored for i32 {
    type Lane = i32;

    const ZERO: Self = 0;

    fn trim<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Pkt: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, i32, X, C, S, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim,
    {
        stream.commit_trim::<Kept>()
    }

    fn turn<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Pkt: M, Turned: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, i32, X, C, S, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Turned, Kept>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        stream
            .transpose::<Turned, m![{ Kept } # 8]>()
            .commit_trim::<Kept>()
    }

    fn narrow<X: M, C: M, S: M, Elements: M>(
        _: &mut Device,
        input: DmTensor<i32, X, C, S, Elements>,
    ) -> DmTensor<Self, X, C, S, Elements> {
        input
    }
}

impl Stored for f32 {
    type Lane = f32;

    const ZERO: Self = 0.0;

    fn trim<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Pkt: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, X, C, S, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim,
    {
        stream.commit_trim::<Kept>()
    }

    fn turn<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Pkt: M, Turned: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, X, C, S, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Turned, Kept>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        stream
            .transpose::<Turned, m![{ Kept } # 8]>()
            .commit_trim::<Kept>()
    }

    fn narrow<X: M, C: M, S: M, Elements: M>(
        _: &mut Device,
        input: DmTensor<f32, X, C, S, Elements>,
    ) -> DmTensor<Self, X, C, S, Elements> {
        input
    }
}

impl Stored for bf16 {
    type Lane = f32;

    const ZERO: Self = bf16::from_bits(0);

    fn trim<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Pkt: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, X, C, S, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim,
    {
        stream
            .cast::<bf16, m![{ Pkt } # 16]>()
            .commit_trim::<Kept>()
    }

    fn turn<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Pkt: M, Turned: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, X, C, S, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Turned, Kept>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        stream
            .cast::<bf16, m![{ Pkt } # 16]>()
            .transpose::<Turned, m![{ Kept } # 16]>()
            .commit_trim::<Kept>()
    }
}

impl Stored for f8e4m3 {
    type Lane = f32;

    const ZERO: Self = f8e4m3::from_f32(0.0);

    fn trim<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Pkt: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, X, C, S, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Time, Kept>
    where
        P: CanApplyCast + CanApplyCommitTrim,
    {
        stream
            .cast::<f8e4m3, m![{ Pkt } # 32]>()
            .commit_trim::<Kept>()
    }

    fn turn<'l, const T: Tu, P, X: M, C: M, S: M, Time: M, Pkt: M, Turned: M, Kept: M>(
        stream: TuTensor<'l, { T }, P, f32, X, C, S, Time, Pkt>,
    ) -> CommitTrimTensor<'l, { T }, Self, X, C, S, Turned, Kept>
    where
        P: CanApplyCast + CanApplyTranspose,
    {
        stream
            .cast::<f8e4m3, m![{ Pkt } # 32]>()
            .transpose::<Turned, m![{ Kept } # 32]>()
            .commit_trim::<Kept>()
    }
}

/// Where a pass ends: `()` for a tensor `Elem` of its own, a part of a tensor, or the first rows of
/// one, a number known at run time, past which the others keep their values.
pub(crate) trait Sink<D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Elem: M> {
    type Output;

    fn store<const T: Tu, P: Position + CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, { T }, P, D, Chip, Cluster, Slice, Time, Packet>,
    ) -> Self::Output;
}

impl<D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Elem: M>
    Sink<D, Chip, Cluster, Slice, Elem> for ()
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn store<const T: Tu, P: Position + CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, { T }, P, D, Chip, Cluster, Slice, Time, Packet>,
    ) -> Self::Output {
        stream.commit()
    }
}

impl<D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, To: M, Elem: M, Place: M>
    Sink<D, Chip, Cluster, Slice, Elem> for DmTensorViewMut<'_, D, Chip, Cluster, To, Place>
{
    type Output = ();

    fn store<const T: Tu, P: Position + CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, { T }, P, D, Chip, Cluster, Slice, Time, Packet>,
    ) {
        stream.commit_view(self);
    }
}

impl<D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, To: M, Elem: M, Place: M, Row: M>
    Sink<D, Chip, Cluster, Slice, Elem>
    for (
        DmTensorViewMut<'_, D, Chip, Cluster, To, Place>,
        Prefix<Row>,
    )
{
    type Output = ();

    fn store<const T: Tu, P: Position + CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, { T }, P, D, Chip, Cluster, Slice, Time, Packet>,
    ) {
        stream.commit_prefix::<Row, _, _>(self.0, self.1.0);
    }
}
