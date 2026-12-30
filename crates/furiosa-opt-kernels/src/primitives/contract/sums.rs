//! Where the sums of a [`Contract`](super::Contract) go: stored as they leave the lanes, or turned
//! first, in one pass or two.

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::layout::Packet;

/// The packets of `stream` stored in `into`.
pub(super) fn store<P, D, X, C, S, To, Time, Pkt, Elem>(
    stream: TuTensor<'_, { Tu::Main }, P, f32, X, C, S, Time, Pkt>,
    into: DmTensorViewMut<'_, D, X, C, To, Elem>,
) where
    P: CanApplyCast + CanApplyCommitTrim,
    D: CommitScalar<Lane = f32>,
    X: M,
    C: M,
    S: M,
    To: M,
    Time: M,
    Pkt: M,
    Elem: M,
{
    stream.trim_as::<D, Pkt>().commit_view(into);
}

/// The packets of `stream`, `Outer` before `Inner`, stored with `Outer` innermost.
pub(super) fn store_turned<P, D, X, C, S, To, Time, Pkt, Outer, Inner, Elem>(
    stream: TuTensor<'_, { Tu::Main }, P, f32, X, C, S, Time, Pkt>,
    into: DmTensorViewMut<'_, D, X, C, To, Elem>,
) where
    P: CanApplyCast + CanApplyTranspose,
    D: CommitScalar<Lane = f32>,
    X: M,
    C: M,
    S: M,
    To: M,
    Time: M,
    Pkt: M,
    Outer: M,
    Inner: M,
    Elem: M,
{
    stream
        .turn_as::<D, m![{ Outer } / ({ D::Word }), { Inner }, { Pkt }], m![{ Outer } % ({ D::Word })]>()
        .commit_view(into);
}

/// Packets of `Pkt` moved to their place in `into`, `Out` before `Inner`.
pub(super) fn reorder<D, X, C, S, Out, Inner, Pkt, Source, Elem>(
    device: &mut Device,
    source: DmTensorView<'_, D, X, C, S, Source>,
    into: DmTensorViewMut<'_, D, X, C, S, Elem>,
) where
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    Out: M,
    Inner: M,
    Pkt: M,
    Source: M,
    Elem: M,
{
    device
        .main
        .begin(source)
        .fetch::<m![{ Out }, { Inner }], Pkt>()
        .collect::<m![{ Out }, { Inner }], m![{ Pkt } # ({ Symbol<Packet<D>> })]>()
        .commit_trim::<Pkt>()
        .commit_view(into);
}

/// Packets of `Pkt`, `Outer` before `Inner`, moved to their place in `into` with `Outer` innermost.
pub(super) fn turn<D, X, C, S, Outer, Inner, Pkt, Source, Elem>(
    device: &mut Device,
    source: DmTensorView<'_, D, X, C, S, Source>,
    into: DmTensorViewMut<'_, D, X, C, S, Elem>,
) where
    D: CommitScalar,
    X: M,
    C: M,
    S: M,
    Outer: M,
    Inner: M,
    Pkt: M,
    Source: M,
    Elem: M,
{
    device
        .main
        .begin(source)
        .fetch::<m![{ Inner }, { Outer }], Pkt>()
        .collect::<m![{ Inner }, { Outer }], m![{ Pkt } # ({ Symbol<Packet<D>> })]>()
        .transpose::<
            m![{ Inner }, { Outer } / ({ D::Word }), { Pkt }],
            m![{ Outer } % ({ D::Word }) # ({ Symbol<Packet<D>> })],
        >()
        .commit_trim::<m![{ Outer } % ({ D::Word })]>()
        .commit_view(into);
}
