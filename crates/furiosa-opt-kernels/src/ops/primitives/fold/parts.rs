//! A [`Fold`] over the slices that hold the parts of a value.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Way::Way4;
use furiosa_opt_std::prelude::stage::{CanTransitionTo, Narrow, Standalone, VeOrder, Widen};
use furiosa_opt_std::prelude::*;

use super::dot::rounded::Rounded;
use super::{Fold, Monoid};
use crate::Module;
use crate::ops::primitives::Lanes;
use crate::ops::primitives::method::Main;

/// What a [`Fold`] over slices removes: each holds a part of a row's value, in the first of eight
/// lanes, and all of `Dst` that share the row take the whole.
pub struct Parts;

/// A stream that a fold over [`Parts`] maps, a value a packet.
type Wholes<'l, Stage, Chip, Cluster, Slice, Row, Stashed = Fresh> = Lanes<
    'l,
    { Tu::Main },
    Stage,
    Chip,
    Cluster,
    Slice,
    Row,
    m![1 # 4],
    f32,
    Stashed,
    Standalone,
    { VeOrder::InterFirst },
    { Way4 },
>;

impl<const BY: Monoid, Out: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Row: M>
    Fold<BY, DmTensor<Out, Chip, Cluster, Slice, Row>, Parts>
{
    /// `f` maps what the slices combined, for at most a packet of rows.
    pub const fn on<Held, F, Stage, Stashed>(
        unit: Main,
        f: F,
    ) -> Fold<BY, DmTensor<Out, Chip, Cluster, Slice, Row>, Parts, Main, F>
    where
        F: for<'l> Fn(
            Wholes<'l, Narrow, Chip, Cluster, Slice, Row>,
            Held,
        ) -> Wholes<'l, Stage, Chip, Cluster, Slice, Row, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Fold(unit, f, PhantomData)
    }
}

impl<'a, const BY: Monoid, Out, Chip, Cluster, Slice, Split, Source, Row, Held, F, Stage, Stashed>
    Module<(DmTensorView<'a, f32, Chip, Cluster, Split, Source>, Held)>
    for Fold<BY, DmTensor<Out, Chip, Cluster, Slice, Row>, Parts, Main, F>
where
    Out: MaterializableScalar,
    f32: CastEngineCast<Out>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Split: M,
    Source: M,
    Row: M,
    F: for<'l> Fn(
        Wholes<'l, Narrow, Chip, Cluster, Slice, Row>,
        Held,
    ) -> Wholes<'l, Stage, Chip, Cluster, Slice, Row, Stashed>,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    Stashed: StashState,
{
    type Output = DmTensor<Out, Chip, Cluster, Slice, Row>;

    fn forward(
        &self,
        device: &mut Device,
        (input, held): (DmTensorView<'a, f32, Chip, Cluster, Split, Source>, Held),
    ) -> Self::Output {
        const {
            assert!(
                matches!(BY, Monoid::Max | Monoid::Sum),
                "a fold over slices keeps no count"
            )
        };
        let whole = device
            .main
            .begin(input)
            .fetch::<Row, m![1 # 8]>()
            .collect::<Row, m![1 # 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<Slice, Row>(const { BY.across() })
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>();
        Rounded::rounded::<Out, _, _, _, _, m![1], m![1], Row, _>(
            (self.1)(Lanes(whole), held)
                .0
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final(),
        )
        .commit()
    }
}
