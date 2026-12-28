use super::*;
use crate::Module;
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Contramap, Map, Prefix};
use crate::ops::primitives::{Packets, Routed};

/// The row scales, gathered into the slices that rescale the partial sums.
pub(super) struct Gather<P>(pub(super) PhantomData<P>);

impl<
    'a,
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    D: MaterializableScalar,
    P: M + Count,
> Module<&'a ReplicatedScales<Hidden, QWidth, Capacity, D>> for Gather<P>
{
    type Output = Scales<Hidden, QWidth, Capacity, D>;

    fn forward(
        &self,
        context: &mut Device,
        scales: &'a ReplicatedScales<Hidden, QWidth, Capacity, D>,
    ) -> Self::Output {
        // SAFETY: the same slices; a quarter's replicas are named by the slices they reach.
        let quarters = unsafe {
            scales.view().reshape::<Chip, Cluster<QWidth>,
                m![Hidden / 1024, Capacity / (Capacity / 4), Hidden % 256 / 16],
                m![Capacity % (Capacity / 4)]>()
        };
        let mut gathered = Scales::<Hidden, QWidth, Capacity, D>::new();
        Contramap::<
            DmTensor<_, _, _, m![Hidden / 16], m![1]>,
            Routed<
                Packets<
                    m![
                        Capacity % (Capacity / 4) / ({ P }),
                        Capacity / (Capacity / 4)
                    ],
                    m![Capacity % ({ P })],
                    m![Capacity % ({ P })],
                    m![Capacity % (Capacity / 4) / ({ P })],
                    m![Capacity % ({ P })],
                >,
            >,
        >::new()
        .forward(
            &mut *context,
            (
                quarters,
                SwitchConfig::Broadcast1 {
                    slice1: 4,
                    slice0: 16,
                },
                gathered.view_mut(),
            ),
        );
        gathered
    }
}

/// The partial sums of the first `waves` row groups times their row and channel scales.
pub(super) struct Rescale;

/// The partial sums, the row and channel scales, and the row groups a [`Rescale`] writes.
type Operands<'a, Hidden, QWidth, Capacity, D, S> = (
    &'a tiles::Partial<Hidden, QWidth, Capacity>,
    (
        &'a Scales<Hidden, QWidth, Capacity, D>,
        &'a Channels<Hidden, QWidth, S>,
    ),
    usize,
);

impl<
    'a,
    Hidden: AxisName,
    QWidth: AxisName,
    Capacity: AxisName,
    D: MaterializableScalar + FetchCast<f32>,
    S: MaterializableScalar + FetchCast<f32>,
> Module<Operands<'a, Hidden, QWidth, Capacity, D, S>> for Rescale
{
    type Output = tiles::Partial<Hidden, QWidth, Capacity>;

    fn forward(
        &self,
        context: &mut Device,
        (partial, (scales, channels), waves): Operands<'a, Hidden, QWidth, Capacity, D, S>,
    ) -> Self::Output {
        let (row, channel) = factors(context, scales, channels);
        let mut output = tiles::Partial::new();
        Map::<
            DmTensor<bf16, _, _, _, m![1]>,
            Packets<
                m![
                    Capacity % (Capacity / 4) / 8,
                    Capacity / (Capacity / 4),
                    Capacity % 8,
                    Hidden % 16 / 8
                ],
                m![Hidden % 8],
            >,
        >::on(Main, |x| x.narrow().mul(&row).mul1(&channel).widen())
        .forward(
            context,
            (
                partial.view(),
                output.view_mut(),
                Prefix::<m![Capacity % (Capacity / 4) / 8]>::new(waves),
            ),
        );
        output
    }
}

fn factors<
    H: AxisName,
    Q: AxisName,
    R: AxisName,
    D: MaterializableScalar + FetchCast<f32>,
    S: MaterializableScalar + FetchCast<f32>,
>(
    context: &mut Device,
    scales: &Scales<H, Q, R, D>,
    channels: &Channels<H, Q, S>,
) -> (
    VrfTensor<f32, Chip, Cluster<Q>, m![H / 16], m![R / (R / 4), R % (R / 4)]>,
    VrfTensor<f32, Chip, Cluster<Q>, m![H / 16], m![H % 16]>,
) {
    let row: VrfTensor<f32, Chip, Cluster<Q>, m![H / 16], m![R / (R / 4), R % (R / 4)]> =
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(context, scales.view());
    let channel: VrfTensor<f32, Chip, Cluster<Q>, m![H / 16], m![H % 16]> =
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(context, channels.view());
    (row, channel)
}
