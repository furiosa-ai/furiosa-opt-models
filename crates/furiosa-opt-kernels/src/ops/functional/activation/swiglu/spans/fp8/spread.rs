use super::*;
use crate::ops::functional::linear::vector::SMALLEST;
use crate::ops::primitives::method::{Main, Sub};
use crate::ops::primitives::{
    Along, Contramap, Dense, Finite, Fold, Map, Monoid, Ordered, Packets, Slices,
};

pub(super) type SpreadScale<Intermediate, Rows> = DmTensor<
    bf16,
    Chip,
    Cluster<Intermediate>,
    m![Rows / (Rows / 8), Copies],
    m![Panels, Rows % (Rows / 8)],
>;
pub(super) type ChunkMax<Intermediate, Rows, P> =
    DmTensor<bf16, Chip, Cluster<Intermediate>, P, m![Panels, Rows % (Rows / 8)]>;

/// A panel's rows, eight values at a time.
type OfPanel<Intermediate, Rows> =
    Packets<m![Rows % (Rows / 8), Intermediate % 64 / 8], m![Intermediate % 8]>;
type ChunkPart<Intermediate, Rows, Place> =
    DmTensor<bf16, Chip, Cluster<Intermediate>, Slice<Intermediate, Rows>, Place>;

/// Each row's scale over panel `P` of the products, in its panel of the chunk maxima.
pub(super) struct PanelMaxima<const P: usize>;

impl<'a, Intermediate: AxisName, Rows: AxisName, const P: usize>
    Module<(
        &'a Halves<Intermediate, Rows>,
        &'a mut ChunkMax<Intermediate, Rows, Slice<Intermediate, Rows>>,
    )> for PanelMaxima<P>
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (product, chunks): (
            &'a Halves<Intermediate, Rows>,
            &'a mut ChunkMax<Intermediate, Rows, Slice<Intermediate, Rows>>,
        ),
    ) {
        // SAFETY: a chunk's panel digit and a slice's row digits name the same coordinates.
        let spread = unsafe {
            product.view().reshape::<Chip, Cluster<Intermediate>, Slice<Intermediate, Rows>,
                m![Panels, Rows % (Rows / 8), Intermediate % 64]>()
        };
        type Place<Rows> = m![Panels = 1 #{!} Panels, Rows % (Rows / 8)];
        Fold::<
            { Monoid::Max },
            ChunkPart<Intermediate, Rows, Place<Rows>>,
            Along<Intermediate, OfPanel<Intermediate, Rows>, m![Rows % (Rows / 8)], Dense>,
        >::on(
            Main,
            |x| x.narrow().magnitude(),
            |largest| largest.div(<f8e4m3 as Finite>::LARGEST).pad().max(SMALLEST),
        )
        .forward(
            context,
            (
                spread
                    .tile::<
                        m![Panels],
                        1,
                        m![Panels = 1 # Panels, Rows % (Rows / 8), Intermediate % 64],
                    >(P),
                chunks.view_mut().tile::<m![Panels], 1, Place<Rows>>(P),
            ),
        );
    }
}

/// Each row group's scales, the maximum over its slices, in `groups` and again in every slice of
/// the group.
pub(super) struct GroupScales;

impl<'a, Intermediate: AxisName, Rows: AxisName>
    Module<(
        &'a ChunkMax<Intermediate, Rows, Slice<Intermediate, Rows>>,
        &'a mut SpreadScale<Intermediate, Rows>,
    )> for GroupScales
{
    type Output = ChunkMax<Intermediate, Rows, Slice<Intermediate, Rows>>;

    fn forward(
        &self,
        context: &mut Device,
        (chunks, groups): (
            &'a ChunkMax<Intermediate, Rows, Slice<Intermediate, Rows>>,
            &'a mut SpreadScale<Intermediate, Rows>,
        ),
    ) -> Self::Output {
        let mut inner =
            ChunkMax::<Intermediate, Rows, m![Rows / (Rows / 8), { Blocks<Intermediate> }]>::new();
        chunks
            .view()
            .to_dm_view(&mut context.tdma, inner.view_mut());
        Fold::<
            { Monoid::Max },
            SpreadScale<Intermediate, Rows>,
            Slices<Packets<m![Panels, Rows % (Rows / 8) / 8], m![Rows % 8]>>,
        >::new(Main)
        .forward(&mut *context, (inner.view(), groups.view_mut()));
        // SAFETY: the reduction copies each row group's scales to every slice of the group.
        let copies = unsafe {
            groups.view().reshape::<Chip, Cluster<Intermediate>,
                m![Rows / (Rows / 8), { Blocks<Intermediate> }], m![Panels, Rows % (Rows / 8)]>()
        };
        let mut broadcast = ChunkMax::<Intermediate, Rows, Slice<Intermediate, Rows>>::new();
        copies.to_dm_view(&mut context.tdma, broadcast.view_mut());
        broadcast
    }
}

/// Panel `P` of the products as E4M3, divided by the row scales, in its panel of the quantized
/// rows.
pub(super) struct QuantizeSpread<const P: usize>;

/// The products, the broadcast row scales and the quantized rows a [`QuantizeSpread`] writes.
type Spreads<'a, Intermediate, Rows> = (
    &'a Halves<Intermediate, Rows>,
    &'a ChunkMax<Intermediate, Rows, Slice<Intermediate, Rows>>,
    &'a mut Spread<Intermediate, Rows, f8e4m3>,
);

impl<'a, Intermediate: AxisName, Rows: AxisName, const P: usize>
    Module<Spreads<'a, Intermediate, Rows>> for QuantizeSpread<P>
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (product, broadcast, quantized): Spreads<'a, Intermediate, Rows>,
    ) {
        let scale = Contramap::<
            VrfTensor<
                f32,
                Chip,
                Cluster<Intermediate>,
                Slice<Intermediate, Rows>,
                m![Rows % (Rows / 8)],
            >,
            Ordered<Packets<m![Rows % (Rows / 8) / 8], m![Rows % 8]>, Sub>,
        >::new()
        .forward(
            &mut *context,
            broadcast
                .view()
                .tile::<m![Panels], 1, m![Panels = 1 # Panels, Rows % (Rows / 8)]>(P),
        );
        // SAFETY: a chunk's panel digit and a slice's row digits name the same coordinates.
        let spread = unsafe {
            product.view().reshape::<Chip, Cluster<Intermediate>, Slice<Intermediate, Rows>,
                m![Panels, Rows % (Rows / 8), Intermediate % 64]>()
        };
        type Place<Intermediate, Rows> =
            m![Panels = 1 #{!} Panels, Rows % (Rows / 8), Intermediate % 64];
        Map::<
            DmTensor<
                f8e4m3,
                Chip,
                Cluster<Intermediate>,
                Slice<Intermediate, Rows>,
                Place<Intermediate, Rows>,
            >,
            OfPanel<Intermediate, Rows>,
        >::on(Main, |x| x.narrow().div(&scale).widen())
        .forward(
            context,
            (
                spread
                    .tile::<
                        m![Panels],
                        1,
                        m![Panels = 1 # Panels, Rows % (Rows / 8), Intermediate % 64],
                    >(P),
                quantized
                    .view_mut()
                    .tile::<m![Panels], 1, Place<Intermediate, Rows>>(P),
            ),
        );
    }
}
