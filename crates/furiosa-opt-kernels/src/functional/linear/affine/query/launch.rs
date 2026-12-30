//! A launch's rows as its query, key and value projections read them: its spans stored in HBM,
//! then its periods in order, the pairs of tiles first and a last single tile. The value
//! projection's form begins the pairs, if any, and stages each period its own way.

use super::Tile;
use super::group::TilePair;
use crate::Module;
use crate::functional::Begin;
use crate::functional::linear::Affine;
use crate::functional::normalization::{Offset, Part};

use crate::functional::normalization::span::{Owned, Span, Spill};
use crate::primitives::{Transport, contramap};
use crate::tensor::Chip;
use crate::tensor::live::Live;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The normalized rows a launch's projections land from, in HBM: groups of eight rows, sixteen
/// features a block.
pub(crate) type Normalized<Hidden, All> =
    HbmTensor<bf16, Chip, m![All / 8, { Part<Hidden> }, All % 8, { Offset<Hidden> }]>;

/// A launch's live rows, whose periods the value projection begins.
pub struct Launch<Hidden: AxisName, All: AxisName> {
    live: Live<(), All>,
    hidden: PhantomData<Hidden>,
}

impl<Hidden: AxisName, All: AxisName> Launch<Hidden, All> {
    /// The launch's live rows, before any period.
    pub(crate) fn new(live: Live<(), All>) -> Self {
        Self {
            live,
            hidden: PhantomData,
        }
    }

    /// Period `at` of group `G` over the launch's spans that `rows` stores.
    pub(crate) fn period<'l, G>(
        &self,
        rows: &'l Normalized<Hidden, All>,
        at: usize,
    ) -> Next<'l, G, Hidden, All> {
        Next {
            rows,
            live: self.live,
            at,
            group: PhantomData,
        }
    }
}

/// Period `at` of a launch's pairs of tiles, or its last single tile, with `G` the period's
/// group: the launch's stored rows and its live rows.
pub(crate) struct Next<'l, G, Hidden: AxisName, All: AxisName> {
    pub(crate) rows: &'l Normalized<Hidden, All>,
    pub(crate) live: Live<(), All>,
    pub(crate) at: usize,
    pub(crate) group: PhantomData<G>,
}

/// A form that keeps nothing between periods begins its pairs with nothing.
impl<W, Hidden: AxisName, All: AxisName>
    Module<(Begin<Next<'_, TilePair, Hidden, All>>, Live<(), All>)> for Affine<W, ()>
{
    type Output = ();

    fn forward(&self, _: &mut Device, _: (Begin<Next<'_, TilePair, Hidden, All>>, Live<(), All>)) {}
}

/// The span rows a norm leaves, by groups of eight rows; the rows of a launch of at most eight
/// rows, or of a span's single wave, move alone.
impl<Hidden: AxisName, Capacity: AxisName>
    Module<(
        &mut Normalized<Hidden, Capacity>,
        &Owned<Hidden, Span>,
        (Live<(), Capacity>, usize),
    )> for Spill
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (place, normalized, (live, rows)): (
            &mut Normalized<Hidden, Capacity>,
            &Owned<Hidden, Span>,
            (Live<(), Capacity>, usize),
        ),
    ) {
        const { assert!(Capacity::SIZE.is_multiple_of(Span::SIZE)) };
        let span = place.view_mut().tile::<m![Capacity / 8], { Span::SIZE / 8 },
            m![Capacity / 8 = { Span::SIZE / 8 } #{!} (Capacity / 8), { Part<Hidden> }, Capacity % 8,
                { Offset<Hidden> }]>(live.start() / 8);
        if rows <= 8 {
            // SAFETY: the row groups retain their order when split into the two cluster halves.
            let halves = unsafe {
                span.reshape::<Chip, m![Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                    Span % (Span / 2) / 8, { Part<Hidden> }, Span % 8, { Offset<Hidden> }]>(
                )
            };
            contramap::<_, { Transport::Tdma }, (), _>(context, (normalized.view().tile::<m![Span % (Span / 2)], 16,
                m![Span % (Span / 2) = 16 # (Span / 2), { Offset<Hidden> }]>(0), halves.tile::<m![Span % (Span / 2) / 8], 2,
                    m![Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                        Span % (Span / 2) / 8 = 2 #{!} (Span % (Span / 2) / 8), { Part<Hidden> },
                        Span % 8, { Offset<Hidden> }]>(0)));
        } else if live.count::<Tile>() == 1 {
            // SAFETY: the row groups retain their order when split into the two cluster halves.
            let halves = unsafe {
                span.reshape::<Chip, m![Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                    Span % (Span / 2) / 8, { Part<Hidden> }, Span % 8, { Offset<Hidden> }]>(
                )
            };
            contramap::<_, { Transport::Tdma }, (), _>(context, (normalized.view().tile::<m![Span % (Span / 2)], 128,
                m![Span % (Span / 2) = 128 # (Span / 2), { Offset<Hidden> }]>(0), halves.tile::<m![Span % (Span / 2) / 8], 16,
                    m![Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                        Span % (Span / 2) / 8 = 16 #{!} (Span % (Span / 2) / 8), { Part<Hidden> },
                        Span % 8, { Offset<Hidden> }]>(0)));
        } else {
            contramap::<_, { Transport::Tdma }, (), _>(context, (normalized.view(), span));
        }
    }
}
