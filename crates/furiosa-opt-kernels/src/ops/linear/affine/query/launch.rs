//! A launch's rows as its query, key and value projections read them: its spans stored in HBM,
//! then its periods in order, the pairs of tiles first and a last single tile. The value
//! projection's form begins the pairs, if any, and stages each period its own way.

use super::Tile;
use super::group::{PairOrTile, TilePair};
use crate::Module;
use crate::ops::Begin;
use crate::ops::linear::Affine;
use crate::ops::normalization::span::{Owned, Span, Spill};
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The normalized rows a launch's projections land from, in HBM: groups of eight rows, sixteen
/// features a block.
pub(crate) type Normalized<Hidden, All> =
    HbmTensor<bf16, Chip, m![All / 8, Hidden / 16, All % 8, Hidden % 16]>;

/// A launch's live rows `live` and `staging`: what the value projection's form keeps from one
/// period to the next.
pub struct Launch<Hidden: AxisName, F, All: AxisName> {
    live: Live<(), All>,
    staging: F,
    hidden: PhantomData<Hidden>,
}

impl<Hidden: AxisName, F, All: AxisName> Launch<Hidden, F, All> {
    /// The launch's live rows, before any period.
    pub(crate) fn new(live: Live<(), All>, staging: F) -> Self {
        Self {
            live,
            staging,
            hidden: PhantomData,
        }
    }

    /// Period `at` of group `G` over the launch's spans that `rows` stores, staged by its form.
    pub(crate) fn period<'l, G>(
        &'l mut self,
        rows: &'l Normalized<Hidden, All>,
        at: usize,
    ) -> Next<'l, G, Hidden, F, All> {
        Next {
            rows,
            staging: &mut self.staging,
            live: self.live,
            at,
            group: PhantomData,
        }
    }
}

/// Period `at` of a launch's pairs of tiles, or its last single tile, with `G` the period's
/// group: the launch's stored rows, its live rows and its form's staging.
pub(crate) struct Next<'l, G, Hidden: AxisName, F, All: AxisName> {
    pub(crate) rows: &'l Normalized<Hidden, All>,
    pub(crate) staging: &'l mut F,
    pub(crate) live: Live<(), All>,
    pub(crate) at: usize,
    pub(crate) group: PhantomData<G>,
}

/// A form that keeps nothing between periods begins its pairs with nothing.
impl<W, Hidden: AxisName, All: AxisName>
    Module<(Begin<Next<'_, TilePair, Hidden, (), All>>, Live<(), All>)> for Affine<W, ()>
{
    type Output = ();

    fn forward(
        &self,
        _: &mut Device,
        _: (Begin<Next<'_, TilePair, Hidden, (), All>>, Live<(), All>),
    ) {
    }
}

/// A projection of a period of a pair of tiles or of a single tile.
impl<'r, 'x, W, P, S, OP, OS, All: AxisName>
    Module<(&'r PairOrTile<P, S>, Live<(), All>, &'x mut ())> for Affine<W, ()>
where
    Self: for<'s> Module<(&'r P, Live<(), All>, &'s mut ()), Output = OP>
        + for<'s> Module<(&'r S, Live<(), All>, &'s mut ()), Output = OS>,
{
    type Output = PairOrTile<OP, OS>;

    fn forward(
        &self,
        device: &mut Device,
        (period, live, ()): (&'r PairOrTile<P, S>, Live<(), All>, &'x mut ()),
    ) -> Self::Output {
        match period {
            PairOrTile::Pair(rows) => PairOrTile::Pair(self.forward(device, (rows, live, &mut ()))),
            PairOrTile::Tile(rows) => PairOrTile::Tile(self.forward(device, (rows, live, &mut ()))),
        }
    }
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
            m![Capacity / 8 = { Span::SIZE / 8 } #{!} (Capacity / 8), Hidden / 16, Capacity % 8,
                Hidden % 16]>(live.start() / 8);
        if rows <= 8 {
            // SAFETY: the row groups retain their order when split into the two cluster halves.
            let halves = unsafe {
                span.reshape::<Chip, m![Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                    Span % (Span / 2) / 8, Hidden / 16, Span % 8, Hidden % 16]>(
                )
            };
            normalized.view().tile::<m![Span % (Span / 2)], 16,
                m![Span % (Span / 2) = 16 # (Span / 2), Hidden % 16]>(0)
                .to_hbm_view(&mut context.tdma, halves.tile::<m![Span % (Span / 2) / 8], 2,
                    m![Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                        Span % (Span / 2) / 8 = 2 #{!} (Span % (Span / 2) / 8), Hidden / 16,
                        Span % 8, Hidden % 16]>(0));
        } else if live.count::<Tile>() == 1 {
            // SAFETY: the row groups retain their order when split into the two cluster halves.
            let halves = unsafe {
                span.reshape::<Chip, m![Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                    Span % (Span / 2) / 8, Hidden / 16, Span % 8, Hidden % 16]>(
                )
            };
            normalized.view().tile::<m![Span % (Span / 2)], 128,
                m![Span % (Span / 2) = 128 # (Span / 2), Hidden % 16]>(0)
                .to_hbm_view(&mut context.tdma, halves.tile::<m![Span % (Span / 2) / 8], 16,
                    m![Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                        Span % (Span / 2) / 8 = 16 #{!} (Span % (Span / 2) / 8), Hidden / 16,
                        Span % 8, Hidden % 16]>(0));
        } else {
            normalized.view().to_hbm_view(&mut context.tdma, span);
        }
    }
}

/// Spill 64 rows per cluster half for the channel-scaled single-wave QKV input.
pub(crate) fn spill_half_wave<Hidden: AxisName, Capacity: AxisName>(
    context: &mut Device,
    home: &mut Normalized<Hidden, Capacity>,
    normalized: &Owned<Hidden, Span>,
    start: usize,
) {
    const { assert!(Capacity::SIZE.is_multiple_of(Span::SIZE)) };
    let span = home.view_mut().tile::<m![Capacity / 8], { Span::SIZE / 8 },
            m![Capacity / 8 = { Span::SIZE / 8 } #{!} (Capacity / 8), Hidden / 16, Capacity % 8,
                Hidden % 16]>(start / 8);
    // SAFETY: the row groups retain their order when split into the two cluster halves.
    let halves = unsafe {
        span.reshape::<Chip, m![Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                    Span % (Span / 2) / 8, Hidden / 16, Span % 8, Hidden % 16]>()
    };
    normalized.view().tile::<m![Span % (Span / 2)], 64,
                m![Span % (Span / 2) = 64 # (Span / 2), Hidden % 16]>(0)
                .to_hbm_view(&mut context.tdma, halves.tile::<m![Span % (Span / 2) / 8], 8,
                    m![Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                        Span % (Span / 2) / 8 = 8 #{!} (Span % (Span / 2) / 8), Hidden / 16,
                        Span % 8, Hidden % 16]>(0));
}
