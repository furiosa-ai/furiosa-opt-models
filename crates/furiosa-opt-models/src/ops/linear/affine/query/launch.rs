//! A launch's rows as its query, key and value projections read them: its spans stored in HBM,
//! then its periods in order, the pairs of tiles first and a last single tile. The value
//! projection's form begins the pairs, if any, and stages each period its own way.

use super::Tile;
use super::group::{TilePair, Tiles};
use crate::Begin;
use crate::Module;
use crate::modules::generic::Either;
use crate::ops::linear::Affine;
use crate::ops::normalization::span::{Owned, Span};
use crate::tensor::live::{Live, Spill};
use crate::tensor::parallel::Chip;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The normalized rows a launch's projections land from, in HBM: groups of eight rows, sixteen
/// features a block.
pub(crate) type Normalized<Hidden, All> =
    HbmTensor<bf16, Chip, m![All / 8, Hidden / 16, All % 8, Hidden % 16]>;

type PairPeriod<Hidden, All> = super::matrix::Period<Hidden, TilePair, All>;
type SinglePeriod<Hidden, All> = super::matrix::Period<Hidden, Tiles<1>, All>;

/// A launch's live rows `live` and `staging`: what the value projection's form keeps from one
/// period to the next; staging also records its stored spans and tiles.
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
impl<W, Hidden: AxisName, All: AxisName, Env>
    Module<Begin<Next<'_, TilePair, Hidden, (), All>>, Env, &mut ()> for Affine<W, ()>
{
    type Output = ();

    fn forward(
        &self,
        _: &mut Device,
        _: Env,
        _: &mut (),
        _: Begin<Next<'_, TilePair, Hidden, (), All>>,
    ) {
    }
}

/// A projection of a period of a pair of tiles or of a single tile.
impl<'r, W, Hidden: AxisName, All: AxisName, OP, OS, Env: Copy>
    Module<&'r Either<PairPeriod<Hidden, All>, SinglePeriod<Hidden, All>>, Env, &mut ()>
    for Affine<W, ()>
where
    Self: for<'s> Module<&'r PairPeriod<Hidden, All>, Env, &'s mut (), Output = OP>
        + for<'s> Module<&'r SinglePeriod<Hidden, All>, Env, &'s mut (), Output = OS>,
{
    type Output = Either<OP, OS>;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        _: &mut (),
        period: &'r Either<PairPeriod<Hidden, All>, SinglePeriod<Hidden, All>>,
    ) -> Self::Output {
        match period {
            Either::Left(rows) => Either::Left(self.forward(device, env, &mut (), rows)),
            Either::Right(rows) => Either::Right(self.forward(device, env, &mut (), rows)),
        }
    }
}

/// A quantized projection of a period of a pair of tiles or its last single tile.
impl<'r, W, Hidden: AxisName, KvHeads: AxisName, OP, OS, Env: Copy>
    Module<
        &'r Either<
            super::fp8::PairPeriod<Hidden, KvHeads>,
            super::fp8::SinglePeriod<Hidden, KvHeads>,
        >,
        Env,
        &mut (),
    > for Affine<W, ()>
where
    Self: for<'s> Module<&'r super::fp8::PairPeriod<Hidden, KvHeads>, Env, &'s mut (), Output = OP>
        + for<'s> Module<&'r super::fp8::SinglePeriod<Hidden, KvHeads>, Env, &'s mut (), Output = OS>,
{
    type Output = Either<OP, OS>;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        _: &mut (),
        period: &'r Either<
            super::fp8::PairPeriod<Hidden, KvHeads>,
            super::fp8::SinglePeriod<Hidden, KvHeads>,
        >,
    ) -> Self::Output {
        match period {
            Either::Left(rows) => Either::Left(self.forward(device, env, &mut (), rows)),
            Either::Right(rows) => Either::Right(self.forward(device, env, &mut (), rows)),
        }
    }
}

/// The span rows a norm leaves, by groups of eight rows; the rows of a launch of at most eight
/// rows, or of a span's single wave, move alone.
impl<'r, Hidden: AxisName, Capacity: AxisName>
    Spill<Device, &'r Owned<Hidden, Span>, (Live<(), Capacity>, usize)>
    for Normalized<Hidden, Capacity>
{
    fn spill(
        &mut self,
        context: &mut Device,
        normalized: &'r Owned<Hidden, Span>,
        (live, rows): (Live<(), Capacity>, usize),
    ) {
        const { assert!(Capacity::SIZE.is_multiple_of(Span::SIZE)) };
        let span = self.view_mut().tile::<m![Capacity / 8], { Span::SIZE / 8 },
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
