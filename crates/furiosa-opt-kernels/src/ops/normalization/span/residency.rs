//! A launch's rows in HBM as the rows of one span on chip: [`Fill`] moves a tile's rows on chip
//! where a span loop enters, and [`Spill`] stores them back where it leaves.

use super::{Owned, Span};
use crate::Module;
use crate::ops::linear::tiling::BAND;
use crate::ops::normalization::{Blocked, Offset, Part, Spread};
use crate::tensor::live::{Live, Rows};
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

type Tile = Rows<128>;

/// The rows of a tile, on chip from the place in HBM it is given with.
pub(crate) struct Fill;

/// Stores a tile's rows from chip into the place in HBM they are given with.
pub(crate) struct Spill;

/// A span's rows split into the two cluster halves; a launch of at most eight rows, or a span's
/// single wave, is written alone.
impl<Hidden: AxisName, Capacity: AxisName, Chips: M + 'static>
    Module<(
        &HbmTensor<bf16, Chips, Blocked<Hidden, Capacity>>,
        Live<(), Capacity>,
    )> for Fill
{
    type Output = Owned<Hidden, Span, Chips>;

    fn forward(
        &self,
        context: &mut Device,
        (place, live): (
            &HbmTensor<bf16, Chips, Blocked<Hidden, Capacity>>,
            Live<(), Capacity>,
        ),
    ) -> Self::Output {
        const { assert!(Capacity::SIZE.is_multiple_of(Span::SIZE)) };
        // SAFETY: the tiled span retains the hidden features and splits its rows into cluster
        // halves.
        let rows = unsafe {
            place.view().tile::<m![Capacity], { Span::SIZE },
                m![{ Part<Hidden> }, Capacity = { Span::SIZE } # Capacity, { Offset<Hidden> }]>(
                    live.start(),
                )
                .reshape::<Chips, m![{ Part<Hidden> }, Span / (Span / 2) # (Capacity / (Span / 2)),
                    Span % (Span / 2), { Offset<Hidden> }]>()
        };
        let mut input = Self::Output::new();
        if live.rows() <= 8 {
            rows.tile::<m![Span % (Span / 2)], 8, m![{ Part<Hidden> },
                Span / (Span / 2) # (Capacity / (Span / 2)),
                Span % (Span / 2) = 8 # (Span / 2), { Offset<Hidden> }]>(0)
                .to_dm_view(&mut context.tdma, input.view_mut()
                    .tile::<m![Span % (Span / 2)], 8,
                        m![Span % (Span / 2) = 8 #{!} (Span / 2), { Offset<Hidden> }]>(0));
        } else if live.count::<Tile>() == 1 {
            rows.tile::<m![Span % (Span / 2)], 128, m![{ Part<Hidden> },
                Span / (Span / 2) # (Capacity / (Span / 2)),
                Span % (Span / 2) = 128 # (Span / 2), { Offset<Hidden> }]>(0)
                .to_dm_view(&mut context.tdma, input.view_mut()
                    .tile::<m![Span % (Span / 2)], 128,
                        m![Span % (Span / 2) = 128 #{!} (Span / 2), { Offset<Hidden> }]>(0));
        } else {
            rows.to_dm_view(&mut context.tdma, input.view_mut());
        }
        input
    }
}

/// A span's rows back to their place: as the fill lands them, a launch of at most eight rows, or a
/// span's single wave, moves alone.
impl<Hidden: AxisName, Capacity: AxisName, Chips: M + 'static>
    Module<(
        &mut HbmTensor<bf16, Chips, Blocked<Hidden, Capacity>>,
        &Owned<Hidden, Span, Chips>,
        Live<(), Capacity>,
    )> for Spill
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (place, rows, live): (
            &mut HbmTensor<bf16, Chips, Blocked<Hidden, Capacity>>,
            &Owned<Hidden, Span, Chips>,
            Live<(), Capacity>,
        ),
    ) {
        const { assert!(Capacity::SIZE.is_multiple_of(Span::SIZE)) };
        let span = place.view_mut().tile::<m![Capacity], { Span::SIZE },
            m![{ Part<Hidden> }, Capacity = { Span::SIZE } #{!} Capacity, { Offset<Hidden> }]>(
                live.start(),
            );
        // SAFETY: the same row digits split the tiled span into consecutive cluster halves.
        let halves = unsafe {
            span.reshape::<Chips, m![{ Part<Hidden> },
                Span / (Span / 2) #{!} (Capacity / (Span / 2)), Span % (Span / 2),
                { Offset<Hidden> }]>()
        };
        if live.rows() <= 8 {
            rows.view().tile::<m![Span % (Span / 2)], 8,
                m![Span % (Span / 2) = 8 # (Span / 2), { Offset<Hidden> }]>(0)
                .to_hbm_view(&mut context.tdma, halves.tile::<m![Span % (Span / 2)], 8,
                    m![{ Part<Hidden> }, Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                        Span % (Span / 2) = 8 #{!} (Span / 2), { Offset<Hidden> }]>(0));
        } else if live.count::<Tile>() == 1 {
            rows.view().tile::<m![Span % (Span / 2)], 128,
                m![Span % (Span / 2) = 128 # (Span / 2), { Offset<Hidden> }]>(0)
                .to_hbm_view(&mut context.tdma, halves.tile::<m![Span % (Span / 2)], 128,
                    m![{ Part<Hidden> }, Span / (Span / 2) #{!} (Capacity / (Span / 2)),
                        Span % (Span / 2) = 128 #{!} (Span / 2), { Offset<Hidden> }]>(0));
        } else {
            rows.view().to_hbm_view(&mut context.tdma, halves);
        }
    }
}

/// A span's row-major rows split into the two cluster halves.
type Halves<Hidden> = m![Span / (Span / 2), Span % (Span / 2), Hidden];

/// The first `ROWS` rows of each cluster half of a span's row-major rows.
type First<Hidden, const ROWS: usize> =
    m![Span / (Span / 2), Span % (Span / 2) = { ROWS } # (Span / 2), Hidden];

/// A span's rows in HBM as the dense projections write them, row by row, land on chip a tile of
/// the rows holding the live ones at a time: the first eight or 64 rows of each cluster half when
/// those hold them all, otherwise every row.
impl<Hidden: AxisName, Chips: M + 'static>
    Module<(&HbmTensor<bf16, Chips, m![Span, Hidden]>, Live<(), Span>)> for Fill
{
    type Output = Owned<Hidden, Span, Chips>;

    fn forward(
        &self,
        context: &mut Device,
        (place, live): (&HbmTensor<bf16, Chips, m![Span, Hidden]>, Live<(), Span>),
    ) -> Self::Output {
        const { assert!(Span::SIZE.is_multiple_of(2 * BAND)) };
        // SAFETY: the same row digits split the rows into consecutive cluster halves.
        let halves = unsafe { place.view().reshape::<Chips, Halves<Hidden>>() };
        let mut rows = Self::Output::new();
        if live.rows() <= 8 {
            halves
                .tile::<m![Span % (Span / 2)], 8, First<Hidden, 8>>(0)
                .to_dm_view(&mut context.tdma, rows.view_mut().tile::<m![Span % (Span / 2)], 8,
                    m![Span % (Span / 2) = 8 #{!} (Span / 2), { Offset<Hidden> }]>(0));
        } else if live.rows() <= BAND {
            halves
                .tile::<m![Span % (Span / 2)], BAND, First<Hidden, BAND>>(0)
                .to_dm_view(&mut context.tdma, rows.view_mut().tile::<m![Span % (Span / 2)], BAND,
                    m![Span % (Span / 2) = { BAND } #{!} (Span / 2), { Offset<Hidden> }]>(0));
        } else {
            place.view().to_dm_view(&mut context.tdma, rows.view_mut());
        }
        rows
    }
}

/// The rows a launch returns tokens of, among its hidden rows: each one's blocked byte offset.
pub(crate) struct Selection<'a, Hidden: AxisName, Capacity: AxisName, Chips: M + 'static = Chip> {
    pub(crate) hidden: &'a HbmTensor<bf16, Chips, Blocked<Hidden, Capacity>>,
    pub(crate) rows: &'a HbmTensor<i32, Chips, m![Capacity]>,
}

impl<Hidden: AxisName, Capacity: AxisName, Chips: M + 'static>
    Selection<'_, Hidden, Capacity, Chips>
{
    /// Tile `index` of `R` rows of the selected rows of span `tile`, counted from its first row,
    /// gathered into the feature slices a head reads.
    pub(crate) fn gather<R: AxisName>(
        &self,
        context: &mut Device,
        tile: Live<(), Capacity>,
        index: usize,
    ) -> Spread<Hidden, R, Chips> {
        let mut offsets = HbmTensor::<i32, Chips, m![R]>::new();
        self.rows
            .view()
            .tile::<m![Capacity / R], 1, m![Capacity / R = 1 # (Capacity / R), Capacity % R]>(
                tile.start() / R::SIZE + index,
            )
            .to_hbm_view(&mut context.tdma, offsets.view_mut());
        self.hidden
            .gather::<m![Capacity], m![Hidden]>()
            .by_byte_offsets(&offsets)
            .to_dm(&mut context.tdma)
    }
}

/// A span of the selected rows, gathered a wave of 128 at a time into the feature slices the
/// final norm reads.
impl<Hidden: AxisName, Capacity: AxisName, Chips: M + 'static>
    Module<(&Selection<'_, Hidden, Capacity, Chips>, Live<(), Capacity>)> for Fill
{
    type Output = Spread<Hidden, Span, Chips>;

    fn forward(
        &self,
        context: &mut Device,
        (selection, tile): (&Selection<'_, Hidden, Capacity, Chips>, Live<(), Capacity>),
    ) -> Self::Output {
        const { assert!(Capacity::SIZE.is_multiple_of(Span::SIZE)) };
        let mut rows: Self::Output = DmTensor::new();
        let (_, waves) = tile.groups::<Tile>();
        for wave in 0..waves {
            let gathered = selection.gather::<Tile>(&mut *context, tile, wave);
            gathered.view().to_dm_view(
                &mut context.tdma,
                rows.view_mut().tile::<m![Span / Tile], 1, m![
                    Span / Tile = 1 #{!} (Span / Tile), Span % Tile, { Offset<Hidden> }
                ]>(wave),
            );
        }
        rows
    }
}
