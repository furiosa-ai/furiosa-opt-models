//! A launch's rows as its query, key and value projections read them: its spans stored in HBM,
//! then its periods in order, the pairs of tiles first and a last single tile. The value
//! projection's form begins the pairs, if any, and stages each period its own way.

use super::Tile;
use crate::Module;
use crate::functional::normalization::span::{Owned, Span, Spill};
use crate::functional::normalization::{Offset, Part};
use crate::primitives::{Transport, contramap};
use crate::tensor::Chip;
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;

/// The normalized rows a launch's projections land from, in HBM: groups of eight rows, sixteen
/// features a block.
pub(crate) type Normalized<Hidden, All> =
    HbmTensor<bf16, Chip, m![All / 8, { Part<Hidden> }, All % 8, { Offset<Hidden> }]>;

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
