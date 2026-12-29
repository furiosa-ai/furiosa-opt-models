//! The operands a launch's attention front reads beside its token IDs and live count, packed on
//! the host in the launch's units: each row's position and cache slot, its attention work and the
//! rows it returns.
//!
//! - A one-row request is a work item over its history in the pool; any other request is a prompt
//!   chunk over its cached history and its own rows, or under a fixed tiling each of its rows a
//!   work item of its own, so a row's values do not depend on how its prompt splits across calls.
//! - Slots and chunk tables are pool byte offsets, selected rows blocked hidden-row byte offsets.

use super::Packed;
use crate::Error;
use furiosa_opt_kernels::models::decoder::{FIELDS, Tiling};
use furiosa_opt_kernels::ops::functional::attention::full::paged::{self, chunks};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_std::prelude::*;
use std::ops::Range;

/// Bytes between two rows of the blocked hidden state, which interleaves 16 features of each row.
const ROW_BYTES: usize = 16 * size_of::<bf16>();

/// Block IDs a work item reads in one run: an item row's request's table is padded to whole runs.
const RUN: usize = 16;

/// One request's appended rows in a call: its call rows, the positions cached before them and the
/// blocks its positions use.
pub(in super::super) struct Appended {
    pub(in super::super) rows: Range<usize>,
    pub(in super::super) cached: usize,
    pub(in super::super) blocks: Vec<u32>,
}

/// A launch's rows as the host packs them, at the capacities of `Capacity` rows, `Reach` written
/// rows and the prompt chunks, each over at most `W` windows of history.
#[derive(Debug)]
struct Tables<W> {
    /// Each row's position; a padding row keeps its index.
    positions: Vec<i32>,
    /// The pool byte offset each live row's keys and values are written to.
    slots: Vec<i32>,
    /// Each item row's segment: its row, one row, its cached positions, the index of its request's
    /// first block ID in `history` and its block count.
    decode: Vec<[i32; FIELDS]>,
    /// The item rows' requests' block IDs, each request's padded to whole runs with its last.
    history: Vec<i32>,
    chunks: chunks::Packing<W>,
    /// The blocked hidden-row byte offset of each row the launch returns, in order.
    selected: Vec<i32>,
}

impl<W: AxisName> Tables<W> {
    /// The launch of `appended`, in call row order, returning the call rows `kept`, for the cache
    /// blocks of `KvHeads` heads of `Head` features, tiled as `tiling` says; refuses what the
    /// launch cannot hold.
    fn new<
        Capacity: AxisName,
        Reach: AxisName,
        Sequences: AxisName,
        KvHeads: AxisName,
        Head: AxisName,
    >(
        appended: &[Appended],
        kept: &[usize],
        tiling: Tiling,
    ) -> Result<Self, Error> {
        let invalid = |message: &str| Error::InvalidInput(message.into());
        let int =
            |value: usize| i32::try_from(value).map_err(|_| invalid("an operand exceeds I32"));
        let rows = appended.last().map_or(0, |request| request.rows.end);
        if rows > Capacity::SIZE {
            return Err(invalid("live rows exceed the compiled envelope"));
        }
        let (slot, table) = (
            Blocks::<KvHeads, Head>::ROW_STRIDE as usize,
            Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize,
        );
        let mut tables = Self {
            positions: (0..Capacity::SIZE).map(int).collect::<Result<_, Error>>()?,
            slots: vec![0; Reach::SIZE],
            decode: Vec::new(),
            history: Vec::new(),
            chunks: chunks::Packing::new::<Sequences>(),
            selected: (kept.iter())
                .map(|&row| int(row * ROW_BYTES))
                .collect::<Result<_, Error>>()?,
        };
        for request in appended {
            for (row, position) in request.rows.clone().zip(request.cached..) {
                let block = request.blocks[position / Block::SIZE] as usize;
                tables.positions[row] = int(position)?;
                tables.slots[row] = int((block * Block::SIZE + position % Block::SIZE) * slot)?;
            }
            if request.rows.len() == 1 || tiling == Tiling::Fixed {
                let ids = (request.blocks.iter()).map(|&id| int(id as usize));
                let start = tables.history.len();
                for (row, position) in request.rows.clone().zip(request.cached..) {
                    tables.decode.push([
                        int(row)?,
                        1,
                        int(position)?,
                        int(start)?,
                        int((position + 1).div_ceil(Block::SIZE))?,
                    ]);
                }
                tables
                    .history
                    .extend(ids.collect::<Result<Vec<_>, Error>>()?);
                let last = tables.history[tables.history.len() - 1];
                let end = start + request.blocks.len().next_multiple_of(RUN);
                tables.history.resize(end, last);
                continue;
            }
            let chunks = &mut tables.chunks;
            let at = chunks.count;
            if at == Sequences::SIZE {
                return Err(Error::Unsupported {
                    name: "batch".into(),
                    reason: "call has more prompt requests than compiled".into(),
                });
            }
            let (tile, entries) = (
                chunks.lanes.len() / Sequences::SIZE,
                chunks.tables.len() / Sequences::SIZE,
            );
            if request.blocks.len() > entries {
                return Err(invalid("a prompt request's blocks exceed a chunk's table"));
            }
            chunks.q[at] = int(request.rows.len())?;
            chunks.h[at] = int(request.cached)?;
            chunks.start[at] = int(request.rows.start)?;
            chunks.lanes[at * tile..(at + 1) * tile].fill(int(request.cached)?);
            for (entry, &id) in chunks.tables[at * entries..]
                .iter_mut()
                .zip(&request.blocks)
            {
                *entry = int(id as usize * table)?;
            }
            chunks.count += 1;
        }
        Ok(tables)
    }
}

impl<A> Packed<'_, A> {
    /// The arrays a launch's attention front reads, in the order its operands bind them: positions,
    /// write slots, the work items of `KvHeads` heads grouped `G` of `Head` features in `Waves`,
    /// the prompt chunks over at most `W` windows, the count of selected rows and the selected rows
    /// of cache `cache`; each as the values the launch uses and all its words. Its rows
    /// attend tiled as `tiling` says. Refuses a call the launch cannot hold before anything moves.
    pub(crate) fn operands<
        Capacity: AxisName,
        Reach: AxisName,
        Sequences: AxisName,
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        W: AxisName,
    >(
        &self,
        cache: usize,
        tiling: Tiling,
    ) -> Result<Vec<(Vec<i32>, usize)>, Error> {
        let tables = Tables::<W>::new::<Capacity, Reach, Sequences, KvHeads, Head>(
            &self.appended[cache],
            &self.kept,
            tiling,
        )?;
        let items = paged::Packing::new::<KvHeads, G, Head, Waves, Reach>(
            &tables.decode,
            &tables.history,
            tiling,
        );
        let items = (items.reads()).map(|(values, words)| (values.to_vec(), words));
        let mut selected = tables.selected.clone();
        selected.resize(Capacity::SIZE, 0);
        let count = i32::try_from(tables.selected.len())
            .map_err(|error| Error::InvalidInput(error.to_string()))?;
        let arrays: Vec<_> = [
            (tables.positions, Capacity::SIZE),
            (tables.slots, Reach::SIZE),
        ]
        .into_iter()
        .chain(items)
        .chain(tables.chunks.reads()?)
        .chain([(vec![count], 1), (selected, Capacity::SIZE)])
        .collect();
        if arrays.iter().any(|(values, words)| values.len() > *words) {
            return Err(Error::InvalidInput(
                "a launch operand exceeds the compiled envelope".into(),
            ));
        }
        Ok(arrays)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    axes![
        Capacity = 64,
        Reach = 128,
        Sequences = 2,
        KvHeads = 8,
        Head = 128,
        Windows = 80
    ];

    const SLOT: i32 = Blocks::<KvHeads, Head>::ROW_STRIDE;
    const BYTES: i32 = Blocks::<KvHeads, Head>::BLOCK_STRIDE;
    const ROW: i32 = ROW_BYTES as i32;

    /// The tables of requests `(rows, cached, blocks)` in call row order, keeping `kept`, tiled
    /// as `tiling` says.
    fn tiled(
        requests: &[(Range<usize>, usize, &[u32])],
        kept: &[usize],
        tiling: Tiling,
    ) -> Result<Tables<Windows>, Error> {
        let appended: Vec<_> = (requests.iter())
            .map(|(rows, cached, blocks)| Appended {
                rows: rows.clone(),
                cached: *cached,
                blocks: blocks.to_vec(),
            })
            .collect();
        Tables::new::<Capacity, Reach, Sequences, KvHeads, Head>(&appended, kept, tiling)
    }

    /// The tables of requests `(rows, cached, blocks)` in call row order, keeping `kept`.
    fn pack(
        requests: &[(Range<usize>, usize, &[u32])],
        kept: &[usize],
    ) -> Result<Tables<Windows>, Error> {
        tiled(requests, kept, Tiling::Adaptive)
    }

    /// One-row requests attend as items from row 0, each writing its next slot; a prompt request
    /// is a chunk after them, with its history, first row and a table entry per block.
    #[test]
    fn packs_items_then_chunks() -> Result<(), Error> {
        let tables = pack(
            &[
                (0..1, 30, &[4, 5]),
                (1..2, 5, &[9]),
                (2..22, 40, &[1, 2, 3, 4]),
            ],
            &[0, 1, 21],
        )?;
        assert_eq!(tables.positions[..4], [30, 5, 40, 41]);
        assert_eq!(tables.positions[22], 22);
        assert_eq!(
            tables.slots[..2],
            [(5 * 16 + 14) * SLOT, (9 * 16 + 5) * SLOT]
        );
        assert_eq!(tables.slots[2], (3 * 16 + 8) * SLOT);
        assert_eq!(tables.decode, [[0, 1, 30, 0, 2], [1, 1, 5, 16, 1]]);
        let padded = |ids: &[i32]| {
            let mut table = ids.to_vec();
            table.resize(RUN, ids[ids.len() - 1]);
            table
        };
        assert_eq!(tables.history, [padded(&[4, 5]), padded(&[9])].concat());
        let chunks = &tables.chunks;
        assert_eq!(chunks.count, 1);
        assert_eq!((chunks.q[0], chunks.h[0], chunks.start[0]), (20, 40, 2));
        assert_eq!(
            chunks.tables[..5],
            [BYTES, 2 * BYTES, 3 * BYTES, 4 * BYTES, 0]
        );
        assert!(
            chunks.lanes[..chunks.lanes.len() / 2]
                .iter()
                .all(|&h| h == 40)
        );
        assert_eq!(tables.selected, [0, ROW, 21 * ROW]);
        Ok(())
    }

    /// Under a fixed tiling every row of every request is an item over its request's blocks, in
    /// call row order, and no prompt chunk is packed.
    #[test]
    fn packs_every_row_an_item_under_a_fixed_tiling() -> Result<(), Error> {
        let requests = [(0..1, 30, &[4, 5][..]), (1..4, 15, &[1, 2][..])];
        let tables = tiled(&requests, &[0, 3], Tiling::Fixed)?;
        let rows = [
            [0, 1, 30, 0, 2],
            [1, 1, 15, 16, 1],
            [2, 1, 16, 16, 2],
            [3, 1, 17, 16, 2],
        ];
        assert_eq!((tables.decode, tables.chunks.count), (rows.to_vec(), 0));
        assert_eq!(tables.positions[..4], [30, 15, 16, 17]);
        Ok(())
    }

    /// The selected rows follow the kept order, not the call rows' order.
    #[test]
    fn selects_rows_in_kept_order() -> Result<(), Error> {
        let tables = pack(&[(0..1, 3, &[7]), (1..4, 0, &[2])], &[3, 0])?;
        assert_eq!(tables.selected, [3 * ROW, 0]);
        Ok(())
    }

    /// A call that keeps no row selects none and still packs its rows.
    #[test]
    fn packs_an_empty_selection() -> Result<(), Error> {
        let tables = pack(&[(0..3, 0, &[2])], &[])?;
        assert!(tables.selected.is_empty());
        assert_eq!(
            (tables.chunks.count, tables.positions[..3].to_vec()),
            (1, vec![0, 1, 2])
        );
        Ok(())
    }

    /// A call past the launch's rows or prompt chunks is refused with the bound's own message.
    #[test]
    fn refuses_what_a_launch_cannot_hold() {
        let rows = pack(&[(0..65, 0, &[1, 2, 3, 4, 5])], &[]).unwrap_err();
        assert!(matches!(rows, Error::InvalidInput(_)));
        assert_eq!(rows.to_string(), "live rows exceed the compiled envelope");
        let three = [
            (0..2, 0, &[1][..]),
            (2..4, 0, &[2][..]),
            (4..6, 0, &[3][..]),
        ];
        let chunks = pack(&three, &[]).unwrap_err();
        assert!(matches!(chunks, Error::Unsupported { .. }));
        assert_eq!(
            chunks.to_string(),
            "batch: unsupported, call has more prompt requests than compiled"
        );
    }
}
