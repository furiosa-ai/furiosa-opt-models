//! A launch's wide rows as work items, packed on the host from the rows' compact history.
//!
//! - A row of `keys` keys holds `ceil(keys / 16)` blocks and takes `ceil(blocks / 64 C)`
//!   consecutive items; `C` columns serve an item, `16 / C` items a wave.
//! - Adaptively, `C` is the least that holds the longest row in four blocks a slice, widened while
//!   the rows leave slices idle, at most half the launch's columns over the rows: the columns of
//!   all items then fill at most the launch's waves. A fixed tiling takes [`Shape::FIXED`].
//! - A column's tables name the pool byte offset of every block it fills, how many keys it sees,
//!   and where its row's query and output rows and its item's partials lie.
//! - A launch uses its tables' rows of its waves rounded up to a pair, its jobs' rows of its merge
//!   tiles, the key positions only with waves and the merge inputs only with merges, and no other
//!   word; the columns of a wave past the last are columns of no item.

use super::{Bind, CACHED, LEN, START, TABLE, Tiling};
use crate::Error;
use furiosa_opt_kernels::models::decoder::FIELDS;
use furiosa_opt_kernels::models::decoder::paged::wide::{
    Column, Decodes, Eight, Input, Jobs, Quad, SINKS, Shape, Tables, Wide,
};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;
use std::mem;

/// The arrays of a launch's wide rows, which a [`Wide`] binds in turn.
pub(super) const ARRAYS: usize = 16;

const BLOCK_SHIFT: i32 = Block::SIZE.ilog2() as i32;
/// Byte stride of a quad of block IDs.
const QUAD_STRIDE: i32 = (Quad::SIZE * size_of::<i32>()) as i32;
/// The columns of a flit's eight cells, one value each.
const FLIT: usize = 8;

/// A launch's wide rows as the arrays the wide body reads, each the leading words the launch uses
/// of its compiled capacity.
pub(super) struct Packing {
    images: [Vec<i32>; ARRAYS],
    words: [usize; ARRAYS],
}

/// How rows of `keys` keys are laid out: each row's blocks and items, the columns an item takes
/// and the waves they fill.
struct Layout {
    blocks: Vec<i32>,
    longest: i32,
    depth: i32,
    width: i32,
    groups: i32,
    counts: Vec<i32>,
    waves: i32,
}

impl Layout {
    /// The layout of rows of `keys` keys over `Waves` waves of the wide domain, tiled as `tiling`
    /// says.
    fn new<Waves: AxisName, Time: AxisName>(keys: &[i32], tiling: Tiling) -> Self {
        Self::for_capacity::<Time>(keys, Waves::SIZE, tiling)
    }

    fn for_capacity<Time: AxisName>(keys: &[i32], capacity: usize, tiling: Tiling) -> Self {
        let item_shift = Time::SIZE.ilog2() as i32;
        let blocks: Vec<i32> = keys.iter().map(|&keys| Shape::blocks(keys)).collect();
        let ceil_log2 = |x: i32| (0..16).filter(|bit| (1 << bit) < x).count() as i32;
        let longest = blocks.iter().copied().max().unwrap_or(0);
        let (reach, spread) = (ceil_log2(longest), ceil_log2(keys.len() as i32));
        let half = capacity * Column::SIZE / 2;
        let widened = ((reach - item_shift).clamp(0, 4) + spread)
            .max(reach.min(4))
            .min(half.ilog2() as i32);
        let depth = match tiling {
            Tiling::Adaptive => (widened - spread).min(4),
            Tiling::Fixed => Shape::FIXED,
        };
        let (width, groups) = (1 << depth, Column::SIZE as i32 >> depth);
        let counts: Vec<i32> = blocks
            .iter()
            .map(|&blocks| Shape::items::<Time>(blocks, depth))
            .collect();
        let items: i32 = counts.iter().sum();
        let waves = Shape::waves(items, depth);
        Self {
            blocks,
            longest,
            depth,
            width,
            groups,
            counts,
            waves,
        }
    }
}

impl Packing {
    /// The waves of `Waves` wide rows `segments` fill, tiled adaptively.
    pub(super) fn waves<Waves: AxisName, Time: AxisName>(segments: &[&[i32; FIELDS]]) -> usize {
        let keys: Vec<i32> = segments.iter().map(|row| row[LEN] + row[CACHED]).collect();
        Layout::new::<Waves, Time>(&keys, Tiling::Adaptive).waves as usize
    }

    pub(super) fn waves_fit<Time: AxisName>(
        keys: &[i32],
        capacity: usize,
        tiling: Tiling,
    ) -> (usize, bool) {
        let layout = Layout::for_capacity::<Time>(keys, capacity, tiling);
        let items: i32 = layout.counts.iter().sum();
        (
            layout.waves as usize,
            Shape::fits(layout.waves, items, capacity),
        )
    }

    /// The items of wide rows `segments` with block IDs `ids`, each row padded to whole runs, tiled
    /// as `tiling` says over `Waves` waves; `Reach` holds the attended rows, the last 16 the sinks.
    pub(super) fn new<
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        Reach: AxisName,
        D: MaterializableScalar,
        Time: AxisName,
    >(
        segments: &[&[i32; FIELDS]],
        ids: &[i32],
        tiling: Tiling,
    ) -> Self {
        let item_shift = Time::SIZE.ilog2() as i32;
        let rows = segments.len();
        assert!(rows <= Decodes::SIZE, "decode rows exceed the envelope");
        let keys: Vec<i32> = segments.iter().map(|row| row[LEN] + row[CACHED]).collect();
        let Layout {
            blocks,
            longest,
            depth,
            width,
            groups,
            counts,
            waves,
        } = Layout::new::<Waves, Time>(&keys, tiling);
        let firsts: Vec<i32> = counts
            .iter()
            .scan(0, |sum, count| Some(mem::replace(sum, *sum + count)))
            .collect();
        let items: i32 = counts.iter().sum();
        let peak = counts.iter().copied().max().unwrap_or(0);
        let paired = (waves as usize).next_multiple_of(Shape::PAIR);
        let units = (((longest * groups + 63) >> 6) + 1) >> 1;
        let merges = if peak > 1 { (rows as i32 + 7) >> 3 } else { 0 };
        assert!(
            Shape::fits(waves, items, Waves::SIZE),
            "items exceed the envelope"
        );
        let wave = |cells: usize| paired * cells;
        let (waving, merging) = (usize::from(waves > 0), usize::from(merges > 0));
        let jobs_read = merges as usize * Eight::SIZE * FLIT;
        let mut entries = vec![0; wave(Column::SIZE * Time::SIZE)];
        let [
            mut lengths,
            mut queries,
            mut outputs,
            mut partials,
            mut scales,
        ] = [(); 5].map(|()| vec![0; wave(Column::SIZE)]);
        let mut limits = vec![0; waving * (Column::SIZE - 1) * Waves::SIZE * FLIT + wave(FLIT)];
        let row_stride = (<m![KvHeads, G, Head]>::SIZE * size_of::<bf16>()) as i32;
        let last = (ids.len() as i32 - Quad::SIZE as i32) * size_of::<i32>() as i32;
        for physical in 0..paired * Column::SIZE {
            // Items take consecutive slices; the slices of column `ordinal` are those of `physical`
            // with the two low bits swapped.
            let ordinal = (physical & !3) | ((physical & 1) << 1) | ((physical >> 1) & 1);
            let k = physical as i32;
            let item = (k * groups) >> Column::SIZE.ilog2();
            let present = i32::from(item < items);
            let row = firsts.partition_point(|first| first * width <= k) - 1;
            let before = ((item - firsts[row]) * width) << item_shift;
            let used = blocks[row] - before;
            let first = segments[row][TABLE] + before;
            let column = k - item * width;
            let rounds = (used * groups) >> (Column::SIZE * Quad::SIZE).ilog2();
            let partial = (used - (((rounds * width) + column) << 2)).clamp(0, 4);
            let length = (((rounds << 2) + partial) * present).min(Time::SIZE as i32);
            let skipped = ((column * 4) + before) << BLOCK_SHIFT;
            let query = segments[row][START] * row_stride;
            let sink =
                ((k & (Column::SIZE as i32 - 1)) + (Reach::SIZE - SINKS) as i32) * row_stride;
            let writes = ((present << 1) - counts[row]).clamp(0, 1);
            lengths[ordinal] = length;
            let (wave, at) = (ordinal / Column::SIZE, ordinal % Column::SIZE);
            limits[(at * Waves::SIZE + wave) * FLIT] = (keys[row] - skipped) * present;
            queries[ordinal] = query;
            outputs[ordinal] = (query - sink) * writes + sink;
            partials[ordinal] = item * Shape::partial_stride::<KvHeads, G, Head>();
            scales[ordinal] = item * Shape::scale_stride::<KvHeads, G>();
            // A quad of the item's blocks a slot of four, clamped into the row's padded table.
            let origin = (column << QUAD_STRIDE.ilog2()) + (first << 2);
            let bound = ((((used + Block::SIZE as i32 - 1) >> BLOCK_SHIFT)
                << (Block::SIZE * size_of::<i32>()).ilog2())
                + (first << 2)
                - QUAD_STRIDE)
                .min(last);
            for slot in 0..length as usize {
                let quad = (((slot as i32 / 4) * width) << QUAD_STRIDE.ilog2()) + origin;
                let id = (quad.min(bound).max(0) >> 2) as usize + slot % 4;
                entries[(wave * Time::SIZE + slot) * Column::SIZE + at] =
                    ids[id] * Blocks::<KvHeads, Head, Block, D>::BLOCK_BYTES as i32;
            }
        }
        // A merge tile's eight jobs take eight rows, so the launch's tiles take every row.
        let jobs = |value: &dyn Fn(usize) -> i32| -> Vec<i32> {
            let mut flits = vec![0; jobs_read];
            for (flit, row) in flits.iter_mut().step_by(FLIT).zip(0..rows) {
                *flit = value(row);
            }
            flits
        };
        // Input `q` of each of a tile's eight jobs.
        let mut inputs = vec![0; merging * Eight::SIZE * Input::SIZE * FLIT];
        for (flit, at) in inputs.iter_mut().step_by(FLIT).zip(0..) {
            *flit = (at % Input::SIZE) as i32;
        }
        let key = |at: usize| {
            let (token, slot) = (at / Time::SIZE, at % Time::SIZE);
            (token + 16 * (slot % 4) + 64 * (1 << depth) * (slot / 4)) as i32
        };
        Self {
            images: [
                vec![waves],
                vec![depth],
                vec![units.min((Time::SIZE / 8) as i32)],
                vec![merges],
                entries,
                lengths,
                queries,
                outputs,
                partials,
                scales,
                limits,
                (0..waving * Block::SIZE * Time::SIZE).map(key).collect(),
                jobs(&|row| firsts[row]),
                jobs(&|row| counts[row]),
                jobs(&|row| segments[row][START]),
                inputs,
            ],
            // The words of each array of `Waves` waves, in [`Wide`] order.
            words: {
                let capacity = Waves::SIZE * Column::SIZE;
                let decodes = Decodes::SIZE * FLIT;
                [
                    1,
                    1,
                    1,
                    1,
                    capacity * Time::SIZE,
                    capacity,
                    capacity,
                    capacity,
                    capacity,
                    capacity,
                    capacity * FLIT,
                    Block::SIZE * Time::SIZE,
                    decodes,
                    decodes,
                    decodes,
                    Eight::SIZE * Input::SIZE * FLIT,
                ]
            },
        }
    }

    /// Each array in [`Wide`] order: the leading words the launch uses, and all its words.
    pub(super) fn reads(&self) -> impl Iterator<Item = (&[i32], usize)> {
        (self.images.iter().zip(self.words)).map(|(image, words)| (&image[..], words))
    }
}

impl<KvHeads: AxisName, Head: AxisName, Waves: AxisName, Chips: M, Time: AxisName> Bind
    for Wide<KvHeads, Head, Waves, Chips, Time>
{
    fn bind(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Self, Error> {
        Ok(Self {
            waves: Bind::bind(views)?,
            depth: Bind::bind(views)?,
            units: Bind::bind(views)?,
            merges: Bind::bind(views)?,
            tables: Tables {
                entries: Bind::bind(views)?,
                lengths: Bind::bind(views)?,
                queries: Bind::bind(views)?,
                outputs: Bind::bind(views)?,
                partials: Bind::bind(views)?,
                scales: Bind::bind(views)?,
            },
            limits: Bind::bind(views)?,
            keys: Bind::bind(views)?,
            jobs: Jobs {
                firsts: Bind::bind(views)?,
                counts: Bind::bind(views)?,
                rows: Bind::bind(views)?,
                inputs: Bind::bind(views)?,
            },
            geometry: PhantomData,
        })
    }
}
