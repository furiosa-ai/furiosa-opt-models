//! Build the replicated rotary rows, page tables and visibility masks for a validated batch.

use crate::tensor::alias;
use furiosa_opt_kernels::models::decoder::exaone_moe::{
    Chips, Head, Hidden, LocalKvHeads, LocalQuery, Sliding, THETA, WINDOW, Windows,
};
use furiosa_opt_kernels::ops::{
    attention::gqa::{Cache as Span, DIRECT_FIRST_ROWS, DIRECT_ROWS, Stream},
    index::table::{BlockIndex, FIELDS},
    rotary::Rotation,
};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_std::prelude::*;
use std::io;

pub(crate) type Layer = Blocks<LocalKvHeads, Head, bf16, Chips>;
pub(crate) type Plan<'a> = (&'a [[i32; FIELDS]], &'a [i32]);

/// Position-dependent operands in staging order. Every array starts on a transfer boundary.
pub(crate) fn reads<K: AxisName>(
    (segments, blocks): Plan<'_>,
    kept: &[usize],
) -> Vec<(Vec<i32>, usize)> {
    let mut low = Vec::with_capacity(segments.len() * Head::SIZE / 2);
    let mut high = Vec::with_capacity(low.capacity());
    let mut slots = Vec::with_capacity(segments.len());
    let mut keep = vec![0; K::SIZE];
    for (&row, offset) in kept.iter().zip(&mut keep) {
        *offset = (row * Hidden::SIZE * size_of::<bf16>()) as i32;
    }
    for &[_, _, position, start, _] in segments {
        let (lo, hi) = Rotation::<Head>::coefficients(position as usize, THETA);
        for (dest, coefficients) in [(&mut low, lo), (&mut high, hi)] {
            dest.extend(
                coefficients
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|[a, b]| i32::from(a.to_bits()) | i32::from(b.to_bits()) << 16),
            );
        }
        let block = blocks[start as usize + position as usize / Block::SIZE];
        slots.push(block * Layer::BLOCK_STRIDE + position % Block::SIZE as i32 * Layer::ROW_STRIDE);
    }
    let plan = (segments, blocks);
    let prefix = global_prefix(plan);
    let shared = shared_local_prefix(plan);
    let mut full = global(plan);
    let (history, mode, offsets) = if (!shared || prefix == 0)
        && let Some(order) = arranged(plan)
    {
        if prefix == 0 {
            group_descriptors(&mut full, &order);
        }
        // A locally aligned batch can still benefit from grouping its
        // global histories. Keep the original local lane pairs in that case.
        let (history, mode) = if shared {
            (history::<Sliding>(plan, WINDOW), 3)
        } else {
            let grouped: Vec<_> = order.iter().map(|&row| segments[row]).collect();
            (history::<Sliding>((&grouped, blocks), WINDOW), 2)
        };
        let offsets = order
            .into_iter()
            .map(|row| (row * QUERY_BYTES) as i32)
            .collect();
        (history, mode, offsets)
    } else {
        (
            history::<Sliding>(plan, WINDOW),
            i32::from(shared),
            Vec::new(),
        )
    };
    [low, high, slots, keep]
        .into_iter()
        .chain(history)
        .map(sized)
        .chain(full)
        .chain([
            sized(vec![prefix]),
            sized(vec![mode]),
            (offsets, segments.len()),
        ])
        .collect()
}

fn sized(words: Vec<i32>) -> (Vec<i32>, usize) {
    let len = words.len();
    (words, len)
}

pub(crate) fn full<R: AxisName>(
    next: &mut impl FnMut() -> HbmBuffer,
) -> io::Result<Stream<R, Windows, Chips>> {
    Ok(Stream {
        table: alias(&next(), ..)?,
        lists: alias(&next(), ..)?,
        lengths: alias(&next(), ..)?,
        bias: alias(&next(), ..)?,
        masks: alias(&next(), ..)?,
        rest: alias(&next(), ..)?,
    })
}

/// Prefill packs each request's physical block list once. Decode lays out the
/// active partitions contiguously so the device can read a tile directly.
/// Only the final partition of a row needs a partial mask. The other partitions
/// share an all-visible or all-hidden mask, even in a mixed-length batch.
fn global((segments, blocks): Plan<'_>) -> [(Vec<i32>, usize); 6] {
    let rows = segments.len();
    let windows = segments
        .iter()
        .map(|row| row[2] as usize / Span::SIZE + 1)
        .max()
        .unwrap();
    let direct = rows <= DIRECT_ROWS;
    let mut table = Vec::new();
    let mut lists = Vec::new();
    if direct {
        table.resize(rows * windows * BlockIndex::SIZE, 0);
        if rows > DIRECT_FIRST_ROWS {
            // Stage just the first window. All later windows are direct.
            lists.extend((0..rows).map(|row| (row * BlockIndex::SIZE * size_of::<i32>()) as i32));
        }
    } else {
        lists.resize(rows * windows, 0);
    }
    let mut lengths = vec![0; rows * windows];
    let mut masks = vec![0; rows * windows];
    let hidden = f32::NEG_INFINITY.to_bits() as i32;
    // Requests decoding in step have the same visible length. Send one
    // mask per distinct length, including the two constant masks if needed.
    let mut bias = Vec::new();
    let mut offsets = [None; Span::SIZE + 1];
    let mut row = 0;
    // Segments of the same request are adjacent, including in a sliced launch.
    for request in segments.chunk_by(|a, b| a[3] == b[3]) {
        let start = request[0][3] as usize;
        let count = request.iter().map(|s| s[4] as usize).max().unwrap();
        let base = table.len();
        let ids = &blocks[start..start + count];
        if !direct {
            table.extend(ids.iter().map(|id| id * Layer::BLOCK_STRIDE));
            table.resize(
                base + count.next_multiple_of(BlockIndex::SIZE),
                ids[0] * Layer::BLOCK_STRIDE,
            );
        }
        for &[_, _, position, _, _] in request {
            let end = position as usize + 1;
            let last = (end - 1) / Span::SIZE;
            for window in 0..windows {
                let index = window * rows + row;
                let used = end.saturating_sub(window * Span::SIZE).min(Span::SIZE);
                let length = used.div_ceil(Block::SIZE);
                lengths[index] = length as i32;
                if direct {
                    let slot = &mut table[index * BlockIndex::SIZE..][..BlockIndex::SIZE];
                    let first = window * BlockIndex::SIZE;
                    for (i, offset) in slot[..length].iter_mut().enumerate() {
                        *offset = ids[first + i] * Layer::BLOCK_STRIDE;
                    }
                    slot[length..].fill(ids[0] * Layer::BLOCK_STRIDE);
                } else {
                    let at = base + window.min(last) * BlockIndex::SIZE;
                    lists[index] = (at * size_of::<i32>()) as i32;
                }
                masks[index] = *offsets[used].get_or_insert_with(|| {
                    let offset = bias.len();
                    bias.resize(offset + used, 0);
                    bias.resize(offset + Span::SIZE, hidden);
                    (offset * size_of::<f32>()) as i32
                });
            }
            row += 1;
        }
    }
    let capacity = rows * Windows::SIZE;
    [
        (table, capacity * BlockIndex::SIZE),
        (lists, capacity),
        (lengths, capacity),
        (bias, (rows + 2) * Span::SIZE),
        (masks, capacity),
        sized(vec![(windows - 1) as i32]),
    ]
}

/// Relative end of the visible interval and the physical blocks of a row.
/// Lists start at a block boundary, even when the first key is masked.
fn pages(
    [_, _, position, start, count]: [i32; FIELDS],
    blocks: &[i32],
    limit: usize,
) -> (usize, &[i32]) {
    let end = position as usize + 1;
    let base = end.saturating_sub(limit) / Block::SIZE;
    (
        end - base * Block::SIZE,
        &blocks[start as usize + base..start as usize + count as usize],
    )
}

fn covers((end, pages): (usize, &[i32]), (position, prefix): (usize, &[i32])) -> bool {
    position <= end
        && (pages.as_ptr() == prefix.as_ptr() && pages.len() >= prefix.len()
            || pages.starts_with(prefix))
}

/// Consecutive rows with one physical table share the packed list at
/// offset zero. Encode the number of windows visible to every query
/// above the two existing modes (independent and per-lane sharing).
fn global_prefix((segments, blocks): Plan<'_>) -> i32 {
    if segments.len() == 256 {
        let [_, _, first, table, _] = segments[0];
        if segments
            .iter()
            .enumerate()
            .all(|(i, row)| row[3] == table && row[2] == first + i as i32)
        {
            return 2 + first / Span::SIZE as i32;
        }
    }
    i32::from(shared_prefix((segments, blocks)))
}

/// The global kernel groups eight queries on each of 16 lanes.
fn shared_prefix((segments, blocks): Plan<'_>) -> bool {
    const TILE: usize = 128;
    const LANES: usize = 16;
    const LAST: usize = TILE - LANES;
    if segments.is_empty() || !segments.len().is_multiple_of(TILE) {
        return false;
    }
    let list = |row| pages(row, blocks, Windows::SIZE * Span::SIZE);
    segments.chunks_exact(TILE).all(|tile| {
        tile[..LAST]
            .iter()
            .enumerate()
            .all(|(i, &row)| covers(list(tile[LAST + i % LANES]), list(row)))
    })
}

/// A sliding page boundary can move on the last row of an aligned
/// group. Keep that row independent and check the remaining prefixes.
fn shared_local_prefix((segments, blocks): Plan<'_>) -> bool {
    if !matches!(segments.len(), 128 | 256) {
        return false;
    }
    let rows = segments.len() / 16;
    segments.chunks_exact(rows).all(|lane| {
        let last = pages(lane[rows - 2], blocks, WINDOW);
        lane[..rows - 2]
            .iter()
            .all(|&row| covers(last, pages(row, blocks, WINDOW)))
    })
}

/// Fill the first seven rows of each lane from a single compatible
/// prefix. The eighth row can use any other list. A permutation changes
/// only the order in which attention computes independent queries.
fn arranged((segments, blocks): Plan<'_>) -> Option<Vec<usize>> {
    const LANES: usize = 32;
    const PRIOR: usize = 7;
    if segments.len() != LANES * (PRIOR + 1) {
        return None;
    }
    let mut lanes = Vec::with_capacity(LANES);
    let mut single = Vec::with_capacity(LANES);
    let mut first = 0;
    while first < segments.len() {
        if lanes.len() < LANES && first + PRIOR <= segments.len() {
            let rows = &segments[first..first + PRIOR];
            let last = pages(rows[PRIOR - 1], blocks, WINDOW);
            let max = Windows::SIZE * Span::SIZE;
            let full = pages(rows[PRIOR - 1], blocks, max);
            if rows[..PRIOR - 1].iter().all(|&row| {
                covers(last, pages(row, blocks, WINDOW)) && covers(full, pages(row, blocks, max))
            }) {
                lanes.push(first);
                first += PRIOR;
                continue;
            }
        }
        if single.len() == LANES {
            return None;
        }
        single.push(first);
        first += 1;
    }
    // Every row belongs to one of at most 32 seven-row groups or
    // at most 32 singletons. Filling all 256 slots requires 32 of each.
    debug_assert_eq!((lanes.len(), single.len()), (LANES, LANES));
    let mut order = Vec::with_capacity(segments.len());
    for (first, last) in lanes.into_iter().zip(single) {
        order.extend(first..first + PRIOR);
        order.push(last);
    }
    Some(order)
}

const QUERY_BYTES: usize = LocalQuery::SIZE * size_of::<bf16>();

/// Global attention runs two tiles. Each uses sixteen lanes and puts
/// the eight queries per lane in the outer dimension. Leave the packed
/// physical page lists and masks intact, and index them in lane order.
fn group_descriptors(full: &mut [(Vec<i32>, usize); 6], order: &[usize]) {
    let [_, lists, lengths, _, masks, _] = full;
    for (words, _) in [lists, lengths, masks] {
        for tile in words.chunks_exact_mut(256) {
            let original = tile.to_vec();
            for (lane, queries) in order.chunks_exact(8).enumerate() {
                for (i, &source) in queries.iter().enumerate() {
                    let at = lane / 16 * 128 + i * 16 + lane % 16;
                    tile[at] = original[source];
                }
            }
        }
    }
}

/// Table and bias are row-major. Block counts are window-major for the gather's prefix.
/// In a sliding read the earliest visible token can fall inside a block. Include that
/// block and mask its prefix as well as every token following the query.
fn history<W: AxisName>((segments, blocks): Plan<'_>, limit: usize) -> [Vec<i32>; 4] {
    let per_row = W::SIZE * BlockIndex::SIZE;
    let mut table = Vec::with_capacity(segments.len() * per_row);
    let mut lengths = vec![0; W::SIZE * segments.len()];
    let mut bias = vec![f32::NEG_INFINITY.to_bits() as i32; segments.len() * W::SIZE * Span::SIZE];
    let mut rest = 0;
    for (row, &segment) in segments.iter().enumerate() {
        let (end, used) = pages(segment, blocks, limit);
        table.extend(used.iter().map(|id| id * Layer::BLOCK_STRIDE));
        table.resize((row + 1) * per_row, used[0] * Layer::BLOCK_STRIDE);
        for window in 0..W::SIZE {
            lengths[window * segments.len() + row] = used
                .len()
                .saturating_sub(window * BlockIndex::SIZE)
                .min(BlockIndex::SIZE) as i32;
        }
        let at = row * W::SIZE * Span::SIZE;
        bias[at + end.saturating_sub(limit)..at + end].fill(0);
        rest = rest.max((used.len() - 1) / BlockIndex::SIZE);
    }
    [table, lengths, bias, vec![rest as i32]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_kernels::tensor::axis::Rows;

    // Requests draw from different, interleaved physical pages and use disjoint table
    // regions. Consecutive logical pages of a request are in descending physical order.
    fn physical(request: usize, position: usize) -> i32 {
        // The first 512 pages accommodate sixteen requests. The longer
        // history tests interleave up to seven requests.
        let prefix = (position / 16).min(512);
        let page = Layer::MAX_BLOCKS - 1 - prefix * 16 - (position / 16 - prefix) * 7 - request;
        ((page * 16 + position % 16) * 2 * 2 * 128 * 2) as i32
    }

    fn check<const K: usize>(positions: &[(usize, usize)], kept: &[usize]) {
        let mut blocks = Vec::new();
        let mut segments = Vec::new();
        for &(request, position) in positions {
            let count = position / 16 + 1;
            segments.push([
                segments.len() as i32,
                1,
                position as i32,
                blocks.len() as i32,
                count as i32,
            ]);
            blocks.extend((0..count).map(|i| physical(request, i * 16) / 16384));
        }
        let reads = reads::<Rows<K>>((&segments, &blocks), kept);
        assert_eq!(reads.len(), 17);
        assert_eq!(
            reads[15].0,
            [i32::from(shared_local_prefix((&segments, &blocks)))]
        );
        assert_eq!(
            reads[14].0,
            [i32::from(shared_prefix((&segments, &blocks)))]
        );
        for (array, capacity) in &reads {
            assert!(array.len() <= *capacity);
        }
        let kept_bytes: Vec<i32> = kept.iter().map(|&row| row as i32 * 12288).collect();
        assert_eq!(&reads[3].0[..kept.len()], kept_bytes);
        assert!(reads[3].0[kept.len()..].iter().all(|&offset| offset == 0));
        for (row, &(request, position)) in positions.iter().enumerate() {
            assert_eq!(reads[2].0[row], physical(request, position));
        }
        for (offset, limit) in [(4, 128), (8, 262144)] {
            let table = &reads[offset].0;
            let global = offset == 8;
            let lengths = &reads[if global { 10 } else { 5 }].0;
            let mask = &reads[if global { 11 } else { 6 }].0;
            let after_first = positions
                .iter()
                .map(|&(_, p)| p.min(limit - 1) / 512)
                .max()
                .unwrap();
            assert_eq!(reads[if global { 13 } else { 7 }].0, [after_first as i32]);
            assert_eq!(lengths.len(), positions.len() * (after_first + 1));
            for (row, &(request, position)) in positions.iter().enumerate() {
                let mut visible = Vec::new();
                for window in 0..=after_first {
                    let index = window * positions.len() + row;
                    let length = lengths[index] as usize;
                    let (list, bias_at) = if global {
                        (
                            if positions.len() <= DIRECT_ROWS {
                                if positions.len() <= DIRECT_FIRST_ROWS {
                                    assert!(reads[9].0.is_empty());
                                } else {
                                    assert_eq!(reads[9].0.len(), positions.len());
                                    assert_eq!(
                                        reads[9].0[row] as usize,
                                        row * 32 * size_of::<i32>()
                                    );
                                }
                                index * 32
                            } else {
                                reads[9].0[index] as usize / 4
                            },
                            reads[12].0[index] as usize / 4,
                        )
                    } else {
                        (row * 32, row * 512)
                    };
                    assert!(list + 32 <= table.len());
                    let mut last = 0;
                    for i in 0..512 {
                        let bias = f32::from_bits(mask[bias_at + i] as u32);
                        if bias == 0.0 {
                            last = i / 16 + 1;
                            let block = table[list + i / 16];
                            visible.push(block + (i % 16) as i32 * 1024);
                        } else {
                            assert_eq!(bias, f32::NEG_INFINITY);
                        }
                    }
                    assert_eq!(length, last);
                }
                let expected: Vec<_> = (0..=position)
                    .filter(|&key| position - key < limit)
                    .map(|key| physical(request, key))
                    .collect();
                assert_eq!(
                    visible, expected,
                    "request {request} at {position}, limit {limit}"
                );
            }
        }
    }

    #[test]
    fn grouped_attention_reorders_only_history_descriptors() {
        let mut segments = Vec::new();
        let mut blocks = Vec::new();
        for len in [21usize, 23, 26, 57, 20, 23, 25, 61] {
            let start = blocks.len();
            for p in 0..len {
                if p % Block::SIZE == 0 {
                    blocks.push((blocks.len() * 7 + 19) as i32);
                }
                segments.push([
                    segments.len() as i32,
                    1,
                    p as i32,
                    start as i32,
                    (p / Block::SIZE + 1) as i32,
                ]);
            }
        }
        let plan = (&segments[..], &blocks[..]);
        let order = arranged(plan).unwrap();
        let mut identity = order.clone();
        identity.sort_unstable();
        assert_eq!(identity, (0..256).collect::<Vec<_>>());
        let result = reads::<Rows<1>>(plan, &[117]);
        assert_eq!(result[15].0, [2]);
        assert_eq!(result[3].0, [117 * Hidden::SIZE as i32 * 2]);
        let offsets: Vec<_> = order.iter().map(|row| (row * QUERY_BYTES) as i32).collect();
        assert_eq!(result[16].0, offsets);
        for lane in order.chunks_exact(8) {
            for limit in [WINDOW, Windows::SIZE * Span::SIZE] {
                let last = pages(segments[lane[6]], &blocks, limit);
                for &row in &lane[..6] {
                    assert!(covers(last, pages(segments[row], &blocks, limit)));
                }
            }
        }
        let history = history::<Sliding>(plan, WINDOW);
        let full = global(plan);
        for (i, &original) in order.iter().enumerate() {
            for (index, width) in [(0, BlockIndex::SIZE), (1, 1), (2, Span::SIZE)] {
                assert_eq!(
                    &result[4 + index].0[i * width..][..width],
                    &history[index][original * width..][..width]
                );
            }
            let row = (i / 128) * 128 + (i % 8) * 16 + (i % 128) / 8;
            for index in [1, 2, 4] {
                assert_eq!(result[8 + index].0[row], full[index].0[original]);
            }
        }
        let independent: Vec<_> = (0..256i32).map(|i| [i, 1, 0, i, 1]).collect();
        let blocks: Vec<_> = (0..256i32).collect();
        assert!(arranged((&independent, &blocks)).is_none());
    }
    #[test]
    fn sharing_requires_a_matching_physical_prefix_on_every_lane() {
        // Interleaved requests with the same pages at each logical position
        // of a given lane, but separate physical cache lists on every row.
        let mut segments = Vec::new();
        let mut blocks = Vec::new();
        for row in 0..256 {
            let position = 512 + row;
            let count = position / 16 + 1;
            let request = (row % 16) as usize;
            segments.push([row, 1, position, blocks.len() as i32, count]);
            blocks.extend((0..count).map(|i| physical(request, i as usize * 16) / 16384));
        }
        assert!(shared_prefix((&segments, &blocks)));
        assert_eq!(reads::<Rows<1>>((&segments, &blocks), &[])[14].0, [1]);
        assert!(!shared_prefix((&segments[..16], &blocks)));

        let page = (segments[203][3] + 7) as usize;
        blocks[page] ^= 1;
        assert!(!shared_prefix((&segments, &blocks)));
        assert_eq!(reads::<Rows<1>>((&segments, &blocks), &[])[14].0, [0]);
        blocks[page] ^= 1;

        // One earlier query reaches beyond the final query in that lane,
        // even though both have the same number of physical pages.
        segments[0] = segments[112];
        segments[0][2] += 1;
        assert!(!shared_prefix((&segments, &blocks)));
    }

    #[test]
    fn one_table_broadcast_requires_consecutive_queries() {
        // The physical table need not start at zero or be contiguous.
        let blocks: Vec<_> = (0..200).map(|i| (i * 37 + 17) % 211).collect();
        for first in [0, 384, 511, 512, 1024, 1792] {
            let mut rows: Vec<_> = (first..first + 256)
                .enumerate()
                .map(|(i, p)| [i as i32, 1, p, 7, p / 16 + 1])
                .collect();
            let arrays = reads::<Rows<1>>((&rows, &blocks), &[]);
            assert_eq!(arrays[14].0, [2 + first / 512]);
            let last = first + 255;
            let active = last as usize / 16 + 1;
            for (offset, &block) in arrays[8].0[..active].iter().zip(&blocks[7..]) {
                assert_eq!(*offset, block * Layer::BLOCK_STRIDE);
            }
            assert!(global_prefix((&rows[..128], &blocks)) < 2);
            // A distinct physical list, even with consecutive positions.
            rows[127][3] += 1;
            assert!(global_prefix((&rows, &blocks)) < 2);
            rows[127][3] -= 1;
            // Both replicated and cyclic padding break the position sequence.
            rows[255] = rows[254];
            assert!(global_prefix((&rows, &blocks)) < 2);
            rows[255] = rows[0];
            assert!(global_prefix((&rows, &blocks)) < 2);
        }
    }

    #[test]
    fn grouping_global_prefixes_preserves_aligned_local_history() {
        let blocks: Vec<i32> = (0..272).rev().collect();
        let segments: Vec<_> = (0..256)
            .map(|row| {
                let position = 1024 + row % 64;
                [row, 1, position, row / 64 * 68, position / 16 + 1]
            })
            .collect();
        let plan = (&segments[..], &blocks[..]);
        assert!(shared_local_prefix(plan));
        assert_eq!(global_prefix(plan), 0);
        let result = reads::<Rows<1>>(plan, &[]);
        assert_eq!(result[15].0, [3]);
        assert_eq!(result[16].0.len(), 256);
        for (i, expected) in history::<Sliding>(plan, WINDOW).into_iter().enumerate() {
            assert_eq!(result[4 + i].0, expected);
        }
    }

    #[test]
    fn local_sharing_checks_page_transitions_inside_a_lane() {
        let blocks: Vec<_> = (0..160).rev().collect();
        for n in [128, 256] {
            let rows = |cached: i32| {
                (0..n)
                    .map(|i| [i, 1, cached + i, 0, (cached + i) / 16 + 1])
                    .collect::<Vec<_>>()
            };
            let aligned = rows(512);
            assert!(shared_local_prefix((&aligned, &blocks)));
            assert_eq!(reads::<Rows<1>>((&aligned, &blocks), &[])[15].0, [1]);
            let offset = rows(513);
            assert!(!shared_local_prefix((&offset, &blocks)));
            // An unaligned plan may still use the grouped path (mode 2).
            let fallback = if n == 256 { 2 } else { 0 };
            assert_eq!(reads::<Rows<1>>((&offset, &blocks), &[])[15].0, [fallback]);
            // Each half of a lane pair is consistent on its own, but the
            // two halves read distinct physical pages.
            let mut split = aligned.clone();
            for row in &mut split[..n as usize / 32] {
                row[3] = 1;
            }
            assert!(!shared_local_prefix((&split, &blocks)));
            assert_eq!(reads::<Rows<1>>((&split, &blocks), &[])[15].0, [fallback]);

            let mut mixed = aligned;
            mixed[1][3] = 1;
            assert!(!shared_local_prefix((&mixed, &blocks)));
        }
    }

    #[test]
    fn every_prompt_chunk_and_decode_boundary_preserve_causality() {
        // Include the whole 2048-token workload and partition boundaries.
        for start in (0..2560).step_by(128) {
            let rows: Vec<_> = (start..start + 128).map(|p| (3, p)).collect();
            check::<1>(&rows, &[127]);
        }
        check::<1>(&[(0, 127)], &[]);
        check::<4>(&[(1, 127), (2, 128), (3, 511), (4, 512)], &[2, 1, 3]);
        let mixed: Vec<_> = [
            0, 15, 16, 126, 127, 128, 129, 511, 512, 513, 1023, 1024, 2047, 2048, 2175, 2559,
        ]
        .into_iter()
        .enumerate()
        .collect();
        check::<16>(&mixed, &[15, 0, 3, 2]);
        for width in [32, 64] {
            let rows: Vec<_> = mixed.iter().copied().cycle().take(width).collect();
            check::<1>(&rows, &[width - 1]);
        }
        assert_eq!(Windows::SIZE * Span::SIZE, 262144);
        check::<4>(&[(1, 2559), (2, 2560), (3, 4095), (4, 4096)], &[1, 3]);
        check::<4>(
            &[(0, 15), (1, 511), (2, 262142), (3, 262143)],
            &[3, 0, 1, 2],
        );
    }

    #[test]
    fn decode_uploads_one_mask_per_distinct_visible_length() {
        let blocks = vec![0; 16 * 160];
        for (position, distinct) in [(0, 1), (511, 1), (2047, 1), (2048, 2)] {
            let rows: Vec<_> = (0..16)
                .map(|i| [i, 1, position, i * 160, position / 16 + 1])
                .collect();
            let [_, _, _, bias, masks, _] = global((&rows, &blocks));
            assert_eq!(bias.0.len(), distinct * 512);
            assert!(
                masks
                    .0
                    .chunks_exact(16)
                    .all(|lane| lane.iter().all(|&v| v == lane[0]))
            );
        }
    }

    #[test]
    fn global_page_list_is_shared_across_a_long_prompt_chunk() {
        let blocks: Vec<_> = (0..16384).rev().collect();
        let rows: Vec<_> = (262144 - 256..262144)
            .map(|p| [p, 1, p, 0, p / 16 + 1])
            .collect();
        let [table, lists, lengths, bias, masks, rest] = global((&rows, &blocks));
        assert_eq!(global_prefix((&rows, &blocks)), 513);
        assert_eq!(table.0.len(), 16384);
        assert_eq!(rest.0, [511]);
        assert_eq!(bias.0.len(), 256 * 512);
        assert_eq!(lists.0.len(), 512 * 256);
        for (w, selection) in lists.0.chunks_exact(256).enumerate() {
            assert!(selection.iter().all(|&at| at == (w * 32 * 4) as i32));
        }
        assert_eq!(lengths.0.last(), Some(&32));
        assert_eq!(masks.0.last(), Some(&0));
    }
}
