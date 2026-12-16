//! Build the replicated rotary rows, page tables and visibility masks for a validated batch.

use furiosa_opt_models::models::decoder::attention::exaone_moe::{
    Chips, Head, Hidden, LocalKvHeads, Sliding, THETA, WINDOW, Windows,
};
use furiosa_opt_models::ops::{
    attention::gqa::Cache as Span,
    index::table::{BlockIndex, FIELDS},
    rotary::Rotation,
};
use furiosa_opt_models::tensor::cache::{Block, Blocks};
use furiosa_opt_std::prelude::*;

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
    [low, high, slots, keep]
        .into_iter()
        .chain(history::<Sliding>((segments, blocks), WINDOW))
        .chain(history::<Windows>(
            (segments, blocks),
            Windows::SIZE * Span::SIZE,
        ))
        .chain([
            vec![i32::from(shared_prefix((segments, blocks)))],
            vec![i32::from(shared_local_prefix((segments, blocks)))],
        ])
        .map(|v| {
            let len = v.len();
            (v, len)
        })
        .collect()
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
    position <= end && pages.starts_with(prefix)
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
    use furiosa_opt_models::tensor::axis::Rows;

    // Requests draw from different, interleaved physical pages and use disjoint table
    // regions. Consecutive logical pages of a request are in descending physical order.
    fn physical(request: usize, position: usize) -> i32 {
        let page = (159 - position / 16) * 16 + request;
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
        assert_eq!(reads.len(), 14);
        assert_eq!(
            reads[13].0,
            [i32::from(shared_local_prefix((&segments, &blocks)))]
        );
        assert_eq!(
            reads[12].0,
            [i32::from(shared_prefix((&segments, &blocks)))]
        );
        for (array, capacity) in &reads {
            assert_eq!(array.len(), *capacity);
        }
        let kept_bytes: Vec<i32> = kept.iter().map(|&row| row as i32 * 12288).collect();
        assert_eq!(&reads[3].0[..kept.len()], kept_bytes);
        assert!(reads[3].0[kept.len()..].iter().all(|&offset| offset == 0));
        for (row, &(request, position)) in positions.iter().enumerate() {
            assert_eq!(reads[2].0[row], physical(request, position));
        }
        for (offset, windows, limit) in [(4, 1, 128), (8, 5, 2560)] {
            let table = &reads[offset].0;
            let lengths = &reads[offset + 1].0;
            let mask = &reads[offset + 2].0;
            let after_first = positions
                .iter()
                .map(|&(_, p)| p.min(limit - 1) / 512)
                .max()
                .unwrap();
            assert_eq!(reads[offset + 3].0, [after_first as i32]);
            for (row, &(request, position)) in positions.iter().enumerate() {
                let mut visible = Vec::new();
                for window in 0..windows {
                    let length = lengths[window * positions.len() + row] as usize;
                    let mut last = 0;
                    for i in 0..512 {
                        let word = (row * windows + window) * 512 + i;
                        let bias = f32::from_bits(mask[word] as u32);
                        if bias == 0.0 {
                            last = i / 16 + 1;
                            let block = table[word / 16];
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
        assert_eq!(reads::<Rows<1>>((&segments, &blocks), &[])[12].0, [1]);
        assert!(!shared_prefix((&segments[..16], &blocks)));

        let page = (segments[203][3] + 7) as usize;
        blocks[page] ^= 1;
        assert!(!shared_prefix((&segments, &blocks)));
        assert_eq!(reads::<Rows<1>>((&segments, &blocks), &[])[12].0, [0]);
        blocks[page] ^= 1;

        // One earlier query reaches beyond the final query in that lane,
        // even though both have the same number of physical pages.
        segments[0] = segments[112];
        segments[0][2] += 1;
        assert!(!shared_prefix((&segments, &blocks)));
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
            assert_eq!(reads::<Rows<1>>((&aligned, &blocks), &[])[13].0, [1]);
            let offset = rows(513);
            assert!(!shared_local_prefix((&offset, &blocks)));
            assert_eq!(reads::<Rows<1>>((&offset, &blocks), &[])[13].0, [0]);
            // Each half of a lane pair is consistent on its own, but the
            // two halves read distinct physical pages.
            let mut split = aligned.clone();
            for row in &mut split[..n as usize / 32] {
                row[3] = 1;
            }
            assert!(!shared_local_prefix((&split, &blocks)));
            assert_eq!(reads::<Rows<1>>((&split, &blocks), &[])[13].0, [0]);

            let mut mixed = aligned;
            mixed[1][3] = 1;
            assert!(!shared_local_prefix((&mixed, &blocks)));
        }
    }

    #[test]
    fn every_prompt_chunk_and_decode_boundary_preserve_causality() {
        // Include the whole 2048-token workload and 128 generated positions, through the
        // maximum history, crossing 128-token local and 512-token attention boundaries.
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
    }
}
