//! Choose kernel widths covering a logical batch. Only the last launch
//! may have a padded suffix, excluded from all cache writes and selections.

use std::ops::Range;

/// Input width and output capacity. Grouped decode gathers arbitrary
/// hidden rows, so it can also serve a partial selection.
const FORMS: [(usize, usize); 14] = [
    (1024, 1),
    (1024, 64),
    (512, 64),
    (256, 1),
    (256, 64),
    (128, 1),
    (128, 128),
    (64, 64),
    (32, 32),
    (16, 16),
    (8, 8),
    (4, 4),
    (2, 2),
    (1, 1),
];

#[derive(Debug)]
pub(super) struct Launch {
    pub rows: Range<usize>,
    /// Selected input rows relative to this launch, in request order.
    pub kept: Vec<usize>,
    /// The head writes its full width. Only the first kept.len() IDs are used.
    pub output: Range<usize>,
}

pub(super) struct Dispatch {
    pub launches: Vec<Launch>,
    /// Indices into the concatenated head outputs, in request order.
    pub selected: Vec<usize>,
}

/// Relative costs from four-chip timings. Kernels for 8 to 64 decode
/// rows group by expert, letting padded rows share weight transfers
/// with the final live row. At 17–18 and 33–38 rows the measured
/// costs favor a small second launch over the next wider projection.
fn cost(width: usize, capacity: usize, live: usize) -> usize {
    match width {
        1 => 9,
        2 => 12,
        4 => 17,
        8 => 16 + live,
        16 => 20 + 2 * live / 3,
        32 => 42 + (live + 4) / 8,
        64 => 67 + live / 24,
        128 if capacity == 1 => 73,
        128 => 86,
        256 => 102,
        512 => 176,
        1024 if capacity == 1 => 321,
        1024 => 325,
        _ => unreachable!("compiled width"),
    }
}

impl Dispatch {
    pub fn new(rows: usize, kept: &[usize], blocks: usize) -> Self {
        // With a large KV pool, limit retained programs and HBM stacks.
        // The wide prefill forms serve even a single prompt in this case.
        let forms = FORMS.iter().copied().filter(|&(width, capacity)| {
            blocks <= 13_824
                || matches!(
                    (width, capacity),
                    (1..=64, _) | (128, 128) | (512 | 1024, 64)
                )
        });
        // Keep an exact native launch on the hot path.
        if let Some((_, capacity)) = forms.clone().find(|&(r, k)| rows == r && kept.len() <= k) {
            return Self {
                launches: vec![Launch {
                    rows: 0..rows,
                    kept: kept.to_vec(),
                    output: 0..capacity,
                }],
                selected: (0..kept.len()).collect(),
            };
        }

        // Minimize total launch cost, then projected rows. A greedy
        // largest-first split can send a mixed batch of 16 decode rows
        // and a 256-row prompt through the expensive verification head.
        let mut prefix = vec![0; rows + 1];
        for &row in kept {
            prefix[row + 1] = 1;
        }
        for row in 0..rows {
            prefix[row + 1] += prefix[row];
        }
        let mut costs = vec![(0, 0); rows + 1];
        let mut next = vec![(0, 0); rows];
        for start in (0..rows).rev() {
            let ((width, capacity), cost) = forms
                .clone()
                .filter_map(|form @ (width, capacity)| {
                    let end = (start + width).min(rows);
                    let live = end - start;
                    if width - live >= 128 || prefix[end] - prefix[start] > capacity {
                        return None;
                    }
                    let (tail, heads) = costs[end];
                    Some((form, (tail + cost(width, capacity, live), heads + capacity)))
                })
                .min_by_key(|&(_, cost)| cost)
                .expect("one row always fits");
            costs[start] = cost;
            next[start] = (width, capacity);
        }

        let mut launches = Vec::new();
        let mut selected = vec![0; kept.len()];
        let (mut start, mut offset) = (0, 0);
        while start < rows {
            let (width, capacity) = next[start];
            let mut launch = Launch {
                rows: start..start + width,
                kept: Vec::new(),
                output: offset..offset + capacity,
            };
            for (&row, index) in kept.iter().zip(&mut selected) {
                if launch.rows.contains(&row) {
                    *index = offset + launch.kept.len();
                    launch.kept.push(row - start);
                }
            }
            launches.push(launch);
            start += width;
            offset += capacity;
        }
        Self { launches, selected }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(rows: usize, kept: &[usize]) -> Vec<(usize, usize)> {
        check_pool(rows, kept, 13_824)
    }

    fn check_pool(rows: usize, kept: &[usize], blocks: usize) -> Vec<(usize, usize)> {
        let dispatch = Dispatch::new(rows, kept, blocks);
        let mut seen = Vec::new();
        let mut outputs = Vec::new();
        let mut forms = Vec::new();
        for launch in &dispatch.launches {
            assert!(launch.rows.start < rows);
            assert!(launch.rows.end < rows + 128);
            seen.extend(launch.rows.clone().take_while(|&row| row < rows));
            let form = (launch.rows.len(), launch.output.len());
            assert!(FORMS.contains(&form));
            forms.push(form);
            assert_eq!(outputs.len(), launch.output.start);
            assert!(launch.kept.len() <= launch.output.len());
            for &local in &launch.kept {
                assert!(local < launch.rows.len());
                outputs.push(launch.rows.start + local);
            }
            outputs.resize(launch.output.end, usize::MAX);
        }
        assert!(seen.into_iter().eq(0..rows));
        assert!(
            dispatch
                .selected
                .iter()
                .map(|&i| outputs[i])
                .eq(kept.iter().copied())
        );
        forms
    }

    #[test]
    fn exact_coverage_and_order_for_every_live_width() {
        for rows in 1..=1024 {
            let kept: Vec<_> = (0..rows).rev().collect();
            check(rows, &kept);
            check(rows, &[]);
            check(rows, &[rows - 1]);
            check(rows, &(0..rows).rev().step_by(67).collect::<Vec<_>>());
        }
    }

    #[test]
    fn full_context_reuses_a_bounded_set_of_programs() {
        for rows in 1..=1024 {
            let all: Vec<_> = (0..rows).rev().collect();
            for kept in [&all[..], &[], &[rows - 1], &all[..rows.min(64)]] {
                let forms = check_pool(rows, kept, 16_500);
                assert!(
                    forms
                        .into_iter()
                        .all(|f| matches!(f, (1..=64, _) | (128, 128) | (512, 64) | (1024, 64)))
                );
            }
        }
        assert_eq!(check_pool(1024, &[1023], 13_825), [(1024, 64)]);
        let kept: Vec<_> = (15..1024).step_by(16).collect();
        assert_eq!(check_pool(1024, &kept, 16_500), [(1024, 64)]);
    }

    #[test]
    fn preserves_native_shapes_and_splits_mixed_requests() {
        for (rows, capacity) in FORMS {
            assert_eq!(
                check(rows, &(0..capacity).collect::<Vec<_>>()),
                [(rows, capacity)]
            );
        }
        let mut kept = vec![271];
        kept.extend(0..16);
        assert_eq!(check(272, &kept), [(16, 16), (256, 1)]);
        for (base, split) in [(16usize, 2), (32, 6)] {
            for extra in 1..=base {
                let forms = check(base + extra, &(0..base + extra).collect::<Vec<_>>());
                if extra <= split {
                    let small = extra.next_power_of_two();
                    assert_eq!(forms, [(base, base), (small, small)]);
                } else {
                    assert_eq!(forms, [(2 * base, 2 * base)]);
                }
            }
        }
        for n in 3..=4 {
            assert_eq!(check(n, &(0..n).collect::<Vec<_>>()), [(4, 4)]);
        }
        for n in 5..=8 {
            assert_eq!(check(n, &(0..n).collect::<Vec<_>>()), [(8, 8)]);
        }
        for n in 9..=16 {
            assert_eq!(check(n, &(0..n).collect::<Vec<_>>()), [(16, 16)]);
        }
        assert_eq!(check(128, &[127, 0, 1]), [(128, 128)]);
        assert_eq!(
            check(1024, &[127, 255, 383, 511, 639, 767, 895, 1023]),
            [(1024, 64)]
        );
        let mut ends: Vec<_> = (15..1024).step_by(16).rev().collect();
        assert_eq!(check(1024, &ends), [(1024, 64)]);
        ends.remove(0);
        assert_eq!(check(1023, &ends), [(1024, 64)]);
    }
}
