//! Host packing of the slot domain: assigns each row a persistent slot spanning `2^d` columns.

use super::{Bind, CACHED, LEN, START, TABLE};
use crate::Error;
use furiosa_opt_kernels::models::decoder::FIELDS;
use furiosa_opt_kernels::models::decoder::paged::SINKS;
use furiosa_opt_kernels::models::decoder::paged::slots::{Column, Half, SlotGroups, Slots, Span};
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

const ARRAYS: usize = 9;
const FLIT: usize = 8;

/// Launch-scoped slot tables, each carrying the used leading words and full compiled word count.
pub(crate) struct Packing {
    images: [Vec<i32>; ARRAYS],
    words: [usize; ARRAYS],
}

impl Packing {
    fn blocks(keys: i32) -> usize {
        usize::try_from(keys).unwrap_or(0).div_ceil(Block::SIZE)
    }

    fn depth<J: AxisName>(rows: usize) -> usize {
        let slots = Half::SIZE * J::SIZE * Column::SIZE;
        (0..=Span::SIZE)
            .rev()
            .find(|&depth| rows <= slots >> depth)
            .unwrap_or(0)
    }

    fn waves<T: AxisName>(keys: &[i32], depth: usize) -> usize {
        let wave = T::SIZE << depth;
        keys.iter()
            .map(|&keys| Self::blocks(keys).div_ceil(wave))
            .max()
            .unwrap_or(0)
    }

    pub(super) fn holds<T: AxisName, J: AxisName, Waves: AxisName>(keys: &[i32]) -> bool {
        if keys.is_empty() {
            return false;
        }
        let slots = Half::SIZE * J::SIZE * Column::SIZE;
        let groups = keys.len().div_ceil(slots);
        if groups > SlotGroups::SIZE {
            return false;
        }
        let per_group = keys.len().min(slots);
        let waves = Self::waves::<T>(keys, Self::depth::<J>(per_group));
        let blocks: usize = keys.iter().map(|&keys| Self::blocks(keys)).sum();
        groups * waves <= Waves::SIZE && 2 * blocks >= groups * waves * slots * T::SIZE
    }

    pub(super) fn new<
        KvHeads: AxisName,
        G: AxisName,
        Head: AxisName,
        Waves: AxisName,
        Reach: AxisName,
        D: Scalar,
        T: AxisName,
        J: AxisName,
    >(
        segments: &[&[i32; FIELDS]],
        ids: &[i32],
    ) -> Self {
        let rows = segments.len();
        let cells = Half::SIZE * J::SIZE * Column::SIZE;
        let groups = rows.div_ceil(cells);
        assert!(groups <= SlotGroups::SIZE, "slot rows exceed slot groups");
        let keys: Vec<i32> = segments.iter().map(|row| row[LEN] + row[CACHED]).collect();
        let depth = Self::depth::<J>(rows.min(cells));
        let waves = Self::waves::<T>(&keys, depth);
        let total_waves = groups * waves;
        assert!(total_waves <= Waves::SIZE, "slot runs exceed the waves");
        let (run, span) = (T::SIZE, 1 << depth);
        let mut entries = vec![0; total_waves * cells * run];
        let mut lengths = vec![0; total_waves * cells];
        let columns = Half::SIZE * Column::SIZE;
        let used = match total_waves {
            0 => 0,
            _ => ((columns - 1) * Waves::SIZE + total_waves) * J::SIZE * FLIT,
        };
        let mut limits = vec![0; used];
        let row_stride = (<m![KvHeads, G, Head]>::SIZE * size_of::<bf16>()) as i32;
        let block_stride = Blocks::<KvHeads, Head, Block, D>::BLOCK_BYTES as i32;
        let (mut queries, mut outputs) = (vec![0; groups * cells], vec![0; groups * cells]);
        for grp in 0..groups {
            let row_base = grp * cells;
            let wave_base = grp * waves;
            for at in 0..cells {
                let (column, slot) = (at / J::SIZE, at % J::SIZE);
                let (half, column) = (column / Column::SIZE, column % Column::SIZE);
                let sink = (Reach::SIZE - SINKS + half * Column::SIZE + column) as i32 * row_stride;
                let physical = (column & !3) | ((column & 1) << 1) | ((column >> 1) & 1);
                let (group, offset) = (physical >> depth, physical % span);
                let row = row_base + (slot * (Column::SIZE >> depth) + group) * Half::SIZE + half;
                let cell = (half * J::SIZE + slot) * Column::SIZE + column;
                let Some(segment) = segments.get(row) else {
                    outputs[grp * cells + at] = sink;
                    for entry in (0..waves * run).filter(|_| !ids.is_empty()) {
                        let id = ids[(cell * run + entry) % ids.len()];
                        entries[(wave_base * run + entry) * cells + cell] = id * block_stride;
                    }
                    continue;
                };
                queries[grp * cells + at] = segment[START] * row_stride;
                outputs[grp * cells + at] = queries[grp * cells + at];
                let blocks = Self::blocks(keys[row]);
                let block = |b: usize| ids[segment[TABLE] as usize + b] * block_stride;
                for wave in 0..waves {
                    let after = (waves - 1 - wave) * run * span;
                    let count = blocks.saturating_sub(after).min(run * span);
                    let start = blocks.saturating_sub(after) - count;
                    let (first, last) = (
                        start + offset * count / span,
                        start + (offset + 1) * count / span,
                    );
                    let w = wave_base + wave;
                    lengths[w * cells + cell] = (last - first) as i32;
                    for index in 0..run {
                        let b = (first + index)
                            .min(last.max(first + 1) - 1)
                            .min(blocks.max(1) - 1);
                        entries[(w * run + index) * cells + cell] = block(b);
                    }
                    let seen = (keys[row] - (first * Block::SIZE) as i32)
                        .clamp(0, ((last - first) * Block::SIZE) as i32);
                    limits[((at / J::SIZE * Waves::SIZE + w) * J::SIZE + slot) * FLIT] = seen;
                }
            }
        }
        let positions = (0..usize::from(total_waves > 0) * Block::SIZE * run)
            .map(|at| ((at % run) * Block::SIZE + at / run) as i32)
            .collect();
        Self {
            images: [
                vec![groups as i32],
                vec![waves as i32],
                vec![depth as i32],
                entries,
                lengths,
                queries,
                outputs,
                limits,
                positions,
            ],
            words: [
                1,
                1,
                1,
                Waves::SIZE * cells * run,
                Waves::SIZE * cells,
                SlotGroups::SIZE * cells,
                SlotGroups::SIZE * cells,
                columns * Waves::SIZE * J::SIZE * FLIT,
                Block::SIZE * run,
            ],
        }
    }

    pub(super) fn reads(&self) -> impl Iterator<Item = (&[i32], usize)> {
        (self.images.iter().zip(self.words)).map(|(image, words)| (&image[..], words))
    }
}

impl<KvHeads, Head, Waves, T, J, Chips> Bind for Slots<KvHeads, Head, Waves, T, J, Chips>
where
    KvHeads: AxisName,
    Head: AxisName,
    Waves: AxisName,
    T: AxisName,
    J: AxisName,
    Chips: M + 'static,
{
    fn bind(views: &mut impl Iterator<Item = HbmBuffer>) -> Result<Self, Error> {
        Ok(Self {
            groups: Bind::bind(views)?,
            waves: Bind::bind(views)?,
            depth: Bind::bind(views)?,
            entries: Bind::bind(views)?,
            lengths: Bind::bind(views)?,
            queries: Bind::bind(views)?,
            outputs: Bind::bind(views)?,
            limits: Bind::bind(views)?,
            positions: Bind::bind(views)?,
            geometry: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{
        Attended, Head, KvHeads, Lanes, Pairs, SCALE, Tiles, attend_items, cache, device, place,
        segments, stride,
    };
    use super::super::{Packing, Tiling};
    use super::*;
    use furiosa_opt_kernels::models::decoder::paged::{ReachRows, Waves, WideTime64};
    use furiosa_opt_kernels::tensor::cache::KeyValue;
    use furiosa_opt_std::runtime::launch;

    axes![Row = 64];

    type Record = m![Block, KeyValue, KvHeads, Head];
    type Queries = Lanes<Row, KvHeads, Pairs>;

    /// Keys of the rows that fill every wave, and of the rows whose one block is in the last.
    const LONG: usize = 2048;
    const SHORT: usize = 16;
    /// The histories the long rows read in turn; every short row has its own after them.
    const HISTORIES: usize = 4;

    /// The history row `row` reads, its first block and its keys: long rows alternate with short
    /// ones.
    fn history(row: usize) -> (usize, usize, usize) {
        const BLOCKS: usize = LONG / Block::SIZE;
        match row % 2 {
            0 => (row / 2 % HISTORIES, row / 2 % HISTORIES * BLOCKS, LONG),
            _ => (HISTORIES + row / 2, HISTORIES * BLOCKS + row / 2, SHORT),
        }
    }

    /// Exact in BF16.
    fn query(row: usize, head: usize, group: usize) -> f32 {
        0.5 + (row % 8) as f32 / 8.0 + group as f32 / 4.0 - head as f32 / 8.0
    }

    /// Token `token`'s key or value on every channel, exact in FP8 E4M3; the highest keys of a
    /// history lie in different waves.
    fn record(history: usize, token: usize, kind: usize, head: usize) -> f32 {
        match kind {
            0 => ((token * 3 + token / 256 + head + history) % 15) as f32 / 16.0 - 0.4375,
            _ => ((token * 5 + token / 256 * 3 + head * 7 + history) % 15) as f32 / 8.0 - 0.875,
        }
    }

    /// The f64 softmax of a row over its keys.
    fn attended(row: usize, head: usize, group: usize) -> f64 {
        let (history, _, keys) = history(row);
        let score = |token| {
            let product = query(row, head, group) * record(history, token, 0, head);
            f64::from(product) * Head::SIZE as f64 * f64::from(SCALE)
        };
        let top = (0..keys).map(score).fold(f64::NEG_INFINITY, f64::max);
        let (sum, mass) = (0..keys).fold((0.0, 0.0), |(sum, mass), token| {
            let weight = (score(token) - top).exp();
            let value = f64::from(record(history, token, 1, head));
            (sum + weight * value, mass + weight)
        });
        sum / mass
    }

    /// A row whose keys start in a later wave than another's attends as if it were alone: the waves
    /// before its first key carry nothing.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_rows_whose_first_waves_are_empty() {
        let lengths: Vec<_> = (0..Row::SIZE).map(|row| history(row).2).collect();
        let (segments, ids) = segments(&lengths, |row, b| history(row).1 + b);
        let packing =
            Packing::new::<KvHeads, Pairs, Head, Waves<32>, ReachRows<Row>, WideTime64, f8e4m3>(
                &segments,
                &ids,
                Tiling::Adaptive,
            );
        let arrays: Vec<_> = (packing.reads())
            .map(|(values, words)| (values.to_vec(), words))
            .collect();
        let [(groups, _), (waves, _), ..] = arrays.last_chunk::<ARRAYS>().unwrap();
        assert_eq!(
            (&groups[..], &waves[..]),
            (&[1][..], &[8][..]),
            "one group of slots over eight waves"
        );

        let mut device = device();
        let items: Tiles<KvHeads, Pairs, 32, f8e4m3> =
            Bind::bind(&mut place(&mut device, &arrays).await).unwrap();
        let blocks = (0..HISTORIES)
            .flat_map(|history| (0..LONG / Block::SIZE).map(move |block| (history, block)))
            .chain((HISTORIES..HISTORIES + Row::SIZE / 2).map(|history| (history, 0)));
        let records: Vec<_> = blocks
            .flat_map(|(history, block)| {
                (0..Record::SIZE).map(move |at| {
                    let (head, kind) = (at / Head::SIZE % 8, at / (8 * Head::SIZE) % 2);
                    let token = block * Block::SIZE + at / (16 * Head::SIZE);
                    f8e4m3::from_f32(record(history, token, kind, head))
                })
            })
            .collect();
        let cache = cache(&mut device, &records).await;
        let stride = stride::<KvHeads, Pairs>();
        let queries = (0..Queries::SIZE).map(|at| {
            let (row, lane) = (at / stride, at % stride / Head::SIZE);
            bf16::from_f32(query(row, lane / 2, lane % 2))
        });
        let queries = HostTensor::<bf16, Queries>::from_vec(queries);
        let queries: Attended<Row, KvHeads, Pairs> =
            queries.to_hbm(&mut device.pdma).await.unwrap();

        let output = launch(attend_items, (&mut device, &queries, &cache, &items))
            .await
            .unwrap()
            .to_host::<Queries>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (at, found) in output.chunks_exact(Head::SIZE).enumerate() {
            let (row, head, group) = (at / 16, at / 2 % 8, at % 2);
            let want = attended(row, head, group);
            for found in found.iter().map(|value| f64::from(value.to_f32())) {
                assert!(
                    (found - want).abs() <= 1.0 / 128.0,
                    "row {row} ({} keys) head {head} group {group}: {found} != {want}",
                    history(row).2
                );
            }
        }
    }
}
