//! Decoders of a sliding and a full attention group, which cache apart, over batches of `R` rows.
//!
//! Each row brings its own cache slot and history: the blocks of the positions it attends.

use super::{Batch, Metadata, kept_range, merge_runs, paged_table};
use crate::Error;
use crate::models::arrays::{Array, Arrays};
use crate::models::decoder::{Cache, Limits, Sequence, cache};
use crate::models::submit;
use crate::rotary::{PairFrequencies, turns};
use crate::tensor::{Tensor, alias};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::{BlockIndex, Input, PADDING_BIAS};
use furiosa_opt_kernels::modules::rotary::Rotation;
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;

/// Rows of a call. A row's mask of its whole context takes up to a MiB of the call's metadata, so
/// the rows and not the context bound what a call packs.
// ponytail: masks as words of the whole context; build them on the device to take longer calls.
const ROWS: usize = 256;

/// Keys a window of cached positions holds.
const KEYS: usize = BlockIndex::SIZE * Block::SIZE;

/// Rows that attend together at most; a batch reads the arrays of every pass its rows reach, whole.
const PASS: usize = 16;

/// Muse Glimmer: rotary sliding layers and unrotated full layers.
pub(crate) mod muse_glimmer {
    use super::*;
    use furiosa_opt_kernels::models::decoder::muse_glimmer::{
        self as model, Batch as Rows, FULL, FullWindows, Head, KvHeads, Layers, Operands, Pass,
        Reads, SLIDING, SlidingWindows, THETA, WINDOW,
    };

    pub(crate) fn limits(_: bool) -> Limits {
        let positions = Layers::<[(); SLIDING], [(); FULL]>::POSITIONS;
        let bytes = Blocks::<KvHeads, Head>::BLOCK_BYTES;
        group_limits::<FullWindows, _, _>(positions, WINDOW, [bytes; 2])
    }

    pub(crate) fn pack(
        part: &[Sequence],
        input: usize,
        returned: usize,
        _: bool,
    ) -> Result<Vec<(Vec<Array>, Batch)>, Error> {
        let pairs = PairFrequencies::<Head>::unscaled::<Head>(THETA)?;
        let reads = [
            |rows: &[(usize, &[u32])]| {
                reads::<KvHeads, Head, SlidingWindows, Rows, Pass>(rows, WINDOW)
            },
            |rows: &[(usize, &[u32])]| {
                reads::<KvHeads, Head, FullWindows, Rows, Pass>(rows, usize::MAX)
            },
        ];
        Ok(stage::<Rows>(
            part,
            input,
            returned,
            &[pairs.pairs()],
            reads,
        ))
    }

    pub(crate) fn forward<K>(
        kernel: &K,
        device: &mut Device,
        ids: &HbmBuffer,
        metadata: &Metadata,
        caches: &mut [&mut Cache],
    ) -> Result<Tensor, Error>
    where
        K: DeviceSend
            + for<'i, 'c> Module<
                (&'i Input<Operands, Rows>, model::Caches<'c>),
                Output = model::Tokens,
            >,
    {
        fn bind<W: AxisName>(
            mut views: &mut dyn Iterator<Item = HbmBuffer>,
        ) -> Result<Reads<W>, Error> {
            let mut next = || Arrays::next(&mut views);
            Ok(Reads {
                slots: alias(&next()?, ..)?,
                blocks: alias(&next()?, ..)?,
                lengths: alias(&next()?, ..)?,
                bias: alias(&next()?, ..)?,
                longest: alias(&next()?, ..)?,
            })
        }
        serve(kernel, device, ids, metadata, caches, |views| {
            Ok(Operands {
                rotation: rotation(views)?,
                sliding: bind(views)?,
                full: bind(views)?,
            })
        })
    }
}

/// Gemma 4: sliding and full layers rotated by their own rotary bases.
pub(crate) mod gemma4 {
    use super::*;
    use furiosa_opt_kernels::models::decoder::gemma4::{
        self as model, Batch as Rows, FULL, FullPass, Layers, Operands, Reads, Rotations, SLIDING,
        SlidingPass, THETA, WINDOW, full, sliding,
    };

    pub(crate) fn limits(_: bool) -> Limits {
        let bytes = [
            Blocks::<sliding::Heads, sliding::Head>::BLOCK_BYTES,
            Blocks::<full::Heads, full::Head>::BLOCK_BYTES,
        ];
        let positions = Layers::<[(); SLIDING], [(); FULL]>::POSITIONS;
        group_limits::<full::Windows, _, _>(positions, WINDOW, bytes)
    }

    pub(crate) fn pack(
        part: &[Sequence],
        input: usize,
        returned: usize,
        _: bool,
    ) -> Result<Vec<(Vec<Array>, Batch)>, Error> {
        let [own, global] = THETA;
        let own = PairFrequencies::<sliding::Head>::unscaled::<sliding::Head>(own)?;
        let global = PairFrequencies::<full::Rotated>::unscaled::<full::Head>(global)?;
        let reads = [
            |rows: &[(usize, &[u32])]| {
                reads::<sliding::Heads, sliding::Head, sliding::Windows, Rows, SlidingPass>(
                    rows, WINDOW,
                )
            },
            |rows: &[(usize, &[u32])]| {
                reads::<full::Heads, full::Head, full::Windows, Rows, FullPass>(rows, usize::MAX)
            },
        ];
        let pairs = [own.pairs(), global.pairs()];
        Ok(stage::<Rows>(part, input, returned, &pairs, reads))
    }

    pub(crate) fn forward<K>(
        kernel: &K,
        device: &mut Device,
        ids: &HbmBuffer,
        metadata: &Metadata,
        caches: &mut [&mut Cache],
    ) -> Result<Tensor, Error>
    where
        K: DeviceSend
            + for<'i, 'c> Module<
                (&'i Input<Operands, Rows>, model::Caches<'c>),
                Output = model::Tokens,
            >,
    {
        fn bind<W: AxisName, P: AxisName>(
            mut views: &mut dyn Iterator<Item = HbmBuffer>,
        ) -> Result<Reads<W, P>, Error> {
            let mut next = || Arrays::next(&mut views);
            Ok(Reads {
                slots: alias(&next()?, ..)?,
                blocks: alias(&next()?, ..)?,
                lengths: alias(&next()?, ..)?,
                bias: alias(&next()?, ..)?,
                longest: alias(&next()?, ..)?,
            })
        }
        serve(kernel, device, ids, metadata, caches, |views| {
            Ok(Operands {
                rotation: Rotations {
                    sliding: rotation(views)?,
                    full: rotation(views)?,
                },
                sliding: bind(views)?,
                full: bind(views)?,
            })
        })
    }
}

fn held<R: AxisName>(rows: usize) -> usize {
    rows.next_multiple_of(PASS).min(R::SIZE)
}

fn reads<K: AxisName, H: AxisName, W: AxisName, R: AxisName, P: AxisName>(
    rows: &[(usize, &[u32])],
    window: usize,
) -> [Array; 5] {
    const { assert!(PASS.is_multiple_of(P::SIZE)) };
    let (blocks, keys) = (W::SIZE * BlockIndex::SIZE, W::SIZE * KEYS);
    let block = |id: u32| (id as usize * Blocks::<K, H>::BLOCK_BYTES) as i32;
    let count = held::<R>(rows.len());
    let mut slots = vec![0; count];
    let mut table = vec![0; count * blocks];
    let mut lengths = vec![0; count * W::SIZE];
    let mut bias = vec![PADDING_BIAS.to_bits() as i32; count * keys];
    let mut longest = vec![0; count / P::SIZE];
    for (at, &(position, ids)) in rows.iter().enumerate() {
        let (own, offset) = (position / Block::SIZE, position % Block::SIZE);
        slots[at] = block(ids[own]) + (offset * Blocks::<K, H>::ROW_BYTES) as i32;
        let first = (position + 1).saturating_sub(window);
        let held = &ids[first / Block::SIZE..=own];
        for (entry, &id) in table[at * blocks..].iter_mut().zip(held) {
            *entry = block(id);
        }
        for (length, run) in (lengths[at * W::SIZE..].iter_mut()).zip(held.chunks(BlockIndex::SIZE))
        {
            *length = run.len() as i32;
        }
        let start = first / Block::SIZE * Block::SIZE;
        bias[at * keys..][first - start..=position - start].fill(0);
        let rest = ((held.len() - 1) / BlockIndex::SIZE) as i32;
        longest[at / P::SIZE] = rest.max(longest[at / P::SIZE]);
    }
    [slots, table, lengths, bias, longest].map(|values| {
        let words = values.len() * R::SIZE / count;
        (values, words)
    })
}

fn layers<K: AxisName, H: AxisName, const N: usize>(
    layers: Vec<HbmBuffer>,
) -> Result<[Blocks<K, H>; N], Error> {
    let blocks = (layers.into_iter())
        // SAFETY: the metadata of a call holds no block ID outside its cache.
        .map(|layer| unsafe { Blocks::from_buffers([layer]) })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((blocks.try_into().ok()).unwrap_or_else(|| unreachable!("the limits list {N} layers")))
}

fn rotation<Rotated: AxisName, R: AxisName>(
    views: &mut dyn Iterator<Item = HbmBuffer>,
) -> Result<Rotation<Rotated, Chip, R>, Error> {
    let mut views = views;
    Ok((
        alias(&Arrays::next(&mut views)?, ..)?,
        alias(&Arrays::next(&mut views)?, ..)?,
    ))
}

fn group_limits<FullWindows: AxisName, const S: usize, const F: usize>(
    (sliding, full): ([usize; S], [usize; F]),
    window: usize,
    block_bytes: [usize; 2],
) -> Limits {
    let [own, global] = block_bytes;
    Limits {
        window: FullWindows::SIZE * KEYS,
        rows: ROWS,
        prompt_slots: None,
        waves: None,
        cache: vec![
            cache::Spec::paged(sliding.to_vec(), own, cache::Window::Sliding(window)),
            cache::Spec::paged(full.to_vec(), global, cache::Window::Full),
        ],
        adapters: None,
        samples: false,
    }
}

fn stage<R: AxisName>(
    part: &[Sequence],
    input: usize,
    returned: usize,
    frequencies: &[&[f32]],
    reads: [fn(&[(usize, &[u32])]) -> [Array; 5]; 2],
) -> Vec<(Vec<Array>, Batch)> {
    let mut in_cursor = input;
    let mut kept_cursor = returned;
    let mut seq_in = Vec::with_capacity(part.len());
    let mut seq_kept = Vec::with_capacity(part.len());
    for seq in part {
        seq_in.push(in_cursor);
        seq_kept.push(kept_cursor);
        in_cursor += seq.len.get();
        kept_cursor += kept_range(&seq.keep, seq.len.get()).len();
    }
    let flat: Vec<(usize, usize)> = (part.iter().enumerate())
        .flat_map(|(at, seq)| (0..seq.len.get()).map(move |row| (at, row)))
        .collect();
    (flat.chunks(R::SIZE))
        .map(|chunk| {
            let rotations = frequencies.iter().flat_map(|pairs| {
                let rows: Vec<_> = (chunk.iter())
                    .map(|&(at, row)| turns(pairs, part[at].past + row))
                    .collect();
                [0, 1].map(|half| {
                    let mut values: Vec<bf16> =
                        rows.iter().flat_map(|row| row[half].clone()).collect();
                    values.resize(held::<R>(rows.len()) * 2 * pairs.len(), bf16::from_f32(0.0));
                    (
                        bytemuck::pod_collect_to_vec(&bf16::to_buf(&values)),
                        R::SIZE * pairs.len(),
                    )
                })
            });
            let reads = reads.iter().enumerate().flat_map(|(cache, reads)| {
                let rows: Vec<_> = (chunk.iter())
                    .map(|&(at, row)| (part[at].past + row, paged_table(&part[at], cache)))
                    .collect();
                reads(&rows)
            });
            let arrays: Vec<Array> = [(vec![0; R::SIZE], R::SIZE), (vec![chunk.len() as i32], 1)]
                .into_iter()
                .chain(rotations)
                .chain(reads)
                .collect();
            let rows = merge_runs(
                chunk
                    .iter()
                    .enumerate()
                    .map(|(slot, &(at, r))| (seq_in[at] + r..seq_in[at] + r + 1, slot..slot + 1)),
            );
            let kept = (chunk.iter().enumerate())
                .filter_map(|(slot, &(at, r))| {
                    let kr = kept_range(&part[at].keep, part[at].len.get());
                    kr.contains(&r).then(|| (slot, seq_kept[at] + r - kr.start))
                })
                .collect();
            let batch = Batch {
                arrays: arrays.len(),
                rows,
                kept,
                adapters: Vec::new(),
                plan: None,
            };
            (arrays, batch)
        })
        .collect()
}

fn serve<Kernel, Attn, R, SH, SD, FH, FD, const S: usize, const F: usize>(
    kernel: &Kernel,
    device: &mut Device,
    ids: &HbmBuffer,
    metadata: &Metadata,
    caches: &mut [&mut Cache],
    operands: fn(&mut dyn Iterator<Item = HbmBuffer>) -> Result<Attn, Error>,
) -> Result<Tensor, Error>
where
    Kernel: DeviceSend
        + for<'i, 's> Module<
            (
                &'i Input<Attn, R>,
                (&'s mut [Blocks<SH, SD>; S], &'s mut [Blocks<FH, FD>; F]),
            ),
            Output = HbmTensor<i32, Chip, m![R]>,
        >,
    Attn: DeviceSend,
    R: AxisName,
    SH: AxisName,
    SD: AxisName,
    FH: AxisName,
    FD: AxisName,
    [Blocks<SH, SD>; S]: Send + Sync + 'static,
    [Blocks<FH, FD>; F]: Send + Sync + 'static,
{
    let [sliding, full] = caches else {
        unreachable!("a packed call holds the caches its limits list")
    };
    let sliding = sliding.blocks_mut(layers::<SH, SD, S>)?;
    let full = full.blocks_mut(layers::<FH, FD, F>)?;
    metadata.run::<i32, m![1]>(device, ids, |device, tokens, _, mut views| {
        let live = alias(&Arrays::next(&mut views)?, ..)?;
        let input = Input {
            tokens: alias(tokens, ..)?,
            live,
            attention: operands(views)?,
        };
        let mut chosen: HbmTensor<i32, Chip, m![R]> = DeviceOutput::alloc(device)?;
        let args = (&input, (&mut *sliding, &mut *full));
        submit(device, kernel, args, &mut chosen)?;
        Ok(chosen.into_buffer())
    })
}

#[cfg(test)]
mod tests {
    use super::super::super::cache::Table;
    use super::super::super::{Keep, Mask, Position};
    use super::*;
    use furiosa_opt_kernels::models::decoder::muse_glimmer::{
        Batch as Rows, Head, KvHeads, Pass, SlidingWindows, WINDOW,
    };
    use furiosa_opt_kernels::tensor::layout::{Eight, Single};
    use std::num::NonZeroUsize;

    /// A prompt that keeps its last row returns that row alone, as the first of the call.
    #[test]
    fn keeps_the_last_row_of_a_prompt() -> Result<(), Error> {
        let prompt = Sequence {
            len: NonZeroUsize::new(5).unwrap(),
            past: 0,
            cache: vec![Table::Paged(vec![0]), Table::Paged(vec![0])],
            position: Position::Sequential,
            mask: Mask::Causal,
            keep: Keep::Last,
            adapter: None,
            sampling: None,
        };
        let batches = super::muse_glimmer::pack(&[prompt], 0, 0, false)?;
        let kept: Vec<_> = batches.iter().flat_map(|(_, batch)| &batch.kept).collect();
        assert_eq!(kept, [&(4, 0)]);
        Ok(())
    }

    /// A row reads exactly the positions of its window, through the blocks that hold them.
    #[test]
    fn reads_the_window_that_ends_at_each_row() {
        let ids: Vec<u32> = (0..200).map(|at| 1000 - at).collect();
        let stride = Blocks::<KvHeads, Head>::BLOCK_BYTES as i32;
        for position in [0, 15, 16, 511, 512, WINDOW - 1, WINDOW, WINDOW + 7, 3000] {
            let rows = [(0, &ids[..]), (position, &ids[..])];
            let [slots, table, lengths, bias, longest] =
                reads::<KvHeads, Head, SlidingWindows, Eight, Single>(&rows, WINDOW)
                    .map(|(values, _)| values);
            let row = |values: &[i32]| values[values.len() / Eight::SIZE..].to_vec();
            let (table, lengths, bias) = (row(&table), row(&lengths), row(&bias));
            let seen: Vec<usize> = (0..SlidingWindows::SIZE * KEYS)
                .filter(|&key| bias[key] == 0)
                .map(|key| {
                    let (window, block) = (key / KEYS, key / Block::SIZE);
                    assert!(window as i32 <= longest[1]);
                    assert!(((block % BlockIndex::SIZE) as i32) < lengths[window]);
                    let id = (table[block] / stride) as usize;
                    (1000 - id) * Block::SIZE + key % Block::SIZE
                })
                .collect();
            let first = (position + 1).saturating_sub(WINDOW);
            assert_eq!(seen, (first..=position).collect::<Vec<_>>());
            let own = ids[position / Block::SIZE] as i32 * stride;
            let offset = (position % Block::SIZE * Blocks::<KvHeads, Head>::ROW_BYTES) as i32;
            assert_eq!(slots[1], own + offset);
        }
    }

    /// A batch holds whole passes of its rows, and the longest history of each.
    #[test]
    fn packs_the_passes_its_rows_reach() {
        let ids: Vec<u32> = (0..200).collect();
        for (rows, count) in [(1, 16), (16, 16), (17, 32), (64, 64)] {
            let mut rows = vec![(0, &ids[..]); rows];
            rows.last_mut().unwrap().0 = WINDOW - 1;
            let last = (rows.len() - 1) / PASS;
            let [arrays @ .., (longest, passes)] =
                reads::<KvHeads, Head, SlidingWindows, Rows, Pass>(&rows, WINDOW);
            for (values, words) in &arrays {
                assert_eq!(values.len() * Rows::SIZE, words * count);
            }
            assert_eq!(passes, Rows::SIZE / PASS);
            let mut expected = vec![0; count / PASS];
            expected[last] = (WINDOW / KEYS) as i32 - 1;
            assert_eq!(longest, expected);
        }
    }
}
