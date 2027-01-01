//! Decoders of a sliding and a full attention group, which cache apart, over launches of `R` rows.
//!
//! Each row brings its own cache slot and history: the blocks of the positions it attends.

use super::metadata::{Launch, Metadata, Packed};
use super::{Cache, Check, Entry, Kind, Limits, Program, cache};
use crate::Error;
use crate::checkpoint::{Load, Transfer};
use crate::models::packed::{Array, ArrayPack};
use crate::models::{parameters, submit, typed};
use crate::rotary::{PairFrequencies, turns};
use crate::tensor::{Dtype, Tensor, alias, host};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::decoder::{BlockIndex, Input, PADDING_BIAS, gemma4, muse_glimmer};
use furiosa_opt_kernels::modules::rotary::Rotation;
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::cache::{Block, Blocks};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::sync::Arc;

/// Rows of a call. A row's mask of its whole context takes up to a MiB of the call's metadata, so
/// the rows and not the context bound what a call packs.
// ponytail: masks as words of the whole context; build them on the device to take longer calls.
const ROWS: usize = 256;

/// Keys a window of cached positions holds.
const KEYS: usize = BlockIndex::SIZE * Block::SIZE;

/// Rows that attend together at most; a launch reads the arrays of every pass its rows reach, whole.
const PASS: usize = 16;

/// The rows whose arrays a launch of `rows` out of `R` reads.
fn held<R: AxisName>(rows: usize) -> usize {
    rows.next_multiple_of(PASS).min(R::SIZE)
}

/// What `rows`, each a position and its request's blocks, read of layers that cache `K` heads of `H`
/// features: each one's slot, then the blocks, their counts and the mask of the `window` positions it
/// attends, its own among them, then the most windows after its first that a row of each `P` attends.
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

/// The blocks of `N` layers, each layer's apart.
fn layers<K: AxisName, H: AxisName, const N: usize>(
    layers: Vec<HbmBuffer>,
) -> Result<[Blocks<K, H>; N], Error> {
    let blocks = (layers.into_iter())
        // SAFETY: the metadata of a call holds no block ID outside its cache.
        .map(|layer| unsafe { Blocks::from_buffers([layer]) })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((blocks.try_into().ok()).unwrap_or_else(|| unreachable!("the limits list {N} layers")))
}

/// The next two of `views` as one group's rotation.
fn rotation<Rotated: AxisName, R: AxisName>(
    views: &mut dyn Iterator<Item = HbmBuffer>,
) -> Result<Rotation<Rotated, Chip, R>, Error> {
    let mut views = views;
    Ok(Rotation {
        low: alias(&ArrayPack::next_view(&mut views)?, ..)?,
        high: alias(&ArrayPack::next_view(&mut views)?, ..)?,
    })
}

/// What a call of a sliding and a full group of layers holds, at `positions` among them all, whose
/// blocks are of `block_bytes` each and whose rows attend `window` positions and `FullWindows` windows.
fn limits<FullWindows: AxisName, const S: usize, const F: usize>(
    (sliding, full): ([usize; S], [usize; F]),
    window: usize,
    block_bytes: [usize; 2],
) -> Limits {
    let [own, global] = block_bytes;
    Limits {
        window: FullWindows::SIZE * KEYS,
        rows: ROWS,
        prompt_slots: None,
        cache: vec![
            cache::Spec::paged(sliding.to_vec(), own, cache::Window::Sliding(window)),
            cache::Spec::paged(full.to_vec(), global, cache::Window::Full),
        ],
        adapters: None,
    }
}

/// The launches of a call whose rows rotate by each of `frequencies` in turn and read the arrays that
/// `reads` makes of a launch's rows, one for each group.
fn stage<R: AxisName>(
    packed: &Packed<'_>,
    frequencies: &[&[f32]],
    reads: [fn(&[(usize, &[u32])]) -> [Array; 5]; 2],
) -> Vec<(Vec<Array>, Launch)> {
    let requests = packed.requests(0);
    let rows: Vec<_> = (requests.iter().enumerate())
        .flat_map(|(at, request)| (0..request.rows.len()).map(move |row| (at, row..row + 1)))
        .collect();
    (rows.chunks(R::SIZE))
        .map(|runs| {
            let rotations = frequencies.iter().flat_map(|pairs| {
                let rows: Vec<_> = (runs.iter())
                    .map(|(at, range)| turns(pairs, requests[*at].cached + range.start))
                    .collect();
                // A row's `2 * pairs` BF16 values fill `pairs` words.
                [0, 1].map(|half| {
                    let mut values: Vec<bf16> =
                        rows.iter().flat_map(|row| row[half].clone()).collect();
                    values.resize(held::<R>(rows.len()) * 2 * pairs.len(), bf16::from_f32(0.0));
                    (Metadata::bf16_words(&values), R::SIZE * pairs.len())
                })
            });
            let reads = reads.iter().enumerate().flat_map(|(cache, reads)| {
                let rows: Vec<_> = (runs.iter())
                    .map(|(at, range)| {
                        let request = &packed.requests(cache)[*at];
                        (request.cached + range.start, request.blocks)
                    })
                    .collect();
                reads(&rows)
            });
            let arrays = [(vec![0; R::SIZE], R::SIZE), (vec![runs.len() as i32], 1)]
                .into_iter()
                .chain(rotations)
                .chain(reads)
                .collect();
            let call = (runs.iter()).map(|(at, range)| requests[*at].rows.start + range.start);
            packed.launch(arrays, runs.to_vec(), packed.kept(call))
        })
        .collect()
}

/// Runs the call of `metadata` by launches of `kernel`, whose attention reads what `operands` makes of
/// the views of a launch's arrays.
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
        let live = alias(&ArrayPack::next_view(&mut views)?, ..)?;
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

impl Entry {
    /// Muse Glimmer, which rotates its sliding layers alone, launched by the kernel `K`.
    pub(crate) const fn windowed_muse<K>(
        architecture: &'static str,
        size: &'static str,
        check: Check,
    ) -> Self
    where
        K: Transfer<In<Dram> = K> + DeviceSend + Send + Sync + 'static,
        K::In<host::Storage>: Load + 'static,
        K::In<host::Dram>: Send + Sync + 'static,
        for<'i, 'c> K: Module<
                (
                    &'i Input<muse_glimmer::Operands, muse_glimmer::Batch>,
                    muse_glimmer::Caches<'c>,
                ),
                Output = muse_glimmer::Tokens,
            >,
    {
        use muse_glimmer::{
            Batch, FULL, FullWindows, Head, KvHeads, Layers, Operands, Pass, Reads, SLIDING,
            SlidingWindows, THETA, WINDOW,
        };
        fn bind<W: AxisName>(
            mut views: &mut dyn Iterator<Item = HbmBuffer>,
        ) -> Result<Reads<W>, Error> {
            let mut next = || ArrayPack::next_view(&mut views);
            Ok(Reads {
                slots: alias(&next()?, ..)?,
                blocks: alias(&next()?, ..)?,
                lengths: alias(&next()?, ..)?,
                bias: alias(&next()?, ..)?,
                longest: alias(&next()?, ..)?,
            })
        }
        Self {
            architecture,
            size,
            chips: Chip::SIZE,
            scope: "",
            check,
            quantizes: false,
            program: Program {
                kind: Kind::Tokens,
                kv_cache: Dtype::Bf16,
                adapter: None,
                limits: |_| {
                    let positions = Layers::<[(); SLIDING], [(); FULL]>::POSITIONS;
                    let bytes = Blocks::<KvHeads, Head>::BLOCK_BYTES;
                    limits::<FullWindows, _, _>(positions, WINDOW, [bytes; 2])
                },
                pack: |packed, _| {
                    let pairs = PairFrequencies::<Head>::unscaled::<Head>(THETA)?;
                    let reads = [
                        |rows: &[(usize, &[u32])]| {
                            reads::<KvHeads, Head, SlidingWindows, Batch, Pass>(rows, WINDOW)
                        },
                        |rows: &[(usize, &[u32])]| {
                            reads::<KvHeads, Head, FullWindows, Batch, Pass>(rows, usize::MAX)
                        },
                    ];
                    Ok(stage::<Batch>(packed, &[pairs.pairs()], reads))
                },
                ops: const { &parameters::Ops::tree::<K, ()>() },
                forward: |parameters, device, ids, metadata, caches| {
                    let (kernel, _) = typed::<(K, Arc<()>)>(parameters);
                    serve(kernel, device, ids, metadata, caches, |views| {
                        Ok(Operands {
                            rotation: rotation(views)?,
                            sliding: bind(views)?,
                            full: bind(views)?,
                        })
                    })
                },
            },
        }
    }

    /// Gemma 4, which rotates each group by its own base, launched by the kernel `K`.
    pub(crate) const fn windowed_gemma<K>(
        architecture: &'static str,
        size: &'static str,
        check: Check,
    ) -> Self
    where
        K: Transfer<In<Dram> = K> + DeviceSend + Send + Sync + 'static,
        K::In<host::Storage>: Load + 'static,
        K::In<host::Dram>: Send + Sync + 'static,
        for<'i, 'c> K: Module<
                (
                    &'i Input<gemma4::Operands, gemma4::Batch>,
                    gemma4::Caches<'c>,
                ),
                Output = gemma4::Tokens,
            >,
    {
        use gemma4::{
            Batch, FULL, FullPass, Layers, Operands, Reads, Rotations, SLIDING, SlidingPass, THETA,
            WINDOW, full, sliding,
        };
        fn bind<W: AxisName, P: AxisName>(
            mut views: &mut dyn Iterator<Item = HbmBuffer>,
        ) -> Result<Reads<W, P>, Error> {
            let mut next = || ArrayPack::next_view(&mut views);
            Ok(Reads {
                slots: alias(&next()?, ..)?,
                blocks: alias(&next()?, ..)?,
                lengths: alias(&next()?, ..)?,
                bias: alias(&next()?, ..)?,
                longest: alias(&next()?, ..)?,
            })
        }
        Self {
            architecture,
            size,
            chips: Chip::SIZE,
            scope: "",
            check,
            quantizes: false,
            program: Program {
                kind: Kind::Tokens,
                kv_cache: Dtype::Bf16,
                adapter: None,
                limits: |_| {
                    let bytes = [
                        Blocks::<sliding::Heads, sliding::Head>::BLOCK_BYTES,
                        Blocks::<full::Heads, full::Head>::BLOCK_BYTES,
                    ];
                    let positions = Layers::<[(); SLIDING], [(); FULL]>::POSITIONS;
                    limits::<full::Windows, _, _>(positions, WINDOW, bytes)
                },
                pack: |packed, _| {
                    let [own, global] = THETA;
                    let own = PairFrequencies::<sliding::Head>::unscaled::<sliding::Head>(own)?;
                    let global = PairFrequencies::<full::Rotated>::unscaled::<full::Head>(global)?;
                    let reads = [
                        |rows: &[(usize, &[u32])]| {
                            reads::<
                                sliding::Heads,
                                sliding::Head,
                                sliding::Windows,
                                Batch,
                                SlidingPass,
                            >(rows, WINDOW)
                        },
                        |rows: &[(usize, &[u32])]| {
                            reads::<full::Heads, full::Head, full::Windows, Batch, FullPass>(
                                rows,
                                usize::MAX,
                            )
                        },
                    ];
                    let pairs = [own.pairs(), global.pairs()];
                    Ok(stage::<Batch>(packed, &pairs, reads))
                },
                ops: const { &parameters::Ops::tree::<K, ()>() },
                forward: |parameters, device, ids, metadata, caches| {
                    let (kernel, _) = typed::<(K, Arc<()>)>(parameters);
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
                },
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use furiosa_opt_kernels::models::decoder::muse_glimmer::{
        Batch, Head, KvHeads, Pass, SlidingWindows, WINDOW,
    };

    use super::*;
    use furiosa_opt_kernels::tensor::layout::{Eight, Single};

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

    /// A launch holds whole passes of its rows, and the longest history of each.
    #[test]
    fn packs_the_passes_its_rows_reach() {
        let ids: Vec<u32> = (0..200).collect();
        for (rows, count) in [(1, 16), (16, 16), (17, 32), (64, 64)] {
            let mut rows = vec![(0, &ids[..]); rows];
            rows.last_mut().unwrap().0 = WINDOW - 1;
            let last = (rows.len() - 1) / PASS;
            let [arrays @ .., (longest, passes)] =
                reads::<KvHeads, Head, SlidingWindows, Batch, Pass>(&rows, WINDOW);
            for (values, words) in &arrays {
                assert_eq!(values.len() * Batch::SIZE, words * count);
            }
            assert_eq!(passes, Batch::SIZE / PASS);
            let mut expected = vec![0; count / PASS];
            expected[last] = (WINDOW / KEYS) as i32 - 1;
            assert_eq!(longest, expected);
        }
    }
}
